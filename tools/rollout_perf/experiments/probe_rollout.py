"""Measure fixed-length RL2-style workloads at two group concurrency levels."""

import argparse
import asyncio
import itertools
import json
import math
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path


ORDER = (1, 3, 7, 5, 4, 8, 2, 6)
LIMITS = (4, 8)
MODES = ("fixed",)
QUEUE_LINE = re.compile(r"^sglang:queue_time_seconds_(sum|count)(?:\{[^}]*\})?\s+(\S+)$", re.M)


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1]


def duration_ms(start, end):
    return (end - start) / 1_000_000


def sampling(mode, group_id, response_id):
    long_request = mode == "straggler" and (group_id, response_id) == (6, 4)
    return {"temperature": 1.0, "max_new_tokens": 96 if long_request else 48,
            "ignore_eos": mode != "natural", "no_stop_trim": True}


def parse_queue_metric(text):
    sums = {"sum": [], "count": []}
    for kind, value in QUEUE_LINE.findall(text):
        sums[kind].append(float(value))
    if not all(sums.values()):
        return None
    return sum(sums["sum"]), sum(sums["count"])


def summarize(groups, begin, end, queue):
    requests = [request for group in groups for request in group["requests"]]
    if len(requests) != 32 or sorted(g["group_id"] for g in groups) != sorted(ORDER):
        raise RuntimeError("Unexpected workload")
    server_latencies = [request["server_e2e_ms"] for request in requests
                        if request["server_e2e_ms"] is not None]
    last = max(groups, key=lambda group: group["ready_ns"])
    tokens = sum(request["output_tokens"] for request in requests)
    millis = duration_ms(begin, end)
    return {
        "batch_ms": millis,
        "output_tokens": tokens,
        "output_tokens_per_s": tokens * 1000 / millis,
        "http_p95_ms": percentile([duration_ms(r["http_start_ns"], r["http_end_ns"]) for r in requests], 0.95),
        "server_e2e_p95_ms": percentile(server_latencies, 0.95) if len(server_latencies) == 32 else None,
        "sglang_queue_mean_ms": queue,
        "last_group_id": last["group_id"],
        "last_group_slot_wait_ms": duration_ms(last["queued_ns"], last["started_ns"]),
        "last_group_active_ms": duration_ms(last["started_ns"], last["ready_ns"]),
    }


async def queue_snapshot(session, url):
    try:
        async with session.get(f"{url}/metrics", timeout=2) as response:
            return parse_queue_metric(await response.text()) if response.ok else None
    except (OSError, TimeoutError):
        return None


async def trial(session, url, inputs, limit, mode):
    slots = asyncio.Semaphore(limit)

    async def request(group_id, response_id):
        params = sampling(mode, group_id, response_id)
        start = time.monotonic_ns()
        async with session.post(f"{url}/generate", json={
            "input_ids": inputs[group_id], "sampling_params": params, "return_logprob": True,
        }) as response:
            if not response.ok:
                raise RuntimeError(f"SGLang HTTP {response.status}: {(await response.text())[:500]}")
            result = await response.json()
        end = time.monotonic_ns()
        meta = result["meta_info"]
        tokens = meta["completion_tokens"]
        if mode != "natural" and tokens != params["max_new_tokens"]:
            raise RuntimeError(f"Fixed workload generated {tokens}, expected {params['max_new_tokens']}")
        server_e2e = meta.get("e2e_latency")
        return {"response_id": response_id, "server_request_id": meta.get("id"),
                "http_start_ns": start, "http_end_ns": end, "output_tokens": tokens,
                "cached_tokens": meta.get("cached_tokens"),
                "server_e2e_ms": server_e2e * 1000 if server_e2e is not None else None}

    async def group(group_id):
        queued = time.monotonic_ns()
        async with slots:
            started = time.monotonic_ns()
            requests = await asyncio.gather(*(request(group_id, index) for index in range(1, 5)))
            return {"group_id": group_id, "queued_ns": queued, "started_ns": started,
                    "ready_ns": time.monotonic_ns(), "requests": requests}

    before = await queue_snapshot(session, url)
    begin = time.monotonic_ns()
    groups = await asyncio.gather(*(group(group_id) for group_id in ORDER))
    end = time.monotonic_ns()
    queue = None
    if before is not None:
        for delay in (0, 0.1, 0.2):
            if delay:
                await asyncio.sleep(delay)
            after = await queue_snapshot(session, url)
            if after is not None and after[1] - before[1] == 32:
                queue = (after[0] - before[0]) * 1000 / 32
                break
    return {**summarize(groups, begin, end, queue), "limit": limit, "mode": mode, "groups": groups}


async def benchmark(server, url, output, model, prompts):
    import aiohttp
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    inputs = {r["group"]: tokenizer.encode(r["prompt"], add_special_tokens=False)
              for r in json.loads(prompts.read_text(encoding="utf-8"))}
    if set(inputs) != set(ORDER):
        raise ValueError("Unexpected prompts")

    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=120)) as session:
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError("SGLang exited. Check server.log")
            try:
                async with session.get(f"{url}/health", timeout=2) as response:
                    if response.ok:
                        break
            except (aiohttp.ClientError, TimeoutError):
                pass
            await asyncio.sleep(1)
        else:
            raise RuntimeError("SGLang readiness timeout. Check server.log")

        with (output / "trials.jsonl").open("w", encoding="utf-8") as destination:
            for mode, limit in itertools.product(MODES, LIMITS):
                result = await trial(session, url, inputs, limit, mode)
                destination.write(json.dumps({**result, "warmup": True}) + "\n")
                destination.flush()
                print("RL2_PROBE_WARMED", mode, limit, flush=True)

            records = []
            for mode in MODES:
                for block, permutation in enumerate(list(itertools.permutations(LIMITS)) * 3, 1):
                    for limit in permutation:
                        result = await trial(session, url, inputs, limit, mode)
                        result.update(warmup=False, block=block, order=permutation)
                        destination.write(json.dumps(result) + "\n")
                        destination.flush()
                        records.append(result)
                    print("RL2_PROBE_BLOCK", mode, block, permutation, flush=True)

    fields = ("batch_ms", "output_tokens", "output_tokens_per_s", "http_p95_ms", "server_e2e_p95_ms",
              "sglang_queue_mean_ms", "last_group_slot_wait_ms", "last_group_active_ms")
    rows = []
    for mode, limit in itertools.product(MODES, LIMITS):
        cases = [r for r in records if r["mode"] == mode and r["limit"] == limit]
        row = {"mode": mode, "limit": limit, "repeats": len(cases)}
        for field in fields:
            values = [r[field] for r in cases if r[field] is not None]
            row[field] = round(statistics.median(values), 3) if len(values) == len(cases) else None
        row["batch_min_ms"] = round(min(r["batch_ms"] for r in cases), 3)
        row["batch_max_ms"] = round(max(r["batch_ms"] for r in cases), 3)
        rows.append(row)
        print("RL2_PROBE_SUMMARY", json.dumps(row), flush=True)
    (output / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--graph-max-bs", type=int, choices=(8, 16, 32),
                        help="Maximum CUDA Graph capture batch size")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(args.model),
               "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16",
               "--mem-fraction-static", "0.25", "--attention-backend", "triton",
               "--sampling-backend", "pytorch", "--random-seed", "42",
               "--disable-radix-cache", "--enable-metrics"]
    command.extend(["--decode-log-interval", "8"])
    if args.graph_max_bs is not None:
        command.extend(["--cuda-graph-max-bs", str(args.graph_max_bs)])
    (args.output / "server-command.json").write_text(json.dumps(command), encoding="utf-8")
    with (args.output / "server.log").open("w", encoding="utf-8") as output:
        server = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            asyncio.run(benchmark(server, f"http://127.0.0.1:{port}", args.output, args.model, args.prompts))
        finally:
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()
    print("RL2_ROLLOUT_PROBE_OK", args.output)


if __name__ == "__main__":
    main()
