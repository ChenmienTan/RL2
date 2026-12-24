"""Reconstruct one RL2 smoke step from its monotonic log markers."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


ANSI_CSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
MARKER = re.compile(
    r"\bRL2_(REQUEST_START|REQUEST_RETURN|GROUP_QUEUED|GROUP_STARTED|GROUP_READY|ROLLOUT_STARTED|ROLLOUT_RETURNED|"
    r"ACTOR_UPDATE_STARTED|ACTOR_UPDATE_COMPLETED)\s+([0-9]+(?:[ \t]+[0-9]+)*)"
)


def milliseconds(start, end):
    if end < start:
        raise ValueError("Timeline timestamps are out of order")
    return round((end - start) / 1_000_000, 3)


def analyze(log):
    marks = defaultdict(dict)
    for kind, numbers in MARKER.findall(ANSI_CSI.sub("", log)):
        *key, timestamp = map(int, numbers.split())
        key = tuple(key)
        expected_size = 2 if kind.startswith("REQUEST_") else int(kind.startswith("GROUP_"))
        if len(key) != expected_size or key in marks[kind]:
            raise ValueError(f"Invalid or duplicate marker {kind} {key}")
        marks[kind][key] = timestamp

    starts = marks["REQUEST_START"]
    returns = marks["REQUEST_RETURN"]
    group_ready = marks["GROUP_READY"]
    group_queued = marks["GROUP_QUEUED"]
    group_started = marks["GROUP_STARTED"]
    has_gate_events = bool(group_started or group_queued)
    if len(starts) != 32 or starts.keys() != returns.keys() or len(group_ready) != 8:
        raise ValueError("Expected 32 paired requests and 8 group markers")
    grouped = defaultdict(list)
    for group, request in starts:
        grouped[group].append(request)
    if set(grouped) != {group for (group,) in group_ready}:
        raise ValueError("Request and completion groups differ")
    if has_gate_events and not (group_queued.keys() == group_started.keys() == group_ready.keys()):
        raise ValueError("Missing group queue or start markers")

    origin = min(starts.values())
    groups = []
    for group, requests in grouped.items():
        if len(requests) != 4:
            raise ValueError(f"Group {group} has {len(requests)} responses")
        final_request = max(requests, key=lambda request: returns[group, request])
        slowest_request = max(requests, key=lambda request: returns[group, request] - starts[group, request])
        ready = group_ready[group,]
        groups.append({
            "group_id": group,
            "ready_from_first_request_ms": milliseconds(origin, ready),
            "last_returning_request_id": final_request,
            "slowest_request_id": slowest_request,
            "slowest_request_ms": milliseconds(starts[group, slowest_request], returns[group, slowest_request]),
            "last_response_to_group_ready_ms": milliseconds(returns[group, final_request], ready),
        })
        if has_gate_events:
            groups[-1]["group_slot_wait_ms"] = milliseconds(group_queued[group,], group_started[group,])
            milliseconds(group_started[group,], min(starts[group, request] for request in requests))

    groups.sort(key=lambda group: group_ready[group["group_id"],])
    first_ready = group_ready[groups[0]["group_id"],]
    last_ready = group_ready[groups[-1]["group_id"],]
    rollout_returned = marks["ROLLOUT_RETURNED"][()]
    actor_started = marks["ACTOR_UPDATE_STARTED"][()]
    actor_completed = marks["ACTOR_UPDATE_COMPLETED"][()]
    report = {
        "completed_responses": len(returns),
        "completed_groups": len(groups),
        "last_group_id": groups[-1]["group_id"],
        "first_request_to_first_group_ms": milliseconds(origin, first_ready),
        "first_to_last_group_ms": milliseconds(first_ready, last_ready),
        "penultimate_to_last_group_ms": milliseconds(group_ready[groups[-2]["group_id"],], last_ready),
        "last_group_to_rollout_return_ms": milliseconds(last_ready, rollout_returned),
        "rollout_return_to_actor_start_ms": milliseconds(rollout_returned, actor_started),
        "actor_update_ms": milliseconds(actor_started, actor_completed),
        "groups_in_completion_order": groups,
    }
    if marks["ROLLOUT_STARTED"]:
        rollout_started = marks["ROLLOUT_STARTED"][()]
        report["rollout_to_last_group_ms"] = milliseconds(rollout_started, last_ready)
        report["total_rollout_ms"] = milliseconds(rollout_started, rollout_returned)
    if has_gate_events:
        edges = [(timestamp, 1) for timestamp in group_started.values()]
        edges.extend((timestamp, -1) for timestamp in group_ready.values())
        active = peak = 0
        for _, change in sorted(edges):
            active += change
            peak = max(peak, active)
        report["max_active_groups"] = peak
        report["admission_order"] = [key[0] for key in sorted(group_queued, key=group_queued.get)]
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train_log", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    try:
        report = analyze(args.train_log.read_text(encoding="utf-8", errors="replace"))
        if args.limit is not None and report.get("max_active_groups") != args.limit:
            raise ValueError(f"Expected peak {args.limit} groups, got {report.get('max_active_groups')}")
        if args.samples is not None:
            groups = [json.loads(line) for line in args.samples.read_text(encoding="utf-8").splitlines()]
            if len(groups) != 8 or any(len(group) != 4 for group in groups):
                raise ValueError("Saved samples do not contain 8 groups of 4 responses")
            report["output_tokens"] = sum(
                sum(sample["metrics"]["response_length"]) for group in groups for sample in group
            )
            seconds = report["total_rollout_ms"] / 1000
            report["output_tokens_per_rollout_second"] = round(report["output_tokens"] / seconds, 2)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Cannot analyze the smoke log: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
