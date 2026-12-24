"""Recompute the reported comparisons from the included experiment measurements."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    data = json.loads((RESULTS / "recorded_benchmarks.json").read_text(encoding="utf-8"))
    batches = defaultdict(list)
    for row in data["graph_probe_trials"]:
        batches[row["block"], row["active_groups"]].append(row)

    print("Fixed-length probe (six trials per cell)")
    for (block, groups), trials in batches.items():
        assert len(trials) == 6
        total = median(row["batch_ms"] for row in trials)
        replay_share = sum(row["replay_steps"] for row in trials) / sum(
            row["decode_steps"] for row in trials
        )
        print(f"  {block}, groups={groups}: {total:.3f} ms, replay={replay_share:.0%}")

    print("\nFull RL2 training, capture cap 16 to 32")
    pairs = defaultdict(dict)
    for row in data["full_rl2_steps"]:
        pairs[row["pair"]][row["max_capture_size"]] = row
    for pair, runs in pairs.items():
        before, after = runs[16], runs[32]
        rollout_reduction = 1 - after["rollout_ms"] / before["rollout_ms"]
        step_reduction = 1 - after["step_ms"] / before["step_ms"]
        print(f"  {pair}: rollout -{rollout_reduction:.2%}, step -{step_reduction:.2%}")

    with (RESULTS / "decode_tp_comparison.csv").open(encoding="utf-8-sig", newline="") as file:
        steps = list(csv.DictReader(file))
    assert [int(row["decode_step"]) for row in steps] == list(range(1, 49))
    assert all(row["batch_size"] == row["graph_capture_size"] == "32"
               and row["execution_path"] == "cuda_graph_replay" for row in steps)
    delta = [float(row["tp2_minus_tp1_ms"]) for row in steps]
    p95 = quantiles(delta, n=100, method="inclusive")[94]
    print("\nTP=2 minus TP=1, paired Graph GPU spans")
    print(f"  {sum(value > 0 for value in delta)}/{len(delta)} TP=2 steps slower")
    print(f"  difference median {median(delta):.3f} ms, p95 {p95:.3f} ms")

    print("\nOpen-loop burst, dual replicas")
    for group in ("dual_rr", "dual_least"):
        runs = [row for row in data["open_loop"]
                if row["layout"] == group and row["scenario"] == "burst"]
        rejects = [row["queue_full"] for row in runs]
        print(f"  {group}: queue-full rejects {min(rejects)}-{max(rejects)}")

    print("\nWeight switching")
    for row in data["weight_switch"]:
        print(f"  {row['strategy']}: no replica admitting {row['no_replicas_admitting_ms']:.3f} ms, "
              f"first v1 delivery {row['first_v1_delivery_ms']:.3f} ms")


if __name__ == "__main__":
    main()
