# Rollout Performance Profiling for RL2 + SGLang

Profiling scripts, reproducible measurements and write-ups for the RL2 rollout stage with SGLang.
The measurements in `results/` were collected on a 2x RTX 4090 machine with Linux, CUDA GPUs,
Qwen2.5-0.5B-Instruct, RL2 at commit `9161ede` and SGLang 0.5.3.post3.

## What we measure

| Experiment | Observation |
|---|---|
| CUDA Graph fallback | With a fixed budget of 1,536 output tokens per batch, 8 groups produce an active decode batch of 32, which exceeds a capture cap of 16 and silently falls back to eager. Raising the cap to 32 restores graph replay and cuts the median batch time from **825.045 ms** to **162.801 ms**. |
| Full RL2 training re-test | In two paired single-step A/B comparisons (cap 16 vs 32, order reversed), rollout time drops **57.8%-60.0%** and the full training step gets **8.9%-9.3%** shorter. |
| TP=1 vs TP=2 attribution | Over the first 48 decode steps of a fixed batch of 32, TP=2 is slower than TP=1 in every paired step; the median paired difference of the Graph GPU execution span is **2.210 ms**. At step 10 the tail segment that contains an AllGather is **1.129 ms** longer on TP=2, about half of that step's total difference. |
| Open-loop torrent and weight switching | Choosing the replica with the fewest pending requests instead of round-robin lowers queue-full rejections from **14-15 groups** to **0-4 groups**. When the old version is still allowed to admit requests during a rolling switch, the interval with no replica admitting drops from about **718-729 ms** to **0 ms**. |

```mermaid
flowchart LR
    A["Group concurrency 4 -> 8"] --> B["Active decode batch 16 -> 32"]
    B --> C["Exceeds captured graph size, falls back to eager"]
    C --> D["Raise max capture size to 32, replay resumes"]
    D --> E["Re-test rollout and full step inside RL2"]
```

## Applying this to RL2

RL2 starts SGLang workers with `rollout.server_args` (see `RL2/trainer/config/ppo.yaml`) and
schedules all rollout groups concurrently. The peak decode batch that reaches a single SGLang
worker therefore scales with the rollout concurrency. If it is larger than the largest batch
size SGLang captured a CUDA Graph for (`--cuda-graph-max-bs`, i.e.
`rollout.server_args.cuda_graph_max_bs`), decode silently leaves graph replay and runs eagerly,
which is easy to miss in logs and can dominate rollout time.

Checklist when rollout looks slower than expected:

1. Estimate the peak number of concurrent sequences per SGLang worker
   (`prompts_per_rollout x responses_per_prompt`, spread across the rollout workers).
2. Make sure SGLang captures graphs up to that batch size (`--cuda-graph-max-bs`), or reduce
   the concurrency per worker accordingly. Memory for the captured graphs still has to fit.
3. Confirm the execution path with an SGLang forward event / Nsight trace, or run the fixed-load
   probe below and compare the two capture caps.

The fixed-load probe reproduces the effect without a full training run. With the model on
local disk, run from the repository root:

```bash
mkdir -p runs
python tools/rollout_perf/experiments/probe_rollout.py /path/to/model tools/rollout_perf/experiments/prompts.json runs/cap16 --graph-max-bs 16
python tools/rollout_perf/experiments/probe_rollout.py /path/to/model tools/rollout_perf/experiments/prompts.json runs/cap8 --graph-max-bs 8
python tools/rollout_perf/experiments/probe_rollout.py /path/to/model tools/rollout_perf/experiments/prompts.json runs/cap32 --graph-max-bs 32
python tools/rollout_perf/experiments/probe_rollout.py /path/to/model tools/rollout_perf/experiments/prompts.json runs/cap16-repeat --graph-max-bs 16
```

The probe launches SGLang on localhost, warms up, then alternates 4-group and 8-group batches.
It saves per-request token counts, group timelines and server queue metrics. The replay/eager
column in the write-up comes from SGLang forward events recorded in the original runs; the
public probe measures load and end-to-end latency.

## Verify the numbers on CPU

Both scripts need only the Python standard library:

```bash
python tools/rollout_perf/scripts/summarize_results.py
python tools/rollout_perf/scripts/analyze_timeline.py tools/rollout_perf/results/example_timeline.txt
```

## Contents

- `docs/experiments.md`: experiment design, measurement definitions and re-test instructions.
- `experiments/probe_rollout.py`, `experiments/prompts.json`: GPU fixed-load probe and the 8 prompts.
- `scripts/summarize_results.py`: recomputes the reported comparisons from `results/recorded_benchmarks.json`.
- `scripts/analyze_timeline.py`: reconstructs one RL2 smoke step from monotonic log markers.
- `scripts/first_batch_graph_steps.sql`: extracts per-step Graph GPU spans from an Nsight Systems SQLite export.
- `results/recorded_benchmarks.json`: raw trial records for the fixed-load probe, full training A/B, open-loop and weight-switch runs.
- `results/decode_tp_comparison.csv`: 48 aligned TP=1 / TP=2 decode steps.
- `results/example_timeline.txt`: a sample RL2 smoke-step log.

## Scope and caveats

Graph execution, router choice and weight switching were verified in separate experiments; their
gains are not additive and a combined configuration needs to be measured on its own.
TP=1 vs TP=2 attribution comes from Nsight Systems traces and applies to the measured timeline.
Open-loop and weight-switch results depend on the dual-replica layout, shared GPUs and the
policy that lets the old version keep admitting requests.
