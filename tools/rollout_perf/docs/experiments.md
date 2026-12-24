# Experiment Design and Metrics

All commands below are run from the repository root.

## CUDA Graph mechanism

A batch contains 8 prompts, each group sends 4 requests concurrently and every request generates
exactly 48 tokens, for 1,536 output tokens in total. For each capture configuration we alternate
between 4 groups and 8 groups, 6 trials per cell. We first measure the baseline with a capture
cap of 16, then lower it to 8 as a reverse check, raise it to 32 to verify that replay resumes,
and finally repeat the baseline cap.

| Order | Capture cap | Path with 4 groups | Path with 8 groups | Median, 4 groups | Median, 8 groups |
|---|---:|---|---|---:|---:|
| baseline | 16 | replay | eager | 283.433 ms | 825.045 ms |
| lower cap | 8 | eager | eager | 1,602.148 ms | 853.668 ms |
| raise cap | 32 | replay | replay | 278.336 ms | 162.801 ms |
| baseline repeat | 16 | replay | eager | 287.808 ms | 873.611 ms |

Timestamps are recorded before a group becomes ready, including entering the concurrency slot,
sending the requests and the last response arriving. SGLang forward events record the actual
batch size, the captured size it matches and whether it replays. The batch time reported by the
probe spans from submitting the workload to all groups becoming ready; capture and warm-up are
handled separately.

### Re-measuring the batch time

Environment: Linux, NVIDIA CUDA GPU; the original runs used SGLang 0.5.3.post3. Prepare a local
Qwen2.5-0.5B-Instruct model and an environment where SGLang starts normally, then run from the
repository root:

```bash
mkdir -p runs
python tools/rollout_perf/experiments/probe_rollout.py /path/to/model tools/rollout_perf/experiments/prompts.json runs/cap16 --graph-max-bs 16
python tools/rollout_perf/experiments/probe_rollout.py /path/to/model tools/rollout_perf/experiments/prompts.json runs/cap8 --graph-max-bs 8
python tools/rollout_perf/experiments/probe_rollout.py /path/to/model tools/rollout_perf/experiments/prompts.json runs/cap32 --graph-max-bs 32
python tools/rollout_perf/experiments/probe_rollout.py /path/to/model tools/rollout_perf/experiments/prompts.json runs/cap16-repeat --graph-max-bs 16
```

The probe starts SGLang on loopback, warms it up, then alternates 4-group and 8-group
concurrency and saves the token count of each generation, the group timeline and the server queue
metrics. The public probe is for re-measuring workload and latency. The replay path in the table
comes from extra SGLang forward events recorded in the original experiment.

## Full training re-test

Initial weights, prompts and 8-group concurrency are fixed; capture cap 16 is A and 32 is B.
We run one paired single-step experiment in A->B order and one in B->A order. Each run records
rollout, actor update, weight sync and the full step. Full training keeps natural sampling, so
the actual number of output tokens differs slightly between runs.

## TP comparison and Nsight

We compare TP=1 on one GPU, TP=2 with two GPUs and two TP=1 replicas on two GPUs. Without the
profiler, a fixed 1,536 output tokens and 8-group concurrency are used, and layout differences
are measured by the time until the whole batch is collected. Single GPU vs TP=2 is then compared
in depth with Nsight Systems.

The first measured batch is located with NVTX markers, and `cudaGraphLaunch` is linked to GPU
kernels by correlation ID. In the 48 aligned steps both the actual decode batch and the captured
Graph size are 32. For TP=2 the execution span of each step is computed from the earliest kernel
start to the latest kernel end across the two GPUs.

At step 10 the single-GPU span is **1.936392 ms** and the dual-GPU span is **4.184064 ms**.
Aligning the tail segment on the last CUTLASS GEMM gives **0.319457 ms** for one GPU and
**1.448480 ms** for two GPUs. The dual-GPU GEMM runs about **0.154 ms** less, followed by an
AllGather of about **1.275 ms**. The net tail difference is **1.129023 ms**, and the remaining
**1.118649 ms** sits before the GEMM starts. The AllGather residency includes possible
synchronization and waiting; tail attribution of one step applies to that timeline.

The timestamps in `decode_tp_comparison.csv` are relative milliseconds within each report.
Different reports are aligned by decode step. The SQL targets an Nsight SQLite export that has
the `RL2_MEASURED_BATCH_1` NVTX marker and traced graph nodes.

## Continuous arrival and rolling switch

- The open-loop test replays a fixed arrival trace. In the two-replica comparison, each burst
  scenario submits 254 groups, 4 responses per group. Both routers choose a replica per group;
  the difference is round-robin vs picking the replica with the fewest pending requests. The
  report window covers goodput, P95 of completed groups and rejections.
- The weight-switch probe distinguishes `v0` from `v1` by changing a small part of one weight
  tensor. It compares switching all replicas at once with a rolling switch and verifies
  per-group consistency by the version returned with each response. In one paired run, the
  interval with no replica admitting drops from 729.081 ms to 0 ms, and the first `v1` group is
  delayed from 857.449 ms to 995.303 ms. Shared GPUs, the dual-replica topology and letting the
  old version keep admitting are the conditions of this measurement set.
- Graph execution, routing and switching are validated in separate experiments. They provide a
  basis for choosing a configuration; the combined gains of the three changes have to be
  verified separately.
