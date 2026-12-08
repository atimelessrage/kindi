# Qwen4 Arc GEMV: remove the redundant `clFinish` (2026-12-07)

This page records a measured change to `kindi/intel_q5k.py`. `Q5KMatVec.matmul` used to
enqueue its GEMV, call `clFinish`, and then call `clEnqueueReadBuffer` with
`blocking_read=CL_TRUE`. The blocking read already waits for every preceding command, so
the `clFinish` was a second host round trip on every Q4_K/IQ4_XS/Q5_K/Q6_K matvec. Qwen4's
40-layer decode makes 960 of them per token.

## Host and model

- Intel Arc A770 16 GB, Windows; i7-8086K, 32 GB host RAM.
- `Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` + shard 2, 40 main layers, `hot_gb=10`.
- Reference path only: the routed experts run on the A770; dense, attention, the shared
  expert and the PLE table stay on the host. `KINDI_ROWS_PREFETCH=0`.

## Command

```bash
KINDI_ROWS_PREFETCH=0 python tools/qwen4_arc_reference.py \
  --model T:/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
  --device Arc --ids 760,6511,314,9338,369 --n-new 2 --hot-gb 10 --json

KINDI_ROWS_PREFETCH=0 python tools/qwen4_arc_finish_ab.py \
  --model T:/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
  --device Arc --ids 760,6511,314,9338,369 --n-new 8 --hot-gb 10 --runs 3
```

The clean A/B kept the final tree and loaded the model once: a warmup generation filled the
host weight cache and the expert hot set, then the same 5-id prompt and 8 greedy tokens were
run with a legacy arm that calls `clFinish` immediately before the blocking read and with
the current arm that does not. The model, hot set, prompt, ids and output were identical.
The exact rows are in `ab.jsonl`; the reference command is the separate cold/fresh-process
check, not the A/B table.
`ab_summary.json` is the tracked stable-median summary derived from those rows; `tests/test_claims.py`
recomputes it from `ab.jsonl` so the claim cannot outlive a raw rerun.

## Result

| same-tree warm run | legacy finish: median decode | current: median decode |
|---|---:|---:|
| 0 | 1.002 s (first after warm-up) | 0.735 s |
| 1 (current first) | 0.845 s | 0.722 s |
| 2 | 0.841 s | 0.732 s |
| **stable median** | **0.843 s** | **0.732 s** |

- **~13.2% lower decode time** in the order-balanced stable warm runs (0.843 -> 0.732 s);
  the first post-warmup legacy run is 1.002 s, so report about **13%**, not one exact number.
- Same generated ids in every run: `[11751, 13, 561, 6511, 314, 9564, 369, 19241]`.
- Warm prompt time is ~1.6-2.0 s; a fresh process with cold expert uploads still takes
  ~21.7-21.9 s for the five-token prompt from the model file. The fresh-process cold path
  is not used as the speed claim because it is dominated by uploads, not the finish.
- The focused Arc suites (`test_intel_q5k`, `test_intel_q4k`, `test_intel_iq4xs`,
  `test_intel_q6k`, `test_qwen4exp_arc`) pass: **57 passed**. One device test makes
  `matmul` fail if it calls `_finish` again before its blocking read; a fake parametrized
  test injects a read failure and asserts enqueue -> finish -> release order (including a
  failing best-effort drain); a helper test pins `blocking=1`.

## Why this is not the 20-25 tok/s target

The change removes a host synchronization; it does not move the reference's remaining
work. A `cProfile` run of the same command is dominated by host-side quantized-weight
decode and fp32 matmuls (`qwen4exp_quant._q6k`, `_q8_0`, `torch`), plus expert uploads
from the model file; the Arc expert calls are a minority of the step. The measured
reference is still about **1.3-1.4 tok/s warm**, roughly 15x below the Qwen4 20-25 tok/s target.
Reaching that target needs the dense matrices, attention, shared expert and PLE path in a
real Arc engine, not this host reference. The same applies to the 450 tok/s prefill target:
this run's prompt is ~21.7 s for five tokens and is dominated by cold expert uploads and
host dense work.

Bonsai 2.5 27B was not re-measured in this pass; its recorded 5-trit resident result
remains **18.17 tok/s decode** (55.025 ms/token; see
`docs/benchmarks/2026-12-07-i7-8086k-arc-a770-5trit-speedup/`). The redundant-finish
change is in the Qwen4/Dory Q5K-family GEMV, not the Bonsai step kernels.
