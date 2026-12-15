# Bonsai 2.5 27B 5-trit resident decode on the Arc A770: 20.08 -> 24.85 tok/s by submitting each layer (2026-12-11)

**Result:** the 5-trit 27B resident step on the A770 now measures **24.85 tok/s** (median of
24.85 / 24.88 / 24.85), **40.21 ms/token** (median step), against **20.08 tok/s** (20.08 /
20.13 / 20.05, 49.71 ms/token median) on the same tree, pack, prompt and context: **1.238x
(+23.7%)** by the decode numbers, 1.236x by the median step time.  Every run has the same
**645 enqueues** per step and the same tokens `[11751, 13, 248046]` (` Paris.<|im_end|>`).

## The bottleneck

The profile sums the GPU event times to **35.78 ms/pass** in the baseline, but its wall is
**52.97 ms/pass** (mean of 52.61 / 52.48 / 53.82), and the unprofiled baseline is 49.79 ms
(mean of the nine steps).  No `clFlush` call existed anywhere in `kindi/`, so every one of the
step's 645 kernels and writes went into the driver's buffer and the first submission came only
with the final blocking read: Python built the whole step before the card ran any of it.  Host
submission time was not separately timed; the wall-minus-events residual is the observation
(17.2 ms profiled, 3.5 ms after the change).

## The change

- `kindi/intel_cl.py` binds `clFlush` beside `clFinish`.
- `kindi/intel_step.py` `_Device.flush()` calls it and checks the return code.
- `_step_resident` calls `flush()` after each layer's work: the driver starts layer L while
  Python queues layer L+1.  `clFlush` never waits; the existing blocking read still drains the
  queue, so no other ordering or synchronization changes.

No kernel, kernel argument, launch shape, arithmetic or read changes: the only new call is a
non-blocking submission.  That is why token equality is the correctness gate here; a
teacher-forced logits comparison is not needed to separate the two trees' arithmetic.

## Short-context decode

`python -m kindi intel-run --resident --pack ~/.kindi/packs/bonsai-2.5-27b-trit5 --prompt
"The capital of France is" --tokens 8 --ctx 2048 --device-name Arc --json`, three separate
processes before and after the change.

| Arm | Run 1 | Run 2 | Run 3 | Median | Step ms (median) | Enqueues | Tokens |
|---|---:|---:|---:|---:|---:|---:|---|
| before (no flush) | 20.08 | 20.13 | 20.05 | **20.08** | 49.71 | 645 | `[11751, 13, 248046]` |
| after (flush per layer) | 24.85 | 24.88 | 24.85 | **24.85** | 40.21 | 645 | same |

Per-run steps: before 49.71/49.43/50.29, 49.44/49.25/50.36, 49.81/49.41/50.42 (mean 49.79);
after 40.23/40.25/40.23, 40.16/40.16/40.28, 40.13/40.21/40.37 (mean 40.22).  `24.85 / 20.08 =
1.238x` by decode tok/s, and `49.71 / 40.21 = 1.236x` by median step time.  Raw outputs: [`baseline-r1.json`](baseline-r1.json),
[`baseline-r2.json`](baseline-r2.json), [`baseline-r3.json`](baseline-r3.json),
[`flush-r1.json`](flush-r1.json), [`flush-r2.json`](flush-r2.json),
[`flush-r3.json`](flush-r3.json).

## Where the 17.2 ms went

`KINDI_INTEL_PROFILE=queue` on the fixed tree ([`profile-flush.json`](profile-flush.json)):
24.76 tok/s profiled, steps 40.38/40.34/40.45 ms (mean 40.39, about 0.17 ms/pass slower than
the unprofiled mean), **36.85 ms/pass** of GPU events.  Like for like, the profiled wall falls
**52.97 -> 40.39 ms/pass** and the wall-minus-events residual falls **17.2 -> 3.5 ms/pass**;
the residual is consistent with the 645 launches' host cost and the first layer's start
latency, not idle GPU time.  The event ranking is unchanged and GEMV still dominates: GEMV
25.51 (69%), NormFold 5.40, GdnDelta 2.77, SiluFold 0.82, GdnMixFold 0.68, SsmGatesConv 0.59,
QkNormRope 0.47, AttnDecode 0.24, FoldResident 0.20, Argmax 0.17 ms/pass.

## Hardware and tree

| Part | Value |
|---|---|
| Card | Intel Arc A770 16 GB, driver `32.0.101.9175`, OpenCL 3.0 platform (OpenCL C 1.2) |
| CPU / RAM | Intel Core i7-8086K (6 cores / 12 threads) / 32 GB |
| OS / Python | Windows 10 build 19045 / CPython 3.13.6 |
| Tree | `f2e5421` plus the uncommitted flush change (this page's runs); the baseline is the same working tree without the `_step_resident` flush call |
| Pack | `~/.kindi/packs/bonsai-2.5-27b-trit5` (5-trit, 64 layers, D 5120) |
| Prompt / context | `The capital of France is`, 8 tokens, ctx 2,048 |

## Checks

- `python -m pytest tests/test_intel_step.py tests/test_intel_layer.py tests/test_intel_cl.py -q`:
  after adding `clFlush` to the smoke loader's fake API, all collected tests pass (two new
tests cover the flush call with its return-code and released-queue checks, and one flush
after each layer).
- `python tools/check_claims.py` and `tests/test_claims.py` pass.  This page is not cited
  by the nine gated docs, so it has no claim file yet: the claims gate only accepts
  evidence that git tracks, and this run is uncommitted by request.

## Not verified

- One card, one prompt, one pack and one context; no second host or drive.
- The server path shares `_step_resident`, but no server request was re-run here.
- No teacher-forced logits comparison: no arithmetic, kernel or argument changed.
- No llama.cpp control on this prompt; the 30 tok/s usable floor is still not met (24.85 is
  21% short).
