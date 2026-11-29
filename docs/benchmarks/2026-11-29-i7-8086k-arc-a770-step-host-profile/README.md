# Arc A770: where a 27B decode step's 225 ms actually goes

Host: i7-8086K, Windows 10, 12 cores, Python 3.13. Card: Intel(R) Arc(TM) A770 Graphics,
driver 32.0.101.9175, OpenCL C 1.2. Date: 2026-11-29. Branch `merge/upstream-0.8.0`.

Two external audit reports read the 2026-11-29 phase table as "1959 enqueues at ~0.1 ms of
host cost each is ~200 ms, 85% of the step, so the persistent work-list GEMV is the lever".
That number was never measured - the phase table's own rows sum to 458 ms for a 233.7 ms step,
because `read` timers include the device work they wait for. This page measures the host cost
directly and prices the candidate fixes.

## Per-enqueue cost

`enqueue-probe.txt`: one trivial kernel, one in-order queue, no pack.

| probe | measured |
|---|---:|
| kernel submit | **0.0183 ms/launch** |
| blocking read (queue drained) | 0.3023 ms/read at depth 200, 0.7089 ms/read at depth 1000 |
| single launch + finish | 0.1624 ms |

So 1959 enqueues cost about 1959 x 0.0183 = 35.9 ms of host submit time, not ~200 ms.

## Where the step's time goes

`step-profile.txt`: nesting-aware wrappers (a call's time minus its wrapped children) over the
27B step, 3 timed steps, `224.6 ms/step wall`.

| phase | ms/step | calls/step | reading |
|---|---:|---:|---|
| `read` | 96.9 ms/step | 192 | queue drains; carries the device work, not host overhead |
| `write` | 23.1 ms/step | 193 | host uploads of the residual / layer vectors, 0.12 ms each |
| `_attn` | 22.5 ms/step | 16 | host attention math (RMS/RoPE/scores/softmax) |
| `launch_submit` | 22.4 ms/step | 1525 | 0.0147 ms per enqueue |
| `_gemv_queue` | 19.7 ms/step | 401 | ctypes argument setup per GEMV, 0.049 ms each |
| other layer math | 39.4 ms/step | | `_gdn`, `_norm_fold`, `_ffn`, argmax, embed, step |

The two "launch" rows together are 42.1 ms/step, and the 193 uploads are another 23.1 ms/step.
Neither is 200 ms, and the GEMV stream itself is 41.6 ms against the card's 49.88 ms weight
floor (2026-11-29 phase-split page), so it is not the wall either.

**The persistent work-list GEMV is not a whole-step lever.** `pack_gemv_persist` runs one work
list over many tensors that share *one* input row; in decode every layer's GEMV has its own
folded input from that layer's norm, so a whole-step work list cannot exist. It can merge only
a layer's same-input group (qkv+gate, q/k/v, FFN gate+up), which removes about 4 launches per
layer - 0.06 ms at the measured submit cost.

**Measured since, and rejected:** grouping those matrices into one `pack_gemv_persist` launch per
phase is token-exact but takes the 27B from 241.70 to 330.63 ms/step (+36.8%) and the 2B from
65.82 to 75.96 (+15.4%): the persistent kernel is `parts=1`, so a group gets `rows/8` work-items
that each walk all 40 phases, against the phase split's `(rows/4) x 40` grid. The launch saving is
~6 ms; the device cost is ~95 ms. Details:
[priced and reverted](../2026-11-29-i7-8086k-arc-a770-step-persist-gemv/README.md).

## Device attention, re-tested

The device attention path was rejected as a wash in the 2026-11-27 page, before the
`CL_DEVICE_EXTENSIONS` fix made the half8 K/V loads live. `attn-ab.txt` re-runs it:

| context | default (host) | split device | fused device |
|---|---:|---:|---:|
| pos 5 | 221.343 ms/step | 209.066 ms/step | **201.916 ms/step** |
| pos 150 | 301.104 ms/step | 309.031 ms/step | **290.630 ms/step** |
| pos 400 | **328.501 ms/step** | - | 391.117 ms/step |

Fused wins 9% at short context, is a wash at 150 and loses 19% at 400, because the fused
kernel's one work-group serialises the K/V scan over `pos`. The default therefore stays host
attention; the earlier "66% slower at 1050 tokens" note is directionally right but was not the
whole story.

## The defect this found

The device-attention kernels *read* `Kdev`/`Vdev`, but both were allocated `CL_MEM_WRITE_ONLY`.
In OpenCL 1.2 that is undefined behaviour, and the fused path hit it: a 400-token run ended
with the Intel driver's `Abort was called at 58 line in file:` and no report (400-token prompt). `intel_step.py`
now allocates the K/V cache `READ_WRITE` whenever the device attention path is selected and
keeps the cheap `WRITE_ONLY` allocation for the default host path, which never runs a kernel
over K/V. The same command now completes (391.117 ms/step, tokens unchanged).

The other one-sided flags (`h`, `xp`, `cs`, `gb`, `gg`, `outn`, the GEMV outputs) are read by
kernels too and are formally the same violation; a blanket change to `READ_WRITE` cost
220 -> 565 ms/step on this driver in one run, so they are left as they are and the measured
fast path is kept. That is a documented driver quirk, not a correctness argument.

## What this is not

- Not a support claim (Windows, OpenCL C, no `libksycl.so`, no `KINDI_DEVICE=intel`).
- Not an end-to-end win: the only code change is the K/V access flag for the opt-in device
  attention path; the default step is unchanged at ~221-226 ms/step.
- Not a measurement of the 2B; its step is unchanged at 59.976 ms/step in the same window.
