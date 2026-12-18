# Arc A770 with driver 32.0.101.9261: split-K on the 27B attention (+50% at 4K keys)

**Result (2026-12-14):** new Arc software is installed and the card reports
`32.0.101.9261` (was `32.0.101.9175`). The measured win of this round is **split-K
attention on the 24-head 27B**, which the `auto` rule used to leave off:

| 27B 5-trit, 28 GEMV parts | 2,049 keys | 4,097 keys |
|---|---:|---:|
| split 0 (old `auto`) | 79.18 ms/token (12.63 tok/s) | 106.27 ms (9.41 tok/s) |
| split 8 | 63.80 (15.67) | 70.65 (14.15) |
| **split 16 (new `auto`)** | **62.64 (15.96)** | **70.86 (14.11)** |
| split 24 | 63.03 (15.87) | - |
| split 32 | 63.03 (15.87) | 69.21 (14.45) |

K=16 is the best row at 2,049 keys and within 2.4% of K=32 at 4,097 keys, so
`_attn_split_auto` now returns 16 for 17 or more heads. That is **+26%** decode at
2K and **+50%** at 4K on the engine path. K=8, 12, 24 and 32 are all within 1.5%
at 2K, so the choice is not a knife edge.

Every row above is a median of 18 steps, three interleaved rounds in one process,
so host drift hits every arm the same number of times. Each arm's kernels are
rebuilt after the part cache is dropped.

## The served path, same day

`tools/arc_server_ab.py` through loopback uvicorn, one process per cell, one cold
request, pack `~/.kindi/packs/bonsai-2.5-27b-trit5`, 32 greedy tokens:

| cell | split | prompt tokens | cold TTFT s | decode tok/s | split calls | reply hash |
|---|---:|---:|---:|---:|---:|---|
| 2K | 0 | 2,295 | 152.25 | 13.10 | 0 | `a55082fa...` |
| 2K | **16** | 2,295 | **128.20** | **17.78** | 36,528 | `a55082fa...` |
| 4K | **16** | 4,580 | **269.83** | **15.60** | 73,536 | `d50370f8...` |

The 2K pair is the same-day A/B: **-15.8% TTFT** and **+35.7% decode**, the same
reply hash, so the served path gains what the engine gains. The 2K decode median
covers 3 tokens (the reply stops at EOS), so treat it as a rough number.

The 4K reply hash is the recorded 2026-12-11 hash of this pack and prompt
(`../2026-12-11-i7-8086k-arc-a770-speed-matrix/27b-5trit-4k.json`), so the split
path returns the same 32 tokens at 4,580 keys. Its TTFT is 269.83 s against that
page's 299.60 s and its decode 15.60 against 11.1. Note that today's K=0 control at
2K is **slower** than the recorded 121.03 s row (152.25 s), so the host is not in the
same state; the same-day pair, not the 2026-12-11 rows, is the speed evidence.

## Why attention was the target

`KINDI_INTEL_PROFILE=queue` on the 27B 5-trit, 2,049 keys, 3 timed steps (4 profiled steps
including the untimed rebuild step), per step. The first column is the split-0 profile taken before
the rule changed (the split-K negative case); the second is the same probe with the new split-16
default:

| kernel | ms/step, split 0 | ms/step, split 16 |
|---|---:|---:|
| `clEnqueueGemv` (`parts=28`) | 33.72 | 32.75 |
| attention (`AttnDecode` / `AttnSplit`+combine) | **23.39** | **7.81** |
| `clEnqueueNormFold` | 5.42 | 5.37 |
| `clEnqueueGdnDelta` | 2.79 | 2.80 |
| `clEnqueueSiluFold` / `GdnMixFold` / `SsmGatesConv` | 2.10 | 2.10 |
| `clEnqueueQkNormRope` / `Argmax` / `FoldResident` | 1.10 | 1.21 |
| total GPU events | 68.4 | **52.04** |
| wall (single arm, 6 timed steps) | 81.5 | **54.96** |

So split-K removes 15.6 ms of attention per step. The host residual (wall minus events) is 13.1 ms on
the split-0 profile and **2.9 ms** on the split-16 one; the difference is run state, not the split, so
treat both as estimates. The 2B is the clearer host case (`profile-2b-2k.json`, 2,049 keys, 6 timed
steps): wall **9.06 ms**, GPU events **7.69 ms**, so **1.37 ms (15%)** is host submission over 97 GEMV
launches and 49 norm folds per step.
The 27B has 16 attention layers out of 64, 24 heads, 4 K/V heads and head_dim 256.
One work-group per head left 24 groups on 32 cores, and each group walked every
key one lane at a time in its V pass. Splitting the key range fixes both: 384
groups at K=16 and a 16x shorter per-group V walk.

## The installed stack and the decode numbers

The Intel installer reports driver `32.0.101.9261`, Intel Graphics Software
`26.40.2803.3`, Intel CIP `2.4.11225` and oneAPI Level Zero SDK `1.34.0`; the engine
sees OpenCL 3.0 NEO on `Intel(R) Arc(TM) A770 Graphics`, 512 compute units, 2,400 MHz
and 64 KiB of local memory.

| item | value |
|---|---|
| Card | Intel Arc A770 16 GB |
| Driver | `32.0.101.9261`, 27.11.2026, `oem131.inf` (was `32.0.101.9175`) |
| oneAPI Level Zero | loader `ze_loader.dll` in System32; SDK 1.34.0 installed |
| CPU / OS | i7-8086K, 32 GB / Windows 10 19045, CPython 3.13.6 |

Resident decode, 8 greedy tokens, ctx 2,048, `intel-run --resident`, five fresh
processes each, after the install finished:

| pack | runs (tok/s) | median | recorded before the install |
|---|---|---:|---:|
| Bonsai 2 2B | 110.96, 102.99, 101.73, 101.50, 100.48 | **101.73** | 87.60 (2026-12-10) |
| Bonsai 2 9B | 40.68, 40.30, 41.09, 39.40, 40.77 | **40.68** | 38.50 (2026-12-10) |

That is **+16%** on the 2B and **+5.7%** on the 9B against the recorded rows. Treat
it as an observation, not a driver claim: the two rows are different days, and the
one 2B run taken while the installer was still working gave 87.39 tok/s. A
controlled test needs the old `32.0.101.9175` package back on this host, which is not
stored, so this page does not attribute the change to the driver.

## GEMV part sweep: no change

`KINDI_INTEL_PARTS` forces the phase split. Paired medians of 18 steps at 2,049
keys (`parts-sweep`, per-arm JSON in this folder):

| pack | 20 | 24 | 28 (default) | 30 | 32 | 36 | 40 | 48 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2B | 9.47 | 9.09 | - | - | 9.10 | - | 9.19 | - |
| 4B | - | 17.83 | 18.33 | 18.77 | **17.36** | 17.42 | 17.36 | - |
| 9B | 23.09 | 23.69 | 24.51 | 25.35 | **21.92** | 22.42 | 22.82 | 22.47 |
| 27B | 75.89 | **73.67** | 73.80 | - | 78.40 | - | 79.83 | - |

The 9B likes 32 (**-10.6%** against 28) and the 27B likes 24-28, so one global
number cannot serve both. The default stays 28: it is the 27B's best row, and a
width-keyed table would tune one pack against the others. The 2B is flat within 4%.

Measurements are in milliseconds per decode token.

## Files

- `split-27b-2k.json`, `split-27b-2k-k.json`: the 2K split sweeps (0/2/4/8 and 0/8/12/16/24/32).
- `split-27b-4k.json`, `split-27b-4k.log`: the 4K sweep (0/8/16/32) and its log.
- `parts-bonsai-*.json`: the part sweeps for the 2B, 4B, 9B and 27B at 2K.
- `parts-2b-2k.json`, `parts-9b-2k.json`: the first part sweeps (arms 16-40); the 2B
  table row's 16 and 20 arms come from the former.
- `profile-27b-2k.json`: the kernel profile behind the table above.
- `profile-2b-2k.json`: the 2B profile (wall 9.06 ms, events 7.69 ms at 2,049 keys).
- `gate-27b-split16.json`, `gate-27b-split16.log`: the CPU-oracle gate for K=16.
- `server-27b-5trit-2k.json`, `server-27b-5trit-2k-split0.json`, `server-27b-5trit-4k.json`:
  the served cells (K=16 at 2K, the same-day K=0 control, K=16 at 4K) and
  `server-27b-cells.log` for their start and exit times.
- `speed2-*.json`, `speed3-*.json`, `speed4-final-*.json`: the 2026-12-15/16 Arc
  decode speed pass paired sweeps, final profiles and regression records for 2B, 4B, 9B
  and 27B. This pass is ported into `main`: `KINDI_INTEL_ATTN_GROUPN` (default 1, 6-head
  groups), `KINDI_INTEL_GDN_SPLIT`/`KINDI_INTEL_GDN_ROWS` (default 4/4), raw fp16 GEMV
  scales and multi-work-group argmax.
- `perf_sweep.py`: the interleaved sweep tool (part arms, split arms, profile).
- `driver-decode-5runs.json`: the five-run 2B and 9B decode values, the device
  properties and the 87.39 tok/s run taken while the installer was still running.

## Limits

- One A770, one Windows host, one process per cell. Timings are diagnostic, not a
  support claim. The decode rows against the 2026-12-10 records are not a controlled
  A/B: the old driver package is not on this host to swap back.
- oneAPI Level Zero 1.34.0 is now installed, but the engine still runs OpenCL 3.0. A
  Level Zero path could cut the ~13 ms/step host submission and the 257 GEMV launches
  per 27B step; that needs a new backend, not a tuning change, and was not attempted.
- Split-K changes the summation order of the partial softmax. The CPU oracle gate
  covers that at 512 tokens; the 27B 4K row is timed, not re-verified token by token.
- The 27B 8K cell was not run, and the 4-trit 27B pack shares this geometry but was
  not measured; only the 5-trit pack and the 4-trit gate pack (512 tokens) ran.
- The 2K served decode median covers 3 tokens (EOS), so only its TTFT is a strong row.
- The part sweep's arms advance the K/V position between arms, so its token column
  is not an identity check; identity comes from `gate-27b-split16.json`.
