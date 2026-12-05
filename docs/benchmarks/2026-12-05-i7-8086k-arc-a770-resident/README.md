# Arc A770: resident decode, official 0.9.0 comparison, and the 80% gap (2026-12-05)

Status: **measured**. This is a decode probe on one Windows A770, not an Intel support claim and not
an M3 pass. The resident path is opt-in (`--resident` or `KINDI_INTEL_RESIDENT=1`); the default Arc
step and the server path are unchanged.

## Environment

- Intel Arc A770 16 GB, OpenCL 3.0 NEO driver 32.0.101.9175, 15,932 MiB, 4,095 MiB max allocation.
- Windows 11 test rig, i7-8086K, Python 3.13.
- Packs: released dense Bonsai 2 2B/4B/9B and Bonsai 2.5 27B.
- Prompt: `The capital of France is`, greedy decode, one process per row, eight generated tokens.

## What changed

The default Arc step keeps the residual stream `h` on the host: every layer reads `h` back, adds the
block output in numpy, and uploads the next `h`. On the 27B that is 64 read/add/write round trips per
token. The resident path:

- keeps `h` on the card, folds the pending block output into it inside `rms_sum` (`add == 2`), and
  never reads it inside the layer loop;
- keeps the GDN convolution and recurrent `M` state on the card (already true in the default device
  path) and writes the GDN mix directly into the fold input;
- keeps the attention K/V cache on the card and uses the device attention kernels;
- only writes the embedding row in and reads the final logits row (or the argmax) out.

The 27B's block output is applied at the next layer's norm, not with a separate `residual_add`
launch. The final block output is applied before the head. The default path and `ArcEngine` keep host
attention and host K/V; the server refuses `KINDI_INTEL_RESIDENT=1` rather than silently losing its
saved-opening cache, and the resident loop refuses the host `GATES`/`DELTA`/`ATTN` fallbacks it
cannot use.

### Why the PR looks Python-only

The Arc PR contains no `.cl`, `.spv` or production C++ backend file, so a file listing looks like
Python. The arithmetic is not interpreted: `kindi/intel_step.py`, `intel_layer.py` and `intel_pack.py`
hold OpenCL C kernel source strings, and `kindi/intel_cl.py` passes them to
`clCreateProgramWithSource` / `clBuildProgram`; the Intel driver compiles them to device code when the
probe starts. `tools/intel_sycl_vecadd.cpp` is a SYCL smoke probe, not the selected backend. The CUDA
path also has a large Python host; the difference is packaging and AOT compilation, not whether the
dot products run on the card. A compiled host would remove the measured ~22 ms/token of submit and
GEMV setup, but the 47 ms GEMV and 79 ms of device work would remain. DPAS/SYCL kernels are the right
next step for prefill and batched verification; they do not replace the batch-1 decode loop.

## 1. Decode

Command shape:

```text
python -m kindi intel-run --pack <PACK> --prompt "The capital of France is" \
  --tokens 8 --device-name Arc --json            # default
python -m kindi intel-run --resident --pack <PACK> ... --json   # resident
```

| pack | default ms/token | resident ms/token | speedup | default tok/s | resident tok/s | enqueues (default -> resident) |
|---|---:|---:|---:|---:|---:|---:|
| Bonsai 2 2B | 58.928 | 34.121 | 1.73x | 16.97 | 29.31 | 739 -> 577 |
| Bonsai 2 4B | 86.492 | 48.223 | 1.79x | 11.56 | 20.74 | 983 -> 767 |
| Bonsai 2 9B | 97.838 | 59.276 | 1.65x | 10.22 | 16.87 | 983 -> 767 |
| Bonsai 2.5 27B | 218.517 | 126.002 | 1.73x | 4.58 | 7.94 | 1,959 -> 1,527 |

These are single runs, not medians of repeated process launches; the earlier 27B default measurement
on this host was 213.8-240.6 ms/token, so the 218.5 ms row is in the established range. The resident row is 126.0 ms with the split attention kernel and
125.8 ms with `KINDI_INTEL_ATTN_FUSED=1`: fused attention is inside the noise here.

The resident path removes **22% of the enqueues** on every pack (162-432 fewer launches per token),
and with them the per-layer blocking reads and residual uploads. That is the whole gain: the GEMV
kernels and the weight bytes are unchanged.

## 2. Correctness

The resident path is not a new arithmetic path; it changes where `h` lives and when the pending block
output is added. The gates:

- `tests/test_intel_step.py::test_resident_live_matches_default` (live, 2B): default and resident
  teacher-forced runs produce the same token and the same logits argmax.
- 27B `intel-step --resident` with `KINDI_INTEL_ARGMAX=0`, two teacher-forced steps:

```text
step 0: tok 31823, got 9624, ref 9624, match true, max |dlogit| 7.01e-05, 142.684 ms
step 1: tok  9624, got  271, ref  271, match true, max |dlogit| 1.109e-04, 130.658 ms
```

Both tokens are exact against `kindi.cpu.Engine`; the largest logit difference is 1.1e-4. That is
the same order as the default path's 2.6e-4 2B gate and is not a token-changing drift.

A one-block debug check (one GDN layer followed by its FFN, with the pending residual applied at the
next norm) matched the host path at **max abs 1.79e-07** before the full run.

## 3. Official 0.9.0 comparison

The request named a 16 GB A770 against "similar" cards. Two caveats come before the table: the A770
rows here are **Bonsai 2.5 27B**, while the v0.9.0 27B rows are **Ternary-Bonsai-2-27B**, and the three
references below are not one execution path (the 4060 Ti row is the **8 GB tensor-core** card, not a
plain 16 GB card). Treat the 30.7 tok/s mean as an orientation target, not a single official average.
The listed numbers are not one benchmark set:

| card | official v0.9.0 27B row | what it actually is |
|---|---|---|
| Tesla P100 16 GB | **36.0 tok/s at 512**, 34.6 at 8K | the only first-party 16 GB 27B row in `v0.9.0:docs/CARDS.md`; the V100 16 GB row at 48.2 is a user report at 10K |
| RTX 3060 12 GB | **60.6 tok/s at 512**, 73.5 at 8K | **with the 2B draft model**, not plain 27B decode; v0.9.0 has no plain 3060 27B row |
| RTX 2060 12 GB | **164 tok/s** | **Nemotron Lightning 30B-A3B**, a 30B MoE, not 27B dense; no 27B 2060 row |
| RTX 4060 Ti | **no speed row** | v0.9.0 says the RTX 40/50 family passes `kindi verify`; no numbers |

The current `docs/CARDS.md` (after v0.9.0) adds two useful rows, but they are not v0.9.0:

- RTX 3060 12 GB, **41.1 tok/s plain**, 60.6 with the 2B draft.
- RTX 4060 Ti **8 GB**, 38.1 tok/s median (tensor-core path), 33.9 at 24K. This is the **8 GB** card,
  not the 16 GB card named in the comparison; the 16 GB variant has no listed speed row.

So there is no official v0.9.0 "average of the listed cards" for 27B. The defensible targets are:

| reference | 27B tok/s | A770 resident | A770 % | 80% target | gap to target |
|---|---:|---:|---:|---:|---:|
| Tesla P100 16 GB (v0.9.0) | 36.0 | 7.94 | 22.1% | 28.8 | 3.63x |
| RTX 3060 12 GB plain (current main) | 41.1 | 7.94 | 19.3% | 32.9 | 4.14x |
| RTX 4060 Ti 8 GB (current main) | 38.1 | 7.94 | 20.8% | 30.5 | 3.84x |
| mixed mean (orientation only) | 38.4 | 7.94 | 20.7% | 30.7 | 3.87x |

The A770 has 560 GB/s against the P100's 732 GB/s. At the P100's **efficiency** (36 tok/s / 732 GB/s)
the A770 would reach about **27.5 tok/s**, slightly below the 80% row. The 30.7 tok/s mean target
therefore asks the A770 to be a little **more efficient per byte than the P100**, not merely equal to
it. The 3060 target is much easier on paper: 32.9 tok/s is 288 GB/s effective, 51% of the A770's
560 GB/s.

For the smaller packs the only official v0.9.0 rows covering all three sizes are the 4 GB Quadro
K1200 (the K420 has 2B/4B rows but no 9B), which is not a like-for-like card; they are useful only as
a model-scaling check:

| pack | A770 resident tok/s | K1200 exact-head tok/s (v0.9.0) | A770 % | 80% target |
|---|---:|---:|---:|---:|
| 2B | 29.31 | 71.6 | 40.9% | 57.3 |
| 4B | 20.74 | 35.0 | 59.3% | 28.0 |
| 9B | 16.87 | 20.7 | 81.5% | 16.6 |

Only the 9B/K1200 row is at 80%, and the K1200 is a 4 GB Maxwell card, not a comparable target. The
27B rows are the ones that matter for the A770's 16 GB class.

## 4. Where the 126 ms goes, and what the target requires

The measured component floor is in `docs/INTEL-ARC-KERNELS.md`: 401 dependent ternary GEMV launches
cost **47.4 ms/token** (21 tok/s) before the roughly 500 small launches and the layer math; the raw
weight stream is 12.1 ms at 560 GB/s, 17.7 ms at the measured 385 GB/s read ceiling, and the pack
layout reads at 405 GB/s with the decode removed. The resident path leaves the GEMV shapes and bytes
alone, so the 126 ms is still roughly **47 ms GEMV + 79 ms of small kernels, attention, GDN state
updates, fold/norm and enqueue latency**.

A 30.7 tok/s target is **32.6 ms/token**. Even a zero-cost non-GEMV path would need the GEMV work to
fall below 32.6 ms, and the current 47.4 ms is launch/shape overhead rather than bandwidth. The
`INTEL-ARC-KERNELS.md` projection of 30-33 tok/s assumes **4 launches per layer**, not a smaller
Python loop. The required work is:

1. **5-trit packing (base-3, 5 trits/byte).** The Arc pack stores 4 trits/byte (2 bits/trit). Five
   trits fit in a byte (3^5 = 243 < 256), which is 20% fewer weight bytes; the CUDA path already uses
   this for some cards. On the 27B that is about 1.36 GB less to stream per token. It does not reach
   30 tok/s by itself, but it is the only remaining pure-bandwidth win, and it is a converter + GEMV
   decode change, not an INT4 model change.
2. **Launch fusion.** Fuse `silu(gate)*up` with the fold, `gdn_mix` with the fold, and the remaining
   norm/residual pairs; then move from 1,527 launches to the 4-per-layer shape the projection assumes.
   The resident path already removed 432 of 1,959, but 1,527 is still ~6x the 256-launch projection
   (about 24 launches per layer).
3. **GEMV decode work.** The pack layout reads at 405 GB/s with `TRI_DOT` deleted; about 8 ms of the
   26.3 ms one-launch path is the 4-trit decode. A 5-trit decoder must not add more than it saves.
4. **Attention/state kernels.** The 16 attention layers and 48 GDN layers are the bulk of the 79 ms.
   The fused attention variant is already token-identical and is not faster at this context (125.8 vs
   126.0 ms), so the next step is fewer kernels per layer, not another 1:1 transcription.
5. **Host submit overhead.** The host profile measured 22.4 ms/token in submit and 19.7 ms in GEMV
   setup. A compiled C++ host would remove some of that, but it cannot remove the 47 ms of dependent
   GEMV launches or the 79 ms of device work. It is a 10-20% item, not the 4x item.

## 5. INT4 / INT2 / INT8: what they can and cannot do

- **Ternary is already the smallest weight format here.** The information content is log2(3) = 1.585
  bits/weight; the Arc pack's 2 bits/trit is above that, and 5-trit packing closes most of the gap.
  **INT4 is 4 bits/weight, 2x the current 2-bit pack** (2.5x the ternary entropy); it would read
  more bytes per token, not fewer. It is a different model format, not a speed switch for Bonsai.
- **INT2 is 2 bits/weight**, the same density as the current 4-trit pack and less dense than a
  5-trit pack. Signed INT2 can encode `-1, 0, +1` (with one unused code), but it does not reduce the
  decode bytes versus the existing pack.
- **INT8 x INT4/INT2 DPAS is a compute win, not a decode win.** A single-token GEMV has M=1; XMX
  DPAS tiles want many rows, and the kernel still has to read every weight once. At batch 1 the
  A770 is bandwidth/latency-bound, and a DPAS tile with 7 of 8 rows idle is not obviously faster than
  the scalar/vector dot. DPAS is the right tool for **prefill, batched decode, and speculative
  verification** where M is large; it does not fix the 27B's 7.9 tok/s single-stream decode.
- **Preprocessed files already exist.** The pack has the ternary codes, per-phase f16 scales, the
  128-weight phase layout and the head/row layout precomputed. The measured pack layout reads at
  405 GB/s, above the 385 GB/s read anchor, so a new layout is not the missing bandwidth. A DPAS tile
  swizzle would be a new preprocess for a different kernel, and it would not reduce bytes.
- **Q4 models** are a different trade: a Q4 27B is roughly 14 GB, twice the ternary pack, so its
  decode floor is worse on the same card. DPAS can make its **prefill** faster, and a 16 GB A770 can
  hold it where a 12 GB card cannot, but it does not make Q4 decode beat ternary decode on bandwidth.

The honest answer to "can optimized INT4/INT2/INT8 beat the listed cards?" is: **not for this
ternary decode**. The route to the 80% row is 5-trit packing plus layer fusion plus a faster GEMV
decoder. DPAS is a prefill/batch project that should follow, not the first lever.

## 6. Repro and limitations

```text
# resident decode, all packs
python -m kindi intel-run --resident --pack <PACK> --prompt "The capital of France is" \
  --tokens 8 --device-name Arc --json

# 27B teacher-forced logits, no device argmax
$env:KINDI_INTEL_ARGMAX="0"   # PowerShell; use KINDI_INTEL_ARGMAX=0 in bash
python -m kindi intel-step --resident --pack <27B PACK> --steps 2 --device-name Arc --json

# focused tests
python -m pytest -q tests/test_intel_step.py tests/test_intel_layer.py tests/test_intel_engine.py
```

Limitations: one A770, one Windows host, one driver; no Linux/oneAPI run; no second Arc; no CUDA
comparison hardware. The 0.9.0 numbers are quoted from the tagged `docs/CARDS.md`, and the newer
3060/4060 Ti rows are labelled as current-main, not v0.9.0. No claim is made for another card, a
different pack, a longer context, or the server path. The resident path is a probe, not the default.
