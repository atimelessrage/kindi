# Arc A770: resident small-kernel fusions (2026-12-05)

Status: **measured**. This is a decode probe on one Windows A770, not an Intel
support claim and not an M3 pass. The fusions are on by default only for the
resident path (`KINDI_INTEL_RESIDENT=1` / `--resident`); `KINDI_INTEL_FUSE=0`
keeps the split pairs for A/B. The default Arc step, the server path and the
non-resident latency path are unchanged.

## What changed

The resident loop had four two-launch pairs per GDN layer:

| pair | before | after |
|---|---|---|
| residual add + RMS + fold | `rms_sum` then `fold_sign` | `norm_fold` (one work-group) |
| FFN `silu(gate)*up` + fold | `silu_mul` then `fold_sign` | `silu_fold` |
| GDN gate/permute + fold | `gdn_mix` then `fold_sign` | `gdn_mix_fold` |
| second layer norm + fold | `rms_sum` then `fold_sign` | `norm_fold` (one work-group) |

The attention layers use three of the four (they have no GDN mix). Each fused
kernel writes `xn` and `xp` directly; the old scratch vector in `res` and the
second launch are gone. `norm_fold` keeps the same compensated square sum and
tree reduction as `rms_sum`, adds the pending block output into `h` in place,
then walks the Hadamard blocks that `fold_sign` used to run as parallel
work-groups. OpenCL 1.2 has no global barrier, so those independent blocks are
serialized inside one work-group; the arithmetic order is unchanged.

Launch counts per token:

| pack | split enqueues | fused enqueues | removed |
|---|---:|---:|---:|
| 2B | 577 | 486 | 91 |
| 4B | 767 | 646 | 121 |
| 9B | 767 | 646 | 121 |
| 27B | 1,527 | 1,286 | 241 |

The 27B removes 128 norm launches, 48 GDN mix+fold launches, 64 FFN silu+fold
launches and one head norm: 241. That is **four launches per GDN layer**, not
four launches per layer in total. The projection in `docs/INTEL-ARC-KERNELS.md`
still needs GEMV/group fusion and the 5-trit pack.

## 1. Paired decode A/B

One process loads the pack, resets state before each arm, and alternates the
fused and split paths for three cycles of 64 headed steps. Alternating inside
one process removes the process-start and GPU-clock ramp that made separate
process runs disagree by several percent. The token sequences are asserted
identical. Command:

```text
python tools/intel_resident_fuse_ab.py --pack <PACK> \
  --prompt "Once upon a time," --steps 64 --cycles 3 --out <JSON>
```

Each row records the arm's total `enqueues` and `enqueues_per_step`; the
summary's `fused_enqueues`/`split_enqueues` are per step, which is what
`results.json` quotes.  The tool now forces `KINDI_INTEL_FUSE=1` before
construction and compares every cycle's token row, not only the first.

| pack | split ms/step | fused ms/step | saved | saved % | fused tok/s |
|---|---:|---:|---:|---:|---:|
| Bonsai 2 2B | 40.644 | 38.069 | 2.575 | 6.34% | 26.27 |
| Bonsai 2 4B | 56.877 | 55.251 | 1.626 | 2.86% | 18.10 |
| Bonsai 2 9B | 67.203 | 63.319 | 3.884 | 5.78% | 15.79 |
| Bonsai 2.5 27B | 146.174 | 141.962 | 4.212 | 2.88% | 7.04 |

The 27B split arm here (146.174) is slower than the tracked 126.002 ms row
because this run was hot/loaded; the paired delta is the fusion measurement.
The three repeated 64-step cycles saved 4.2-5.2 ms on the 27B, 2.6-5.7 ms on the
2B, 1.6-1.9 ms on the 4B and 2.7-3.9 ms on the 9B. The absolute rows in
`results.json` are the last complete run; no median-of-process-launches claim is
made.

## 2. Correctness

- The 2B live test runs resident fused vs resident split and requires identical
  forced tokens plus fewer enqueues:
  `tests/test_intel_step.py::test_resident_fused_live_matches_split`.
- The 27B teacher-forced oracle (`KINDI_INTEL_ARGMAX=0`, two steps) is token
  exact: tokens 9624 / 271, max |dlogit| **7.01e-05** and **1.11e-04**, the
  same bands as the pre-fusion resident gate. Enqueues are 1,286/step. The
  automated `test_resident_27b_live_matches_default` runs the same two steps
  with `KINDI_INTEL_ARGMAX=0` and asserts `max |dlogit| < 1e-3`; the exact rows
  are tracked in `results.json`.
- The 4B and 9B fused runs produced the same greedy rows as their split
  runs; `test_resident_4b_9b_live_matches_split` now re-runs both on hardware.
  The 9B exercises the 4,096-wide Hadamard block, so the one-work-group
  `norm_fold` path is covered at the largest local-memory shape. The merged
  64-token rows for all four packs, with SHA-256 digests, are tracked in
  `results.json`; the harness compares every cycle's row, not only the first.
- A GPU-free test pins the three fused dispatches and their local sizes:
  `tests/test_intel_step.py::test_resident_fusions_are_one_launch_each`.

## 3. Does it close part of the gap?

The measured decomposition in the resident page is **47.4 ms GEMV + 79 ms of
small kernels, attention, GDN state and launch latency**. The fusions remove
241 launches from the 27B and save 4.212 ms in the paired A/B. That is **5.3%
of the 79 ms small-kernel budget**, or 2.9% of the 146.174 ms split arm. Applied
to the tracked 126.002 ms resident row, the same delta projects **~121.8 ms
(about 8.2 tok/s)**, but that is a projection, not a second absolute run.

The target is still far away: 30.72 tok/s is 32.6 ms/token, so the A770 remains
**3.74x** from the mixed 80% row after this delta. The GEMV side is unchanged at
47.4 ms, and 1,286 launches remain (about 20 per layer). The next lever is
fusing GEMV groups and the norm/attention launch chain into the four-launch
shape, then 5-trit packing; neither is implemented here.

## 4. Repro and limitations

```text
# paired resident A/B, one run per pack; write each raw run outside the tracked
# summary (the tracked results.json is the curated aggregate, not one arm file)
python tools/intel_resident_fuse_ab.py --pack <PACK> \
  --prompt "Once upon a time," --steps 64 --cycles 3 --out bench-logs/fusion/<pack>.json

# focused checks
python -m pytest -q tests/test_intel_step.py tests/test_intel_layer.py
KINDI_INTEL_LIVE=1 python -m pytest -q tests/test_intel_step.py \
  -k "resident_fused_live_matches_split or resident_27b_live_matches_default"
```

Limitations: one A770, one Windows NEO driver, one host; the fused numbers are
sensitive to GPU clock/thermal state, so only the paired A/B and the launch
count are treated as stable. No Linux/oneAPI run, no second Arc, no server path
(resident is deliberately refused there), no longer-context run, and no 5-trit
or GEMV-group implementation. This page supersedes the "launch fusion" next-step
row only for the four small-kernel pairs; the 4-launch-per-layer target remains
open.
