# ARC-1f at 27B geometry: K9+K10 fused into one device pass (2026-11-27)

Greedy `intel-run`, prompt `The first sixteen prime numbers are 2, 3, 5,`, 16 tokens
each. All three runs produce the identical 16-token sequence -- the fusion changes no
greedy decision. `KINDI_INTEL_ATTN=0` is the K7 code path (host attention) for A/B;
`KINDI_INTEL_ATTN_FUSED=0` keeps the split K9+K10 kernels for A/B (it is the default).

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 512 CU, 15932 MiB, driver 32.0.101.9175 |
| pack | `bonsai-2.5-27b`, 64 layers / D 5120 / NH 24 / NKV 4 / HD 256, 16 attention layers |
| code | `kindi/intel_step.py` (`attn_fused`, `KINDI_INTEL_ATTN_FUSED`; spec twin composition `test_attn_fused_order_matches_host_math`, live gate `test_attn_fused_matches_fallback`) |
| gate | the fused single pass must reproduce the split path and the host path bit for bit (it does: fused-vs-split max|dlogit| exactly 0.0 at 2B; identical greedy sequences at 27B) |

## Token-time delta: fused vs split vs host

| run | file | ms/step | queue ops/step |
|---|---|---|---|
| K7: host attention (`KINDI_INTEL_ATTN=0`) | `run-host.json` | **580.424** (steps 576.9-589.9) | 1558.0 |
| ARC-1: split K9+K10 (`KINDI_INTEL_ATTN=1`) | `run-split.json` | **582.394** (steps 572.1-596.3) | 1542.0 |
| ARC-1f: fused single pass (`KINDI_INTEL_ATTN_FUSED=1`) | `run-fused.json` | **593.423** (steps 576.6-610.2) | 1526.0 |

**No measurable win: the fusion saves exactly 16 queue ops (-1 per attention layer)
and ~850 KiB of `qr`/`kro` traffic per token, but measures 593.423 vs 582.394
ms/step (nominally +1.9%, inside the overlapping per-step ranges).** The single
work-group barrier plus a live q+acc private pair (2 KiB per item) costs about what
the launch and the round-trip save. The op count is down and the path is simpler,
but the time is not, so the split kernels stay the `KINDI_INTEL_ATTN=1` default and
the fused pass is opt-in -- the same strictly-faster bar that keeps ARC-1 itself
default-off.

Against the K5/K6 baseline the tree still stands at **-29%** (833.134 -> 580.424) --
that gain is K7's and ARC-1/ARC-1f keep it.

## Exactness

The 2B teacher-forced runs (same harness shape as the live gate, recorded 16-token
trajectory, `KINDI_INTEL_ARGMAX=0` so logits come back): fused, split and host agree
on all 16 tokens, fused-vs-split max|dlogit| is **exactly 0.0** over all
16 x 248,320 logits (bit-identical fusion), and fused-vs-host equals split-vs-host
(1.24e-04, the pre-existing ARC-1 device level). The 27B greedy sequences here are
identical across all three runs.

## Commands

    KINDI_INTEL_ATTN=0 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-host.json
    KINDI_INTEL_ATTN=1 KINDI_INTEL_ATTN_FUSED=0 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-split.json
    KINDI_INTEL_ATTN=1 KINDI_INTEL_ATTN_FUSED=1 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-fused.json

(`pack.dir` in the JSONs is sanitized to `~/` before staging.)

## What this is not

- **Not a speedup.** The fused gate (strictly faster than split) missed; the kernel
  lands as an exact, simpler refactor, opt-in.
- **Not a 27B oracle.** `intel-step` at 27B (CPU engine + device engine co-resident)
  fails in `_allocate` with `clCreateBufferCodes0 0xfffffffa` -- it never ran in this
  tree. Exactness at 27B rests on the identical greedy sequences, and the bit-level
  proof (fused-vs-split 0.0) on the 2B logits, not a CPU-engine comparison.
