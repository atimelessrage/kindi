# K5/K6 on the Arc at 27B geometry: gates + conv1d on the device (2026-11-26)

The first Phase B kernels land where the plan said they would: `ssm_gates` (K5: beta/alpha
f32 matvecs plus sigmoid/softplus on the resident folded input) and `conv1d_silu` (K6:
depthwise 4-tap conv plus silu, state in a device buffer, rotated in place). Their outputs
ride one `concat4` group read as `[cs | gb | gg | zv]` -- the same read count as the old
`[xn|qkv|gate]` read, fewer bytes (16,480 vs 21,504 floats at 27B).

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 512 CU, 15932 MiB, driver 32.0.101.9175 |
| pack | `bonsai-2.5-27b`, 64 layers / D 5120 / NV 48 / CC 10240 |
| code | `kindi/intel_step.py` (`GATES_SOURCE`, `ArcStep._gdn_gates`); `KINDI_INTEL_GATES=0` keeps the old host path for A/B |

## Token-time delta at 27B

Greedy `intel-run`, prompt `The first sixteen prime numbers are 2, 3, 5,`, 16 tokens each.
All three runs produce the identical 16-token sequence (` 7, 11, 13, 17, ` and on) -- the
kernels change no greedy decision.

| run | file | ms/step | enqueues/step |
|---|---|---|---|
| host K5/K6 (fallback) | `run-fallback.json` | **876.271** (steps 852.1-903.6) | 1366.0 |
| device K5/K6 | `run-gates.json` | **833.134** (steps 817.3-862.0) | 1462.0 |
| device K5/K6, repeat | `run-gates-repeat.json` | **833.644** (steps 823.7-855.8) | 1462.0 |

**Delta: 876.271 -> 833.134 ms/step, -43.1 ms/step (-4.9%)**, stable across the repeat
(+0.5 ms). Enqueues rise by exactly +2 per GDN layer (48 x 2 = +96: the two kernels; the
concat replaces the old one, the read count is unchanged).

## Exactness

The device exp/log1p may differ from numpy by a ulp, and the gate dots reduce sequentially
rather than via BLAS. Teacher-forced `intel-step` against `kindi.cpu.Engine` on the 2B pack
absorbs both:

| run | file | tokens | max |dlogit| | ms/step | enqueues |
|---|---|---|---|---|---|
| device K5/K6 | `step-2b-gates.json` | 2/2 match | 9.42e-05, 6.41e-05 | 152.478 | 552.0 |
| host K5/K6 | `step-2b-fallback.json` | 2/2 match | 8.56e-05, 8.22e-05 | 154.808 | 516.0 |

dlogit sits at the pre-existing level (8.6e-05 before the change) -- the kernels move host
time to the device without moving the logits.

## Commands

    python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-gates.json
    KINDI_INTEL_GATES=0 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-fallback.json
    python -m kindi intel-step --pack ~/.kindi/packs/bonsai-2b --device-name Arc --steps 2 --json > step-2b-gates.json

## What this is not

- **Not the delta rule.** The per-head L2 norms, the delta rule, and the gate+permute stay on
  the host (K7/K8/K4); the read that feeds them is smaller but still blocking. That is the
  next -100 ms-class item, not this one.
- **Not a 27B oracle check.** `kindi.cpu.Engine` on the 27B pack does not fit next to the Arc
  runner on this 32 GiB host (the oracle allocation fails), so 27B equivalence is greedy-token
  identity across the A/B runs, and the rigorous token-exact + dlogit check is the 2B oracle
  pair above.
