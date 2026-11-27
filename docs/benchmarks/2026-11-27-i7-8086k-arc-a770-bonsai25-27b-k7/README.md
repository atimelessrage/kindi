# K7 on the Arc at 27B geometry: L2 norms + delta rule on the device (2026-11-27)

The GDN host loop is gone: `l2norm_heads` normalizes the q/k rows of `cs` in place
(Kahan-compensated float sum, matching kcpu.c's double accumulation to ~1e-12), and
`gdn_delta` runs the delta rule per head (one work-group per v head, M state in a
device buffer that persists across tokens) into `outn`. One `concat4` group read
returns `[outn|zv]` as 12,288 floats at 27B instead of `[cs|gb|gg|zv]` as 16,480 --
`gb`/`gg` never come back to the host.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 512 CU, 15932 MiB, driver 32.0.101.9175 |
| pack | `bonsai-2.5-27b`, 64 layers / D 5120 / NV 48 / NK 16 / HK 128 |
| code | `kindi/intel_step.py` (`l2norm_heads` + `gdn_delta`, `KINDI_INTEL_DELTA`); `KINDI_INTEL_DELTA=0` keeps the host L2 + delta path (with the host M dict) for A/B measurement |
| gate | 2B oracle 2/2 token-exact with max |dlogit| <= 2e-4, and 27B delta-on strictly faster than gates-only |

## Token-time delta at 27B

Greedy `intel-run`, prompt `The first sixteen prime numbers are 2, 3, 5,`, 16 tokens each.
All three runs produce the identical 16-token sequence (` 7, 11, 13, 17, ` and on) --
the kernels change no greedy decision.

| run | file | ms/step | enqueues/step |
|---|---|---|---|
| gates-only, host delta (baseline) | `run-nodelta.json` | **802.804** (steps 797.2-808.3) | 1462.0 |
| device L2 + delta | `run-delta.json` | **586.733** (steps 584.6-589.0) | 1558.0 |
| device L2 + delta, repeat | `run-delta-repeat.json` | **588.707** (steps 583.5-595.0) | 1558.0 |

**Delta: 802.804 -> 586.733 ms/step, -216.1 ms/step (-26.9%)**, stable across the repeat
(+2.0 ms). Enqueues rise by exactly +2 per GDN layer (48 x 2 = +96: the two kernels; the
concat replaces the old one, the read count is unchanged). The host numpy delta loop --
~370 small numpy calls per GDN layer -- was the bottleneck, not the launch tax.

## Exactness

Teacher-forced `intel-step` against `kindi.cpu.Engine` on the 2B pack absorbs the
device exp and the Kahan-vs-double L2 sum:

| run | file | tokens | max |dlogit| | ms/step | enqueues |
|---|---|---|---|---|---|
| device L2 + delta | `step-2b-delta.json` | 2/2 match | 7.63e-05, 6.82e-05 | 119.181 | 588.0 |
| host L2 + delta | `step-2b-nodelta.json` | 2/2 match | 9.42e-05, 6.41e-05 | 144.815 | 552.0 |

The nodelta row is bit-identical to the K5/K6 page's gates row (9.42e-05/6.41e-05),
which proves the host-path refactor (`_l2norm_rows` + `_delta_rule_numpy` helpers)
changed nothing. The delta row sits slightly *below* the old floor -- a different
rounding path through the same exp/log1p ulps, not a fix.

## Commands

    python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-delta.json
    KINDI_INTEL_DELTA=0 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-nodelta.json
    python -m kindi intel-step --pack ~/.kindi/packs/bonsai-2b --device-name Arc --steps 2 --json > step-2b-delta.json

## What this is not

- **Not attention.** The 16 attention layers still run their norms, RoPE, KV append,
  scores, softmax and gated V on the host (K8-K10); the per-head RMS after the delta
  rule is on the device, but the attention softmax is the next host loop of this size.
- **Not a 27B oracle check.** Same reason as the K5/K6 page: `kindi.cpu.Engine` on the
  27B pack does not fit next to the Arc runner on this 32 GiB host, so 27B equivalence
  is greedy-token identity across the A/B runs, and the rigorous token-exact + dlogit
  check is the 2B oracle pair above.
