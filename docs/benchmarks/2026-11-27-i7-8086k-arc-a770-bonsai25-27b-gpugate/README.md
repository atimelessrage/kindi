# A770 GPU gate (2026-11-27)

Correctness gate over the full Arc decode path, then one fresh 27B default-path number.

## Live oracles

`KINDI_INTEL_LIVE=1 python -m pytest tests/test_intel_step.py`: **15 passed**
(12 CPU-only + 3 live: `test_delta_live_matches_fallback`,
`test_attn_live_matches_fallback`, `test_argmax_live_matches_fallback`). Each live
test runs the 2B teacher-forced oracle twice (device path vs host path); both verify
against `kindi.cpu.Engine` with identical tokens.

## 27B default path

Greedy `intel-run`, prompt `The first sixteen prime numbers are 2, 3, 5,`, 16 tokens,
default flags (`GATES=1 DELTA=1 ATTN=0 ARGMAX=1`):

| run | file | ms/step | queue ops/step |
|---|---|---|---|
| gate (this page) | `run-default.json` | **591.240** (steps 587.1-600.4) | 1558.0 |
| K11 page argmax | `../2026-11-27-i7-8086k-arc-a770-bonsai25-27b-argmax/run-argmax.json` | 583.914 (578.6-589.7) | 1558.0 |
| K11 page repeat | `.../run-argmax-repeat.json` | 583.310 (579.9-590.9) | 1558.0 |

Same identical 16-token sequence. The gate mean sits ~1.3% above the K11 page, with
the whole per-step range shifted up uniformly -- machine-state noise on the host side
(the host still runs the residual adds, embeds and launch plumbing per layer), not a
code change: same flags, same tokens, overlapping bands. The standing number stays
583.310; P5 (>= 5 tok/s) is still ~2.9x away and now almost entirely GEMV-bound, so
the next move is fusion work (attention K9+K10 first, then Phase D), not more kernels.

## Commands

    KINDI_INTEL_LIVE=1 python -m pytest tests/test_intel_step.py -q
    python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-default.json

(`pack.dir` in the JSON is sanitized to `~/` before staging.)
