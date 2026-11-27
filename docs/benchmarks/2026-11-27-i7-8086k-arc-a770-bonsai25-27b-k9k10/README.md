# ARC-1 at 27B geometry: attention on the device (2026-11-27)

Greedy `intel-run`, prompt `The first sixteen prime numbers are 2, 3, 5,`, 16 tokens
each. All three runs produce the identical 16-token sequence -- the kernels change no
greedy decision. `KINDI_INTEL_ATTN=0` is the K7 code path (host attention) for A/B.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 512 CU, 15932 MiB, driver 32.0.101.9175 |
| pack | `bonsai-2.5-27b`, 64 layers / D 5120 / NH 24 / NKV 4 / HD 256, 16 attention layers |
| code | `kindi/intel_step.py` (`qk_norm_rope` + `attn_decode`, `KINDI_INTEL_ATTN`) |
| gate | device attention must reproduce the host path's tokens (it does: identical sequence) |

## Token-time delta against the K5/K6 baseline

| run | file | ms/step | queue ops/step |
|---|---|---|---|
| K5/K6 baseline (staged page `...-27b-k5k6/`) | `step-2b-*.json` era | **833.134** | 1462.0 |
| K7: host attention (this tree, `KINDI_INTEL_ATTN=0`) | `run-noattn.json` | **587.683** (steps 582.5-596.5) | 1558.0 |
| ARC-1: device attention | `run-attn.json` | **591.202** (steps 580.0-603.9) | 1542.0 |
| ARC-1: device attention, repeat | `run-attn-repeat.json` | **595.461** (steps 578.0-644.5) | 1542.0 |

**No measurable speedup: 587.683 -> 591.202/595.461 ms/step (nominally +0.6%/+1.3%,
inside the per-step noise).** The op count drops by exactly 16 (-1 per attention
layer: the qkv group read, the fold re-upload write and the concat launch go away,
`qk_norm_rope` + `attn_decode` arrive), so the last per-token host reads on the 2.5
path are gone and the KV cache is device-resident -- but the naive per-head kernels
cost about what the host numpy path cost. Saved queue drains (~16 x ~0.5 ms) ≈ added
kernel time. The K7 delta rule was the bottleneck, not attention; attention needs
real kernel work (fewer/smarter launches, not this 1:1 transcription) to buy time.

Against the K5/K6 baseline the tree still stands at **-29%** (833.134 -> 587.683) --
that gain is K7's and ARC-1 keeps it. The standing default stays the K7 path:
`KINDI_INTEL_ATTN` defaults to 0 until an attention kernel measures a win.

## Exactness

The 2B teacher-forced oracle (`../2026-11-27-i7-8086k-arc-a770-bonsai25-2b-k9k10/`)
is 16/16 token-exact with attention on and off; the 27B greedy sequences here are
identical across all three runs.

## Commands

    KINDI_INTEL_ATTN=0 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-noattn.json
    KINDI_INTEL_ATTN=1 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-attn.json

(`pack.dir` in the JSONs is sanitized to `~/` before staging.)

## What this is not

- **Not a speedup.** The ARC-1 gate (strictly faster than the K7 baseline) missed;
  the kernels land as an exact, read-free refactor, default off.
- **Not a 27B oracle.** `intel-step` at 27B (CPU engine + device engine co-resident)
  fails in `_allocate` with `clCreateBufferCodes0 0xfffffffa` -- it never ran in this
  tree (the K7 page used greedy `intel-run` at 27B too). Exactness at 27B rests on the
  identical greedy sequences, not a CPU-engine comparison.
