# ARC-1 at 2B geometry: attention on the device (2026-11-27)

`qk_norm_rope` (K9) runs the attention head prep per q/k row -- RMS norm with the
q/k norm weight, the partial RoPE rotation of the first 2*rh lanes, then the f16
K/V append at `[pos]` (`vstore_half`, round-to-nearest-even like kcpu.c's `f2h`).
`attn_decode` (K10) runs one GQA head per work-item exactly like kcpu.c: scores
from the f16 K cache (`vload_half`), x1/16, max-shift softmax, then the weighted V
with the sigmoid gate, straight into the device `h` for the fold. The KV cache for
every attention layer lives on the device (`[nA, ctx, NKV, HD]` half bits, written
before read within a run, no zeroing needed); the host K/V dicts stay allocated but
unread on this path. `KINDI_INTEL_ATTN=0` keeps the host path for A/B measurement.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 512 CU, 15932 MiB, driver 32.0.101.9175 |
| pack | `bonsai-2b`, 24 layers / D 2048 / NH 8 / NKV 2 / HD 256, every 4th layer attention |
| code | `kindi/intel_step.py` (`qk_norm_rope` + `attn_decode`, `KINDI_INTEL_ATTN`); spec twins `_qk_norm_rope_numpy` / `_attn_decode_numpy`, live gate `test_attn_live_matches_fallback` |
| gate | 2B oracle 16/16 token-exact (`match: true` every step) with attn on and off |

## Exactness

Teacher-forced `intel-step` against `kindi.cpu.Engine`, 16 steps each. Both paths
verify (`ok: true`, every step matches the CPU token); the token sequences are
identical.

| run | file | tokens | ms/step | queue ops/step |
|---|---|---|---|---|
| device attention | `run-attn.json` | 16/16 match | 120.205 | 582.0 |
| host attention | `run-noattn.json` | 16/16 match | 118.317 | 588.0 |

The op count drops by exactly 6 (-1 per attention layer: the qkv group read, the
fold re-upload write and the concat launch go away, `qk_norm_rope` + `attn_decode`
arrive). Step time at 2B is wash (+1.9 ms, +1.6%): six layers of tiny kernels trade
launch latency for the removed host loops. 2B is the exactness gate, not the speed
gate -- the 27B page carries the token-time verdict.

## Commands

    KINDI_INTEL_ATTN=1 python -m kindi intel-step --pack ~/.kindi/packs/bonsai-2b --device-name Arc --steps 16 --json > run-attn.json
    KINDI_INTEL_ATTN=0 python -m kindi intel-step --pack ~/.kindi/packs/bonsai-2b --device-name Arc --steps 16 --json > run-noattn.json

(`pack.dir` in the JSONs is sanitized to `~/` before staging.)

## What this is not

- **Not the 27B verdict.** See `../2026-11-27-i7-8086k-arc-a770-bonsai25-27b-k9k10/`
  for the greedy 27B A/B against the K5/K6 baseline.
- **Not a smaller kernel.** `attn_decode` recomputes the score row three times per
  head (max, sum, weighted) instead of spilling it, because `n` is dynamic; the
  per-head accumulator is private (HD <= 256, guarded host-side).
