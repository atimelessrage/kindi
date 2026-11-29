# ARC-1g at long context: half8 vectorization (K7 vs split vs fused at n ~= 1050, 2026-11-28)

Greedy `intel-run`, the short-context prompt repeated 70 times (1050 prompt
tokens), 16 tokens decoded at positions 1049-1064, `--ctx 2048` — the same
prompt and positions as the pre-half8 A/B. `kindi/intel_step.py` now loads
`vload_half8` in the `attn_decode` and `attn_fused` t-loops (lanes
accumulated left-to-right, scalar fallback, `FP_CONTRACT OFF`), so the
vectorization is bit-identical by construction.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 512 CU, 15932 MiB, driver 32.0.101.9175 |
| pack | `bonsai-2.5-27b`, 64 layers / D 5120 / NH 24 / NKV 4 / HD 256, 16 attention layers |
| code | `kindi/intel_step.py` (`vload_half8` in `attn_decode` + `attn_fused`) |
| gate | all three paths reproduce the pre-half8 K7/fused token sequence (they do: identical sequence) |

## Token-time at n ~= 1050 with half8

| run | file | ms/step (step range) | queue ops/step |
|---|---|---|---|
| K7: host attention | `run-k7.json` | **1088.319** (1082.8-1094.4) | 1558.0 |
| split K9+K10 device attention | `run-split.json` | **1181.031** (1175.7-1189.9) | 1542.0 |
| fused single pass | `run-fused.json` | **1013.924** (1010.7-1017.1) | 1526.0 |

**The verdict flipped: the fused pass now beats K7 by 6.8% at n ~= 1050**
(74.4 ms/step; the within-run ranges are ±6 ms, so a repeat cannot change
the sign). Before half8 the same pair read 1056.374 vs 1753.291 ms/step
(+66.0% for fused). K7 itself is ~3% slower than its pre-half8 1056.374,
inside day-to-day noise; split stays the slowest of the three. No default
changed: split stays the `KINDI_INTEL_ATTN=1` default and K7 stays the
overall default.

## Exactness

All three runs emit the same 16 tokens
(`561, 1118, 56091, 9944, 4947, 513, 220, 17, 11, 220, 18, 11, 220, 20, 11, 561`,
the primes pattern continuing) — the same sequence as the pre-half8 K7 and
fused runs, so the vectorization changes no greedy decision. Single runs
each. (`KINDI_INTEL_ARGMAX` stayed at its default on, so dlogit comparison
is skipped on all sides and identity is the gate.)

## Commands

The prompt is the short-context sentence joined 70 times (1050 tokens):

    PROMPT=$(python -c "print(' '.join(['The first sixteen prime numbers are 2, 3, 5,']*70))")
    KINDI_INTEL_ATTN=0 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "$PROMPT" --tokens 16 --ctx 2048 --json > run-k7.json
    KINDI_INTEL_ATTN=1 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "$PROMPT" --tokens 16 --ctx 2048 --json > run-split.json
    KINDI_INTEL_ATTN=1 KINDI_INTEL_ATTN_FUSED=1 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "$PROMPT" --tokens 16 --ctx 2048 --json > run-fused.json

(`pack.dir` in the JSONs is sanitized to `~/` before staging.)

## What this is not

- **Not a speedup claim.** One run per path; the fused-vs-K7 sign is solid
  but the margin is a single-day number.
- **Not a 27B oracle.** Same caveat as the earlier pages: exactness at 27B
  rests on the identical greedy sequences.

## Correction (2026-11-29): the vector path was compiled out in this table

`intel_step._Device` reads `fp16` from the device's extension string, but `intel_cl._device_report`
never filled that key, so `report["fp16"]` was False on every device and `GATES_SOURCE` compiled
with `HAVE_HALF8 0`: neither arm of this table contained the `vload_half8` blocks. The times and the
token-identity gate are what the logs say; the half8 attribution is not. Fixed the same day
(`CL_DEVICE_EXTENSIONS` is queried now, `tests/test_intel_step.py` pins it), and on the A770
`kindi intel-step` then reports `fp16: true` / `attn_half8: true` and stays token-exact 4/4 at
62.58 ms/step (2B pack; that step runs attention on the host, so it proves the build and the K/V
writers, not these kernels' speed). Re-running this page's 27B prompt is the next measurement:
`kindi intel-run --pack <27b> --device-name Arc --ctx 2048` with the same x70 prompt.
