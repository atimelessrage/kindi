# ARC-1f at long context: fused single pass vs K7 at n ~= 1050 (2026-11-27)

Greedy `intel-run`, the short-context prompt repeated 70 times (1050 prompt
tokens), 16 tokens decoded at positions 1049-1064, `--ctx 2048`. Both runs
produce the identical 16-token sequence -- the fusion changes no greedy
decision at long context either. `KINDI_INTEL_ATTN=0` is the K7 code path
(host attention); `KINDI_INTEL_ATTN=1 KINDI_INTEL_ATTN_FUSED=1` is the fused
single pass. No default changed: the split kernels stay the `KINDI_INTEL_ATTN=1`
default and the K7 path stays the overall default.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 512 CU, 15932 MiB, driver 32.0.101.9175 |
| pack | `bonsai-2.5-27b`, 64 layers / D 5120 / NH 24 / NKV 4 / HD 256, 16 attention layers |
| code | `kindi/intel_step.py` (`attn_fused`, `KINDI_INTEL_ATTN_FUSED`) |
| gate | the fused single pass must reproduce the K7 path's tokens (it does: identical sequence) |

## Token-time delta at n ~= 1050

| run | file | ms/step | queue ops/step |
|---|---|---|---|
| K7: host attention | `run-k7.json` | **1056.374** (steps 1049.7-1064.8) | 1558.0 |
| ARC-1f: fused single pass | `run-fused.json` | **1753.291** (steps 1744.8-1762.4) | 1526.0 |

**The premise is refuted: the gap widens with n, from +13.0 ms/step (+2.2%) at
n ~= 15 to +696.9 ms/step (+66.0%) at n ~= 1050.** The fusion saves 32 queue
ops per step (-2 per attention layer: the qkv group read, the re-upload writes
and the concat are gone) but the online pass is one work-group of 24 items
looping scalar over all n positions -- two `exp` plus a rescale of the
256-wide accumulator per position per item, times 16 layers -- while the host
path vectorizes across positions in numpy (`K[:, kv, :] * q`, one softmax,
one weighted sum per head). Fitting ms/step against position inside each run:
+0.48 ms/pos for K7 vs +0.95 ms/pos for fused, so the fused slope is roughly
twice as steep on top of the higher level. The fusion stays opt-in; the K7
path stays the default.

## Exactness

Both runs emit the same 16 tokens
(`561, 1118, 56091, 9944, 4947, 513, 220, 17, 11, 220, 18, 11, 220, 20, 11, 561`,
the primes pattern continuing), so greedy token identity holds at long
context. Single runs each; the within-run ranges (±8 ms) are ~45x smaller
than the 697 ms gap, so a repeat cannot change the verdict. (`KINDI_INTEL_ARGMAX`
stayed at its default on, so dlogit comparison is skipped on both sides and
identity is the gate.)

## Commands

The prompt is the short-context sentence joined 70 times (1050 tokens):

    PROMPT=$(python -c "print(' '.join(['The first sixteen prime numbers are 2, 3, 5,']*70))")
    KINDI_INTEL_ATTN=0 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "$PROMPT" --tokens 16 --ctx 2048 --json > run-k7.json
    KINDI_INTEL_ATTN=1 KINDI_INTEL_ATTN_FUSED=1 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "$PROMPT" --tokens 16 --ctx 2048 --json > run-fused.json

(`pack.dir` in the JSONs is sanitized to `~/` before staging.)

## What this is not

- **Not a speedup, at any context.** The ARC-1f gate (strictly faster than K7)
  misses at n ~= 15 and misses by more at n ~= 1050.
- **Not a 27B oracle.** Same caveat as the ARC-1 pages: `intel-step` at 27B was
  never run in this tree (CPU+device co-resident fails in `_allocate`);
  exactness at 27B rests on the identical greedy sequences.
- **Not fused-vs-split at long context.** Only the requested pair ran (fused vs
  K7); the split path was not re-measured here.
