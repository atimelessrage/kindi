# Short-context three-way post-half8: K7 vs split vs fused at n ~= 15 (2026-11-28)

Greedy `intel-run`, the single short-context sentence (~15 prompt tokens),
16 tokens decoded, default ctx — the same prompt as the pre-half8 short-context
A/B, re-run after the `vload_half8` vectorization with 3 runs per arm in
round-robin order (K7, split, fused × 3). No default changed: `KINDI_INTEL_ATTN`
and `KINDI_INTEL_ATTN_FUSED` were overridden per process only.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 512 CU, 15932 MiB, driver 32.0.101.9175 |
| pack | `bonsai-2.5-27b`, 64 layers / D 5120 / NH 24 / NKV 4 / HD 256, 16 attention layers |
| code | `kindi/intel_step.py` (post-half8 `attn_decode` + `attn_fused`) |
| gate | all three arms reproduce the same 16-token sequence in every round (they do: 9/9) |

## Token-time at n ~= 15, 3 runs per arm

| arm | r1 | r2 | r3 | median (range) | vs K7 median | file |
|---|---|---|---|---|---|---|
| K7: host attention | 623.6 | 592.6 | 583.5 | **592.6** (583.5-623.6) | — | `run-k7-r1..r3.json` |
| split K9+K10 device attention | 588.8 | 567.5 | 568.6 | **568.6** (567.5-588.8) | **-4.1%** | `run-split-r1..r3.json` |
| fused single pass | 581.2 | 565.3 | 575.4 | **575.4** (565.3-581.2) | **-2.9%** | `run-fused-r1..r3.json` |

Queue ops/step: 1558.0 / 1542.0 / 1526.0 (unchanged). Post-half8 the short-context
picture is the same wash as pre-half8 (then: fused 593.423, split 582.394, host
580.424): split fastest, fused second, K7 last, all within ~4%. Note the regime
split: at n ~= 1050 the order is fused first (-6.8% vs K7) and split last (+8.5%),
so no single device path wins in both regimes.

## Method note

A first attempt at this batch ran while the 4k MTP prefill was hammering the same
Arc and came back ~2x inflated with multi-second outlier steps; it was discarded
for timing (its 9 runs were token-identical too). The device was verified free
with a K7 probe (623.5 ms/step) and the batch re-ran clean: every round after
that completed in 25-35 s with no outlier steps.

## Exactness

All 9 runs emit the same 16 tokens
(`220, 22, 11, 220, 16, 16, 11, 220, 16, 18, 11, 220, 16, 22, 11, 220`),
so the short-context greedy path is identical across arms and rounds.
(`KINDI_INTEL_ARGMAX` stayed at its default on, so dlogit comparison is skipped
and identity is the gate.)

## Commands

    PROMPT='The first sixteen prime numbers are 2, 3, 5,'
    KINDI_INTEL_ATTN=0 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "$PROMPT" --tokens 16 --json > run-k7-rN.json
    KINDI_INTEL_ATTN=1 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "$PROMPT" --tokens 16 --json > run-split-rN.json
    KINDI_INTEL_ATTN=1 KINDI_INTEL_ATTN_FUSED=1 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "$PROMPT" --tokens 16 --json > run-fused-rN.json

(`pack.dir` in the JSONs is sanitized to `~/` before staging.)

Reproduce end to end from the repo alone with `tools/attn_short_3way.sh`
(same nine commands, round-robin, ~10 min on a free Arc; the committed JSONs
are the sanitized outputs).

## What this is not

- **Not a flip case.** Single-digit margins on one host, one prompt; K7's range
  (583.5-623.6) touches fused's (565.3-581.2) at the edges, and the winning arm
  differs by context length.
- **Not a 27B oracle.** Same caveat as the other pages: exactness rests on the
  identical greedy sequences.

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
