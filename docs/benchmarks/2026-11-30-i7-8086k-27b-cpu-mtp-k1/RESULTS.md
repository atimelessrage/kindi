# Bonsai 2.5 27B MTP at one guessed token: 3/45 accepted, 0.27x (2026-11-30)

The status report's MTP row carried an **implied** k=1 rate (3/45) from the k=4 depth
histogram. This run measures k=1 directly with the real `blk.64` head and the CPU engine's
batched verifier, `kindi/kcpu.c`'s `kc_step_batch`. It is exact, it is much slower than plain
decode, and the measurement names both blockers: the 2-row verify costs **2.24 plain rows**,
and the head costs another **~1.5 s per round**.

- Host: Intel i7-8086K, 6 threads, 32 GiB, Windows 11; AVX2/FMA/F16C, no AVX-512.
- Model: Ternary-Bonsai-2.5-27B (`PTQ1_0`, 64 layers); drafter: the `-mtp` GGUF's `blk.64`
  head (`mtp_cpu.Head`, 239.0 MB Q4_0), ctx 2048, k=1.
- Command (from the repository root):

```sh
python tools/mtp_k1_bench.py --pack ~/.kindi/packs/bonsai-2.5-27b \
    --gguf ~/.kindi/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
    --tokens 16 --threads 6 --ctx 2048 --out k1.json
```

`results.json` is the sanitized tool output (machine paths replaced by the pack and file
basenames). The pack loaded in 60.0 s, not the 340-500 s of the 2026-11-25 pages: the pair-code
load path landed since then. A later one-token run took 111.7 s, so treat the load as 60-112 s,
not a fixed 60 s. The calibration now uses the previous prompt token as the second
row (distinct rows, not two copies of one token) and three reset/reps per prompt; the tool emits
`two_row_cost_mean` itself, so a fresh run produces this shape.

## The gate: one draft per round

| prompt | plain tok/s | k=1 tok/s | ratio | accepted | tokens/round |
|---|---:|---:|---:|---:|---:|
| In one sentence: what is a ternary weight? | 1.46 | 0.39 | 0.265x | 0/16 | 1.00 |
| 2 + 2 = ? Answer with the number only. | 1.39 | 0.41 | 0.291x | 1/15 | 1.07 |
| Name three colours and stop. | 1.78 | 0.46 | 0.260x | 2/14 | 1.14 |
| **all three** | **1.55** | **0.42** | **0.27x mean** | **3/45 (6.7%)** | |

**3/3 prompts token-exact** against `eng.generate`: every emitted token is the model's own
greedy token, and the draft is never substituted. The 3/45 direct count equals the implied
k=1 count in the 2026-11-27 k=4 artifact, so the earlier derivation was sound but had never
been run at k=1. The Arc run on the same day reproduces 3/45 and the same greedy tokens.

## Why it loses: the verifier is 2.24 rows, the head is another ~3

A round verifies `[pending, draft]` in one 2-row pass. Measured at the same position on the
same engine, with a distinct second row and three reps:

| prompt | one plain step | 2-row pass | 2-row cost |
|---|---:|---:|---:|
| ternary weight | 437.7 ms | 939.3 ms | 2.15 plain rows |
| 2 + 2 | 421.1 ms | 968.9 ms | 2.30 plain rows |
| three colours | 419.3 ms | 958.4 ms | 2.29 plain rows |
| **mean** | | | **2.24 plain rows** |

At 2.24 rows per verify, a k=1 round with a *free* head and a **100%** guess rate would emit
two tokens for 2.24 rows: **0.89x**, not a speedup. At the measured 6.7% the model is
`(1 + 0.067) / 2.24 = 0.48x` before the drafter, and the integrated head adds ~1.5-1.6 s of
draft work per round, taking the measured result to **0.27x**. Both costs matter: even a
hypothetical T=2 kernel at exactly 1.0 plain row would be `1.067 / 1.0 = 1.07x` before the
head, and the head's 1.5 s is about three plain steps. Cutting only the verifier cannot pay;
cutting only the head cannot pay either. This is the same conclusion as CP1's k=4 run, now at
the smallest possible batch: the AVX2 pair-code GEMV is permute-bound, so two rows cost about
two rows.

## What is measured, and what is not

- Measured: direct k=1 acceptance, tokens/s, 3/3 token exactness, one distinct-row 2-row pass
  vs one plain step (3 reps), and the per-round draft/verify split. The rollback and per-row
  exactness of the underlying batch kernel are already pinned by `tests/test_cpu_batch.py` (real
  pack) and `tests/test_cpu_batch_synth.py` (CI); `tests/test_mtp_cpu.py` now pins the k=1 loop
  shape with and without an accepted draft.
- Not measured: an Arc batched k=1 verify loop (none exists; the Arc k=1 acceptance and head
  cost are on the separate 2026-11-30 Arc page), long contexts, or any speedup. **No speed
  claim.** The P5 Arc gate (5 tok/s at 2K) remains open; this page is CPU-only and does not
  change it.
- The 27B CPU numbers are one host and three short prompts; acceptance is a property of the
  weights and prompts, not a general rate.
