# Bonsai 2.5 27B MTP at k=1 on the Arc A770: 3/45 accepted, 65 ms head (2026-11-30)

The CPU k=1 run answered the batched-verifier question but not the device one.  The Arc still
has **no batched verify kernel**, so this page measures what it can answer today: for one guessed
next token, is the `blk.64` draft the model's own greedy token, and what does the head cost next
to the trunk step that produced its residual?  It walks the model teacher-forced and scores one
draft per round; nothing is substituted, so there is no speedup and no tokens/s claim.

- Host: Intel i7-8086K + Intel Arc A770 16 GB, Windows 11; 6 CPU threads for the tokenizer/feed.
- Pack: `bonsai-2.5-27b-mtp` (the 27B PTQ1_0 pack with `mtp_blk64.npz`), ctx 2048, k=1,
  q40 head, window 64.
- Command:

```sh
python tools/mtp_arc_k1.py --pack ~/.kindi/packs/bonsai-2.5-27b-mtp \
    --tokens 16 --reference docs/benchmarks/2026-11-30-i7-8086k-27b-cpu-mtp-k1/results.json \
    --out k1.json
```

`results.json` is the sanitized output.  The head loads from the sidecar in 12.6 s including the
27B pack; the run is short.

## Acceptance and cost

| prompt | exact vs CPU plain | accepted | head ms/draft | trunk ms/token |
|---|---|---:|---:|---:|
| In one sentence: what is a ternary weight? | yes | 0/16 | 64.8 | 241.0 |
| 2 + 2 = ? Answer with the number only. | yes | 1/15 | 64.9 | 240.3 |
| Name three colours and stop. | yes | 2/14 | 64.6 | 238.6 |
| **all three** | **3/3** | **3/45 (6.7%)** | **64.8** | **240.0** |

The greedy tokens match the CPU run's plain decode on all three prompts, and the acceptance
counts match the CPU k=1 result exactly.  The Arc head is therefore the same drafter in practice,
not a second experiment with a different answer.

The trunk number is per **generated token** and is not a plain decode rate: accepted rounds take
an extra trunk step for the accepted row, which is what a real batch would verify in the same
pass.  The per-round trunk mean is 256.0 ms (45 rounds for 48 tokens); the plain Arc step on this
pack is 222.17 ms (the 2026-11-29 phase split), and the per-token mean is higher because it pays
that extra step.

## Why a batched verifier alone still does not pay at k=1

At 6.7% acceptance a round emits `1 + 0.067 = 1.067` tokens.  The head costs **64.8 ms per
draft**, and one plain Arc token costs 222 ms, so a round's break-even budget is
`1.067 * 222 = 237 ms`.  The head leaves **172 ms** for the 2-row verify, i.e. **0.78 of one
plain step**.  A real 2-row verify cannot be cheaper than one full weight pass, so even a perfect
hypothetical T=2 kernel at exactly 1.0 plain step gives:

```
(222 + 64.8) / 1.067 = 269 ms/token = 0.83x
```

Break-even needs acceptance `(222 + 64.8) / 222 - 1 = 29.2%` even with that free-perfect
verifier.  The measured 6.7% is far below it.  The missing Arc kernel is necessary but not
sufficient at this acceptance; the next lever is either a much better drafter (the 2B's 30.6%
is the only measured candidate) or a head/verify cost near zero.  **No speed claim; P5's 5 tok/s
gate remains open.**

## What is measured, and what is not

- Measured: direct Arc k=1 acceptance, per-prompt token identity against plain CPU decode, the
  head's per-draft cost (64.8 ms), and the teacher-forced trunk cost per generated token
(240.0 ms; 256.0 ms per round).  The loop's bookkeeping is
  the same round shape as `speculative_decode` (`tests/test_mtp_cpu.py` pins it).
- Not measured: an Arc batched verifier (none exists), Arc tokens/s at k=1, long contexts, or
  any speedup.  The trunk mean includes the extra accepted-row step and is not a decode rate.
- One host, three short prompts; acceptance is a property of the weights and prompts, not a
  general rate.  The CPU k=1 page remains the wall-time measurement of the existing kernel.
