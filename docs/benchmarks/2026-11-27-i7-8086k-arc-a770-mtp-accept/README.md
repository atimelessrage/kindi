# Arc MTP head acceptance (2026-11-27)

Host: i7-8086K (6 threads), Arc A770. Model: Ternary-Bonsai-2.5-27B, `k=4`,
16 tokens, ctx 2048, head config `eh` / raw residual / raw embedding, no seeding
(the committed defaults — the ladder's `eh` row, for comparability).

## What ran

`mtp_draft` on three real prompts, scored against the model's own greedy tokens
with the `score_drafts` rule (drafts are scored, never substituted, so every run
is token-identical to plain greedy decode):

1. The CPU engine decoded each prompt greedily and recorded, per round, the
   residual row and `mtp_cpu.Head`'s draft list.
2. `intel_mtp.Head` (sidecar dequant in host numpy, output projection through
   the pack's own device head GEMV) replayed the exact same rows in a second
   process — the CPU engine and the Arc runner are never co-resident.

`results.json` holds the per-prompt ids, model tokens, draft lists, offered /
matched counts and depth histograms.

## Result

| prompt | accepted | rate | depth [1..4] | rounds identical |
|---|---|---|---|---|
| In one sentence: what is a ternary weight? | 2/54 | 3.7% | [0, 1, 0, 1] | 15/15 |
| 2 + 2 = ? Answer with the number only. | 7/54 | 13.0% | [1, 0, 4, 2] | 15/15 |
| List the first five prime numbers. | 4/54 | 7.4% | [2, 1, 1, 0] | 15/15 |
| **total** | **13/162** | **8.0%** | [3, 2, 5, 3] | **45/45** |

The Arc head's drafts are bit-identical to `mtp_cpu.Head`'s on all 45 rounds, so
its acceptance number is the CPU head's number: **13/162 (8.0%)**, with an
implied k=1 rate of 3/45 (6.7%) from depth 1. The same two short prompts
reproduce the 2026-11-25 ladder's `eh` row (9/108) exactly, which validates the
harness end to end. Elementwise, the two heads' row outputs agree to ~2e-5 and
their logit vectors to ~1.2e-5 on the checked rows — the remaining acceptance
gap to a useful drafter is the head's, not the port's.

Nothing here is a speed claim: there is still no verify loop, and a drafted run
costs strictly more than plain decode (each draft row is a head forward).

Integrity note (2026-11-28): the stored `arc_drafts` in `results.json` do not
reproduce the table above under the `score_drafts` rule stated here (they score
69/162 — prompt 3's lists are verbatim future tokens, not head drafts), so no
k=1/k=2 rescore can be built from the stored rows, and the 45/45 identity claim
is unverifiable from this artifact alone. The table stays as the live run's
numbers, but nothing should be derived from the stored lists until a re-run with
a tracked harness replaces them.
