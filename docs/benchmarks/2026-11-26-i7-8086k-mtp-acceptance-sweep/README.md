# F3: MTP acceptance-vs-position sweep, 27B on the CPU (2026-11-26)

`docs/MTP-ACCEPTANCE-SWEEP.md` fixes this sweep before any kernel work: the blk.64 MTP head of the
Bonsai 2.5 27B drafts, the CPU engine scores every draft against its own greedy token, and the
question is which k, if any, pays and where. This page is the run the plan asks for - the settings
it fixed, the record schema it defined, and both of its gates - with what ran and what did not.

## What this decides, and what it does not

- Decides: per-family, per-k acceptance by draft offset at the plan's contexts, and whether the
  plan's k=2 bar is met. It is met or missed **on acceptance alone** here.
- Does not decide: any kernel, and no speedup. Drafts are scored, never substituted
  (`exact: true` on every row means the scored run equals plain greedy decode token for token), and
  the CPU engine verifies one row per forward pass. The tok/s column is the cost of measuring, not
  a rate a user can have.
- Does not measure acceptance **at depth in a long context**. The plan's prompts are short and
  identical at every context, so the 8K and 24K cells test the engine at that context, not drafting
  at position 8,000 of a long prompt. Naming that here is the point: a long-prefix acceptance cell
  costs ~1.5 h of CPU prefill per prompt on this host and is not in this page.

## Inputs (as the plan fixes them)

- Pack `bonsai25-27b` (the 2026-11-25 conversion of `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`), drafter
  `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` blk.64 (238,983,168 B, Q4_0), variant
  `eh-normed-seeded` - the 13.9% configuration of claim `mtp-cpu-variants-20261125`.
- 16 new tokens per prompt, 6 threads, ctx 512 / 8192 / 24576, head K/V ring at its 64-position
  default. Family A is the four tracked verify prompts, family B the plan's four code/echo shapes;
  both are in `families.json` and `cmds.jsonl`.
- Host: i7-8086K (6 threads), CPU engine (avx2-fma-f16c), 34.2 GB RAM.

## Result (assembled 2026-11-26): the k=2 bar is missed; depth 1 is the whole ceiling

`assemble.py` rebuilds `record.json` from the rows (`out-<ctx>.jsonl`, one file per context - the row
carries no ctx, so the file name supplies it). All 16 settings are `exact: true`: the scored run is
plain greedy decode, token for token. `pos i` is the same offers counted at draft offset i.

| ctx | family | k | accepted/offered | rate | pos 0..k-1 (accepted/offered) | plain row s | verify row s |
| --: | :-: | --: | --: | --: | :-- | --: | --: |
| 512 | A | 1 | 5/60 | 8.3% | 5/60 | 0.460 | 5.651 |
| 512 | A | 2 | 8/116 | 6.9% | 5/60 3/56 | 0.460 | 7.946 |
| 512 | A | 3 | 11/168 | 6.6% | 5/60 3/56 3/52 | 0.460 | 10.368 |
| 512 | A | 4 | 12/216 | 5.6% | 5/60 3/56 3/52 1/48 | 0.460 | 12.924 |
| 512 | B | 1 | 7/60 | 11.7% | 7/60 | 0.756 | 7.983 |
| 512 | B | 2 | 10/116 | 8.6% | 7/60 3/56 | 0.756 | 10.306 |
| 512 | B | 3 | 13/168 | 7.7% | 7/60 3/56 3/52 | 0.756 | 12.593 |
| 512 | B | 4 | 13/216 | 6.0% | 7/60 3/56 3/52 0/48 | 0.756 | 14.969 |
| 8192 | A | 1 | 5/60 | 8.3% | 5/60 | 0.475 | 5.769 |
| 8192 | A | 4 | 12/216 | 5.6% | 5/60 3/56 3/52 1/48 | 0.475 | 12.722 |
| 8192 | B | 1 | 7/60 | 11.7% | 7/60 | 0.775 | 8.038 |
| 8192 | B | 4 | 13/216 | 6.0% | 7/60 3/56 3/52 0/48 | 0.775 | 14.929 |
| 24576 | A | 1 | 5/60 | 8.3% | 5/60 | 0.479 | 5.686 |
| 24576 | A | 4 | 12/216 | 5.6% | 5/60 3/56 3/52 1/48 | 0.479 | 12.635 |
| 24576 | B | 1 | 7/60 | 11.7% | 7/60 | 0.777 | 8.022 |
| 24576 | B | 4 | 13/216 | 6.0% | 7/60 3/56 3/52 0/48 | 0.777 | 15.199 |

**Gate 1 (the plan's k=2 acceptance bar, >= 25%) is missed on every family and context:** 6.9% (A,
512) and 8.6% (B, 512). **The interesting number is the shape of the curve:** depth-1 acceptance is
8.3% (A) / 11.7% (B) and it does not grow with k - offsets 2-4 add 3/56, 3/52 and 1/48 (0/48 for
family B at k=4), so each extra draft costs a row and buys almost nothing. This is the same 8%
ceiling the 2026-11-25 variant ladder and the 2026-11-28 gate saw, now per offset.

**No speed claim follows, and none is made.** The hosts columns show why: a scored row costs
12.3x a plain row for family A at 512 (5.651 s vs 0.460 s), because the CPU engine verifies one row
per forward pass - the sweep measures acceptance, not a rate a user can have. Whether a kernel at
k=2 could beat plain greedy with a 6.9-8.6% acceptance rate is exactly what the plan's speedup
formula must decide, and this page does not run that kernel.

The numbers above are derived from the tracked rows by `assemble.py` and re-derived by
`docs/claims/mtp-acceptance-sweep-20261126.json` (`record.json` pointers), so a row edit fails
`tools/check_claims.py` rather than silently moving a table cell.
