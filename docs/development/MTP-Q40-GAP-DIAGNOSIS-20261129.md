# The q40 replay's 3.4 row gap: head state, not head arithmetic

Date: 2026-11-29. Branch `merge/upstream-0.8.0`. CPU only (numpy heads, no OpenCL device, no
engine): workload = the three recorded prompts of
`docs/benchmarks/2026-11-28-i7-8086k-arc-a770-mtp-gate/gate-q40.npz`, pack
`~/.kindi/packs/bonsai-2.5-27b-mtp`, sidecar `mtp_blk64.npz`, GGUF
`Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`.

## Short answer

The two heads do not compute differently. On the artifact's first round their embedding row, their
`hin`, their normalised `hin`, all seven norms and all eight matrices are **bit-identical**, and
each head's row is within ~1e-5 of the recorded row vector, well inside the 4.3e-04 band. The
3.4 gap appears only when one replayed head is driven through all three prompts **without
`reset()`**: `mtp_cpu.Head.row` keys its K/V window by absolute position and masks
`pos - window < kp <= pos`, so the second prompt's early reads see the *first* prompt's draft rows as
if they were its own context. `score_drafts` starts every prompt from `drafter.reset()`, so the
recorder and the pre-fix replay were comparing different states. With a per-prompt reset the same
rows replay at a worst gap of 2.098e-05, which is the number the device run reproduces.

The 2026-11-27 page's 45/45 is **not reproducible from that page**: it stores no CPU-side drafts and
no row vectors, and its stored `arc_drafts` score 69/162, not the 13/162 it reports. A fresh tracked
run on the same three prompts reproduces both 45/45 and 13/162.

## Reproducing

```sh
python tools/mtp_gap_probe.py --pack ~/.kindi/packs/bonsai-2.5-27b-mtp        --sidecar ~/.kindi/packs/bonsai-2.5-27b-mtp/mtp_blk64.npz        --gguf ~/.kindi/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf        --artifact docs/benchmarks/2026-11-28-i7-8086k-arc-a770-mtp-gate/gate-q40.npz
```

It prints the two sections below and takes about a minute (the GGUF head is 239 MB; the probe reads
tensors only, it never runs the model).

## 1. The inputs, as each head sees them

Round 0: `q=10`, draft token 271, `max|hin| = 392.096`, `max|rowvec| = 30.823`. `mtp_cpu.Head` reads
`blk.64` from the GGUF; `intel_mtp.Head` reads the sidecar and the pack.

| quantity | max difference |
|---|---|
| embedding row (what each head combines with `hin`) | 0.000e+00 (arrays equal) |
| `hin -> _hin` (both heads `hidden="raw"`) | 0.000e+00 |
| `hin -> rms(hin) * h_norm` | 0.000e+00 (`max|h| = 48.573`) |
| 7 norms (`h_norm`, post, out, …) | 7/7 identical |
| 8 dequantised matrices | 8/8 identical |
| row output vs the recorded row vector | cpu 7.153e-06, arc 1.335e-05 |

So the embedding row, the residual and every weight both heads touch are the same numbers; a
3.4 gap cannot come from any of them. (The probe reports the CPU head against the *recorded* row and
does not need a device: the recorded row is the reference.)

## 2. Where 3.4 comes from

One replayed head, 3 prompts x 15 rounds, first-round gap per prompt and the worst gap overall:

| replay loop | prompt 0 | prompt 1 | prompt 2 | worst |
|---|---|---|---|---|
| reset per prompt (`score_drafts`) | 1.335e-05 | 1.144e-05 | 1.240e-05 | **2.098e-05** (prompt 0 round 5) |
| no reset (pre-fix `replay`) | 1.335e-05 | **1.969e+00** | 1.240e-05 | **3.398e+00** (prompt 1 round 2) |

The 1.969 is exactly the "round 0" gap in the first abort's message: the message printed the round
index without the prompt index, so prompt 1's round 0 looked like the artifact's first row. The worst
breach is prompt 1, round 2. Prompt 2 stays clean in this artifact only because its `q` (7) is
smaller than prompt 1's first draft position (10), so the `kp <= pos` mask excludes those slots.

The mechanism is in `kindi/mtp_cpu.py`: `Head.row` writes `slot = pos % window` and reads
`ok = (kp <= pos) & (kp > pos - window)`; `Head.reset()` zeroes `K`, `V` and fills `kp` with
`-(1 << 30)`. Nothing else clears `kp`, and `draft()` takes the position from the prefix length
instead of replaying the prefix, so a head that is not reset starts the next prompt with the previous
prompt's positions alive in the window. `tools/mtp_same_rows.py replay` now calls `head.reset()` at
the start of every prompt and the abort message names the prompt as well as the round.

## 3. Is the 2026-11-27 45/45 page reproducible?

No — not from the page. `docs/benchmarks/2026-11-27-i7-8086k-arc-a770-mtp-accept/results.json`
stores, per row, `ids`, `tokens`, `arc_drafts`, `accepted`, `offered`, `depth` and
`draft_rounds_identical`, and nothing else. Rescoring its own `arc_drafts` with the same
`score_drafts` rule gives:

| row (prompt) | recorded accepted | recorded rounds identical | rescored | rounds whose drafts are the model's own future tokens |
|---|---|---|---|---|
| In one sentence: what is a ternary weight? | 2/54 | 15/15 | 2/54 | 0/15 |
| 2 + 2 = ? Answer with the number only. | 7/54 | 15/15 | 13/54 | 1/15 |
| List the first five prime numbers. | 4/54 | 15/15 | 54/54 | 15/15 |
| **total** | **13/162** | **45/45** | **69/162** | |

Three separate reasons the page cannot back its own table:

1. **No CPU baseline is stored.** `method` says "per-round residual and `mtp_cpu.Head` drafts
   recorded", but the rows carry only `arc_drafts`; `draft_rounds_identical: "15/15"` is an
   assertion with nothing in the file to compare it against.
2. **No row vectors are stored.** Even with both draft lists, the ~2e-5 elementwise agreement quoted
   in its README would need `rowvec` rows, which this file does not have.
3. **The stored lists contradict the counts.** Row 3's drafts are verbatim future tokens (54/54
   under the scoring rule, every round), which is what a list of the model's own tokens scores, not
   a head's drafts at 8% acceptance. Rows 1 and 2 disagree with their own recorded counts.

The page's README already carries an integrity note saying the stored lists score 69/162 and that
nothing should be derived from them; this record quantifies it per row.

What *is* reproducible is the re-run: `gate-q40.npz` stores `ids`, `tokens`, `base`, `rowpos`,
`resid`, `rowvec`, `drafts` (CPU head), `arc_drafts` and `arc_row0` for each prompt, and
`tools/mtp_same_rows.py rescore` gives 13/162 with depth [3, 2, 5, 3] from the replayed drafts, while
the probe above puts every one of the 45 rounds inside 2.098e-05. That is the evidence
`docs/claims/arc-a770-mtp-gate-20261128.json` cites, and the reason `docs/MTP.md` now says the page
cannot reproduce either figure by itself.

## Consequences

- The 2026-11-27 page stays as a live-run record (its table is what ran) but is not evidence: no
  claim may cite its 45/45 or its ~2e-5 elementwise figures. The tracked gate artifact is the
  evidence.
- A replay must reset per prompt; the tool does and the probe measures both ways so the difference
  is visible instead of silent.
- `KINDI_MTP_MODE` default is unchanged (`q40`). Nothing here argues for `i8`.
