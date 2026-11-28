# Arc A770 MTP gate: the `q40` and `i8` heads on the same recorded rows (2026-11-28)

The token-identity gate for the 27B Bonsai 2.5 MTP head on the Arc A770, in both compute modes, with
the artifacts and logs kept so every figure on this page can be re-derived without the device.

Host: i7-8086K, Arc A770 (driver 32.0.101.9175), Windows. Tree: `merge/upstream-0.8.0` at `b3a9f97`
plus this page. Pack `~/.kindi/packs/bonsai-2.5-27b-mtp` (`source_sha256` `e0fc5f3d...`,
`hadamard_block` 1024), head sidecar `mtp_blk64.npz` (239 MB, blk.64, 24 heads x 256, window 64)
which `meta_json` says came from `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`, the same file the CPU
head reads.

## What was run

```sh
python tools/mtp_same_rows.py record --pack ~/.kindi/packs/bonsai-2.5-27b-mtp \
       --gguf ~/.kindi/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --tokens 16 --out rows.npz
python tools/mtp_same_rows.py replay --artifact rows.npz --pack <pack> --sidecar <pack>/mtp_blk64.npz \
       --out gate-q40.npz --mode q40
python tools/mtp_same_rows.py replay --artifact rows.npz --pack <pack> --sidecar <pack>/mtp_blk64.npz \
       --out gate-i8.npz --mode i8
```

`record` (CPU engine, 3 prompts x 16 tokens, 15 rounds each, engine ready 115.1 s) stores each
round's residual row, the CPU head's first-row vector and its draft list. `replay` re-runs every
stored row through the Arc head - the sidecar's Q4_0 matrices, the device fold and the ternary head
GEMV - and appends the replayed draft lists and the replayed first-row vectors.

## Result

| arm | identical rounds | rowvec gap (worst) | accepted @ k=4 | band used |
|---|---|---|---|---|
| `q40` (f32 head) | **45/45** | **2.1e-05** | 13/162 (8.0%), depth [3, 2, 5, 3] | 1e-4 + 1e-5 * max\|row\| |
| `i8` (int8 resident) | 16/45 | 3.0 | 11/162 (6.8%), depth [3, 1, 5, 2] | 0.20 * max\|row\| (its own band) |

The f32 head reproduces `mtp_cpu.Head`'s tokens on all 45 rounds and its row vectors within 2.098e-05,
which is below the 4.08e-04 band the gate uses: the Arc path (fold, dequant, device GEMV) is exact
against the CPU head on these rows.

The int8 arm requants the same rows, so it cannot reach that band and is not judged by it: 3.020e+00
on a row whose own max is 40.5 (0.075 of the row) passes the derived 0.20 band, and 11/162 against
13/162 is 0.85 of the f32 arm's acceptances, above the 0.75 floor a promotion would need. It keeps
16 of the 45 draft lists; that is the requant, not a broken head. The derivation of both constants
is in `docs/MTP.md` and `docs/development/MTP-MODE-GATE-20261128.md`.

## What a reader can re-derive

`gate-q40.npz` and `gate-i8.npz` each hold, per prompt, `ids`, `tokens`, the recorded `resid` rows,
`rowvec` (the CPU head's first-row vectors), `drafts` (its draft lists), plus the replayed
`arc_drafts` and `arc_row0` (one vector per round, what the gap is measured on) and a `meta_json`
with the mode, the band and the summary counts.

- `python tools/check_claims.py` re-derives all six figures above from these files (claim
  `arc-a770-mtp-gate-20261128`) - the identity counts, the largest rowvec gap per arm, and both
  accept counts - so none of them live only in prose.
- `python tools/mtp_same_rows.py rescore --artifact gate-q40.npz --k 4` re-scores the replayed drafts
  offline, with no device and no pack.

## Notes and limits

- No verify loop and no speed claim: T-token verify measured at ~= T single steps on this head, so a
  draft removes no work yet (`docs/MTP.md`).
- Only the gate was run. There is no without-MTP baseline, no k sweep and no other prompt set here;
  the three prompts are `mtp_same_rows.py`'s built-in ones.
- The recording (`rows.npz`, 1.8 MB) stays out of the tree: the two replay artifacts carry every
  recorded row and draft list, so nothing that is claimed depends on it. Its `record.log` is kept.
- Local paths in `meta_json` and the logs are rewritten to `~/.kindi` and `%LOCALAPPDATA%`; nothing
  else in the artifacts was edited (the arrays are the tool's own output and the claim re-scores
  them from scratch).
