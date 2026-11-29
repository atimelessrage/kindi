# Arc MTP live gate: `KINDI_MTP_MODE=i8` vs `q40` (2026-11-28)

Requested run: the token-identity gate on the Arc for the int8 head against the f32 head, using
`tools/mtp_same_rows.py record|replay|rescore`. The default was **not** changed (`q40` stays the
default; the user asked for that explicitly). Numbers below are this run's own report; the artifact
lives in the temp folder named at the bottom, not in the repository.

Host: i7-8086K, Arc A770 (driver 32.0.101.9175), Windows. Tree: `merge/upstream-0.8.0` at `5c31c1d`
plus the uncommitted review work of the same session. Pack and head:
`~/.kindi/packs/bonsai-2.5-27b-mtp` (`hadamard_block` 1024, `source_sha256` `e0fc5f3d...`) and
`~/.kindi/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`; the sidecar's `meta_json` names that same
GGUF, and the pack's `token_embd.weight` row, the sidecar's eight matrices and seven norms and the
GGUF's blk.64 head all agree bit-for-bit (checked offline, see "Diagnosis" below).

## Commands

```sh
python tools/mtp_same_rows.py record --pack <pack> --gguf <gguf> --tokens 16 --out rows.npz
python tools/mtp_same_rows.py replay --artifact rows.npz --pack <pack> --sidecar <pack>/mtp_blk64.npz        --out rows-q40.npz --mode q40
python tools/mtp_same_rows.py replay ... --out rows-i8.npz --mode i8 --atol 1e6
python tools/mtp_same_rows.py rescore --artifact rows-q40.npz --k 4
```

`record` (CPU, 3 prompts x 16 tokens, 15 rounds each): engine ready in 115.1 s, then all three
prompts recorded. `replay`: Arc head built from the 239 MB sidecar, every stored row re-run through
the device fold + output GEMV.

## Result

| arm | identical rounds | rowvec gap (worst) | arc accept @k=4 | verdict |
|---|---|---|---|---|
| `q40` (f32 `Head`) | **45/45** | **2.098e-05** | 13/162 (8.0%), depth [3, 2, 5, 3] | **pass** |
| `i8` (`I8Head`) | 16/45 | 3.020e+00 | 11/162 (6.8%), depth [3, 1, 5, 2] | passes its own band (below) |

The `q40` arm is inside the tool's band (`atol 1e-4 + rtol 1e-5 * max|rowvec|` = 4.08e-04 at the
worst row) on all 45 rounds and reproduces the 2026-11-27 page's **13/162 at k=4 with depth
[3, 2, 5, 3]** and its 3/45 at k=1 from a fresh artifact. The Arc f32 head is the CPU head, which is
what the 2026-11-27 page claimed; the claim now has a re-run behind it.

`i8` keeps only 16 of the 45 rounds' draft lists and loses 2 of the 13 acceptances. Its row gap is
1.6e+00 at round 0 and 3.0e+00 at worst - far outside the f32 band, which is what `I8Head`'s own
docstring predicts ("the requant is lossy (small weights in outlier rows round to zero), so this
path carries a tolerance contract, not the f32 Head's token-identity gate"). Running it with the
band opened only changes what the tool reports, not the outcome: **`i8` may not replace `q40`** on
this evidence, and the default stays `q40`. A fair int8 acceptance comparison needs its own band
derived from the requant error, not the f32 band, and that is not claimed here.

## Diagnosis: the first replay's 3.4 gap was the tool, not the head

The first attempt of this session reported `q40` 38/45 with a 3.398 rowvec gap and refused to reach
the band even at round 0. Three offline checks (CPU only, no device) localised it:

1. **Weights and inputs agree.** On a recorded row, `mtp_cpu.Head` (GGUF) and `intel_mtp.Head`
   (sidecar) produce bit-identical embedding rows, all seven norms and all eight dequantised
   matrices (0.000e+00 max diff), and the sidecar head's row output matches the recorded row vector
   to 1.7e-05.
2. **The replay loop carried state across prompts.** `replay` built one head for the whole artifact
   and never reset it between prompts, so prompt 1 and 2 replayed their first rows against prompt
   0's K/V ring. The recorder resets per prompt (`score_drafts` calls `drafter.reset()`), so the two
   sides of the comparison had different state. With `head.reset()` at the start of each prompt the
   same offline replay drops from 3.398 to **2.098e-05**, and the device run reproduces 45/45.
3. **The error message could not be trusted either.** The breach was reported as "round 0" for every
   prompt, and the worst round was not recorded, so a later round's failure looked like a round-0
   failure. `replay` now reports `prompt N round R` and stores `rowvec_gap_round`.

Regression: `tests/test_mtp_same_rows.py` asserts the replay stub's head is reset exactly once for
a one-prompt artifact (`made["resets"] == 1`); removing the reset fails that test.

Confirmed again on 2026-11-29 with `tools/mtp_gap_probe.py` (CPU only, no device): the embedding row,
`_hin`, `rms(hin) * h_norm`, all 7 norms and all 8 matrices are 0.000e+00 apart between the GGUF and
sidecar heads, and the only difference the two loops produce is the ring. First-round gaps per
prompt are 1.335e-05 / 1.969e+00 / 1.240e-05 without a per-prompt reset (worst 3.398 at **prompt 1
round 2**) and 1.335e-05 / 1.144e-05 / 1.240e-05 with it (worst 2.098e-05). The same probe re-scored
the 2026-11-27 page's stored rows (69/162; its third prompt's lists are verbatim future tokens) and
found no CPU drafts in that file to check its 45/45 against: see
[MTP-Q40-GAP-DIAGNOSIS-20261129.md](MTP-Q40-GAP-DIAGNOSIS-20261129.md).

## Second tool defect: `rescore` scored the CPU arm

`rescore` read `prompts[r]["drafts"]` (the CPU head's, written by `record`) and ignored
`arc_drafts` (the replayed head's). Both arms of the A/B therefore printed identical numbers -
13/162, depth [3, 2, 5, 3] for `q40` *and* for `i8`, which is how it was noticed. It now takes
`--arm {auto,recorded,arc}` (default `auto` = arc when the artifact has been replayed), prints the
arm it scored, and refuses `--arm arc` on an un-replayed artifact. With that fixed, the same two
artifacts separate: 13/162 (`q40`) vs 11/162 (`i8`). Regression:
`test_rescore_scores_the_replayed_arm_and_says_which_it_used`.

## Defect found and fixed on the way

The first replay could not start at all:

```
AttributeError: '_Device' object has no attribute 'enqueues'
  kindi/intel_step.py:1178  self.dev.write(self.conv_state, self._conv_zeros, ...)
```

`_Device.__init__` had `self.enqueues = 0` folded into the end of the `attn_options` comment line
(`intel_step.py:757`), so the counter never initialised and the first device write raised. Introduced
by `0da9678` ("Build the attn kernels without half8 instead of refusing the pack"); the CPU tests
missed it because they build `_Device` through `__new__`. Fixed by splitting the line, with
`tests/test_intel_step.py::test_the_device_initialises_its_counters_before_setup` (asserts the
counters exist when `_setup` runs; mutation restores the folded comment and the test fails).

## Tool change needed for the run

`replay` hard-coded `intel_mtp.Head`, so it could not replay the `i8` arm at all. It takes `mode`
(`--mode q40|i8`, default `KINDI_MTP_MODE` then `q40`), builds through `intel_mtp.open_head`, and
records `replay_mode` in the artifact so an A/B names its own arm.

## The int8 tolerance contract (derived 2026-11-28)

`i8` requants the same Q4_0 rows, so comparing it to the f32 head's 4.08e-04 band measures the
quantiser, not the head. Its band is derived from the requant error, measured on the 239 MB sidecar
with both heads in numpy (CPU only, `Head.from_sidecar` against `I8Head.from_sidecar`, so the
comparison isolates the requant and involves no device or GGUF):

| quantity | measured |
|---|---|
| per-weight error bound | 0.5 step of the row scale = **3.94e-03** of the row's max (round-to-nearest; every row hit it exactly) |
| weights rounded to zero | 11.7% (`gate`) to 21.8% (`fc`) |
| per-matrix Frobenius error | 0.87%-1.36% for seven matrices, **12.9% for `fc`** (its rows are the most outlier-dominated) |
| head row error over 45 rounds | **max 0.117** of the row's own max, mean 0.047, p90 0.057 |
| accept share at k=4 | 11/162 vs 13/162 = **0.85** |

The row error is ~30x the per-weight error because eight GEMVs and seven norms compose it, and `fc`
alone carries 12.9% Frobenius error. The contract therefore asserts three things, all in
`kindi/intel_mtp.py`:

- **band**: every replayed row within `I8_ROW_RTOL` = **0.20** of that row's own max
  (`I8_ROW_ATOL` = 0) - the measured worst row with 1.7x margin. `intel_mtp.row_band("i8")` returns
  it and `tools/mtp_same_rows.py replay --mode i8` uses it unless a flag overrides; the f32 head
  keeps 1e-4 + 1e-5 * max|row|. Token identity is recorded for both arms but not required of i8.
- **accept share**: to replace the f32 path, i8 must keep `I8_ACCEPT_SHARE` = **0.75** of that
  arm's accepted drafts on the same artifact (0.85 measured). Identity counts are not the decision
  metric: 16/45 identical with 11/162 accepted is two lost acceptances, not a broken head.
- **no opened bands**: the tool has no default that widens a band by hand; an explicit
  `--atol`/`--rtol` is an override, and the artifact records it (`band_atol`, `band_rtol`).

Replayed on the same artifact with the defaults after the change: `--mode i8` exits 0 at a
3.020e+00 gap (rows up to 40.5, i.e. 0.075 of max on that row; the 45-round worst is 0.117) with
identity 16/45 and 11/162 accepted, while `--mode q40` stays 45/45 at 2.098e-05. So the int8 arm now
passes or fails on its own terms, and `q40` remains the default.

## Open, and not concluded here

- `docs/MTP.md`'s 13/162 entry now cites this re-run; the 2026-11-27 page's own stored `arc_drafts`
  still re-score 69/162 and its prompt 3 lists are future tokens, so that page remains unreproducible
  from its own file.
- Artifacts are tracked now: `docs/benchmarks/2026-11-28-i7-8086k-arc-a770-mtp-gate/` holds
  `gate-q40.npz` and `gate-i8.npz` (each round's replayed draft list and first-row vector), the three
  logs and the page, and `docs/claims/arc-a770-mtp-gate-20261128.json` re-derives the identity counts,
  accept counts and row-vector gaps from those files with the checker's `npz` kind. The CPU recording
  (`rows.npz`) and the earlier flood experiments stay in `%LOCALAPPDATA%/Temp/kindi-mtp-gate/`.
