# Test-architecture pass: 2026-11-28

The test additions from the audit turns were reviewed against a black-box, requirement-driven
standard and rewritten where they asserted internal calls. Recorded here because one rewrite found a
shipped defect.

## The standard

[`.agents/skills/test-architecture/SKILL.md`](../../.agents/skills/test-architecture/SKILL.md): test
public interfaces and invariants (idempotence, equivalence across input forms, state-machine laws,
monotonicity), fake only external boundaries, never assert internal call counts or private state,
and name the requirement in every test. At the time of this pass `hypothesis` was not pinned in
`tests/requirements-test.txt`, so generators were explicit `parametrize` rows (the id carries the
seed) instead. It is now pinned, and the property harnesses use Hypothesis shrinking.

## Defect found by the rewrite: `serve --turbo` was inert

`kindi/__main__.py` parsed `--turbo` and `cmd_serve` acted on `cfg["turbo"]`, but nothing translated
the flag into the config or the environment, so the flag did nothing. Upstream 0.8.0 sets
`KINDI_TURBO=1` in `main()` before the config load; the port had dropped that line. The previous
test called `cmd_serve` with a hand-built `cfg`, so it could not see the gap. Fixed in `main()`.

## Test changes

| test | before | now |
|---|---|---|
| `tests/test_tp_launch_guard.py` | asserted the last driver call selected the caller's context | post-condition over public `feed`/`feed_batch`: the current context is the caller's after every call, parametrized over the launch that fails (1, 2, 3, last), plus "a failed call does not change the next call's starting point" |
| `tests/test_intel_mtp.py::test_mtp_draft_reads_the_sidecar_that_is_on_disk` | patched the head class and counted builds | real synthetic sidecars: same file gives the same draft, and after an in-place regeneration the draft equals a head built from the new file and differs from the old one (`tests/test_intel_step.py` no longer carries a mock-based copy) |
| `tests/test_cpu_batch_synth.py::test_rollback_matches_a_reference_engine_that_never_batched` | new | state-machine law: after `step_batch` and `batch_rollback(keep)`, `save_state()` and the next `step()` equal a reference engine that only ever fed `keep` of those rows, for `keep` 0..3 |
| `tests/test_mmproj.py::test_rss_bytes_tracks_a_deliberate_allocation` | a plausible-but-unbounded value | touching 64 MiB must raise the reading by at least half of it |
| `tests/test_best_of_upstream.py` | mocked CLI helpers and asserted the environment | `cli.main(["serve", "--turbo"])` through the real config load and `_require_pack`, with only the GPU serve build faked; equivalence across the three documented forms (env, config, flag); the table driven from `turbo.SETTINGS`; `--explain` serves nothing and applies no setting |

## Gaps and assumptions

- The GPU-bound rows stay unverified without a device: turbo's speed effect, the 2.5 27B MTP draft
  on the Arc, and `tp.py`'s real two-card launch. The tests above pin the contract, not the speed.
- `batch_rollback`'s return value is "rows replayed", not "rows kept" (0 both when nothing was
  undone and when every row ran); the tests assert the state, never the count.
- `serve --turbo` fakes `kindi.server.serve`: the engine build needs a pack and a device.

## Checks

`python -m pytest` on the five files (all green), `tests/test_docs_links.py`,
`tools/check_python_quality.py`, `tools/check_claims.py`, `python -m compileall -q kindi tests`.
