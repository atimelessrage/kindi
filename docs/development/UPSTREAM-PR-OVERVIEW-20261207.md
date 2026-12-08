# Upstream PR overview — 2026-12-07

> **Superseded 2026-12-08.** #87 is now at `789ce77` (125 files) and #108 was opened; the live
> queue is [`UPSTREAM-CONTRIBUTION-PLAN.md`](../../UPSTREAM-CONTRIBUTION-PLAN.md) §2.1. This page
> is the dated 2026-12-07 summary, and its #87 content is historical.

- **Baseline:** official Kindi `v0.9.6` (`93ac6b0`)
- **Fork author:** `atimelessrage`
- **Scope:** all 14 open PRs from this author; no new PR opened
- **Code changes in this pass:** none; #87 and #98/#99 received body updates only
- **Canonical queue:** [`UPSTREAM-CONTRIBUTION-PLAN.md`](../../UPSTREAM-CONTRIBUTION-PLAN.md)

> The text in “Copy-ready maintainer summary” is safe to paste into a GitHub comment or
> email. It contains public PR numbers, commit ids and test counts only — no credentials,
> tokens, local paths, model files or weights.

## Copy-ready maintainer summary

Prepared 2026-12-07 for @ahtx. All 14 open PRs from `atimelessrage` were checked against
official Kindi `v0.9.6` (`93ac6b0`). No new PRs were opened.

### Intel 1.0 lane

| PR | Status | 0.9.6 | Verification |
|---|---|---|---|
| [#87](https://github.com/ahtx/kindi/pull/87) Arc A770 probe + decode engine | draft, GitHub clean | branch contains 0.9.6; body refreshed to head `8726dd5` | 94 files, +24,482/−38; 310 passed, 8 skipped; config/compile/diff clean; no fresh A770 run |
| [#53](https://github.com/ahtx/kindi/pull/53) read-only Intel probe and loud `KINDI_DEVICE=intel` refusal | ready, GitHub clean | branch contains 0.9.6; body current | 5 files; 16 passed; recorded fixtures only |

These are the two starting points you named on 2026-12-01. #87 is the OpenCL probe +
Arc engine rebase; #53 is the small discovery half. #87 remains draft; #53 is ready for
review. Resident decode/fusion and the 5-trit Arc speedup are follow-ups, not part of
#87; they stay behind the Arc engine review. Earlier backend-choice evidence: synthetic
packed-ternary GEMV at 4096x8192 is 0.0690 ms / 129.88 GB/s / 972.80 GFLOP/s with
`rows4` (1.357x the scalar kernel, bit-exact); this is a kernel A/B, not steady-state,
and int8 matrix throughput is not yet measured on this head.

### Dory

| PR | Status | 0.9.6 | Verification |
|---|---|---|---|
| [#98](https://github.com/ahtx/kindi/pull/98) Dory GGUF intake and virtual layer map | ready, GitHub clean | prepared on 0.9.0; merges cleanly with 0.9.6; body updated | 39 passed, 1 skipped; also passes on a local 0.9.6 merge |
| [#99](https://github.com/ahtx/kindi/pull/99) diagnostic NumPy Dory reference | draft, GitHub clean | prepared on 0.9.0; merges cleanly with 0.9.6; body updated | 89 passed, 1 skipped on a local 0.9.6 merge; exactness gate 3/4 at k=1 and 3/4 at k=2 |

No Dory engine or support claim. #98 is intake only; #99 stays draft until the exactness
gate reaches 4/4. Both are merge-clean rather than rebased: their branches were prepared
on 0.9.0 and require no 0.9.6 behavior, so rebasing would only move the heads.

### Held

| PRs | State | Why |
|---|---|---|
| [#55](https://github.com/ahtx/kindi/pull/55) adaptive draft policy | open, local merge clean, GitHub mergeability unknown | your 0.9 speed gate measured no gain and exact tokens; no newer per-card startup-cost result exists |
| [#66–#71](https://github.com/ahtx/kindi/pull/66) backend contract and adapters | open, 3 local conflicts each with 0.9.6 | one dependency stack; waiting for your review order, not a 0.9.6 migration |
| [#77–#79](https://github.com/ahtx/kindi/pull/77) tandem runtime, placement and memory | open, 5/5/7 local conflicts with 0.9.6 | same stack; not rebased before you name the first review |

The nine backend/tandem PRs are one dependency stack, not nine independent changes. I did
not rebase them because that would create nine conflicted threads before you pick the
review order.

### What changed

Body-only updates: #87 now names head `8726dd5`, both commits and its 94-file scope;
#98/#99 now record the clean 0.9.6 merge. No code branch was pushed, rebased or
force-pushed. #53 and #55 are untouched. The edited bodies contain no credentials, model
weights or private paths.

The next decision is which Intel PR you want to review first: #53 is the smallest, #87 is
the Arc reference.

## Verification

| Check | Result |
|---|---|
| #87 `python -m pytest -q` at `8726dd5` | 310 passed, 8 skipped |
| #87 `kindi.config_reference --check`, `compileall`, `git diff --check` | green |
| #53 `tests/test_intel.py` | 16 passed |
| #98 `tests/test_dory.py` at head | 39 passed, 1 skipped |
| #98 on a local 0.9.6 merge | 39 passed, 1 skipped |
| #99 `tests/test_dory.py tests/test_dory_reference.py` at head | 89 passed, 1 skipped |
| #99 on a local 0.9.6 merge | 89 passed, 1 skipped |
| Body secret/private-path scan (#87, #98, #99) | no token or private-path matches |
| Live A770 run on the new heads | not run |
