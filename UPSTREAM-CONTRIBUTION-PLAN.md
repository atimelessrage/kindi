# Upstream merge and contribution plan — after Kindi 0.9.6

- **Date:** 2026-12-07
- **Upstream:** [`ahtx/kindi`](https://github.com/ahtx/kindi)
- **Official baseline:** `v0.9.6` = `93ac6b0` (released 2026-12-05)
- **Current code baseline:** `b8fcd93` on `merge/upstream-0.8.0`; 0 behind / 1,350 ahead
  of `v0.9.6`, 1,581 changed files (+312,664/−5,070), 1,732 tracked files against 295;
  this docs update adds no code
- **Official merge:** `860d55b` — v0.9.6 plus the fork's Qwen4/A3B work; 47 commits
  before the `b8fcd93` code baseline
- **Comparison:** [`UPSTREAM-COMPARISON.md` §0](UPSTREAM-COMPARISON.md#0-current-state-on-official-096)
- **Fork PR author:** `atimelessrage`
- **Supersedes:** [`docs/development/UPSTREAM-CONTRIBUTION-PLAN-20261205.md`](docs/development/UPSTREAM-CONTRIBUTION-PLAN-20261205.md)
- **Status:** plan and live-state audit. #87's code is current; its description still
  needs a body-only refresh. No PR was pushed, closed, reopened or edited while
  preparing this file; the body refresh remains outstanding.

> This is the current merge/contribution plan. `docs/development/MERGE-PLAN-v0.8.0.md`
> is the historical v0.8.0 merge record and is not the plan for 0.9.6.

---

## 1. Decision

**Open no new pull request now.**

The only immediate PR change is a **body-only refresh of #87**. Its code head is already
the 0.9.6 rebase, but the description still names the earlier `a40c79c` head and says
“1 commit”. The live head is `8726dd5` with two commits. There is no code update to push.

**Update vs create at a glance:** update #87's description only; #53 needs no edit;
**create no new PR** for 0.9.6 compatibility. Do not rebase the held #66–#79 stack just
because the tag moved.

The rest of the queue stays as it is:

| Action | PRs | Why |
|---|---|---|
| **Refresh body only** | **#87** | Live head is `8726dd5`; the body names `a40c79c` and one commit. The second commit is a two-line test cleanup required by 0.9.6. |
| **No action** | **#53** | Head, base and body match the canonical ledger in §2.1; no change. |
| **Leave** | **#98, #99** | Both still merge cleanly with 0.9.6. #98 is ready; #99 is a draft with the Dory exactness gate still open. Do not create a base-only notification. |
| **Leave** | **#55** | The maintainer asked for a per-card startup-cost result. We have no newer result; do not re-open the measurement debate. |
| **Leave** | **#66–#71, #77–#79** | Nine branches based on `v0.7.1` still conflict with 0.9.6. Rebasing the stack now would create nine review threads with no review slot. |
| **Do not touch** | **#47–#52, #54, #56–#65, #72–#76, #85, #96, #97** | Closed/shipped, or replaced by #98/#99. A body edit would only notify. |

The queue remains **14 open PRs authored by `atimelessrage`**. This plan adds a
fifteenth PR: **no**.

The maintainer’s latest signal is still the 2026-12-01 comment on #87 and #53: Intel
Arc is on the 1.0 plan, starting from those two PRs; the backend and tandem stack waits
for a later review. Nothing in 0.9.6 changes that ordering.

---

## 2. Live baseline

| Item | State |
|---|---|
| Official release | `v0.9.6`, tag object peels to `93ac6b0` (2026-12-05) |
| `origin/main` | `93ac6b0` — same commit as `v0.9.6` |
| Fork code baseline | `b8fcd93`: **0 behind / 1,350 ahead** of `v0.9.6`; **1,581 changed files (+312,664/−5,070)**; **1,732 tracked files against 295**; **199 test modules**; **75 benchmark evidence READMEs**; **31 requirements**; **82 claims gates / 948 numbers** |
| Official merge | `860d55b`; all official 0.9.6 behavior merged; 47 commits before the `b8fcd93` code baseline |
| PR inventory | 19 open PRs total; **14 authored by `atimelessrage`** (7 draft) |
| #87 head | `8726dd5` on `arc-a770-0.7.2`; `94 files, +24,482/−38` against `v0.9.6`; body still names `a40c79c` and one commit |
| #53 head | `e3994be` on `pr/07-intel-probe`; `5 files, +1,386/−5` against `v0.9.6` |
| #87 state | open, draft; local 0.9.6 merge clean; GitHub **mergeable: true**, **mergeable_state: clean** |
| #53 state | open, non-draft; local 0.9.6 merge clean; GitHub **mergeable: true**, **mergeable_state: clean** |
| New PRs required | **None for 0.9.6 compatibility**; deferred candidates are in §6 |

`v0.9.6` is a bug-fix release over 0.9.5/Qwen4; it does not change the Arc or Intel
interfaces. The two rebased Intel PRs are already on its exact tag.

### 2.1 Live open-PR ledger

This table is the canonical live state. §1 and §7 refer to it rather than carrying
separate hashes.

“0.9.6 merge” is a local `git merge-tree --write-tree` against `93ac6b0` using the
**live GitHub head**, not the older local branch. GitHub reports **mergeable: true** and
**mergeable_state: clean** for #87 and #53; several held branches still return `unknown`
until it computes mergeability. The local merge remains the stronger signal for the stack.

| PR | Branch | Live state | 0.9.6 merge | Action |
|---:|---|---|---|---|
| **#53** | `pr/07-intel-probe` | open | clean | **No action.** Body is current. |
| #55 | `pr/09-adaptive-draft` | open | clean | **Leave.** Maintainer measured no win; asked for per-card cost only. |
| #66 | `pr/23-backend-contract` | open | 3 conflicts: `__main__.py`, `config.py`, `engine.py` | **Hold.** |
| #67 | `pr/24-bonsai-adapter` | open, draft, GitHub `dirty` | 3 conflicts: same set | **Hold.** |
| #68 | `pr/25-gemma4-adapter` | open, draft | 3 conflicts: same set | **Hold.** |
| #69 | `pr/26-lightning-adapter` | open, draft | 3 conflicts: same set | **Hold.** |
| #70 | `pr/27-nanbeige-adapter` | open, draft | 3 conflicts: same set | **Hold.** |
| #71 | `pr/28-dsv41-adapter` | open, draft | 3 conflicts: same set | **Hold.** |
| #77 | `pr/31-tandem-core` | open | 5 conflicts: above plus `cpu.py`, `kcpu.c`, `server.py` | **Hold.** |
| #78 | `pr/32-tandem-placement` | open | 5 conflicts: same set | **Hold.** |
| #79 | `pr/33-tandem-memory` | open | 7 conflicts: above plus `tp.py` and `config.py` | **Hold.** |
| **#87** | `arc-a770-0.7.2` | open, draft | clean | **Refresh body only.** Head is current. |
| #98 | `dory-intake-090` | open | clean | **Leave.** #98 is ready; body says 0.9.0 (optional wording fix below). |
| #99 | `dory-reference-090` | open, draft | clean | **Leave draft.** Exactness gate is still open; body says 0.9.0. |

The nine conflicting branches are one dependency stack, not nine independent features:
#66 is the contract, #67–#71 are adapters, and #77–#79 are the tandem runtime. Do not
rebase them “to be current”; wait for the maintainer to name the first one to review.

### 2.2 Current tree and the 0.9.6 release delta

Official 0.9.6 is **two commits / 33 files (+1,345/−187)** over 0.9.0: 0.9.5 adds the
Qwen4-35B-A3B text path, and 0.9.6 fixes tool-call argument newlines, truncated-call
handling, engine-error logging and a long-prompt CUDA OOM retry. It adds no test module,
CI workflow or Arc/Intel interface. The fork merge is `860d55b`; the tag is an ancestor
of `b8fcd93`, so there is nothing left to merge from 0.9.6.

The current code baseline still has the same three folded upstream paths and one rename
described in the comparison: `kindi/anthropic.py` and `kindi/apierr.py` are served by
`kindi/api/`, `kindi/reference-bonsai25-27b.json` lives in the pack sidecar, and the
Inkling script is `tools/verify_inkling2.py`. No **new** 0.9.6 path was dropped; these
are the same 0.9.0-era folds. The full
numbers and the PR matrix are in [`UPSTREAM-COMPARISON.md` §0](UPSTREAM-COMPARISON.md#0-current-state-on-official-096).

### 2.3 Closed PRs

Do not update or reopen:

- **Shipped in 0.9.0:** #52, #54, #56, #57, #59, #60, #61, #62, #65, #73, #74.
- **Shipped earlier:** #47–#51, #58, #63, #64, #72, #75, #76.
- **Bonsai 2.5 support:** #85; 0.8.0 runs the file, and the maintainer closed it.
- **Replaced Dory rebases:** #96, #97; #98/#99 are the 0.9-line equivalents.

A body edit on any of these only creates a notification for work that already shipped.

---

## 3. #87 — what needs updating, and what does not

### 3.1 The code is current

`arc-a770-0.7.2` is already on the official 0.9.6 tag:

- `a40c79c` — rebase the Arc A770 work onto 0.9.6 and refresh the generated
  configuration reference.
- `8726dd5` — remove two `Engine.close()` calls from the hardware-gated 27B server
  test. Those calls exist only on later `main`; 0.9.6’s CPU engine has no `close`
  method. The test still exercises the decode and cache path.

The branch is **94 files, +24,482/−38** against `v0.9.6`. It contains the original
93-file Arc reference plus `docs/CONFIGURATION-REFERENCE.md`. Dory, the Q5_K/Q6_K
kernels and the MTP plumbing remain part of the original PR. Resident decode/fusion is
not in this PR.

### 3.2 The description is stale

The live body ends with:

> The branch name is retained for this PR; the 0.9.6 rebase is `a40c79c` (1 commit,
> 94 files ...).

That is wrong on two counts: the head is `8726dd5`, and there are **two** commits. This
is worth fixing because a reviewer who checks the body would look at the wrong commit.
There is no code push to make. The body edit is still outstanding: the stored GitHub
credential could read the PR but the PATCH was rejected, so apply the replacement with a
write-capable GitHub session rather than treating it as landed.

The branch also carries the original `docs/INTEL-ARC.md` page, whose heading still says
Kindi 0.9.0. Do **not** rewrite that page in this pass: it would turn a body refresh
into a docs commit, move the head and require another body hash. The replacement body
calls the page the historical 0.9.0 evidence page and points at the dated evidence
pages instead.

### 3.3 Verification run on the live head

| Check | Result |
|---|---|
| `python -m pytest -q` at `8726dd5` | **310 passed, 8 skipped** |
| `python -m kindi.config_reference --check` | passed |
| `python -m compileall -q kindi` | passed |
| `git diff --check` | clean |
| Live A770 run on this head | **not run**; the hardware evidence in the PR body and linked pages is earlier evidence, not a fresh measurement of `8726dd5` |

The second commit changes only `tests/test_intel_server.py` (two deleted lines), so the
test count is unchanged from the rebase. The hardware-gated A770 tests skip without the
packs, as the PR body already says.

Keep #87 in **draft**. Do not request review; the maintainer asked for updates, not a
review ping.

---

## 4. Copy/paste description for #87

Replace the entire PR body with the text below. It keeps the current body’s useful
scope and hardware caveats, corrects the head, and names both commits.

````markdown
## What this does

Rebases the Arc A770 work onto the official Kindi 0.9.6 tag (`93ac6b0`) instead of
0.7.2. The branch keeps the measured Intel/OpenCL implementation from the original
Arc reference and drops the fork's unrelated history.

Included:

- Intel/OpenCL probes and the `kindi intel-*` commands: `intel-info`, `intel-smoke`
  (Level Zero), `intel-cl`, `intel-caps`, `intel-sycl`, `intel-tier`, `intel-gemm`,
  `intel-ternary`, `intel-pack`, `intel-norm`, `intel-step`, `intel-run` and
  `intel-support`.
- The Arc decode engine (`kindi/intel_engine.py`) and `KINDI_DEVICE=intel` routing
  through `make_engine`, with cache `state_restored` hand-off for saved
  openings/turns/branches.
- Dory map/refusal/reference tools (`kindi/dory.py`, `tools/dory_reference.py`),
  Q5_K/Q6_K dequantising GEMV kernels, and the MTP head (CPU reference + Arc path).
- `phase_bytes` generalized beyond 128-column tensors for the MTP head, plus an Intel
  row in `kindi cards` from the same read-only probe.
- Focused tests and the original A770 evidence pages. The included
  `docs/INTEL-ARC.md` is the historical 0.9.0 page, not a fresh 0.9.6 claim.

## Scope and limits

This is the probe + Arc engine rebase, **not an M3 support claim**. The fork's
`backends` registry, `kindi models` Arc labels, installer path, multi-card/CPU+Arc
tandem and a Dory engine are not part of this PR. The Arc server path requires host
attention and f16 K/V; q8_0/k8v4 and device attention remain probe modes.

No A770 was attached during the rebase. The OpenCL paths compile/import and the CPU
suite runs here.

## Validation

At head `8726dd5`:

- `python -m pytest -q` — **310 passed, 8 skipped** (hardware-gated A770/Dory tests
  skip without the packs).
- `python -m kindi.config_reference --check` — green.
- `python -m compileall -q kindi` — passed.
- `git diff --check` — clean.
- Credential/private-key scan of the branch — no secrets, model weights or private
  keys included.

Earlier A770 evidence is in the original 0.9.0 `docs/INTEL-ARC.md` page and the dated
pages it links; it is not a fresh benchmark of this head. No support claim is made for
the earlier numbers.

## Commits and scope

- `a40c79c` — rebase the Arc A770 work onto 0.9.6 and refresh the generated
  configuration reference.
- `8726dd5` — remove two `Engine.close()` calls from the hardware-gated 27B server
  test; 0.9.6's CPU engine has no `close` method. This is test cleanup, not a new
  runtime path.

Head `8726dd5`, two commits, **94 files, +24,482/−38** against `v0.9.6`
(`93ac6b0`). The branch name `arc-a770-0.7.2` is retained for this PR.

This is a draft. No review request is implied; it keeps the Arc reference current for
the first 1.0 review step.
````

Do not add a second Arc PR for resident decode/fusion. That work stays local until
#87 is reviewed.

---

## 5. #53, #98/#99 and #55

### #53 — no update

#53 is already correct:

- head `e3994be`, base `93ac6b0`;
- three commits / five files;
- `tests/test_intel.py` **16 passed** at the live head;
- `intel-info --json` is valid JSON and says `backend: not implemented`;
- no Intel hardware was attached; the probe uses recorded fixtures.

Do not push a refresh just to change the notification timestamp.

### #98 / #99 — no code update; defer wording

Both Dory branches still use `c71b77a` (0.9.0) as their recorded base. Their code
**merges cleanly** with `93ac6b0`; no 0.9.6 behavior is required. The only stale text is
the sentence “rebased to current main (0.9.0)”.

Do **not** send a body-only notification now. When one of them is next touched for a
substantive reason, replace that paragraph with:

```markdown
Prepared on the 0.8.1 line and rebased to 0.9.0 (`c71b77a`). The branch merges cleanly
with the official 0.9.6 tag (`93ac6b0`); no 0.9.6 behavior is required by this change.
```

For #99, keep the draft and the open exactness gate. It is not ready for review at
3/4 greedy goldens. A base-line edit does not close that gate.

### #55 — leave held

The maintainer already ran the adaptive draft-length policy through the 0.9 speed gate:
tokens were exact, but there was no speed gain on their cards. They asked for a
per-card startup cost table if we try again. We have no newer per-card result in this
tree. Do not re-open the argument or refresh the PR body; reopen the measurement only
if a real card-specific result exists.

---

## 6. New pull requests against 0.9.6

### 6.1 What actually needs a new PR

**Nothing is required for 0.9.6 compatibility.**

- #87 and #53 are already based on `93ac6b0`.
- #98 and #99 merge cleanly with it.
- #55 already has its measured answer from the maintainer.
- #66–#79 are an existing nine-PR stack waiting for a later review, not a 0.9.6
  migration.

The remaining work is either fork-only evidence or a follow-up that cannot merge before
#87. A new PR now would be a fifteenth open thread, not a contribution the maintainer
asked for.

### 6.2 Deferred focused candidates

These are real, small candidates. **Do not open any of them in this pass.** If the
maintainer asks for non-Intel work, or after #87 gets a review, take the first one only.

| Candidate | Source | Scope | Why it is focused | Disposition |
|---|---|---|---|---|
| **GBNF bounded character hint** | `86f2c0f` on `merge/upstream-0.8.0` | `kindi/gbnf.py` + `tests/test_gbnf.py` only; cite the existing fork evidence from the PR body | One grammar-state cache; the hint is a superset and falls back to the exact walk for wide/negated classes. The short structured CPU request measured **18.6 → 21.6 tokens/s**, with unchanged masks; TTFT was not recorded. | **Best first new PR if invited.** Rebase only the module/tests onto `v0.9.6`; no new evidence page or fork docs. |
| **Host top-k sampler** | `4a7e299` (subset `kindi/sampling.py` + tests) | One sampling branch + equivalence tests | Selects top-k before the full-vocabulary `arange`/f64 copy; fixed-seed draw and offered distribution are equal, non-finite tails still fail. Component result **365–371 → 520–579 tokens/s** at the sampler (one logits row per token), **1.42–1.56x**; this is a sampler component, so no request TTFT applies. It is not an end-to-end model speedup. | **Second candidate.** Port only the no-penalty CPU path; no docs/benchmark claims beyond the component rate. |
| **Server TTFT / benchmark units** | `4a7e299` | `kindi/server.py`, `kindi/bench.py`, tests | Adds `timing.ttft_s`, a last-generation TTFT gauge and benchmarks in tokens/s + seconds TTFT; no per-step rating. | **Hold.** Observability change, larger surface than the sampler; do not bundle it with the sampler PR. |
| **Arc resident decode/fusion** | `prep/pr87-arc-096` / resident commits | Stacked on #87 | Removes host-attached layer work and fused folds; requires the Arc engine in #87. | **Deferred, not a new PR now.** Rebase onto the reviewed #87 head only after #87 is accepted. |
| **5-trit Arc pack / speedup** | `feat/arc-5trit`, `review/20261206` | Arc pack + decode kernels + evidence | Arc-specific follow-up; cannot be reviewed independently of the Arc engine. | **Deferred behind #87.** Do not open a second Arc umbrella. |
| **Dory exactness close-out** | #99 branch | Existing draft | Already open; gate is 3/4. | **No new PR.** Update #99 only when it reaches 4/4. |
| **Backend/tandem stack** | #66–#79 | Existing branches | Nine-PR dependency chain; all conflict with 0.9.6. | **No new PR and no rebase now.** Wait for the maintainer’s review order. |

The GBNF hint is the strongest first new contribution because it is one module, has a
large measured component win, and changes no accepted language. The sampler is the
smallest code change. Neither belongs in the Intel 1.0 review lane today.

### 6.3 Focused-PR rules

If a new PR is authorized later:

1. Base it on `v0.9.6` (`93ac6b0`), never on `main` of the fork or a `merge/*` branch.
2. One behavior change per PR; include its tests in the same PR.
3. Exclude `AGENTS.md`, fork-only evidence, local paths, model weights and unrelated
   docs.
4. State the exact scope and the test command in the body; do not claim a support
   status or an end-to-end speedup from a component benchmark.
5. Do not force-push or request review on an unrelated open PR. One new thread at a
   time.

---

## 7. Execution order

1. **Verify the live state again** before editing anything (the current code baseline is
   `b8fcd93`, 0 behind / 1,350 ahead of `v0.9.6`):
   ```sh
   git fetch origin --tags
   git rev-parse v0.9.6^{commit} origin/main
   git ls-remote myfork refs/heads/arc-a770-0.7.2 refs/heads/pr/07-intel-probe
   ```
   Compare the results with the live ledger in §2.1. If any head or base has moved,
   stop and re-audit instead of applying this plan.
2. **Update #87’s body only** with §4, once a write-capable GitHub session is
   available. Do not push code. The live body still says `a40c79c` / “1 commit”.
3. **Leave #53, #98, #99, #55 and #66–#79 untouched.** No rebases, no review pings,
   no “still interested?” comments.
4. **Do not open a new PR.** The only candidates are the deferred list in §6.2; open
   one only after an explicit maintainer request or a #87 review gives a natural
   follow-up slot.
5. **Stop.** The queue is current; the next move belongs to the maintainer.

---

## 8. What not to do

- Do not rebase #66–#79 just because 0.9.6 exists. Nine conflicted branches would
  bury the two Intel updates.
- Do not close #53 or #87 as duplicates. The maintainer names both as the Intel 1.0
  starting point.
- Do not fold #98 and #99 together; #98 is intake, #99 is diagnostic reference and
  still draft.
- Do not update closed PRs. Their content shipped.
- Do not open a new Arc umbrella. #87 is the Arc PR; resident fusion is a follow-up.
- Do not add the sampler, TTFT or GBNF work to #87. That would turn a 94-file Arc
  reference into an unrelated mixed PR.
- Do not describe a component result as a model result. The sampler and grammar
  numbers are component rates, not end-to-end throughput claims.
- Do not put credentials, model weights, private paths or raw benchmark scratch files
  in a PR body.

---

## 9. Evidence

- Live PR/API audit: 2026-12-07; 19 open PRs total, 14 from `atimelessrage` (7 draft).
- Official release: `v0.9.6`, `93ac6b0` (tag and `origin/main`); two commits / 33 files
  (+1,345/−187) over 0.9.0.
- Current code baseline: `b8fcd93`, 0 behind / 1,350 ahead; 1,581 files (+312,664/−5,070); 1,732
  tracked vs 295; 199 test modules; 75 evidence READMEs; 31 requirements; 82 claims
  gates / 948 numbers; 9 CI jobs. See `UPSTREAM-COMPARISON.md` §0.
- #87: live head `8726dd5`, base `93ac6b0`, 94 files, +24,482/−38;
  `310 passed, 8 skipped` at the head; config, compile and diff checks green; no fresh
  A770 run claimed.
- #53: live head `e3994be`, base `93ac6b0`, 5 files; `16 passed`.
- #98/#99: local `git merge-tree` against `93ac6b0` is clean for both; #99 remains
  draft with the Dory gate open.
- #66–#79: local merge-tree conflicts against `93ac6b0` in 3–7 paths per branch; read
  the live GitHub state again before any rebase.
- Deferred candidate evidence: `86f2c0f` (GBNF hint) and `4a7e299` (sampler/TTFT);
  neither is proposed as part of this PR update.
