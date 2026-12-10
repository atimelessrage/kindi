# Upstream merge and contribution plan — after Kindi 0.9.6

- **Date:** 2026-12-10
- **Upstream:** [`ahtx/kindi`](https://github.com/ahtx/kindi)
- **Official baseline:** `v0.9.6` = `93ac6b0` (released 2026-12-05)
- **Code baseline:** `c9e2886` on `main`; 0 behind / **1,423 ahead** of `v0.9.6`, **1,699**
  changed files (+405,358/−5,115), **1,849** tracked files against 295, **212** test modules,
  **86** benchmark evidence READMEs, **35** requirements and **88 claims gates / 986 numbers**.
- **Official merge:** `860d55b` — v0.9.6 plus the fork's Qwen4/A3B work; the snapshot is 120
  commits after it.
- **Comparison:** [`UPSTREAM-COMPARISON.md`](UPSTREAM-COMPARISON.md)
- **Maintainer overview:** [`docs/development/UPSTREAM-PR-OVERVIEW-20261207.md`](docs/development/UPSTREAM-PR-OVERVIEW-20261207.md)
- **Fork PR author:** `atimelessrage`
- **Supersedes:** [`docs/development/UPSTREAM-CONTRIBUTION-PLAN-20261205.md`](docs/development/UPSTREAM-CONTRIBUTION-PLAN-20261205.md)
- **Status:** Live GitHub check on 2026-12-10: **15 open, 25 closed, 0 merged**. #87 and #108
  need updates; no new PR is needed. `v0.9.6` remains the base `93ac6b0`. No branch was rebased,
  force-pushed or deleted.

> This is the current merge/contribution plan. `docs/development/MERGE-PLAN-v0.8.0.md`
> is the historical v0.8.0 merge record and is not the plan for 0.9.6.

---

## 1. Decision

**Update #87 and #108. Create no new PR.**

#87 is still the one Arc umbrella PR. Its head `789ce77` predates the token-axis prefill and
checkpoint/restore work (`2e89011`, `16dbc27`), so add only those relevant Arc commits and tests.
#108 is the external Qwen4 Vulkan evidence PR; its head `4010960` predates the IQ1_S run
(`9e448fe`), so add that evidence and refresh the body. Neither update creates a Kindi runtime for
the external Vulkan path.

At the 2026-12-10 check the queue has **15 open PRs authored by `atimelessrage`**: 14 from before
plus #108. GitHub records **0 merged**; 25 PRs are closed as shipped or replaced. Do not call a
closed PR merged.

The rest of the queue stays as it is:

| Action | PRs | Why |
|---|---|---|
| **Needs update** | **#87** | Head `789ce77`, 6 commits, 125 files, clean; current main has Arc prefill/checkpoint and 27B gate work after that head. |
| **Needs update** | **#108** | Head `4010960`, 1 commit, 12 files, clean; the 2026-12-09 IQ1_S evidence is newer. |
| **Needs creation** | **none** | Do not open another Arc PR; the prefill work belongs in #87. |
| **No action** | **#53** | Head/base/body match the canonical ledger in §2.1. |
| **No action** | **#98, #99** | Both merge cleanly with 0.9.6. #98 is ready; #99 is draft with the Dory exactness gate still open. |
| **Leave** | **#55** | The maintainer asked for a per-card startup-cost result. No newer result exists. |
| **Leave** | **#66–#71, #77–#79** | Nine branches based on `v0.7.1` are `dirty` with 0.9.6; rebasing now adds review load with no review slot. |
| **Closed, not merged** | **#47–#52, #54, #56–#65, #72–#76, #85, #96, #97** | Shipped or replaced. Do not reopen or edit. |

Because GitHub merged none of our PRs, no `pr/*` branch is safe to delete just because its PR is
closed. The only already-contained feature branch is `feat/arc-5trit`; see §2.2 before deleting
anything.

The maintainer’s latest signal is still the 2026-12-01 comment on #87 and #53: Intel
Arc is on the 1.0 plan, starting from those two PRs; the backend and tandem stack waits
for a later review. Nothing in 0.9.6 changes that ordering.

---

## 2. Live baseline

| Item | State |
|---|---|
| Official release | `v0.9.6`, tag object peels to `93ac6b0` (2026-12-05) |
| `origin/main` | `93ac6b0` — same commit as `v0.9.6` |
| Current code tip | `c9e2886` on `main`: **0 behind / 1,423 ahead**; **1,699 changed files (+405,358/−5,115)**; **1,849 tracked files against 295**; **212 test modules**; **86 benchmark evidence READMEs**; **35 requirements**; **88 claims gates / 986 numbers**. |
| Official merge | `860d55b`; all official 0.9.6 behavior merged; snapshot is 120 commits after it |
| PR inventory (2026-12-10) | **15 open authored by `atimelessrage`**; **25 closed**; **0 merged**. Open: #53, #55, #66–#71, #77–#79, #87, #98, #99, #108. |
| Live heads (2026-12-10) | #87 `789ce77`; #108 `4010960`; #53 `e3994be`; #98 `cc51409`; #99 `b6db493`; #55 `ce332bf`. |
| GitHub state | #87/#108/#53/#98/#99/#55 clean; the nine-PR #66–#71/#77–#79 stack is `dirty` with 3–7 conflicts. |
| New PRs from this pass | **none**; #87 and #108 need updates |

`v0.9.6` is a bug-fix release over 0.9.5/Qwen4; it does not change the Arc or Intel
interfaces. The two rebased Intel PRs are already on its exact tag.

### 2.1 Live open-PR ledger

This table is the canonical live state. §1 and §7 refer to it rather than carrying
separate hashes.

“0.9.6 merge” is a local `git merge-tree --write-tree` against `93ac6b0` using the
**live GitHub head**, not the older local branch. GitHub reports **mergeable: true** and
**mergeable_state: clean** for #87, #108, #53, #98, #99 and #55. The nine-PR
#66–#71/#77–#79 stack is `mergeable: false`, `mergeable_state: dirty`. The local merge
remains the stronger signal for the stack.

| PR | Branch | Live state | 0.9.6 merge | Action |
|---:|---|---|---|---|
| **#53** | `pr/07-intel-probe` | open | clean | **No action.** Body is current. |
| #55 | `pr/09-adaptive-draft` | open; GitHub clean | local clean | **Leave.** Maintainer measured no win; asked for per-card cost only. |
| #66 | `pr/23-backend-contract` | open | 3 conflicts: `__main__.py`, `config.py`, `engine.py` | **Hold.** |
| #67 | `pr/24-bonsai-adapter` | open, draft, GitHub `dirty` | 3 conflicts: same set | **Hold.** |
| #68 | `pr/25-gemma4-adapter` | open, draft | 3 conflicts: same set | **Hold.** |
| #69 | `pr/26-lightning-adapter` | open, draft | 3 conflicts: same set | **Hold.** |
| #70 | `pr/27-nanbeige-adapter` | open, draft | 3 conflicts: same set | **Hold.** |
| #71 | `pr/28-dsv41-adapter` | open, draft | 3 conflicts: same set | **Hold.** |
| #77 | `pr/31-tandem-core` | open | 5 conflicts: above plus `cpu.py`, `kcpu.c`, `server.py` | **Hold.** |
| #78 | `pr/32-tandem-placement` | open | 5 conflicts: same set | **Hold.** |
| #79 | `pr/33-tandem-memory` | open | 7 conflicts: above plus `tp.py` and `config.py` | **Hold.** |
| **#87** | `arc-a770-0.7.2` | open, draft | clean | **Needs update.** Head `789ce77`; add the Arc prefill/checkpoint and 27B gate commits after it. |
| **#108** | `pr/qwen4-vulkan` | open, draft | clean (one commit on `93ac6b0`) | **Needs update.** Add the 2026-12-09 IQ1_S evidence; no Kindi runtime. |
| #98 | `dory-intake-090` | open | clean | **No code action; body notes 0.9.6 merge.** Ready. |
| #99 | `dory-reference-090` | open, draft | clean | **Leave draft.** Body notes 0.9.6 merge; exactness gate is still open. |

The nine conflicting branches are one dependency stack, not nine independent features:
#66 is the contract, #67–#71 are adapters, and #77–#79 are the tandem runtime. Do not
rebase them “to be current”; wait for the maintainer to name the first one to review.

### 2.2 Merged state and local branch cleanup

GitHub reports **0 merged** among the 40 PRs authored here. The 25 closed PRs are
`merged: false`; they were closed as shipped or replaced. A closed PR is not merge
evidence, so do not use that state to delete a branch.

`git branch --merged HEAD` contains `feat/arc-5trit`, `main`, the three `merge/*`
branches and `review/20261206`. **No `pr/*` branch is in that list.** `feat/arc-5trit`
is already contained and can be removed if it is no longer useful. Keep every `pr/*`
branch until its content is compared with `main`.

Two named cases:

- **#74** (`pr/22-sessions-cli`): local tip `97fcd7f` is not an ancestor of `main`, and
the GitHub head is `73fd5d7`. Do not delete it on the former PR state; inspect the local
commits first.
- **#76** (`pr/30-tc-hp`): there is no local branch, only `myfork/pr/30-tc-hp`. Nothing
to remove locally.

### 2.3 Code baseline and the 0.9.6 release delta

Official 0.9.6 is **two commits / 33 files (+1,345/−187)** over 0.9.0: 0.9.5 adds the
Qwen4-35B-A3B text path, and 0.9.6 fixes tool-call argument newlines, truncated-call
handling, engine-error logging and a long-prompt CUDA OOM retry. It adds no test module,
CI workflow or Arc/Intel interface. The fork merge is `860d55b`; the tag is an ancestor
of `c9e2886`, so there is nothing left to merge from 0.9.6.

The `b8fcd93` code baseline still has the same three folded upstream paths and one rename
described in the comparison: `kindi/anthropic.py` and `kindi/apierr.py` are served by
`kindi/api/`, `kindi/reference-bonsai25-27b.json` lives in the pack sidecar, and the
Inkling script is `tools/verify_inkling2.py`. No **new** 0.9.6 path was dropped; these
are the same 0.9.0-era folds. The full
numbers and the PR matrix are in [`UPSTREAM-COMPARISON.md` §0](UPSTREAM-COMPARISON.md#0-current-state-on-official-096).

### 2.4 Closed PRs

Do not update or reopen:

- **Shipped in 0.9.0:** #52, #54, #56, #57, #59, #60, #61, #62, #65, #73, #74.
- **Shipped earlier:** #47–#51, #58, #63, #64, #72, #75, #76.
- **Bonsai 2.5 support:** #85; 0.8.0 runs the file, and the maintainer closed it.
- **Replaced Dory rebases:** #96, #97; #98/#99 are the 0.9-line equivalents.

A body edit on any of these only creates a notification for work that already shipped.

---

## 3. #87 — latest Arc speed path on 0.9.6

### 3.1 Head and scope

`arc-a770-0.7.2` is on the official 0.9.6 tag and now carries the measured speed pass:

- `a40c79c` — rebase the Arc A770 work onto 0.9.6 and refresh the generated
  configuration reference.
- `8726dd5` — remove two `Engine.close()` calls from the hardware-gated 27B server
  test.
- `dba2b1a` — port the 5-trit pack/GEMV and resident layer loop onto the 0.9.6 shell,
  including the fused folds, grouped launches, 28-part phase split and short-context
  attention work-groups.
- `6bcca61` — bind the saved-cache fingerprint to the Arc pack identity; keep the
  converter compatible with 0.9.6's missing optional refusal modules.
- `a3580cf` — record the fresh A770 5-trit server run and refresh the generated
  configuration reference.
- `789ce77` — carry the 2026-12-07 resident 5-trit evidence page, label the six
  8-token server requests as one cold plus five warm, and correct the test count.

The branch is **125 files, +38,508/−92** against `v0.9.6`. It contains the original Arc
reference plus the measured resident/5-trit paths. The Qwen4 Vulkan path is deliberately
excluded; it is #108.

**Update needed (2026-12-10).** The head is unchanged at `789ce77`, but current main has
the token-axis prefill and checkpoint-safe `feed_batch` (`2e89011`), the committed test gate
(`16dbc27`) and the 27B prefill/restore evidence. Add only those Arc commits and tests; do
not add unrelated Qwen4 or fork-only docs. Keep the PR draft.

### 3.2 The description as of `789ce77`

The body was refreshed on 2026-12-08 at head `789ce77`. It names all six commits, the
125-file scope, the resident/5-trit path and the fresh benchmark table. It now needs the
prefill/checkpoint and 27B gate update above. The live PR body is the source of truth;
§4 is only a pointer.

The branch's `docs/INTEL-ARC.md` heading now says 0.9.6; it links both the carried
`docs/benchmarks/2026-12-07-i7-8086k-arc-a770-5trit-speedup/` page and the new
`docs/benchmarks/2026-12-08-i7-8086k-arc-a770-5trit-096/` server page.

### 3.3 Verification run on the live head

| Check | Result |
|---|---|
| `python -m pytest -q` at `789ce77` | **370 passed, 13 skipped** |
| `python -m kindi.config_reference --check` | passed |
| `python -m compileall -q kindi` | passed |
| `git diff --check` | clean |
| Real A770 server, 5-trit 27B, ctx 2048 | **18.01 tok/s** median over six 8-token requests (range 17.88-18.10); 4-trit 16.08; 0.821 s median warm TTFT |
| Resident 5-trit engine-only reference | 55.025 ms/token = **18.17 tok/s**, 2.16x the 119.012 ms/token starting point |

The hardware-gated A770/Dory tests skip without `KINDI_ARC_PACK`/`KINDI_DORY_GGUF`.
Keep #87 in **draft**. Do not request review; the maintainer asked for updates, not a
review ping.

---

## 4. Applied #87 description (2026-12-08)

The live PR body is the source of truth: [#87](https://github.com/ahtx/kindi/pull/87).
It was refreshed at head `789ce77` on 2026-12-08 with the six-commit scope, the included
resident/5-trit path and the benchmark table in §3.3. Do not keep a second copy of the
body here.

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

### #98 / #99 — no code update; body status updated

Both Dory branches still use `c71b77a` (0.9.0) as their recorded base. Their code
**merges cleanly** with `93ac6b0`; no 0.9.6 behavior is required. On 2026-12-07 both
bodies were updated to say that: 0.9.0 is the preparation base, and 0.9.6 is the clean
merge target. No code was pushed.

A local 0.9.6 merge also passes the Dory suites: **39 passed, 1 skipped** for #98 and
**89 passed, 1 skipped** for #99. For #99, keep the draft and the open exactness gate. It
is not ready for review at 3/4 greedy goldens. A base-line edit does not close that gate.

### #55 — leave held

The maintainer already ran the adaptive draft-length policy through the 0.9 speed gate:
tokens were exact, but there was no speed gain on their cards. They asked for a
per-card startup cost table if we try again. We have no newer per-card result in this
tree. Do not re-open the argument or refresh the PR body; reopen the measurement only
if a real card-specific result exists.

---

## 6. New pull requests against 0.9.6

### 6.1 What actually needs a new PR

**Nothing.** Update #87 and #108; do not open another thread.

- #87 still has the Arc path, but its head predates the prefill/checkpoint and 27B gate
  work. Add that work there.
- #108 already exists for external Qwen4 Vulkan evidence; add the IQ1_S run there.
- #53 is already based on `93ac6b0` and needs no edit.
- #98 and #99 merge cleanly with it; #99 stays draft at 3/4.
- #55 already has its measured answer from the maintainer.
- #66–#79 is an existing nine-PR stack waiting for a later review, not a 0.9.6
  migration.

A new PR now would add review load without a review slot. The prefill work is not a
separate feature; it is part of the Arc PR.

### 6.2 Deferred focused candidates

These are real, small candidates. **Do not open any of them in this pass.** If the
maintainer asks for non-Intel work, or after #87 gets a review, take the first one only.

| Candidate | Source | Scope | Why it is focused | Disposition |
|---|---|---|---|---|
| **GBNF bounded character hint** | `86f2c0f` on `merge/upstream-0.8.0` | `kindi/gbnf.py` + `tests/test_gbnf.py` only; cite the existing fork evidence from the PR body | One grammar-state cache; the hint is a superset and falls back to the exact walk for wide/negated classes. The short structured CPU request measured **18.6 → 21.6 tokens/s**, with unchanged masks; TTFT was not recorded. | **Best first new PR if invited.** Rebase only the module/tests onto `v0.9.6`; no new evidence page or fork docs. |
| **Host top-k sampler** | `4a7e299` (subset `kindi/sampling.py` + tests) | One sampling branch + equivalence tests | Selects top-k before the full-vocabulary `arange`/f64 copy; fixed-seed draw and offered distribution are equal, non-finite tails still fail. Component result **365–371 → 520–579 tokens/s** at the sampler (one logits row per token), **1.42–1.56x**; this is a sampler component, so no request TTFT applies. It is not an end-to-end model speedup. | **Second candidate.** Port only the no-penalty CPU path; no docs/benchmark claims beyond the component rate. |
| **Server TTFT / benchmark units** | `4a7e299` | `kindi/server.py`, `kindi/bench.py`, tests | Adds `timing.ttft_s`, a last-generation TTFT gauge and benchmarks in tokens/s + seconds TTFT; no per-step rating. | **Hold.** Observability change, larger surface than the sampler; do not bundle it with the sampler PR. |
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

1. **Verify the live state again** before editing anything (the tip is `c9e2886`,
   0 behind / 1,423 ahead of `v0.9.6`):
   ```sh
   git fetch origin --tags
   git rev-parse v0.9.6^{commit} origin/main
   git ls-remote myfork refs/heads/main refs/heads/arc-a770-0.7.2 refs/heads/pr/qwen4-vulkan
   ```
   Compare the results with the live ledger in §2.1. If any head or base has moved,
   stop and re-audit instead of applying this plan.
2. **Open 2026-12-10:** #87 needs the Arc prefill/checkpoint and 27B gate commits after
   `789ce77`; #108 needs the IQ1_S evidence after `4010960`. Both remain drafts.
3. **Leave #53, #55 and #66–#79 untouched.** No rebases, no review pings. #98/#99 need
   no code change.
4. **Do not open another Arc PR.** #87 is the Arc PR and #108 is external evidence; the
   next move belongs to the maintainer.
5. **Stop.** The queue state above is the 2026-12-10 snapshot; re-query it before acting.

---

## 8. What not to do

- Do not rebase #66–#79 just because 0.9.6 exists. Nine conflicted branches would
  bury the two Intel updates.
- Do not close #53 or #87 as duplicates. The maintainer names both as the Intel 1.0
  starting point.
- Do not fold #98 and #99 together; #98 is intake, #99 is diagnostic reference and
  still draft.
- Do not update closed PRs. Their content shipped.
- Do not open a new Arc umbrella. #87 is the Arc PR; #108 is external evidence, not a
  Kindi backend.
- Do not add the fork's `backends` registry, `kindi models` Arc labels, installer path,
  multi-card/tandem runtime or a Dory engine to #87.
- Do not describe the Qwen4 Vulkan numbers as a Kindi-native result. They are llama.cpp
  on the same card; the native Qwen4 Arc reference remains slow.
- Do not describe a component result as a model result. The sampler and grammar numbers
  are component rates, not end-to-end throughput claims.
- Do not put credentials, model weights, private paths or raw benchmark scratch files in
  a PR body.

---

## 9. Evidence

- Live PR/API audit: 2026-12-10; **15 open, 25 closed, 0 merged**. Heads: #87 `789ce77`,
  #108 `4010960`, #53 `e3994be`, #98 `cc51409`, #99 `b6db493`, #55 `ce332bf`.
- #87: six commits on `93ac6b0`; **125 files, +38,508/−92**, clean, draft. Current main
  adds the token-axis prefill/checkpoint work (`2e89011`) and the committed test gate
  (`16dbc27`) after the PR head.
- #108: one commit on `93ac6b0`; **12 files, +603**, clean, draft. It predates the IQ1_S
  evidence (`9e448fe`): 50.34 ± 0.12 tok/s at 64 tokens, 49.71 tok/s warm served; IQ2_XXS
  control 46.20 ± 0.06. It is external llama.cpp Vulkan, not a Kindi backend.
- #53: `e3994be` / `93ac6b0`, 5 files, 16 tests, clean.
- #98/#99: clean local merges with `93ac6b0`; merged trees pass 39 passed / 1 skipped and
  89 passed / 1 skipped. #99 stays draft at 3/4 k=1 goldens.
- #66–#71, #77–#79: live GitHub `dirty`, 3–7 conflicts against 0.9.6; no rebase.
- Local branch cleanup: `git branch --merged HEAD` lists `feat/arc-5trit` and the
  merge/review branches, but no `pr/*`; GitHub merged none of the PRs, so do not delete a
  `pr/*` branch from PR state alone.
- 27B Arc gate (2026-12-10): prefill/checkpoint **2 passed / 1 skipped in 201.22 s** at
  ctx 2048; saved-opening/branch/park **3 passed in 225.18 s** at ctx 512; no failures.
  The 5-trit prefill case skipped on the 4-trit pack.
- Official release: `v0.9.6`, `93ac6b0` (tag and `origin/main`); two commits / 33 files
  (+1,345/−187) over 0.9.0.
- Code tip: `c9e2886`, 0 behind / 1,423 ahead; 1,699 files (+405,358/−5,115); 1,849
  tracked vs 295; 212 test modules; 86 evidence READMEs; 35 requirements; 88 claims gates /
  986 numbers.
- Deferred candidate evidence: `86f2c0f` (GBNF hint) and `4a7e299` (sampler/TTFT);
  neither is proposed as part of this PR update.
