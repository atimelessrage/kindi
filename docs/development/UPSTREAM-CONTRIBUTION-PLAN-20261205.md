# Upstream contribution plan — Kindi 0.9.6 queue

- **Date:** 2026-12-05, updated 2026-12-06
- **Upstream:** [`ahtx/kindi`](https://github.com/ahtx/kindi)
- **Official baseline:** `v0.9.6` = `93ac6b0` (released 2026-12-05)
- **Fork PR author:** `atimelessrage`
- **Status:** plan and live execution record; #87 and #53 were force-pushed on 2026-12-06
- **Supersedes:** [`UPSTREAM-CONTRIBUTION-PLAN-20261130.md`](UPSTREAM-CONTRIBUTION-PLAN-20261130.md)
  and [`UPSTREAM-PR-UPDATES-20261204.md`](UPSTREAM-PR-UPDATES-20261204.md)

---

## 1. Decision

**Open no new pull requests now.** Update **two existing Intel PRs in place** and leave the
rest of the queue alone:

| Action | PRs | Why |
|---|---|---|
| **Update** | **#87** (Arc A770) | The maintainer explicitly asked for updates on this branch. It was based on 0.9.0. The prepared head is the original Arc reference rebased onto 0.9.6, with only the generated config reference added; resident decode/fusion stays out of this update. |
| **Update** | **#53** (Intel probe) | Was based on v0.7.1 and conflicted with 0.9.6 in `kindi/__main__.py`. It is the paired Intel 1.0 starting point; the two existing commits were rebased onto 0.9.6, with the host-neutral oneAPI test and the config reference refresh. |
| **Leave open, untouched** | #55, #66, #67, #68, #69, #70, #71, #77, #78, #79, #98, #99 | The maintainer has not asked for rebases; nine of them conflict with 0.9.6, and rebasing them now would add noise without a review window. #55 was measured and rejected for speed. #99 is a draft with an open exactness gate. |
| **Do not update or reopen** | #47–#52, #54, #56–#65, #72–#76, #85, #96, #97 | Closed or shipped. The 0.9.0 set was closed by the maintainer after reworking it under the CLA; it is not waiting for us. |

**No new PR is needed against 0.9.6.** The exact #87 rebase is the reviewable Arc update;
resident Arc decode/fusion remains local and separate until that review happens, not a second
Arc PR. Dory already has **#98/#99**. The backend adapters and tandem already have **#66–#79**.
The rest is internal evidence or fork-only repair.

The queue stays at **14 open PRs of ours**. This plan does not add a fifteenth.

**#87 is the exact Arc reference rebase, not a scope expansion.** The prepared branch preserves
the original 93-file change (including Dory, the Q5_K/Q6_K kernels and the MTP plumbing) and
adds only the regenerated configuration reference required by 0.9.6. It is **94 files / 24,484
insertions**, smaller than the abandoned 103-file resident-fusion head because the six resident
follow-up commits are not included. It is still a backend reference PR; no new feature family
is introduced.

---

## 2. What moved upstream

The previous plan used 0.9.0 as its baseline. Since then:

| Release | Date | What matters here |
|---|---|---|
| `v0.9.0` | 2026-12-03 | Shipped the 0.9 set the maintainer named: `kindi io`, grammar engine + server wiring, `kindi caps`, generated configuration reference, BF16/FP8 codecs, Ollama links, Responses API, HTTP sessions, stock parity and session CLI. |
| `v0.9.5` | 2026-12-05 | Adds Qwen4-35B-A3B. No change to the Arc or Intel probe APIs. |
| `v0.9.6` | 2026-12-05 | Bug-fix release; no model or speed change. Current `main` is `93ac6b0`. |

The eleven 0.9 PRs were **closed, not GitHub-merged**:

`#52`, `#54`, `#56`, `#57`, `#59`, `#60`, `#61`, `#62`, `#65`, `#73`, `#74`

The maintainer reworked their content into 0.9.0 and closed the PRs on 2026-12-03. Do not
rebase, reopen or “refresh” them; their content is already in the release. The same applies to
the earlier shipped sets (`#47–#51`, `#58`, `#63`, `#64`, `#72`, `#75`, `#76`).

The only live maintainer signal for our remaining work is the 0.9 note and the #87 comment:
Intel Arc is on the 1.0 plan, starting from **#53 and #87**; the backend/tandem stack is for
review after 0.9, with no date. There has been no request to rebase #66–#79.

---

## 3. Live queue ledger (baseline 2026-12-05; #87/#53 updated 2026-12-06)

“0.9.6 merge” is a local `git merge-tree` simulation against `v0.9.6`. A clean result means the
branch can be merged without conflicts; it does **not** mean the branch is current or tested.

| PR | Branch | Open state | 0.9.6 merge | Action |
|---:|---|---|---|---|
| **#87** | `arc-a770-0.7.2` | open, **draft** | **clean** | **Update** to 0.9.6 (original 93 files + config reference); keep draft |
| **#53** | `pr/07-intel-probe` | open | **clean after rebase** | **Updated** to 0.9.6; config reference refreshed |
| #55 | `pr/09-adaptive-draft` | open | clean | **Leave.** Tokens exact, no speed gain on the maintainer's cards; they keep it open for a possible per-card table. |
| #66 | `pr/23-backend-contract` | open | 4 conflicts (`__main__.py`, `config.py`, `engine.py`, `sampling.py`) | **Hold.** No review slot yet; do not rebase ten dependent PRs. |
| #67 | `pr/24-bonsai-adapter` | open, draft | 4 conflicts (same set) | **Hold.** |
| #68 | `pr/25-gemma4-adapter` | open, draft | 4 conflicts (same set) | **Hold.** |
| #69 | `pr/26-lightning-adapter` | open, draft | 4 conflicts (same set) | **Hold.** |
| #70 | `pr/27-nanbeige-adapter` | open, draft | 4 conflicts (same set) | **Hold.** |
| #71 | `pr/28-dsv41-adapter` | open, draft | 4 conflicts (same set) | **Hold.** |
| #77 | `pr/31-tandem-core` | open | 5 conflicts (`__main__.py`, `cpu.py`, `engine.py`, `kcpu.c`, `server.py`) | **Hold.** |
| #78 | `pr/32-tandem-placement` | open | 5 conflicts (same set) | **Hold.** |
| #79 | `pr/33-tandem-memory` | open | 7 conflicts (adds `config.py`, `tp.py`) | **Hold.** |
| #98 | `dory-intake-090` | open | clean | **Leave.** Metadata-only intake; ready if the maintainer picks it up. Its body still says “rebased to 0.9.0” but the code merges cleanly; do not edit the body now (notification noise). Refresh that one line when touching it for review. |
| #99 | `dory-reference-090` | open, **draft** | clean | **Leave.** Exactness gate is still 3/4 at k=1 and 3/4 at k=2; keep draft until 4/4. Refresh the stale 0.9.0 base line with the gate update, not as a separate body-only push. |

Other open PRs in the repository are not ours and need no action: #37 (`JohnUzoka`, Windows
HIP) and #100/#103/#104/#107 (`nealrauhauser`, CPU ISA/Apple silicon). They are useful context
for why the maintainer's attention is on CPU work right now; do not add review pings on top.

### Closed PRs that must not be “updated”

| Set | PRs | Disposition |
|---|---|---|
| Shipped 0.9.0 | #52, #54, #56, #57, #59, #60, #61, #62, #65, #73, #74 | Closed 2026-12-03 after rework. Content in 0.9.0. |
| Shipped earlier | #47, #48, #49, #50, #51, #58, #63, #64, #72, #75, #76 | Closed; reworked into 0.7.x/0.8.x. |
| Shipped 0.8.0 | #85 (Bonsai 2.5 support) | The maintainer's 2026-11-27 comment says 0.8.0 runs Bonsai 2.5, including the MTP file, and closed it with thanks. Leave closed. |
| Replaced Dory pack | #96, #97 | Closed 2026-12-04; #98/#99 are the 0.9 rebases. |

There is no case in this audit where a closed PR needs a body update. Updating a closed PR
would only create notification noise.

---

## 4. Update #87 — Arc A770 on 0.9.6

### 4.1 Why it needs an update

Two independent reasons:

1. **Upstream moved.** The PR was based on `v0.9.0` (`c71b77a`) and its title said
   “on top of 0.9.0”. It has since been rebased and retitled for `v0.9.6` (`93ac6b0`).
2. **The scope is now exact.** The update preserves the original 93-file Arc reference (Dory,
   Q5_K/Q6_K and MTP included) and adds only the regenerated configuration reference required by
   0.9.6. The resident decode/fusion work is deliberately not part of this update; the
   maintainer explicitly wrote: “Please push your updates to this branch when they are ready.
   We will review the latest head.”

The branch applies cleanly to 0.9.6, so this is a content update, not a conflict rescue.

### 4.2 Prepared branch

Local branch: **`prep/pr87-arc-096-exact`** at **`a40c79c`**

It is `v0.9.6` plus one commit:

| Commit | Purpose |
|---|---|
| `a40c79c` | Rebase the original Arc A770 reference onto 0.9.6 and refresh the generated configuration reference |

Scope: **94 files, 24,484 insertions, 38 deletions** against `v0.9.6` — 44 docs, 26 `kindi/`,
19 tests, 5 tools. That is the original 93-file Arc reference plus
`docs/CONFIGURATION-REFERENCE.md`; Dory, the Q5_K/Q6_K kernels and the MTP plumbing remain
because they are part of the published PR. The update does not add a backend beyond the existing
Arc one. The default CUDA/ROCm/CPU execution path is unchanged; shared discovery/cache hooks are
additive.

The branch is one commit on `93ac6b0`; the earlier seven-commit resident-fusion series was not
included. It deliberately does **not** carry the fork's 1,196-line Arc roadmap or `AGENTS.md`;
those are replaced with #87's concise Arc page and a 60-line kernel page. The only path beyond
the original PR is the regenerated `docs/CONFIGURATION-REFERENCE.md`, required because 0.9.6's
config check sees the new `KINDI_*` reads.

### 4.3 Verification actually run

| Check | Result |
|---|---|
| `python -m pytest -q tests/test_intel_step.py tests/test_intel_layer.py tests/test_intel_engine.py tests/test_intel_pack.py` | **64 passed, 4 skipped** |
| `python -m pytest -q` | **310 passed, 8 skipped** |
| `python -m kindi.config_reference --check` | **passed** (36 config keys, 495 environment reads) |
| `python -m compileall -q kindi` | passed |
| `git diff --check` | clean |
| Conflict markers / `AGENTS.md` in diff | none |
| Live A770 run on this rebase | **not run**; no card attached |

The performance table is the fork’s earlier paired A770 run, not a fresh measurement of this
branch:

| Pack | Split ms/step | Fused ms/step | Saved | Saved % |
|---|---:|---:|---:|---:|
| Bonsai 2 2B | 40.644 | 38.069 | 2.575 | 6.34% |
| Bonsai 2 4B | 56.877 | 55.251 | 1.626 | 2.86% |
| Bonsai 2 9B | 67.203 | 63.319 | 3.884 | 5.78% |
| Bonsai 2.5 27B | 146.174 | 141.962 | 4.212 | 2.88% |

The 27B also drops **1,527 → 1,286 enqueues** per token. Tokens are identical in every paired
cycle; the 27B teacher-forced gate’s two steps differ by **7.01e-05 and 1.11e-04** (largest
**1.11e-04**). The GEMV half of the gap is unchanged, and 1,286 launches remain.

### 4.4 Push and body update

The update is live at `a40c79c`; no further push is needed. If a later change requires a re-push,
confirm the remote head first and keep the lease explicit:

```sh
git ls-remote myfork refs/heads/arc-a770-0.7.2
git push --force-with-lease=arc-a770-0.7.2:a40c79c \
  myfork prep/pr87-arc-096-exact:arc-a770-0.7.2
```

The PR title is **`Arc A770 support on top of 0.9.6`**. Keep the PR in draft until the maintainer
opens the 1.0 review; this update is not a review ping.

### 4.5 PR body

The live GitHub body is authoritative: it names `a40c79c`, the 94-file exact scope, the
**310 passed / 8 skipped** suite and the config check. The superseded 70-file draft body from the previous
plan is intentionally not copied here; the body was last updated on 2026-12-06.

---

## 5. Update #53 — Intel probe on 0.9.6

### 5.1 Why it needs an update

- The PR originally had **two commits based on v0.7.1** (`18439e6` + `658a885`); it now has
  three commits on `v0.9.6`. The Windows / Level Zero extension was already in the PR.
- It had conflicted with 0.9.6 in `kindi/__main__.py` (the CLI gained `io`, `sessions`, `caps`
  and `turbo` after the original branch); the rebase resolved that additively.
- This was a maintenance rebase, not a feature update; the only code/test change is the
  host-neutral oneAPI assertion, plus the regenerated config reference.

### 5.2 Prepared branch

Local branch: **`prep/pr53-intel-096`** at **`e3994be`**

- `ffd895a` — the original read-only probe, refused `KINDI_DEVICE=intel` loudly.
- `ac2eea1` — the existing Windows / Level Zero enumeration, rebased with the 0.9.6 CLI; the
  host-neutral oneAPI test is included.
- `e3994be` — refresh `docs/CONFIGURATION-REFERENCE.md` for the added `KINDI_DEVICE` read.

Scope: **5 files, 1,386 insertions, 5 deletions** against `v0.9.6`
(`docs/CONFIGURATION-REFERENCE.md`, `kindi/intel.py`, `kindi/engine.py`, `kindi/__main__.py`,
`tests/test_intel.py`). The conflict was additive: 0.9.6’s `cmd_io`, `cmd_caps`, `cmd_sessions`,
`cmd_turbo` and their parsers are kept, and `intel-info` is added beside them.

### 5.3 Verification actually run

| Check | Result |
|---|---|
| `python -m pytest -q tests/test_intel.py` | **16 passed** |
| `python -m kindi intel-info --json` | valid JSON, `backend: not implemented` |
| `python -m compileall -q kindi` | passed |
| `git diff --check` | clean |
| Intel hardware | **none**; probe is tested against recorded fixtures |

### 5.4 Push and body update

```sh
git ls-remote myfork refs/heads/pr/07-intel-probe
git push --force-with-lease=pr/07-intel-probe:e3994be \
  myfork prep/pr53-intel-096:pr/07-intel-probe
```

The update is live at `e3994be`; no further push is needed. The PR title remains accurate. The live body is authoritative and already updated; the draft below is retained for reference.

### 5.5 Historical draft body for #53 (superseded)

The live GitHub body is authoritative; this draft is retained only to show what was proposed.

````markdown
## Update: rebased onto Kindi 0.9.6

This rebases the existing read-only Intel probe and its Windows / Level Zero extension from
v0.7.1 to **Kindi 0.9.6** (`93ac6b0`). The extension was already in the PR; this update keeps
it and resolves the newer CLI against it.

The behavioural change is unchanged: `KINDI_DEVICE=intel` refuses loudly instead of silently
running the CPU engine under an Intel name. `kindi intel-info` remains a read-only probe; it
never loads a backend or enters an engine path.

## What changed

- Rebased onto 0.9.6. The CLI conflict was additive: 0.9.6’s `io`, `sessions`, `caps` and
  `turbo` commands are kept, and `intel-info` is added beside them.
- Kept the existing Windows discovery: display adapters, Level Zero devices, oneAPI/OpenVINO
  surfaces, `sycl-ls`, `clinfo` and CPU flags, each with the command behind the row.
- `kindi intel-info --json` prints the same report as JSON.
- The oneAPI import test checks the import path only, so a reviewer host that already has
  `/opt/intel/oneapi` installed does not fail for an environmental reason.
- `tests/test_intel.py` covers the probe rows, Windows/Level Zero parsing, the JSON shape and
  the loud `make_engine` refusal.

## Validation

```text
python -m pytest -q tests/test_intel.py
16 passed

python -m kindi intel-info --json
valid JSON, backend: not implemented

python -m compileall -q kindi
passed

git diff --check
clean
```

No Intel hardware was attached. The probe is tested against recorded sysfs/command fixtures
only; no GPU or engine run is claimed.

## Scope

This is the discovery half, paired with #87 (the Arc OpenCL engine). It is not an Intel backend
and does not add a SYCL kernel path. The next step for 1.0 is the backend choice the maintainer
named: OpenCL versus SYCL/Level Zero, measured on an Arc card (GEMV bandwidth and int8 matrix
throughput).

No review request is implied; this keeps the paired Intel 1.0 probe starting point current.

---

**AI assistance:** prepared with the Codebuff coding agent under the contributor's direction. The
contributor is responsible for the submission, and no third-party code was added by this PR.
````

---

## 6. New-PR check against 0.9.6

**Result: no new PR.** The following table records every candidate that was considered, so a
later session does not reopen the question without new evidence.

| Candidate work | Where it lives | New PR? | Reason |
|---|---|---|---|
| Resident Arc decode and fused folds | `prep/pr87-arc-096` (local) | **No** | Not part of the exact 0.9.6 rebase; keep local until #87 is reviewed. A stacked PR would add a fifteenth open PR. |
| Arc backend and MTP | Existing #87 | **No** | The MTP plumbing and Dory/Q5_K/Q6_K reference remain part of the original 93-file PR; no new backend. |
| Dory intake / reference | #98 / #99 | **No** | Already open; #87 keeps the original Dory reference. #99 stays draft until the 4/4 gate. |
| Backend contract and adapters | #66–#71 | **No** | Already open; hold for the post-0.9 review. |
| CPU+GPU tandem | #77–#79 | **No** | Already open; hold. Rebasing the stack now would produce nine conflicted branches and no review slot. |
| A3B CPU library build (`fn_cpu.py` zip) | Local integration fix | **No** | Fork-only. Official 0.9.6 already uses `zip(names, srcs)`; the `SOURCES` regression came from the fork’s merge. There is nothing to send upstream. |
| Zero-tile density audit | `tools/zero_tile_audit.py` + evidence | **No** | Internal measurement; no upstream runtime path. Keep as evidence unless the maintainer asks for a tooling PR. |
| Stable-prefix cache gate | `tools/prefix_gate.py` | **No** | Internal quality gate; not a runtime feature. |
| Qwen4 Arc expert reference | `tools/qwen4_arc_reference.py` + evidence | **No** | Diagnostic evidence, not a supported engine path. |
| Full 0.9.6 integration branch | `merge/upstream-0.9.6` | **Never** | It is a fork integration branch (about 1,510 files / 286k insertions), not a reviewable PR. Use the focused branches only. |

If the maintainer later asks for smaller Arc PRs, the only sensible split is a **stacked**
`arc-resident-fusion` PR based on `arc-a770-0.7.2`, containing the resident/fusion commits and
their tests. Do not open it unasked; it cannot merge before #87 and it would increase the queue.
The exact rebase is the smallest coherent update; resident fusion remains separate.

---

## 7. Execution order

1. **Verify live state.** Do not rely on this ledger if the PRs have changed.
   ```sh
   git fetch origin --tags
   git ls-remote myfork refs/heads/arc-a770-0.7.2 refs/heads/pr/07-intel-probe
   git rev-parse v0.9.6
   ```
   Confirm #87 is still open/draft and #53 is still open; if either was closed or already
   updated, stop and re-audit.
2. **Verify #87** is live at `a40c79c`; re-push only if a later change is made.
3. **Verify the #87 title/body**; the live body is authoritative and already updated.
4. **Verify #53** is live at `e3994be`; re-push only if a later change is made.
5. **Verify the #53 body**; it already records three commits and five files.
6. **Verify** both heads, that each PR is mergeable, and that no unrelated PR was touched.
7. **Stop.** Do not post on #55/#66–#79/#98/#99, do not open a new PR, and do not ask for
   review. Wait for the maintainer’s 1.0 signal.

The user approved and completed the two force-pushes and body updates on 2026-12-06. Do not
push, close, reopen or update any other PR from this plan without fresh approval.

---

## 8. What not to do

- **Do not update the closed 0.9 PRs.** Their content shipped; a body edit would only notify.
- **Do not rebase #66–#79 “to be current.”** They conflict heavily, the maintainer has not
  asked, and nine refreshed branches would bury the two Intel updates.
- **Do not close #53 or #87 as duplicates.** The maintainer names both as the Intel 1.0 starting
  point.
- **Do not open a new Arc PR.** #87 is the branch the maintainer asked us to update.
- **Do not open a new Dory PR.** #98/#99 already exist; #99 is draft until the gate closes.
- **Do not submit `merge/upstream-0.9.6` or any `wip/`/`tmp/` branch.** They mix unrelated fork
  work and are not reviewable.
- **Do not put user-specific absolute paths, model weights, credentials or benchmark scratch
  files in a PR body or commit.**

---

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Force-push loses the maintainer’s review context | Use `--force-with-lease` against the exact live head; the current live heads are `a40c79c` / `e3994be`, and the superseded heads remain recoverable as `b2a3252` / `658a885`. |
| #87 is too large to review | The prepared head is 94 files / 24,484 insertions: the original 93-file PR plus the generated config reference. It removes no original files; resident fusion remains out. Do not add a second Arc PR. |
| #53 and #87 overlap | #53 is the probe-only starting point; #87 is the engine. Keep both, as the maintainer requested; do not fold one away. |
| Rebased adapter/tandem branches bit-rot | They are already conflicted; waiting is cheaper than ten rebases. Rebase only the specific PR the maintainer names next. |
| A3B fork fix is mistaken for an upstream bug | The plan records that 0.9.6 already has `zip(names, srcs)`; do not open a PR for it. |
| Performance numbers are stale or over-claimed | State that the A770 table is the fork’s earlier paired run, not a fresh 0.9.6 measurement; report token equality and the logit delta separately. |
| Updating a draft creates a review expectation | Keep #87 in draft; say explicitly that no review request is implied. |
| Dory PR bodies still say “rebased to 0.9.0” | Their code merges cleanly against 0.9.6. Leave the bodies untouched now; refresh the base line only with the substantive Dory gate/review update, so the edit is not pure notification noise. |
| Scope drift in #87 | Keep the original 93-file set; the only added path is `docs/CONFIGURATION-REFERENCE.md`. Dory/Q5_K/Q6_K stay in the PR; resident fusion is separate. |

---

## 10. Evidence index

- Live PR state: GitHub API, 2026-12-06; 19 open repository PRs, 14 authored by `atimelessrage`.
- Latest release: `v0.9.6` (`93ac6b0`), published 2026-12-05.
- #87 update branch: `prep/pr87-arc-096-exact` at `a40c79c`; 94 files / 24,484 insertions vs
  `v0.9.6`; full suite 310 passed / 8 skipped; focused suite 64 passed / 4 skipped; config
  reference 495 reads; the original Dory/Q5_K/Q6_K reference is included, and no live A770 run
  is claimed.
- #53 update branch: `prep/pr53-intel-096` at `e3994be`; 5 files vs `v0.9.6`; 16 tests passed;
  `intel-info --json` valid; the config reference is refreshed for the added `KINDI_DEVICE` read.
- Resident fusion evidence:
  [`2026-12-05-i7-8086k-arc-a770-resident-fusions`](../benchmarks/2026-12-05-i7-8086k-arc-a770-resident-fusions/README.md).
- Prior persistent-GEMV rejection:
  [`2026-11-29-i7-8086k-arc-a770-step-persist-gemv`](../benchmarks/2026-11-29-i7-8086k-arc-a770-step-persist-gemv/README.md).
