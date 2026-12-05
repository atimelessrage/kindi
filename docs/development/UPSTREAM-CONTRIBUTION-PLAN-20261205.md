# Upstream contribution plan — Kindi 0.9.6 queue

- **Date:** 2026-12-05, updated 2026-12-06
- **Upstream:** [`ahtx/kindi`](https://github.com/ahtx/kindi)
- **Official baseline:** `v0.9.6` = `93ac6b0` (released 2026-12-05)
- **Fork PR author:** `atimelessrage`
- **Status:** plan only; nothing below has been pushed or posted
- **Supersedes:** [`UPSTREAM-CONTRIBUTION-PLAN-20261130.md`](UPSTREAM-CONTRIBUTION-PLAN-20261130.md)
  and [`UPSTREAM-PR-UPDATES-20261204.md`](UPSTREAM-PR-UPDATES-20261204.md)

---

## 1. Decision

**Open no new pull requests now.** Update **two existing Intel PRs in place** and leave the
rest of the queue alone:

| Action | PRs | Why |
|---|---|---|
| **Update** | **#87** (Arc A770) | The maintainer explicitly asked for updates on this branch. It is still based on 0.9.0 and does not contain the measured resident decode/fusion work. The prepared head is now Arc-only on 0.9.6. |
| **Update** | **#53** (Intel probe) | Still based on v0.7.1 and now conflicts with 0.9.6 in `kindi/__main__.py`. It is the paired Intel 1.0 starting point; both existing commits (probe + Windows/Level Zero) need a 0.9.6 maintenance rebase, plus the host-neutral oneAPI test. |
| **Leave open, untouched** | #55, #66, #67, #68, #69, #70, #71, #77, #78, #79, #98, #99 | The maintainer has not asked for rebases; nine of them conflict with 0.9.6, and rebasing them now would add noise without a review window. #55 was measured and rejected for speed. #99 is a draft with an open exactness gate. |
| **Do not update or reopen** | #47–#52, #54, #56–#65, #72–#76, #85, #96, #97 | Closed or shipped. The 0.9.0 set was closed by the maintainer after reworking it under the CLA; it is not waiting for us. |

**No new PR is needed against 0.9.6.** The only unsubmitted work that belongs upstream is the
resident Arc decode/fusion, and that belongs in **#87**, not a second Arc PR. Dory already has
**#98/#99**. The backend adapters and tandem already have **#66–#79**. The rest is internal
evidence or fork-only repair.

The queue stays at **14 open PRs of ours**. This plan does not add a fifteenth.

**#87 is now Arc-only and is still a reference PR, not a small feature PR.** The prepared branch
removes the 29 Dory intake/reference/evidence files; Dory stays in #98/#99. What remains is
**74 files / 21,518 insertions**, including the Arc kernels, MTP plumbing and the resident
fusion. That is a materially smaller review than the 103-file head, but it is still a backend
reference. No new PR is added, and no new feature family is introduced.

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

## 3. Live queue ledger (checked 2026-12-05)

“0.9.6 merge” is a local `git merge-tree` simulation against `v0.9.6`. A clean result means the
branch can be merged without conflicts; it does **not** mean the branch is current or tested.

| PR | Branch | Open state | 0.9.6 merge | Action |
|---:|---|---|---|---|
| **#87** | `arc-a770-0.7.2` | open, **draft** | **clean** | **Update** to 0.9.6 + resident fusion; trimmed to Arc-only; keep draft |
| **#53** | `pr/07-intel-probe` | open | **1 conflict** (`kindi/__main__.py`) | **Update** to 0.9.6; resolve additive CLI conflict |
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

## 4. Update #87 — Arc A770 on 0.9.6 + resident fusion

### 4.1 Why it needs an update

Two independent reasons:

1. **Upstream moved.** The PR is based on `v0.9.0` (`c71b77a`) and its title still says
   “on top of 0.9.0”. Current `main` is `v0.9.6` (`93ac6b0`).
2. **The content improved.** The branch does not contain the resident decode path or the
   three fused folds measured on 2026-12-05. The maintainer explicitly wrote: “Please push your
   updates to this branch when they are ready. We will review the latest head.”

The branch applies cleanly to 0.9.6, so this is a content update, not a conflict rescue.

### 4.2 Prepared branch

Local branch: **`prep/pr87-arc-096-trim`** at **`f6b8a50`**

It is `v0.9.6` plus eight commits:

| Commit | Purpose |
|---|---|
| `15b0275` | Cherry-pick of the existing Arc rebase (`b2a3252`) onto 0.9.6, with the Dory files removed |
| `0451c79` | Opt-in resident decode (`KINDI_INTEL_RESIDENT=1` / `--resident`) |
| `06d3d60` | `norm_fold`, `silu_fold`, `gdn_mix_fold`; `KINDI_INTEL_FUSE=0` A/B |
| `a01e2b5` | Build the fused kernels only on the resident path |
| `eaaf33c` | Pin the fusion evidence to the live gates |
| `ec4233b` | Keep #87’s concise Arc page; add a short resident section and regenerate the config reference |
| `1d0eaf0` | Correct the logit-delta and shared-path claims; make the oneAPI test host-neutral |
| `f6b8a50` | Remove the remaining Dory wiring from shared code/docs; keep the Q5_K/Q6_K kernels |

Scope: **74 files, 21,518 insertions, 38 deletions** against `v0.9.6` — 27 docs, 26 `kindi/`,
17 tests, 4 tools. That is the existing Arc backend scope plus roughly 2.4k lines of resident
fusion and evidence, with the 29-file Dory intake/reference removed. The update does not add a
new backend beyond the existing Arc one. The default CUDA/ROCm/CPU execution path is unchanged;
the shared discovery and cache hooks are additive.

The branch deliberately does **not** carry the fork’s 1,196-line Arc roadmap or `AGENTS.md`;
those were replaced with #87’s concise Arc page and a 60-line kernel page. Dory is deliberately
out of scope: its intake/reference/evidence stays in #98/#99. The Q5_K/Q6_K GEMV kernels remain
because they are independent dequantising kernels with their own tests; the MTP plumbing remains
because the original Arc reference already carried it. This is still a backend reference PR, not
a small feature PR, but it no longer duplicates Dory. Do not open another Arc PR for the
difference.

### 4.3 Verification actually run

| Check | Result |
|---|---|
| `python -m pytest -q tests/test_intel_step.py tests/test_intel_layer.py tests/test_intel_engine.py tests/test_intel_pack.py` | **86 passed, 9 skipped** |
| `python -m pytest -q` | **226 passed, 12 skipped** |
| `python -m kindi.config_reference --check` | **passed** (36 config keys, 497 environment reads) |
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

Use `--force-with-lease` because the branch was rebased onto 0.9.6; do not use a bare
`--force`. Confirm the remote head is still `b2a3252` first.

```sh
git ls-remote myfork refs/heads/arc-a770-0.7.2
git push --force-with-lease=arc-a770-0.7.2:b2a3252 \
  myfork prep/pr87-arc-096-trim:arc-a770-0.7.2
```

Then set the title to **`Arc A770 support on top of 0.9.6`** and paste the body below.
Keep the PR as a draft until the maintainer opens the 1.0 review; this update is not a review
ping.

### 4.5 Copy/paste body for #87

````markdown
## Update: rebased onto Kindi 0.9.6, trimmed to Arc, and added resident decode

This updates the Arc A770 branch from 0.9.0 to the current **Kindi 0.9.6** (`93ac6b0`), removes
the duplicated Dory intake/reference work (that stays in #98/#99), and adds the measured resident
decode path and three fused folds. The previous 0.9.0 head (`b2a3252`) is superseded by this head.

The default CUDA/ROCm/CPU execution path is unchanged. The shared hooks are additive:
`kindi cards` gains an Intel row, cache restores call an optional `state_restored` hook, and
`Turns.wait` reports whether the write queue drained.

## What changed since the 0.9.0 head

- Rebased onto `v0.9.6`; the 0.9.6 fixes are included and the Arc code needed no conflict
  resolution.
- **Trimmed to Arc-only**: removed the 29 Dory intake/reference/evidence files; Dory stays in
  #98/#99. The Q5_K/Q6_K GEMV kernels and their tests remain, but this branch adds no Dory
  loader, conversion refusal or reference tool.
- **Resident decode** (`KINDI_INTEL_RESIDENT=1`, or `--resident`): keeps `h`, the convolution
  state, the delta-rule matrix and the K/V cache on the A770, so a layer no longer uploads and
  reads its intermediates.
- **Fused folds**: `norm_fold`, `silu_fold` and `gdn_mix_fold` do the elementwise pass and the
  signed Hadamard fold in one work-group. The resident path defaults to the fused form;
  `KINDI_INTEL_FUSE=0` keeps the split kernels for A/B.
- **Build isolation**: the fused kernels are built only on the resident path, leaving the
  default host/server build unchanged.
- Regenerated `docs/CONFIGURATION-REFERENCE.md` (497 environment reads) and kept the Arc pages
  concise: the 0.9.6 update does not import the fork’s roadmap or handoff files.

## Measured result (A770, paired A/B)

| pack | split ms/step | fused ms/step | saved | saved % |
|---|---:|---:|---:|---:|
| Bonsai 2 2B | 40.644 | 38.069 | 2.575 | 6.34% |
| Bonsai 2 4B | 56.877 | 55.251 | 1.626 | 2.86% |
| Bonsai 2 9B | 67.203 | 63.319 | 3.884 | 5.78% |
| Bonsai 2.5 27B | 146.174 | 141.962 | 4.212 | 2.88% |

The 27B also drops **1,527 → 1,286 enqueues** per token. Tokens are identical in every paired
cycle; the 27B teacher-forced gate’s two steps differ by **7.01e-05 and 1.11e-04** (largest
**1.11e-04**). The GEMV half of the step is unchanged: this is launch fusion, not GEMV-group
fusion, and 1,286 launches remain.

These are the fork’s A770 measurements from the resident path. They were not re-measured on
0.9.6, because no A770 was attached during this rebase.

## What this PR contains

- Intel/OpenCL probes and the `kindi intel-*` commands.
- The Arc decode engine and `KINDI_DEVICE=intel` routing through `make_engine`.
- Prompt-cache `state_restored` hand-off for saved openings/turns/branches.
- Q5_K/Q6_K dequantising GEMV kernels (unit-tested; no Dory loader in this branch), the MTP
  head, and the resident fusion above. Dory itself stays in #98/#99.
- Focused tests and the A770 evidence pages linked from `docs/INTEL-ARC.md`.

## Validation

```text
python -m pytest -q tests/test_intel_step.py tests/test_intel_layer.py \
  tests/test_intel_engine.py tests/test_intel_pack.py
86 passed, 9 skipped

python -m pytest -q
226 passed, 12 skipped

python -m kindi.config_reference --check
passed (36 config keys, 497 environment reads)

python -m compileall -q kindi
passed

git diff --check
clean
```

The skips are hardware-gated A770 tests. The full suite above is the trimmed 0.9.6 + resident
rebuild; the focused Intel suite is the narrower gate. No model weights, user-specific paths or
secrets are included.

## Limits

- This is still **experimental probe + decode**, not an M3 support claim.
- No installer, backend registry/catalog, multi-card or CPU+Arc tandem.
- Dory is deliberately out of scope; #98/#99 carry the intake/reference work.
- The 27B server path requires host attention and f16 K/V; the smaller packs remain probe paths.

No review request is implied by this update. I will keep it in draft until the 1.0 review opens.
````

---

## 5. Update #53 — Intel probe on 0.9.6

### 5.1 Why it needs an update

- The live PR has **two commits based on v0.7.1** (`18439e6` + `658a885`); current `main` is
  v0.9.6. The Windows / Level Zero extension is already in the PR; it is not missing.
- It conflicts with 0.9.6 in `kindi/__main__.py` (the CLI gained `io`, `sessions`, `caps` and
  `turbo` after this branch).
- This is therefore a maintenance rebase of the existing two commits, not a feature update; the
  only code/test change is the host-neutral oneAPI assertion.

### 5.2 Prepared branch

Local branch: **`prep/pr53-intel-096`** at **`ac2eea1`**

- `ffd895a` — the original read-only probe, refused `KINDI_DEVICE=intel` loudly.
- `ac2eea1` — the existing Windows / Level Zero enumeration, rebased with the 0.9.6 CLI; the
  host-neutral oneAPI test is included.

Scope: **4 files, 1,383 insertions, 2 deletions** against `v0.9.6` (`kindi/intel.py`,
`kindi/engine.py`, `kindi/__main__.py`, `tests/test_intel.py`). The conflict was additive:
0.9.6’s `cmd_io`, `cmd_caps`, `cmd_sessions`, `cmd_turbo` and their parsers are kept, and
`intel-info` is added beside them.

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
git push --force-with-lease=pr/07-intel-probe:658a885 \
  myfork prep/pr53-intel-096:pr/07-intel-probe
```

The PR title remains accurate; no title change is required. Paste the body below.

### 5.5 Copy/paste body for #53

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
| Resident Arc decode and fused folds | `prep/pr87-arc-096-trim` | **No** | Belongs in #87; the maintainer asked for updates on that branch. A stacked PR would add a fifteenth open PR before the backend is reviewed. |
| Arc Q5_K/Q6_K and MTP | Existing #87 | **No** | Stay in the Arc reference; the kernels are unit-tested and the MTP plumbing is pre-existing. |
| Dory intake / reference | #98 / #99 | **No** | Deliberately removed from #87; already open. #99 stays draft until the 4/4 gate. |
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
The trimmed #87 is already the smallest coherent Arc reference without dropping the MTP plumbing
or the Q5_K/Q6_K kernels.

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
2. **Push #87** with the force-with-lease command in §4.4.
3. **Update #87 title and body** from §4.5. Keep it draft.
4. **Push #53** with the force-with-lease command in §5.4.
5. **Update #53 body** from §5.5. Use a short update comment only if GitHub does not show the
   body change clearly; do not add a separate review ping.
6. **Verify** both heads, that each PR is mergeable, and that no unrelated PR was touched.
7. **Stop.** Do not post on #55/#66–#79/#98/#99, do not open a new PR, and do not ask for
   review. Wait for the maintainer’s 1.0 signal.

No push, force-push, close, reopen or body update is authorized by this document alone. The
user must approve the two pushes and the two body changes.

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
| Force-push loses the maintainer’s review context | Use `--force-with-lease` against the exact old head; the PR body says the previous head is superseded; keep the old head recoverable as `b2a3252` / `658a885`. |
| #87 is too large to review | The prepared head is trimmed to 74 files / 21.5k insertions by removing the 29 Dory files, and it does not import the fork roadmap/handoff. Do not add a second Arc PR. |
| #53 and #87 overlap | #53 is the probe-only starting point; #87 is the engine. Keep both, as the maintainer requested; do not fold one away. |
| Rebased adapter/tandem branches bit-rot | They are already conflicted; waiting is cheaper than ten rebases. Rebase only the specific PR the maintainer names next. |
| A3B fork fix is mistaken for an upstream bug | The plan records that 0.9.6 already has `zip(names, srcs)`; do not open a PR for it. |
| Performance numbers are stale or over-claimed | State that the A770 table is the fork’s earlier paired run, not a fresh 0.9.6 measurement; report token equality and the logit delta separately. |
| Updating a draft creates a review expectation | Keep #87 in draft; say explicitly that no review request is implied. |
| Dory PR bodies still say “rebased to 0.9.0” | Their code merges cleanly against 0.9.6. Leave the bodies untouched now; refresh the base line only with the substantive Dory gate/review update, so the edit is not pure notification noise. |
| Trimming Dory from #87 drops the live Arc Q5_K/Q6_K reference evidence | The kernels and their synthetic/unit tests remain; no live Dory run is claimed in #87. The Arc server/decode evidence that remains is the Bonsai path. |

---

## 10. Evidence index

- Live PR state: GitHub API, 2026-12-05; 19 open repository PRs, 14 authored by `atimelessrage`.
- Latest release: `v0.9.6` (`93ac6b0`), published 2026-12-05.
- #87 update branch: `prep/pr87-arc-096-trim` at `f6b8a50`; 74 files / 21,518 insertions vs
  `v0.9.6`; full suite 226 passed / 12 skipped; focused suite 86 passed / 9 skipped; config
  reference 497 reads; the 29 Dory files are removed and no live Dory run is claimed.
- #53 update branch: `prep/pr53-intel-096` at `ac2eea1`; 4 files vs `v0.9.6`; 16 tests passed;
  `intel-info --json` valid.
- Resident fusion evidence:
  [`2026-12-05-i7-8086k-arc-a770-resident-fusions`](../benchmarks/2026-12-05-i7-8086k-arc-a770-resident-fusions/README.md).
- Prior persistent-GEMV rejection:
  [`2026-11-29-i7-8086k-arc-a770-step-persist-gemv`](../benchmarks/2026-11-29-i7-8086k-arc-a770-step-persist-gemv/README.md).
