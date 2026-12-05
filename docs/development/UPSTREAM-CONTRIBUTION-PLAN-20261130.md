# Upstream contribution plan — Kindi 0.9 queue

> **Superseded 2026-12-05.** Kindi 0.9.0 shipped and the maintainer closed the 0.9 queue;
> 0.9.5 and 0.9.6 are now public. Use
> [`UPSTREAM-CONTRIBUTION-PLAN-20261205.md`](UPSTREAM-CONTRIBUTION-PLAN-20261205.md) for the live
> 0.9.6 queue. This page is retained as history.

- **Date:** 2026-12-04
- **Upstream:** `ahtx/kindi`
- **Official baseline:** `origin/main` at `c71b77a` (v0.9.0, released 2026-12-01)
- **Fork integration head:** `ab4a336` (not an upstream commit)
- **Scope:** preserve the maintainer's PR queue, close nothing without confirmation,
  and ask #81 to confirm the current list. This supersedes the 2026-11-30 0.8.1 plan
  and withdraws its `Park/close` decisions.

---

## 1. Decision

**Do not close any PR the maintainer has queued.** The 0.9 note is an explicit
scheduling decision, not an invitation to prune the queue. The old plan's sixteen
`Park/close` rows are withdrawn.

The queue is:

| Group | PRs | Action |
|---|---|---|
| 0.9, with this fork as author | #52, #54, #56, #57, #59, #60, #61, #62, #65, #73, #74 | **Keep open.** The maintainer has a note on each and said they would close them when 0.9 is public. 0.9.0 is now public: do not pre-empt or reopen them. |
| Held for a measured result | #55 | **Keep open.** It stays available in case a per-card cost table changes the result. |
| Intel Arc 1.0 starting point | #53, #87 | **Keep both open.** The maintainer names both as the starting point; #53 is not a duplicate to close. |
| Backend contract and adapters | #66, #67, #69, #70, #71 | **Keep open.** Post-0.9 review; no date. |
| CPU+GPU tandem | #77, #78, #79 | **Keep open.** Post-0.9 review; no date. |
| Gemma 4 adapter | #68 | **Keep open.** Not planned now, but the maintainer did not ask for it to be closed. |

**No open PR in this queue is a clear duplicate or stale enough to close.** In
particular:

- #53 and #87 are not interchangeable: the maintainer explicitly says both are the
  Intel Arc starting point. Do not "consolidate" them by closing one.
- #78 and #79 are part of the tandem set the maintainer says will be reviewed after
  0.9. Do not fold them away before that review.
- #69–#71 are the adapter stack named for post-0.9 review; #68 is separately not
  planned now. "Not planned now" is not "close now."
- #76 is already shipped in 0.7.0, so it should already be closed by the maintainer.
  Do not reopen or resubmit it. The same applies to every other shipped number below.

A PR may be closed only if **all** of the following are true:

1. the maintainer explicitly confirms that specific PR is a clear duplicate of a
   named PR, is already shipped, or is abandoned/rejected as stale;
2. the closure comment names the duplicate, replacement, or reason; and
3. the branch is tagged or otherwise retained so the work can be recovered.

That is a future exception, not an action in this plan.

The 0.9 queue has priority over new work. Do not open a Dory PR, refresh a queued
branch, or ask for review while the queue is being confirmed.

---

## 2. Queue ledger

This is the working ledger from the last local audit, updated with the maintainer's
0.9 note. Re-check the live PR pages before touching anything; this file does not
replace GitHub state.

### 2.1 0.9 author queue — keep open

| PR | Branch | Why it stays open |
|---:|---|---|
| #52 | `pr/06-io-probe` | Named by the maintainer as a 0.9 PR with this fork as author. |
| #54 | `pr/08-gbnf` | Named 0.9 PR; grammar engine. |
| #56 | `pr/10-caps` | Named 0.9 PR; capability reporting. |
| #57 | `pr/11-config-reference` | Named 0.9 PR; generated configuration reference. |
| #59 | `pr/13-dtypes` | Named 0.9 PR; host BF16/FP8 codecs. |
| #60 | `pr/14-ollama-links` | Named 0.9 PR; Ollama links/convenience. |
| #61 | `pr/15-grammar-server` | Named 0.9 PR; server-side grammar integration. |
| #62 | `pr/16-responses-api` | Named 0.9 PR; Responses API. |
| #65 | `pr/19-sessions-api` | Named 0.9 PR; HTTP sessions. |
| #73 | `pr/21-stock-parity` | Named 0.9 PR; stock-parity evidence. |
| #74 | `pr/22-sessions-cli` | Named 0.9 PR; session CLI. |

These PRs are the maintainer's to close now that 0.9 is public. Do not add "please
close" comments, do not close them yourself, and do not rebase them unless the
maintainer asks for a specific update. If they have already been closed, leave them
closed.

### 2.2 Held, Intel, and post-0.9 — keep open

| PR | Branch | Why it stays open |
|---:|---|---|
| #55 | `pr/09-adaptive-draft` | The maintainer keeps it open for a possible per-card cost table. |
| #53 | `pr/07-intel-probe` | Intel Arc 1.0 starting point, paired with #87. |
| #87 | `arc-a770-0.7.2` | Intel Arc 1.0 starting point, paired with #53. |
| #66 | `pr/23-backend-contract` | Backend contract; review after 0.9. |
| #67 | `pr/24-bonsai-adapter` | Reference adapter for #66; review after 0.9. |
| #69 | `pr/26-lightning-adapter` | Adapter stack; review after 0.9. |
| #70 | `pr/27-nanbeige-adapter` | Adapter stack; review after 0.9. |
| #71 | `pr/28-dsv41-adapter` | Adapter stack; review after 0.9. |
| #77 | `pr/31-tandem-core` | CPU+GPU tandem; review after 0.9. |
| #78 | `pr/32-tandem-placement` | Tandem set; review after 0.9. |
| #79 | `pr/33-tandem-memory` | Tandem set; review after 0.9. |
| #68 | `pr/25-gemma4-adapter` | Not planned now; keep open until the maintainer says otherwise. |

No rebase, force-push, body rewrite, or review ping is authorized for these PRs by
this plan.

### 2.3 Already shipped — do not resubmit

The maintainer's note says these are already shipped:

- 0.7.0: #48, #49, #72, #76
- 0.7.2: #50, #58
- 0.8.0: #47, #51, #63, #64, #75

They are not part of the open queue. Do not reopen them, do not open replacement PRs
for the same content, and do not count them as "stale work" that this plan should
close. If one is still showing open, ask the maintainer to confirm and let them close
it.

### 2.4 What counts as clear duplicate or stale work

A PR is a **clear duplicate** only when the maintainer names the canonical PR and asks
for the other to be closed. A PR is **stale work** only when it is already shipped,
explicitly abandoned by its author, or explicitly rejected by the maintainer.

None of the open PRs in §2.1–§2.2 meets that bar today. The old plan's claim that #53
was superseded by #87 was wrong after the 0.9 note: the maintainer calls both the
starting point. The old plan's proposal to fold #78/#79 into #77 and #68–#71 into #66/#67
was also premature; those are exactly the PRs the maintainer has queued for a later
review.

---

## 3. What not to do

- **Do not close any PR in §2.1–§2.2 without the specific maintainer confirmation
  required by §1.** That includes the open PRs in #66–#79 and #87, and none of them
  may be closed merely to "reduce the queue."
- **Do not rebase the queued PRs now.** The maintainer has not asked for refreshed
  branches, and a rebase changes the review context.
- **Do not post per-PR status comments.** One comment on #81 is enough.
- **Do not open Dory PRs yet.** Dory is new work outside the confirmed queue; prepare
  it only after the maintainer confirms the queue and the user authorizes the push.
- **Do not treat the 2026-11-30 merge simulation as current.** It was taken against
  0.8.1 and is now historical.

---

## 4. The one #81 comment

Post this once, after the user authorizes it. It asks for confirmation; it does not
announce withdrawals or ask for immediate review.

```text
Status check on the 0.9 queue

Thanks for the 0.9 note. Now that Kindi 0.9.0 is public, before we touch anything,
please confirm the queue we should honor:

- #52, #54, #56, #57, #59, #60, #61, #62, #65, #73, and #74 are the PRs you listed
  with us as author for 0.9. If you have already closed them as planned, we will leave
  them closed; otherwise we will leave them for you to close.
- #55 stays open for a possible per-card cost table.
- #53 and #87 are the Intel Arc 1.0 starting point. We will keep both open.
- #66, #67, #69, #70, #71 and #77, #78, #79 are the backend/tandem work you will
  review after 0.9. We will keep all of them open and wait for your signal. We are
  treating #68 as open and not planned; is that still correct?

Is that still the current queue? If any of these is a clear duplicate or stale, please
name it and we will close only that one. We will not close or rebase the queued PRs
unilaterally.

No review request is implied; this is only a queue check.
```

Do not add a Dory pitch to this comment. Dory is not part of the maintainer's current
queue, and mixing it in turns a confirmation request into a new review request.

---

## 5. Dory work is not queued

Dory is the fork's only substantial feature family without an upstream PR, but that
does not make it part of the 0.9 queue. Treat it as **parked pending confirmation**.

If the maintainer confirms the queue and asks for Dory, prepare it on the 0.9.0 base
(`c71b77a`) in two stages:

| Stage | Branch (suggested) | Contents | Claim |
|---|---|---|---|
| D1 — intake | `dory-intake-0.9.0` | `kindi/dory.py`, `tests/test_dory.py`, `loop-info`, `convert` refusal, trimmed `docs/DORY.md` | metadata recognition/validation only; **no inference** |
| D2 — reference | `dory-reference-0.9.0` | `tools/dory_reference.py`, `tests/test_dory_reference.py`, sanitized goldens, RoPE correction | diagnostic forward; **no support claim** |

Dory still does not have exact k=1/k=2 token parity, an engine, or a released runtime
path. The prior RoPE correction (NeoX split-half, exponent `-2i/head_dim`) is not
committed. The exactness gate remains open: 0/4 k=1 goldens exact, and k=2 first
diverged at generated id 20 in the prior run. Do not describe Dory as supported, and
do not open D1/D2 until the queue is confirmed and the user authorizes it.

D3 (CPU engine) and D4 (Arc Q5_K) are later roadmap stages, not submissions.

---

## 6. After the maintainer confirms

Only then choose one of these paths:

1. **Queue confirmed as-is:** leave every open PR untouched. If the maintainer closes
   the 0.9 set after release, let it happen. Wait for the post-0.9 review signal.
2. **Duplicate named:** close only the named PR, with a comment that names the
   canonical PR and preserves the branch. Do not close the canonical PR.
3. **Dory approved:** prepare D1 on `c71b77a`; do not mix it with the queued PRs.
4. **Review of the post-0.9 stack starts:** follow the maintainer's order. The likely
   order is #66 contract, #67 reference adapter, then the #69–#71 adapters; #77
   tandem umbrella, with #78/#79 as its placement/memory follow-ups. #68 waits for an
   explicit request. Do not invent dates.

No push, force-push, close, reopen, or new PR happens without the user's explicit
instruction.

---

## 7. Verification before any future action

Before touching a PR, re-check its live state and the branch:

```bash
git fetch origin
git merge-base --is-ancestor c71b77a origin/main
git log --oneline --decorate -1 origin/main
git tag --list 'backup/pr*'
```

For each open PR, confirm on GitHub that it is still open, has not been merged, and
has not been superseded by a maintainer comment. The ledger in §2 is not a substitute
for that check.

If Dory work is later authorized, rerun:

```bash
python -m pytest tests/test_dory.py -q
python -m pytest tests/test_dory_reference.py -q
python -m pytest tests/test_no_secrets.py tests/test_secret_history.py -q
python -m compileall -q kindi
```

Sanitize Dory paths and goldens; no model weights, full tensor dumps, local absolute
paths, tokens, or credentials may be committed.

---

## 8. Risks and non-goals

| Risk | Mitigation |
|---|---|
| We close a PR the maintainer queued | No closure without the §1 confirmation of a named duplicate, shipped PR, or stale PR; #81 asks for confirmation. |
| We rebase a queued PR and lose the maintainer's review context | No rebase or force-push in this plan; wait for a specific request. |
| #53/#87 are "consolidated" by us | Keep both; the maintainer calls both the Intel Arc 1.0 starting point. |
| #78/#79 or #68–#71 are folded away prematurely | Keep the full tandem/adapter sets; let the maintainer choose the review order. |
| Dory is presented as supported | Separate intake/reference stages, explicit 0/4 gate, no Dory PR before confirmation. |
| The old 0.8.1 plan is mistaken for current | This document supersedes it; the `Park/close` table is withdrawn. |

**Non-goals:** unconfirmed closures, rebasing queued branches, refreshing PR bodies,
reopening shipped PRs, opening Dory PRs, or requesting review before the maintainer
confirms the queue. The only closure path is the explicitly confirmed one in §1.
