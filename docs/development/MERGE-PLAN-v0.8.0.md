# Merge plan: upstream v0.8.0 into the Intel/MTP tree

> **Historical (v0.8.0), superseded; do not execute.** This is the merge record for v0.8.0.
> The current post-0.9.6 merge/contribution plan is
> [`../../UPSTREAM-CONTRIBUTION-PLAN.md`](../../UPSTREAM-CONTRIBUTION-PLAN.md); the live
> comparison is [`../../UPSTREAM-COMPARISON.md`](../../UPSTREAM-COMPARISON.md) §0.

Status: **phases 1-4 executed** (merge `8160225`, MTP unification 2026-11-29); phase 5 (close-out gate and
push) outstanding. The inventory below is the plan as written before the merge, kept for its reasoning.
The conflict inventory below comes from a read-only trial merge against the local object database
(`git merge-tree $(git merge-base HEAD v0.8.0) HEAD v0.8.0`); neither worktree was modified to produce it.

## 0. Endpoints and headline numbers

| side | ref | date | ahead of base |
|---|---|---|---|
| base | `1cb59d2` (Kindi 0.7.1) | 2026-11-23 | — |
| ours | `merge/upstream-0.7.0` @ `7f7aa36` | 2026-11-28 | 1088 commits |
| theirs | `v0.8.0` (`23d266d`) | 2026-11-27 | 9 commits |

- Upstream-side paths: **82**. Our-side paths changed vs base: **1278**. Overlap (both sides changed): **47**.
- Trial merge: **106 conflict-marker hunks in 36 files** (`engine.py` 13, `server.py` 11, `docs/DOCKER.md` 10,
  `convert.py` 5, `cache.py` 5, `__main__.py`/`tp.py`/`route.py`/`README.md` 4 each, the rest ≤3).
- **12 more files were changed on both sides but merge textually clean** (adjacent, non-overlapping hunks) —
  review-only, see §3.3. `mtp.py` is one of them: our `allow_pickle=False` and their `base_sha256` guard compose.
- **4 genuine add/add collisions** (both sides created the same path independently): `jsonio.py`, `lora.py`,
  `tc_turing.py`, `vram.py` — see §3.1.
- **34 upstream paths merge with no action** (new files we never touched + files only upstream changed) — see §3.4.
- **Zero overlap with our Intel/MTP files.** Upstream 0.8.0 touches none of `kindi/intel_step.py`,
  `kindi/intel_mtp.py`, `kindi/mtp_cpu.py`, `tools/mtp_arc_extract.py`, `tools/mtp_same_rows.py`,
  `tools/attn_4k_ab.py`, `tools/attn_identity.py`, `tools/attn_short_3way.sh`, `tests/test_intel_mtp.py`,
  `tests/test_mtp_same_rows.py`, `docs/MTP.md`, `docs/INTEL-ARC-KERNELS.md`. The Arc work cannot be clobbered
  by this merge; all risk is in shared core files both lines evolved.

## 1. Verdict up front

1. **The merge is mid-size, not huge.** 36 conflict files looks like a lot, but 10 hunks sit in `docs/DOCKER.md`,
   and every other file outside `engine.py`/`server.py` has ≤5 hunks with a mechanical answer. The real work is
   two files plus three architecture decisions.
2. **Upstream 0.8.0's "speed" is almost entirely CUDA kernels and other-model paths** (table in §2). None of it
   executes on the Arc (OpenCL/Level Zero) or in our CPU 2.5 lane, so "full 0.8 speed + Intel support" means:
   take upstream's portable plumbing and CUDA wins as-is (env-gated, no Intel cost), keep our Arc path untouched,
   and unify only where the two lines meet — the MTP head format and the shared core.
3. **Three decisions need an owner, everything else is mechanical** (§4): the MTP head home (in-pack vs sidecar),
   the server model (our Gate/admission vs upstream `admission.py` + Anthropic routes), and the Turing backend
   (our `tc_turing` sibling vs upstream's `KINDI_TURING` define).
4. **Do not merge during a lease window.** Phases 1–3 below are CPU-only and device-safe, but phase 5 (gates)
   needs the Arc; schedule the merge so verification lands on an idle window. `main` stays frozen until then.

## 2. What upstream 0.8.0 actually is (all 9 commits)

| commit | subject | size signal | relevance to us |
|---|---|---|---|
| `a2eebdd` | Kindi 0.7.2 | `lora.py` new (280), `engine.py` +118/−?, `kindi.cu` +156, `cache/config/server/convert` small | LoRA + error-body groundwork. **We already ported this independently** (`d58dbf0`, own `lora.py` 282 lines, 6 diff-lines vs theirs) → verify equivalence, drop dupes |
| `22af8d4` | PR #58 one OpenAI error body | `apierr.py` new (16), `oai`/`route`/`server` wiring | **Already ported** → drop, keep our wording where tests pin it |
| `64976b7` | PR #50 `load_json` closes files | `jsonio.py` new (12) + `cache/cpu/engine/tp` swaps | We have our own `jsonio.py` (14 lines, 24 diff-lines) → pick one helper, apply everywhere |
| `d5f1fd1` | PR #47 gpudrv in DeepSeek cal | `dsv41_xcal.py` 3 lines | Windows-CUDA only; we already load the driver on Windows (`2abf9ad`) → take, confirm same call site |
| `f81e803` | PR #51 `bench --sample-vram` | `vram.py` new (107) + `bench.py`/`__main__.py` wiring | We have our own `vram.py` (138 lines, **219 diff-lines**) → real compare, keep the tested one (§4) |
| `f5aee57` | PR #63 admission limits | `admission.py` new (133) + `config/server` + CONFIG docs | We have our own queue bound (`a2dbee2`) → keep ours, port rate/body-size limits (§4) |
| `24d590b` | PR #64 Anthropic Messages API | `anthropic.py` new (281) + `server.py` +104/−17 + admission tweaks | We have our own gated `/v1/messages` (selftested) → keep ours, compare `count_tokens` route-by-route (§4) |
| `0f6aa5a` | PR #75 Turing sm_75 TC | `tc_turing.py` new (65) + `tca.cu` +19 + `tc.cu` +23 + `spec.py` +18/−4 + cache fingerprint key | **Direct collision with our own `tc_turing.py` (69)** → architecture decision (§4). Still off by default upstream, still inexact on 2B/4B |
| `88d6b61` | Kindi 0.8.0 (the speed release) | see speed table below | Take CUDA/model wins as-is; port the MTP plumbing; note the 27B exclusion |

### 2.1 The 0.8.0 speed inventory — hardware gates and what transfers to Arc

Every number below is upstream's (`docs/SPEED.md`, `CHANGELOG.md`); none was re-measured here.

| upstream win | gate | transfers to Arc / our CPU 2.5 lane? | plan action |
|---|---|---|---|
| Bonsai 2/4/9B fused GDN + attention-setup kernels (`k_gdn_pro`, `k_gdn_epi`, `k_att_pro`; `KINDI_DENSE_FUSE`, on by default) | CUDA, `HK==128`, `NV%4==0` | **No.** CUDA-only kernels. Upstream notes the 27B runs on the plan engine (`kindi.tp`), which has **no fused path** — the 27B lane we use is excluded on both lines | Take as-is (13th engine hunk + `kindi.cu` hunk); NVIDIA-only win, zero Intel cost, zero Intel benefit |
| Bonsai 2.5 27B MTP head in-pack (`python -m kindi.bonsai25_mtp`, int8+scale `.npz`, Ampere+ drafts 2 tokens by default; RTX 3090 greedy write 85–87 → 135–167 tok/s) | CUDA Ampere+, published pack head | **Plumbing yes, speedup no.** Our Arc path uses the `mtp_blk64.npz` sidecar + `intel_mtp.Head` + no verify loop on OpenCL; a CUDA drafting loop does not transfer | Adopt the in-pack format + `reference-bonsai25-27b.json` + `verify.py` wiring for CUDA parity; keep sidecar + Arc gate; unify readers via the already-mirrored `requant_int8`/`load_upstream_head` (§4) |
| Qwen3.8-Flash-Next prompt profile (page-locked experts, fp16 prompt GEMMs, `KINDI_QXG_PROFILE`) | RTX 3060 + that model | No (other model, CUDA) | Take as-is |
| DeepSeek V4.1 partial top-p sort (`KINDI_DSV_TOPP_PARTIAL`) | RTX 3060/M4000 + that model | No | Take as-is |
| Lightning adaptive prefill chunks (`KINDI_LT_ADAPT_PREFILL`) | GTX 1080 + that model | No | Take as-is |
| Qwen CPU path (fp32 matmuls, tiled attention, NUMA pool, CPU MTP drafting; dual-Xeon vs ik_llama.cpp win) | dual Xeon + that model | **Ideas only.** Our CPU lane is `kcpu.c`/thread-pool work for Bonsai; Qwen CPU files auto-merge clean | Take as-is; file the NUMA/tiled-attention ideas as a measured follow-up, not part of this merge |
| Inkling host-copy avoidance, Flash-Next planner, installer changes | various CUDA | No | Take as-is |
| Turing TC (`KINDI_TC_TURING`, off by default; 2070S 2B 179 → 334 tok/s but 1/40 verify mismatch, 4B KeyError open) | TU10x cards | No (CUDA; and ours exists) | Architecture decision, §4 — default stays off on both lines either way |

Bottom line for the "best of" goal: on the Arc, 0.8.0 contributes **no speedup** — its wins are CUDA-gated.
What 0.8.0 contributes to *us* is the MTP-in-pack standard, the `verify` reference for 2.5, hygiene
(`load_json`, error body — both already ported), and server hardening pieces worth porting selectively.
Saying otherwise would be a speed claim without a measurement, so the merged tree must keep every
`docs/SPEED.md` number scoped to the hardware it was measured on (those doc files merge cleanly).

## 3. Conflict inventory

### 3.1 The 4 add/add collisions (resolve pairwise, smallest first)

| file | ours | theirs | diff shape | resolution |
|---|---|---|---|---|
| `kindi/jsonio.py` | 14 lines | 12 lines | 24 diff-lines; same docstring ("never leave a pack file open") | Eyeball both; keep one (likely ours + their extra opener), fix the single import in `engine/cache/cpu/tp` |
| `kindi/lora.py` | 282 lines | 280 lines | 6 diff-lines; same 0.7.2 origin | Diff, take the union; our LoRA tests are the gate |
| `kindi/vram.py` | 138 lines | 107 lines | **219 diff-lines**; same purpose, different implementation | Real read during merge: compare sampling method + which one has tests; keep the tested one, port missing metrics; `bench.py`/`__main__.py` wiring follows the winner |
| `kindi/tc_turing.py` | 69 lines | 65 lines | **110 diff-lines**; same name, different architecture (ours: same-names sibling + own `.cu`, PTX 6.5 native; theirs: `KINDI_TURING` define reusing `tc.cu`/`tca.cu`, still inexact on 2B/4B) | Architecture decision, §4 — do not touch until decided; `spec.py`/`cache.py`/`tca.cu` hunks follow the decision |

### 3.2 The 32 marker conflicts (file, hunks, upstream cause → resolution)

Core (do these first, in this order):

| file | hunks | upstream cause | our weight | resolution |
|---|---|---|---|---|
| `kindi/engine.py` | 13 | fusion wiring + KERNELS +3; LoRA init; `load_json` import | 30 commits (layer-select, partial head, `_upload`, LoRA kernel choice, extended `__init__`) | Take fusion (theirs, CUDA-only, env-gated). Keep every fork feature. Unify the `jsonio` import. **Open:** their `f32.bin`/signs block vs our sign loading — side-by-side read, keep whichever our `intel_step` sign path actually exercises; do not regress `run.signs` |
| `kindi/server.py` | 11 | error body (#58) + Anthropic (#64) + admission (#63) + 0.7.2 LoRA | 51 commits (Gate, auth, `pre_reject`, admission bound) | Error body: already ported — drop dupes, keep our tested wording. Anthropic: keep our gated `/v1/messages`, compare `count_tokens` route-by-route. Admission: keep our bound, port rate/body-size via their (clean-add) `admission.py`. LoRA wiring: already ported |
| `kindi/spec.py` | 3 | Turing TC import + `SpecKernels` wiring | 23 commits (mode resolver) | Follows the tc_turing decision; keep our resolver regardless |
| `kindi/config.py` | 3 | admission keys + 0.8 keys | 12 commits | Union, then regenerate `docs/CONFIGURATION-REFERENCE.md` + `config_reference --check` |
| `kindi/cache.py` | 5 | `load_json` + `_ARITH` tc entry + `tc_turing`/`lora` fingerprint keys | 16 commits | Take all (fingerprint semantics match ours); note: new keys invalidate saved states exactly as upstream — our cache tests pin this, update the pinned value deliberately |
| `kindi/cpu.py` | 1 | `load_json` only | 22 commits (affinity, prune) | Take (import only); our lane untouched |
| `kindi/tp.py` | 4 | `load_json` + 0.8.0 delta | 14 commits (plan engine) | Port hunks; keep plan-engine work; this file feeds the 27B lane, so its gate is the 27B prefill smoke, not unit tests alone |

Mechanical (batch-resolve, take both sides in file order):

`CHANGELOG.md`, `NOTICE`, `README.md`, `docs/CONFIGURATION.md` (regenerate after code merge),
`docs/CONTAINERS.md`, `docs/DOCKER.md` (10 hunks — our Windows/Arc device-order docs vs their container matrix;
take both, keep the `--device-name Arc` instability note), `docs/INSTALL.md`, `docs/WINDOWS.md`,
`install.sh`, `install.ps1`, `kindi.conf.example`, `kindi/__init__.py` (version — decide the merged version
string deliberately: ours + `0.8.0` merge note, not a silent bump), `bridge/kindi_bridge/kindi_release.py`,
`windows/monitor/kindi-monitor.c`.

Port-theirs (other-model speed; keep our adjacent customizations):

`kindi/dsv41.py`, `kindi/dsv41_server.py`, `kindi/kindi.cu` (1 hunk — take fusion kernels; re-apply our
7 commits' delta if adjacent), `kindi/nanbeige_gen.py` (3 hunks incl. their `nanbeige-mtp.npz` default —
take; our MTP side is 2.5-only), `kindi/qwen4exp_*.py` (5 files), `kindi/convert.py` (5 hunks),
`kindi/verify.py` (2 hunks — **take**: the 2.5 reference + `source_sha256` wiring is the CUDA-parity half
of the MTP decision), `kindi/oai.py` + `kindi/route.py` (error body — drop dupes, already ported),
`kindi/__main__.py` + `kindi/bench.py` (sample-vram wiring — follows the vram decision),
`kindi/chunk1.py`, `kindi/catalog.py`, `kindi/tokenizer.py` (markerless-clean? no — tokenizer has no markers;
it is in §3.3), `kindi/place.py` (§3.3).

### 3.3 The 12 clean auto-merges (no markers — review the merged result, do not re-resolve)

`kindi/dsv41_xcal.py` (gpudrv 3-liner — confirm same call site as our `2abf9ad`), `kindi/inkling2.py`,
`kindi/lightning.py`, **`kindi/mtp.py` (our `allow_pickle=False` + their `base_sha256` guard compose —
keep both; unify the error message with our sidecar `check_sidecar` wording)**,
`kindi/place.py`, `kindi/qwen4exp_cli.py`, `kindi/qwen4exp_gen.py`, `kindi/qwen4exp_mtp.py`,
`kindi/qwen4exp_ref.py`, `kindi/qx_cpu.py`, `kindi/tokenizer.py`, `windows/monitor/kindi-monitor.c`.
Semantic-conflict scan only; if any merged hunk looks wrong, it becomes a §3.2 item at merge time.

### 3.4 Upstream takes with no action (34 paths — adopt, read the flagged three)

New files: `docs/SPEED.md`, `docs/TURBO.md`, `kindi/admission.py`, `kindi/anthropic.py`, `kindi/apierr.py`,
**`kindi/bonsai25_mtp.py`** (the in-pack extractor — MTP decision §4),
`kindi/fn_cpu.py`, `kindi/fncpu.c`, `kindi/fnmodel.c`, `kindi/qx_prefill_qsa.py`,
**`kindi/reference-bonsai25-27b.json`** (adopt — our Intel path can verify against the same reference),
`kindi/turbo.py`, `tools/install_flashnext.sh`, `tools/qwen4exp_mtp_{compact,fetch}.py`,
`windows/launcher/kindi.{manifest,rc}`.
Upstream-only changes (we never touched these): `bridge/kindi_bridge/kindi_release.py`,
`docs/DEEPSEEK.md`, `kindi/cores.py`, `kindi/dsv41_cpu.c`, `kindi/dsv41_gpu_fwd.cuh`,
`kindi/inkling2_{cpu.c,dspark.c,gen.py,gpu.cu}`, `kindi/lookup.py`, `kindi/moe_cpu.{c,py}`,
`kindi/qx_cpu.c`, `kindi/tc.cu`, `kindi/tca.cu`, `windows/monitor/kindi-monitor.{manifest,rc}`.
(`moe_cpu.*`/`tca.cu` look like collisions at first glance — they are not: base 0.7.1 already had them,
we never modified them, the trial merge takes upstream cleanly. Do not "resolve" them; just review.)

## 4. The three owner decisions (decide before phase 3)

**D1 — MTP head home: in-pack (upstream) vs sidecar (ours).** Upstream writes int8+scale into the pack
(`BONSAI25_HEAD`, `base_sha256`-guarded, verified against a published reference); we extract full ternary
blocks to `mtp_blk64.npz` beside the pack and run them on the Arc with no verify loop. These serve different
runtimes (CUDA drafting loop vs Arc OpenCL gate) and our `I8Head`/`load_upstream_head` seam already reads
their format. Recommendation: **both**. Adopt `bonsai25_mtp.py` + reference json + `verify.py` wiring for
CUDA parity; keep the sidecar + `intel_mtp.Head` + k=4 no-loop gate for the Arc; unify the sha-guard wording.
Do NOT switch the Arc path to in-pack heads (different numeric format, no OpenCL reader) and do NOT claim
upstream's 135–167 tok/s anywhere near our hardware.

**D2 — Server model.** Keep ours (Gate, auth, `pre_reject`, our queue bound, our tested `/v1/messages`).
Port from upstream: rate/body-size limits via their `admission.py` (new file, wire into our server the way
their `server.py` hunks show), and a route-by-route check of `count_tokens` against ours. Drop their error-body
hunks (already ported). After the merge, our server tests plus a live `/v1/messages` selftest are the gate —
upstream's Anthropic tests do not cover our Gate.

**D3 — Turing backend.** Keep ours (same-names sibling, own `.cu`, PTX 6.5 native, CPU-reference tests here).
Port from upstream: the TU116/TU117-vs-TU10x device-name list (theirs is more complete) and the HP-bug lesson
(`KINDI_TC_HP` inexactness on 2B — check our path for the same bug class). Revisit a unified backend only with
an RTX 20 card on the bench and a `verify` gate; until then both lines stay off-by-default and the decision
costs nothing at runtime. `tca.cu` auto-takes upstream (we never touched it); `spec.py`/`cache.py` hunks
follow this decision.

## 5. Merge procedure (phases; phases 1–3 are CPU-only and device-safe)

- **Phase 0 — freeze and record.** `main` stays frozen (it already equals the session tip). Record the
  pre-merge gates on the session branch: full CPU suite green (2026-11-28: 1904/53/0), ruff gate at baseline,
  `config_reference`/`support_matrix`/`project_memory` checks clean. Back up nothing — git is the backup —
  but do not start with uncommitted work in either worktree (today: `T:/kindi` holds the CPU-MTP WIP;
  coordinate or wait for its commit).
- **Phase 1 — branch and mechanical.** `git checkout -b merge/upstream-0.8.0 && git merge v0.8.0 --no-commit`.
  Resolve §3.4 (accept), §3.3 (review each merged hunk), and the mechanical half of §3.2 (docs/install/version).
  Commit. Gate: `git diff --check`, `compileall`, docs-links + config-reference checks.
- **Phase 2 — add/add pairs.** `jsonio.py`, `lora.py` (small, union). Then `vram.py` (read both, keep tested).
  `tc_turing.py` waits for D3. Commit per file. Gate: the files' own test files plus the quality ratchet
  (no new/increased findings — the baseline is per-file, so unions must not add findings).
- **Phase 3 — core.** `engine.py` (hunk map in §3.2; signs block needs the side-by-side read),
  `server.py` (D2 checklist), `spec.py`/`cache.py`/`config.py`/`tp.py`/`cpu.py`. Regenerate
  `docs/CONFIGURATION-REFERENCE.md`. Commit. Gate: focused suites
  (`test_agents_handoff`, `test_docs_links`, server/auth/engine LoRA tests), then the full CPU gate.
- **Phase 4 — MTP unification (D1).** Adopt `bonsai25_mtp.py` + reference json (already clean-takes, just wire
  docs), keep sidecar, unify guard wording, point `docs/MTP.md` at both paths. Re-run the live gates on the
  Arc lease window (`I8Head` gate + same-rows replay) — this is the only phase that needs the device.
- **Phase 5 — close-out.** Full CPU gate + secret guards + `check_claims` (new SPEED/TURBO numbers must stay
  scoped to their hardware — refuse any merged doc that implies Arc coverage), handoff-table hashes per rule 5a,
  fast-forward `main`, owner sign-off on D1–D3.
- **Rules throughout:** never `--strategy=theirs` (or `-Xtheirs`) on shared core; every hunk resolved
  explicitly. Never rename our Intel files to match upstream names. Never touch `T:/kindi` files; the other
  agent's CPU-MTP WIP merges through them, not through us.

## 6. Risks

1. **Silent semantic conflicts in the 12 clean auto-merges** — textual cleanliness is not behavioral
   cleanliness (`qx_cpu.py`, `lightning.py`, `tokenizer.py` all feed live paths). Mitigation: the §3.3
   review pass plus the full gate, not trust in the merge algorithm.
2. **Sign-loading divergence in `engine.py`** — the one hunk without a mechanical answer; a wrong pick breaks
   every packed model load, caught only at runtime. Mitigation: side-by-side read + pack-load smoke before commit.
3. **Cache fingerprint keys** (`tc_turing`, `lora`) invalidate saved states — expected and upstream-consistent,
   but our cache tests pin old values; update deliberately, do not weaken the test.
4. **Version-string collision** (`kindi/__init__.py`) — pick the merged version explicitly; a silent take-theirs
   would mislabel our tree, a silent keep-ours would hide 0.8.0 content from `kindi info` consumers.
5. **Device contention** — phases 1–3 need no device, but do not run even the CPU gate's heavy end while the 4k
   chain owns the Arc (timing contamination runs both ways). Phase 4 waits for a lease window.

## A. Appendix — raw trial-merge evidence

- Trial command (read-only, reproducible): `git merge-tree $(git merge-base HEAD v0.8.0) HEAD v0.8.0`
  (base `1cb59d2`, ours `7f7aa36`, theirs `23d266d`).
- Hunk counts per conflicted file (106 total):
  `engine.py` 13, `server.py` 11, `docs/DOCKER.md` 10, `convert.py` 5, `cache.py` 5,
  `__main__.py`/`tp.py`/`route.py`/`README.md` 4 each, `tc_turing.py`/`spec.py`/`qwen4exp_gpu.py`/
  `nanbeige_gen.py`/`config.py`/`docs/INSTALL.md` 3 each, `vram.py`/`verify.py`/`oai.py`/`bench.py`/
  `install.sh`/`docs/CONTAINERS.md`/`docs/CONFIGURATION.md`/`lora.py`/`kindi.cu`/`jsonio.py` 2 each,
  `dsv41_server.py`/`dsv41.py`/`cpu.py`/`chunk1.py`/`catalog.py`/`__init__.py`/`kindi.conf.example`/
  `install.ps1`/`docs/WINDOWS.md`/`NOTICE`/`CHANGELOG.md` 1 each.
- Overlap set (47 files, both sides changed): §3.2 files + §3.3 files + `docs/CONTAINERS.md`,
  `docs/DOCKER.md`, `kindi/catalog.py`, `kindi/chunk1.py`, `kindi/convert.py`, `kindi/__main__.py`,
  `kindi/bench.py`, `kindi/cache.py`, `kindi/config.py`, `kindi/cpu.py`, `kindi/dsv41.py`,
  `kindi/dsv41_server.py`, `kindi/dsv41_xcal.py`, `kindi/engine.py`, `kindi/inkling2.py`,
  `kindi/jsonio.py`, `kindi/kindi.cu`, `kindi/lightning.py`, `kindi/lora.py`, `kindi/mtp.py`,
  `kindi/nanbeige_gen.py`, `kindi/oai.py`, `kindi/place.py`, `kindi/qwen4exp_{cli,gen,gpu,mtp,ref}.py`,
  `kindi/qx_cpu.py`, `kindi/route.py`, `kindi/server.py`, `kindi/spec.py`, `kindi/tc_turing.py`,
  `kindi/tokenizer.py`, `kindi/tp.py`, `kindi/verify.py`, `kindi/vram.py`, `windows/monitor/kindi-monitor.c`,
  plus the doc/install/version files in §3.2.
- No speed numbers in this plan were measured here; every 0.8.0 figure is attributed to its upstream page.

## Execution log (2026-11-28, phases 1-3)

Merge commit `8160225` on `merge/upstream-0.8.0` (parent `da95e08`, merged `v0.8.0`). CPU-only:
`compileall`, `git diff --check`, `config_reference --check`, `support_matrix --check`, 514 tests over
the touched surface plus the version/installer/docs-links/agents-handoff pins. No device run, so the
fused attention launch and the kernel-file edits are unexercised on a GPU.

### Per-file outcome

- **§3.4 clean takes (34 files):** accepted as-is.
- **Add/add:** `jsonio.py` and `lora.py` theirs (the new fused call sites need them); `vram.py` and
  `tc_turing.py` ours, with upstream's `Monitor`/`visible_buses` bus-id variant kept as a comment in
  `vram.py` for a later test.
- **Ours, full:** `tp.py` (upstream only reordered imports and dropped `kv_mode`), `convert.py` (ours
  carries PQ2_0/Q2_0/fp8 and the MTP-head block, theirs is the 0.7-era text), `verify.py` (+ their
  `source_sha256` guard), `cache.py` (+ their `tc_turing` fingerprint key), `spec.py`,
  `route.py`, `config.py`, `__main__.py`, `bench.py`, `oai.py`, `cpu.py`, `chunk1.py`, `catalog.py`
  (+ the `bonsai25-27b` alias row and support-matrix entry), `dsv41*.py` (+ their
  `--adaptive-prefill` / `--turbo` / `--dspark-verify-width` flags).
- **Theirs, full:** `qwen4exp_gpu.py` (coalesced ring, prefetch slicing), `kindi.cu`'s new fused
  kernels — but see the restore below.
- **Union:** `nanbeige_gen.py` (our `_response_grammar` + `attach_mtp`, their `HEAD_FILE` constant and
  `_lookup_for` call site).

### engine.py (13 hunks, keep-both)

| # | hunk | resolution |
|---|---|---|
| 1 | top-of-file import | theirs `from .jsonio import load_json` — the fork already imports it at line 49, so the duplicate was dropped |
| 2 | `KERNELS` tuple | union: our names + `k_gdn_pro`, `k_gdn_epi`, `k_att_pro` |
| 3 | `__init__` signature/CPU guard | ours (`layers`, `embed`, `head`, `head_rows`, CuPy check) |
| 4 | `_all_bi` + `_select_layers` | ours (upstream has no layer select) |
| 5 | `f32.bin`/signs/LoRA init | ours: `_partial_head`, `signs_%d.f32`, lora dicts, pinned-pool free on failure |
| 6 | second `load_lora` refusal | ours (restart-to-reload guard) |
| 7-8 | adapter uploads | ours `_upload`/`np.ascontiguousarray` (memory guard) |
| 9 | `lora_nmp` | ours `self.nsm` |
| 10 | adapter dtype | ours `np.float32` |
| 11 | attention | **both**: `if self.fuse_attn:` their `k_att_pro` launch; `else:` our `Kn`/`qc`/`q` rms_rows + two `k_rope` calls |
| 12 | `make_engine` | ours (the whole plan-engine dispatcher) |
| 13 | `KINDI_TP` refusal text | ours (names the `KINDI_TP=0` fix) |

The `fuse_gdn`/`fuse_attn` flags and the `k_gdn_pro`/`k_gdn_epi` call sites auto-merged, so hunk 11 is
the only place the fused path touches our code.

### kindi.cu

Taking 0.8.0's kernel file silently dropped three kernels the fork still calls: `k_padd` (the plan
engine's in-plan residual add, `tp.py`), `k_store_fp8` and `k_store_k8v4` (the fp8 and k8v4 K/V store
modes in `engine.py`). All three are restored verbatim at the end of the file under a comment, and
`tests/test_kernel_arity.py` goes green again (117 -> 118 checked sites, no new pin needed: the
restored declaration resolves the site that had become unresolvable).

### server.py (11 hunks, keep-both)

| # | hunk | resolution |
|---|---|---|
| 1 | module docstring | ours + a `/v1/messages/count_tokens` line |
| 2 | imports | ours (`api_errors`, `api.anthropic`, `api.auth`, `runtime`) |
| 3 | engine construction | ours (`tandem`, `cpu_layers`, `gpu`, `clusters` when tandem is off) |
| 4 | app setup | ours: `Gate`, `RateLimiter`, `_access`, `_logged`, `_request_meta`, `_err`, `_busy` (their `admission.Admission` middleware is not added — the same limits live in `Gate`) |
| 5 | FastAPI error handlers | ours (`api_errors.response`, 404/405/422 with `param`) |
| 6 | `_bad`/validation body | ours `api_errors.error_body` |
| 7 | `/health` | ours (slots, `runtime.describe`, gate/scheduler counters, GPU MiB) |
| 8 | `_overflow` | ours (`context_length_exceeded` + `param`) |
| 9 | chat body read | ours `_read_json_body` + `_validate_request` (16 MiB cap, per-field 400s) |
| 10-11 | SSE / non-stream error shapes | ours (`api_errors.error_body`) |

New in this merge: `POST /v1/messages/count_tokens`, built on the fork's own `api/anthropic.to_chat`
and `K.check_prompt` rather than upstream's `kindi/anthropic.py`, so a count and the `/v1/messages`
`message_start` usage come from the same path.

### Docs and version

`VERSION` and every installer/docker/README/WHY/SECURITY reference is `0.8.0-fork`;
`docs/CONFIGURATION.md` keeps the fork's rows plus the upstream rows whose code the fork now carries,
and drops 22 rows only upstream code reads (`KINDI_FNCPU_*`, `KINDI_QXG_*`, `KINDI_MTP_STAGE_PROMPT`,
`KINDI_SPLIT_*`, `KINDI_DSV_PREFILL_REUSE_UPLOADS`) — `tests/test_config_reference.py` refuses a row
nothing reads. The reference and the support matrix are regenerated.

### Phase 4 - MTP unification (2026-11-29, CPU only)

D1 resolved as "both", and the two homes now share what the merge would otherwise have duplicated:

- **One checkpoint guard.** `mtp_heads.check_base(meta, manifest, path)` is called by the CUDA reader
  (`mtp.MTPDraft`) and the CPU/Arc one (`intel_mtp.I8Head.from_upstream`); each used to raise its own
  one-line "made for a different base checkpoint" with no file and no shas in it.
- **The in-pack default can load.** `config._bonsai25_mtp` names a head Kindi generated itself, which
  `mtp_heads.verify` refused as unregistered; the default now also sets
  `KINDI_MTP_HEAD_ALLOW_UNREGISTERED=1` and leaves the checkpoint guard as the real check.
- **The extractor stamps the source it read.** `bonsai25_mtp.convert` hardcoded the catalog's *base*
  sha, so a head cut from the `-mtp` GGUF (the file the 0.8.0 changelog tells users to pass) could not
  load into a pack converted from that same `-mtp` file. It now records `sha256_file(source)`; the two
  GGUFs' trunks are byte-identical, so either source is valid for either pack.
- **One 2.5 reference.** `kindi/reference-2.5-27b.json` carries the base sha and both provenance lines;
  `kindi/reference-bonsai25-27b.json` was token-identical on 4/4 prompts and is removed.
  `verify.reference_for` routing is unchanged, so the pin in `tests/test_verify_bench_contracts.py`
  still describes the file it loads.
- The sidecar, `intel_mtp` and `KINDI_MTP_MODE` are untouched: the Arc path keeps its Q4_0 file, its
  `q40` default and its tracked gate.

Evidence: `tests/test_bonsai25_mtp.py` (6 tests: the guard's three verdicts, the config default's env
and the registry exemption, the single reference, the extractor's refusal) plus
`test_mtp_head`/`test_intel_mtp` (26 passed, 1 skipped - the live Arc test without `KINDI_INTEL_LIVE`);
the full CPU gate on this tree is **1985 passed, 53 skipped, 0 failed in 351.04 s** (`79605dd`),
`check_claims` OK 67 gates / 726 numbers, `config_reference --check` clean.

The selectors D1-D3 leave behind - `KINDI_TURING_BACKEND`, `KINDI_ADMISSION`, `KINDI_MTP_MODE` and
the head homes - are collected with their defaults and measured evidence in
[MERGE-ALTERNATIVES.md](MERGE-ALTERNATIVES.md); `python tools/alternatives_ab.py` runs the comparisons
this host can run.

### Open

- The fused attention path and the restored kernels need one GPU smoke run before any speed or
  exactness claim (`KINDI_DENSE_FUSE=1` vs `0` on the 2B).
- The in-pack MTP default (`_bonsai25_mtp`) still needs an sm_80+ card to exercise end to end; its
  CPU-side wiring is what `tests/test_bonsai25_mtp.py` covers. Phase 4's Arc rows are the tracked
  2026-11-28 gate, not a new run.

## Best-of audit (2026-11-28)

Method: for every file upstream changed between `1cb59d2` (0.7.1) and `v0.8.0` (82 files), compare its blob
with this tree: 0 files dropped, 0 absent, 29 byte-identical to upstream, 53 fork variants. A line-presence
count says nothing on the variants (the fork rewrote most of them), so the audit then compared symbols: the
148 `def`/`class` names upstream added, looked up across the whole tree. 13 were absent; each was triaged:

| upstream symbol | file | outcome |
|---|---|---|
| `cmd_turbo` | `__main__.py` | **lost in the merge** - ported here: `kindi turbo`, `serve --turbo/--explain`, the `turbo` config key and `turbo.apply("serve")` in `cmd_serve` |
| `_sm_major`, `_bonsai25_mtp` | `config.py` | **lost in the merge** - ported: the 2.5 27B MTP default (head in the pack, sm_80+, no `KINDI_SPEC` set) |
| `anthropic_count` | `server.py` | present as the fork's `messages_count_tokens` (route wired, keep-both resolution) |
| `_Admission`, `_a_auth`, `_a_body`, `_a_chat`, `_a_err`, `_invalid`, `_http_error` | `server.py` | superseded: `Gate`/`RateLimiter`/`_read_json_body` enforce the same caps inline (429 `server_busy` + `Retry-After`, 413); `kindi/admission.py` is kept as the upstream reference and now says so |
| `_loop`, `_take` | `vram.py` | superseded: the fork's planner and sampler kept their own design (keep-ours in the conflict table above) |

Ported from `c1735a4` (the only commit after `v0.8.0`, README only): the manual link names the 0.8.0 PDF, and
the banner alt text lists Qwen3.8-Flash-Next and Inkling 2 Mini.

Nothing here touched a device: both ports are CPU-verified (tests, `kindi turbo`, `serve --help`), so the 2.5
27B MTP default and the turbo settings still need one GPU smoke run before anyone calls them faster.
