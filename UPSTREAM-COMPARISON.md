# Kindi fork vs upstream 1.0.0, and support for Qwen 4.0 35B A3B · Bonsai 2.5 27B · Inkling · Dory on the Intel Arc A770

**Report snapshot 2026-12-10.** Git arithmetic, live PR state, the claims gate and the dated Arc A770 evidence. This is not a support claim for any model.

- **Snapshot base:** `888ec16` on `main` (2026-12-10): **1 behind / 1,429 ahead** of `v1.0.0`. **v1.0.0 is now merged into `main` (merge commit `7de4a86`)**; the gap below is the pre-merge measurement at `888ec16`, not the current state.
  The two newest evidence pages and their claims are committed, and the merged tree has a new
  A770 run at `docs/benchmarks/2026-12-10-i7-8086k-arc-a770-1.0.0/` (**91 claims / 1,036 numbers**).
- **Code/evidence tip:** `888ec16`; the staged docs add the 4,096-token attention page and the
  two-model page, so the working tree has **90 claims / 1,025 numbers** against **88 / 990** at
  the commit.
- **Streaming backend:** REQ-0019 T4.6's llama.cpp streaming backend half
  (`kindi/backends/llamacpp.py`, its tests, and the related docs plus the 2026-11-25 probe) is in
  `c45fafc`; it is not in any PR, and its live gate is still open.
- **Official baseline:** `v1.0.0` = `6167884` (annotated tag `c90422b`, tag date 2026-12-10;
  release commit dated 2026-12-08); `upstream/main` and `origin/main` are the same commit
  (remote refs checked 2026-12-10).
- **New official Arc path:** 1.0.0 adds `kindi/arc/` (48 files) for **B-series (Battlemage)**
  cards and **refuses Alchemist (A-series) cards such as the A770** (`kindi/arc/ze.py`). The
  fork's Alchemist OpenCL path is still the only A770 engine here, and it is not in 1.0.0.
- **Official merge:** `860d55b` merged 0.9.6; **1.0.0 is merged** (merge commit `7de4a86`);
  the fork was one release commit behind before it.
- **Plan / PR ledger:** [`UPSTREAM-CONTRIBUTION-PLAN.md`](UPSTREAM-CONTRIBUTION-PLAN.md),
  refreshed 2026-12-10 against 1.0.0; maintainer summary:
  [`docs/development/UPSTREAM-PR-OVERVIEW-20261207.md`](docs/development/UPSTREAM-PR-OVERVIEW-20261207.md).
- **Latest Arc work (2026-12-10):** the 4,096-token attention cap takes the 2B 4K prefill
  **3,189.34 -> 77.88 s (40.95x)** and the 27B post-2,048 bucket **1,277.5 -> 77.6 ms/token
  (16.45x)** at 2,100 tokens. The 27B runs at **17.69 tok/s** short-context; the native Qwen4
  C host runs at **4.53 tok/s**. The 27B token-axis prefill/restore gate passed (2 passed at
  context 2048; 3 passed at context 512).
- **PR state (2026-12-10):** **15 open**, **25 closed**, **0 merged** by GitHub. #87 and #53
  conflict with `v1.0.0`; #108, #98, #99 and #55 merge cleanly. No new PR is needed.

## Arc support report

Official 1.0.0 has an Arc path, but only for Battlemage (B-series): `kindi/arc/` refuses Alchemist
(DG2) cards such as the A770. The fork has three meaningful **A770** model milestones. None has a
support claim. The only model with M3/M4 gates passed is the smaller Bonsai 2 2B; that still does
not equal a support claim, and it is not one of the three 27B-and-up milestones below.

| milestone | what works today | evidence | one blocker |
|---|---|---|---|
| **1. Bonsai 2.5 27B** | 4-trit resident **17.69 tok/s** (3 runs, 2K); 4,096-token prefill **319.34 s**; post-2,048 bucket **1,277.5 -> 77.6 ms** (16.45x); 5-trit recorded 20.08 and server 18.01 | [two-model page](docs/benchmarks/2026-12-10-i7-8086k-arc-a770-two-model-perf/README.md), [27B norm/delta](docs/benchmarks/2026-12-09-i7-8086k-arc-a770-27b-norm-delta/README.md), [5-trit server](docs/benchmarks/2026-12-08-i7-8086k-arc-a770-5trit-server/README.md) | served decode is still below the **30 tok/s usable floor**; best tracked server median is 18.01 (recorded) |
| **2. Qwen4-35B-A3B** | native C host **4.53 tok/s** decode (3.90 end-to-end); earlier Torch reference 1.21; external llama.cpp Vulkan **49.34 tok/s** on IQ1_S (recorded 50.34) | [two-model page](docs/benchmarks/2026-12-10-i7-8086k-arc-a770-two-model-perf/README.md), [native reference](docs/benchmarks/2026-12-10-i7-8086k-arc-a770-qwen4-native/README.md), [IQ1_S Vulkan](docs/benchmarks/2026-12-09-i7-8086k-arc-a770-qwen4-iq1-vulkan/README.md) | the native path leaves dense, attention, shared-expert and PLE work on the host; there is no Kindi pack or server route |
| **3. Dory1.0-4B** | Q5_K/Q6_K device reference: 270 tensors, 2.0 s vs 61.6 s host at k=1; 4.6 s vs 163.1 s at k=4; 3/4 k=1 goldens exact (p2 misses at token 4) | [Dory Q6_K](docs/benchmarks/2026-11-30-i7-8086k-arc-a770-dory-q6/README.md), [Dory contract](docs/DORY.md) | p2 is still rank 2 at token 4, 0.1082 nats behind, so the forward pass is not exact; there is no Dory engine or converter |
| **Inkling 2 Mini** (boundary, not a milestone) | no **A770** Arc path; the CPU engine is the only path here (1.0.0 runs it on B-series) | [Arc readiness](docs/INTEL-ARC.md), [`intel_support.py`](kindi/intel_support.py) | `inkling2_gpu.cu` is CUDA/NVRTC-only; there are no Alchemist OpenCL kernels |

### 1. Bonsai 2.5 27B

The 27B pack is the most complete Arc path. `KINDI_DEVICE=intel` builds `ArcEngine`, the resident
server loop uses a host K/V mirror, and the 5-trit pack is measured beside the 4-trit control. The
latest correctness run on 2026-12-10 passed the token-axis prefill and checkpoint-restore gate at
context 2048, then passed saved-opening, branch and parked-resume restore at context 512. The
blocker is speed, not token equality: the best tracked served median is 18.01 tok/s over six
8-token requests (range 17.88-18.10), below the 30 tok/s usable floor and far below the 150 tok/s
target. Do not call this a supported model yet.

### 2. Qwen4-35B-A3B

The native path is a **reference**, not a server: 40 main layers, routed Q4_K/IQ4_XS/Q5_K expert
matvecs on the A770, a 10 GiB expert hot set, and dense/attention/shared/PLE work on the host. It is
warm at **1.21 tok/s** in the 2026-12-10 five-run median (0.824 s/token; range 1.20-1.31) and has no Kindi pack, prompt cache or OpenAI route. The fast result is
external llama.cpp Vulkan: **50.34 ± 0.12 tok/s** on IQ1_S at 64 tokens and **49.71 tok/s** warm
served; IQ4_NL is 25-26 tok/s. That is not a Kindi backend. The blocker is the host-side dense/PLE
work plus the 17.0 GiB expert set and 10.7 GiB PLE table; the native path cannot become a server
until that placement changes.

### 3. Dory1.0-4B

The Arc path is the Q5_K/Q6_K **reference**, not a Kindi Dory engine. It keeps 270 tensors (2,176.5
MiB) on the card, leaves Q6_K attention-V and the nGPT arithmetic on the host, and runs the five-id
prompt in **2.0 s at k=1** and **4.6 s at k=4** against 61.6/163.1 s on the host, with the same
first token and top-5. The k=1 golden gate is **3/4**: p1, p3 and p4 are 32/32, while p2 misses at
token 4 (`11525 ' village'` vs `8256 ' town'`, rank 2, 0.1082 nats behind). The forward pass is
still not exact. The blocker is that p2 row (then the missing converter and engine); #99 stays
draft until it reaches 4/4.

### Inkling: no Arc path

Inkling 2 Mini is **not** an Arc milestone. `kindi intel-support` reports `none`; `inkling2_gpu.cu`
is CUDA/NVRTC-only, and only the CPU engine runs it. The blocker is direct: there are no OpenCL
kernels to call. Do not put Inkling in the Arc support table or the installer's Arc offers.

## 0. Current state on official 1.0.0

`v1.0.0` is one release commit past `v0.9.6`, and this tree is **1 behind / 1,429 ahead** at
`888ec16`. The release commit is **1 commit / 147 files (+46,117/−1,617)** over 0.9.6; the fork
diff is **1,853 files (+415,065/−50,876)**. This page is git arithmetic plus the claims gate,
not a fresh engine A/B; the comparison edits are docs-only.

| metric | this fork at `888ec16` | official `v1.0.0` |
|---|---:|---:|
| commits behind the tag | **1** | — |
| commits ahead of the tag | **1,429** | — |
| changed files vs the tag | **1,853 (+415,065/−50,876)** | — |
| tracked files | **1,907** | **371** |
| test modules under `tests/` | **217 test modules** (209 top-level + 4 under `tests/api` + 4 under `tests/backends`) | **0** (three DSV4.1 data files) |
| benchmark evidence READMEs | **88** | none |
| numbered requirements | **35** | 0 |
| CI jobs | **10** in `.github/workflows/ci.yml` | 0 (no `.github/` tree) |
| manual GPU jobs | **5** (`gpu-smoke.yml` 4, `blackwell-fp8.yml` 1) | 0 |
| claims registry | **88 gates / 990 numbers** at `888ec16`; **90 / 1,025** with the staged pages and this claim update | none |

The tree still carries the same three 0.9.0-era folded paths and one rename:
`kindi/anthropic.py` and `kindi/apierr.py` are served by `kindi/api/anthropic.py` and
`kindi/api/errors.py`, `kindi/reference-bonsai25-27b.json` lives in the pack sidecar, and the
root-level Inkling script is `tools/verify_inkling2.py`. `tests/test_bonsai25_mtp.py` pins the
sidecar choice; the rename is `R098`. 1.0.0 deletes no 0.9.6 path, so nothing new was dropped by
the release; the 48 new `kindi/arc/` files and the 1.0.0 edits arrive with the merge.

The untracked scratch plans, external audit reports and a generated preview in the working tree
are not in this table's git counts.

### 0.1 Official 1.0.0 adds / this fork keeps

1.0.0 adds an Arc path, but for **Battlemage only**: `kindi/arc/` needs Xe2 2-D block I/O and
refuses Alchemist (DG2) cards such as the A770. "This fork keeps" means the A770 implementation
and evidence are authoritative here, not that upstream has no similar feature.

| area | official 1.0.0 adds | this fork keeps |
|---|---|---|
| Models | Qwen4-35B-A3B higher-precision experts (token-exact second read); Arc **B70** runs Qwen4, Qwen3.6-35B-A3B, Ornith-1.5, Qwen3.8-27B and Inkling 2 Mini (B580/B570/B60 builds are untested); AMD RDNA4; RK3588 NPU | A770 server/resident path; Dory 1.0-4B; Qwen4 A770 routed-expert reference and native C host at **4.53 tok/s** |
| Arc A770 | **no A770 path**: Xe2 Battlemage kernels only, Alchemist refused (`kindi/arc/ze.py`) | OpenCL decode/server, resident loop, 4-trit pack, 4,096-token attention cap |
| CPU | same AVX engine; no no-AVX tier | batched AVX engine with `KINDI_KV=q8_0`; the no-AVX tier is deliberately not merged |
| Tool/server fixes | Qwen-family prompt word split; install fixes; Kindi Monitor 1.0; `/health` GPU fields | stricter request/cache/session/server hardening; llama.cpp streaming proxy |
| Verification | no pytest modules, CI tree or claims registry | **217** test modules, 10 CPU CI jobs, 88/990 claims, 69 coverage floors |

### 0.2 Arc A770 measured speed

Official 1.0.0 supports B-series Arc cards only and refuses Alchemist, so it has no A770 row to
compare. These are the fork's measured A770 rows; every row names its dated evidence page.

| workload on Arc A770 | measured | evidence |
|---|---:|---|
| Bonsai 2B 4,096-token prefill | **3,189.34 -> 77.88 s (40.95x)**, ctx 8,192, first step 2.01 -> 0.030 s | `2026-12-10-i7-8086k-arc-a770-4k-attention-wg/` |
| Bonsai 2B post-2,048 bucket | **467.0 -> 19.0 ms/token** (2,100-token A/B, logits bit-identical) | same page |
| Bonsai 2B resident decode | 34.121 ms/token = **29.3 tok/s** | `2026-12-05-i7-8086k-arc-a770-resident/` |
| Bonsai 2.5 27B, 4-trit resident (2K) | **17.69 tok/s** median of three runs (56.5 ms/token) | `2026-12-10-i7-8086k-arc-a770-two-model-perf/` |
| Bonsai 2.5 27B, 4,096-token prefill | **319.34 s**; post-2,048 bucket **89.15 ms/token** | same page |
| Bonsai 2.5 27B, 2,100 tokens, cap A/B | **1,277.5 -> 77.6 ms/token (16.45x)**; prefill 200.25 -> 139.53 s | same page |
| Bonsai 2.5 27B, 5-trit resident (recorded) | 49.69 ms/token = **20.08 tok/s**; server median **18.01** | `2026-12-09-i7-8086k-arc-a770-27b-norm-delta/`, `...-5trit-server/` |
| Qwen4 native C host | **4.53 tok/s** decode median of three; 3.90 end-to-end; earlier Torch reference 1.21 | `2026-12-10-i7-8086k-arc-a770-two-model-perf/`, `...-qwen4-native/` |
| Qwen4-35B-A3B IQ1_S, external Vulkan | **49.34 tok/s** at 64 tokens (recorded 50.34); warm served best 49.71 | `2026-12-10-i7-8086k-arc-a770-two-model-perf/`, `2026-12-09-...-iq1-vulkan/` |
| Qwen4-35B-A3B IQ4_NL, external Vulkan | 25.43/26.18 recorded; **8.36-9.82 on 2026-12-10** (cause not isolated) | `2026-12-08-...-qwen4-vulkan/`, `...-two-model-perf/` |

The 5-trit pack is no longer on this host; its rows are recorded controls. The external Vulkan
rows run llama.cpp, not Kindi's engine, and are not Kindi backend claims. No row is a 30 tok/s
served target claim.

### 0.3 What moved since the last snapshot

Six commits landed after the previous snapshot base `c9e2886`: the Qwen4 native five-run
benchmark (`85707ee`), shared host GDN/attention math and harness reuse (`9c447c2`), the Qwen4 C
host with batched expert reads and the card head (`9c50cd7`), the 2,048-context IQ1_S record
(`def7a86`) and its cells fix (`7582f40`), and the handoff tip (`888ec16`). The working tree adds
two staged evidence rounds: the 4,096-token attention cap (2B **40.95x**, 27B **16.45x** on the
post-2,048 bucket) and the two-model measurement (27B **17.69 tok/s**, Qwen4 native **4.53
tok/s**), with claims **90 / 1,025**.

REQ-0019 T4.6's llama.cpp proxy in `c45fafc` still streams `llama-server` SSE and probes
`/props`/timings instead of one unary call. The live `llama-server` gate is still open, so this is
not a serving claim, and the work is in no PR. No 1.0.0 commit is in this tree yet.

### 0.4 Pull request state (live 2026-12-10)

Live GitHub API: **15 open, 25 closed, 0 merged**. GitHub records no `merged_at` for any of our 40
PRs. The 25 closed PRs were closed as shipped or replaced; do not call them merged. The full ledger
and branch rules are in [`UPSTREAM-CONTRIBUTION-PLAN.md`](UPSTREAM-CONTRIBUTION-PLAN.md).

| state | PRs | 1.0.0 merge | action |
|---|---|---|---|
| **Rebuild** | #87 `arc-a770-0.7.2` | **conflicts** in `kindi/cards.py`, `kindi/cpu.py`, `kindi/__main__.py` and the generated config reference (head `789ce77`) | Rebase onto `v1.0.0` after the fork merges it; add the 4K and two-model evidence; keep draft. |
| **Update** | #108 `pr/qwen4-vulkan` | clean (head `4010960`, 12 files) | Add the IQ1_S and 2026-12-10 evidence; no Kindi runtime. |
| **Regenerate** | #53 `pr/07-intel-probe` | only the generated config reference conflicts (head `e3994be`, 5 files) | Regenerate that file; the code is clean and the PR is ready otherwise. |
| **No action** | #98 `dory-intake-090`, #99 `dory-reference-090`, #55 `pr/09-adaptive-draft` | clean | #99 stays draft at 3/4; #55 waits for a per-card cost; #98 is ready. |
| **Hold** | #66–#71, #77–#79 | dirty, 3–7 conflicts | No rebase; wait for the maintainer's order. |
| **Merged** | **none** | — | No PR branch is justified for deletion by merge status. |
| **Closed, not merged** | #47–#52, #54, #56–#65, #72–#76, #85, #96–#97 | — | Shipped/replaced; do not reopen or edit. |

**Local branches:** `git branch --merged HEAD` contains `feat/arc-5trit` and the merge/review
branches, but **no `pr/*` branch**. `feat/arc-5trit` can be removed if it is no longer useful; the
closed-PR branches cannot be removed on the PR state alone. #74's local `pr/22-sessions-cli` is not
an ancestor of `main`; keep it until its local commits are compared. #76 has no local branch;
only `myfork/pr/30-tc-hp` exists.

Deferred candidates (GBNF hint, host sampler, TTFT) remain in the plan and are not proposed now.

### 0.5 Verification and limits

- Claims gate: **88 gates / 990 numbers** at `888ec16`; **90 / 1,025** with the two staged pages
  (`python tools/check_claims.py`), including the Qwen4 Vulkan, 27B norm/delta and 4K evidence.
- Focused docs/claims/handoff checks: **32 passed** on the staging tree (2026-12-10).
- 5-trit parked-resume hardware gate: **1 passed in 914.93 s** on the A770; re-run on
  2026-12-09 on `0a895a3` plus three uncommitted refactors (no kernel or math change) in
  **587.03 s**. The 2026-12-08 wrong-layout control failed in **14.53 s** with
  `pack layout is 4, expected '5'`.
- Live PR check (2026-12-10): **15 open / 25 closed / 0 merged**. Merge-tree against `v1.0.0`:
  #87 and #53 conflict; #108, #98, #99 and #55 are clean.
- Fresh 27B Arc gate (2026-12-10): prefill + checkpoint restore **2 passed / 1 skipped / 4 deselected
  in 201.22 s** at context 2048; saved-opening, branch and parked-resume restore **3 passed / 4
  deselected in 225.18 s** at context 512. The 5-trit prefill case then ran separately and passed
  in **22.37 s** (token 30, max |dlogit| 3.12e-4). One CuPy CUDA warning; no failures in the 4-trit
  gate.
- Full CPU gate: **2,943 passed / 70 skipped / 0 failed in 565.51 s** (2026-12-09 record), not
  re-run at `888ec16`; the six commits since are docs, Qwen4 evidence and host-math refactors.
- Coverage: **45.29%** line+branch on that run, with **69** per-module floors green.
- Quality ratchet: **177 Ruff / 53 mypy / 796 Pyright / 243 Pylint** against baselines of
  189 / 53 / 829 / 245; `tools/check_python_quality.py` exits 0.
- No fresh model-quality or CUDA run was made. 1.0.0's B-series Arc path was not run on this A770
  (it refuses Alchemist); its B70 rows are upstream evidence.

## Historical: 0.9.0 snapshot (2026-12-03 and 2026-12-05)

The next five sections are the retained 0.9.0 comparison, kept because their counts,
measurements and merge history are registered claims. They are not the live gap; §0 is.

Official Kindi **0.9.0** is the annotated tag `v0.9.0` (tag object `5c14d41`), peeled to commit
**`c71b77a`**, which was upstream `main` at that release, released 2026-12-01. The fork is **0 commits behind**
it in both snapshots below.

| snapshot | commit | comparison | changed files | tracked files | tests |
|---|---|---|---|---|---|
| **Requested v0.9.0 comparison** | **`25ebcd7`** (2026-12-03; 19 commits after merge `282a7f1`) | **0 commits behind / 1,271 commits ahead** | **1,441 changed files (+233,486/−4,797)** | **1,594 tracked files** against 294 tracked files | **177 test modules under `tests/`** against 0 |
| **Later snapshot** | **`6674c4a`** (2026-12-05) | **0 commits behind / 1,301 commits ahead** | **1,471 changed files (+239,776/−4,834)** | **1,624 tracked files** against 294 tracked files | **184 test modules under `tests/`** against 0 |

The requested snapshot has **66 benchmark evidence READMEs**; the later snapshot has **68 benchmark
evidence READMEs** (plus one upstream stock-parity `RESULTS.md` page). Both have **31 numbered
requirements**. Its registry had **78 claim gates / 841 re-derived numbers** against 0.
Official 0.9.0 has **0 test modules under `tests/`**, no `.github/` tree and no claims registry; its
three `tests/` files are DSV4.1 data fixtures, and it ships one root-level `test_inkling2_engine.py`
verification script, renamed here to `tools/verify_inkling2.py`. Thirty commits have landed since
the requested snapshot, adding the server-hardening round, the Dory PR records and the stable-prefix
gate. The release itself is **13 commits** and **118 files (+57,313/−540)** on top of `v0.8.1`.

**What 0.9.0 adds.** New model engines for Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B, the experimental
Qwen3.8-27B dense model, LoRA adapters, MiniCPM5-2B and LFM3-1.7B; Inkling 2 Mini host-memory
sessions; the OpenAI Responses API, structured output and HTTP chat sessions; tensor cores by
default on Bonsai 4B/9B; expert batching on the A3B, Ornith and Flash-Next paths; `kindi plan`;
the verify cache; and the split CUDA container with PyTorch/NVRTC for the new models. All of that
is merged. See §2 for the release groups and what this host has actually run.

**What the fork keeps.** The merge is `282a7f1`, not a cherry-pick, and overlapping files resolve
to the fork. The fork-only surface is the Intel Arc/OpenCL path, Dory, the batched CPU engine with
q8_0 K/V, the tandem/placement toolchain, the additional server-hardening layer, and the
verification system that pins them: tests, claims, hardware evidence, requirements and CI. §3
names the implementations and evidence; §5 records the deliberate upstream gaps.

**Every 0.9.0 release path is accounted for:** three are deleted or folded and one is renamed.
`kindi/anthropic.py` and `kindi/apierr.py` were older duplicate modules; the served copies are the
tested `kindi/api/anthropic.py` and `kindi/api/errors.py`. The standalone
`kindi/reference-bonsai25-27b.json` now lives in the pack's `mtp_blk64.npz` sidecar, and
`tests/test_bonsai25_mtp.py` asserts the standalone file stays absent. The rename is the root-level
Inkling script above.

## Historical: 1. How the 0.9.0 delta is measured

This is git arithmetic plus the tracked evidence pages, not a re-run of the 0.9 engines. The two
snapshots are deliberately separate: `25ebcd7` is the requested 1,271-ahead snapshot, 19 commits
after the `282a7f1` merge, and `6674c4a` is a later historical snapshot.

```sh
git rev-parse 'v0.9.0^{}'                           # c71b77a: the release commit
git rev-list --count 25ebcd7..c71b77a               # 0 commits behind at the requested snapshot
git rev-list --count c71b77a..25ebcd7               # 1,271 commits ahead at the requested snapshot
git diff --shortstat c71b77a 25ebcd7                # 1,441 files, +233,486, -4,797
git ls-tree -r --name-only 25ebcd7 | wc -l          # 1,594 tracked files
git ls-tree -r --name-only c71b77a | wc -l          # 294 upstream files
git ls-tree -r --name-only 25ebcd7 -- tests | grep '/test_.*\.py$' | wc -l   # 177 test modules

git rev-list --count 6674c4a..c71b77a               # 0 commits behind at the later snapshot
git rev-list --count c71b77a..6674c4a               # 1,301 commits ahead at the later snapshot
git diff --shortstat c71b77a 6674c4a                # 1,471 files, +239,776, -4,834
git ls-tree -r --name-only 6674c4a | wc -l          # 1,624 tracked files
git ls-tree -r --name-only 6674c4a -- tests | grep '/test_.*\.py$' | wc -l   # 184 test modules
git diff --diff-filter=D --name-only c71b77a 6674c4a # the three folded paths named above
git diff -M --name-status c71b77a 6674c4a | grep '^R' # one rename: the Inkling script
git rev-list --count 25ebcd7..6674c4a               # 30 commits since that snapshot
git rev-list --count v0.8.1..v0.9.0                 # 13 release commits
git diff --shortstat v0.8.1 v0.9.0                  # 118 files, +57,313, -540
```

The release commit is `c71b77a` ("Kindi 0.9.0"), a single squashed release commit on top of
`7a74d7d`; the fork merge is `282a7f1` ("Merge upstream v0.9.0, keeping the fork's engine work").
The 0.9.0 changelog names the model, speed, server, usability and fix groups summarized below. No
0.9.0 engine or pack was run for this page on this host; the measurements quoted in the fork rows
are the dated evidence pages they name, not a fresh A/B against 0.9.0.

## Historical: 2. What official 0.9.0 adds

| release group | what 0.9.0 adds | status in this tree |
|---|---|---|
| **New models** | Qwen3.6-35B-A3B on one card with CPU experts and on the CPU alone; Ornith-1.5-35B-A3B on the same engine; experimental Qwen3.8-27B dense from the lmstudio-community Q4_K_M file; LoRA adapters with `--lora name=FILE[:scale]`, an `adapter` request field and the `MODEL+NAME` alias; experimental MiniCPM5-2B and LFM3-1.7B; Inkling 2 Mini host-memory conversation parking, off by default. | Merged. The model code and reference files are present. The upstream token gates (191/194 for A3B and Ornith, 204/206 for Qwen3.8-27B) are upstream evidence; no pack was run on this host. |
| **Speed** | Qwen3.6-35B-A3B at 65.3 tok/s on an RTX 3060 with CPU experts and 12.64 tok/s on a six-thread i5-8400; Ornith at 61.2 tok/s plain and 74.4 with its MTP block; Bonsai 4B/9B tensor cores by default on supported cards (301/207 tok/s on an RTX 3080); Flash-Next one-batch expert prompt reads up to 8K; Inkling DSpark drafting and CUDA graphs on one card. | Merged. None of these speed rows was reproduced here; the fork's own CPU, Arc, Dory and MTP measurements are separate. |
| **Server and API** | `/v1/responses` for the OpenAI Responses API; `response_format` with `json_schema` and `json_object` plus Kindi's JSON grammar; HTTP chat sessions at `/sessions` and `kindi chat --resume`; `kindi caps` and `kindi io`; BF16/FP8 codecs; the generated `docs/CONFIGURATION-REFERENCE.md`. | Merged on top of the fork's existing server. The fork keeps its stricter finite/depth, request-cap, header, relay and cache-recovery layer described in §3. |
| **Usability** | A CUDA image with a second Python/PyTorch/NVRTC for the new models, alongside the CUDA 10.2 path; `kindi plan FILE` for header-only family, kernel and fit reports; fail-fast `kindi convert`; a per-sha256 verify cache; CPU support without AVX/AVX2/F16C; `memfit`; more CARDS rows, per-model RAM fit, Podman and a tutorial; Windows and bench polish. | Merged, except upstream's no-AVX CPU tier: the fork's CPU engine requires AVX and supports AVX/AVX2 tiers down to AVX-only; non-AVX CPUs are rejected. The split container and new-model runtimes were not built or run here. |
| **Fixes** | Correct Q6_K CPU expert down projections; non-blocking prompt-cache cleanup; sampler on the card that owns its buffers; Flash-Next near-tie self-check; drafter window cache after long prompts; thread-independent CPU logits; MTP off by default on Turing; newest supported NVRTC selection; expert-copy fit on ~128 GB hosts; Inkling attention/expert repack; long A3B/Ornith/Flash-Next chats; Anthropic thinking default; Windows tray/setup fixes. | Merged. These are upstream release notes; this host did not run the 0.9 fix matrix. |

The release note is in the upstream `CHANGELOG.md` `0.9.0` section. The fork's merge commit contains
the same tree content; where a path overlapped, the fork's implementation and tests win.

## Historical: 3. What this fork keeps that official 0.9.0 lacks

Every row names the implementation and the evidence that keeps it honest. "Absent upstream" means
the path does not exist at `v0.9.0`, not merely that it is unwired.

| fork capability | what it is | evidence / status |
|---|---|---|
| **Intel Arc / OpenCL path** | `kindi/intel_engine.py` gives `KINDI_DEVICE=intel` a dense-pack decode path through the same `Runner`/`Openings`/`Turns` contract as CPU/CUDA; `intel_step.py` and the Q5_K/Q6_K kernels are the kernel layer. Official 0.9.0 has no `kindi/intel*` path. | The 27B Arc page records 240.569 ms/step with `kv.device_bytes: 0`; `tests/test_intel_engine.py` is the fake-device test, and `tests/test_intel_server.py` is the hardware/pack-gated live server test (skipped without an Arc card). |
| **Arc readiness and support reporting** | `kindi intel-support` reports each family's actual Arc path and fit from metadata: Bonsai 2.5 27B server, smaller Bonsai packs probe, Dory reference, and Inkling none with the CUDA/NVRTC-only reason. `kindi cards` and `kindi models` list the A770; Arc is kept out of the CUDA `fits` arithmetic. | `tests/test_intel_support.py`; the 2026-12-04 readiness round recorded the 27B server check and the two live server tests. This is support reporting, not a new model speed claim. |
| **Dory 1.0 4B intake and reference kernels** | `kindi/dory.py` recognizes the architecture and plans its virtual layer order; `tools/dory_reference.py` is the K-quant reference; `intel_q5k.py`/`intel_q6k.py` provide the Arc Q5_K/Q6_K GEMV path. Official 0.9.0 has no `kindi/dory.py` and no Dory tool. Metadata intake is PR **#98**; the diagnostic reference is draft PR **#99**, which is NumPy-only and excludes the fork's Arc device path. | The fork's Arc run reaches **3/4 at k=1 and 3/4 at k=2**; #99's NumPy-only host path is **15/32 on p4**, so the **4/4 gate is open**. The Arc Q5_K/Q6_K path is **30.8x/35.5x** faster at the same first token/top-5. `tests/test_dory_reference.py` and `tests/test_intel_q5k.py`/`test_intel_q6k.py` pin the harness and kernels. |
| **Fork CPU engine** | The batched CPU engine (`kindi/cpu.py`, `kindi/kcpu.c`) keeps `KINDI_KV=q8_0` (int8 values plus one fp16 scale per 32), per-layer and batched decode. The fork deliberately does not merge upstream's SSE2 CPU tier: its engine requires AVX, supports AVX-only as the lowest tier, and rejects non-AVX CPUs. | q8_0 is the same greedy tokens as f16 on the 2B and 27B; the 27B cache is **34,816 B/token** instead of 65,536. Evidence `docs/benchmarks/2026-11-30-i7-8086k-27b-cpu-q8-kv/`; tests `test_cpu_kv.py`, `test_cpu_batch*.py`, `test_cpu_avx_fallback.py`. |
| **Dense tandem and parked K/V** | `kindi/tandem.py` places a dense CPU head against the GPU plan owner; parked prefix blocks are shared/reference-counted. Official 0.9.0 has no `tandem.py`. | The historical 27B 24K peak is **7,721 → 6,091 MiB**, holding 49,152 tokens where the unsplit path reduces to 30,976. A second card or a fresh 0.9 A/B is still required for a current speed claim. |
| **Placement/quality toolchain** | `kindi/plan.py`, `kindi/autotune.py`, `kindi/kld.py`, `kindi/calib.py`, `kindi/grammar_prewarm.py` and the backend registry (`kindi/backends/`) are retained. Official 0.9.0 has its own `kindi plan` command but no `kindi/plan.py`; the fork keeps its placement/tandem integration. `kindi/caps.py`, `cards.py` and `route.py` are shared names but the fork keeps its implementations. | Plan/tandem/autotune/backend tests are CPU-only: `test_plan.py`, `test_tandem.py`, `test_autotune.py`, `test_alternatives.py`, `tests/backends/`. The dtype/grammar prewarm tests pin the process-shared mask path. |
| **Server hardening** | On top of the merged 0.9 routes: finite-only JSON with a 128-level depth cap; 100,000-character grammar/schema cap; 1,000,000-character rendered-prompt cap across chat/tokenize/Messages/count; nosniff/DENY/no-referrer/CSP response headers; shared relay pump with worker-future retrieval and exactly-once gate release; bounded `KINDI_KEEPALIVE_S`; atomic cache directory swaps with `.old` recovery; race-safe session stats/prune. | Pinned by `test_kindi_check_contract.py`, `test_relay_slot.py`, `test_cache_atomic.py`, `test_turn_durability.py`, `test_server.py`, `test_jsongrammar.py`, `test_env_seconds.py`, `test_plain_kv.py`, `test_server_sessions.py`. The focused server/relay/cache/JSON/session gate is green; `test_server_sessions.py` pins the session races separately. |
| **Speculation/MTP work** | The fork keeps its 27B q40 MTP measurements, DSpine plumbing, Flash-Next adapter, adaptive draft policy and lookup draft path. Official 0.9.0 has its own MTP/FlashNext work; this row is about the fork's measured layers and exactness records, not a claim that upstream has none. | `docs/MTP.md`, `test_draft_policy.py`, `test_lookup.py`, `test_bonsai25_mtp.py`, `test_spec_env.py`; MTP k=1 is measured at 3/45 and no speed claim is made. |

The fork's release identity is `0.9.6-fork`. That is a fork release, not an official 0.9.0 artifact:
the release page and container tags are not published, and `README.md` says the installer URLs
return 404 until the release owner uploads them.

## Historical: 4. Where this fork adds verification

This is the largest difference. Official 0.9.0 ships no pytest modules under `tests/` and no CI
workflow (it does ship one root-level Inkling verification script). This tree ships a verification
system around the same code; the counts below describe the `6674c4a` snapshot:

| verification layer | this fork | official 0.9.0 |
|---|---|---|
| Python test modules | **184 test modules under `tests/`** | **0 test modules under `tests/`** (three DSV4.1 data files only; one root-level Inkling script, renamed here) |
| CI jobs | **9** in `.github/workflows/ci.yml` | no `.github/` tree |
| Claims registry | **78 gates / 841 re-derived numbers**; `tools/check_claims.py` fails on a quote that no longer reproduces | none |
| Benchmark evidence | **68** `docs/benchmarks/**/README.md` pages, with the runs and settings they name | one `RESULTS.md` page (the v0.8.0 stock-parity gate), not this evidence set |
| Requirements | **31** numbered `REQ-*.md` files tracing tests to requirements | none |
| Coverage floors | `tools/check_coverage.py` plus per-module floors in `tests/coverage_floors.json` | none |
| Quality ratchet | Ruff, mypy, Pyright and Pylint against `tools/python_quality_baseline.json`; CI refuses new findings | none |
| Secret/generated-doc gates | secret history scan, `config_reference --check`, `project_memory --check`, `support_matrix --check` | none |

The CI jobs are: CPU tests with coverage floors, minimum Python 3.10, dependency audit (report-only),
CPU engine build/smoke, Windows CPU/config boundary, installer ShellCheck, CUDA static analysis,
secret scan, and bridge smoke. The last full CPU gate recorded on the source is **2,383 passed / 57
skipped / 0 failed in 389.03 s** at `1449ba2`, with quality **182 Ruff / 53 mypy / 798 Pyright / 243
Pylint**. The commits after that add the stable-prefix gate and documentation changes; this page does
not claim a full-suite rerun at `6674c4a`.

`kindi selftest` is the end-to-end runtime gate: it proves the installed pack, tokenizer, engine and
both HTTP dialects (OpenAI chat and Anthropic `/v1/messages`) in one command, and the installer runs
it after install. Official 0.9.0 has no `kindi/selftest.py`; the implementation is
`kindi/selftest.py` with `kindi selftest` and `kindi selftest --url`.

The tests that matter most for the fork-only surfaces are:

- **Contract and boundary:** `test_kindi_check_contract.py` (all served generator backends return
  prompt ids), `test_relay_slot.py` (worker errors, submit failure, exactly-once gate release),
  `test_cache_atomic.py` (failed directory swap preserves the old checkpoint), `test_turn_durability.py`,
  `test_server.py`, `test_jsongrammar.py`, `test_env_seconds.py`, `test_plain_kv.py`.
- **API conformance:** `tests/api/` drives the OpenAI error envelope, the official OpenAI client, and
  the Responses SDK through non-streaming, streaming, function-call and error paths.
- **Property models:** `tests/property_models.py` plus `test_property_cache.py` and the grammar/sampler
  laws; the models are independent of `kindi` so a shared bug cannot make both sides agree.
- **Hardware-gated:** `test_intel_server.py`, `test_intel_step.py`, `test_intel_q5k.py`,
  `test_intel_q6k.py` and `test_dory_reference.py` pin the Arc and Dory paths; the live server tests
  skip without the card and pack.
- **Repository integrity:** `test_agents_handoff.py` keeps this handoff and the worktree table at the
  real HEAD, `test_import_layers.py` blocks the server/backend import cycle from returning,
  `test_claims.py` pins the evidence registry, and `test_no_secrets.py` covers the secret history.

Verification is not uniform. The 0.9.0 A3B/Ornith/Qwen3.8/LoRA/MiniCPM/LFM3 engines are merged, but
no pack was run on this host; the CPU and fake-engine suites cannot prove CUDA kernels. The Arc and
Dory gates are real hardware runs on the A770 where their pages say so, and are skipped otherwise.
These are the recorded evidence pages; no new GPU, pack, container or Windows run was performed
for this page.

## Historical: 5. What official 0.9.0 has that this fork does not carry

- **Three paths are folded or deleted, not silently lost.** `kindi/anthropic.py` and
  `kindi/apierr.py` were older duplicate modules; the served copies are the tested
  `kindi/api/anthropic.py` and `kindi/api/errors.py`. The 27B MTP reference JSON is in the pack
  sidecar instead of a standalone file.
- **The upstream SSE2 CPU tier is deliberately absent.** It conflicts with the fork's batched CPU
  engine; AVX is required here, AVX-only is the lowest supported tier, and CPUs without AVX are
  rejected rather than silently falling back.
- **The 0.8-era implementation choices remain:** the fork's injectable VRAM monitor instead of
  upstream's PCI-bus `Monitor`, the fork's `tc_turing.py` plus the upstream adapter behind an opt-in,
  and the fork's `tp.py` edits. These are deliberate, documented divergences, not missing engine
  paths.
- **Release artifacts are not published.** The fork version is `0.9.6-fork`; official 0.9.0's release
  page, images and installer hashes are upstream's, and the fork's installer URLs are not live yet.
- **Official 0.9.0's model gates are not reproduced here.** The merged engines are present; the
  official verify numbers for A3B, Ornith, Qwen3.8-27B, MiniCPM5 and LFM3 remain upstream evidence
  until this host has the packs and cards to run them.

## 6. Historical baselines

The historical 0.9.0 comparison is §Historical 1-§Historical 5. The rest of this page is the retained
0.8.x-and-earlier evidence archive, kept because its counts and measurements are registered claims and
because it records the merge history. For the record, the 0.7.1 read was **1,095 files (+160,189/−2,269)**, and the 0.8.0
release itself was **78 files (+7,662/−397)**.

### The 0.8.1 baseline (requested; historical)

Official Kindi **0.8.1** is the annotated tag `v0.8.1` (commit `888ef75`, tagged 2026-11-28).
Against this tree at **`ab4a336`**, it is **0 commits behind** and **1,306 commits ahead**, with
**1,510 changed files (+294,408/−3,999)**, **1,617 tracked files against 251**, **183 test modules
under `tests/` against 0**, **68 benchmark evidence READMEs** and **31 numbered requirements**. The
0.8.1 release itself is **2 commits** and **10 files** (+40/−36) over 0.8.0: the version bump, two
README edits and the starlette-0.19 middleware constructor fix.

The commands reproduce the section:

```sh
git rev-list --count ab4a336..v0.8.1                 # 0 commits behind
git rev-list --count v0.8.1..ab4a336                 # 1,306 commits ahead
git diff --shortstat v0.8.1 ab4a336                  # 1,510 changed files, +294,408, -3,999
git ls-tree -r --name-only ab4a336 | wc -l           # 1,617 tracked files
git ls-tree -r --name-only v0.8.1 | wc -l            # 251 tracked files
git ls-tree -r --name-only ab4a336 -- tests | grep '/test_.*\.py$' | wc -l      # 183 test modules
git ls-tree -r --name-only v0.8.1 -- tests | grep '/test_.*\.py$' | wc -l       # 0
git rev-list --count v0.8.0..v0.8.1                 # 2 release commits
git diff --shortstat v0.8.0 v0.8.1                   # 10 files, +40, -36
```

This is a historical baseline, not the live gap: the current 1.0.0 comparison is §0; the sections above
record the historical 0.9.0 snapshot. The four 0.8.1-targeted PR updates are prepared in
[`docs/development/UPSTREAM-PR-UPDATES-20261204.md`](docs/development/UPSTREAM-PR-UPDATES-20261204.md).

## Historical: 0a. The 0.8.0 merge (2026-11-28)

| question | answer |
|---|---|
| **What was merged** | `v0.8.0` (`88d6b61`) into `merge/upstream-0.7.0` @ `7f7aa36`, branch `merge/upstream-0.8.0`; merge commit **`cb8f779`**, close-out **`79605dd`**. Trial: 106 hunks / 36 files, 4 add/add. |
| **Release content** | **6 commits past v0.7.2**: #47 the CUDA driver through `gpudrv` (native Windows), #51 `bench --sample-vram`, #63 admission limits (waiting requests, body size, per-client rate), #64 `/v1/messages` and `/v1/messages/count_tokens`, #75 Turing TC on the `KINDI_TC=1` path (off by default), then the release commit. |
| **Carried whole** | `kindi/tc.cu` and `kindi/tca.cu` are byte-identical to `v0.8.0`; `kindi/admission.py` differs only by its 3-line "superseded" header; `docs/SPEED.md`, `docs/TURBO.md`, `kindi/turbo.py`, `kindi/fn_cpu.py`, `kindi/qx_prefill_qsa.py`, `install.ps1`, `tools/install_flashnext.sh` and the Windows launcher/monitor files are the release's. |
| **Resolved to the fork** | `jsonio.py`/`lora.py` theirs; the `vram.py` and `tc_turing.py` add/add pairs ours; `tp.py` ours; `engine.py`/`server.py` keep-both. |
| **Present but not wired** | `kindi/admission.py` (upstream's reference; the served path is `Gate` + `pre_reject`), `tc_turing_upstream.py` behind `KINDI_TURING_BACKEND=upstream` (off), the multi-slot server path, the Flash-Next adapter, the Windows launcher/tray. |
| **Not carried** | §4.0: upstream's `vram.py` bus-id `Monitor`, its `tc_turing.py`, its `tp.py` edits, and `kindi/reference-bonsai25-27b.json`. |
| **Verification** | CPU-only: full gate **2023 passed, 53 skipped, 0 failed**, quality ratchet 189/53/822/245, and the claims/support-matrix/config-reference/project-memory checks green at `3f0d38c`. The 0.8.0 engines themselves (Turing TC, Turbo, the Flash-Next adapter, admission's reference class) have not run on this host. |

## Historical: 0. The 0.7.0 merge (2026-11-23)

| question | answer |
|---|---|
| **What was merged** | `v0.7.0` (`8298a0f`) into `wip/local-round-2026-11-20` (`fa787b4`), branch `merge/upstream-0.7.0`; merge commit **`35e4697`**. Merge base `dce89df`; 701 fork commits and 2 upstream commits. Upstream's side is 106 files, +24,385/-490. |
| **Gemma 4 #44 fix** | v0.7.0's `_to_card` (a plain synchronous upload instead of `cupy.asarray`) and `_give_back` (free CuPy's pinned pool after a drop) are now the fork's too, with 0.7.0's two extra release points (a trimmed checkpoint list, and the checkpoints a resume drops). The fork keeps its host-memory budget and telemetry on top, and `tests/test_gemma4_cache.py` pins all six release points; deleting the two new calls fails two tests. |
| **Conflicts** | 39 files / 69 hunks, all resolved by hand. The fork's implementation wins where it has tests and evidence; upstream's self-contained fixes were ported. |
| **Ported from 0.7.0** | `packcheck` size + sha256 gate (B16), the B16 `g5_<key>.src` source stamp, `bench --split-at` curve positions (#33), `gpudrv.libcuda()`/`libcuda_name()`, the cgroup parent walk and usage in `hostram.py` (#48), `chunk.py`'s `_cublas`/`_gemm16`/`f16_gemm_ok` GPU-path fixes (#4/#33), `tp.py`'s B15 split fixes, `tc_hp_for(man, card)` with the Turing carve-out (#76), `kindi place`/`kindi route`/`kindi cards`, `oai.check` (#38), the per-card installer detection, and the 0.7.0 docs. |
| **Present but not wired** | `slots.py` and the multi-slot server path (`--slots`, `KINDI_SLOTS_*`; `spec.py` has the `*_R` kernels and `build_plan(..., slots=...)`, but the fork's `server.py` still serves one engine), the Flash-Next adapter (`qwen4exp_gen.py`/`qwen4exp_gpu.py`, `KINDI_BACKEND` unchanged), the Windows launcher/tray monitor (built separately), and the `kindi place` portfolio as a server placement. Each needs a GPU run this host cannot do. |
| **Kept from the fork** | The single-engine server path and its structured-output validation (`json_object`/`json_schema`/`grammar` compile to a decode grammar, so upstream's `oai.check` is called with `structured=True` and does not refuse them), the fork's `kindi plan` report (upstream's placement tool is `kindi place`), the fork's `KINDI_TP_SPLIT=auto`, `gemma4_cache.py`, `server.py`'s queue/auth/health surface, and the `0.7.0-fork` version string. |
| **Verification** | `python -m pytest -q`: **1,473 passed, 58 skipped, 0 failed**; `tools/check_python_quality.py`: **207 Ruff / 59 mypy / 884 Pyright / 245 Pylint**, all under the ratchet baseline; `bash -n install.sh`, `compileall`, `kindi --help`/`place`/`route`/`cards`, and the config-reference/support-matrix/project-memory/claims checks pass. **No GPU, pack or Windows run.** |
| **Line endings** | 0.7.0 adds `* text=auto`; `kindi/gemma4_cache.py` keeps its pre-normalization CRLF bytes through a `-text` exception, so the #44 fix and its history show logic lines instead of a whole-file rewrite. |
| **Analyser scope note** | The vendored, unwired Flash-Next modules (`kindi/qwen4exp_*.py`, `kindi/qx_*.py`) are outside Pyright's and Pylint's scope until a GPU run makes them part of the served surface (`pyrightconfig.json`, `VENDORED_UNWIRED` in `tools/check_python_quality.py`); Ruff and mypy still cover them. |
| **Merge defects fixed** | Undefined `slots`/`_slots`/`bc_all`/`dp_all` names that a partial auto-merge left behind, a duplicate `tc_hp_for`, a shadowed `_busy` that turned every 429 into a 500, a streaming path that called a nonexistent `K.acquire`, an unused `mem`/`loop`, `qwen4exp_mtp`'s undefined `hst`, and 43 naked `json.load(open(...))` sites converted to `jsonio.load_json`. |

## Historical: what changed since the last report update

**2026-11-29 (this update): the baseline is v0.8.0, merged rather than ported.** The fork took official
**Kindi v0.8.0** (`88d6b61`, published 2026-11-27) as `cb8f779` on 2026-11-28 and closed the merge out
in `79605dd`, so the tag is an ancestor here: **0 commits behind**, **1,149 commits ahead**, **1,324
changed files (+222,777/−3,184)**, **1,460 tracked files against 251 upstream**, 31 numbered requirements
at `3f0d38c`. The five PRs the release ships (#47, #51, #63, #64, #75) are contained by content and can
be closed (§3a); §0a records how the 106-hunk / 36-file merge resolved each shared file, and §4.0 lists
the four places where the fork kept its own implementation. **CPU-only:** this update is `git`
arithmetic plus reading the merged tree - no CUDA device, no 0.8.0 engine pack and no Windows run.

**2026-11-26 (this update).** The report itself moved: it is now `UPSTREAM-COMPARISON.md` (it was
`CURRENT-VS-KINDI-0.7.md`) so that it sits beside the README, the primary baseline moved from `d58dbf0` against
`v0.7.1` to `067be84` against `v0.7.2`, and its headline counts are now `git` claims (`v072b-*` in
`docs/claims/upstream-delta.json`), so this page cannot silently drift from the tags again. The tree gained two
things since the 2026-11-25 read: the **Dory 1.0 4B intake** (`kindi/dory.py` recognizes the architecture,
`kindi loop-info FILE.gguf --loops K` plans the virtual layer order for k=1..4, `kindi convert` refuses the file
with its family and reason, `docs/DORY.md` pins the reference semantics; there is **no Dory engine**, so it is
an unverified row in §4.3, not a support claim), and the requirement-history refresh that recorded the round
against the requirement docs. Five fork-PR branches also left the fork because upstream took their content by
hand (§3a).

**The 2026-11-19 record (at `b04cca8`).** That update still used
`60a039b` for its counts. Since `60a039b`, the committed tree had **7 commits, 161 files, +19,341/−917** and
**63 more tracked files**:

| commit | change |
|---|---|
| `1627b96` | widened claims coverage to the six registered docs |
| `82a72bf` | landed the `0.7.0-fork` runtime, planning and evidence: release surface, local archive builder, read-only Intel probe, dense placement portfolio, process-shared token-class grammar masks, stricter request validation and autotune/parity fixes; tracked the container-smoke and stock-parity evidence |
| `a2c450f` | recorded the final integration handoff |
| `b04cca8` | pinned the local archive to the integrated tree |
| `20e2ea0` | refreshed the handoff and kept it out of release archives |
| `3b9224a` | finalized the `0.7.0-fork` release pins |
| `ee2ba46` | added the per-card dense-tandem VRAM ceiling and display reserve |

The report numbers move with the baseline: **669 → 676 commits**, **827 → 891 files**, **+107,320/−1,370 → +125,781/−1,407**, **929 → 992 tracked files**. The substantive changes since the last report are the now-committed release identity and archive pins, the Python 3.6 container fix with a passing unmodified-image `/health` + chat smoke, the tracked stock-parity and controlled-pair evidence, and the new `--vram-budget-mib` / `--vram-reserve-mib` controls. The speed and quality table below was measured at `60a039b` and was not re-run for this refresh.

**2026-11-21 checkpoint and PR refresh.** Two commits follow `ee2ba46`: `e57f6bd` (28 files, +1,424/−131) is the 2026-11-20 checkpoint, and `66eebd3` refreshes the handoff. Totals move **676 → 678 commits**, **891 → 897 files**, **+125,781/−1,407 → +127,084/−1,417**, **992 → 998 tracked files**. This refresh adds no measurement; its new content is the upstream pull-request status in §3a.

**2026-11-22 PR status refresh (reported baseline `39f9768`).** Five docs-only commits follow `66eebd3`: `741d3f5` (3 files, +109/−45), `96acdea` (`docs/ROADMAP.md`, +38), `69b08d2` (2 files, +69/−51), `c68fb69` (this comparison, +55/−46) and `39f9768` (`AGENTS.md`, +2/−2). The tree lands at **683 commits and +127,213/−1,417**; the net docs-only range is 4 files, +180/−51, so the 897 changed paths and 998 tracked files stay put. No measurement was re-run. §3a now records **34 open PRs** (#37, #47-#79): 27 non-draft, 7 draft, 33 clean and #37 dirty; 122 unique paths, 94 of the 897 changed paths covered and 803 not proposed.

**2026-11-24 refresh (reported baseline `3288ba1`).** Two rounds landed since the 0.7.1 merge, both measured on
this host (i7-8086K CPU engine, no CUDA device):

| change | what it is | evidence |
|---|---|---|
| `kindi/backends/llamacpp.py` (REQ-0019 T4.4) | the generic-fallback backend: a registry **wildcard** that declares no model ids or architectures and proxies a running `llama-server`'s `/completion` (`KINDI_LLAMACPP_BASE_URL` / `KINDI_LLAMACPP_API_KEY`). ChatML is rendered by Kindi, generation is one non-streaming request, constrained decoding is refused, and the live-server gate is **open** | `tests/backends/test_llamacpp.py` (12 tests) |
| constrained mask and pick (REQ-0027 / REQ-0030) | three exact refactors: a mask complement instead of two whole-vocabulary `setdiff1d` sorts, a per-character id index instead of a 248,320-element Python scan, and a boolean `ylog` mask instead of `arange`+`np.isin` in the constrained pick | structured 2B CPU reply 26.35 → 24.13 ms/token (−8.4%), schema filter 245.6 → 106.1 ms (`docs/benchmarks/2026-11-24-i7-8086k-cpu-mask-fast/`) |
| Arc A770 SYCL smoke (REQ-0020 M2) | `kindi intel-sycl` passes on Level Zero (0 mismatches, backend `ext_oneapi_level_zero`, driver `1.17.39894+6`); `--selector opencl:gpu` exits 1 instead of falling back | `docs/benchmarks/2026-11-24-i7-8086k-arc-a770-sycl/` |
| REQ-0030 native-CPU profile | the 2B CPU engine keeps the constrained mask as the only qualifying native candidate (11.2 ms/token short / 1.1 long); tokenizer 0.034 ms and framing 0.0027 ms/chunk stay removed | `docs/benchmarks/2026-11-24-i7-8086k-cpu-req0030/` |

The delta moved with them: **722 → 778 commits**, **980 → 1,027 changed files**, **+136,509/−17,775 → +147,430/−2,227**,
**1,133 → 1,159 tracked files** against 232 upstream (the earlier v0.7.1 numbers were taken at `e19850e`). No GPU
path, model pack or upstream comparison number was re-measured: every speed and quality figure in §3 and §4 is still
the 0.6.1-era run it names, and the 0.7.0/0.7.1 engines remain present-but-unrun.

**2026-11-25 refresh (reported baseline `7cab9d8`).** **19 commits** and **86 files** (+7,247/−115) since `3288ba1`,
in five rounds plus their history and handoff commits:

| round | what is new | evidence |
|---|---|---|
| Ternary Bonsai 2.5 27B intake | a pack whose file shape matches is accepted instead of refused, and the 27B runs on the CPU engine with the template's own prompt | `docs/benchmarks/` Bonsai 2.5 CPU page; REQ-0029 |
| Constrained mask, trie-walk memo | the mask's trie walk is cut exactly with a per-class edge memo (no language widening) | REQ-0027/REQ-0030 tests |
| Constrained mask, accepted-character skip | characters a mask state cannot accept are skipped instead of re-scanned (41.37x on the mask, 9.9% end-to-end); an earlier memo was withdrawn as unsound | `docs/benchmarks/2026-11-24-i7-8086k-cpu-mask-fast/` |
| llama.cpp serving boundary | the proxy backend stays out of `kindi serve` and the decision is recorded with its reason | REQ-0019 note |
| Arc packed-ternary GEMV | four rows per work-item with `vload4` and a multiply-shift trine decode, `--kernel auto` default, bit-exact | `docs/benchmarks/2026-11-25-i7-8086k-arc-a770-gemv-rows4/`, REQ-0020 |

The delta moved with them: **778 → 797 commits**, **1,027 → 1,077 changed files**, **+147,430/−2,227 →
+154,573/−2,238**, **1,159 → 1,209 tracked files** against 232 upstream. No engine speed or quality figure in §3 or
§4 was re-measured in this refresh; the Arc numbers are probe measurements on the installed card, not engine runs.

## Historical: 0.8.0 baseline (2026-11-29)

> **Historical baseline: this fork at `3f0d38c` (2026-11-29) against official `v0.8.0` (`88d6b61`).**
> **0 commits behind** (the tag is an ancestor), **1,149 commits ahead**, **1,324 changed files
> (+222,777/−3,184)**, **1,460 tracked files against 251 upstream**, 31 numbered requirements. One
> upstream path is absent by name - `kindi/reference-bonsai25-27b.json`, the only `--diff-filter=D` hit
> - because the 27B MTP reference lives in the pack sidecar here.
>
> **Previous read, at `067be84` (2026-11-26, official `v0.7.2` = `22af8d4`):** **3 commits behind**,
> **813 commits ahead**, **1,097 changed files (+159,595/−2,327)**, **1,227 tracked files against 235
> upstream**, 31 numbered requirements. One upstream path is renamed and one is folded into an existing
> module, so `kindi/apierr.py` is that block's only `--diff-filter=D` hit.

That delta is re-derived, not quoted, by these commands (run at `3f0d38c`, 2026-11-29):

```sh
git rev-list --count HEAD..v0.8.0                     # 0 commits behind: the tag is an ancestor
git rev-list --count v0.8.0..HEAD                     # 1,149 commits ahead
git diff --shortstat v0.8.0 HEAD                      # 1324 files changed, 222777 insertions(+), 3184 deletions(-)
git diff --diff-filter=D --name-only v0.8.0 HEAD      # 1 path: kindi/reference-bonsai25-27b.json
git ls-files | wc -l                                  # 1460 tracked files
git ls-tree -r --name-only v0.8.0 | wc -l             # 251 upstream
ls docs/development/requirements/REQ-*.md | wc -l      # 31 numbered requirements
git rev-list --count v0.7.2..v0.8.0                   # 6 commits past v0.7.2
git diff --shortstat v0.7.2 v0.8.0                    # 78 files in the release, 7662 insertions(+), 397 deletions(-)
```

The 0.7.2 delta is re-derived, not quoted, by these commands (run at `067be84`, 2026-11-26; kept as the
previous read):
>
> **Previous read, at `d58dbf0` (2026-11-25, after the official v0.7.2 port; official `v0.7.1` = `1cb59d2`):** **0 commits
> behind, 800 commits ahead, 1,079 changed files (+155,723/−2,262), 1,211 tracked files vs 232 upstream**, no
> upstream file missing, 31 numbered requirements (command block below). `v0.7.1`'s tree is an ancestor of
> this branch. `v0.7.2` is `22af8d4` (published 2026-11-25T02:05:13Z): its three commits are not ancestors of
> `HEAD`, but every change they carry is in the tree - `git diff v0.7.1 v0.7.2` is 26 files, and
> `kindi/apierr.py` is folded into the existing `kindi/api/errors.py` rather than added beside it. The LoRA
> kernels have not run on this host (no CUDA device).
>
> **At `7cab9d8` (2026-11-25, official `v0.7.1` = `1cb59d2`):** **0 commits behind, 797 commits ahead,
> 1,077 changed files (+154,573/−2,238), 1,209 tracked files vs 232 upstream**, no upstream file missing,
> 31 numbered requirements (command block below). `v0.7.1`'s tree is an ancestor of this branch, so
> `v0.7.1..HEAD` is the whole delta. It was taken before the 0.7.2 port and does not include it.
>
> **At `3288ba1` (2026-11-24):** the same comparison read 778 commits, 1,027 changed files (+147,430/−2,227)
> and 1,159 tracked files; that block is kept as the record.
>
> **At the 0.7.0 merge (2026-11-23):** official `v0.7.0` (`8298a0f`) against this fork on `merge/upstream-0.7.0`:
> **0 commits behind, 702 commits ahead, 931 changed files (+133,113/-1,946), 1,066 tracked files vs 216**, no upstream
> file missing. The paragraphs below the two blocks are the 0.6.1 baseline they were written at and stay as the
> measurement record, including their `v0.6.1..HEAD` command block (683 / 897 / +127,213/−1,417 at that time).

The current delta is re-derived, not quoted, by these commands (run at `067be84`, 2026-11-26):

```sh
git rev-list --count HEAD..v0.7.2                     # 3 commits behind: the release commits, content ported
git rev-list --count v0.7.2..HEAD                     # 813 commits ahead
git diff --shortstat v0.7.2 HEAD                      # 1097 files changed, 159595 insertions(+), 2327 deletions(-)
git diff --diff-filter=D --name-only v0.7.2 HEAD      # 1 path: kindi/apierr.py, folded into kindi/api/errors.py
git diff -M --name-status v0.7.2 HEAD | grep -c '^R'  # 1 rename: test_inkling2_engine.py -> tools/verify_inkling2.py
git rev-list --count v0.7.1..HEAD                     # 813 commits ahead of v0.7.1 too
git diff --shortstat v0.7.1 HEAD                      # 1095 files changed, 160189 insertions(+), 2269 deletions(-)
git ls-tree -r --name-only v0.7.2 | wc -l             # 235 upstream files
git ls-tree -r --name-only HEAD | wc -l               # 1227 tracked files
ls docs/development/requirements/REQ-*.md | wc -l     # 31 numbered requirements
```

The previous pin, for the record (`d58dbf0`, 2026-11-25):

```sh
git rev-list --count HEAD..v0.7.1                     # 0 commits behind
git rev-list --count HEAD..v0.7.2                     # 3 commits past v0.7.1 that this history does not contain
git rev-list --count v0.7.1..HEAD                     # 800 commits ahead
git diff --shortstat v0.7.1 HEAD                      # 1079 files changed, 155723 insertions(+), 2262 deletions(-)
git diff --diff-filter=D --name-only v0.7.1 HEAD      # (empty: no upstream file missing)
git diff --name-only v0.7.1 v0.7.2 | wc -l            # 26 files: every 0.7.2 change, ported in d58dbf0
git ls-tree -r --name-only v0.7.1 | wc -l             # 232 upstream files
git ls-tree -r --name-only HEAD | wc -l               # 1211 tracked files
ls docs/development/requirements/REQ-*.md | wc -l     # 31 numbered requirements
```

Official upstream: [**Kindi 0.6.1**](https://github.com/ahtx/kindi/releases/tag/v0.6.1), tag `v0.6.1` (annotated tag `116532a`, peeled to
`7fececb`, 2026-11-16), GitHub release published 2026-11-16T21:49:20Z. The GitHub
release API was checked again on 2026-11-22; **v0.6.1 remains the latest official
release**. `git ls-remote origin refs/heads/main` returns `7fececb` on 2026-11-22, the
release commit itself, so there is no post-release upstream commit left to port; `v0.6.0` (`179710c`) is still
an ancestor of `main`, and the shared base remains `dce89df`. The comparison range is
therefore `v0.6.1..39f9768`. **`39f9768` is the reported baseline; `66eebd3` is the code baseline**
(five later commits are docs-only: `741d3f5` refreshes this comparison, `96acdea` records
the parked TokenEconomizer note, `69b08d2` refreshes the comparison and PR table, `c68fb69`
adds the stacked grammar-server status, and `39f9768` records the handoff; this refresh follows
them). The range and figures below use the current tree. The `0.7.0-fork` version string, installers and image
tags are committed as part of the 2026-11-20 integration (`82a72bf`..`3b9224a`); the local
image was built from that working tree, not an older release tree. Section 4 keeps the dated
`3fed704`/`ee2ba46` analysis and says so. The 2026-11-20 commits since `60a039b` are listed
above; `detailed-fork-changelog.md` §44-§46 list the earlier rounds.

```sh
git merge-base --is-ancestor v0.6.0 HEAD       # yes
git merge-base --is-ancestor v0.6.1 HEAD       # no: v0.6.1 is one commit past dce89df
git merge-base v0.6.1 HEAD                     # dce89df
git log --oneline v0.6.1..HEAD | wc -l         # 683 commits
git diff --shortstat v0.6.1..HEAD             # 897 files, +127,213/-1,417
git diff --diff-filter=D --name-only v0.6.1..HEAD  # (empty: zero file deletions)
git ls-tree -r --name-only v0.6.1 | wc -l      # 172 upstream files
git ls-tree -r --name-only HEAD | wc -l        # 998 tracked files
ls docs/development/requirements/REQ-*.md | wc -l  # 28 numbered requirements
```

The code baseline `66eebd3` is **678 commits / +127,084**; the five later commits are docs-only
(net 4 files, +180/-51 across them), which is why the file and tracked-file counts do not move.

The published `v0.6.0..v0.6.1` range is **16 files, +336/−43**: it includes
`dce89df`'s container packaging commit and `a6f4891`'s README acknowledgement as
well as the 0.6.1 commit. The 0.6.1 commit itself (`dce89df..v0.6.1`) is **15 files,
+52/−36**: `compose.yaml`, the three Dockerfiles, `docs/CONTAINERS.md`, the
Docker/install docs, README/NOTICE/CHANGELOG, the 0.6.1 version strings,
`install.sh`/`install.ps1`, a graph-build diagnostic in `kindi/spec.py`, and one
real code fix in `kindi/mtp.py`. It does not change `compose.amd.yaml`; that came
with `dce89df`. Both 0.6.1 code changes are in this fork (`f934a55`): the MTP
`hp` argument and the graph diagnostic.

The 0.6.0 merge landed on 2026-11-14 (commit `f635513`, 18 conflicted files over
172 diverged upstream commits) and has been carried forward since. The tree vs
`v0.6.0` is a **strict superset**: every upstream file is present, and the
zero-deletion check against `v0.6.1` shows none of its paths was dropped either.
A line-count drop in a shortstat is edits inside files, not file deletions.

The 2026-11-19 round is committed through `53198e5`; the round-3 audit fixes are in `3fed704`. `f75253b` adds DSV4.1 request-shape
validation and the batched Windows secret scan; `84b6686` commits the controlled 2B/4B/9B pairs,
the 9B chunk sweep, the context-growth and ternary-MoE pages and the Q2_0 expert-lane/combine
evidence. The lane module is `tools/moe_expert_lane.py`, an experiment that is not wired into the
engine; the mixed card/CPU combine contract is separate and exact.

Full suite at that historical baseline: **1,420 passed, 28 skipped, 0 failed** (recorded at
`ee2ba46`; not re-run for this refresh); the earlier `60a039b`
**1,391** and `f75253b` + `84b6686` **1,357** runs are historical. On 2026-11-21 the generated
config reference was found stale (missing `KINDI_TANDEM_HEAD_SPLIT`, `spec.py` line drift); it
was regenerated and `tests/test_config_reference.py` is **8 passed**. The generated-artifact
gates (`project_memory --check`, `config_reference --check`, `support_matrix --check`) are
clean. The skip count is the hardware/model/clang-only set, so the CPU and stub-engine
surface is the part measured; the GPU and model paths were not re-run for this suite.
`python tools/check_claims.py` re-derives **37 gates / 265 numbers** from tracked evidence across six docs.
A previously clean coverage run at `539a504` remains **1,241 passed / 28 skipped / 0 failed**.
The preview chips are computed at render time from the committed baseline and its shortstat, and show the working-tree delta separately when it differs.

## Historical: 0.6.x upstream features already present here

| 0.6.0 item | in this tree | status here |
|---|---|---|
| MoE backend (`kindi/moe*.py`, `moe_cpu.c`) | present (merged) | **exercised on GPU through Lightning (5 exact + 7 ties, 0 fail; `docs/benchmarks/2026-11-16-i7-8086k-rtx4060ti-lightning-30b/RESULTS.md`)**, with no separate expert-tier run; the fork adds expert-tier *planning* (`kindi plan` MoE strategy, `kindi/moe.py plan()`); small-MoE generalization tracked in §5 |
| DeepSeek-V4.1-Flash backend (`kindi/dsv41*`) | present (merged) | **GPU-unverified here** |
| Nemotron Lightning (`kindi/lightning*`) | present (merged) | **GPU-gated here 2026-11-16**: the T4.2 adapter is ported, and a clean catalog GGUF (size/SHA-256/GGUF verified, fresh pack) verifies 5 exact + 7 llama.cpp ties, 0 fail on the RTX 4060 Ti, with bench ctx 8192 read 788.3–821.3 and write 165.96–167.41 tok/s. `kindi plan` describes its tiering header-only |
| **DSpine drafter** (`kindi/dspine.py`, `kindi/dspine.cu`) | present (merged); `spec.py` hooks wired | **GPU-unverified here**; fork wraps the build in `spec._optional` so a broken DSpine degrades to no-speculation instead of aborting startup |
| Container entrypoint + compose, Kindi Bridge, `install.ps1` | present (merged) | `install.ps1` has one real Windows run (installer steps only; Docker/model/request skipped, §4.3) |
| Turn-save cache (`turn_keep`, `turn_disk_mb`), priority scheduler, `/v1/tokenize` + `/detokenize`, `dry_run` | present (merged) | CPU-tested; the Windows run covered the installer, not this path (§4.3) |
| New card classes (M5000 sm_52 fix, Lightning offers, DSpine profile) | present (merged) | rig-measured cards remain `not measured` except the 4060 Ti (§4) |

## Historical: 0.7.x fork additions

Every row is absent from `v0.7.2` unless it says otherwise. The measurements were taken against stock
`v0.6.1` when it was the newest release, on the hardware named in each row; they were not re-run against
0.7.1 or 0.7.2, so read them as *this fork versus the stock engine of that day*, not as a fresh 0.7.2 A/B.

| fork item | evidence |
|---|---|
| Dense tandem runtime (2B/4B/9B/27B, plan-engine GPU owner, GDN-first `gdn:N`, `auto`/`rate` planners) | `docs/benchmarks/`; plan owner cut the 27B 24K peak 7,721 → 6,091 MiB and holds 49,152 tokens where the unsplit engine reduces to 30,976 |
| `kindi kld` quality gate | q8_0 2.07–2.74e-07 nats, k8v4 quarantined on numbers (~470–1,090× q8_0); `docs/benchmarks/2026-11-14-i7-8086k-rtx4060ti-kld-2b/` |
| Calibration cache (`kindi/calib.py`, `kindi calibrate`) | 27B parity ≤0.3% fresh-tuned vs cached; the ≥20 s startup clause needs a HIP rig (g5 tuning is 0.2 s on NVIDIA) |
| `kindi plan`: dry-run placement report (dense + MoE tiers) | live agreement 12 layers both ways on the 4060 Ti |
| Physical-core thread count | 104.6 vs 86.1 tok/s at 6 vs 12 threads (measured, not assumed) |
| Parked K/V prefix blocks shared once and refcounted | prior-art #6 mechanism; restores byte-identical |
| Legacy five-card + triple-server hardening | `install.sh --gpu 0,1,2`, M5000/RTX 4000 registry rows, `profile_of()` W=2 guard; no physical card runs, so no new performance claim |
| FP8 host reference codec (`kindi/dtypes.py` `f32_to_fp8`) | round-to-nearest ties-to-even, all-pattern round-trip tests |
| **FP8 E4M3 K/V decode cache** (`KINDI_KV=fp8`, REQ-0014) | implemented decode-only 2026-11-15 and **measured lossy**: KLD 2.48e-06 (2K) / 2.80e-06 (8K), ~9–14× q8_0; verify 3/4; same cache size as q8_0 (8.5 bits/value). Experimental opt-in, not a default |
| **Adaptive draft policy** (`kindi/draft_policy.py`, REQ-0015) | 2B GPU gate 2026-11-14: 368.4 vs 318.2 tok/s (+15.8%), exactness unchanged; **27B gate 2026-11-15: fixed-k median 40.1 vs policy-on 40.1 tok/s, identical exactness** (3 exact + same tie). Token stream is verify-only, so exactness cannot change by construction |
| **Tool-call conformance suite** (`tests/test_tool_call_conformance.py`, REQ-0018) | 18 tests over Gemma 4 native, Nanbeige/Lightning XML+JSON and DeepSeek DSML truncated blocks (2026-11-15); all parsers hold the contract, no leak bugs found. 23 tool-call tests total pass |
| **Backend plugin foundations** (`kindi/backends/`, REQ-0019) | T4.1 contract/registry/FakeBackend + T4.3 `kindi backends [--json]` listing (2026-11-15); CPU-only, importable on Python 3.6. T4.2 adapters for all five families landed 2026-11-16; Bonsai is GPU-gated on all four packs and Lightning for plain verify/bench on the 4060 Ti; Nanbeige, Gemma 4 and DeepSeek V4.1 are CPU-tested with blocked GPU gates — so still no arbitrary-GGUF claim |
| **OpenAI error envelope + API conformance harness** (`kindi/api/errors.py`, `tests/api/`) | T5.1 2026-11-15: every server error is the OpenAI envelope; harness drives the real app with the official `openai` client, GPU-free |
| **Intel Arc A770 installed and probed** (REQ-0020) | the A770 16 GB is in this Windows host; M1 qualification passes (`kindi intel-cl`, `kindi intel-smoke`) and M2 has the read-only Intel probe, the Level Zero SYCL smoke and the packed-ternary GEMV probe. The four-rows-per-work-item GEMV is bit-exact and **1.357x** at 4096x8192 (0.0936 ms to 0.0690 ms, `docs/benchmarks/2026-11-25-i7-8086k-arc-a770-gemv-rows4/`); a 128 KB shape still costs 0.0410 ms, so small GEMVs are dispatch-bound. Probe code only: no engine, model run or backend claim, and `arc-a770` stays `not measured` in the support matrix |
| **Intel iGPU G0 slice** (`kindi/intel.py`, REQ-0021) | 2026-11-15: DRM-sysfs discovery, oneAPI-floor eligibility, shared-memory budget, tandem GPU contract; `KINDI_DEVICE=intel` refuses loudly. G1+ SYCL kernels need an 11th-gen+ iGPU + oneAPI to compile/verify |
| **Tandem worker-thread verdict** | step-0 re-measured 2026-11-15 (27B/24K, RTX 4060 Ti + 8086K): CPU 74.7 ms/token (6.2 ms/layer) at raw-kernel rate; head 17.6 ms + transfer 3.09 ms come first. **Worker thread not justified, should not be built** |
| **4B conversion provenance** | fresh `kindi convert` of the downloaded PTQ1_0 GGUF reproduces the 4B pack byte-identically (sha256); converted pack verifies 3+tie like the reference; 9B/27B pack verify re-run 4/4 (2026-11-15) |
| Requirement-based coverage + per-module floors | `tools/check_coverage.py` + `tests/coverage_floors.json` in CPU CI (audit M4); requirement-traceable CPU tests |
| **Server-side `/sessions` endpoints** (`kindi/server.py`, REQ-0016) | 2026-11-15: `GET /sessions` (status/tag filters), `GET /sessions/<id>`, `GET /sessions/<id>/export` (raw markdown), `POST /sessions/<id>/status`, `POST /sessions/<id>/tags` over the existing `SessionStore` — host-only (no engine/cache/GPU), API-key gated, enveloped 400/404, strict 12-hex id check so path-shaped ids never reach a file read. Pinned by `tests/test_server_sessions.py` (stub engine, no GPU) |
| **Loud rejection of unsupported requests** (`kindi/server.py`, REQ-0018) | `n` values other than 1 return an enveloped 400 before the engine or prompt cache is touched; structured output is constrained on all four served families (dense and Gemma 4 GPU-gated; Lightning/Nanbeige CPU end-to-end, their GPU grammar gate still open); malformed schemas, `grammar`, and `tools` combined with structured output still return enveloped 400s. Pinned by `tests/test_server.py` and `tests/test_jsongrammar.py` |
| **Config reference scans subpackages** (`kindi/config_reference.py`) | 2026-11-15: `env_vars()` scans `kindi/**/*.py`, so env vars read in subpackages (`KINDI_BACKEND_MODULES` in `kindi/backends/`) appear in the generated reference with subpackage site paths. Audit triage of `Buffy_ReviewAudit_202611141517.txt`: the rest of its findings (N1-N6, D1/D3/D4, M3/M4) were verified fixed on the current tree; M1/M2 stay hardware-bound |
| Audit dispositions (2026-11-15) | the 202611150853 audit verified item-by-item on the current tree: handoff-guard findings already fixed, coverage floors already landed, hardware items already recorded unverified; hash-bump hook declined by design, fork gap unfixable (push 403) |
| Audit fixes: optional-accelerator degradation, `kindi_cache_*` telemetry, reference-config section | 2026-11-14 audit round (N1/N3–N5/D3/D4) |
| **`kindi caps`: per-card and per-CPU capability report** (`kindi/caps.py`, REQ-0022) | 2026-11-17: nvidia-smi → pynvml → CuPy layered identification (name, UUID, PCI bus, compute capability, total/free VRAM, driver), hardware facts kept apart from the Kindi paths they enable, unknown capacity reported as unknown; CPU half reuses the engine probe plus model name, cores, L2/L3, AVX-512/AMX and the CPU-build toolchain. On Windows the AVX/AVX2/AVX-512F flags come from `kernel32.IsProcessorFeaturePresent` (no compiler needed). `tests/test_caps.py` 19 tests; live run on the 4060 Ti rig |
| **`kindi autotune`: measured placements** (`kindi/autotune.py`, REQ-0022) | 2026-11-17: candidates from the hardware report + pack manifest (full card, two-card TP split, tandem `auto`/`gdn:N`, Lightning decode cache, CPU), each one a real `kindi bench --sample-vram` child run, ranked by decode tok/s with reduced-context runs ranked below full-context ones and failed runs unscored. Live 2B/ctx-8192 run: 97.4–97.6 tok/s decode, 111.7–113.0 read, 3,050 MiB peak; `tandem-auto` refused as unnecessary and `tandem-gdn:8` blocked by a missing compiler, both reported as such. `tests/test_autotune.py` 18 tests |
| **Image input is refused, not silently dropped** (`kindi/server.py`) | 2026-11-17: a pack manifest that declares `vision`/`mmproj` no longer unlocks acceptance — no build implements a projector, so an image part or Ollama `images` is always an enveloped 400, and the message names the missing projector when a pack claims one. Pinned by an app-level test built on a vision-declaring manifest |
| **One grammar compile per structured request** (`kindi/server.py`) | 2026-11-17: validation already built the automaton to answer an invalid schema/grammar with a 400; the decode path built it again. The compiled object is now parked on the request and reused (GBNF and `json_schema`), so a structured request compiles once: llama.cpp's canonical `json.gbnf` at nesting 2 is 7,936 states / 7.8 ms median build, ~15.6 → ~7.8 ms per request. Pinned by a call-counting test |
| **GBNF size honesty** (`kindi/gbnf.py`) | 2026-11-17: `Grammar.states` exposes the compiled size, and the over-budget refusal names `*`/`+` and `json_schema` instead of only a state count. Measured: exact per-use expansion costs ~143 states per enumerated copy (a 40-pair record referencing `ws` 82 times is 5,915 states / ~6 ms), the loop form is ~330 states at any length, and the default 20,000-state cap holds ~130 enumerated copies. The pre-`221d652` rule cache was 20× smaller because it widened the language (an "exactly 3" grammar accepted 0–5 copies) |
| **Python quality ratchet** (`tools/check_python_quality.py`, audit M6) | 2026-11-18/19: Ruff 0.16.0 (`F`, `E9`, `B`, `I`) over the Python tree, mypy 2.4.0, Pyright 1.1.414 (`basic`, all platforms) and Pylint 4.1.3 (`E`, `F`, import-error off) over production code, currently **315 Ruff / 59 mypy / 1,035 Pyright / 255 Pylint** findings, against a `tools/python_quality_baseline.json` that allows 321 Ruff; CI fails only on a new or increased finding, so existing debt is measured rather than hidden. `tests/test_python_quality.py` + `tests/test_ci_config.py` pin the comparison, parser shape and exact tool versions. Dependency scanning stays open |
| **Every standalone CLI validates before a model is mapped** (`kindi/dsv41*.py`, `tools/*`, 2026-11-19) | `python -m kindi.dsv41`, `dsv41_server`, `dsv41_dspark` and the gate/harness tools now require readable inputs, a writable output parent, a complete DSpark directory, token ids in range and finite/positive counts at argparse time; commands that need `--prompts`/`--ref` fail with their required set first. `tests/test_dsv41_cli.py` (24 tests) pins the parsers and every pre-load exit |
| **DSV4.1 server body cap** (`kindi/dsv41_server.py`, 2026-11-18) | the standalone server shares `KINDI_MAX_BODY_MB` (16 MiB), refuses an over-cap body with 413 `request_too_large` before reading it, answers 400 for a malformed length/JSON, and half-closes plus drains the refused body so the 413 cannot be lost to a reset; a socket-level test sends a 1 MiB body past a small cap followed by a valid request |
| **Cold-expert slots stay pinned across decode steps** (`kindi/cold_experts.py`, 2026-11-18) | the decode hit test now uses a per-layer slot table from `cold_slot_plan`: a repeated expert is served from its unchanged slot, a routed expert's slot is never stolen, and `cold_stats()` reports `slot_hits`. Unit-tested only; the per-layer stream sync and blocking current-layer read stay open (C9), with no GPU, larger-than-RAM pack or tok/s claim |
| **Mode A now defaults to its measured k=1 win** (`kindi/spec.py`, 2026-11-19) | explicit `KINDI_SPEC=mtp` now defaults to `KINDI_SPEC_K=1`; the 2B path is 4/4 token-exact, 160/160 tokens with 65/94 drafts accepted on the live ctx-1024 check. k=4 remains available but no longer silently selected; the other drafters keep k=4 (`docs/MTP.md`) |
| **Controlled 9B CPU-only vs CPU+GPU tandem pairs** (2026-11-19/20) | three controlled `cpu-first` six-layer pairs at ctx 24,576: three-run median CPU-only **2.4** vs tandem **14.8** tok/s at 24K (**6.2x** over CPU-only), **4.1x** at 100 with runs spanning **3.0x-4.2x**. Run 3 after a passive >7 h cooldown reproduced run 2's tandem row within 8% and its CPU row within 4-10% except CPU-only 24K (1.8 -> 2.4, +33%), so run 2 was not a run-wide outlier; run 1 is the high side. Run 1 verified both placements 4/4, 133/133; runs 2-3 were throughput only. Corrects the old cross-run shallow-context 4.3x; the split stays below the full-GPU 9B row and buys headroom only. `docs/benchmarks/2026-11-19-i7-8086k-rtx4060ti-9b-controlled/` |

## Historical: 3a. Upstream pull-request coverage (measured 2026-11-25; 0.8.0 pass 2026-11-29)

> **2026-11-29: v0.8.0 ships five of the fork's PRs, so they can be closed upstream as included.** The
> release's own commit subjects name them - #47 (`gpudrv` CUDA driver), #51 (`bench --sample-vram`), #63
> (admission limits), #64 (`/v1/messages`), #75 (Turing TC) - and all five commits are ancestors of this
> branch, so their content arrived with the merge rather than a hand port. Checked in this tree:
> `kindi/gpudrv.py`'s `libcuda`/`libcuda_name`, `bench --sample-vram` wired in `__main__.py`,
> `kindi/admission.py` present (the served path is `Gate`, see §4.0), `kindi/anthropic.py` with the
> gated `/v1/messages` routes, and `tc.cu`/`tca.cu` byte-identical to the tag with
> `tc_turing_upstream.py` behind `KINDI_TURING_BACKEND`. With the earlier included set (#48 and #49 in
> 0.7.0, #50 and #58 in 0.7.2, #72 and #76's `tc_hp_for` default in 0.7.0), **ten of the fork's PRs are
> now closeable as included**; the rest of #47-#79 stay open proposals, and external #37 is still open
> and dirty.

## Historical: 3a-note. Earlier upstream pull-request coverage (2026-11-25)

> **2026-11-26: five branches left the fork because the maintainer took their content by hand.** Upstream's own
> `CHANGELOG.md` credits #48, #49, #72 and #76's `tc_hp_for` default in 0.7.0 and #50 and #58 in 0.7.2 (the
> 0.7.2 entry names both by number); each fix was re-checked in `origin/main` and in this tree - `kindi/jsonio.py`
> reads through the handle-closing `load_json`, and `kindi/api/errors.py` builds the OpenAI error body - before
> `pr/02-hostram-cgroup-limit`, `pr/03-tokenizer-corrupt-pack`, `pr/04-json-handles`, `pr/12-api-errors` and
> `pr/20-mtp-k1` were deleted. Their tips are kept as local `pr/<name>-merged` tags, which is why the
> PR-footprint arithmetic below still re-derives (`refs/*/pr/*`). #76 stays: only its `tc_hp_for` default landed,
> and the branch carries the unmerged #75 Turing tensor-core kernels.
>
> **2026-11-29: seven more branches retired locally.** The v0.8.0 merge made #75 an ancestor, so #76's branch
> now has nothing unique left, and #47, #51, #63, #64 and #75 itself are all included by the release as §0a
> records. Their local branches (`pr/01-windows-cuda-driver`, `pr/05-vram-peak`, `pr/17-server-admission`,
> `pr/18-anthropic-messages`, `pr/29-tc-turing`, `pr/30-tc-hp`) and `pr/20-mtp-k1` (merged earlier) are
> deleted, each tip kept as a `pr/<name>-merged` tag so the footprint arithmetic below still re-derives, and
> their five worktrees are gone. That makes **twelve of the fork's PRs closeable as included**; the rest of
> #47-#79 stay open proposals and external #37 is still open and dirty.
>
> **Status at the 0.7.0 merge:** **33 fork PRs (#47-#79) open, 0 merged, 7 drafts** (#67-#71, #74, #76); external #37
> open and dirty. Upstream still has no CI check suites and no maintainer review. The union is **122 paths**, of which
> **92 are in the 931-path 0.7.0 delta** and 30 are now identical to upstream after the merge. **#48, #49, #72 and #76
> are in v0.7.0 by content** (upstream squashes a release into one commit) and can be closed upstream as included.
> The per-PR table and the 0.6.1 coverage arithmetic below are unchanged from the 2026-11-22 measurement.
>
> **Superseded by the 2026-11-24 state:** all 31 non-#37 branches were rebased onto v0.7.1 (`1cb59d2`), and **#47**
> joined the included-by-content list (0.7.1 ships the host-RAM cgroup cap and its own Windows loader), so the open
> set is 33 PRs of which 31 rebased and 2 closeable as included. See the current-status paragraph above.
>
> **2026-11-25 re-check:** the GitHub API still reports 34 open PRs upstream, 33 of them this fork's, 7 drafts and
> 0 merged; 9 PRs are closed and none is this fork's. The GitHub heads are the rebased ones the 2026-11-24 pass
> force-pushed; the local `pr/*` refs are still the pre-rebase snapshots (`v0.6.1`/`v0.7.0` bases), so the head
> hashes in the per-PR table are those snapshots, not the live heads.

Thirty-four pull requests are open against `ahtx/kindi`: **#37** and **#47-#79**. The per-PR table and the path
arithmetic in this subsection are the **0.6.1-era measurement** (33 branches opened against `v0.6.1`,
`7fececb`); #37 is an external fork (`JohnUzoka/kindi`) based on `dce89df` (the 0.6.1 parent) and it was
reported **`dirty`**. The live 2026-11-25 state is at the end of this section. **27 are non-draft and 7 are draft**
(#67-#71, #74, #76); the 33 fork PRs are `mergeable: clean`. Every one of the 33 fork PR titles carries the CLA 1.1
sentence; external #37 does not. The repository has **no CI check suites** and no maintainer
review has landed.
Together the 34 touch **122 unique paths**: **94 are among the 897 changed paths (10.5%)**
and **28 are outside the fork's changed-path set** (27 new files plus `kindi/tc_hip.cu`, which
external #37 modifies); 54 paths are touched by more than one PR. Conversely, **803 of the 897 changed paths are not proposed**. File count is
not feature count: the 803 comprises 606 docs, 92 tests, 37 `kindi/` paths, 31 tools and 37
other paths, while the 94 include whole engine modules.

| group | PRs | state | unique paths | in 897 | outside delta | proposals |
|---|---|---:|---:|---:|---:|---|
| Foundation / runtime | #47-#60 | 14 open, clean | 51 | 51 | 0 | Windows loader, cgroup RAM, I/O hygiene, VRAM sampling, `kindi io`, Intel probe, grammar engine, draft policy, caps, config reference, error envelope, codecs, Ollama links |
| Server + grammar wiring | #61-#65 | 5 open, clean | 25 | 17 | 8 | `response_format`, Responses API, admission bounds, Anthropic Messages, HTTP sessions |
| Backend contract + adapters | #66-#71 | #66 open; #67-#71 draft | 36 | 24 | 12 | Plugin contract/registry and one adapter per family |
| Speculation / TC / tandem / CLI / parity | #72-#79 | 6 open; #74, #76 draft | 38 | 32 | 6 | k=1 default, stock parity gate, session CLI, Turing TC, dense tandem runtime/planner/VRAM |
| External HIP | #37 | open, dirty, base `dce89df` | 12 | 10 | 2 | RX 6600 Windows HIP and opt-in memory fitting |
| **all** | **#37, #47-#79** | **27 open + 7 draft; 33 clean + 1 dirty** | **122** | **94** | **28** | |

| PR | state | proposal | head | paths | +/− | stack / note |
|---:|---|---|---|---:|---:|---|
| #37 | open, dirty | RX 6600 Windows HIP + opt-in memory fitting | `e8163a2` | 12 | +541/−32 | external fork; base `dce89df` |
| #47 | open | load the CUDA driver on native Windows | `a556ef3` | 5 | +48/−7 | base for #67 |
| #48 | **merged upstream in 0.7.0** | cap host RAM at the container cgroup limit | `17d4116` | 2 | +152/−4 | branch deleted 2026-11-26 |
| #49 | **merged upstream in 0.7.0** | reject an inconsistent tokenizer pack | `55fb576` | 2 | +29/−1 | branch deleted 2026-11-26 |
| #50 | **merged upstream in 0.7.2** | close pack/cache JSON handles before returning | `5c2797c` | 6 | +73/−18 | branch deleted 2026-11-26 |
| #51 | open | sample device-wide VRAM peak in `kindi bench` | `ee2cdc1` | 4 | +241/−1 | |
| #52 | open | measure host memory tiers with `kindi io` | `a79cd28` | 3 | +579/−1 | |
| #53 | open | read-only Intel probe (Linux + Windows Level Zero) and loud `KINDI_DEVICE=intel` refusal | `b8d8b70` | 4 | +1,383/−1 | |
| #54 | open | GBNF + JSON-schema + token-class grammar engine | `c412b79` | 8 | +2,186/−3 | base for #61 |
| #55 | open | opt-in adaptive draft-length policy | `e880da2` | 4 | +194/−0 | tensor-core spec path only |
| #56 | open | `kindi caps` + CPU feature/tier report | `feb2cf7` | 7 | +1,836/−42 | |
| #57 | open | generated configuration reference | `feea85e` | 4 | +587/−1 | |
| #58 | **merged upstream in 0.7.2** | OpenAI-style API error envelope | `c1ca43b` | 4 | +105/−4 | branch deleted 2026-11-26 |
| #59 | open | host-side BF16 / FP8 codecs | `ec52897` | 2 | +192/−0 | |
| #60 | open | link Ollama GGUFs under readable names | `3d83926` | 2 | +376/−0 | |
| #61 | open | wire `response_format`/GBNF into the server | `3fc8428` | 12 | +2,852/−14 | stacked on #54; includes its 8-file change |
| #62 | open | stateless OpenAI Responses API endpoint | `8ba03d2` | 8 | +694/−2 | |
| #63 | open | bound queue, request rate and body size | `61a5c84` | 6 | +334/−13 | |
| #64 | open | serve the Anthropic Messages API | `39c8cba` | 8 | +641/−2 | |
| #65 | open | create/manage chat sessions over HTTP | `735b080` | 4 | +720/−4 | base for #74 |
| #66 | open | backend plugin contract and registry | `381ef95` | 16 | +1,514/−4 | base for #67-#71 |
| #67 | draft | Bonsai backend adapter | `e4996d3` | 24 | +2,066/−11 | on #66/#47 |
| #68 | draft | Gemma 4 backend adapter | `7961e86` | 19 | +2,157/−4 | on #66; test conflict with #69 |
| #69 | draft | Nemotron Lightning backend adapter | `f22530c` | 19 | +2,084/−4 | on #66; test conflict with #68 |
| #70 | draft | Nanbeige backend adapter | `7a837dc` | 19 | +1,999/−4 | on #66 |
| #71 | draft | DeepSeek V4.1 backend adapter | `c20ef01` | 19 | +1,999/−4 | on #66 |
| #72 | **merged upstream in 0.7.0** | default mode A speculation to k=1 | `535b15d` | 3 | +43/−1 | branch deleted 2026-11-26 |
| #73 | open | reproducible stock-v0.6.1 greedy parity gate | `4f8a6c8` | 6 | +11,402/−0 | 12/12 exact golden capture |
| #74 | draft | session CLI and resumable terminal chats | `c2b525b` | 6 | +1,147/−10 | on #65 |
| #75 | open | Turing (sm_75) tensor-core backend | `40a72fb` | 7 | +1,544/−16 | base for #76 |
| #76 | draft | Hadamard-4096 packs use exact TC activations | `9a999d5` | 9 | +1,714/−29 | on #75 |
| #77 | open | dense CPU+GPU tandem runtime | `f4a06b4` | 12 | +1,025/−51 | base for #78 |
| #78 | open | plan dense tandem placements with `gdn:N` and `auto` | `09c0126` | 12 | +1,356/−52 | on #77; includes its bench fix |
| #79 | open | plan-engine tandem owner and per-card VRAM budgets | `32acc12` | 19 | +2,977/−89 | on #78; head lacks `09c0126` |


Paths and lines are GitHub's PR diff against `main`; a stacked PR's count includes its base
(#61 includes #54's 8-file change; #67 includes #66 and #47; #68-#71 include #66; #74
includes #65; #76 includes #75; #78 includes #77; #79 includes #78). `mergeable: clean` only
means the diff applies; it is not review or a merge recommendation. #68 and #69 each assert
that only their own adapter is registered, so both tests cannot pass in one tree. #79 was cut
before #78's latest `09c0126` bench fix and needs a rebase after #78. #37 is external, targets
`dce89df`, and is dirty; it is not merge-ready.

**Covered at path level (94 of 897).** The union now includes the backend contract/registry
(#66) and all five adapters (#67-#71); the OpenAI error envelope (#58), grammar wiring
(#61), Responses API (#62), admission bounds (#63), Anthropic Messages (#64) and HTTP
sessions (#65); mode A k=1 (#72), the stock parity gate (#73), Turing TC and its HP default
(#75/#76), and dense tandem runtime/planner/VRAM (#77-#79). It also includes the earlier
runtime/tooling batch (#47-#60). Draft or stacked status still applies to each.

**Not covered (803 changed paths).** 606 docs, 92 tests, 37 `kindi/` paths, 31 tools and
37 other paths. Of the 86 changed `kindi/` paths, 49 are proposed and 37 are not; of 616
changed docs, only 10 are. The gap table below is feature-level, not a claim that every
uncovered file is independent work.

| workstream | not covered by any PR | recorded evidence | why it is still fork-only |
|---|---|---|---|
| Planner, autotune, calibration and support matrix | `kindi/plan.py`, `autotune.py`, `ltfit.py`, `calib.py`, `calibrate.py`, `catalog.py`, `cascade.py`, `profiles.py`, `support_matrix.py`, `kld.py` | `test_plan.py`/`test_autotune.py`; 27B 24K peak 6,091 MiB; the `>=20 s` calibration clause; generated support matrix | #77-#79 add tandem placement and VRAM budgets inside the engine, not the `kindi plan`/`autotune` CLIs or the generated matrix; the planner contract needs maintainer design feedback |
| Native family engines and speculators | `kindi/dsv41*`, `gemma4*`, `lightning*`, `nanbeige*`, `mtp.py`, `mtp_heads.py` | family tests, CLI/server validation, Lightning GPU gate | #67-#71 add the adapter boundary only; packs are absent or corrupt, and each engine is a large PR on its own |
| MoE expert cache and cold tier | `kindi/moe.py`, `moe_compat.py`, `moe_tandem.py`, `expert_cache.py`, `expert_chunk.py`, `cold_experts.py` | `test_expert_cache.py`/`test_cold_experts.py`; prefetch, slots and byte accounting | unit-tested only: no larger-than-RAM pack, GPU run or tok/s claim |
| Kernels outside the Turing PRs | `kindi/chunk.cu`, `gemma4.cu`, `gemma4_fp8.cu`, `lightning.cu`, `tcf.cu` | multi-ISA dispatch, FP8 `mma.sync` tests, Q2_0 expert-lane gate | #75/#76 cover Turing TC; no AVX-512 host, real FP8 model or Blackwell run, and the Q2 lane is not wired |
| Speculation and quality harnesses | `tools/verify_matrix.py`, `tools/spec_ab.py`, `tools/mtp_smoke.py`, `tools/check_claims.py`, coverage/perf/secret/quality gates | `verify --spec`/`bench --spec`, a 12/12 byte-identical A/B, the full test suite, the 48-gate claims registry | #72 covers only the k=1 default and #73 only stock parity; these harnesses depend on model packs and repo-specific baselines |
| Remaining server/API breadth | `kindi/server.py` is touched, but `/metrics`, the JSON access log, route-level 404/422 and the remaining request fields have no PR; session CLI is draft #74 | `test_server*`, session tests; bounded queue/429, rate limit, body caps | #58/#61-#65 split the API surface, and #74 is still a draft; the route-level work is not proposed |
| Release/docs surface | `kindi/__init__.py`, `container.py`, `convert.py`, both installers, the archive builder, 606 docs and 92 tests | `0.7.0-fork` identity, container smoke, release checklist | depends on the code PRs; docs-only PRs would conflict heavily |

**Live status, re-checked 2026-11-25 against the GitHub API** (not from a saved note):

```sh
curl -s "https://api.github.com/repos/ahtx/kindi/pulls?state=open&per_page=100"    # 34 open, 33 from this fork, 7 drafts
curl -s "https://api.github.com/repos/ahtx/kindi/pulls?state=closed&per_page=100"  # 9 closed, 0 merged (four of them this fork's)
curl -s "https://api.github.com/repos/atimelessrage/kindi/pulls?state=all"         # the fork itself: 1 PR, closed draft
curl -s "https://api.github.com/repos/ahtx/kindi/releases/latest"                  # Kindi 0.7.2, published 2026-11-25T02:05:13Z
```

So the state is **33 open PRs from this fork (#47-#79), 7 drafts, 0 merged**: GitHub records no merged PR
at all. Four closed ones are this fork's, and two of those are why 0.7.2 exists - #50 (`load_json`) and #58
(the OpenAI error body) were taken into the release as the two commits after `a2eebdd`, with the PRs closed
rather than merged (`merged_at` is null on all 43). `gh` is not installed on this
host, which is why the counts above come from the REST API directly. The 2026-11-24 rebase pass pushed
31 branches onto `v0.7.1` on GitHub, #47 and #48 are in the release by content, and a merge rehearsal on
`1cb59d2` found a 14-PR conflict-free foundation.

**Ahead with no pull request at all (measured at `d58dbf0`).** The PR branches are snapshots of the
pre-0.6/0.7 proposal line, so they carry none of this fork's work since the release:

```sh
git rev-list --count v0.7.1..HEAD --not $(git for-each-ref --format='%(refname:short)' 'refs/heads/pr/*')
# 800 commits since v0.7.1, 0 of them reachable from any pr/* branch
git diff --name-only v0.7.1..HEAD | sort > mine.txt                       # 1079 changed files
for b in $(git for-each-ref --format='%(refname:short)' 'refs/heads/pr/*'); do
  git diff --name-only "v0.7.1...$b"; done | sort -u > pr.txt             # 113 files, the PRs' whole footprint
comm -23 mine.txt pr.txt | wc -l                                          # 989 changed files
```

The gap is roughly nine-tenths documentation and tests, with the rest in `kindi/`, `tools/`, root files, the
bridge, CI and the container files. The PRs touch **113 files in the PR footprint (90 of the 1,079 changed files)** - under a tenth of the final diff - and **989 changed files outside the PR footprint**; the substance of what is unproposed is the table above plus everything landed since the
release: the backend registry and its six adapters (REQ-0019 T4.1-T4.4, including the `llamacpp` wildcard), the
Anthropic `/v1/messages` endpoint (REQ-0028) and the dialect-parity `kindi selftest`, the Arc A770 probes and the
four-rows-per-work-item packed GEMV (REQ-0020 M1-M2, **1.357x** at 4096x8192), the Ternary Bonsai 2.5 27B intake
and its CPU gate, the constrained-mask trie-walk memo and accepted-character skip (REQ-0027, REQ-0030), the
llama.cpp serving boundary, `kindi verify --spec` / `bench --spec` (REQ-0025/0026), and the claims/quality/secret
gates. No PR proposes them today; the backends, Anthropic and the Arc probes are the readiest to propose as small
PRs with their own tests, and the rest either depends on unavailable hardware or would conflict heavily with the
open branches.

§4.3 lists the work that is not verified at all. This table lists only fork work with recorded
tests or measurements that no PR proposes; it is an inventory of what could be proposed next,
not a promise that each item should be.

## Historical: 0.8.0 gaps and unverified rows

The rows below §4.1 are the 0.6.1-era measurements they name and were not re-run against 0.8.0 (no
CUDA device, no 0.8.0 engine packs, one card). §4.0 is the 0.8.0-specific answer: what the release
carries that this fork deliberately does not.

### 4.0 What 0.8.0 carries that this fork does not (2026-11-29, read not run)

| item | upstream 0.8.0 | here | consequence / closure |
|---|---|---|---|
| `kindi/reference-bonsai25-27b.json` | the 27B MTP reference manifest, shipped with the release | deleted in `79605dd`; the same reference lives in the pack's `mtp_blk64.npz` sidecar, and `tests/test_bonsai25_mtp.py` asserts the file stays absent | the only `--diff-filter=D` hit; no behaviour lost here, but upstream tooling that reads that path would not find it |
| `vram.py`'s device matching | `Monitor` + `visible_buses`, matching cards by PCI bus id | the fork's monitor is kept (tested, injectable sampler, `CUDA_VISIBLE_DEVICES` mapping); the bus-id variant is recorded as a comment at `kindi/vram.py:12-15` | a card whose ordinal renumbers under `CUDA_VISIBLE_DEVICES` is matched by the env map instead of the bus id; porting the match needs a two-card host |
| `tc_turing.py` | `KINDI_TURING` reusing `tc.cu`/`tca.cu` | the fork's own sibling module + `tc_turing.cu`; upstream's is ported as `kindi/tc_turing_upstream.py` behind `KINDI_TURING_BACKEND=upstream`, **off by default** | both paths are contract-tested and neither is executed here (no sm_75 card); a Turing host decides |
| `tp.py` | import reorder and a `kv_mode` removal | the fork's `tp.py` kept in full - upstream's edit removes a mode the fork still serves | none observed; `kv_mode` still works here |

### 4.1 Worse than the simpler path (measured; not a regression against stock)

Re-derived at the committed baseline `ee2ba46` (2026-11-20) against official `v0.6.1` (`7fececb`,
published 2026-11-16), with `v0.6.0` (`179710c`) and the shared base `dce89df` kept for the release
ancestry. The 2026-11-21 checkpoint (`e57f6bd`) is test/runtime work and does not re-run these rows. These figures are the committed tree's, not the working tree's. The speed and quality
measurements were taken at `60a039b`; the seven later commits add the release integration, evidence,
claims and VRAM controls, not a re-run of the benchmark matrix. The 2026-11-19 analysis was taken at
`3fed704` (666 commits, 827 files, `+107,317/−1,370`). The
title folds three different questions together, so they are separate below; each row ends with what
would move it, and the linked benchmark pages and `docs/MTP.md` hold the dated runs behind them.

**The short answer.** Nothing upstream is deleted or unported: every file of `v0.6.1` is still present
(`git diff --diff-filter=D --name-only v0.6.1..39f9768` is empty), and the release's two code changes are
in `f934a55`. The official release publishes `0.6.1-cuda`, `0.6.1-rocm6` and `0.6.1-rocm7` plus the
source and installer hashes. This fork now prepares its own `0.7.0-fork` package, installer and
container tags, explicitly marked as a fork release rather than official 0.6.1. What remains
open is **evidence**: measurements that need weights, a
second card, another ISA or a clean Windows box. The only measured regression against the simpler path
is mode A speculation at an explicit k=4, and it is no longer the default (mode A now defaults to k=1); the other §4.1 rows are deliberate trade-offs.

### 4.1b. Worse than the simpler path (measured rows)

| surface | measured here | why it stays | what would move it |
|---|---|---|---|
| Mode A at explicit `KINDI_SPEC_K=4` (opt-in; the default is now k=1) | **0.66x** at k=4 on the 2B / RTX 4060 Ti at 24K: 361.2/363.7 tok/s plain vs 236.9/239.6 with the head, 378 of 1,680 drafted tokens accepted (22.5%); forcing the guard on from position 0 gives 230.9/247.2/246.6. At the current default k=1 it measured 1.12–1.13x at 512/24K and 1.01x at 8K, and a live default-path check passed 4/4, 160/160 tokens | the head's graph had not built since 0.5.0 (fixed in `f934a55`; details in `docs/MTP.md`), and the old k=4 setting loses: the first guard windows are speculation windows, so a short reply pays the loss first | the current default follows the winning k=1 row; k=4 stays opt-in for measurement. `docs/MTP.md` |
| Tandem CPU+GPU split on one card | 24K decode **~8 vs ~31–34 tok/s** against the equivalent full-GPU rows; step-0 is 17.6 ms/token of head plus 3.09 ms of boundary transfer, ahead of any worker thread | it is a **memory** feature: a 49,152-token request keeps all 49,152 where the unsplit plan engine reduces to 30,976 | a second card or a much faster CPU head, not a code fix; `docs/benchmarks/2026-11-17-i7-8086k-rtx4060ti-tandem-9b/RESULTS.md` |
| 9B tandem `gdn:8` / `gdn:16` | saves **486–488 MiB** for 2.8–3.0x decode, or **872–874 MiB** for 4.5–4.6x, flat from 8K to 131,072, while full GPU already holds every request at 5,149 MiB peak | buys headroom, never context; the 27B is the only pack here that needs the split | a pack that does not fit full-GPU; otherwise no split |
| FP8 E4M3 K/V (`KINDI_KV=fp8`) | KLD **2.48e-06** (2K) / **2.80e-06** (8K), ~9–14x q8_0, verify 3/4, same cache size as q8_0 (8.5 bits/value) | experimental opt-in, never a default | a lossless 8-bit format; keep it off otherwise |
| Recursive GBNF (`KINDI_GBNF_MAX_DEPTH`) | opt-in and bounded: llama.cpp's `json.gbnf` reaches array nesting 2 inside the 20,000-state cap, and depth 7 is 398,268 states; `json_schema` is the unbounded path | exact expansion is what keeps the accepted language honest (the old rule cache was 20x smaller by widening it) | shared states or a token-class mask (REQ-0027) |

### 4.2 Missing vs official 0.6.1 (that baseline; the 0.7.x additions are in the historical sections above)

| item | official release | here | consequence / closure |
|---|---|---|---|
| Version identity | `0.6.1`; `install.sh` sha256 `31c4a860…` | committed at `ee2ba46`: `kindi/__init__.py`, both installers and the image tags say `0.7.0-fork`; `install.sh` pins the fork source archive hash | a fork release, not an engine change; the bundle is prepared but not published (`docs/MANUAL-HELP-NEEDED.md`, `docs/RELEASE-CHECKLIST.md`) |
| Container packaging | `ghcr.io/ahtx/kindi:0.6.1-cuda`, `0.6.1-rocm6`, `0.6.1-rocm7`; compose/Docker docs updated | the fork's compose files and three Dockerfiles name `0.7.0-fork` tags under `ghcr.io/atimelessrage/kindi`; the Python 3.6 blocker is fixed and the rebuilt local CUDA image (`sha256:b08916d7…`, Python 3.6.9) passes the **unmodified-image** `/health` (200) and one chat (200 in 0.2337 s), with GPU passthrough and the 2B pack load; `/health` still reports `commit: null` from the `kindi/COMMIT` placeholder | no fork images are published; the local smoke is not an official 0.6.1 image-parity claim (`docs/RELEASE-CHECKLIST.md`) |
| Upstream code | `kindi/mtp.py`'s `hp` argument and `kindi/spec.py`'s graph diagnostic | both ported in `f934a55`; the remaining v0.6.1 changes are version strings, docs, `compose.yaml`, the Dockerfiles and install scripts | nothing to port; no file of the `v0.6.1` tree is missing here |
| Not-behind-stock absences | stock lacks them too | dense standard-attention llama/qwen engines; an image projector (an image part is an enveloped 400); the llama.cpp proxy (REQ-0019 T4.4) and real concurrency (T4.5), whose positioning is an open maintainer call (MANUAL-HELP §6); Metal | listed so "missing" is not read as "behind stock" |
| MoE expert-cache tandem | stock had no such path | **not a backend**: `kindi/expert_cache.py` is a model-free slot/LRU prototype, with no router, pack, GPU copy path or measured inference (`docs/MOE-TANDEM.md`). The 2026-11-19 Q2_0 CPU expert-lane gate is bit-identical to `lt_mv_q2`/`lt_mv_q2_down` (0 differing elements with device-resident or host-mapped weights), but the CPU expert is **2.395 ms**, against **0.783 ms** for the copy lane (**3.06x** faster) and **0.662 ms** for the engine's direct host-mapped GPU read (**3.62x** faster than the CPU lane; **1.18x** faster than the copy lane), and the lane is not wired into `lightning.Engine`, but the mixed card/CPU combine contract is implemented: `Q2Matrix.partials`, `lt_mv_q2_down_parts`, `lt_q2_shared_parts` and `lt_q2_combine` match `lt_mv_q2_down` bit for bit in the synthetic combine gate (**0 differing elements**); no Lightning pack exists here, so there is no model row | Raon-1 mini R0 reference goldens or the Gemma 4 26B contract; the host-mapped GPU read wins on this host, so the CPU lane is not the default. `docs/benchmarks/2026-11-19-i7-8086k-rtx4060ti-q2-expert-lane/`; combine evidence `docs/benchmarks/2026-11-19-i7-8086k-rtx4060ti-q2-combine/` |

### 4.3 Unverified (in the tree, no recorded run)

| # | surface | why there is no run here | what closes it |
|---|---|---|---|
| 1 | DeepSeek V4.1 Flash backend | shards and gate data are not on this host | weights + `kindi verify` on the 4060 Ti |
| 2 | DSpine drafter | no dspine profile or weights; `kindi verify --spec dspine` exits non-zero when the drafter does not attach | `docs/MANUAL-HELP-NEEDED.md` §7 |
| 3 | Nanbeige 4.3 33B | the served GGUF is corrupt (full size, wrong sha256, NUL-garbled tensor names) | a fixed upload, or bartowski's quant with regenerated references (MANUAL-HELP §1) |
| 4 | Gemma 4 E4B pack | pack not on this host | download, then the adapter's GPU gate (MANUAL-HELP) |
| 5 | Structured output on the non-dense families (Gemma 4, Lightning, Nanbeige) | all four families pass the CPU end-to-end gate, but only the dense 2B has had the GPU grammar gate; Lightning's GPU verify/bench gate is closed (5 exact + 7 ties, 0 fail; read 788.3–821.3, write 165.96–167.41 tok/s at ctx 8192; `docs/benchmarks/2026-11-16-i7-8086k-rtx4060ti-lightning-30b/RESULTS.md`) | the same grammar gate that closed for the dense 2B, on each family's GPU path |
| 6 | `install.ps1` complete install | a real run on 2026-11-17 covered PC checks, rootfs download with a SHA256SUMS match, `wsl --import`, systemd, the GPU check and the Start-menu/uninstall entries (94 s); Docker integration, the model download and a served request were skipped | a clean box with Docker; then `/health` and one chat completion |
| 7 | `kindi autotune` two-card and MoE candidates | one card and no Lightning pack; `tp-2-*` and `dcache-*` are unit-tested only | a second card and a Lightning pack; a placement-changing winner still needs `kindi verify` |
| 8 | Dory 1.0 4B (looped normalized-GPT, the fork's newest intake) | `kindi/dory.py` and `tests/test_dory.py` cover metadata, the virtual layer plan and the refusal; there is no converter, nGPT sublayer, looped engine, pack or catalog row; the fork's Arc K-quant reference is **3/4 at k=1 and 3/4 at k=2**, while #99's NumPy-only host path is **15/32 on p4**, so the 4/4 gate is open. Intake is PR **#98**; the reference is draft PR **#99** | an engine, then `kindi verify` on the released pack at k=1-4 (`docs/DORY.md` is the acceptance contract) |
| 8 | Five legacy cards, Arc A770, Intel iGPU | no physical cards (the A770 is in transit); iGPU G1+ needs an 11th-gen+ iGPU and oneAPI | MANUAL-HELP §4 |
| 9 | AVX-512 / AMX CPU kernels | no host can compile or verify; the 2026-11-09 draft stays archived and `kindi caps` reports the flags only | an AVX-512 host, then kernels and tests |
| 10 | Calibration's `>=20 s` startup clause | NVIDIA tuning is 0.2 s; the clause needs HIP | a HIP rig |
| 11 | PQ2_0 / Q2_0 4B/9B/27B import | only the 2B variants are on this host | MANUAL-HELP §2 downloads |
| 12 | Arbitrary-draft-GGUF speculation | generalized harness not built | that harness's gate |
| 13 | Two-card TP and mixed-card pairs | one card only | a second card, same or mixed vendor |
| 14 | GPU CI (the agreed-cards gate) | hand-run and hand-recorded; the runner is not registered | the runner registration in `docs/CI.md` §5.1 |
| 15 | Q2_0 CPU expert lane in a running Lightning layer | the per-expert gate is exact and the mixed card/CPU combine contract is implemented (0 differing elements in the synthetic gate), but no `kindi_lightning` pack exists here and the lane is not wired into the engine | a clean Lightning pack, Engine wiring, then `kindi verify` 4/4 and decode tok/s with the lane enabled |

### 4.4 Deliberate divergences (not defects)

| divergence | why |
|---|---|
| `presence_penalty` stays a config float key (upstream moved validation to the server; config defaults and `profiles.py` still read it) | local coherence; documented in the merge commit |
| Server stats keep the fork's superset keys; `/health` unions both queue views and `drafting` | documented merge resolution |
| Installer pins the fork's `0.7.0-fork` source archive | the archive is built locally and is not uploaded yet; the official v0.6.1 tarball (`kindi-0.6.1.tar.gz`, 2,013,311 bytes, sha256 `63f20abf…`) remains upstream's, so a fork installer release remains a release-owner step |
| Turn-save entries' stored rows live under different keys than `Turns` blocks | cosmetic; no upstream rows are read by this fork |
| The fork's version is `0.7.0-fork`, not official `0.6.1` | a fork release must not claim the official patch version without an official artifact; the `-fork` suffix, fork registry and fork release URLs keep it distinct |

### 4.5 The measurements that would change the ranking

In order of how much of this table they would move: a **second card** (two-card TP, mixed cards, the
autotune `tp-2-*` rows, tandem-vs-GPU on a pair), **weights** (a clean Nanbeige upload, DeepSeek shards,
Gemma 4 E4B, the DSpine profile, a Raon/Gemma MoE pack), an **AVX-512 host** (the CPU half tops out at AVX2
today) and a **HIP or Metal rig** (the calibration clause and a non-CUDA backend). None is addressable from
this machine, which is why `docs/MANUAL-HELP-NEEDED.md` lists them as owner actions rather than planned work.
The same-settings A/B is no longer on that list: §4.6 records it on the 2B and 9B. The
controlled 9B CPU/tandem pair in §3 is a placement correction, not a stock A/B.

### 4.6 Historical same-settings A/B against official v0.6.1 (2026-11-17; kept as the record)

The comparison is no longer only code-level. Stock `v0.6.1` (`7fececb`, extracted with
`git archive v0.6.1`, not the release tarball or a container image) and this tree at
`a79137f` ran `kindi bench` on the same 2B and 9B packs, on the same RTX 4060 Ti, at
`--ctx 8192`. Both sides used the plain engine and the exact head: stock has no plan
engine, so the fork used its plain path (`KINDI_TP=0`) and `--split-at off`, and no
tensor-core, speculation, tandem or cache setting was enabled on either side. Stock
still needs the native-Windows `libcuda.so.1` -> `nvcuda.dll` loader shim recorded on
the earlier stock page; it changes no engine path.

Five interleaved passes per cell, medians (tok/s), except the 9B prompt-reading
cells marked `‡`, which are the 20-pass 2026-11-18 recheck:

| model | engine | prompt reading | gen @100 | @2,000 | @8,000 |
|---|---|---:|---:|---:|---:|
| 2B | stock v0.6.1 | 215.5 | 180.5 | 182.9 | 176.4 |
| 2B | this fork | 211.1 | 178.8 | 179.9 | 178.6 |
| 9B | stock v0.6.1 | 70.7 `‡` | 83.8 | 81.3 | 77.4 |
| 9B | this fork | 75.7 `‡` | 81.7 | 81.5 | 77.2 |

Decode is the same on both models: every fork median is within 2.6% of stock's, and
the five-pass ranges overlap (the 2B at position 8,000 is 176.4 with a 148.2-182.1
range against 178.6 with 174.0-180.9). The 2B prompt-reading cell is still not
resolved: 215.5 and 211.1 with overlapping ranges. The 9B five-pass values were
**83.9** stock and **72.4** fork; their ranges overlapped (stock 52.0-92.7, fork
56.2-89.7), and the gap did not reproduce. The `‡` recheck used 20 fresh-process
passes per side with alternating order: 70.7 stock vs 75.7 fork, a paired
stock-minus-fork median of **-1.4 tok/s**, a 95% bootstrap interval spanning zero,
and an exact sign test of **p = 0.648**. The read window is a sub-second, 20-token
burst; 50 ms telemetry found it mostly in P5/P8 at low clock/power, while generation
reached the boost clock, and the second run in each pair was faster on median. The
9B prompt-reading gap is therefore **closed as noise**; no reading difference is
claimed. Details and the 40 clock logs are in the recheck page.

The fork's **default tensor-core plan path** was measured separately on the same two
packs at the same context. This is a **different configuration, not a same-settings
row**: stock has no plan engine or tensor-core path, and the fork used
`KINDI_TC=1 KINDI_TP=1 KINDI_FD=1 KINDI_ATT_TC=1 KINDI_TC_TMAX=4`, its q8_0 K/V
default and the exact head; the 9B automatically selects `KINDI_TC_HP=1` for its
Hadamard-4096 pack. No speculation, tandem, cache or split request was enabled. Five
interleaved passes per model (2026-11-18):

| model | engine | prompt reading | gen @100 | @2,000 | @8,000 |
|---|---|---:|---:|---:|---:|
| 2B | stock v0.6.1 (reference, 2026-11-17) | 215.5 | 180.5 | 182.9 | 176.4 |
| 2B | **this fork, tc plan - different configuration** | 484.9 | 354.9 | 333.8 | 331.0 |
| 9B | stock v0.6.1 (reference, 2026-11-17) | 83.9 | 83.8 | 81.3 | 77.4 |
| 9B | **this fork, tc plan - different configuration** | 137.2 | 118.3 | 115.2 | 111.8 |

These are absolute rates for the TC path against the same bench cells, not a
controlled estimate of what tensor cores or the plan engine change; the fork's plain
rows above are the controlled comparison. The stock rows are repeated from the
table above, not re-run in the TC capture; the stock 9B reading reference is the
five-pass value, while the same-settings row above is the 20-pass recheck. Ranges
and per-run records are in the TC benchmark page.

The same-settings rows above do not measure the fork's plan engine or tensor cores;
the separate TC rows do, but they are intentionally not presented as same-settings
numbers. Neither table measures speculation, tandem, server/cache paths or token
exactness; the separate token-golden gate is §4.7. Evidence:
`docs/benchmarks/2026-11-17-i7-8086k-rtx4060ti-ab-0.6.1/RESULTS.md` (20 logs, 10 fork
JSONs, `summarize.py` -> `ab.json`),
`docs/benchmarks/2026-11-18-i7-8086k-rtx4060ti-fork-tc-vs-stock/RESULTS.md` (10 logs,
JSONs, `summary.json`) and
`docs/benchmarks/2026-11-18-i7-8086k-rtx4060ti-9b-reading/RESULTS.md` (40 logs, 40
clock CSVs, `summary.json`, `runs.json`).

### 4.7 Token-exact stock goldens (2026-11-20)

§4.6 measures speed, not token identity. The separate
[stock-parity page](docs/benchmarks/2026-11-20-i7-8086k-rtx4060ti-stock-parity/RESULTS.md)
pins official v0.6.1 greedy token ids for the 2B and 9B at three prefix lengths,
with the fixed prompt ids in `prompts.json` and the official outputs in
`goldens.json`. The gate is one command:

```sh
python tools/stock_parity.py --check
```

It verifies the local `v0.6.1` tag, extracts the stock tree from it, runs both
trees, exits non-zero on the first differing token, and refreshes the tracked
`parity-report.json`. The captured run is **12/12 exact**. The page records the plain-engine/exact-head settings and the
limits; it makes no speed claim and does not replace the §4.6 A/B.

## Historical: model and hardware status

**Rig.** i7-8086K (6 cores / 12 threads), RTX 4060 Ti 8 GB with the full **BAR1 8192 MiB**
window, 2026-11-18. Every engine measurement in §3 and §4 was taken on that card. An Arc A770 16 GB was
installed on 2026-11-25 and is used for the OpenCL/Level Zero probes only (no engine run, no support claim);
the legacy cards and the Intel iGPU rows below still have no physical run.

**Small MoEs (2026-11-14, `kindi/moe_compat.py` + `kindi/cascade.py`).**
Recognition-only, not backends: tool routing for Nemotron Cascade 2 30B-A3B
(converter/validator: header + exact F32/Q5_0/Q8_0/Q4_K dequant + hardened
pinned-reference gate; GPU K-quant kernels pending), Gemma 4 26B-A4B
(E4B-only today), Qwen3-Coder-30B-A3B, Qwen3.6-35B-A3B, North Mini Code 1.0,
and Recursive Flint 40B. Full table: `docs/ROADMAP.md` (Small-MoE
compatibility). No catalog/installer/support-matrix entry before a pinned
reference + token-exact `kindi verify`.

**Legacy cards.** Installer/profile routing verified with fake-GPU tests for
P4000 (`pascal8`), P106-100 (single 2B/4B/9B, dual 27B), M4000/M5000
(`maxwell`), and RTX 4000 (`turing`, TC profile). Rig sessions now cover
M5000 and RTX 4000 Turing (`docs/OLD-CARD-RIG.md`); **no physical run** on
any of the five cards, so no new performance claim. Intel Arc: the A770 16 GB
is installed, M0 audit and M1 qualification are done and M2 has the Level
Zero/OpenCL probes, still with no engine run (`docs/INTEL-ARC.md`, REQ-0020); Intel iGPU tandem
investigation complete with G0 implementation (`docs/INTEL-IGPU-TANDEM.md`,
REQ-0021). Mixed-card pairs: same-vendor layout implemented, GPU-unverified
(`docs/MIXED-CARD-ROADMAP.md`).

**Speculation.** 2B drafter pays on the 27B (1.56x at 8K), does not pay on
the 9B (0.98x) or the 4B (0.88x), and does not fit at 24K on 8 GB — all
measured, not assumed (`docs/MTP.md`). The adaptive draft-policy controller
(REQ-0015) is now gated on both sizes: 2B +15.8% (368.4 vs 318.2 tok/s) and
27B parity (40.1 vs 40.1 tok/s), exactness identical in both. The generalized
arbitrary-draft-GGUF harness stays a separate gate.

## Historical: evidence index

- §1's git commands (`git merge-base --is-ancestor`, `rev-list --count`,
  `diff --shortstat`, `diff --diff-filter=D`, `ls-tree`, `ls-files`).
- Latest release check (2026-11-25): GitHub `/repos/ahtx/kindi/releases/latest` -> [`v0.7.2`](https://github.com/ahtx/kindi/releases/tag/v0.7.2),
  published 2026-11-25T02:05:13Z, tag object `787f63a` peeled to `22af8d4`; `git rev-list --count d58dbf0..v0.7.2` -> 3
  and `git diff --name-only v0.7.1 v0.7.2 | wc -l` -> 26. The 2026-11-22 check of `v0.6.1` (published
  2026-11-16T21:49:20Z, `git ls-remote origin refs/heads/main` -> `7fececb`) stays as the record.
- The 0.7.2 port itself (`d58dbf0`): all 26 files' changes are in the tree - `kindi/lora.py`, the `dot8h` /
  `k_lora` / `k_lora2` kernels, the `a`-row fold in `Engine.load_lora`, the chunk/cache fingerprint, the config key
  and `--lora`, the `/health` field and the engines' refusals, plus one OpenAI error body in `kindi/route.py`,
  `kindi/server.py` and `kindi/oai.py`. `load_json` was already here (zero `json.load(open(` in `kindi/*.py`), and
  `kindi/apierr.py` is folded into the existing `kindi/api/errors.py` instead of sitting beside it. The kernels
  compiled but have not run: this host has no CUDA device.
- Counts at reported baseline `39f9768`: **683 commits**, **897 files**, `+127,213/−1,417`, **998 tracked files**,
  **28 numbered requirements**, zero file deletions (`git rev-list`, `git diff --shortstat`,
  `git diff --diff-filter=D`, `git ls-tree`). The code baseline `66eebd3` is 678 commits / +127,084;
  the five later commits are docs-only (net 4 files, +180/−51).
- Upstream PR status (2026-11-25, GitHub API): **34 open** (#37, #47-#79), **33 from this fork**, **7 drafts**
  (#67-#71, #74, #76) and **0 merged**; **9 closed**, four of them this fork's - #50 and #58 are the two whose
  content the maintainer took into 0.7.2 as commits, and both were closed rather than merged (`merged_at` null on
  all 43 PRs); the fork's own repository has 1 PR, a closed draft. `gh` is absent on this host, so these come from the REST endpoints quoted in §3a.
- Upstream PR status (2026-11-22, GitHub API, historical): **34 open** (#37, #47-#79): **27 non-draft and
  7 draft** (#67-#71, #74, #76), **33 `mergeable: clean`** and external #37 `dirty`. All target
  `7fececb` except #37 (`JohnUzoka/kindi`, base `dce89df`, not merge-ready). The union is **122 unique
  paths**: **94 of the 897 changed paths** (49 of 86 `kindi/` paths), 28 paths outside the delta and 54 shared;
  **803 changed paths are not proposed** (606 docs, 92 tests, 37 `kindi/`, 31 tools, 37 other).
  Stacks: #61 on #54, #67 on #66/#47, #68-#71 on #66, #74 on #65, #76 on #75, #78 on #77 and
  #79 on #78; #79 was cut before #78's `09c0126` bench fix. #68 and #69 each assert only their
  own adapter is registered, so both tests cannot pass in one tree. All 33 fork PR titles carry the
  CLA 1.1 statement; external #37 does not. There are **0 CI check runs** and no maintainer review. Per-commit author/committer is
  `Kindi Maintainers <noreply@kindi.invalid>`.
- Container smoke status (2026-11-20): the rebuilt `kindi:0.7.0-fork` image
  (`sha256:b08916d7…`, Python 3.6.9) passes the **unmodified-image** smoke on the RTX 4060 Ti:
  `/health` 200, one non-streaming chat 200 in **0.2337 s**, GPU passthrough and 2B pack load
  passed. The Python 3.6 blocker is fixed; no image has been published and `/health` still reports
  `commit: null` from the `kindi/COMMIT` placeholder. Evidence:
  `docs/benchmarks/2026-11-20-i7-8086k-rtx4060ti-container-smoke/RESULTS.md`.
- Focused checks at this refresh: `python tools/check_claims.py` (47 gates / 372 numbers),
  `python -m pytest -q tests/test_claims.py` (19 passed).
- Full suite at `d58dbf0` (2026-11-25, after the 0.7.2 port): **1,673 passed, 47 skipped, 0 failed** - the
  12 device-free `tests/test_lora.py` cases plus the `check_messages` case, and the two generated-file drifts
  the first run found (`kindi.conf.example`'s `lora` key, the reference's line numbers) fixed.
- Full suite at `f3a1d23` (2026-11-25, after the previous refresh): **1,661 passed, 47 skipped, 0 failed**. The tree one
  commit earlier read 1,657 passed / 47 skipped / 2 failed, both failures `tests/test_claims.py` refusing the
  then-untracked Arc evidence; the two tests added for the new checker ops account for the difference.
- Full suite before that: **1,420 passed, 28 skipped, 0 failed** (recorded at
  `ee2ba46`); the earlier **1,391** at `60a039b` and **1,357** at
  `f75253b` + `84b6686` are historical. On 2026-11-21 `config_reference --check` was stale
  (missing `KINDI_TANDEM_HEAD_SPLIT`); after regeneration, `tests/test_config_reference.py` is
  **8 passed**. Generated-artifact checks (`project_memory --check`, `config_reference --check`,
  `support_matrix --check`) clean.
- Claims registry and procedure: `docs/claims/README.md`, `docs/claims/REGISTRY.json`.
- Requirement evidence: `docs/development/REQUIREMENTS-HISTORY.md`; live handoff and leases:
  `AGENTS.md`, `docs/development/AGENTS-HISTORY.md`.
- Benchmark pages linked from §3, §4.2 and §4.6 (each tracked under `docs/benchmarks/`).
- GPU evidence that is gitignored: `bench-logs/req0015-gate-27b/` (draft-policy 27B gate),
  `bench-logs/convert-4b-verify/` (4B provenance).
