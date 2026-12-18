# Cline audit triage (2026-11-28, report `Cline_ReviewAudit_202611281427.txt`)

Reviewed at `fcc818d` (3 commits behind this branch's tip at triage time); line
numbers below are triage-time. Every finding was re-checked against the code, not
the report's prose. Verdicts: **fixed** (this branch), **closed** (false positive
or already handled, with the reason), **deferred** (real but not safely fixable
here: needs a GPU, a C compiler, or a bigger blast radius than a review pass).

## Standing performance corrections (read before filing a perf finding)

These four numbers have now been re-reported by more than one external audit. They are measured,
not assumptions; do not reopen them without a new A/B on the same card.

- **The Arc 27B step does not spend ~200 ms in launch overhead.** The premise was 1,959 enqueues
  x 0.1 ms. A submit measures **0.0147 ms**; the step spends **22.4 ms** in submits and 19.7 ms in
  GEMV argument setup, so 1,959 enqueues are ~28.8 ms, not 85% of a 233.7 ms step. The
  nesting-aware exclusive profile totals 224.6 ms.
- **`pack_gemv_persist` is not a step win.** Grouping each layer phase's same-input GEMVs was
  built and measured: 27B **241.70 -> 330.63 ms/step (+36.8%)**, 2B 65.82 -> 75.96 (+15.4%),
  token-exact, then reverted. A whole-step work list cannot exist because every layer folds its
  own input. Fewer submits are worth ~6.3 ms against ~95 ms more device time.
- **58.5 / 61.5 / 46.4 ms are inclusive phase timers, not exclusive costs.** Exclusive:
  `_norm_fold` **9.0 ms**, `_gdn_delta` **5.2 ms**, `_attn` **22.5 ms**. K1/K5/K6 and the K7-K10
  attention path already exist on the device; device attention is opt-in because the fused path
  loses at long context.
- **MTP `0.213x` is the acceptance-derived model `E[1+a]/(k+1)`, not a wall-clock speedup.**
  There is no verify loop. k=4 acceptance is 13/162 (8.0%), k=2 is 6.9% / 8.6%, int8 accepts
  11/162 (a 0.85 share of q40), and 16/45 is row identity, not a 35.5% acceptance rate.

## Blockers

| # | finding | verdict |
|---|---|---|
| B1 | pinned-mem leak on init failure (engine.py:308) | **fixed**: the upload window (298-306) is wrapped in try/except that frees the pinned pool and re-raises. Untestable on this host (no GPU); success path is byte-identical. |
| B2 | `_Slot.owner` race (cache.py) | **closed**: all callers run on the server's serialized paths; attribute swap is atomic under the GIL; the worker holds a local `st` ref so no use-after-free. Adding locks around `pending()`/`idle()` could stall the request path on a 0.6 s copy - worse. |
| B3 | unchecked CUDA errors | **deferred**: needs a GPU to verify; a `KC_CHECK` retrofit across .cu files is a bigger blast radius than a review pass. No change. |
| B4 | 16 MB body buffered before reject (server.py) | **closed**: `_read_json_body` already enforces MAX_BODY_BYTES via declared length AND streaming cap. The 16 MB is a deliberate config, not a bug. |
| B5 | API-key timing leak (api/auth.py) | **fixed**: compare SHA-256 digests instead of raw strings, so length never leaks. `tests/test_server_auth.py` extended. |
| B6 | verify spec-refusal leaks GPU mem | **closed**: `verify` is a CLI that exits 2 right after; `Engine` has no `close()` to call; the OS reclaims everything. Nothing is held. |
| B7 | fit message shows pre-reserve free (engine.py:349) | **fixed**: message now shows post-reserve MiB plus the reserve. No test pinned the old text. |
| B8 | body read before gate admission (server.py) | **fixed (bounded)**: new `Gate.pre_reject()` saturation hint, checked after auth/rate-limit and before the body read on the three generating routes. Racy by design - admission still happens atomically in `enter()` - so no slot-leak mode is added; the common overload case skips the 16 MB read. `tests/test_server.py`: unit + saturated-gate-bad-body-429 test; `_FullGate` stub gained the method. Residual: uvicorn still accepts the TCP connection (in-app code cannot fix that; `--limit-concurrency` is the documented answer). |
| B9 | `_LIB` handle leak (cpu.py) | **fixed**: `_prune_lib(keep)` drops superseded entries on every load; engines hold their own `lib` ref so a dropped entry only unloads once the last engine is gone. Unit-tested on the dict directly (no compiler needed). |
| B10 | acceptance denominator inflated (spec.py/bench.py) | **closed**: false positive. `spec.py` counts `accepted += j` where `j` is kept drafts only (greedy path counts matches; sampling path uses `len(E)-1`, excluding the drawn token). `dsv41.py` likewise counts kept (`a`). The ratio is kept/drafted as documented. |

## Should fix

| # | finding | verdict |
|---|---|---|
| S11 | NaN/Inf in sampling | **fixed**: `distribution()` and `pick_from_logits()` raise `ValueError` on non-finite logits instead of failing inside `rng.choice`. `tests/test_sampling.py` extended. |
| S12 | fingerprint omits KINDI_SPEC/MTP config | **closed**: `KINDI_SPEC` IS fingerprinted (`cache.py` "spec" key). MTP/spec-pack paths are drafter-side and never change verified tokens, so omitting them is correct; adding them would invalidate saved openings for zero gain. |
| S13 | LoRA merge writes into fp32 copy in place | **fixed (narrow)**: `f32()` returns a cached view, so a second `load_lora` would merge twice. There is one caller (init) and no unload path, so a loud `SystemExit` guard on second load replaces silent corruption. `tests/test_lora.py` pins it. |
| S14 | tandem head split | **deferred**: GPU-only paths, cannot verify here. |
| S15 | batch arena aliasing | **deferred**: needs the C compiler this host lacks; the in-tree `kc_batch_reuse_ok` exposure is the existing mitigation. (2026-11-28: the reason is wrong - `cpu._find_cc()` finds clang and `tests/test_cpu_batch_arena.py` builds and runs `kcpu.c`; the aliasing question is closed by the reuse key, and the arena's own defects found by reading it are in `AUDIT-TRIAGE-UNASSESSED-20261128.md`.) |
| S16 | grammar fallback to unconstrained | **closed**: false positive. `_constrained` raises; no `except` in `kindi/server.py` swallows it (empty intersection is a 400 or 500, never silent sampling); `backends/nanbeige.py` has its own loud error. |
| S17 | GRUB sed injection | **closed**: the edit is pinned by `tests/test_installer_grub.py`, and the "injected" content would come from a root-edited system file - the attacker is already root. |
| S18 | thread count ignores Windows affinity | **fixed**: `_affinity()` had no Windows branch (`sched_getaffinity` doesn't exist there), so restricted processes counted the whole machine. It now reads `GetProcessAffinityMask` via ctypes, and `_physical_cores` scales the topology count down only when restricted (unrestricted masks keep the exact old number). `tests/test_cpu_threads.py` extended; the Linux path is untouched. |
| S19 | MTP sidecar integrity | **fixed**: `extract_blk64` writes `mtp_blk64.npz.sha256`; new `check_sidecar` validates array set/dtype/shape/dims always and the hash when present; both `Head` and `I8Head.from_sidecar` call it. `tests/test_intel_mtp.py` extended. (The report also mis-cited the tool path as `kindi/tools/`.) |
| S20 | spec_accept assumes deterministic drafter | **closed**: the `qdists=None` path is correct for the in-tree drafters, which are deterministic by construction (ngram lookup, MTP argmax). A stochastic drafter would need `qdists`, but none exists. |

## Nits / cannot assess

Nits 21-23, 25: no change (style, comments, and cross-implementation tests that need hardware
absent here). Nit 24 (env docs): verified instead - `test_reference_is_current` was RED from
main-merge line drift (13 line refs, zero key changes, none from this branch's edits); the
reference is regenerated in this commit and its 9 tests pass. Items 26-32: no new information;
all need hardware, models, or platforms absent from this host.

## What was run

Focused suites only (no full gate per the task): the new/updated tests in
`test_server_auth` (incl. LoRA guard in `test_lora`), `test_sampling`, `test_cpu_threads`,
`test_intel_mtp`, `test_server` (93 passed), `test_config_reference` (9 passed),
`test_knob_liveness` (13 passed), plus `test_agents_handoff` + `test_docs_links`.
Gate-config ruff on every touched file matches the 189 baseline per file (the 5 hits on
touched files are pre-existing baseline rows). Not run: full CPU suite, quality-gate
script (needs its pinned toolchain), anything needing a GPU, and the device (busy).

## Second pass: `Cline_ReviewAudit_202611281849.txt` (2026-11-28)

That report re-checked its ten blockers against a tree at `178ab13` and withdrew one of its own
findings (the "acceptance denominator" claim: `spec.py` counts only kept drafts, so the documented
ratio is right). It raised four new should-fix rows and eight nits. Triage here, in the report's own
order:

| row | finding | outcome |
|---|---|---|
| S1 | `cpu.py:281` rebuilt on an mtime-only touch, over a loaded DLL on Windows | **fixed**: the mtime half of the check is gone. The cache path already carries a stamp of `kcpu.c`'s content (`_src_stamp`), so a changed source is a different file and an unchanged one is never rebuilt; the comment says so. |
| S2 | `tp.py:297` filled the in-process g5 tuning cache only inside the `KINDI_G5_TUNELOG` branch | **fixed**: `cache[key] = best[1:]` is dedented out of the debug branch, so the sweep stops re-running per shape unless the log is on. |
| S3 | `gguf.py` used an untrusted `n` in `f.read(size * n)` | **already fixed before this report**: `_str` refuses a length above the bytes left, and the array reader refuses more elements than `left // size`. Both guards are asserted by the script that applied this batch; `tests/test_gguf_bounds.py` covers them. |
| S4 | `tp.py:566-619` leaked `fr`/`fl` and `open(ipath)` on the error path | **fixed**: the rebuild loop is a `try`/`finally` that closes both temp files, the two replaces stay inside the success path, the index and source files are written through `with` blocks, and the recorded-source check reads through one too. |
| nit | `tp.py:294` assert stripped under `-O` | **fixed**: an explicit `RuntimeError` naming the shape key. |
| nit | `tp.py:265-273` warmup/timed tensor mismatch | **fixed 2026-11-29**: each of the four tuner arms now warms the timed set (`for W5 in Wt`) instead of one tensor - the fused arm was warming whatever `W5` the previous arm's last timed iteration had left bound, i.e. `Wt[-1]`. The same lines carried a worse defect the row did not name: the `k_g5a*` A/B arm warmed `run_ab()` and then **timed `run()`**, the block-1 closure over a `k_g5r*` kernel and a stale grid, so that arm's numbers were another kernel's. Unpinned by any test: the arms run only under `rt.is_hip` with `KINDI_G5_AB=1`, and this host has no HIP device, so a device window has to re-measure (the chosen config may move). |
| nit | `tandem.py:856` dead statement | **fixed**: the unused `max(1, ...)` line is a comment explaining that the sum is not used. |
| nit | `spec.py:1455` bare traceback on a bad `KINDI_SPEC_K` | **fixed 2026-11-29**: `spec._env_int(name, default)` names the variable and the value (`kindi: KINDI_SPEC_K must be an integer (got 'abc')`) and reads an empty export as unset; `spec_begin` uses it for `KINDI_SPEC_K` and `KINDI_DSPINE_K`, `generate_spec` for its own `KINDI_SPEC_K`. `tests/test_spec_env.py` 4 tests: unset/empty/value, the message, `spec_begin` raising it, and the measured MTP k=1 default surviving the typed parse. |
| nit | `engine.py:359` pre-reserve log wording | **fixed 2026-11-29**: one `reserve` local now feeds the budget and both messages, and the line reads `context reduced from X to Y tokens: N MiB available after a R MiB reserve (F MiB free)` - the fit came out of `budget`, so it can no longer be read as coming out of `free`. Cosmetic only; no test reaches `Engine.__init__` on CPU, so it is unrun here. |
| nit | `slots.py:198-217` stale results after a slot thread dies | **fixed 2026-11-29**: `Batcher._step` drops any `results[k]` before publishing the new token, and `done(k)` clears `results[k]` alongside `pending`/`writing`. A slot thread that died between a pass and its own pop left its token in `results[k]`; slot indices are reused, so the next request's first step returned that stale token with no error. One thread per slot means no live waiter owns an entry, so the drop cannot steal a real result. `tests/test_slots_batcher.py` 3 tests with a stub cupy (done clears; the leftover 7 is not returned; two slots keep their own rows) - CPU-reachable, unlike the row's first read. |
| nit | `sessions.py:257-264` no role validation on import | **fixed**: a `## heading` that is not `system`/`user`/`assistant`/`tool` starts no message; new `test_import_refuses_a_heading_that_is_not_a_chat_role`. |
| nit | three unclosed-handle sites | **fixed**: the `spath` read and the `ipath` write in `tp.py`; the remaining ones are in paths the report itself lists under "cannot assess". |

Checks for this batch: `tests/test_gguf_bounds.py`, `test_cpu_build.py`, `test_cpu_features.py`,
`test_sessions.py` (with the new case) and `test_tandem.py` -> 120 passed; ruff on the four touched
files adds no finding; the quality gate is re-run below. Nothing here needs a device, and nothing
was measured on one.

## Third pass: `MiniMax-M3.1-Flash_ReviewAudit_202611281915.txt` (2026-11-28)

Reviewed read-only at `7f7aa36` in the main worktree; fixed here on `merge/upstream-0.8.0`. Device
work stayed off: every item below is host code, host-observable behaviour or docs, and nothing was
measured on the Arc.

| row | finding | outcome |
|---|---|---|
| B1 | `mtp_same_rows.replay()` called `intel_step.Runner`, which does not exist | **already fixed before this report**: the line is `run = intel_step.ArcStep(pack, device_name="Arc")` and `ArcStep` accepts no `log=`. |
| B2 | `_CpuHeadEng` carried no `pack`/`HB`, so the head failed at init or folded with `hb=1024` instead of the pack's `hadamard_block` | **fixed**: `self.pack, self.HB = eng.pack, eng.HB` with the reason in a comment. The wrong-fold path was silent, which is why it is worth the two lines. |
| B3 | `docs/MTP.md` and `docs/BONSAI-2-SUPPORT.md` asserted 13/162 (8.0%) and 45/45 as fact while the artifact's integrity note says its stored drafts re-score 69/162 and cannot re-derive 45/45 | **fixed**: both docs now carry the caveat and name the tool that can re-run it (`tools/mtp_same_rows.py record|replay|rescore`). The numbers stay, labelled as that run's report. |
| S1 | `I8Head._gemv` widened the whole int8 matrix to float32 per call (~356 MB transient) | **fixed**: 4096-row chunks, so the transient is one slab and the resident int8 codes are unchanged. |
| S2 | `mtp_draft()` rebuilt the head from the sidecar every call (~700 MB I/O + full dequant) | **fixed**: one head per draft length kept on the instance (`_mtp_heads`). The cache is keyed by the sidecar's path + mtime_ns + size, not by `k` alone (2026-11-28 follow-up): the file can be regenerated in place by `tools/mtp_arc_extract.py`, and the earlier "the sidecar is immutable" assumption would have kept drafting from the old blk.64 for the life of the process. |
| S3 | `check_sidecar` read the sidecar three times (hash last) | **fixed**: the sha256 runs first, and `check_sidecar(path, z)` takes the caller's open `np.load`, so `Head.__init__`/`from_sidecar` parse and hash once. |
| S4 | no `HD % 8` guard beside the `HD > 256` check, so half8 read wrong K/V lanes for a non-multiple-of-8 head dim | **fixed, then corrected**: the first fix refused such a pack at init, which was too broad (half8 only exists when the driver reports `cl_khr_fp16`, so a non-fp16 driver was losing a pack that reads correctly there). The attn program is now built with `-DKINDI_NO_HALF8` unless `HD % 8 == 0`, so the pack runs and pays the scalar K/V loop instead; see the follow-up below. |
| S5 | the NaN logit guard raised `ValueError`, which every generating route maps to 400 invalid_request_error | **fixed**: `kindi.sampling.EngineFault` (deliberately not a `ValueError`) from both guards; the routes' existing generic handler turns it into 500 `server_error` and calls `_after_engine_error`. 3 tests updated, plus one pinning that the fault is not a request error. |
| S6 | `from_upstream`'s base-checkpoint guard could never pass on the real Arc path (`_mtp_eng` stub had no `man`) | **fixed**: `_Eng.man = step.manifest`. |
| S7 | `REGISTRY.json` left `docs/MTP.md`, `docs/BONSAI-2-SUPPORT.md` and `docs/INTEL-ARC-KERNELS.md` outside the claims gate | **fixed**: all three registered (nine docs now). Their 15 device-run page citations are recorded as `unclaimed` debt with a reason instead of being given claims this CPU-only pass cannot re-derive; `test_claims` pins the count so a new one has to be argued for. |
| N1 | `load_upstream_head` docstring promised `out_w`/`dims` it does not return | **fixed** |
| N2 | duplicated `meta = head["meta"]` | **fixed** |
| N3 | the 15-attribute init duplicated between `Head` and `I8Head` | **open**: a pure refactor of two classes whose behaviour is only observable through a device path; no test here could tell the two versions apart, so it is left for a change that has one. |
| N4 | `IndexError` on an empty `.sha256` | **already guarded before this report**: `if not fields: raise ValueError(...)`. |
| N5 | `np.savez(out_path)` then `open(out_path)` while savez appends `.npz` | **fixed**: the path gains `.npz` once, so the hash is taken over the file that was written. |
| N6 | `I8GEMV_SRC`'s `part[256]` assumes local size 256 without enforcing it | **fixed**: the kernel returns unless `get_local_size(0) == 256`, with the reason. |
| N7 | `GetCurrentProcess`/`GetProcessAffinityMask` had no `restype`/`argtypes` | **fixed**: `c_void_p` return and both pointer arguments declared. |
| N8 | an empty Windows affinity mask read as "1 core" | **fixed**: `if aff and ...`, so `[]` falls through to the topology count as the Linux branch does. |
| N9 | CWD-relative `sys.path.insert(0, "tools")` in `tests/test_mtp_same_rows.py` | **fixed**: resolved from the test file's own directory. |
| N10 | three inconsistent claim counts (38 gates/270 numbers, 49/416, 66 files) | **fixed** from the checker's own output: 66 gates, 720 numbers, 9 docs, 15 citations as debt, in `AGENTS.md` and `docs/claims/README.md`. |

Checks for this batch: `git diff --check`; `compileall` on `kindi`/`tools`/`tests`;
`tests/test_sampling.py test_intel_mtp.py test_mtp_same_rows.py test_cpu_threads.py test_claims.py
test_agents_handoff.py` -> 75 passed, 1 skipped after the claim-count pin was updated;
`python tools/check_claims.py` -> `OK 66 gates, 720 numbers ... 9 docs ... 15 debt`;
`python tools/check_python_quality.py` -> ruff 189 (= baseline), mypy 53 (=), pyright 822 (-7),
pylint 245 (=). Nothing was run on a device, and no speed was measured: the `_gemv` chunking changes
allocation, not arithmetic, and its numbers are unchanged by construction (same products, same order
per row).

## Third report, second round: `..._202611281954.txt`, `..._202611282001.txt` and
## `..._202611282053.txt` (2026-11-28)

The three later MiniMax-M3.1-Flash reports re-state the 19:15 findings at the same reviewed commit
(`7f7aa36`) and add one finding plus a strategic backlog. The re-stated rows are the ones fixed in
`19e3e4e` above (B1-B3, S1-S7, N1-N10); this section records only what was new.

| row | finding | outcome |
|---|---|---|
| N11 (1954, 2001) | `kindi/intel_sycl.py` `_bat()` splices `vcvars`, `bin_dirs`, `lib_dirs`, the compiler and the binary path straight into a `.bat` run as `cmd /c`. `%` expands as a variable there and `"` ends a quoted string, so a path containing either produces a silently wrong `PATH`/`LIB` (or a broken quote) instead of an error. | **fixed**: `BAT_UNSAFE` + `_bat_value(field, value)` refuse `% " & ^ | < >` by field name, and `build()` turns that refusal into its normal `{"ok": False, "error": ...}` before the script is written. Refused, not escaped: a PATH that silently loses a segment still compiles, which is the failure mode worth failing hard on. New `test_build_refuses_a_path_cmd_would_rewrite` (all seven characters, and the `.bat` is not written) and `test_bat_keeps_a_clean_script_unchanged` (the guard is not a rewrite). |
| A1-A5 (2053) | NaN logs map to 400; `mtp_same_rows` record/replay broken; three claim counts; empty `.sha256` -> `IndexError`; `savez` path/`.npz` mismatch | **already fixed in `19e3e4e`** (S5, B1+B2, N10+S7, N4 was already guarded, N5). |
| B4 (2053) | CWD-relative `sys.path` in tooling/tests | **fixed in `19e3e4e`** for `tests/test_mtp_same_rows.py`; the report's `tools/mtp_same_rows.py:13` citation is stale: that file has resolved its own root from `__file__` since it landed (`sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))`). A grep for `sys.path.insert(0, "` across `tests/`, `tools/` and `kindi/` now finds nothing. |
| B1-B4 (2053), C1-C5 (2053) | de-god `server.py`/`engine.py`, cache error taxonomy, Arc SYCL backend, coverage floor, Pyright burn-down, MTP verify loop | **deferred, out of this task's scope.** Each is a multi-day design change (extract modules, a new backend, an acceptance re-measurement) whose verification needs `tests/test_server*.py` in full and, for C1/C2/C5, the card. They are already tracked as open work in `AGENTS.md` (owner gates, phase 4) and `docs/ROADMAP.md`; nothing here is a defect a review pass can close. |
| W1-W9 (2001) | watch list: acceptance 8.0% with no verify loop, per-row vocab GEMV, fused attn now ahead at long context, seeding only the last row, claim scope, Pyright debt, SYCL probe-only, sidecar reads, replay tool | **acknowledged, not code changes.** W5 (claim scope) and W8 (sidecar reads) were closed by S7 and S3; W3 and W7 are the existing documented state; W1/W2/W4/W6/W9 are measurement or design work that needs the device or a re-run ladder, so they stay on the roadmap. |

Checks: `tests/test_intel_sycl.py` -> 13 passed (2 new); `compileall` on `kindi`; the quality ratchet
below. Nothing was run on a GPU, and `cmd.exe` behaviour is reasoned from batch semantics, not
executed on a Windows shell from inside the test (the refusal happens before the shell is reached).

### Follow-up: the `HD % 8` rule chooses a build option, not a refusal (2026-11-28)

S4's first fix refused any pack whose head dim is not a multiple of 8. That was wrong for a driver
without `cl_khr_fp16`: `HAVE_HALF8` is a compile-time macro, so such a driver compiles only the scalar
`vload_half` tail, which is exact at every head dim - the pack was being rejected for a kernel it never
runs. The half8 loads need `HD % 8 == 0` only because they index with `(base + j) >> 3` and
`base = moff + (t * NKV + kv) * HD` stops being 8-aligned otherwise.

- `intel_step._attn_build_options(hd)` returns `None` for a multiple of 8 and `-DKINDI_NO_HALF8=1`
  otherwise; `ArcStep` passes it to `_Device`, which hands it to the one program that owns
  `attn_decode`/`attn_fused` (the rest of that source never uses `HAVE_HALF8`).
- `GATES_SOURCE` honours it after the `cl_khr_fp16` probe (`#undef HAVE_HALF8` -> `0`), so a device
  that does have fp16 takes the same scalar path for that pack instead of reading the wrong lanes.
- The run report records `fp16` and `attn_half8`, so a saved page says which K/V path produced it.
- `HD > 256` stays a hard refusal: both paths write a private `acc[ATTN_HD_MAX]`.

Verified on the CPU side: `tests/test_intel_step.py` -> 19 passed, 4 skipped, including the option
per head dim (128/256 -> none, 100/6 -> the macro), the source's override order, and `_build` passing
the option to `clBuildProgram` (and still passing `None` by default). Not verified on a device: that
the scalar path is bit-identical to the half8 path for a non-multiple-of-8 head dim (no such pack
exists here - 2B/4B/9B/27B all have `head_dim` 128 or 256), and that oneAPI's compiler keeps
`vload_half` resolving for the scalar tail at that head dim.

## Round 9: `MiniMax-M3.1-Flash_ReviewAudit_202611282115.txt` (2026-11-28 21:15)

Read-only report against `7f7aa36` (the main worktree, before this branch's fixes). Nothing in it is
open here; each row was re-checked against the tree rather than taken from the report's own text.

| row | finding | outcome |
|---|---|---|
| A1 | NaN/Inf logits answer 400 | **already fixed** (`19e3e4e`): `kindi/sampling.py:141` `EngineFault` (not a `ValueError`), raised at `:157`/`:190`; the routes' generic handler answers 500 `server_error` and calls `_after_engine_error`. |
| A2 | `mtp_same_rows` record/replay broken (`pack`/`HB` missing, `intel_step.Runner` gone, `log=` not an `ArcStep` parameter) | **already fixed** (`19e3e4e`): `tools/mtp_same_rows.py:329` `self.pack, self.HB = eng.pack, eng.HB`; `:347` `intel_step.ArcStep(pack, device_name="Arc")`, no `log=`. |
| A3 | three claim counts | **already fixed** (`19e3e4e`): the checker prints 66 gates / 720 numbers / 9 docs / 15 citations as debt, and `AGENTS.md:158` + `docs/claims/README.md:88` say exactly that; `REGISTRY.json` lists 9 docs. |
| A4 | empty `.sha256` -> `IndexError`; `savez` path vs the hashed path | **already fixed** (`19e3e4e`): `check_sidecar` splits first and raises `ValueError` on an empty file (pinned by `test_check_sidecar_refuses_an_empty_hash_file`); `extract_blk64` appends `.npz` once, before the write and the hash. |
| B4 | CWD-relative `sys.path` in tooling/tests | **already fixed**: `tests/test_mtp_same_rows.py:14` resolves `tools` from `__file__`; `tools/mtp_same_rows.py` resolves the repo root the same way. `grep -rn 'sys.path.insert(0, "'` over `kindi/`, `tools/`, `tests/` finds nothing; the only `os.getcwd()` uses are the documented default state dir (`server.py:1938`), `kindi session export`'s default output (`__main__.py:91`) and a guard in `tools/stock_parity.py` that reads it on purpose. |
| B1-B3, C1-C5 | server/engine de-god, cache error taxonomy, Arc SYCL backend, coverage floor, Pyright burn-down, MTP verify loop | **deferred with the reasons recorded in the third-pass section above** (multi-day design work, verification needs the full server suite and, for the Arc/MTP rows, the card). They are open roadmap work, not defects a review pass closes. |

**Harness addition** (the one thing this round did change): nothing pinned A1 at the HTTP boundary -
`grep -rn server_error tests/` found no test at all, so the change rested on reading the handler. New
`tests/test_server.py::test_an_engine_fault_answers_500_server_error_not_400` drives both generating
routes through `TestClient` with a stub engine that raises `sampling.EngineFault` mid-stream: the
buffered route answers 500 with `type: server_error` and the fault text, `K.stats["errors"] == 1`
proves `_after_engine_error` ran, and the streaming route carries the same `server_error` in its SSE
error event. Verified: `tests/test_server.py` -> 94 passed with it.

## Round 10: `MiniMax-M3.1-Flash_ReviewAudit_202611281954.txt` (2026-11-28 19:54)

Read-only report whose stated base is `7f7aa36` (`git log -1 7f7aa36` = 15:46), 33 commits behind this
branch's tip. Every row was re-checked against the tree at HEAD: all but one nit are already fixed by
that interval, and the fixes are cited below rather than taken from the report's prose. Two rows (A1,
A2 of round 9) overlap the later 21:15 report; the rows unique to this one are B3, S1-S7 and most nits.

| row | finding | outcome at HEAD |
|---|---|---|
| B1 | `replay()` called `intel_step.Runner` with `log=`, neither of which exists | **already fixed** (`c0d1407`): `tools/mtp_same_rows.py:347` `intel_step.ArcStep(pack, device_name="Arc")`; `ArcStep.__init__` has no `log`. |
| B2 | `_CpuHeadEng` omitted `pack`/`HB`, so the CPU head could not build (or folded with 1024) | **already fixed** (`19e3e4e`): `tools/mtp_same_rows.py:329` `self.pack, self.HB = eng.pack, eng.HB`. |
| B3 | headline 13/162 and 45/45 asserted without caveat; the artifact's stored drafts score 69/162 | **already fixed** (`19e3e4e`): `docs/MTP.md:150-157` and `docs/BONSAI-2-SUPPORT.md:244-248` carry the caveat, name `tools/mtp_same_rows.py` as the re-run, and `docs/claims/REGISTRY.json` keeps the page `unclaimed` with its reason. Re-derived here independently: the stored `arc_drafts` total **69/162** (2/54, 13/54, 54/54 per prompt) and prompt 3's lists are the future tokens verbatim on 12/15 rows. |
| S1 | `I8Head._gemv` materialised the whole float32 matrix per call | **already fixed**: `kindi/intel_mtp.py:410-420` widens one 4096-row slab at a time (the 356 MB transient is gone). |
| S2 | `mtp_draft()` rebuilt the ~239 MB head from disk every round | **already fixed** (`19e3e4e`): `kindi/intel_step.py:1749-1761` caches one head per k keyed by the sidecar's `(path, st_mtime_ns, st_size)`, so an in-place regeneration still reloads. |
| S3 | `check_sidecar` read the npz twice and hashed last | **already fixed**: `kindi/intel_mtp.py:121-146` hashes first, then checks the arrays through a caller-supplied open npz (`Head.__init__` passes its own handle at `:186`). |
| S4 | no `HD % 8` guard, so half8 would read the wrong K/V | **already fixed** (`0da9678`): `kindi/intel_step.py:740-751` builds the attn kernels with `-DKINDI_NO_HALF8` for a head dim that is not a multiple of 8 instead of refusing the pack; `tests/test_intel_step.py:489-492` pins 128/256 -> none and 100/6 -> the macro. |
| S5 | NaN/Inf logits raised `ValueError` -> 400 | **already fixed** (`19e3e4e`, `3954fee`): `kindi/sampling.py:141` `EngineFault` (never a `ValueError`), raised at `:157`/`:190`; the routes answer 500 `server_error`, pinned by `tests/test_server.py::test_an_engine_fault_answers_500_server_error_not_400`. |
| S6 | `from_upstream`'s checkpoint guard could never pass (no `man` on the real `_Eng`) | **already fixed**: `kindi/intel_step.py:1707` `man = step.manifest`, so the real Arc path carries `source_sha256`. |
| S7 | `MTP.md`, `BONSAI-2-SUPPORT.md`, `INTEL-ARC-KERNELS.md` outside the claims harness | **already fixed** (`19e3e4e`): `REGISTRY.json["docs"]` lists nine docs including all three; their device-run pages are listed under `unclaimed` with the reason that only the run can re-derive them. |
| N1 | `load_upstream_head` docstring promised `out_w`/`dims` | **already fixed**: `kindi/intel_mtp.py:271-276` names the four keys it returns. |
| N2 | `meta = head["meta"]` assigned twice | **already fixed**: one assignment (`kindi/intel_mtp.py:393`). |
| N3 | `I8Head.from_arrays` hand-copies `Head.__init__`'s state | **deferred (real, cosmetic)**: the two constructors set different resident state by design (`w`/`f32` vs `codes`/`scales`), the identical tail is exercised by the f32-vs-int8 row-equality tests, and a shared-helper refactor would touch a device-facing class with no device here to re-verify. |
| N4 | empty `.sha256` -> `IndexError` | **already fixed**: `kindi/intel_mtp.py:127-132` splits and raises `ValueError`; pinned by `test_check_sidecar_refuses_an_empty_hash_file`. |
| N5 | `savez` appends `.npz`, then the hash opens the wrong path | **already fixed**: `kindi/intel_mtp.py:113-116` appends `.npz` once, before the write and the hash. |
| N6 | `I8GEMV_SRC` is correct only at local size 256 | **already fixed**: `kindi/intel_mtp.py:248-250` comments the constraint and returns when `get_local_size(0) != 256`. |
| N7 | `GetProcessAffinityMask` called with no declared restype | **already fixed**: `kindi/cpu.py:387-392` declares `GetCurrentProcess.restype` and the mask argtypes. |
| N8 | empty Windows affinity resolved to 1 core | **already fixed**: `kindi/cpu.py:600` `if aff and n ...` -- `[]` means "cannot say", as on Linux. |
| N9 | CWD-relative `sys.path` in `tests/test_mtp_same_rows.py` | **already fixed**: `:14` resolves `tools` from `__file__`. |
| N10 | 38/49/66 claim counts disagree | **already fixed** (`19e3e4e`): `docs/claims/README.md:88` and `AGENTS.md:158` both say 66 gates / 720 numbers, which is what `tools/check_claims.py` prints. |
| N11 | `intel_sycl._bat()` wrote unescaped paths into `cmd /c` | **already fixed** (`f76f1a5`): `kindi/intel_sycl.py:46` `BAT_UNSAFE` and `_bat` refuses a path cmd would rewrite before writing the script. |

**Harness addition:** B1/B2 are device-only code paths with no test, and they regressed once, so
`tests/test_mtp_same_rows.py::test_replay_calls_the_step_and_head_apis_that_exist` drives `replay`
with the device stubbed (so `ArcStep`/`Head` reject the wrong call shape) and
`::test_the_cpu_head_engine_reports_the_packs_fold_inputs` pins the `record` shim's `pack`/`HB`.

**Not verified:** anything needing the Arc or the 27B pack -- a re-record of the acceptance number with
`tools/mtp_same_rows.py record|replay`, the I8 head's row count on a device, and the SYCL batch path.
The audit's own "could not assess" list (half overload resolution, `cmd.exe` behaviour) stays open for
the same reason.

**Checks.** `python -m pytest` over the eight touched files -> 183 passed, 5 skipped; `tools/check_claims.py` -> 66 gates / 720 numbers / 9 docs / 15 citations as debt; `tools/check_python_quality.py` -> ruff 189, mypy 53, pyright 822, pylint 245 (all at or below baseline); `compileall kindi tests` -> 0; `git diff --check` -> 0. Mutation: restoring `intel_step.Runner(pack, log=log)` fails the replay pin, and deleting the shim's `pack`/`HB` line fails the record pin; both were restored afterwards.

## Round 11: `MiniMax-M3.1-Flash_ReviewAudit_202611282053.txt` (2026-11-28 20:53)

The third report against the same base (`7f7aa36`, 15:46), between the 19:54 and 21:15 ones. Its
quick wins are the rows rounds 9 and 10 already closed, its B-rows are design-scale and its C-rows
are roadmap, so no code changed here; the verdicts below are the triage, checked against HEAD.

| row | finding | outcome |
|---|---|---|
| A1 | NaN/Inf logits answer 400 | **already fixed**: see round 9 A1 and round 10 S5 (`EngineFault`, 500 at the route). |
| A2 | `mtp_same_rows` replay/record broken | **already fixed**: round 10 B1/B2, now pinned by the two tests named there. |
| A3 | claim counts 38/49/66 disagree | **already fixed**: 66 gates / 720 numbers in `docs/claims/README.md:88` and `AGENTS.md:158`, which is what the checker prints. |
| A4 | sidecar robustness (`intel_mtp.py`) | **already fixed**: empty `.sha256` -> `ValueError` (`intel_mtp.py:127`), hash before parse (`:121-146`), `.npz` appended before write/hash (`:113-116`); round 10 N4/N5/S3. |
| A5 | CWD-relative `sys.path` in tooling | **already fixed**: round 9 B4 (both tool and test resolve from `__file__`). |
| B1 | `server.py` is 2,564 lines mixing HTTP, engine and scheduling | **deferred (real, structural)**: not a defect -- routes, `Gate`, `RateLimiter`, `api/errors.py`, `cache.Runner` and `sampling` are already separate modules, and the suites that protect a split (`test_server.py` 94 tests, the route-level auth/500 tests) exist. Splitting the request path is a multi-day design change with no failing behaviour to anchor it; a review pass is the wrong place to start it. Roadmap material. |
| B2 | `engine.py` (1,234 lines) glues CuPy to `__init__` | **deferred (real, structural)**: same reason; the pinned-pool and LoRA guards are pinned by tests, and the split would touch the one path that cannot be re-verified here (no GPU). |
| B3 | `cache.py`'s broad `except Exception` swallows disk/write errors | **closed**: the write paths are counted and logged, not swallowed -- `openings.save_failures` at `cache.py:345` with `kindi_opening_save_failures_total` in `/metrics` (`server.py:2085-2087`, pinned by `tests/test_requirement_coverage.py:176`), the turn save logs "could not save the turn" (`:614`), and the load paths skip a damaged entry by design (`:277`, `:484`). The remaining bare excepts (`_host` pinned fallback, pool release, the LRU `meta.used` refresh) are annotated `noqa: BLE001` with their reason and cannot hide an error the caller needs. |
| B4 | CWD-relative `sys.path` | **already fixed**: A5 above. |
| C1 | ship an Arc SYCL backend | **deferred (strategic)**: `kindi intel-sycl` is a probe (Level Zero, 0 mismatches at 1,048,576/1/1,000,003 elements) and deliberately not a backend; the M2 target needs a Linux A770 host, an owner action in `docs/MANUAL-HELP-NEEDED.md`. |
| C2 | 27B context fit + CPU/Arc tandem | **deferred (roadmap)**: `docs/ROADMAP.md` keeps both; each needs the card and a measurement, not a code pass. |
| C3 | raise the CI coverage floor (27%) | **partially true, deferred**: 27 is the CI *total* floor (`.github/workflows/ci.yml:51`). At the 2026-11-28 snapshot the measured total was 46.36% with 46 per-module floors; the 2026-12-08 clean run was **44.77%** with **62** floors, and the 2026-12-09 run is **45.29%** with **69** floors in `tests/coverage_floors.json` via `tools/check_coverage.py`, which is stricter than a total. Raising the total needs a fresh measured coverage run (hours), so it is not a review-pass change. |
| C4 | burn down 829 Pyright findings | **deferred (roadmap), and narrower than stated**: the ratchet's baseline is 829 and HEAD measures 822; `intel_step`/`intel_mtp` already measure 0 (per-module slice recorded in `AGENTS.md`). The remaining debt is spread over the bridge and the CUDA-side modules; a burn-down is a planned task, not a defect. |
| C5 | make the MTP verify loop / acceptance a measured path | **deferred with its gate**: T-token verify measured at ~= T single steps, so there is no speed claim to make and CP1/CP2 gate any; the acceptance number is the one B3 of round 10 qualifies. |

**Checks.** No code changed this round, so no new tests: `python -m pytest tests/test_docs_links.py tests/test_claims.py -q` -> 22 passed; `python tools/check_claims.py` -> 66 gates / 720 numbers / 9 docs / 15 citations as debt; `git diff --check` -> 0. The B3 evidence was re-read at the cited lines (`cache.py:265/345/407/614`, `server.py:2085-2087`), and the coverage/Pyright counts come from the tracked files (`ci.yml:51`, `tests/coverage_floors.json`, `tools/python_quality_baseline.json`), not from the report.

## Round 12: `MiniMax-M3.1-Flash_ReviewAudit_202611282001.txt` (2026-11-28 20:01)

A re-formatted re-run of the 19:54 report against the same base (`7f7aa36`): the blocker, should-fix
and nit rows are the round-10 table verbatim in substance, and each verdict there applies unchanged.
What is new is an improvement section, so this round triages only that; no code changed.

| win | suggestion | outcome |
|---|---|---|
| W1 | re-seed the Arc head's window toward the 2B drafter's 30.6% acceptance | **deferred (device + measurement)**: the CPU ladder's 8.3% -> 13.9% came from normed hidden + seeding, and the Arc head inherits `seed()` from `mtp_cpu.Head` but its constructor pins `hidden="raw"`, `seed_enabled=False` (`intel_mtp.py:208-210`). The variant is reachable by a probe setting those fields after construction, so the blocker is measurement, not plumbing; it belongs after the W9 re-record, on the same prompts. |
| W2 | row-sliced / batched ternary GEMV on the Arc for a verify loop | **deferred (design + device)**: the probe that splits the packed GEMV over weight phases exists (`kindi intel-ternary`, 0 mismatches at six shapes, 5.75x-14.14x), but a T-row verify kernel is a new kernel and only pays inside a loop that docs/MTP.md has not yet justified (T-token verify ~= T single steps). The head rebuild half of the row is already fixed (round 10 S2). |
| W3 | context-aware auto-pick between fused and split attention | **deferred with its gate**: fused now wins at n~=1050 (+6.8%, 1013.924 vs 1088.319 ms/step) and loses at n~=15, so a default flip needs a wider margin or a full context sweep; the 4k fused arm is the queued measurement (`docs/benchmarks/2026-11-28-*`). `intel_step.py` already selects on `KINDI_INTEL_ATTN_FUSED`, so the auto-pick is a policy change on top of a measured curve, not a defect. |
| W4 | port the normed+seeded variant to the Arc head | **deferred (same as W1)**: one seam, `intel_mtp.py:208-210`, but the payoff is an acceptance number only the card can produce; enabling it untested would move the headline on faith. |
| W5 | extend the claims harness to the three Arc evidence docs | **done, and the rest needs the device**: `REGISTRY.json["docs"]` lists nine docs including `MTP.md`, `BONSAI-2-SUPPORT.md` and `INTEL-ARC-KERNELS.md`; their 15 cited device pages sit under `unclaimed` with the reason that only the run can re-derive them (claim JSONs re-derive numbers, and a CPU-only pass cannot re-run an Arc page). |
| W6 | burn down Pyright on `intel_mtp` / `intel_step` / `mtp_cpu` | **stale**: that trio measures zero (recorded in `AGENTS.md`); the 822 open findings are elsewhere (bridge and CUDA-side modules). The ratchet refuses growth; the burn-down is roadmap. |
| W7 | SYCL / Level-Zero ternary GEMV backend | **deferred (strategic)**: same as C1 of round 11 -- the smoke probe proves the toolchain, the backend needs the Linux A770 host (owner action). |
| W8 | fast sidecar verify | **done**: `check_sidecar` hashes first and reuses one open npz (`intel_mtp.py:121-146`, `Head.__init__` passes its handle at `:186`), and the per-instance head cache keys on the sidecar's stat (`intel_step.py:1749-1761`), so the 239 MB read happens once per regeneration, not per draft. |
| W9 | re-run `mtp_same_rows` so 13/162 is reproducible | **deferred (device)**: the tool's record/replay halves are fixed and now pinned by two tests (round 10), so the re-run is a card session, not a code change. It is the one action that turns the qualified number into a reproducible one. |

**Checks.** No code changed: `python -m pytest tests/test_docs_links.py tests/test_claims.py -q` -> 22
passed; `python tools/check_claims.py` -> 66 gates / 720 numbers / 9 docs / 15 citations as debt;
`python tools/project_memory.py --check` -> 0; `git diff --check` -> 0.

## Round 13: W9 closed - the MTP gate re-run on the Arc (2026-11-28)

Round 12's W9 ("re-run `mtp_same_rows` so 13/162 is reproducible") was the one deferred card
session. It ran: `record` on the CPU engine (3 prompts x 16 tokens, 115.1 s to engine ready),
`replay` on the Arc A770 in both modes, `rescore` offline.

| item | outcome |
|---|---|
| W9 re-run | **done**: `q40` is **45/45 identical, rowvec gap 2.098e-05**, and `rescore` gives the page's **13/162 at k=4, depth [3, 2, 5, 3]** (3/45 at k=1) from the replayed drafts, so the headline number now has a fresh artifact behind it. `i8` is 16/45 identical, gap 3.020e+00, 11/162 - the lossy requant its own docstring predicts, so `q40` stays the default (unchanged, as asked). |
| tool defect 1 | **fixed**: `replay` never reset the head between prompts, so prompts 2-3 replayed against prompt 1's K/V ring; with `head.reset()` per prompt the same offline replay drops 3.398 -> 2.098e-05. The 38/45 result first reported was this defect, not the head. Pinned by `test_replay_calls_the_step_and_head_apis_that_exist` (`made["resets"] == 1`; mutation removal fails it). |
| tool defect 2 | **fixed**: `rescore` read `drafts` (the CPU arm) and ignored `arc_drafts`, so both modes of an A/B printed 13/162. It now takes `--arm {auto,recorded,arc}`, prints the arm, and refuses `arc` on an un-replayed artifact. Pinned by `test_rescore_scores_the_replayed_arm_and_says_which_it_used`. |
| docs | **updated**: `docs/MTP.md`'s 13/162 caveat now cites the re-run (45/45, 13/162, the `i8` arm) and still records that the 2026-11-27 page's own stored drafts re-score 69/162; the full record is `docs/development/MTP-MODE-GATE-20261128.md`. |

**Checks.** `python -m pytest tests/test_mtp_same_rows.py tests/test_intel_mtp.py tests/test_intel_step.py tests/test_docs_links.py tests/test_claims.py -q` -> 65 passed, 5 skipped; `python tools/check_claims.py` -> 66 gates / 720 numbers / 9 docs / 15 citations as debt; `python -m compileall` on the three touched files -> 0; `python tools/check_python_quality.py` -> ruff 189, mypy 53, pyright 822 (baseline 829), pylint 245; `git diff --check` -> 0.
## Round 14: `MiniMax-M3.1-Flash_ReviewAudit_202611282355.txt` (2026-11-28 23:55)

Read at `5c31c1d`, i.e. before this session's dsv41 commits; every row was re-checked against the tree
here. The 21:19 report is a longer rewrite of the 21:15 one already triaged in round 9 (same findings,
older line numbers), so it added nothing new.

| finding | outcome |
|---|---|
| A-Q1 `EngineFault` ordering is only durable if both routes are pinned | **fixed**: the existing route test
  now also drives `/v1/messages` buffered and streamed, and counts `_after_engine_error` on all four paths
  (chat buffered/streamed, messages buffered/streamed) so a future `except (ValueError, EngineFault)` or a
  reordered handler fails instead of silently answering 400. `kindi/sampling.py` already documents the
  choice on the class, and `/v1/messages` answers 500 with its own `api_error` envelope (the Anthropic
  shape), not `server_error`. |
| A-Q2 / N3 one shared `Head`/`I8Head` init | **deferred (third time, same reason)**: the two constructors
  hold different resident state by design (`w`/`f32` vs `codes`/`scales`), the shared tail is covered by
  the f32-vs-int8 row-equality tests, and nothing on a CPU-only host can tell a correct refactor from a
  broken one. It stays with the first change that has a device. |
| A-Q3 `admission.py` is not marked superseded | **false positive**: the module docstring already says it is
  upstream 0.8.0's reference, that this fork enforces the same three caps in `server.py`, and that it is
  *not wired into `create_app`* - only `tools/alternatives_ab.py` (D2 measurement) imports it. The word
  "superseded" was added so the next grep for it finds the paragraph. |
| A-Q3 live git vs the injected system-update diff, stale line numbers | **dismissed**: live `git` is the
  authority, `test_agents_handoff` pins HEAD against `AGENTS.md`, and every row here was re-anchored by
  reading the file rather than trusting an old line. |
| B-S3 "no atomic manifest" in `kindi/cache.py` | **fixed (the part that is CPU-observable)**: `Openings.save`
  used to write `state.npz`/`tokens.npy`/`meta.json` into the entry's final directory, so a crash mid-save
  left a directory the startup scan skips and nothing deletes; it now builds `<key>.tmp` and renames, the
  metadata goes through a `_dump_json` helper (temp file, `fsync`, `os.replace`, old file kept if the write
  dies), and startup reclaims a `<key>.tmp` left by a crash. Tests: no partial entry is visible under its
  final name, a failed save leaves nothing behind, a failed JSON write keeps the previous file and leaves no
  `.tmp`, a leftover `.tmp` is reclaimed; reverting each of the three parts fails exactly its test. The
  `except Exception` classification the report also lists is unchanged: each site is annotated and its
  failure mode (skip vs count) is now visible through `save_failures`, `_gc` and the log line. |
| B-S1 `server.py` god module, B-S2 `engine.py` device glue | **deferred**: multi-day extractions with
  device-facing halves and no behaviour change to measure here; unchanged from rounds 3/9/10. |
| C-S1..C-S5 (Arc backend, 27B tandem, coverage floor, Pyright burn-down, MTP CP1/CP2) | **deferred**:
  card-bound or multi-week, and C-S5 is the same card session as W9 (round 13). |
| B4 "audit ALL `tools/` for CWD-relative imports" | **false positive**: no tool inserts a literal path -
  every `sys.path` line resolves from `__file__` (grep for `sys.path.insert(0, "` is empty across `kindi/`,
  `tools/`, `tests/`), and the three `os.getcwd()` uses are documented defaults. |
| quality ratchet red (found while verifying this round, not a report row) | **fixed**: the branch had left
  9 findings over baseline in files outside this task - 4 ruff (unused import, unused local, unused loop
  variable, `zip` without `strict=`), 6 pylint E1133 on `npz` subscripts (now `np.asarray(...)`, which is
  what they are), and 3 pyright (`Optional[str]` `__doc__` in two tools; `backend.load_module` - declared as
  a `TYPE_CHECKING` stub on `kindi/tc.py`, the module the Turing backend replaces, instead of a suppression).
  Gate is back to 189 ruff / 53 mypy / 822 pyright / 245 pylint against 189/53/829/245. |

**Checks.** `python -m pytest tests/test_claims.py tests/test_alternatives.py tests/test_cache_decisions.py
tests/test_server.py tests/test_sampling.py -q` -> 167 passed; `tests/test_cache_decisions.py` alone -> 24
passed with the three mutations reverted one at a time (no rename, no startup reclaim, non-atomic JSON) each
failing only its own test; `python tools/check_python_quality.py` -> 189/53/822/245, no growth;
`python tools/check_claims.py` -> OK 67 gates / 726 numbers; `python -m compileall -q kindi tools tests` -> 0;
`git diff --check` -> 0. No device, no GPU path and no full-suite run this round.

## Round 15: the 23:55 report re-triaged at HEAD `0263059` (2026-11-29)

The 23:55 report was requested again; round 14 above is its triage. Every row was re-checked against
the tree at `0263059` rather than re-opened, and the report's own §6 unknown -
`vload_half(ushort*)` - turned out to be a real defect behind it.

| finding | outcome |
|---|---|
| A-Q1 `EngineFault` on both `/v1/messages` paths | **already fixed**: `tests/test_server.py` counts
  `_after_engine_error` on the buffered and the streamed path, and `kindi/sampling.py:141` keeps
  `EngineFault(Exception)`; `server.py` still has no literal for it. |
| A-Q2 / N3 one shared `Head`/`I8Head` constructor | **deferred**, same reason as rounds 9/14: the
  resident state differs by design (`w`/`f32` vs `codes`/`scales`), the shared tail is pinned by the
  f32-vs-int8 row-equality tests, and no CPU-only host can tell a correct refactor from a broken one. |
| A-Q3 `admission.py` not marked superseded | **already fixed**: `kindi/admission.py:14` says
  "superseded, not wired in" and names where the caps actually live. |
| B-S3 no atomic manifest in `kindi/cache.py` | **already fixed**: `cache.py:346` writes `<key>.tmp`
  and renames, `:187`/`:289` keep/drop the temp artefacts. |
| B-S1/B-S2 (server/engine decomposition), C-S1..C-S5 | **deferred**: multi-day extractions and
  card-bound or multi-week work, unchanged from rounds 3/9/10/14. |
| B4 `sys.path` CWD-relative imports in `tools/` | **false positive, reconfirmed**:
  `grep -rn 'sys.path.insert(0, "' kindi tools tests` returns nothing. |
| §6 "`vload_half(ushort*)`; `I8GEMV_SRC` not compiled" | **fixed for the K/V half** (below); the
  `I8GEMV_SRC` compile still needs a device. |
| quality ratchet | **already fixed**; still 189 Ruff / 53 mypy / 822 Pyright / 245 Pylint. |

### The fp16 probe never read the device, so the half8 K/V path was dead

`intel_step._Device` sets `report["fp16"]` from `info["extensions"]`, but `intel_cl._device_report`
returned no such key. So `fp16` was False on every device, `GATES_SOURCE` always compiled with
`HAVE_HALF8 0`, and the `vload_half8` loads plus the `-DKINDI_NO_HALF8` symmetry never ran here -
including both 2026-11-28 "half8" pages, which now carry a correction. The report's §6 hint pointed
at the right seam even though it could not see why.

- `intel_cl.CL_DEVICE_EXTENSIONS` (0x1030) is queried into `_device_report` now;
  `tests/test_intel_step.py::test_the_device_report_carries_the_extension_string` stubs
  `clGetDeviceInfo` and asserts the key carries `cl_khr_fp16`.
- The six scalar K/V reads cast like the half8 loads already did, `(const __global half *)Kdev`:
  `vload_half` takes `const __global half *` and the cache is `ushort` storage, so the uncast call
  was relying on the driver's leniency. `test_the_scalar_kv_loads_cast_the_ushort_cache_to_half`
  pins all six and the 12 casts.
- The comments claiming a driver without `cl_khr_fp16` "reads correctly" are corrected: without the
  extension there is no `half`, `vload_half` or `vstore_half`, so the f16 K/V cache cannot be used at
  all. A guard that refused such devices was written, run against the A770 (which advertises the
  extension and works) and **removed again** - a refusal resting on an unverified premise is worse
  than the build error it replaces.

**Device evidence (A770, driver 32.0.101.9175, 2026-11-29):** `kindi intel-step --pack
~/.kindi/packs/bonsai-2b --device-name Arc --steps 4` -> `fp16: true`, `attn_half8: true`, token-exact
4/4, 62.58 ms/step, 739 enqueues/step. That step runs attention on the host, so it proves the build,
the fp16 probe and the K/V writers - not the attn kernels' speed. Not re-measured: the 27B pages,
whose numbers now describe a build with half8 enabled (`kindi intel-run --pack <27b> --device-name
Arc --ctx 2048` with the same x70 prompt).

**Checks.** `tests/test_intel_step.py` 27 passed / 4 skipped (two new pins); `check_claims` OK 69 gates / 757
## Round 16: the requirement-test round - coverage as a diagnostic (2026-11-29)

Requested by the owner: raise requirement coverage and measurable line/branch coverage without
tests that mirror internals. The two open findings were reproduced first and are now fixed; the
rest of the round is tests for public contracts that had none.

| item | outcome |
|---|---|
| Gemini 17:28 finding: `enum [1, 12]` rejects `1` | **fixed**: literal completion ran
  through `kw`, which only accepted a literal once no longer sibling existed, so `1` waited for
  `2`. A buffer that is itself a whole literal now ends the value at its terminator, `done()`
  accepts it at the root, and `_accepted_chars` stops claiming a superset while that is possible.
  Pinned by `test_enum_literals_that_prefix_each_other_both_complete` and
  `test_a_root_level_enum_with_prefix_literals_is_done_at_the_shorter_one`. |
| Gemini 17:28 finding: `type: ["integer", "number"]` rejects `1.5` | **fixed**: the union
  took its first branch, so the integer branch consumed `1` and refused `.`. Every JSON integer is
  a number, so a union holding both compiles to the number branch. Pinned in both orders by
  `test_a_type_union_accepts_every_listed_type`. |
| `kindi/lookup.py` had no test file and sat at 62% against its 85% floor | **fixed**:
  `tests/test_lookup.py`, 10 tests on the drafting contract - the proposal verbatim, the `kmax`
  bound, no match, the length policy up (kept) and down (rejected), the 4-gram re-measure, the
  check-cost bound, index reuse through `extend_prompt` and its two refusals, and context
  matching. 98%. |
| `sampling.spec_accept` (the function behind DSPINE's sampled exactness) was uncovered |
  tests: kept drafts plus one target token, a deterministic draft's `p(d)` keep rule, the
  residual `p - q` replacement, an explicit draft distribution's `p/q` ratio, the empty-residual
  fallback, and the penalty/presence composition inside and outside an allowed set. |
| chat template gaps | tests: tools plus a system message, the 2.5 effort line with empty system
  content, `tool_calls[].arguments` as a JSON string (valid and unparseable), and a malformed
  scalar parameter value; both variants where the templates differ. |
| config gaps | tests: a non-finite float, an invalid `head`, and the auto model name falling back
  from the GGUF name to the source file name to `2b`. |
| GBNF parse errors | a 12-case table: every malformed grammar is a `ValueError` naming its
  defect (the server turns that into an enveloped 400), and trailing text becomes an unknown
  rule rather than a silently smaller language. |
| coverage floors | `check_coverage.py` passes on all 46 modules now; it did **not** at the start
  of the round (`lookup.py` 61.7% < 85%). |

**Measured (full covered suite, 2026-11-29).** `coverage run --branch --source=kindi -m pytest -q`
-> **2,076 passed, 53 skipped, 0 failed in 385.50 s**; `coverage report` -> 42.99% line+branch
(42,598 statements, 18,781 covered; 14,712 branches, 5,855 covered, 1,359 partial). The
pre-round run on the same tree was 2,027 passed / 53 skipped with 23,923 missing lines and 1,378
partial branches, so the round closes 106 lines and 19 partial branches. Module rows:
`lookup.py` 62 -> 98, `sampling.py` 61 -> 80, `chat.py` 79 -> 89, `jsongrammar.py` 88 -> 92,
`gbnf.py` 92 -> 95, `config.py` 88 -> 89. Function coverage is not measured (coverage.py reports
statements and branches; no function-coverage tool is configured), and the total stays low because
the GPU, backend and vendored modules cannot be imported or run on this CPU host by design.
## Round 17: a property-based harness over the public contracts (2026-11-29)

Asked for black-box, requirement-driven property tests with reference models, generators
that shrink, and a model-based suite for a stateful subsystem. Hypothesis 6 is now a pinned
test dependency (`tests/requirements-test.txt`); every suite runs derandomized with no
example database, so a commit reproduces its own examples and a failure still shrinks to a
minimal counterexample and prints its reproduction blob. `tests/property_models.py` holds
the reference models and imports nothing from `kindi`.

| requirement / invariant | property | suite |
|---|---|---|
| REQ-0018 schema soundness | an accepted text parses as JSON and validates against the schema, with canonical-literal enum matching | `test_property_json_schema.py::test_p1_p2_*` |
| REQ-0018 schema completeness | every schema-ordered instance the generator builds is accepted and `done` | `test_p3_*` |
| no dead ends | every prefix of an accepted document stays live | `test_p4_*` |
| state-machine law | `advance(advance(s, a), b) == advance(s, a + b)`, and a state is immutable under `advance` | `test_p5_*` |
| mask contract | `vocab_allowed(state, texts)` is exactly the texts `advance` accepts | `test_p6_*`, `test_g4*` |
| GBNF language | acceptance equals an independently computed language for a random regular grammar | `test_g1_*` |
| GBNF liveness | live iff some word of the language extends the prefix (the dead-end rule) | `test_g2_*` |
| GBNF state machine | character-by-character commands against an abstract (buffer, extendable, complete) model | `test_g3_*` |
| lookup drafting | a draft is a prefix of what followed the last earlier occurrence of the longest matching suffix, never longer than `kmax`; no repeat, no draft | `test_l1_*` |
| lookup incrementality | extending an index token by token equals a fresh index | `test_l2_*` |
| lookup refusal | a changed prefix is refused and changes nothing | `test_l3_*` |
| lookup monotonicity | a perfect accept pass never shortens the draft, a zero-accept pass never lengthens it | `test_l4_*` |
| sampler distribution | probabilities sum to 1, ids unique and ordered by logit, top-k bound, nested top-p and min-p supports | `test_s1..s4` |
| mask contract | greedy is the argmax of the offered set, a sampled pick never leaves it, an empty offer is not a pick | `test_s5..s7` |
| engine fault | NaN logits raise `EngineFault`, never a request-shaped error | `test_s8` |
| speculative exactness | the emitted token is distributed as the target, as a fixed-seed frequency check | `test_s9` |
| speculative shape | kept drafts verbatim then one target token; length in [1, len(draft) + 1] | `test_s10`, `test_s11` |
| reproducibility | the same seed replays the same pass | `test_s12` |

### Found by the harness: a root-level number schema could never finish

`done()` looked only for the trail state, and a root-level scalar never reaches it because
no delimiter ends the document there. So `grammar_from_schema({"type": "number"})` accepted
`1.5` and still reported it incomplete, and the server adds EOS to the allowed set only
when `done(state)` (`server.py:748` and `:1153`) - a `response_format: json_schema` of
`{"type": "number"}` could only stop at `max_tokens`. `done()` now treats a complete
number buffer at the root as a finished document; a nested number is unchanged because its
delimiter still routes through `_after_value`. Pinned by
`test_jsongrammar.py::test_a_root_level_number_schema_completes_without_a_delimiter`, and
P3/P4 above shrank the failure to `({"type": "integer"}, 0, "0")`.

**Checks.** `tests/test_property_*.py` 28 passed in 5.3 s (json 6, gbnf 5, lookup 5,
sampling 12); `tests/test_jsongrammar.py` 35 passed; full CPU gate **2,105 passed / 53
skipped / 0 failed in 336.28 s**; `ruff check` clean on the new files; no device run.

### Ambiguities recorded with the assumption used

- `*`/`+` over a multi-character body: deciding prefix-liveness for a truncated language
  needs an automaton of its own, so the generator wraps only one-character atoms in an
  unbounded repetition. Finite languages and single-character repetition are exact.
- The draft-length policy's cost table is measured for one model (Nanbeige, two 3080s);
  the property asserts direction (more acceptance never shortens), not a specific `k`.
- `spec_accept` with an explicit draft distribution (`qdists`) has no requirement text
  beyond its docstring, so it is checked structurally (drafts then one token) and for the
  target distribution only in the deterministic-draft case, which is the live path.
## Round 18: the 11:55 audit's durability and layering findings (2026-11-29)

Report `Buffy_ReviewAudit_202611291155.txt`, triaged against `cdb30d1` before any edit: each row was
re-checked in the code, and the two behavioural ones were reproduced before and after the fix.

| finding | verdict | disposition |
|---|---|---|
| QW2: the token mask was built from `self._grammar_texts` (None until something warmed it) instead of the lazy `grammar_texts()` | confirmed, latent: it works only because `generate` warms the attribute first; `TokenClassTable(None, ...)` raises `TypeError: 'NoneType' object is not iterable` (reproduced) | both mask sites use `grammar_texts()` |
| QW3: `kindi/apierr.py` and `kindi/anthropic.py` have no importer | confirmed; they are pre-merge copies that *differ* from the live, tested `kindi/api/errors.py` and `kindi/api/anthropic.py` | deleted (297 lines); `tests/test_anthropic.py` still passes against `kindi.api` |
| QW4: `close()` never flushed the turn writer and `Turns.wait()` - documented "tests, shutdown" - had no caller | confirmed | `close()` waits up to 5 s and logs a queue that did not drain; 4 tests |
| H2: the saved-turn queue is one slot, so a capture in flight replaces the previous turn | confirmed and reproduced end to end: two unrelated captures left one turn directory | bounded `deque` (`MAX_QUEUED = 4`), the *oldest* is dropped and its blocks merged forward; 3 tests, one through the real `capture()` and `_write()` |
| H3: "no shutdown hook and no signal handling in the main server" | **partly a false positive**: `serve()` already calls `engine.close()` in a `finally`, and uvicorn installs the SIGINT/SIGTERM handlers. `dsv41_server` needs its own because it runs `serve_forever` directly | corrected; the real gap was that `close()` did not flush, now fixed. Draining the `Scheduler` queue (parked `after_turn` jobs) stays deferred: it needs an engine-locked shutdown path and the turn write itself is now flushed |
| H5: `*_gen → server` import cycle (6 lazy imports of 4 helpers) | confirmed | `kindi/gen_common.py` owns them, `kindi.server` re-exports, `tests/test_import_layers.py` fails if a backend imports the server again |
| QW1: `import subprocess` is 48.7 ms of the 106.8 ms `import kindi` | **partly wrong here**: `kindi/COMMIT` holds the export-subst placeholder `$Format:%H$`, so the git fallback runs anyway and the measured import stays ~108 ms. The lazy import removes the cost only where COMMIT is filled (a release archive); the unclosed `open()` was real | `with open(...)` fixed, lazy import kept and recorded as no win on a dev checkout. Reading `.git/HEAD` without a shell was considered and deferred: risk without a measurable win |
| H1: four copies of the decode loop (~780 lines) | confirmed | deferred: it needs the fake-engine matrix test first, so the four adapters can be checked against one trace |
| H4: `Runner` (461 lines) lives in `cache.py` | confirmed, no behaviour risk | deferred: a mechanical move, best done together with H1 |
| S2/S3/S4: coverage floors, per-token profile, 5.6-minute inner loop | not defects | deferred with their reasons in the report |

**Checks.** Focused: `tests/test_turn_durability.py` 7, `tests/test_import_layers.py` 3,
`tests/test_server.py` + `test_server_grammar.py` + `test_cache_decisions.py` + `test_anthropic.py` 169
passed; quality ratchet unchanged at 189 Ruff / 53 mypy / 822 Pyright / 245 Pylint;
`config_reference --check` regenerated (line shifts only, 12 rows) and green; full CPU gate
**2,115 passed / 53 skipped / 0 failed in 336.28 s** (10 new tests: 7 durability, 3 import layers).

## Round 19: the 12:41 audit's one LOW finding (2026-11-29)

Report `MiniMax-M3.1-Flash_ReviewAudit_202611291241.txt`, checked against `bfe9104`: no CRITICAL,
HIGH or MEDIUM could be proven, and its single LOW is the item this triage has deferred four times.

| finding | verdict | disposition |
|---|---|---|
| N3: `I8Head.from_arrays` re-sets `Head.__init__`'s fields by hand (`cls.__new__`, ~15 attributes, kept in sync by comment) | confirmed duplication, no live bug: the two instances differ today by exactly `{f32}` vs `{codes, scales}`, every shared attribute present in both | closed: `Head._init_state(dims, k, window)` sets the shared state and both constructors call it; `from_arrays` keeps only the resident int8 form. The reason the earlier rounds gave for deferring ("no test here could tell the two versions apart") no longer holds - `test_both_constructors_set_the_same_shared_state` compares the instances' state and fails if a shared field stops being set, and the existing f32-vs-int8 row tests still pin the arithmetic on the same stub |

## Round 20: the 18:01 LOW-only audit (2026-11-29)

Report `MiniMax-M3.1-Flash_ReviewAudit_202611291801.txt`, checked against `b9efe1b`: no CRITICAL, HIGH
or MEDIUM, four LOWs.

| finding | verdict | disposition |
|---|---|---|
| L1: `type: "array"` without `items` is refused, but the 400 "could be clearer" | **already resolved**: `grammar_from_schema({"type": "array"})` raises `$: an array schema needs an "items" schema`, and `server.py` wraps it as `invalid JSON schema: <that>` with `param: response_format` | no change; pinned by `tests/test_jsongrammar.py::test_an_array_schema_must_say_what_its_items_are` and the server's 400 table |
| L2: `Turns.load` refuses `p = 0` where `Openings.load` accepts it | **confirmed asymmetry, not a defect** - and loosening it would crash: a zero-token turn has no block, so the K/V assembly indexes `rows[0]` of an empty list, and `capture()` already refuses an empty turn | the guard is commented as load-bearing (with "do not align this with Openings") and the `p = 0` refusal is pinned in `test_a_turn_with_the_wrong_state_keys_or_past_its_context_is_refused`, so the suggested consistency change fails on the test instead of raising `IndexError` |
| L3: `MAX_BODY_MB` defaults to 16 MiB, "very large for a typical API" | **dismissed, intentional**: the cap is configurable (`KINDI_MAX_BODY_MB` / `config.max_body_mb`), enforced before JSON parsing (the 413 path in `server.py`), documented in the module docstring, and sized for batch prompts; `admission.py`'s 32 MiB is the superseded upstream middleware, not the live limit | no change |
| L4: `_writer` catches `Exception`, not `BaseException` | **dismissed, deliberate**: catching `BaseException` would swallow `SystemExit`/`KeyboardInterrupt`; the queue is bounded and `finally` clears `busy` and notifies, so a writer that does die loses only best-effort saves, which are already counted (`save_failures`) and logged | no change |

**Checks.** Focused: `tests/test_turn_durability.py tests/test_property_cache.py tests/test_jsongrammar.py`
56 passed; `tests/test_server.py -k "response_format or json_schema"` 5 passed. No claim touched.
**Deepen:** none of the four was a symptom fix; L2 is the one that could have become a new bug if
applied as written, which is why the code change is a comment plus a regression pin rather than a
behaviour change.


## 2026-11-29: `nemotron-3-ultra_ArcSlowAudit_202611291839.txt` (Bonsai 2.5 27B, A770)

Read-only static audit, no HEAD named; checked against the tree at `f9d8f18` and the tracked
2026-11-29 step pages. The report's central table came from the phase profile whose rows are
inclusive and sum to 458 ms for a 233.7 ms step; the later nesting-aware profile separates those
rows and is the one used here. **No step code changed:** every lever the report calls missing is
either already in the tree or was built and measured negative. The real defect was in the pages
it quoted, not in the step.

| # | finding (report section) | verdict | evidence |
|---|---|---|---|
| 1 | 1.1: 1,959 enqueues x 0.1 ms = ~200 ms, 85% of the step | **false positive** | A submit measures 0.0147 ms (`step-profile.txt`: 22.4 ms over 1,525 wrapped submits); 1,959 enqueues are ~28.8 ms. The 0.1 ms figure was an assumption the phase page itself corrected. |
| 2 | 1.1/3.2: hook `pack_gemv_persist`, one launch per step | **false positive** | A whole-step work list cannot exist because every layer folds its own input. Grouping same-input matrices was built: 27B **241.70 -> 330.63 ms/step (+36.8%)**, 2B 65.82 -> 75.96 (+15.4%), token-exact, and reverted. 429 fewer submits are ~6.3 ms against ~95 ms more device time (`docs/benchmarks/2026-11-29-i7-8086k-arc-a770-step-persist-gemv/`). |
| 3 | 1.2: `_norm_fold` is 129 host RMS+FWHT calls, 58.5 ms; move K1 to the device | **false positive** | `kindi/intel_step.py:1323` already launches `rms_sum` and `fold_sign` on the device; the exclusive profile prices it at **9.0 ms/step** over 129 calls. 58.5 ms is the inclusive phase timer. |
| 4 | 1.3: `_gdn_delta` runs on the host, 61.5 ms; K5-K6 not hooked | **false positive** | `intel_step.py:1600` launches `l2norm_heads`, `gdn_delta` and `concat4` on the device and reads one buffer; exclusive **5.2 ms/step** over 48 calls. K5/K6 landed 2026-11-26 (`docs/benchmarks/2026-11-26-i7-8086k-arc-a770-bonsai25-27b-k5k6/`). |
| 5 | 1.4: `_attn` is host-only, 46.4 ms; K7-K10 planned but not implemented | **false positive** | Exclusive `_attn` is **22.5 ms/step** over 16 calls (46.4 is inclusive). Device ARC-1 attention exists behind `KINDI_INTEL_ATTN=1` (split and fused): 201.916 vs 221.343 ms at pos 5, but 391.117 vs 328.501 at pos 400, so it is opt-in, not missing. |
| 6 | 1.5: the components sum to 407 ms (174% of the step); "24 layers" | **false positive** | The exclusive rows sum to **224.6 ms**. The phase rows overlap and read timers carry the device work they wait for. The profile sees 48 GDN + 16 attention block calls = 64 block applications, not 24 layers. |
| 7 | 2.1: k=4 acceptance 8.0%, depth [3,2,5,3], k=1 6.7% | **real, already recorded** | Gate page and `rescore`: 13/162 and 3/45. No new number and no change. |
| 8 | 2.1/4.3: the head sees the raw residual; the Arc head needs the CPU norm fix | **false positive as a bug** | `mtp_cpu.Head` already has `hidden` = `raw`/`normed` (`mtp_cpu.py:162`); `intel_mtp.Head` inherits it (gate meta says `hidden=raw`). The measured normed variant is 11/108 (10.2%) against 9/108 (8.3%) - a two-point variant, not an absent fix, and nowhere near 25%. |
| 9 | 2.2: no GPU batched verify; CPU `kc_step_batch` is "5x slower on AVX2" | **partly real, deferred** | CPU CP1 exists and is 4/4 token-exact at 28.1% acceptance, but costs **0.51x** (a 5-row pass is about 3 plain rows; `docs/MTP.md`); the byte-lane variants are also slower. The Arc has no T-row verify loop by design (`intel_mtp.py:25`). A GPU batch is a multi-week design with no measured gate - deferred. |
| 10 | 2.3/4.2: no K/V seeding; copy the main model's rows [pos-k:pos] | **false mechanism** | The head is its own gated-attention block with a 64-position ring (`intel_mtp.Head.K/V`); trunk K/V rows belong to another layer and cannot be copied. `mtp_cpu.Head.seed` exists (`mtp_cpu.py:274`) with `seed_enabled` off by default; the measured seeded variant is 15/108 (13.9%). |
| 11 | 2.3: int8 head 16/45 = 35.5% versus 100% for q40 | **false conflation** | 16/45 is row identity, not acceptance; int8 accepts 11/162 (6.8%) against q40's 13/162 (8.0%), a 0.85 share. Default q40 is correct. |
| 12 | 3.1: host-device ping-pong ~0.65 ms x 24 layers = 15.6 ms | **false positive** | No such row exists; the profile's crossings are read 96.9 (carrying device work), write 23.1, submit 22.4 and GEMV argument setup 19.7 ms/step. |
| 13 | 3.4: no device argmax (K11); 993 KB of logits downloaded per step | **false positive** | K11 exists (`intel_step.py:1922`) and is on by default (`KINDI_INTEL_ARGMAX`, line 1041); `_argmax_device` is 2.6 ms/step. The 248,320-token vocabulary really is 993 KB per f32 row, but decode leaves the row on the device and reads 8 bytes, so that download does not happen. |
| 14 | 4.1: a GPU batched verify is required for any MTP speedup | **false/unproven** | Even the CPU batch at 28.1% acceptance is 0.51x, so batching alone is not sufficient; at 8% the acceptance-derived model is 0.213x. No GPU measurement exists. Deferred with the verify loop. |
| 15 | 4.4: target k=2 >= 25% | **real, already measured missed** | F3 sweep: k=2 is 6.9% / 8.6% and depth 1 carries the rate. Tracked; no code change reaches 25%. |
| 16 | 5/6: 233.7 -> ~100 -> ~50 ms and MTP 1.1-1.5x | **false projections** | Estimates, not measurements. The only priced host levers are ~42 ms submit+setup and 23 ms writes; the persistent GEMV was negative. |

**What was fixed.** The report quoted three tracked lines that carried superseded numbers. The
persist page's outcome said the walls were `_norm_fold` 58.5 / `_gdn_delta` 61.5 / `_attn` 46.4 ms;
it now says those are inclusive and points at the exclusive 9.0 / 5.2 / 22.5. `AGENTS.md`'s current
Arc bullet gives the exclusive 224.6 ms split and labels `0.213x` as the acceptance-derived
model, not a wall-clock result; its historical `1546bf6` bullet still carried the 200 ms premise
and is corrected in the same pass on 2026-11-30, which is why the 07:49 report repeated it.
`docs/MTP.md` says the same about `0.213x`. No product code changed on the performance side: the
200 ms launch premise and its persistent-GEMV fix were already measured wrong, and the remaining
real gaps (GPU batched verify, MTP acceptance) are tracked, not silently fixed. The only product
change in this pass is the convert shape/group refusal recorded below.

**Checks.** `tests/test_docs_links.py tests/test_agents_handoff.py` pass; `check_claims` unchanged;
`git diff --check` clean. Fresh device check: `intel-run` on the 27B (2 tokens, Arc) reports
220.965 and 223.614 ms/step with 1,959 enqueues each, matching the recorded 220.143 ms/step and the
profile; the step numbers above are that run plus the tracked 2026-11-29 profile.


## 2026-11-30: `Buffy_ReviewAudit_202611300018.txt`

Audited `c3449a1` and re-checked against this tree at `99b766a` (the prompt-cache test commit, a
descendant of the audited tree). The quality gate reproduced the claimed regressions before any
edit, so they were reopened rather than read as history: Ruff reported
`I001` in `kindi/dsv41_server.py`, `kindi/intel_q5k.py`, `kindi/server.py` and
`tests/test_gen_common.py`, plus `B017`/`F401` in `tests/test_turn_durability.py`; Pyright reported
the `intel_mtp` optional-member accesses and the `config_reference` type count, and `cache.py`
reported the optional operand. The 11 reported findings were therefore real, not stale copies.

| # | finding | verdict | evidence / change |
|---|---|---|---|
| QW-1, H-1 | Ruff import order, blind `pytest.raises(Exception)`, unused `Turns` import, unguarded `re.search`/rows/typing | **fixed** | Imports ordered (the qwen import split); the durability test catches `FileNotFoundError`; the optional matches are guarded; `rows_here is None` is an explicit refusal; `config_reference` uses narrowed AST types. `python tools/check_python_quality.py`: Ruff 189/189, mypy 53/53, Pyright **815** (baseline allows 829; 14 fewer), Pylint 245/245, exit 0. |
| QW-2 | `DoryQ5Device` leaked buffers on a failed upload; `Q5KMatVec.close` left a closed handle that answered `KeyError`; `compare_goldens` and the CLI did not close on an exception | **fixed** | `Q5KMatVec.close()` drops the library handle and `matmul` names the closed state; `DoryQ5Device.__init__` closes the partial device before re-raising; `compare_goldens` and `main` close in `finally`. Fake-device tests cover upload failure, closed-device `RuntimeError`, and both cleanup paths. |
| QW-3 | `--eager` with a device downloaded and then disagreed with the file's block layout | **fixed** | `compare_goldens` rejects the combination before reading; `main` already rejected it. The test fails when the guard is removed. |
| QW-4 | BLAS thread count was an unnamed, unpinned host variable; no print lets a run be reproduced | **fixed (partial runtime proof)** | The cap is one `_blas_threads()` helper, `compare_goldens` and the CLI print the selected count, and `threadpoolctl==3.7.0` is pinned in `tests/requirements-test.txt`. The pin is installed here; the full Dory file was not re-run, so no new timing is claimed. |
| QW-5 | No test covered Q5_K subnormals, the smallest normal, or negative scales on CPU reference and device | **fixed** | Added the four edge cases to the CPU reference and device path. `tests/test_intel_q5k.py` 10 passed (the Arc was visible, so the device cases did not skip). |
| QW-6 | `kindi/intel_q5k.py` had no coverage floor, so a rewrite could silently shrink its tested surface | **fixed** | Focused `coverage run --branch` over `tests/test_intel_q5k.py`: 147 statements, 81% line+branch; floor `81` added to `tests/coverage_floors.json`. The full covered gate was not run; the floor is measured, not inferred. |
| H-2 | No CI lane runs the Arc/Q5_K path, so the device tests depend on a developer machine | **partly fixed, lane deferred** | `KINDI_Q5K_DEVICE` lets a run choose the device instead of assuming `Arc`, and the local suite exercises it; a self-hosted OpenCL CI runner is still absent, so the CI lane is deferred rather than claimed. |
| H-3 | `intel_q5k` and `intel_ternary` carried separate NumPy buffer implementations | **fixed** | `kindi/intel_cl.create_buffer` is now the single NumPy upload helper, preserving dtype and sizing by `nbytes` (a uint8 weight block is not inflated to f32); `intel_ternary._buffer` delegates and `intel_q5k` calls it directly. `tests/test_intel_cl.py` pins the uint8 size and the empty-buffer pointer. The older `intel_cl._buffer` remains for its `array.array` smoke probe, a deliberately different contract. |
| S-1 | Extract Dory into a package | **deferred** | The Dory code is one reference tool plus kernels; packaging it would move the verified import and test surfaces without changing a defect. Reconsider when the Dory engine milestone starts. |
| S-2 | Add a Q6_K device kernel | **deferred** | Q6_K is 36 matrices and the device path is already gated on exactness; this is a new kernel and benchmark, not a review fix. |
| S-3 | Reduce Q5_K bandwidth by changing the block layout/widening the load | **deferred** | The kernel deliberately keeps the file's 176-byte blocks so the reference reads the released file directly; a repack needs a pack format, a correctness gate and a measured win. |

**Checks run.** `python -m pytest -q tests/test_config_reference.py tests/test_turn_durability.py
tests/test_gen_common.py tests/test_intel_mtp.py tests/test_python_quality.py
tests/test_dory_reference.py tests/test_intel_q5k.py tests/test_intel_cl.py
tests/test_intel_ternary.py` -> **108 passed, 1 skipped** in 37.51 s (the earlier 121 passed run
included the docs/coverage group). The same group's focused run is **10 passed** for `test_intel_q5k`
at 81% line+branch; `tests/test_docs_links.py tests/test_agents_handoff.py
tests/test_check_coverage.py tests/test_no_secrets.py` -> **22 passed**. `python -m kindi.config_reference
--check` -> 0; `python -m compileall -q kindi tools tests` -> 0; `git diff --check` -> clean;
`python tools/check_python_quality.py` -> exit 0 at the counts above. `docs/CONFIGURATION-REFERENCE.md`
was regenerated because the fixes moved read sites; the diff is line references only. `AGENTS.md`
now names `99b766a` and the 2026-11-30 round, staying under its 450-line handoff budget.

**Not run.** The full CPU suite and the full covered gate, the multi-gigabyte Dory forward, and a
CI-hosted Arc lane. The touched property/cache tests are the recommended next checks after a full
covered run; the Q5_K floor itself was measured from the focused run.

**Deepen.** The close/guard fixes remove the cause (a half-constructed device and a closed handle
that looked open), not just the observed exceptions; the `create_buffer` change also removes the
duplicate that made the q5k path easy to size wrongly. The remaining risk is verification scope:
QW-4 and QW-6 are pinned but the model-scale run and the aggregate coverage gate are still open,
and H-2 stays a hardware dependency, not a code symptom. No finding was closed by changing a test
or the quality baseline.

## 2026-11-30: external architecture audit `nemotron-3-ultra_ReviewAudit_202611300749.txt` and MTP comparison `nemotron-3-ultra_MTP_Comparison_202611291850.txt`

The 07:49 report was written read-only against `99b766a` and repeats the 2026-11-29 ArcSlow
report's central premise and most of its levers; the MTP comparison is a status comparison, not a
defect list. Both were re-checked at `82362c6` (two commits ahead of the audited tree). Duplicate
report IDs are grouped below. **No step, cache, engine or server behaviour changed in this pass:**
every claimed defect in those paths is already fixed or false at the current lines; the genuine
remaining items are deferred features, not review fixes. The only product change is the convert
shape/group refusal. The report's 100/50 ms and MTP 1.1-1.5x columns are projections, not
measurements.

### Cache, engine, server and convert

| report IDs | finding | verdict | evidence |
|---|---|---|---|
| QW-1, QW-11, HIF-7 | `_kv_mode` raises `SystemExit` instead of `ValueError`, so a server request cannot get a 400 | **closed - startup config** | `engine.py:84-98`, called at 191 only from `Engine.__init__`. No request carries `kv`; a bad `KINDI_KV` is process configuration and the engine's convention is a clean `SystemExit` message, not an HTTP response. |
| QW-2, HIF-11, HIF-13 | `KINDI_CKPT_PINNED` defaults to 1 on Windows/WSL2, can exhaust pinned memory and fall back silently | **closed - measured default** | `cache.py:49-71`: WDDM pinned copies took the first token from 1.52 to 0.98 s (issue #4). A failed allocation increments `PINNED_FALLBACKS`, exposed as `kindi_ckpt_pinned_fallback_total` at `server.py:2015`; the fallback is counted, not silent. |
| QW-3, HIF-9, HIF-10, HIF-12, HIF-16, HIF-17, HIF-18 | keepalive is unvalidated, has no upper bound, no adaptive RTT scaling | **validation fixed; upper bound fixed 2026-12-04; RTT scaling deferred** | `config.env_seconds` now refuses zero/negative/non-numeric and, for the keepalive call sites, values above `config.KEEPALIVE_MAX_S` (3600 s). Both servers share the bound; `tests/test_env_seconds.py` pins 3600 accepted and 3601 refused. Adaptive RTT scaling remains a feature with no measured reconnection failure. |
| QW-4, HIF-5, HIF-6, Additional in-place | `trits_from_raw`/`trits_from_slots` use Python loops over ~5.6M rows; `raw` is mutated across loops | **false** | The loops are 5+5+4 = 14 iterations total, each over a whole NumPy block array; there is no per-row Python loop. `raw` is only sliced, never assigned. The reported 5.6M iterations would require a loop over blocks/rows that does not exist. |
| QW-5, Additional shape/group | no validation that a block has 28 bytes or that `group` fits the slot width | **fixed** | `trits_from_raw` now refuses a shape other than `(nb, 28)`; `trits_from_slots` refuses a non-positive/non-multiple-of-4 group and a width other than `2 + group/4`, naming label, group and shape. Three tests in `tests/test_convert.py`; the old failure was a bare NumPy reshape error. |
| QW-6 | `KINDI_SPLIT_GROUPS` accepts zero/negative/oversized values and fails at launch | **closed - low** | `int()` already refuses non-numeric at startup. The value only gates the column-split heuristic (`engine.py:549`); <=0 disables the split, it does not size an allocation or launch. No measured failure. |
| QW-7 | sort the 107-name `KERNELS` tuple alphabetically | **closed - style** | The names are grouped by family and every one is validated at load; sorting changes neither correctness nor performance. |
| QW-8, HIF-12/14 | `KINDI_CKPT_STREAM` defaults on for multi-slot and can race or contend on a single-queue device | **closed** | The side stream exists only in `cache.py` and defaults on only when `KINDI_SLOTS > 1`; `intel_step`/`intel_run` do not import `cache.py`, so the Arc path never takes it. The copy is event-ordered on the null stream before the side stream waits (`cache.py:121-173`). |
| QW-9, QW-12 | `ContextOverflow` leaks the exact context and prompt token count; docstring says so | **closed** | `gen_common.py:17-23` uses OpenAI's recognized wording; the same counts are already returned in `usage`, and no prompt text/structure is included. The server docstring describes the behavior and does not list `/v1/completions` or `/v1/embeddings`. |
| QW-10, HIF-8 | `KERNELS` is not validated against `kindi.cu`, so a missing kernel fails on first use | **already fixed** | `Kernels.__init__` (`engine.py:126-130`) loops every name and calls `mod.get_function`, so a missing kernel fails at startup. |
| HIF-1 | `_turn_state` is a predicate with a copy side effect, so checking it can corrupt/complete a checkpoint | **closed** | `_turn_state` (`cache.py:185-192`) uses `hasattr(st, "__iter__")`, which does not invoke `__iter__`; `_iter_state` is the explicit action, and `_State.__iter__` (`cache.py:1021-1027`) completes the slot only when iterated. |
| HIF-2, HIF-13 | `_to_dev` copies the whole K/V prefix instead of only the delta | **closed** | `_to_dev` (`cache.py:194-202`) runs on resume. `dst[:pos]` may hold newer or other rows, so the full prefix must be overwritten; a delta would leave stale K/V. `Turns._check_turn` validates the row arithmetic and metadata before the restore. |
| HIF-3, HIF-14 | side-stream event is recorded on the null stream, so the copy can start before compute finishes | **closed** | Recording on `cp.cuda.Stream.null` orders all work queued before the copy; the non-blocking side stream then waits on that event (`cache.py:121-173`). Later null-stream work is not an input to this copy. |
| HIF-4, HIF-15 | `_host_many` silently falls back and masks CuPy errors | **already fixed** | Pinned allocation failures increment `PINNED_FALLBACKS`; `/metrics` exposes `kindi_ckpt_pinned_fallback_total` (`server.py:2015-2017`). Non-contiguous views take the documented `_host_rows` path, not a hidden error. |
| Additional DEFAULT_DIMS | a missing/corrupt `kindi_pack.json` falls back to 2B dimensions and produces plausible wrong logits | **closed** | `load_json` raises before the dimensions are read when the file is missing/corrupt; the default is compatibility for old 2B packs, and `convert.py:322` writes dimensions for every new pack. A pack with wrong metadata is malformed input, not a supported model. |
| Additional CU path | `kindi.cu` is located by source layout, so a pip install can miss it | **closed - no wheel** | Kindi ships as a source checkout/installer with `kindi.cu` beside `engine.py`; there is no built wheel in this tree. Revisit only if a wheel is added. |
| Additional KERNELS LoRA/CPU | `k_lora`/`k_lora2` are in `KERNELS` but the CPU engine has no LoRA kernels | **closed** | The CPU engine is `kindi.cpu`/`kcpu.c` and never builds the CUDA `Kernels` namespace; LoRA is a GPU-only path. No CPU-LoRA call site reaches these names. |
| Additional server endpoints | the docstring lists `/v1/completions` and `/v1/embeddings`, which return raw 404s | **closed** | The docstring (`server.py:1-33`) lists only implemented routes; those two are not mentioned. The 404/405 handlers (`server.py:1435-1450`) return the OpenAI error envelope, not HTML/text. |

### Performance / MTP claims

| report IDs | finding | verdict | evidence |
|---|---|---|---|
| SU-1, SU-5, SU-6, SU-7 | implement a CP1 GPU batched verify kernel; it is required for any MTP speedup | **deferred - real gap, no gate yet** | CPU `kc_step_batch` exists, is token-exact, but at 28.1% acceptance costs 0.51x (a 5-row pass is about 3 plain rows). The Arc has no T-row verify loop; a GPU batch needs batched GEMV, GDN snapshot/rollback and K/V rollback - a multi-week design with no measured gate. |
| SU-2 | hook `pack_gemv_persist` into `intel_step`, removing ~200 ms of launch overhead | **false - measured negative** | Grouping same-input GEMVs was built: 27B **241.70 -> 330.63 ms/step (+36.8%)**, 2B 65.82 -> 75.96 (+15.4%), token-exact, then reverted. A submit is 0.0147 ms; 429 fewer submits are ~6.3 ms against ~95 ms more device time. A whole-step work list cannot exist because every layer folds its own input. |
| SU-3, SU-4, SU-5, SU-8, SU-9 | move norm+fold, GDN delta and attention to the device; each is a 46-61 ms host cost | **false** | All three already launch device kernels (K1, K5/K6 and K7-K10). The exclusive costs are `_norm_fold` **9.0 ms**, `_gdn_delta` **5.2 ms**, `_attn` **22.5 ms**; the 58.5/61.5/46.4 phase rows are inclusive and overlap. Device attention is opt-in (`KINDI_INTEL_ATTN=1`) because the fused path wins 9% at pos 5 but loses 19% at pos 400. |
| SU-6, SU-7 | seed the MTP head's K/V from the main model's rows `[pos-k:pos]`; acceptance 8% -> 25%+ | **false mechanism** | The head is its own gated-attention block with a 64-position ring; trunk K/V rows belong to another layer and cannot be copied into it. `mtp_cpu.Head.seed` exists (`seed_enabled` off by default) and measures 15/108 (13.9%), not 25%. |
| SU-8 (device argmax) | K11 is missing; decode downloads 993 KB of logits every step | **already fixed** | K11 exists (`intel_step.py:1989`) and is on by default (`KINDI_INTEL_ARGMAX`, line 1041); `_argmax_device` costs 2.6 ms/step and leaves the row on the device, so the 993 KB download does not happen. |
| SU-9 (device KV) | host-managed K/V writes cost each step; move to a device circular buffer with an atomic index | **deferred** | Host writes are priced at 23.1 ms/step. A device-side append/rollback is a real multi-week kernel and cache change with no measured gate; not a review fix. |
| SU-10, SU-11 | add per-position acceptance tracking and per-card k policies | **already measured** | `score_drafts` counts every offer by position/depth (`stats["pos"]`); the F3 sweep has 16 settings, all exact: k=2 is 6.9% / 8.6%, depth 1 carries the rate (5/60, 7/60). No code change reaches the 25% bar. |
| 5 / 6 | 233.7 -> ~100 -> ~50 ms and MTP 1.1-1.5x after the P0/P1 fixes | **false projections** | Estimates, not measurements. The only priced host levers are ~42 ms submit+setup and 23.1 ms writes; the persistent GEMV was negative. |
| Top P0 | fix four CRITICAL cache bugs and sync the worktree to main at `99b766a` | **closed** | Each cache claim is a row above; the worktree is at `82362c6`, and `main` is also `82362c6` here. No sync defect. |
| Top P1 | a CuPy arch-fix bug | **not reproducible** | The report gives no line or reproduction; `_cupy_arch_fix` clamps the requested compute capability to the device maximum and leaves the recorded install path intact. No change. |

### MTP comparison (`nemotron-3-ultra_MTP_Comparison_202611291850.txt`)

| claim | verdict |
|---|---|
| q40 45/45 identical, 2.098e-05 gap, 13/162 at k=4, i8 16/45 at 3.020 | **matches the tracked gate**; 16/45 is row identity, not acceptance |
| int8 acceptance 35.5% | **false conflation**; int8 accepts 11/162 (6.8%), a 0.85 share of q40 |
| CPU K/V seeding 8.3% -> 10.2% -> 13.9% | **real CPU variant**; seeding is off by default; there is no 25% measurement |
| MTP speedup 0.213x | **acceptance-derived model** `E[1+a]/(k+1)`, not wall-clock; there is no verify loop |
| CP1 GPU verify designed, not implemented; CP2 30.6%; CP3 AVX2 miss | **status only**; CP1 is deferred, CP2/CP3 are already recorded in `docs/MTP.md` |
| official 0.8.1 has none of this | **unverified**; the upstream release notes do not establish MTP contents, and no product action follows |
| "~6 months ahead" | **subjective**; no code action |

### What changed

- `kindi/convert.py`: `trits_from_raw` refuses a block that is not 28 bytes; `trits_from_slots`
  refuses a non-positive/non-multiple-of-4 group and a width other than `2 + group/4`. The old
  malformed-file failure was a bare NumPy reshape; the refusal now names the label, group and
  shape. Pinned by three tests in `tests/test_convert.py` (one per refusal shape).
- `AGENTS.md`: the historical `1546bf6` "1,959 x 0.1 ms ~= 200 ms" line and the `a3e8f09`
  "remaining walls 58.5/61.5/46.4" line now carry the measured correction; the HEAD and worktree
  cells name `82362c6`, and the review-round bullet points at this pass. This is the source the
  07:49 report quoted.
- `docs/development/AUDIT-TRIAGE-20261128.md`: the standing-correction block at the top and this
  section.
- No product code changed in the step, cache, engine or server paths; no new speed claim.

### Checks

- `python -m pytest -q tests/test_convert.py tests/test_mtp_cpu.py tests/test_agents_handoff.py tests/test_docs_links.py` -> **37 passed in 50.43 s**.
- `python -m pytest -q tests/test_convert.py tests/test_agents_handoff.py tests/test_docs_links.py tests/test_no_secrets.py` -> **37 passed in 91.27 s** after the record was appended.
- `python tools/check_claims.py` -> **OK, 72 gates / 778 numbers** re-derived.
- `python tools/check_python_quality.py` -> **exit 0**: Ruff 189/189, mypy 53/53, Pyright 815/829, Pylint 245/245.
- `python -m compileall -q kindi/convert.py` -> 0; `git diff --check` -> clean.
- Not run: full CPU suite, full covered gate, any Arc/GPU run, or a model-scale conversion. The
  report's runtime claims were checked against the tracked pages and the current code, not
  re-executed.

### Deepen

The recurring ~200 ms premise was not a code bug; it was a stale handoff line that the audits
quote. Correcting the source and putting the correction at the top of this record is the durable
fix; the measured persistent-GEMV negative remains the answer. The convert guard is the only code
change because the other "critical" findings were either already implemented (`Kernels`, the 404
envelope, keepalive validation, fallback metrics) or false by construction (`_State`, `_to_dev`,
the side stream, the convert loops). The real open performance items stay CP1 GPU verify and MTP
acceptance; neither has a measured gate yet.

## 2026-11-30: `Buffy_ReviewAudit_202611300939.txt` (session/server review)

This is the fourth report from 2026-11-30; the 07:49 section above did not cover it. It was written
read-only against `82362c6` and reproduced S4, S6 and S8 in a temporary store. Re-checked at the
current tree. It is a session/server review, not a performance report: it does not revive the
~200 ms launch premise (the standing measured correction at the top still applies).

### Should fix

| ID | finding | verdict | evidence |
|---|---|---|---|
| S0 | a non-loopback bind with no API key only warns and serves every route | **fixed** | `create_app` now refuses before building the engine unless the bind is loopback or `KINDI_ALLOW_NO_AUTH=1` is explicit; `install.sh` sets that override only for `--lan --api-key none`; `SECURITY.md` documents the policy. Tests cover the refusal (and that no engine was built) and the explicit override. |
| S1 | the catch-all 500 handler discards the exception and the request id | **fixed** | `_unhandled` logs method, path and exception, prints the traceback, calls `_access(..., error=...)`, and preserves `X-Request-ID`. The generic body is unchanged. |
| S2 | six route-level 500s returned raw exception text | **fixed** | one `_log_internal`/`_internal_message` pair is used on all six paths (Ollama NDJSON and buffered, OpenAI SSE and buffered, Anthropic SSE and buffered). Arbitrary exceptions become `internal server error`; `EngineFault` keeps its deliberate, path-free NaN diagnostic (the existing contract test). Streaming call sites pass the request's `meta` explicitly because the pump runs on the scheduler thread, where `_CURRENT` is empty. Tests force a path-bearing `RuntimeError` on both a buffered and a streaming request and check the client body, request id and server log. |
| S3 | tokenize/detokenize ran on the event loop, without the limiter, over a 16 MiB body, with no id validation | **fixed** | both routes call `_rate_limited`; plain text tokenization and detokenization run in `run_in_executor`; text is capped at 1,000,000 characters and ids at 100,000; booleans are validated (JSON 0 is false); tokens must be a list of non-bool ints in the vocabulary; tokenizer index/key/value/type errors become 400. Tests cover the caps, flags, non-integer/bool/out-of-range ids and a successful call. |
| S4 | `SessionStore.path()` trusted `sid`; the CLI passes argv straight in | **fixed** | `path()` now requires exactly 12 lowercase hex characters and raises `KeyError` otherwise, so the CLI and HTTP get the same invariant; `get()` goes through it. Tests try `../escape`, `..`, short/uppercase ids. |
| S5 | POSIX session files used umask permissions and were not fsynced; exports were plain writes | **fixed** | the store directory is created/chmodded 0700, one `_write_text` helper creates a unique temp with `O_EXCL` 0600, flushes and fsyncs before `os.replace`, and removes the temp on failure; both `_save` and `export_file` use it. The POSIX mode test is skipped on this Windows host (it cannot exercise the bits); the writer path is exercised by every session test. |
| S6 | the Markdown round trip promoted `## System`, changed the title and status from message text | **fixed** | each body is written inside a backtick fence longer than any run in it and labelled `kindi-message`; the parser treats that body as opaque. Titles are flattened at `create()` and again when exported, for every separator `str.splitlines()` recognizes (`\v`, `\f`, `\x1c-\x1e`, `\x85`, `\u2028`, `\u2029`) as well as CR/LF. Old unfenced exports remain readable, with metadata parsed only before the first message. Tests round-trip `## System`, `# not a title`, `- status: resolved` and a code fence inside an assistant message, and flatten the Unicode separators. |
| S7 | session read-modify-write is safe only inside one server process; CLI and server can lose an update | **fixed** | every mutation (`add_message`, `mark_read`, `set_protected`, `append_messages`, `prune`, `set_status`, `add_tag`, `remove_tag`) holds `_store_lock`: a process-wide `RLock` plus a file lock next to the store (`fcntl.flock` on POSIX, `msvcrt.locking` on Windows) for the whole load-modify-save sequence, not just the atomic replace. `create()` now builds the whole session and writes it once under the same lock (a bad role leaves no file), instead of saving per message and then overwriting with a final unlocked save. A two-store threaded test with a widened save window and a two-interpreter test both keep both appends; the lock file is `.lock`, outside the `.json` scan. SQLite (W1) remains an optional structural replacement, not required for correctness now. |
| S8 | a corrupt or non-object session file became a 500 and could take out the listing | **fixed** | one `_record_error` schema check now covers id, title, created/updated strings, status, message roles/content, tags, unread and protected; `list()` skips malformed records and filename mismatches, `get()` also refuses a record whose id differs from the requested filename, and `get()`/`_coerce` refuse malformed records with a named `ValueError`. `_session_or_none` logs a corrupt record and returns a generic 500 for one id. Tests write `[]`, invalid JSON, and valid ids with `messages: 3`, `tags: 3`, numeric `updated` and an unknown status beside a good session: the list stays 200, stats stay safe, and the bad read is the named 500. |
| S9 | the NVIDIA container-toolkit key is imported without a fingerprint pin | **deferred - external pin** | fixing it requires the current full fingerprint from a trusted NVIDIA source; inventing or reading one from the same origin would not authenticate it. This is a privileged installer path, so it stays open with the installer owner rather than changing the pipeline on an unverified value. |
| S10 | `create_app` is a 1,080-line closure with duplicated error paths | **partial - first slice fixed** | the shared 500 renderer, request-id logging and tokenizer helpers are now single owners (S1/S2/S3). Splitting the dialects/session router into modules is a mechanical follow-up, not needed to fix a live defect. |
| S11 | `SessionStore` mixes repository, Markdown codec, retention and policy | **deferred - design debt** | the live correctness defects S4/S5/S6/S7/S8 are fixed inside the class. Splitting the repository/codec is a larger refactor with no measured failure; it belongs with an optional W1 migration, not before it. |

### Nits

| ID | finding | verdict |
|---|---|---|
| N1 | `relay_sse` submitted the pump before its `try`, leaking the gate slot if submit failed | **fixed** - the future is created inside the `try`; if it was never created the relay releases the slot itself. `tests/test_relay_slot.py` has a rejecting-scheduler test that fails against the old order. |
| N2 | JSON `0` was treated as true for `add_special_tokens`/`return_tokens` | **fixed** - both are validated as booleans or 0/1, and `return_tokens` is checked before tokenization. |
| N3 | a failed `json.dump` left a `.tmp` file in the store | **fixed** - `_write_text` unlinks its unique temp on any failure. |
| N4 | `Turns` wrote `meta.json` without the fsync/rename helper | **fixed** - it now calls the existing `_dump_json` (temp + fsync + replace). |
| N5 | `mtp_ready()`/`dspine_ready()` trust a `.sha256-ok` marker and never re-check the file | **deferred - installer hardening** - the main model path already checks size; doing the same here needs a marker format change and installer tests, not a server change. |
| N6 | the Ubuntu rootfs checksum is fetched from the same origin as the tarball | **deferred with W7** - pinning a value in `install.ps1` before signing exists would only move the trust anchor; the release owner needs to publish signed artifacts. |
| N7 | conversion writes pack files directly and can leave an old manifest beside partial data | **fixed** - `kindi.convert.convert_atomic` builds in a sibling `out.tmp-<id>`, writes a swap marker, renames an existing pack to `out.kindi-old`, swaps the complete new tree in, and only then removes the marker/backup; any exception leaves the old pack and removes the temp, and `_recover_pack` restores an interrupted swap on the next conversion. A per-output `flock`/`msvcrt` lock serializes two converters so recovery cannot delete another build. `cmd_convert` and `kindi catalog use` both use it. Seven atomic tests cover a failed build, a failed swap restore, crash recovery, a non-ASCII output path, a failed backup cleanup that keeps its marker, two-process serialization, and a successful swap; a catalog test proves a failed `use` build keeps the old pack. |
| N8 | rate limiting is per uvicorn-resolved peer; `FORWARDED_ALLOW_IPS=*` allows spoofing | **documented** - `SECURITY.md` now says to keep `FORWARDED_ALLOW_IPS` to the proxy addresses and never `*`; the code does not read `X-Forwarded-For` itself. |
| N9 | malformed GGUF metadata type indexes `_SCALAR` directly; tensor extents are not checked against EOF | **deferred - parser hardening** - packs are trusted input per `SECURITY.md`, and the loaders' short-read checks remain the second line. A named `ValueError` plus span validation is worthwhile but not a remote boundary; no change in this pass. |
| N10 | a one-line `sse()` wrapper shadowed the generator named `_sse` | **fixed** - the OpenAI stream is `stream_chat`/`_chat_events`, the Anthropic stream is `stream_anthropic`; there is one name per stream. |

### Big wins

| ID | recommendation | verdict |
|---|---|---|
| W1 | replace the JSON store with SQLite or an append-only log | **deferred - optional now** | S7's cross-process lock and the schema check close the data-loss/corruption defects without a storage migration. SQLite would still remove the every-file scan and make future queries easier, but it is a structural change with no measured failure left to fix. |
| W2 | split `create_app` and give every route one error renderer | **partial** - the renderer/logging/request-id slice is fixed (S1/S2); the router split is deferred with S10. |
| W3 | move tokenization and grammar/schema compilation off the event loop with budgets | **tokenizer part fixed** - both tokenizer calls are in the executor with length/id caps and rate limits. Grammar/schema compilation already has its own bounded compile path and was not moved in this pass. |
| W4 | make the network policy fail-closed and document proxy trust | **fixed** - S0 fail-closed with the explicit override, installer wiring and `SECURITY.md`; N8 documented. |
| W5 | index the opening cache and session list; measure 1k/10k first | **deferred - no measurement** - no 1k/10k latency number exists, so an index would be an unmeasured change. Recorded as a benchmark-first item. |
| W6 | make pack conversion atomic | **fixed with N7** - the sibling temp/backup swap is the same-volume solution; a failed conversion cannot publish a partial tree. |
| W7 | signed release artifacts and a verifier | **deferred - release owner** - needs a signing key and a published verification command; not a code change this tree can authenticate alone. |
| W8 | add regressions for the review's invariants | **done for the code paths** - traversal ids, `[]`/invalid JSON, malformed-field records, Markdown role promotion, POSIX permissions (test present, skipped on Windows), generic 500 + request id (buffered and streaming), tokenizer caps/flags and bad detokenize ids, the relay submit failure, and threaded/two-interpreter concurrent appends are pinned. The 16 MiB health-stall load test was not run; the tokenizer calls are off the event loop, but no load harness measured health latency. |

### What changed

- `kindi/sessions.py`: 12-hex `path()` guard; 0700 directory and 0600 atomic writer with
  flush/fsync/replace and temp cleanup for sessions and exports; one `_record_error` schema check
  in `get()`/`list()`/`_coerce`; process-wide plus file lock around every read-modify-save
  mutation; `create()` builds and saves the whole session once under that lock; flattened titles
  for all `splitlines()` separators; fenced `kindi-message`
  export/import with old-format fallback and metadata only before the first message.
- `kindi/server.py`: fail-closed non-loopback/no-key startup with `KINDI_ALLOW_NO_AUTH=1`
  override; logged catch-all 500 with `X-Request-ID`; shared generic 500 renderer on all six
  route paths (EngineFault keeps its safe NaN diagnostic), with streaming call sites passing
  their request `meta` explicitly; corrupt session read becomes a logged generic 500; tokenizer
  rate limits, caps, bool/ID validation and executor dispatch; relay submit inside the `try`;
  one name per stream.
- `kindi/cache.py`: `Turns` meta uses `_dump_json` (fsync before replace).
- `kindi/convert.py` / `kindi/__main__.py` / `kindi/catalog.py`: `convert_atomic` builds a pack
  in a sibling temp directory under a per-output lock, writes a swap marker, and swaps it in
  with a recoverable backup; both `cmd_convert` and `kindi catalog use` call it.
- `install.sh`: passes `KINDI_ALLOW_NO_AUTH=1` only for `--lan --api-key none`; `SECURITY.md`
  documents the policy and trusted-proxy setting; `docs/CONFIGURATION-REFERENCE.md` regenerated
  for the new environment read.
- Tests: `tests/test_sessions.py` (one locked create save, bad role leaves no file, traversal, corrupt/non-object/malformed-field files, fenced
  round trip, title separators, concurrent stores, POSIX permissions), `tests/test_server_sessions.py`
  (corrupt listing/single read), `tests/test_server.py` (bind refusal/override, generic 500/request
  id on buffered and streaming paths, tokenizer caps/flags, detokenize ids), `tests/test_relay_slot.py`
  (submit failure), `tests/test_installer_cards.py` (`--lan` no-key override),
  `tests/test_convert.py` (failed build keeps the old pack; failed swap restores it; crash recovery;
non-ASCII output; failed cleanup keeps its marker; two-process serialization; successful swap
leaves no temp/backup), `tests/test_catalog_use.py` (the existing verification cases plus a failed `use` build that
keeps the old pack).

### Checks

- `python -m pytest -q tests/test_convert.py tests/test_catalog_use.py tests/test_server.py tests/test_sessions.py tests/test_server_sessions.py tests/test_relay_slot.py tests/test_turn_durability.py tests/test_property_cache.py tests/test_cache_decisions.py tests/test_installer_cards.py tests/test_config_reference.py tests/test_ci_config.py tests/test_agents_handoff.py tests/test_docs_links.py tests/test_no_secrets.py` -> **286 passed, 1 skipped** (the POSIX permission test is the skip).
- `python tools/check_claims.py` -> **OK, 72 gates / 778 numbers** re-derived, 9 docs keep their quotes, 15 benchmark citations listed as debt.
- `python tools/check_python_quality.py` -> **exit 0**: Ruff 189/189, mypy 53/53, Pyright 815/829, Pylint 245/245.
- `python -m kindi.config_reference --check` -> 0; `python -m compileall -q kindi/server.py kindi/sessions.py kindi/cache.py kindi/convert.py kindi/__main__.py` -> 0; `bash -n install.sh` -> 0; `git diff --check` -> clean.
- Full CPU suite, covered gate, Arc/GPU run and any load test were **not** run. S5's POSIX permission test is skipped on Windows, so its mode bits are unverified on this host.

### Deepen

The report's three reproduced defects were the valuable part and are closed at their cause: the
store, not just the HTTP router, now owns the id invariant; message text is opaque in the export
format; and a bad file cannot take down the listing. The network fix removes the warning-only gap
without making an implicit policy change: the installer's explicit `--api-key none --lan` path sets
the override. What remains is the optional SQLite/structure work (W1/S11), an external NVIDIA
fingerprint (S9), same-origin installer trust (N5/N6/W7), and GGUF/indexing hardening (N9/W5) -
none of which is safe to fake in this pass. No finding was closed by weakening a test or the quality
baseline.

## 2026-11-30: `nemotron-3-ultra_ReviewAudit_202611301856.txt` (re-report of the 17:36 list)

The report is present at the worktree root but ignored by `*_ReviewAudit_*.txt` (`.gitignore:40`), so the
ignore-aware `glob` missed it; this triages the file's full content, including the Nits section the pasted
backlog omitted. Every blocker and should-fix is an item already verified in the 2026-11-30 07:49
external-audit section above (which re-triaged the 17:36 premise); its Big Wins restate the measured
corrections at the top of this document and the Arc kernel history. Re-checked
at `11b853f` with the focused tests below: no behaviour change is warranted. The edits are documentation
plus one test: `_turn_state`'s docstring said a `_State` "completes itself", which is what the report read
as a side effect, so it now says the predicate only looks `__iter__` up; a real-`_State` test fails if the
predicate ever iterates. `_kv_mode`, `_to_dev` and `trits_from_raw` now state their startup, resume and
vectorization contracts.

### Blockers

| ID | finding | verdict | evidence |
|---|---|---|---|
| B-1 | `_kv_mode` raises `SystemExit` on a bad `KINDI_KV`, crashing the process instead of raising `ValueError` | **dismissed - startup contract** | `engine.py:84-102` is called only from `Engine.__init__`, which already refuses a missing CuPy, an unsupported pack format and a bad layer range the same way: a one-line message and exit 1, no traceback, before a model is loaded. `tests/test_plain_kv.py` pins the fp16 default, the q8_0 opt-in and the named `SystemExit` for `k8v4`/`fp32` from both the env and the argument. A `ValueError` here would traceback at server import unless every caller wrapped it; a library-API error type is a separate design, not a live crash. |
| B-2 | `_turn_state` triggers `_State.__iter__`, a blocking host copy inside a predicate | **false positive; docstring fixed and pinned** | `hasattr(st, "__iter__")` looks the attribute up without calling it. `_State.__iter__` (`cache.py:1026-1032`) completes the slot only when `_iter_state` does `tuple(st)`. The new test builds a real `_State` whose slot raises on `complete` and asserts `_turn_state` is True, so a change to `tuple(st)` fails instead of completing a checkpoint inside a check. |
| B-3 | `_to_dev` copies the full K/V prefix (2.1 GB for 27B) instead of a delta | **closed - resume contract** | `cache.py:197-208` restores `src[:pos]` in place. The parked rows are content-addressed to this conversation and the engine's rows at that point belong to whichever sequence ran last, so a suffix delta could mix two sequences; the in-place `.set` is the fix for the temporary 2.1 GB copy (27B/65,536 context). |
| B-4 | `KEEPALIVE_S` accepts 0/negative/non-numeric at runtime, no max bound | **fixed** | both servers read `config.env_seconds` (`server.py:74`, `dsv41_server.py:73`), which names the variable, refuses a non-number/<= 0, and now refuses a value above 3600 s; `tests/test_env_seconds.py` covers unset/empty, a positive value, `abc`, `0`/`-1`/`-0.5`, 3600/3601 and both servers' use of the helper. |

### Should fix

| ID | finding | verdict | evidence |
|---|---|---|---|
| S-1 | `PINNED` default ON on Windows/WSL2 can exhaust the pinned pool | **closed - measured default** | WDDM pinned copies took the first token from 1.52 to 0.98 s (issue #4); a failed allocation falls back to pageable and increments `PINNED_FALLBACKS`, exposed as `kindi_ckpt_pinned_fallback_total` (`server.py:2088-2090`). |
| S-2 | `STREAM` default ON for multi-slot competes on a single-queue GPU | **closed - import isolation** | `cache.py:78-82` (`STREAM`) only defaults on when `KINDI_SLOTS` is neither `0` nor `1`; `STREAM` is off otherwise. The Arc path is `intel.py`/`intel_step.py`, and neither imports `cache.py` (only `server.py`, `spec.py` and `tandem.py` do), so it cannot put Arc copies on that stream. |
| S-3 | `trits_from_raw` has Python loops, 5.6M iterations for 27B | **false positive** | `convert.py:67-87`: the three loops walk the 5/5/4 byte planes; each body is a block-wide NumPy stage (a few vector ops), so the work is 14 stages for any block count, not 128 Python steps per block. Values are pinned in `tests/test_convert.py`. |
| S-4 | `trits_from_slots` allocates a temp array in a loop | **false positive** | `convert.py:90-109` has no loop: it validates the group and shape, then one shift/mask over the whole block array. Its exactness is pinned beside S-3's. |
| S-5 | `KERNELS` tuple is unsorted (107 names) | **dismissed - cosmetic** | the tuple is a registration/list inventory; order is not read. Sorting it is churn with no behavioural effect. |
| S-6 | `DEFAULT_DIMS` silently gives 27B packs 2B dimensions | **closed - legacy compatibility** | `load_json` raises before dimensions are read when the manifest is missing/corrupt; the default exists for old 2B packs that predate the key, and `convert.py:339` writes dimensions for every new pack. A pack whose metadata is wrong is malformed input, not a supported model. |
| S-7 | `pack_gemv_persist` is implemented but not hooked (200 ms launch overhead) | **closed - measured negative** | grouping each phase's same-input GEMVs took the 27B from 241.70 to 330.63 ms/step (+36.8%) and the 2B from 65.82 to 75.96 (+15.4%), token-exact, then was reverted; `docs/benchmarks/2026-11-29-i7-8086k-arc-a770-step-persist-gemv/`. A submit is 0.0147 ms, so 429 fewer enqueues are worth ~6 ms against ~95 ms more device time. |
| S-8 | fused attention loses +66% at 1,050 tokens | **documented / opt-in** | the fused path is default off and measured: +9% at position 5, -19% at position 400 on the A770; device attention stays opt-in until a long-context win exists. The report's own number is why it is not the default. |
| S-9 | MTP acceptance 8% at k=4 (0.213x, negative) | **open milestone - not a defect** | k=4 is 13/162 (8.0%), k=1 is 3/45 (6.7%), and `0.213x` is the acceptance-derived model, not a wall-clock result. The CPU does have a batched verify loop (`mtp_cpu.speculative_decode` -> `cpu.step_batch`/`kc_step_batch`), and it is slower: 0.51x at k=4 (28.1% acceptance, 4/4 token-exact) and 0.27x at k=1, so batching alone is not enough. The Arc has no T-row verify kernel and there is no serving-path MTP loop; BW-1 is that device work, not a setting. |
| S-10 | `ContextOverflow` leaks token counts in the HTTP 400 | **closed - client-known counts** | `gen_common.py:17-21` uses OpenAI's recognized `context_length_exceeded` wording; the prompt count is already returned in `usage` and the context maximum is published model metadata; no prompt text, ids or structure is included. Clients (litellm/OpenAI SDK) shorten the conversation on this message. |
| S-11 | side-stream event on the null stream races | **closed - ordered events** | each side-stream copy is preceded by its event record in issue order, and the Arc path does not use `cache.py` (S-2), so there is no null-stream copy to race. |
| S-12 | silent fallbacks mask CuPy errors | **already fixed** | allocation failures increment the exposed fallback counter; non-allocation CuPy errors propagate. Non-contiguous views take the documented `_host_rows` path, not a swallowed exception. |

### Nits

| ID | finding | verdict | evidence |
|---|---|---|---|
| N-1 | `KINDI_SPLIT_GROUPS` accepts zero/negative/oversized values | **closed - low** | `engine.py:247` uses `int()`, so a non-number exits at startup; `:553` uses the value only as a column-split threshold, so <=0 disables the split and a large value only widens the heuristic. It sizes no allocation or launch. |
| N-2 | `KERNELS` is unsorted | **dismissed - duplicate** | the same item as S-5; registration order is not read anywhere. |
| N-3 | `_iter_state` returns a tuple of `_State` objects | **false positive** | `_State.__iter__` returns `(host[:n], host[n:])` arrays (`cache.py:1026-1032`), and `_iter_state` returns `(st[0], st[1])` for a tuple or `tuple(st)` otherwise, so the result is always arrays. |
| N-4 | the server docstring describes old overflow behavior | **false positive** | the docstring only says a too-long prompt is a 400 with `context_length_exceeded`; that is still the behavior. The count wording is S-10, closed. |
| N-5 | device attention's refusal does not name the workaround | **already fixed** | `intel_step.py:264` says `KINDI_KV=%s needs host attention; unset KINDI_INTEL_ATTN ...`. |
| N-6 | `work_lists` builds `soffs` in bytes but the kernel indexes elements | **fixed in `3cedac5`** | `intel_pack.py:133` documents element offsets, `:352` builds them from `rows * phases`, and the kernel at `:159` indexes by element. |
| N-7 | drop Python 3.6 constraints in `backends/base.py` | **deferred - image constraint** | the CUDA image is Ubuntu 18.04 / Python 3.6 (`docs/DOCKER.md:13`), and `backends/base.py:9` names the constraint; dropping it is a release-image change, not a cleanup. |
| N-8 | use `np.allclose` for the Q2_0 scale equality check | **dismissed - would hide a real mismatch** | `q2_groups` refuses two different 64-group scales because the pack stores one scale per 128 weights; a legacy group-128 file is exactly what the equality check catches, and `allclose` would accept a rounded mismatch and quantize wrong. |
| N-9 | `_dir_bytes` follows symlinks when accounting a turn | **fixed** | one `_regular_size` helper (`os.lstat` + `stat.S_ISREG`) now owns the rule for `_dir_bytes` and both block scans (startup and post-write), so a symlink or subdirectory can neither inflate a turn's bytes nor enter the block map. Pinned by `test_dir_bytes_counts_only_regular_files` and `test_a_directory_in_blocks_is_not_a_saved_block`. |
| N-10 | `_CURRENT` default `None` crashes `_log_internal` | **false positive** | `_log_internal` substitutes `_CURRENT.get() or {}` (`server.py:1572`), and the middleware sets a dict; the cited line predates that guard. |

### Big wins

| ID | recommendation | verdict |
|---|---|---|
| BW-1 | CP1 GPU batched verify kernel (`kc_step_batch` CUDA) | **deferred - device work** - the only path to a real MTP speedup is correct, but it needs a CUDA kernel and a CUDA host; no driver is attached here, and the Arc has no batch kernel either (k=1 3/45). |
| BW-2 | hook `pack_gemv_persist` into `intel_step.py` | **closed - measured negative**, same evidence as S-7. |
| BW-3, BW-4, BW-5 | fuse norm+fold, move GDN delta and attention to the device | **premise corrected** - K1/K5/K6 and the K7-K10 attention path already run on the device; 58.5/61.5/46.4 ms are inclusive phase timers, the exclusive costs are 9.0/5.2/22.5 ms, and device attention is opt-in because it loses at long context. |
| BW-6 | MTP head K/V seeding for higher acceptance | **deferred - research** - needs the verify loop (BW-1) before an acceptance gain can become a speedup; no 25%+ measurement exists. |
| BW-7 | device argmax | **done on both engines** - the Arc defaults `KINDI_INTEL_ARGMAX=1` (`intel_step.py:1095`) and returns `_argmax_device` (`:1909`); K11 landed 2026-11-27 with 8 B back instead of 993 KiB and 586.314 -> 583.914/583.310 ms/step (`docs/INTEL-ARC-KERNELS.md`). The CUDA `k_argmax` (`kindi.cu:706`, registered in `KERNELS` at `engine.py:70`) is used by every head path (`engine.py:930-966`), so no logits row crosses PCIe there either. |
| BW-8 | device-side KV cache management | **deferred - structural** - belongs with the Arc device path and has no measured failure driving it now. |
| BW-9 | per-position acceptance sweep | **done** - `score_drafts` counts every offer by position and depth; the 16-setting 2026-11-26 sweep is tracked, k=2 is 6.9% (family A) / 8.6% (B), all `exact: true`, no speed claim. |
| BW-10 | Linux A770 16 GB host | **deferred - hardware** - acquisition/platform work, not code. |

### Unassessed items

| Item | verdict |
|---|---|
| CUDA kernels / CPU engine source | the audit says it did not receive them, so its rows about the 107 kernels are unassessed, not findings. The tree's kernel gates and claims check are the local evidence; no CUDA run is possible on this host. |
| GPU CI runner | **deferred - infrastructure** - no GPU runner is attached; every device gate here is manual. |
| Dory "token 0 1091 vs 1784" | **stale** - 1091 was a llama-cli UI marker, retracted; the current reference matches 3/4 Arc goldens at both k=1 and k=2 (p2 is token 4 at k=1 and token 0 at k=2; host p4 15/32), and the remaining gap is the forward pass, not the loader. |
| Inkling 2 Mini on Arc | **deferred - VRAM/backend** - 16.6 GB against ~15.9 GiB, and there is no OpenCL path: it needs a MoE expert-dispatch kernel plus the host-RAM expert lane first. |
| coverage 42.99% vs 46.36% | **not comparable** - 42.99% was the covered gate at `49ffcbb` (2,076 tests, 46 per-module floors green); the suite has since grown and the later covered round measured 43.76%. The enforceable gate is the per-module floors, not a percentage across different module sets. |

### What changed

- `kindi/cache.py`: `_turn_state` says it is a predicate and that `_iter_state` completes the copy; `_to_dev` says the whole prefix is the resume unit; `_regular_size` (`os.lstat` + `stat.S_ISREG`) now owns the regular-file rule for `_dir_bytes` and both block scans, so a symlink or subdirectory cannot inflate a turn's bytes or enter the block map.
- `kindi/engine.py` / `kindi/convert.py`: `_kv_mode` names the startup-`SystemExit` contract; `trits_from_raw` says its loops are the 14 bit-plane stages, each vectorized over all blocks.
- `tests/test_turn_durability.py`: a real-`_State` purity test whose slot raises if `complete` is called.
- This section, and the 18:56 round in `AGENTS.md`.

### Checks

- `python -m pytest -q tests/test_plain_kv.py tests/test_env_seconds.py tests/test_turn_durability.py tests/test_convert.py tests/test_agents_handoff.py` -> **62 passed** (the N-9 symlink half runs only where link creation is permitted; the subdirectory and block-directory cases run here).
- `git diff --check` -> clean.
- Not run: the full CPU suite, claims/quality/coverage gates and any Arc/GPU run. The changes are docstrings and one CPU-only test, so the targeted run is the relevant check.

### Deepen

The reports recur for a reason this round can act on: the closure evidence lives in a long ledger while
the code said the opposite (`_turn_state` "completes itself") and the measured corrections sat
mid-document. The docstring and its predicate test now state the cause-level truth, and the standing
corrections remain the first section. The rest are not closable by prose: BW-1 needs a CUDA batch verify
kernel (the CPU one exists and is 0.51x) and BW-6 needs it before acceptance can pay off; B-1's
`SystemExit` is the constructor's contract unless this becomes a library API. No finding was closed by weakening a test.

## 2026-11-30 22:19 re-report: `nemotron-3-ultra_ReviewAudit_202611302219.txt`

The 22:19 file is the 18:56 report re-issued against `a0d9416`; a diff shows only the title/timestamp,
the updated 74-gate/794-number snapshot, the N-9 "fixed" note and the Dory p2 wording changed. Every
B/S/N/BW row therefore resolves to the 18:56 section above; the newer snapshot does not make any
dismissed measurement finding return. The one still-open **blocker**, B-4's missing upper bound, is
fixed in the 18:56 row above: `config.KEEPALIVE_MAX_S` is 3600 s, both servers pass it through
`env_seconds_or_exit`, and `tests/test_env_seconds.py` pins 3600 accepted / 3601 refused, clean
startup, and the relay waiting path. It is a startup-knob hardening, not a change to the keepalive
default or the streaming contract. S-9/BW-1/BW-6/BW-10, GPU CI and coverage remain deferred/open;
no other product code changed for this re-report.

## 2026-12-01: `nemotron-3-ultra_ReviewAudit_202612010635.txt` (principal-architect re-report)

The report was written read-only against `5806f4e` (the last content tip; the handoff commit `787c5c9`
was one above it) and is the third re-report of the 2026-11-30 lists. Its line numbers have drifted - it
cites `_Device` at `intel_step.py:1073-1101`, where the class starts at 895 and `_build` at 972 - so the
evidence below cites the last audited tree, `0961dbe` (content `f33d4e5`); this section's own commit
carries the final audit follow-ups and `AGENTS.md` names its hash. Every QW/HIF row except one is
already fixed, a deliberate contract, or a false premise; the SU list is the same strategic backlog.
**HIF-9 is a real, new defect** and is fixed in this pass: a program object leaked when `clBuildProgram`
failed. The fix is host-testable and is pinned without a GPU. The only other product change is the
robustness fix the audits of this fix produced: `make_engine` now reads `kindi_pack.json` once and refuses
a missing, corrupt or non-object manifest by name instead of letting a raw traceback escape.

### Quick wins

| ID | finding | verdict | evidence |
|---|---|---|---|
| QW-1 | `_kv_mode` raises `SystemExit` on a bad `KINDI_KV` instead of `ValueError` | **dismissed - startup contract** | `engine.py:84-102` is reached only from `Engine.__init__`, which refuses a missing CuPy, an unsupported pack format and a bad layer range the same way: a named one-line message and exit 1 before a model is loaded. `tests/test_plain_kv.py` pins the fp16 default, the q8_0 opt-in and the named `SystemExit` from both the env and the argument. A `ValueError` here would traceback at server import unless every caller wrapped it; a library error type is a separate design. |
| QW-2 | `KINDI_CKPT_PINNED` defaults on under WDDM and can exhaust the pinned pool silently | **closed - measured default** | WDDM pinned copies took the first token from 1.52 to 0.98 s (issue #4). A failed allocation falls back to pageable and increments `PINNED_FALLBACKS`, exposed as `kindi_ckpt_pinned_fallback_total`. An alert threshold is new policy; the fallback is already counted, not silent. |
| QW-3 | `KINDI_CKPT_STREAM` defaults on for multi-slot and contends on a single-queue device | **closed - import isolation** | `cache.py:84` enables `STREAM` only when `KINDI_SLOTS` is neither `0` nor `1`. The Arc path is `intel_step`/`intel_run`, and neither imports `cache.py`, so the A770's single compute queue never takes the side stream; the CUDA path records an event before each side-stream wait (`cache.py:138-142`). |
| QW-4 | `KEEPALIVE_S` accepts 0, negative or non-numeric; no upper bound | **fixed** | `config.env_seconds` refuses a non-number, `<= 0`, and (for keepalive) values above 3600 s; `tests/test_env_seconds.py` pins all four cases. The 10 s default remains 30x shorter than Node's 300 s body timeout, and the cap is documented in `docs/CONFIGURATION.md`. |
| QW-5 | `KINDI_SPLIT_GROUPS` accepts zero/negative/oversized values | **closed - low** | `engine.py:247` uses `int()`, so a non-number exits at startup. `:553` uses the value only as a column-split threshold: `<= 0` disables the split and a large value only widens the heuristic. It sizes no allocation or launch. |
| QW-6 | the 107-name `KERNELS` tuple is unsorted | **dismissed - cosmetic** | the tuple is a registration/inventory list; nothing reads its order, and every name is resolved at startup. Sorting is churn with no behavioural effect. |
| QW-7 | `_CURRENT` defaults to `None`, so `_log_internal` crashes on `meta.get("id")` | **false positive** | `server.py:117` does default to `None`, but every read substitutes `_CURRENT.get() or {}` (`:1572`, `:1703`, `:2232`, `:2483`) or falls back from `request.state` (`:1444`), and the middleware sets a dict (`:1540`). The cited crash path predates the guard. |
| QW-8 | the Q2_0 scale check should use `np.allclose` | **dismissed - would hide a real mismatch** | `q2_groups` refuses two different 64-group scales because the pack stores one scale per 128 weights. A legacy group-128 file is exactly what the equality check catches; `allclose` would accept a rounded mismatch and quantize wrong. |
| QW-9 | `_turn_state`'s `hasattr` triggers `_State.__iter__`, a blocking host copy | **false positive; docstring and test fixed 2026-11-30** | `hasattr` looks `__iter__` up without calling it. `_turn_state` is the predicate (`cache.py:186-195`); `_iter_state` is the action that completes the copy (`cache.py:176-183`). `tests/test_turn_durability.py` builds a real `_State` whose slot raises on `complete` and asserts the predicate is True, so a change to `tuple(st)` fails instead of completing a checkpoint inside a check. |
| QW-10 | `_kv_mode` is duplicated and the Arc message does not name the workaround | **closed - separate mode sets; message already names it** | `engine.py:84` serves the plain engine (`f16`/`q8_0`), `intel_step.py:244` serves the Arc host cache (`f16`/`q8_0`/`k8v4` plus the experimental gate and the 32-value block rule), and the CUDA cache has its own mode set. Consolidating them would merge different legal values and error policies. The Arc refusal at `:264` already says `KINDI_KV=%s needs host attention; unset KINDI_INTEL_ATTN`. The report's `cache.py:_kv_mode` does not exist. |

### High-impact structural fixes

| ID | finding | verdict | evidence |
|---|---|---|---|
| HIF-1 | `_iter_state`/`_turn_state` silently trigger a blocking host copy; the return type varies | **false positive** | same evidence as QW-9. The return type does not vary: `_iter_state` returns `(st[0], st[1])` for a tuple and `tuple(st)` otherwise, and `_State.__iter__` yields `(host[:n], host[n:])` arrays. A real-`_State` purity test pins the predicate. |
| HIF-2 | `_to_dev` copies the whole K/V prefix (~2.1 GB at 27B/65K) instead of a delta | **closed - resume contract** | `cache.py:198-209` restores `src[:pos]` in place. The parked rows belong to this conversation and the rows already in the engine belong to whichever sequence ran last, so a suffix delta could mix two sequences. The in-place `.set` is the fix for the temporary device copy, and the docstring states the contract. |
| HIF-3 | the side-stream event is recorded on the null stream, so the copy can race compute | **closed - ordered events** | `cache.py:138-142`: the event is recorded on `cp.cuda.Stream.null` after the work queued so far, and each side stream waits on it before copying. Later null-stream work is not an input to that copy. The Arc path does not import `cache.py` (QW-3), so there is no null-stream copy there. |
| HIF-4 | `_host_many` catches all exceptions and silently falls back | **false premise** | `cache.py:122-168` has no `try/except`: the only fallbacks are the documented ones (STREAM off, a non-contiguous view, a pinned allocation failure), and the pinned failure is counted in `PINNED_FALLBACKS`. Non-allocation CuPy errors propagate. |
| HIF-5 | a 27B pack without `dimensions` silently loads with 2B dimensions | **closed - legacy compatibility** | `engine.py:177` merges `DEFAULT_DIMS` with the manifest's `dimensions`; `load_json` raises before this when `kindi_pack.json` is missing or corrupt, and every current converter writes the key. The fallback exists for old 2B packs that predate it; a pack with wrong metadata is malformed input, not a supported model. |
| HIF-6 | `make_engine` routing is a 100-line monolith with a silent legacy fallback | **deferred - structural refactor; unreadable manifests are refused by name** | `engine.py:1066-1164` resolves a manifest's family through the backend registry and logs which path every pack took. A missing, corrupt or non-object `kindi_pack.json` is now read once and refused by name before `packcheck` (`:1092-1097`), instead of escaping as a raw `FileNotFoundError`/`JSONDecodeError`; the remaining dense fallback (a placeholder `model`, the "Hf" 27B case) was already the case the docstring says must be visible. Extracting an `EngineRouter` is a multi-family refactor with no reproduced defect. |
| HIF-7 | `generate()` is a 244-line monolith mixing seven concerns | **deferred - structural refactor** | the HTTP contract is covered by the server tests; splitting validation, templating, sampling, stops and streaming into objects is a multi-day refactor with no failing behaviour to fix. It would also churn the most performance-sensitive request path in the tree. |
| HIF-8 | `_Yield` couples scheduler state to request phase and can starve background work | **deferred - structural; no reproduction** | `server.py:1271-1333` yields only while the request is reading its prompt and only when chat requests are waiting; the prompt read then completes and the slot is taken. A pluggable `YieldPolicy` and a yield counter are design work, not a fix for a measured failure. |
| HIF-9 | a failed `clBuildProgram` leaks the program created by `clCreateProgramWithSource` | **fixed** | `_build` now registers a non-null program as soon as the driver returns it, before the create return code is checked and before the build (`intel_step.py:980-985`). `_Device.__init__` already calls `release()` on any `BaseException` from `_setup`, and `release()` frees every registered program, so the failed build is cleaned up. The new host-only test makes a fake program fail to build, asserts it is in `self.programs`, and asserts `release()` calls `clReleaseProgram` once. `_setup` builds four programs, not the report's three; the count does not change the leak. |
| HIF-10 | `convert()` is a 192-line monolith over six families | **deferred - structural refactor** | the family converters (`gemma4`, `lightning`, `dory`, `qwen4exp`, ...) already live in their own modules and `convert()` is the dispatcher; a registry would be a naming refactor with no reproduced failure. The real converter defects found earlier (shape/group validation, Dory refusal order) are already fixed. |
| HIF-11 | `Engine.__init__` allocates buffers before the context fit and may not free them when the fit fails | **closed - startup failure; the big window has its cleanup** | the pre-fit allocations are activation buffers, and a fit below 1024 tokens raises `SystemExit` from the constructor, so the process exits and the OS reclaims the pools (`engine.py:374-377`). The large weight/pinned upload window already has `except BaseException: free_all_blocks(); raise` (`:326-331`). There is no long-lived engine that survives this failure. |
| HIF-12 | `Turns._gc` deletes hundreds of MB while holding the condition lock | **already fixed** | `cache.py:881-908`: entries are popped and blocks chosen under `self.cv`, then `rmtree` and `os.remove` run after the `with` block; the docstring states the reason. |

### Strategic upgrades

| ID | recommendation | verdict |
|---|---|---|
| SU-1 | CP1 GPU batched verify kernel (`kc_step_batch` CUDA) | **deferred - device work** - the CPU batch path exists and is token-exact, but at 28.1% acceptance a 5-row pass costs 0.51x, so batching alone is not a speedup; the Arc has no T-row verify loop, and no CUDA host is attached here. |
| SU-2 | hook `pack_gemv_persist` into the Arc step | **closed - measured negative** - grouping same-input GEMVs took the 27B from 241.70 to 330.63 ms/step (+36.8%) and the 2B from 65.82 to 75.96 (+15.4%), token-exact, then was reverted. A submit is 0.0147 ms, so the premise overstates the launch tax by ~5x. |
| SU-3, SU-4, SU-5 | fuse norm+fold, move GDN delta and attention to the device | **premise corrected** - all three already run device kernels (K1, K5/K6, K7-K10). The 58.5/61.5/46.4 ms rows are inclusive phase timers; the exclusive costs are 9.0/5.2/22.5 ms. Device attention is opt-in because the fused pass wins 9% at position 5 but loses 19% at 400. |
| SU-6 | seed the MTP head's K/V from the trunk, lifting acceptance to 25%+ | **false mechanism** - the head is its own gated-attention block with a 64-position ring; trunk K/V rows belong to another layer and cannot be copied in. `mtp_cpu.Head.seed` exists (off by default) and measures 13.9%, not 25%. |
| SU-7 | enable device argmax | **done** - K11 is on by default (`KINDI_INTEL_ARGMAX=1`), returns the token from the device and does not download the 993 KiB logits row; CUDA uses `k_argmax` through every head path. |
| SU-8 | device-side KV cache management | **deferred - structural** - a device append/rollback is a real multi-week kernel and cache change with no measured gate. |
| SU-9 | per-position acceptance policy (k by position) | **already measured, no policy reaches the bar** - `score_drafts` counts every offer by position/depth; the 16-setting sweep is exact and depth 1 carries the rate (5/60, 7/60); k=2 is 6.9%/8.6%. |
| SU-10 | Linux A770 16 GB host | **deferred - hardware** - owner/platform work, not code. |
| SU-11 | Dory exactness (p2 gap) | **open milestone, not a review fix** - the reference matches 3/4 goldens token-for-token at k=1 and k=2; p2 stops at token 4 / token 0 with 0.0247 / 0.0839-nat gaps. The next step is a patched llama.cpp logits dump, not a source edit here. |
| SU-12 | Inkling 2 Mini on Arc | **deferred - VRAM/backend** - 16.6 GB against ~15.93 GiB, and the 35 kernels are CUDA/NVRTC with no OpenCL path; it needs an MoE expert-dispatch kernel and the host-RAM expert lane first. |
| SU-13 | register a GPU CI runner | **deferred - infrastructure** - no runner is attached; every device gate in this tree is manual and tracked in the benchmark pages. |
| SU-14 | coverage regression 42.99% vs 46.36%; new modules unmeasured | **percentage not comparable; missing floors added** | 42.99% was the covered gate at `49ffcbb` over that tree's module set. This 2026-11-28 snapshot had **55** per-module floors, seven of them measured here: `intel_cl` 88, `intel_layer` 16, `intel_mtp` 87, `intel_pack` 41, `intel_step` 33, `intel_ternary` 44 and `mtp_cpu` 58; the current set is **62** after the 2026-12-08 session/DSv4.1/Qwen4exp additions. `intel_step` keeps one point below its 34.08 measurement for the Linux/Python 3.11 CI. A synthetic-GGUF test now keeps `extract_blk64` reachable without the 27B file, so the clean-CI condition (the host-only real-file test deselected) measures `intel_mtp` **87.61** and every floor still passes; the other six are lower bounds because the full suite also touches them. The percentage across different module sets is still not a regression signal, but the report's underlying concern - these modules had no floor - is closed. |
| SU-15 | Python 3.6 -> 3.10+ modernization | **deferred - image constraint** - the CUDA image is Ubuntu 18.04 / Python 3.6 (`docs/DOCKER.md:13`), and `backends/base.py:9` names the constraint; dropping it is a release-image change, not a cleanup. |

### What changed

- `kindi/intel_step.py`: `_build` registers a non-null program with `self.programs` as soon as
  `clCreateProgramWithSource` returns it, before the return code is checked and before `clBuildProgram`, with
  a comment naming the ownership rule. A failed create or build now leaves any returned program owned by the
  device, so `_Device.__init__`'s existing `release()` frees it.
- `kindi/engine.py`: `make_engine` now reads `kindi_pack.json` once and refuses a missing, corrupt or
  non-object manifest with a named `SystemExit` before `packcheck`, then passes the parsed manifest into
  `check`, so the raw `FileNotFoundError`/`JSONDecodeError` path is gone and there is no second read; the
  now-redundant `isinstance(man, dict)` guard is removed and its block dedented (HIF-6).
- `tests/test_engine_gateway.py`: one test covers the missing, corrupt and non-object manifests and asserts
  the named refusal, so the fallback cannot become unreachable again.
- `tests/test_intel_step.py`: `_FailedBuildLib` and
  `test_a_program_that_fails_to_build_is_registered_before_release` run the failure path on the host: create
  succeeds, build returns `CL_BUILD_PROGRAM_FAILURE`, the program is registered, and `release()` calls
  `clReleaseProgram` once. `test_a_build_failure_during_setup_is_released_by_the_constructor` exercises the
  production `__init__` cleanup, and the build-option test now asserts one registration per build (`[5, 5]`).
- `tests/test_intel_mtp.py`: a synthetic-GGUF test builds the head's 16 tensors (8 Q4_0 matrices, 7 F32
  norms and `output_norm`) at the module's synthetic dims, so `extract_blk64` is exercised on a host without
  the 27B file; the clean-CI condition measures `intel_mtp` 87.61 instead of 68.88. The same helper omits
  `eh_proj` to pin the no-head refusal, and the happy path asserts the extracted `out_norm_w`.
- `tests/coverage_floors.json`: seven floors added from a focused covered run over the Intel/MTP tests
  (`intel_cl` 88, `intel_layer` 16, `intel_mtp` 87, `intel_pack` 41, `intel_step` 33, `intel_ternary` 44,
  `mtp_cpu` 58). `intel_step` keeps one point below its 34.08 measurement for the Linux/Python 3.11 CI; the
  other six are lower bounds because the full suite also touches them.
- `docs/CONFIGURATION-REFERENCE.md`: regenerated after the `engine.py` line shifts; `--check` is green.
- `tools/secret_history_baseline.json`: eight reviewed historical path rows recorded at their measured
  counts (four step-persist logs, the q8 batch log under two detectors, the Dory logits log and three
  `tests/test_server.py` drive-path hits); the tree copies are sanitized, and the history gate is clean.
- `docs/INTEL-ARC-KERNELS.md`: section 9 records the all-or-nothing setup rule and both tests.
- This section and the 2026-12-01 paragraph appended to the 2026-11-30 review-round bullet in `AGENTS.md`.

### Checks

- `python -m pytest -q tests/test_intel_step.py` -> **33 passed, 4 skipped** (the 4 live tests need
  `KINDI_INTEL_LIVE=1` and an Arc).
- `python -m pytest -q tests/test_intel_step.py -k "build or release"` -> **6 passed** (the two new
  failure-path tests, the three release tests and the build-option test).
- `python -m pytest -q tests/test_intel_step.py tests/test_engine_gateway.py tests/test_agents_handoff.py tests/test_docs_links.py tests/test_project_memory.py`
  -> **59 passed, 4 skipped**; `python tools/project_memory.py --check` -> clean.
- `python -m pytest -q tests/test_intel_mtp.py` -> **17 passed, 1 skipped**; `python -m kindi.config_reference
  --check` -> clean; `python tools/check_secret_history.py` -> no new hit (3,364 recorded hits, 191 rows);
  `python -m pytest -q tests/test_secret_history.py` -> **6 passed**.
- The focused covered run over the nine Intel/MTP test files
  (`--cov=kindi --cov-branch --cov-report=json:coverage-focus.json`) -> **114 passed, 5 skipped**; every new
  floor is at or below its measured value (88.2 / 16.38 / 87.92 / 41.79 / 34.08 / 44.32 / 58.39).
- The same run with the host-only real-file test deselected (the clean-CI condition) -> **114 passed,
  5 skipped, 1 deselected**; `intel_mtp` measures **87.61** and all seven floors pass.
- Re-verified the seven existing floors on 2026-12-05 with the ten-file focused set (the seven module
  files plus `test_mtp_same_rows.py`, `test_intel_q5k.py` and `test_intel_q6k.py`;
  `--cov=kindi --cov-branch --cov-report=json:coverage-focus-20261205.json`) -> **133 passed, 5 skipped**:
  `intel_cl` 88.20, `intel_layer` 16.38, `intel_mtp` 90.63, `intel_pack` 41.79, `intel_step` 33.84,
  `intel_ternary` 44.32 and `mtp_cpu` 58.39. The seven floors were already present at HEAD: `df3e5bf`
  added them and `5e5ca92` lowered only `intel_step` from 34 to 33. None changed in this pass; all remain at
  or below these measurements. This is the focused seven-floor check, not the full 55-floor gate.
- `git diff --check` -> clean.
- The final audit ran the full CPU suite with coverage at `783c98b`: **2,272 passed, 55 skipped, 2 failed**;
  both failures (the stale config reference and the history baseline) are fixed and their focused tests are
  green above, and all 55 floors passed at that tree. The suite was rerun after these fixes without coverage:
  **2,274 passed, 55 skipped, 0 failed in 395.94 s** (`python -m pytest -q tests/`, exit 0); the added test
  only raises `intel_mtp` coverage, so the audited floor report stays a lower bound.
- Not run here: claims/quality gates and any Arc/GPU run. The change is host-side setup ownership, a
  fake-device test, a focused coverage ratchet and reviewed documentation/baseline rows; no kernel, pack or
  token number changed.

### Deepen

HIF-9 is the useful kind of re-report: `_Device.release()` was added on 2026-11-28 with tests for kernels
and buffers, but the program that never finished building was not in any of those lists. The fix registers
ownership at creation rather than at success, the same rule `_kernel` already follows, so `release()` stays
the single owner of everything the device created. The remaining rows cannot be closed by edits: the cache
and engine items are contracts, the monoliths are refactors, and the strategic list is device or hardware
work. No test was weakened, and no number was re-derived from a different artifact.

## 2026-12-03: `MiniMax-M3.1-Flash_ReviewAudit_202612032012.txt` (fresh read-only pass)

Reviewed at `25ebcd7`. The report's stated HEAD `787c5c9` is an ancestor: its line numbers predate the
v0.9.0 merge repairs, so every row was re-checked against the current lines. No blockers.

### Should fix

| # | finding | verdict |
|---|---|---|
| S1 | `MAX_TOKENIZE_CHARS` bounds only the plain-text `/v1/tokenize` branch; the messages branch, chat, `/v1/messages` and `count_tokens` tokenize an under-16-MiB body without a shared character bound | **fixed**: `_prompt_chars` recursively walks `messages`, `tools` and `chat_template_kwargs`, counting every rendered string (including `reasoning_content`, tool function names and tool-call arguments) while skipping image payloads; `_validate_messages_and_tools` refuses a larger prompt with a 400 naming `messages`, and `Kindi.check_prompt` enforces the same bound for count-only callers. The first pass kept an explicit field list and missed reasoning content and function names; the walker and its renderer-backed test close that gap. Pinned by `test_a_message_prompt_is_bounded_before_it_is_tokenized`, `test_rendered_non_content_fields_are_bounded_too`, `test_prompt_size_walks_every_rendered_string_and_skips_images` and `test_the_engine_prompt_counter_refuses_an_oversized_message_prompt`; `docs/API.md` records the limit. |
| S2 | Q6_K per-lane Kahan compensation is discarded at the cross-lane tree reduction, so the "compensated" comment overclaims | **documented (the report's allowed alternative)**: the lane loop is compensated within its 28 block terms; the local-memory tree is a plain float reduction and is now described as such instead of implying a compensated dot product. Folding `acc - comp` was probed on the host and is not consistently closer to the exact sum, and the device/token gate cannot run here, so changing device numerics without that gate is not justified. The existing device tests still compare the kernel against the exact NumPy reference (they skip without an Arc). |

### Nits

| # | finding | verdict |
|---|---|---|
| N1 | `_SID_RE` with `$` accepts a trailing newline (404 instead of 400) | **already fixed**: the router now uses `_valid_session_id` (length 12 and every character in `0123456789abcdef`), and `SessionStore.path` uses `fullmatch`; both reject any suffix. Pinned by `test_store_refuses_a_path_shaped_id` (store) and the `%0A` case in `test_sessions_missing_and_traversal_ids` (router). |
| N2 | `stats()` zeroes the whole byte total when one file disappears | **fixed**: each file's size is read in its own `try`; a vanished file is skipped. Pinned by `test_stats_skips_a_session_file_that_vanishes`, which now asserts exact equality with the surviving file size. |
| N3 | `prune()` aborts when a cross-process delete wins the race | **fixed**: `FileNotFoundError` around the remove is ignored so the rest of the prune continues. Pinned by `test_prune_continues_when_another_process_removed_a_file`. |
| N4 | an oversized `.part` is hashed and reported as a sha256 failure | **fixed**: a partial larger than the catalog size logs the real condition and restarts from byte zero (the `wb` open truncates it). Pinned by `test_an_oversized_partial_file_is_restarted`. |
| N5 | `q8_batch.py` is not suite-covered | **documented**: it is a model-scale timing runner, not the invariant owner; the script's docstring now points at `tests/test_cpu_kv.py`, which pins equal tokens for the synthetic q8 batch against single-token decode without a 27B pack. No new hardware-bound test. |

### Big wins / deferred

The report's protected list (atomic pack swap, fail-closed keyless bind, session id/fence/corrupt-record
hardening, relay slot ownership, OpenCL ownership, no eval/exec/shell surface, K-quant block layout) was
re-checked and is unchanged. Its improvement list is deferred with the standing reasons: MTP still needs a
batched verifier and higher acceptance; the 27B Arc step is dominated by blocked device reads, not launch
overhead; the Dory D1 exactness gate stays open at 3/4 goldens; and the `server.py` split is a structural
refactor, not a review-pass edit.

### Checks

- `python -m pytest -q tests/test_server.py -k "bounded or prompt_size or engine_prompt"` -> **3 passed**.
- `python -m pytest -q tests/test_sessions.py tests/test_catalog_use.py tests/test_intel_q6k.py` -> **47 passed, 1 skipped** (the Arc device test skipped).
- `python -m compileall -q kindi` -> clean; `git diff --check` -> clean.
- `python tools/check_python_quality.py`, `python tools/check_claims.py` and the AGENTS handoff/docs pins are recorded in the handoff commit.

### Deepen

The prompt bound is in the shared validator and the engine counter, not at each route, so a new route that
reuses either inherits it; the route that bypassed `_validate_request` (count-only) is the reason for the
second layer. The two session fixes are per-entry recovery, not a reset of the store. The catalog fix names
the actual failure instead of adding a retry loop. S2 deliberately leaves numerics alone: the device gate
that would justify a change is the one thing this host cannot run, and the comment now tells the truth.

## 2026-12-04: `nemotron-3-ultra_SecurityAudit_202612040834.txt` (server/access security pass)

The report's snapshot is older than HEAD (`b836ddc`; its `_prompt_chars` quote predates `17d7439`, which
also counts object keys and skips only image payloads inside message content). Every row was re-checked against the current tree.
No critical findings, and the report itself calls the layer production-ready for trusted networks.

| # | finding | verdict |
|---|---|---|
| A1 | no API-key rotation or expiry | **deferred**: a static bearer key is the documented deployment model; rotation/multi-key support is a feature and a config-contract change. |
| A2 | no RBAC/scopes | **deferred**: a structural access model, not a review-pass edit. |
| V1 | grammar/schema parse can be a ReDoS/event-loop stall | **fixed**: `MAX_GRAMMAR_CHARS = 100_000` refuses a larger GBNF string or serialized JSON schema with a 400 naming `response_format` before compilation. Pinned by `test_grammar_and_schema_sizes_are_bounded_before_compilation`; `docs/API.md` and `CHANGELOG.md` record it. |
| V2 | Unicode-normalize `role`/`content` | **closed**: roles are exact enums, so a homoglyph is already a 400; normalizing content would mutate user text, and no path compares normalized prompt text. |
| R1 | no global connection limit / slowloris timeout | **deferred**: TCP/read timeouts and `--limit-concurrency` are uvicorn/proxy deployment settings; the in-app `Gate` bounds admitted work, not sockets. |
| R2 | `KEEPALIVE_S` has no upper bound | **fixed**: the client still opts into the interval, and generation/slot release are unchanged; a value above 3600 s is now refused at startup so the progress signal cannot be disabled by an implausible setting. |
| I1 | `/health` exposes queue/GPU detail to authenticated clients | **closed**: documented design (`docs/API.md`); unauthenticated non-loopback gets the minimal body. An admin-only detailed route is a feature. |
| I2 | `ContextOverflow` returns exact token counts | **closed**: exact counts are the documented contract (`dry_run`, `/v1/tokenize`, `/count_tokens`), not a secret. |
| D1 | no built-in TLS | **deferred**: terminate TLS at a reverse proxy; `docs/AGENTS.md` documents that deployment and warns against browser-exposed keys. |
| D2 | config file permissions | **closed**: the server never writes `api_key`; `_select` writes only `pack`, and the file is user-managed. |
| S1 | no session expiry/background GC | **deferred**: `kindi sessions prune` exists; a background task is a feature. |
| S2 | predictable session IDs | **closed**: `uuid.uuid4().hex[:12]` is 48 random bits, not sequential or time-based. |
| C1 | dependency pinning / SBOM | **closed/deferred**: `requirements-runtime.txt` pins the runtime set; `tools/check_dependencies.py` is report-only by a reviewed decision; SBOM generation is CI work. |
| C2 | Python 3.6 support limits hardening | **deferred**: dropping a supported interpreter is a policy change, not a review edit. |
| L1 | no security-event log / admin audit trail | **deferred**: `/metrics` counts rejects and rate limits, and the access log records status; a dedicated security log is a feature. |
| H1 | no CORS configuration | **closed**: there is no `CORSMiddleware`; FastAPI's default is no CORS headers (same-origin only), and `docs/AGENTS.md` states the no-CORS policy is deliberate. |
| H2 | missing security headers | **fixed**: `_request_meta` adds `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` and a deny-by-default CSP on non-HTML responses, pinned by `test_every_response_carries_the_security_headers`. |
| K1 | SHA-256 for key comparison | **closed**: the key is a high-entropy secret and the digest is for constant-time comparison, not password storage. |

### Checks

- `python -m pytest -q tests/test_server.py -k "security_headers or grammar_and_schema_sizes"` -> **2 passed**;
  the existing `response_format`/grammar selection -> **7 passed**.
- `python -m compileall -q kindi`, `git diff --check`, `tools/check_python_quality.py` (184/53/798/243) and
  `tools/check_claims.py` (76 gates / 804 numbers) are clean.
- No TLS, proxy-timeout, RBAC or dependency-gate run is claimed here; those rows stay deployment or feature work.

## 2026-12-04: `nemotron-3-ultra_ReviewAudit_202612040806.txt` (re-report)

This is the 2026-11-30 architecture list re-issued against `b836ddc`; its 794-number/74-gate
snapshot is older than the current 804/76. Every blocker, should-fix and nit is already covered by
the `nemotron-3-ultra_ReviewAudit_202611301856.txt` section above:

- B-1/B-2 -> its B-1 (startup `SystemExit` contract) and B-2 (`hasattr` does not call `__iter__`).
- B-3/B-4, S-1..S-12 and N-1..N-6 -> the same rows and verdicts in that section.
- The report's `_prompt_chars` quote predates `17d7439`; the current walk counts object keys and
  skips image payloads only inside message content, so a tool schema that names an image type is
  still bounded.

## 2026-12-04: `SeaglassAlphaFree_ReviewAudit_202612042105.txt` (stale re-report)

The file's live git is `3e75c806` on `main`; the current tree is `1449ba2`, so its line numbers and
findings predate the fixes below. It has four quick wins, five high-impact items and five strategic
items; it has no B/S/N/BW identifiers. Every quick-win and the two operational high-impact items
are already fixed in `1449ba2`; no source change is justified by this report.

| file item | current status |
|---|---|
| QW-1 `_kindi_check` ids, overflow type, reserved key | **fixed**: Lightning and Inkling return their ids, FlashNext propagates `StopIteration.value`, and Lightning uses the shared `ContextOverflow`; `_kindi_check` is reserved at the request boundary. `tests/test_kindi_check_contract.py` covers the three affected paths (KQ inherits Lightning; Nanbeige already returned ids). |
| QW-2 `_relay_ndjson` worker error, submit failure, Ollama scheduler | **fixed**: both relays use `_pump_to_queue`/`_relay_next`, retrieve the worker future, release the gate exactly once, terminate on an END-signal failure, and Ollama submits through `SCHED`; real-surface tests are in `test_relay_slot.py` and `test_server.py`. |
| QW-3 `Kindi.close` backend ownership | **fixed**: close is idempotent, closes the owning backend once, avoids a second engine close, and clears `eng`, `nanbeige`, `g4cache`, `runner`, `sample`, `tok` and grammar text; the close test counts backend closes. |
| QW-4 non-finite JSON/schema literals and deep nesting | **fixed**: strict finite parsing, a 128-level limit, `allow_nan=False`, and non-finite schema literals are 400s; `test_server.py` and `test_jsongrammar.py` pin them. |
| HIF-1 split `server.py` | **deferred** structural work; public `K.generate`/`check_prompt`, CLI and HTTP shapes stay stable until a staged extraction is tested. |
| HIF-2 one `PromptCheckResult`/uniform validation | **partial**: `_kindi_check` is reserved and the overflow path is shared, but the result object and common route validator are deferred. |
| HIF-3 one `StreamEvent` relay | **partial**: the pump and terminal-item logic are shared, but SSE and NDJSON still own their framing; the full contract is deferred. |
| HIF-4 atomic cache directory swap | **fixed**: `_replace_dir` and startup recovery preserve an unrecovered `.old` instead of deleting the last valid entry; `test_cache_atomic.py` pins the failure path. |
| HIF-5 Python 3.6/3.10 contradiction | **fixed**: the package floor is Python 3.10, the native CUDA path is 3.10/CuPy 10.5 with `requirements-runtime.txt`, and CI has a 3.10 minimum job; the legacy image is documented as unusable. |

The five strategic items (route schemas/contract tests, scheduler lifecycle, optional backend
extras, prompt/session hot-path measurement, and the real-backend harness) remain deferred or
partially advanced by the new contract/relay/cache tests; none is a current correctness defect.

### Pasted principal report (`02772da`)

This is a separate report, not part of the 21:05 file. Its B-1 (`SystemExit` startup contract),
B-2 (`hasattr` does not call `__iter__`) and B-3 (full-prefix resume) are closed by the earlier
`2026-11-30`/`08:06` rows; B-4 is fixed by the 3600 s keepalive cap. Its S/N/BW rows map to the
same earlier rows: S-3/S-4 are the vectorized/chunked converter, S-6 is legacy 2B compatibility,
S-7/BW-2 are the measured `pack_gemv_persist` regression, S-10's counts are the documented
contract, S-11 is event-ordered, S-12 has no broad catch, N-8 deliberately refuses mismatched
Q2_0 scales, N-9 uses `_regular_size`, and N-10 guards `_CURRENT` with `or {}`. S-9 (MTP
acceptance) is the known roadmap item. The server split, unified stream/prompt contracts and
scheduler lifecycle stay deferred.

### Checks

- `python -m pytest -q tests/test_kindi_check_contract.py tests/test_relay_slot.py tests/test_cache_atomic.py tests/test_turn_durability.py tests/test_server.py tests/test_jsongrammar.py tests/test_env_seconds.py tests/test_plain_kv.py tests/test_convert.py` -> **249 passed**.
- `python -m kindi.config_reference --check` -> exit 0; `git diff --check` -> clean.
- No GPU, pack, container or SDK/installer run; the 21:05 report supplied no executable evidence.

## 2026-12-05: `Buffy_ReviewAudit_202612050327.txt` (whole-tree review)

This report audited `6674c4a4` and reproduced the CLI lifecycle, `/reset` slicing,
content/tool-argument boundaries, session prune timestamp and JSON-body cost. The quick wins and
the CPU-reachable high-impact slices were fixed in commit `e57711a`; the structural and product
slices below are explicitly deferred rather than silently claimed. Its merge with main is in progress:
server conflict resolution and post-merge checks are still required, so these are pre-merge findings.

| item | verdict |
|---|---|
| QW-1 `kindi chat` close | **fixed**: `cmd_chat` closes its engine in `finally`, including a generation exception; `tests/test_cli_chat.py` counts one close on both paths. |
| QW-2 `/reset` + `--resume` | **fixed**: reset moves `seed_len` with the rebuilt message list; the resumed session keeps the old turns and appends the post-reset pair. |
| QW-3 LRU stamp fsync | **fixed**: `_dump_json(..., durable=False)` keeps the hit-path stamp flush/rename but skips `fsync`; initial saves stay durable. `tests/test_turn_durability.py` and `test_cache_decisions.py` assert no hit-path fsync. |
| QW-4 content blocks | **fixed**: only text parts with a string value are accepted; `None`, empty/whitespace strings, empty lists, missing text and unknown/audio/file types are 400s for non-assistant messages. Valid assistant tool-call content is unchanged. Pinned in `tests/test_server_boundaries.py`. |
| QW-5 naive prune timestamps | **fixed**: a naive legacy timestamp is interpreted as UTC; `tests/test_sessions.py` covers the old resolved record. |
| QW-6 `--system` on resume | **fixed**: `_chat_seed` replaces a stored system message and drops duplicates, so exactly one reaches generation. |
| QW-7 tool arguments | **fixed**: ingress parses non-empty string arguments and requires a JSON object; invalid/non-object values are 400s, not 500s. Internal/resumed history still renders safely, but now emits a `RuntimeWarning` naming the tool instead of silently dropping parameters. `tests/test_server_boundaries.py` and `test_chat_template.py` pin both render paths. |
| HIF-1 event-loop blocking | **fixed**: JSON decode/depth/node budget runs in `run_in_threadpool`; async session create/read/status/tag use `_session_locked` and a dedicated `_session_call`, so store locks/fsyncs do not run on the loop. The 16 MiB cap, depth limit, 400 shapes and sync route behavior are preserved. |
| HIF-2 cache exclusion | **partial**: `Openings.save`/`Turns._write` now hold a per-root cross-process writer lock (POSIX `flock`, Windows `msvcrt`), matching `SessionStore`; fixed temp/backup names remain. A full per-entry multi-writer protocol and its two-process barrier test are deferred; one writer per `state_dir` is documented. |
| HIF-3 cache durability | **partial**: every state/tail/block/token file is fsynced before publish, `_replace_dir` fsyncs its parent, `SessionStore._write_text` fsyncs its parent, and a failed turn write calls `_gc` to roll back newly published blocks. Windows directory fsync is a documented limit. Startup still validates names/sizes and load falls back on a damaged payload; a torn-file restart test and authoritative content validation remain open. |
| HIF-4 session router extraction | **deferred**: the HIF-1 thread boundary removes the event-loop correctness issue; a router extraction would be a large, separate structural change with no wire benefit. |
| HIF-5 session quotas | **fixed 2026-12-06**: explicit `session_max` / `session_disk_mb` policy (both `0` = unlimited) enforced at `SessionStore._save` under the cross-process mutation lock, so `POST /sessions`, `kindi sessions import` and `kindi chat` creates/appends are all covered. A full store is 507 (`insufficient_storage`); one record larger than the whole byte budget is 413 (`request_too_large`). Shrinking updates still pass, nothing is deleted automatically, and `kindi sessions prune` remains the explicit retention action. Tests: `tests/test_session_quota.py` (including a Hypothesis create-sequence invariant), `tests/test_cli_chat.py`, `tests/test_config.py`. |
| HIF-6 opening save stalls | **partial**: the host-RAM half-free guard skips a save that would OOM and counts it; the host copy still runs on the engine thread and there is no background opening writer. The background writer is deferred. |
| HIF-7 preflight burst | **fixed**: `create_app` bounds `check_prompt` to two concurrent preflights while keeping `pre_reject`'s fast 400/413 path. No throughput claim is made. |
| SU-1 test coverage/CI | **partial**: new CLI, boundary, session, cache-durability and cache-decision tests; the Windows job now runs the session, CLI and cache durability files so the `msvcrt` branches are exercised. Two-process cache and liveness-under-slow-store tests remain open. |
| SU-2 cache operations docs | **partial**: `docs/CONFIGURATION.md` now states one writer per `state_dir`; a startup owner-pid warning and `/health` lock status are deferred with the multi-writer work. |
| SU-3/SU-4 server decomposition/pagination | **deferred**: both are larger design/product changes; no URL, schema or default exposure was changed. |

### Checks

- `python -m pytest -q tests/test_cli_chat.py tests/test_server_boundaries.py tests/test_sessions.py tests/test_turn_durability.py tests/test_cache_decisions.py tests/test_cache_atomic.py tests/test_server_sessions.py tests/test_server.py tests/test_agents_handoff.py tests/test_config_reference.py tests/test_project_memory.py tests/test_no_secrets.py tests/test_chat_template.py` -> **274 passed, 1 skipped** (the skip is the POSIX-only lock path on this Windows host).
- `python -m pytest -q tests/test_cache_decisions.py tests/test_cache_atomic.py tests/test_turn_durability.py` -> **56 passed** after the fsync/lock/cleanup changes.
- `python -m kindi.config_reference` regenerated the reference after the server line shifts; `--check` is green. `python -m compileall -q kindi` is clean; `python -m ruff` is not installed on this host, so the quality ratchet was not run.
- Three audit passes were run. Pass 1 found the `None`/empty content gap, a leaked block `.tmp.npz` and a lock-failure escape; pass 2 found the silent internal tool-argument fallback; all were fixed and pinned. Pass 3 found no new concrete regression, only the documented structural deferrals and missing contention/torn-file tests.
- No GPU, CUDA, model-pack or multi-process cache run was possible here; HIF-2's barrier test and HIF-6's slow-`np.savez` liveness test remain recommended, not claimed.

### `SeaglassAlphaFree_ReviewAudit_202612051441`

This report is the newest open backlog; its snapshot is `fdf126a` (the two harness commits after it,
`b7926c1` and `3836fe6`, are already covered by the rows above). The three red/correctness findings
and the documentation omissions are resolved; the structural and strategic rewrites remain deferred
because they are not current correctness defects.

| report item | current status |
|---|---|
| DSV4.1 independent HTTP edge (permissive JSON, no prompt cap, LAN default) | **fixed**: `kindi.dsv41_server` now uses the shared strict `jsonbody.load_json_body` (finite numbers, 128-level nesting), the shared `request_limits` prompt walk and 1,000,000-character cap before `Engine.count`, and defaults `--host` to `127.0.0.1`; a non-loopback bind without `--api-key` is refused (explicit `KINDI_ALLOW_NO_AUTH=1` override remains). The new tests cover parser depth/finiteness, the cap before count, the endpoint, the guard, and the CLI default/refusal. |
| CPU first-use library builds race and leave partial inputs | **fixed**: both `fn_cpu.lib` and `qx_cpu.lib` call `kindi.cpu_build.build_shared`, which compiles in a private cache directory, links a candidate, and publishes with `os.replace` (a Windows loaded-DLL collision reuses the first complete file). A cold-start test runs two builders concurrently and a failure test checks cleanup. |
| Claims red gate (`315/923` versus `113/989`) | **fixed**: all three historic no-PR claims now read `docs/development/upstream-delta-pr-snapshot.json`, a tracked snapshot validated against `v0.7.1..d58dbf0` (every commit is in range and the PR/no-PR file sets partition the diff). A clean clone therefore re-derives 800/1,079/113/989 without the local PR refs; the ref globs only document how the snapshot was generated. The `UPSTREAM-COMPARISON.md` block uses `d58dbf0`. |
| Claims docs/count are hardcoded in the test | **fixed**: the reviewed `docs/development/CLAIMS-BASELINE.json` records the nine docs and 15 reasoned debts; `test_repository_citations_are_accounted_for` compares the registry to that baseline. |
| A3B manual CPU setup omits PyTorch | **fixed**: `docs/A3B.md` names the PyTorch dependency for a manual CPU-only install (the installer venv supplies it). |
| DSV4.1 networking default and request caps are undocumented | **fixed**: `docs/DEEPSEEK.md` documents loopback, keyed LAN, the explicit no-auth override, authentication on the inventory routes, and the body/prompt/JSON caps. |
| Split `server.py`, one prompt/session contract, one stream relay | **deferred** structural work; public `K.generate`, CLI, config and wire formats stay stable until each extraction has contract tests. The DSV4.1 boundary was extracted only where it shared a real defect with the main server. |
| Scheduler lifecycle, optional backend extras, hot-path measurement, real-backend harness | **deferred** strategic items; they need hardware or a staged design, and no current correctness failure is hidden by leaving them. |

Focused verification for this report:

- `python -m pytest -q tests/test_dsv41_server.py` -> **51 passed**.
- `python -m pytest -q tests/test_server.py tests/test_upstream_096.py tests/test_cpu_build_shared.py` -> **147 passed** (a separate command; the DSv4.1 file is not in that selection; the CPU file now runs a two-process cold start).
- `python -m pytest -q tests/test_claims.py` -> **23 passed**; `python tools/check_claims.py` -> **OK 78 gates, 833 numbers re-derived**.
- `python -m kindi.config_reference --check` and `python tools/check_python_quality.py` -> green.

No hardware, GPU, pack, container or installer run was performed; the DSV4.1 and CPU changes are
covered by unit tests and a real first-use build is still the recommended post-merge check.


## 2026-12-06 external review round (five reports)

Reports: `nemotron-3-ultra_ReviewAudit_202612061236.txt` (root, gitignored), `AI_ReviewAudit_202612061236.txt`,
`IcemanFree_ReviewAudit_202612061255.txt`, `PrincipalArchitect_ReviewAudit_202612061310.txt` and
`AI_ReviewAudit_202612062031.txt` (all under `T:/kindi`). They were written against `75fd1ff` / `363a8d6`;
every finding below was re-checked against `4f606c0` plus this branch's edits, not against the report prose.
Verdicts: **fixed** (this branch), **closed** (already handled, a deliberate contract, or a false premise), and
**deferred** (real but needs a profile, a device, or a larger lifecycle change than a review pass).

### Fixed

| finding (reports) | root cause | change and pin |
|---|---|---|
| `Q5KMatVec.matmul` leaks the input buffer when the output scratch allocation fails (AI, Iceman, PrincipalArchitect) | `xbuf` was allocated outside the `try`; the `finally` released only the output | `xbuf = None`, the input is created inside the `try`, and `finally` releases it only when non-None; `tests/test_intel_q5k.py` injects two consecutive output-allocation failures and asserts both input releases. |
| `ArcExperts.forward` / `_ensure` trust routed ids (AI, Iceman, PrincipalArchitect) | non-integer, negative, or out-of-range ids could evict a live expert before the bad index was noticed, or index the hot set out of range | `_validated_ids` rejects bool/non-integer/out-of-range ids as a `ValueError` before any cache mutation; `_ensure` bounds the expert before `_evict_for`; `tests/test_qwen4exp_arc.py` covers float/string/bool/negative/out-of-range and asserts a pre-existing cache sentinel survives. |
| `ArcEngine` leaks an owned resident step when the server refuses the pack (Iceman, PrincipalArchitect) | the constructor closed the step only on later upload failures, not on the `SystemExit` refusal path | `self.step_impl = step` and `self.close()` on the refusal, matching `close()`'s existing ownership rule; `tests/test_intel_engine.py` covers an injected and a constructor-owned resident step. |
| `PINNED_FALLBACKS` counter race (PrincipalArchitect) | two increment sites and a read/set-back were unsynchronised | one `_PINNED_LOCK` and `_note_pinned_fallback()` guard both sites; `tests/test_cache_pinned.py` runs eight threads to exactly 8000 and checks the read. |

### Closed (already fixed, deliberate contract, or false premise)

| finding | verdict |
|---|---|
| nemotron: keepalive has no maximum | **already fixed**: `KEEPALIVE_MAX_S = 3600` and `env_seconds_or_exit(..., maximum=...)`; the module-import form is tested in `tests/test_env_seconds.py`. |
| nemotron: `KINDI_SPLIT_GROUPS` accepts zero/negative/oversized values | **closed - low / already triaged**: `int()` already refuses non-numeric input at startup; the value is only compared at `engine.py:554` to gate the column-split heuristic, so `<= 0` disables the split and a large value only widens it. It sizes no allocation or launch. The earlier QW-6/N-1/QW-5 rows closed the same item; adding a `1..1024` policy would be a behavior change, not a fix. |
| `norm_fold` has only a local fence after its reduction (Iceman, PrincipalArchitect) | **false positive**: `norm_fold` launches one 256-lane work-group (`_launch(..., RMS_LANES, RMS_LANES)`) and `_norm_fold_fused` refuses `HB % RMS_LANES != 0`; with `HB` a multiple of 256, `base = b * HB` is a multiple of 256, so the lane that writes `h[base + j]` in the reduction is the lane that reads it in the block phase. The local barrier publishes `scal[0]`, and the later block-scratch barriers are unchanged; no global fence is required. The reports assumed block-sized work-groups. |
| nemotron: cache completion event recorded on the null stream does not order against the copy stream | **false premise**: the event is recorded *after* the prior default-stream work and *on* the null stream precisely so the side stream's `wait_event` orders against that work; the comment in `kindi/cache.py` states this contract. No ordering change is safe or needed without moving the copy itself. |
| nemotron: `_to_dev` restores a full prefix instead of a suffix | **deliberate**: the parked rows and the rows already in the engine belong to different sequences; a suffix delta could mix conversations. The docstring says the whole prefix is the resume unit (GTX 1080 OOM case). |
| nemotron: `_turn_state`'s `hasattr(..., "__iter__")` completes a slot copy | **false premise**: `hasattr` looks the attribute up without calling it; `_iter_state` is the action that completes the copy. Pinned by the real-`_State` purity test added in the 2026-11-30 round. |
| nemotron: `_kv_mode` raises `SystemExit` from a helper | **deliberate**: it is the constructor's startup-config refusal path, before a model is loaded; the docstring names that contract. A library exception type would change the CLI contract. |
| nemotron: `KINDI_CKPT_PINNED=1` is a bad default | **closed measured choice**: `tests/test_cache_pinned.py` records the shipped A/B (1.52 -> 0.98 s on the issue-#4 case); pinned is default only on WDDM and still falls back. |
| nemotron: `KINDI_CACHE_STREAM=1` is a bad default | **closed**: the cache stream is a CUDA-only optimization; the Intel path does not import this cache, and the CPU path keeps the default. Enabling it by default needs a device A/B, not a code flip. |
| nemotron: `pack_gemv_persist` should retire the manual GEMV loop | **closed measured negative**: the persistent group was built and measured at 241.70 -> 330.63 ms/step (+36.8%) on the 27B; the evidence page and claim are linked in the standing performance corrections at the top of this document. |
| nemotron: `attn_fused` should be removed when opt-in | **deliberate**: it is a correctness-preserving opt-in that loses at long context; the default remains split. Removing it would delete a tested path and its evidence. |
| nemotron: `ContextOverflow` reports prompt tokens only | **deliberate contract**: the client already knows its prompt; the overflow is the prompt that did not fit. The prior round (S-10) records the decision. |
| nemotron: `KERNELS` is unsorted / `DEFAULT_DIMS` is legacy / `kv_mode` is duplicated / Python 3.6 is unsupported | **closed**: `KERNELS` is a stable tuple by design; `DEFAULT_DIMS` is the legacy manifest fallback; `_kv_mode` is the one plain-engine parser; 3.6 is intentionally unsupported by the current CUDA image. None is a current-behaviour defect. |
| nemotron: `Q2_0` requires exact scale equality | **closed**: the converter emits one scale per phase group, and the equality test is the format contract; a tolerance would accept corrupted packs. |
| nemotron: `_dir_bytes` follows links / `_CURRENT` guard is missing | **already fixed**: `_regular_size` is used by `_dir_bytes` and both block scans (2026-11-30 N-9), and `_CURRENT` no longer exists in `kindi/cache.py`; the current code was checked at `4f606c0`. |
| nemotron: `work_lists` builds `soffs` in bytes | **already fixed**: the comment and `_prefix(scales, np.uint64)` use element offsets; the single-tensor validation was updated in `a3e8f09`. |
| PrincipalArchitect: admission docstring is stale | **already fixed** in the 2026-11-30 docstring pass (`kindi/cache.py` admission comment); re-read at `4f606c0`. |
| PrincipalArchitect: `GPU_THREAD` is a per-serve executor leak | **closed as stated**: it is one process-lifetime executor shared by servers; it is not re-created per request. A shutdown/restart lifecycle is a separate design (see deferred). |
| AI: `Q5KMatVec` leak | **fixed** above (same root cause as the Iceman/PrincipalArchitect row). |
| AI: `_CURRENT` guard / `ArcExperts` ids | `_CURRENT` is already gone; ids are fixed above. |

### Deferred

| finding | reason |
|---|---|
| AI: full-vocabulary sampler sorts all logits | `distribution` already argpartitions at `top_k`; the remaining full-row cost is the server's logits readback, which also feeds grammars and `top_logprobs`. Needs a profile and a contract decision, not a sampler rewrite. |
| AI: Arc logits readback is the largest remaining host cost | real, but the server needs the full row for sampling/grammar; device argmax would change the API contract. Needs a device design and a measured A/B. |
| AI: host-attention recasts sources to NumPy each token | real; a persistent host mirror needs a token-exact A/B and a lifetime contract. The device-attention alternative is already opt-in and loses at long context. |
| AI: blocking reads in the Arc step | real architecture cost; the step's 96.9 ms blocked-read budget is measured, and overlapping it needs a pipelined step with double-buffered state, not a local change. |
| AI: checkpoint copies / turn capture run inline | real; moving them off the request path needs ordering and resume-contract work. Some paths already submit copies to the scheduler; the remaining inline cases stay deferred until the lifecycle is designed. |
| AI: relay, penalty, and stop-token scans | micro-optimizations without a profile; the prior measured negatives warn against speculative loop rewrites. |
| AI: embedding FWHT / recurrent sync / kcpu serial loops | real device/CPU costs, but each needs a new kernel or a C/AVX2 change plus a measured A/B; out of scope for this review pass. |
| AI / PrincipalArchitect: server decomposition, broader coverage, observability, hardware CI | structural work; the new fault-injection, id-validation, ownership, and concurrency tests close the highest-value gaps found here. Hardware CI remains blocked on the A770 runner. |
| nemotron: `convert` loops / `trits_from_slots` allocation | profiler-only changes; no hot-path evidence in this round. |
| nemotron: MTP acceptance remains low | a roadmap/CP1 item, not a review defect; the measured 6.9%/8.6% rows and the no-speed-claim decision are already recorded. |
| nemotron: `_host_many` falls back without a diagnostic | correctness is preserved; adding telemetry is useful but should be a counter/log design shared with the pinned-fallback counter, not a one-off print. |
| AI / Iceman / PrincipalArchitect: `ArcExperts._ensure` evicts victims before an upload that can fail | **deferred**: eviction is required before the first device allocation, so a rollback would need a two-phase reserve or a retry cache. A failed upload leaves the hot set smaller but consistent (victims are re-read on demand); it is a performance/robustness trade-off, not a correctness defect. The code comment now states it. |

### Verification for this round

- `python -m pytest -q tests/test_intel_q5k.py tests/test_qwen4exp_arc.py tests/test_intel_engine.py tests/test_intel_step.py tests/test_cache_pinned.py tests/test_engine_gateway.py tests/test_convert.py tests/test_intel_pack.py tests/test_docs_links.py tests/test_config.py tests/test_config_reference.py tests/test_agents_handoff.py` -> **217 passed, 9 skipped** (the skips are the real-device Arc paths).
- `python tools/check_python_quality.py` -> ruff 180 / mypy 53 / pyright 798 / pylint 243, all within baseline; `config_reference --check`, `check_claims` 81 gates / 936 numbers, `compileall`, and `git diff --check` are clean.
- Docs updated for `DORY.md` (Q5_K input lifetime) and `A3B.md` (ArcExperts id validation); the proposed fence claims in `INTEL-ARC.md` / `INTEL-ARC-KERNELS.md` were removed after the lane proof.
- No full suite, model pack, or Arc hardware run in this round; the Qwen4 real-file and device twin checks remain the recommended hardware follow-up.

### Cause versus symptom

The `norm_fold` item was dismissed rather than fixed: the 256-lane launch and the `HB % 256` guard put each
`h[e]` write and its block-phase read on the same lane, so a global fence would have hidden a race that is not
there and misled future readers. The Q5_K fix restores ownership of the input upload, rather than catching and
ignoring the allocation failure;
the Arc id fix validates at the public boundary before eviction, rather than defensively indexing after a bad
eviction; the ArcEngine fix records step ownership instead of closing every step (which would close a caller's);
the counter fix uses one lock around both writers instead of retrying a lost update. The deferred rows are performance or
lifecycle items that need a profile or a device A/B; changing them without that evidence would repeat the
`pack_gemv_persist` mistake (a plausible-looking launch reduction that measured 36.8% slower).

## 2026-12-07 review round (`Buffy_ReviewAudit_202612070506.txt`)

Re-checked against `07659ed`; this round changed code, not just the report. The older
`nemotron-3-ultra_ReviewAudit_202612061236.txt` and `nemotron-3-ultra_PerformanceAudit_202612062312.txt`
were re-read for still-open items; their stale/duplicate rows are noted below.

| Finding | Verdict in this round |
|---|---|
| QW-1 cache startup scan deletes a live `.tmp` | **fixed**: startup scan and turn/opening rebuild hold `_cache_lock`; pinned by a two-thread lock test. |
| QW-2 opening/turn load stamps share `meta.json.tmp` | **fixed**: unique temp names plus the cache lock around both stamps; pinned by a concurrent-write test. |
| QW-3 crash-left session write temps consume quota | **fixed**: age-gated reclaim (one hour, writer temp pattern) when the byte budget is first exceeded; fresh temps are untouched. It is not run on every read-only store construction. Tests cover old/fresh and quota reclaim. |
| QW-4 DSv4.1 `/detokenize` accepts coerced/out-of-range ids | **fixed**: shared `token_ids` validates list, exact int (no bool), count cap, and vocabulary bounds; tests cover string, bool, negative, `len(vocab)`, and the success-shaped route. |
| QW-5 non-fp16 OpenCL device gives a generic build error | **fixed statically**: `_require_fp16` refuses before a program is built; fake-device tests cover absent and present extension. No non-fp16 hardware was available. |
| QW-6 `ATTN_WG_MAX` C/Python drift | **fixed**: Python value is passed as `-DATTN_WG_MAX`; the source literal is gone and tests pin the build option. |
| QW-7 AGENTS HEAD is stale | **partly fixed**: live HEAD corrected to `1b393c4` (code review at `734c56c`) and the committed status named. The proposed archive split of the 14k-word append-only ledger is deferred; it is documentation restructuring, not a correctness fix. |
| HIF-1 Phase A DSv4.1 admission/body boundary | **phase A fixed**: a bounded reservation rejects a full queue before headers, then the admitted request sends its 200/SSE and keepalive while waiting outside the gate lock; bounded waiters (64), 300 s deadline, one 429 with `Retry-After`, bounded `/warm` reservation, 128-connection listen backlog, shared 200k-node body budget, non-object JSON bodies rejected with 400, and plain-text `/tokenize` cap. Tests pin the rejected-stream no-header case, admitted-wait progress, the `/warm` full-queue case, malformed non-object bodies, and a background yield's release-before-reacquire order. Phase B (shared per-client rate limiter/error helpers) is deferred; it needs a policy decision, not a local patch. |
| HIF-1 Phase B rate limiter | **deferred**: the main server's limiter is coupled to its middleware; extracting it is a cross-stack API change and was not required to close the unbounded-thread failure. |
| HIF-2 Arc server contract / headline speedup | **deferred**: `ArcEngine` deliberately refuses resident/device-attention and q8_0/k8v4 because saved turns do not store the state those modes need. No Arc hardware run in this round; the probe-vs-serve limitation remains explicit in `intel_engine.py` and the benchmark page. |
| HIF-3 OpenCL source split/CI compile gate | **partly fixed**: fp16 fail-fast and single-source `ATTN_WG_MAX`; extracting the 800-line `GATES_SOURCE` and adding a hardware compile job need an OpenCL runner and are deferred. |
| SU-1 coverage floors for sessions/DSv4.1/Qwen4exp | **fixed 2026-12-08:** a measured full-suite coverage run added floors for `sessions.py`, `dsv41_server.py` and five CPU-reachable Qwen4exp modules, using the existing 10-point margin. `tools/check_coverage.py` now covers **62 modules** (clean total **44.77%**, 2,852 passed); the four Qwen4exp modules the CPU run does not import stay out rather than receiving zero floors. `tests/test_check_coverage.py` protects the required set. Contract [REQ-0034](requirements/REQ-0034.md). |
| SU-2 `/sessions` scalability | **deferred**: the endpoint still parses full records; a sidecar index needs a migration and compatibility plan. |
| SU-3 dependency-audit baseline | **deferred/open**: CI still reports rather than blocks; the tracked baseline remains an empty placeholder. |

Older report rows rechecked: `KEEPALIVE_S` already uses `env_seconds_or_exit` with a 3600 s maximum; `_CURRENT` already defaults to `{}` at the log site; `_turn_state` is already a side-effect-free `hasattr` predicate; `_to_dev` already documents why it copies the whole prefix; and `_regular_size` already uses `lstat`. `engine._kv_mode` keeps `SystemExit` deliberately for startup configuration, matching its docstring. The performance report's `pack_gemv_persist` launch-overhead premise is already contradicted by the tracked 241.70 -> 330.63 ms/step A/B; it remains a measured negative, not an open defect.

### Verification for this round

- `python -m pytest tests/test_cache_decisions.py tests/test_turn_durability.py tests/test_sessions.py tests/test_dsv41_server.py tests/test_intel_step.py tests/test_server.py tests/test_server_boundaries.py tests/test_agents_handoff.py tests/test_docs_links.py tests/test_config_reference.py -q` -> **367 passed, 10 skipped**.
- No full suite, model pack, Arc/CUDA hardware run, or coverage measurement; the recommended full-gate command is in the final review report.

## 2026-12-07 07:34 review round (`nemotron-3-ultra_ReviewAudit_202612070734.txt`)

The report was written against `1b393c4`; every row was re-checked against `2158ebf`, which contains
the between-round fixes it could not see. Most rows repeat the 2026-11-29/30 and 2026-12-06 findings,
so their prior verdicts stand; the remaining actionable items were the converter decode and the
legacy dimension fallback.

### Fixed in this round

| finding | change and pin |
|---|---|
| `trits_from_raw` / `trits_from_slots` / `phase_bytes` are slow and allocate block-sized temporaries | **fixed further**: the report's "5.6M Python iterations" premise was already stale - the decoder used 14 block-wide NumPy stages - but those stages still spent ~330 s of synthetic 27B-scale NumPy work. `kindi/convert.py` now decodes both ternary source formats through 256-entry byte lookup tables (one gather and three transposes instead of 14 multiply/mask stages) and keeps `phase_bytes` in uint8 (the maximum byte is 80, so it cannot wrap, and the old int32 copy is gone). `tests/test_convert.py` checks every one of the 256 PTQ1_0 byte values in every lane and all 81 ternary slot-byte combinations, plus the 80-byte no-wrap case. |
| `DEFAULT_DIMS` fallback was owned and checked separately by three engines | **fixed**: `kindi/layout.py` now owns `DEFAULT_DIMS` and `resolve_dims`; the plain, CPU and plan engines all call it. Explicit `dimensions` win, a non-object value is refused, and a manifest without dimensions accepts the fallback only for the legacy 2B inventory `(24 layers, width 2048, ffn 6144)`; a dimension-less 27B or other inventory is refused with its geometry named. A partial explicit dict is allowed only for a legacy 2B inventory whose provided values match the 2B defaults; a 27B pack missing head fields is refused. `tests/test_pack_dims.py` covers explicit, partial, empty, missing, legacy 2B, 27B and incomplete maps; `tests/test_plan_engine.py` constructs `TPEngine` far enough to prove its resolver call is the module function, not the local split-layout name. |

Measured on this host with 16,384-row chunks (20-run mean; the 27B estimate scales the chunk by
its 210M 128-weight groups and is indicative, not a full conversion):

- PTQ1_0 decode: **17.3 -> 8.6 ms/chunk (2.0x)**; scale estimate 221 -> 110 s.
- PQ2_0/Q2_0 slot decode: **8.5 -> 6.8 ms/chunk (1.25x)**; 109 -> 87 s.
- four-trit packing: **8.9 -> 2.3 ms/chunk (3.8x)**; 114 -> 30 s.

The decoder's output bytes are unchanged: the table is generated from the same scalar multiply/mask
expression, and the existing slot-layout and MTP-head tests still pass.

### Closed, dismissed, or deferred

| report row | verdict |
|---|---|
| B-1/B-6 `_kv_mode` raises `SystemExit`; duplicated in `cache.py` | **closed - deliberate**: it is the constructor's startup-config refusal before a model is loaded, as its docstring says; `cache.py` has no duplicate `_kv_mode` (the other parsers belong to `cpu.py`, `intel_step.py` and the plan engine). The report cited a function that does not exist. |
| B-2 `_turn_state` triggers `_State.__iter__` | **false premise**: `hasattr` performs an attribute lookup, not a call. `tests/test_turn_durability.py` constructs a real `_State` whose slot raises if the copy is completed and proves the predicate does not trigger it; `_iter_state` is the documented action that does. |
| B-3 `_to_dev` copies the full prefix | **closed - deliberate resume contract**: parked rows and the rows already in the engine belong to different sequences, so a suffix delta could mix conversations. The docstring records the exactness rule and the GTX 1080 OOM case it avoids; no "delta" claim exists in the code. |
| B-4 `KEEPALIVE_S` accepts 0/negative/non-numeric and has no maximum | **already fixed**: both servers use `config.env_seconds_or_exit(..., maximum=config.KEEPALIVE_MAX_S)` (3600 s); `tests/test_env_seconds.py` pins 0, negative, non-numeric, 3600 and 3601. |
| B-5 `split_groups` accepts 0/negative and can divide by zero or launch a huge grid | **false premise, parser hardened**: the value is only a comparison threshold for the column-split heuristic; it sizes no allocation, grid or divisor. `<= 0` deliberately disables the split and a large value only widens it. A non-integer now gets a named `SystemExit` from `engine._split_groups` instead of the bare `int()` traceback; `tests/test_plain_kv.py` pins 0, negative, default, large and `abc`. |
| high: side-stream event recorded on the null stream | **false premise**: the event is recorded on the null stream after the earlier work and the non-blocking side stream waits on it; that is the ordering handshake. The source comment states it. The Arc path has no CuPy arrays, so `_host_many` takes its NumPy branch. |
| high: `_host_many` catches all exceptions and masks CuPy errors | **closed**: there is no broad catch around the copy. A failed pinned allocation increments `PINNED_FALLBACKS`, exposed as `kindi_ckpt_pinned_fallback_total`; non-contiguous and multi-card views take the documented host path. Adding a second counter for an expected path would be noise. |
| high: pinned checkpoint copies on by default / side stream on with slots | **closed - measured choices**: WDDM first token 1.52 -> 0.98 s (issue #4, A/B in `tests/test_cache_pinned.py`); the stream is CUDA-only and the Arc/CPU paths do not use it. Both remain opt-out, not speculative defaults. |
| high: `_CURRENT` defaults to `None` and crashes `_log_internal` | **already fixed**: every read uses `_CURRENT.get() or {}` or the request-state fallback; `_log_internal` guards `None` and the access log ignores a missing meta. |
| medium: `DEFAULT_DIMS` lets a 27B pack load with 2B dimensions | **fixed**: the fallback moved to `layout.resolve_dims`; a manifest without dimensions is accepted only when its tensor inventory is the legacy 2B geometry. Explicit dimensions still win and old 2B packs keep loading; a dimension-less 27B map is now a startup refusal naming the geometry. `tests/test_pack_dims.py` pins all four cases. |
| medium: host residual stream / unfused attention / device argmax not default | **deferred or already addressed**: resident mode and device attention exist as opt-in experiment paths and the server deliberately refuses them because saved turns cannot represent device state; the Arc engine forces K11 off for sampling/grammar, while `intel-step` already defaults `KINDI_INTEL_ARGMAX=1`. The measured split path (1056 -> 1753 ms at long context for fused) is why the fused attention stays opt-in. |
| medium: `pack_gemv_persist` should replace the phase GEMV | **closed - measured negative**: 27B 241.70 -> 330.63 ms/step (+36.8%) in the tracked A/B; see the standing correction above. |
| medium: MTP has no verify loop and acceptance is low | **deferred strategic**: CP1 (batched verify, head K/V seeding) is roadmap work needing a kernel and a measured A/B, not a review-pass defect. The measured 6.9/8.0/8.6% rows and the no-speed-claim decision are already recorded. |
| low: `KERNELS` unsorted / Python 3.6 / Q2_0 exact scale equality / stale `work_lists` comment | **closed**: the tuple is a stable declaration order, the project runtime is 3.10 and the legacy 3.6 image is documented unusable, raw fp16 scale-bit equality is the pack's format contract (a tolerance would accept corrupted packs), and `work_lists` already documents element offsets. |
| low: `_dir_bytes` follows symlinks | **already fixed**: `_regular_size` uses `lstat` and is used by `_dir_bytes` and both block scans. |

The "could not assess" table (CUDA kernels, `kcpu.c`, full Arc layer path, MTP sources) is not an
actionable finding; those files were not part of the report's read, and the CUDA/CPU paths remain
covered by the existing focused suites and hardware-gated tests.

### Verification for this round

- `python -m pytest -q tests/test_pack_dims.py tests/test_plain_kv.py tests/test_convert.py tests/test_mtp_cpu.py tests/test_engine_gateway.py tests/test_plan_engine.py tests/test_tandem.py tests/test_cpu_kv.py tests/test_gqa_heads.py tests/test_agents_handoff.py tests/test_docs_links.py tests/test_project_memory.py` -> **213 passed, 1 skipped**.
- Synthetic converter benchmark (16,384-row chunks, 20 runs): PTQ1_0 17.3 -> 8.6 ms, slot decode
  8.5 -> 6.8 ms, four-trit packing 8.9 -> 2.3 ms.
- Real 2B PTQ1_0 end-to-end conversion: 320 tensors in 21 s; `bcodes.bin`, `dpm.bin` and `f32.bin`
  are SHA-256-identical to the installed older pack, and the `index.json` / `bcodes_index.json`
  tensor maps are equal. The only top-level key the new pack adds is `trit_pack`, the format field
  that older packs predate. No 27B conversion was run.
- All five installed packs (2B, 4B, 9B, 27B base, 27B `-mtp`) resolve through `layout.resolve_dims`
  to their manifest dimensions, so the inventory check did not disturb the working packs.
- Full CPU suite: **2,688 passed, 65 skipped, 3 warnings in 401.20 s**. The Python quality ratchet
  still reports 11 pre-existing findings in untouched files (`dsv41_server.py`, `intel_step.py`,
  `server.py`, `intel_layer.py`, `intel_ternary.py`, `jsonbody.py`); the changed files are clean.
- No CUDA, Arc or MTP hardware run in this round; hardware paths were not changed.

## 2026-12-08 review round (`AI_ReviewAudit_202612072113.txt`)

The report was written against `b8fcd93` and scopes only the Intel Arc A770 path. Every row was
re-checked against `6ea3c7b`; the resident-server and 5-trit gate changes it could not see are already
in this tree. No Arc hardware run was performed in this round.

### Fixed in this round

| finding | change and pin |
|---|---|
| 6. publisher-profile `presence_penalty=1.5` took the full-vocabulary host sampler path | **fixed for the presence-only path**. `Sampler._presence_candidates` takes the raw top-k plus every token within `BAND_T * temperature + \|presence\|` of the raw maximum, then applies the additive penalty and the unchanged final band/pick. The margin is a superset proof: presence shifts a seen logit by exactly `pp`, so a token outside that raw margin cannot enter the final band unless a `\|pp\|` boost (negative presence) or a maximum drop of at most `\|pp\|` (positive presence) brings it there; top-k is included explicitly. `server._mark_presence_seen` creates the mask once and marks only new prompt/forced/reply tokens instead of rebuilding `T + gen` and the whole mask every token. Tests: randomized full-row equivalence at temperature 0/0.7/1.5, top-k 0/20 and presence +/-1.5/2.0; an additive-margin regression; a promoted-runner-up test; a mapped-id branch test; a cold-tail candidate-count test; a finite-tail test; and both the incremental mask helper and the real generation-loop closure, including a real Sampler end-to-end pick with the loop's mask. Reproducible synthetic 248,320-vocabulary A/B: `python tools/presence_sampler_bench.py` -> about **3.9 -> 1.4 ms (about 2.7x)** here (three 50-run medians); that is a host-sampler component number, not a server tok/s claim. The A770 served A/B is recorded in `docs/benchmarks/2026-12-08-i7-8086k-arc-a770-presence-ab/`: five cold 128-token requests per arm with the same prompt/seed give **zero/new/old 15.51/14.91/14.57 tok/s**, sampler **1.374/2.904/5.055 ms** per call, new-vs-old median **+0.34 tok/s (point +2.33%; paired 95% interval includes zero)** with the same 128 ids, and new still **3.87% below zero**; the synthetic absolute saving reaches the served sampler but not as a 2.6x end-to-end gain. `repeat_penalty` still uses the full row because its multiplicative bound is not `\|pp\|`; the publisher profile has `repeat_penalty=1.0`, so the reported profile no longer pays the full row. |

### Already resolved or partly resolved before this round

| finding | evidence in the current tree |
|---|---|
| 1. ~193 blocking reads/token; server 5.59 tok/s | **already fixed**: `intel_engine` defaults the server to the resident layer loop with device attention and a host K/V mirror (`KINDI_INTEL_SERVER_RESIDENT=1`). The tracked A/B in `docs/benchmarks/2026-12-07-i7-8086k-arc-a770-server-resident/README.md` records **5.59 -> 15.68 tok/s** cold, with warm TTFT 1.512 -> 0.862 s. |
| 2. 5-trit pack refused by the Arc gate | **partly fixed before this round, 27B base only**: `intel_gate._LAYOUTS_27` admits the measured base-source 5-trit 27B while still refusing a 5-trit `-mtp` source and a 5-trit 2B (`_LAYOUTS_2B` has no 5). `docs/benchmarks/2026-12-08-i7-8086k-arc-a770-5trit-server/README.md` records **18.01 tok/s** median server decode vs 16.08 for the same-source 4-trit pack, with equal content; the 5-trit 2B remains an `intel-step` probe, not a served pack. |

### Deferred or dismissed

| finding | verdict |
|---|---|
| 3. Qwen4-35B-A3B has no native Arc serving engine | **deferred**: the non-expert work is still the reference/torch path; the separate Vulkan measurement (`2026-12-08-i7-8086k-arc-a770-qwen4-vulkan`) is external evidence, not a Kindi engine. A native router/expert loop is a new engine, not a review-pass patch. |
| 4. no token-axis GEMM / batched prefill | **partly fixed, 2026-12-09**: `pack_gemv4_T`/`pack_gemv5_T` and their phase-split/reduce forms, plus `ArcStep.prefill_batch` (host-state layer-wise chunk). The 4-trit 27B and 2B hardware gates are token-exact against CPU (logit max abs 2.5e-4 / 5.1e-4). The measured 8-token 27B chunk is **3.1 s vs 0.5 s** for the resident loop, so it is opt-in (`KINDI_INTEL_PREFILL=1`) until the device-side state phase lands; evidence `docs/benchmarks/2026-12-09-i7-8086k-arc-a770-prefill/`, design `docs/development/ARC-PREFILL-20261209.md`. |
| 5a. fused `norm_fold` in the default path | **deferred**: the served resident path by default (`KINDI_INTEL_FUSE=1`) uses `_norm_fold_resident`, which calls the fused kernel. The non-resident probe's fused kernel is inside `#ifdef KINDI_FUSED`; `tests/test_intel_step.py::test_fused_kernels_are_only_compiled_under_the_fused_define` pins that the default build does not compile it. Calling it in the non-resident path would change the compile policy (or need a new kernel) and needs a device A/B; the report's "same arithmetic, no new kernel" premise does not hold for a build that does not compile the kernel. |
| 5b. software-pipelined layer loop | **deferred**: needs double-buffered residual/K-V state and a measured queue-profile A/B on the card; a blind reorder could serialize less but add copies. |
| 7. long context: `ATTN_WG_MAX=2048` fallback and host prefix recasts | **deferred**: the work-group kernel's `sc`/`pt` arrays are local-memory capacity, so raising the limit needs a per-device compile/occupancy check; the host prefix mirror is a separate cache-lifecycle change. The resident server path uses device attention; no token-exact long-context hardware run was available. |
| 8. no `ArcEngine.feed_batch` | **fixed, 2026-12-09**: `ArcEngine.feed_batch` syncs the host state, chunks at `pf_T`/`batch_max`, calls the token-axis chunk, and uploads the advanced state once; `cache.Runner` takes checkpoints only between chunks. The hardware branch test restores a checkpoint at token 4 of a 10-token prompt and matches CPU. `batch_max` stays 1 by default because finding 4's chunk is slower than the loop; `KINDI_INTEL_PREFILL=1` opts the cache in. |
| 9. Qwen4 expert prefetch / whole-expert LRU | **deferred**: applies to the reference expert cache; the external Vulkan path and a native Qwen4 engine are separate work. No Qwen4 pack or A770 run in this round. |

No report row was dismissed as a false positive. Finding 1 is fully resolved at this HEAD; finding 2
is resolved for the measured 27B base source; the 5-trit 2B and `-mtp` source remain deferred. The triage
table records the tracked evidence rather than re-fixing them.

### Verification for this round

- `python -m pytest -q tests/test_sampling.py tests/test_server.py tests/test_property_sampling.py tests/test_bonsai_sampling.py` -> **187 passed** (workspace checkout at `6ea3c7b`); the focused `-k 'presence or sampling or host_topk'` run -> **44 passed**.
- `python tools/presence_sampler_bench.py` (248,320 ids / top-k 20 / presence 1.5; three 50-run medians, same host): about **3.9 -> 1.4 ms**, about **2.7x** for the sampler stage; the tool asserts the final candidate sets match before timing.
- `python tools/check_claims.py` -> **86 gates / 975 numbers**; `kindi.config_reference --check`, `compileall`, `tests/test_docs_links.py`, `tests/test_claims.py` and `git diff --check` are clean.
- `python tools/check_python_quality.py` -> exit 1 with the same **11 pre-existing findings** already recorded in the prior round; no new finding is introduced by the changed lines (the two `server.py` rows predate this work).
- Full CPU suite at `bc16d96` (source/tests identical to code commit `784bf3f`; the later commits are docs-only): `python -m pytest -q tests/` -> **2,792 passed / 66 skipped / 0 failed in 488.60 s** (exit 0). The skips are environment/hardware gates; no presence or sampler test was skipped.
- Real CPU-pack presence path: booted `server.create_app` with `KINDI_DEVICE=cpu` on `~/.kindi/packs/bonsai-2b` and sent plain, `presence_penalty=1.5` and `presence_penalty=-1.5` greedy requests -> **3/3 HTTP 200**, same 8-token reply, `/health` 3 requests / 0 errors.
- No Arc/Qwen4 device run or end-to-end tok/s measurement; the recommended commands are in the final review report.

### Cause versus symptom

The sampler fix removes the cause of the publisher-profile full-row work (candidate selection before
the additive penalty) and makes the server mask incremental, rather than caching a copy of the row
that the penalty still walks. The candidate band is deliberately limited to the additive presence
penalty; the multiplicative repeat penalty keeps the full-row path instead of claiming a bound it
does not have. The deferred rows are kernel, engine, or cache-lifecycle work that need the card and
a measured A/B; changing them without that evidence would repeat the tracked persistent-GEMV
negative.

## 2026-12-09: `Buffy_ReviewAudit_202612081402.txt` (HIF-5/HIF-6)

Requested scope: the HIF-5 shutdown turn-loss path and the HIF-6 per-backend persistence
capability. The report's other rows are not re-triaged in this round.

| finding | evidence in the current tree |
|---|---|
| HIF-5. close() drains the writer but not PRIO_TURN, so the newest turn can be lost | **fixed** (code `3dfb32e`, owner release `f3f4ebd`). `Kindi.close` resolves the turn owner, drains `PRIO_TURN` through `Scheduler.drain(5 s)` before clearing `runner`, and uses `Scheduler.run_waiting(PRIO_TURN)` when close is already on the `kindi-gpu` thread (the old code skipped the drain there and would have lost the same turn). It then waits `_turn_saves` and `Turns.wait(5 s)`. `test_close_drains_a_queued_after_turn_behind_a_slow_job`, `test_close_on_the_engine_thread_runs_a_queued_turn_job`, and `test_close_persists_the_newest_queued_turn` pin the slow-job, engine-thread and disk paths; the last one now calls `Turns.load()` and gets the 3 saved tokens. The existing normal-drain test stays green. |
| HIF-6. turn persistence is silently unavailable for every non-dense backend | **fixed as the report's explicit unsupported fallback** (code `3dfb32e`, owner release `f3f4ebd`). A single `_turn_owner` contract accepts the dense `Runner` or a served backend with an optional `turn_end` hook. `supports_saved_turns` is reported as `saved_turns` in detailed `/health` and `meta.saved_turns` in `/v1/models`; no owner returns `False` from `after_turn`, increments `saved_turns_unsupported`, and logs once instead of claiming a save. `test_after_turn_uses_a_served_backend_turn_hook`, `test_a_served_backend_turn_hook_saves_a_resumable_turn` (hook capture, `Turns.wait`, restart `Turns.load`), `test_after_turn_reports_an_unsupported_backend`, `test_turn_owner_prefers_the_runner_then_the_backend_hook`, and `test_health_reports_whether_turns_can_be_saved` pin the contract. `saved_turns` is a backend capability, not the `turn_save` setting; `docs/CONFIGURATION.md` and `kindi.conf.example` now say so. |

### Accepted scope and deferral

The report also asks to implement the highest-used served backend first and add a contract test per
served family. No served/native backend in this tree has a turn snapshot (`turn_end` exists only on
the dense `Runner`), so this round takes the report's allowed fallback: stop claiming saved turns,
report `saved_turns=false`, and return an explicit unsupported result. It does not fake a hook or a
store. A real served-backend snapshot plus restart resume remains a backend change, not a server
capability change; the fake-hook restart test fixes the contract shape for that follow-up. This is a
recorded scope decision, not a claim that served models persist turns.

### Verification for this round

- Focused durability/server selection at `f3f4ebd`: **61 passed** (turn, close, health and models
  cases); the focused owner/close selection after the audit fix: **14 passed**.
- `python -m pytest -q tests/test_config_reference.py` -> **9 passed** after regenerating the
  reference for the shifted `KINDI_*` source lines.
- Full CPU suite on the final working tree: `python -m pytest -q tests/` -> **2,877 passed / 67
  skipped / 5 warnings in 493.16 s** (exit 0); `tests/test_agents_handoff.py` plus
  `tests/test_config_reference.py` -> **13 passed**. No model, GPU or real served-backend run was
  made, so the real teardown path and actual served persistence stay unverified.

### QW-1..QW-4 follow-up (2026-12-09)

The four quick wins are present in commit `e69126d`. This follow-up checked each one against the
report and closed the remaining test/cleanup gaps:

| finding | evidence in the current worktree |
|---|---|
| QW-1. Ollama routes skip the end-of-turn save | **already fixed in `e69126d`**: the stream path calls `K.after_turn(locked=True)` inside the generation lock; the non-stream path calls `_schedule_turn(force=tracked)` after a successful `fut.result()`, and both skip a cancelled request. Tests `test_ollama_saves_the_turn_after_a_successful_answer`, `test_ollama_generate_saves_the_turn_after_a_successful_answer`, and the now stream/non-stream `test_ollama_cancelled_answer_does_not_save_the_turn` cover the matrix. |
| QW-2. spec_begin/first-sample failure bypasses cleanup | **already fixed in `e69126d`, with one hole closed here**: `_generation_cleanup` runs around `spec_begin`, the first `sample`, and the decode loop. A required tool call yields its forced prefix before those guards, so closing the generator there leaked `busy.active` and skipped `spec_end`/`runner.idle`. The working-tree fix wraps that yield and calls the same cleanup. `test_a_failed_spec_begin_still_clears_the_busy_state`, `test_a_failed_first_sample_still_clears_the_busy_state`, and `test_closing_a_required_tool_stream_clears_the_busy_state` pin all three paths. |
| QW-3. Turns.capture guard omits the recurrent-state copy | **already fixed in `e69126d`**: `capture` computes `state_bytes` from a supplied state's `sizes`, `_iter_state`, or the engine's `M`/`conv`, and adds it to `rows * per_row`. The strengthened test uses 16 KiB of real K/V rows that fit under the 500 KiB half-limit while a 2 MiB state pushes the total over, so it fails if the state term disappears. |
| QW-4. repeat penalty rebuilds prompt+reply per token | **already fixed in `e69126d`**: `_RepeatWindow` keeps a deque/Counter/set for a positive `repeat_last_n`, or one prompt set for `-1`, updates only new generated tokens, and returns the same set object. `test_repeat_window_matches_the_old_prompt_plus_reply_slices` now compares 40- and 2,048-token prompts to the old slices; `test_repeat_penalty_reuses_one_window_instead_of_rebuilding_it` and `test_repeat_penalty_window_stays_bounded_on_a_long_prompt` pin reuse and bounded size. A focused benchmark now measures the window stage (`tools/repeat_window_bench.py`, evidence `docs/benchmarks/2026-12-09-i7-8086k-cpu-qw4-repeat-window/`): **0.0064 -> 0.0008 ms/token (7.66x)** at prompt 2,048 with `repeat_last_n=64`, **0.0698 -> 0.0005 (138.74x)** with `-1`, **0.0236 -> 0.0008 (28.34x)** at 8,192 with 64, and **0.2081 -> 0.0010 (217.04x)** with `-1` (256-token reply, median of seven). At prompt 16 with `-4` the arms are within 0.1 us (**0.89x**, new marginally slower), recorded in `bench-small.json`. The synthetic 248,320-vocab sampler call is **5.80-5.95 ms/token**, so the combined path changes by an estimated **0.10-3.48%**; that figure is arithmetic on two measurements, not a served run. No server or tok/s speedup is claimed. |

Focused checks for this follow-up: QW server selection **12 passed**; cache guard test **1 passed**;
required-tool path selection **4 passed**. No model, GPU or HTTP forced-tool disconnect was run.

## 2026-12-09 second round: `PrincipalArchitect_ReviewAudit_202612081242.txt` (Q1-Q3)

The report was written against `6ea3c7b` and was not in this table before. Every row was re-checked
against the current tree (`0a895a3` plus the uncommitted QW-4/8K work). The audit round also ran the
2B hardware gate on the new mirror code: token-exact/saved-opening, branch/checkpoint and parked
resume **3 passed, 1 deselected in 17.98 s** at ctx 512 (`KINDI_ARC_PACK=.../bonsai-2b`), so the
per-layer offset reads and prefix upload are hardware-exercised. No 27B geometry was run.

### Fixed in this round

| finding | change and pin |
|---|---|
| Q1. the Arc K/V mirror reads the whole cache, not the prefix | **fixed**. `intel_cl._read_back`, `intel_step._Device.read_bytes` and `write_bytes` now take a byte offset. `read_kv_mirror(n)` reads each attention layer's `[0:n)` at `ai * ctx * NKV * HD * 2` instead of draining the whole context; `write_kv_mirror(n)` writes only that prefix and builds no `(layers, ctx, NKV, HD)` temporary. `test_raw_device_reads_and_writes_keep_their_byte_offset` checks the offset reaches `clEnqueueReadBuffer`/`clEnqueueWriteBuffer`; `test_the_kv_mirror_moves_only_the_prefix_at_each_layer_offset` checks the layer offsets, byte counts and host copies. |
| Q2. `begin_restore` docstring contradicts its readback and `_kv_high` stays stale | **fixed**. The docstring now says the readback is deliberate. `state_restored(n)` passes `n` to the K/V upload and sets `_kv_high = n`; `cache._state_restored(eng, n)` passes the opening/turn length (`p`), the parked resume position (`pos`) and the checkpoint position (`start`), so a shorter branch cannot leave the previous conversation's rows visible to the next sync. `test_a_shorter_restore_clamps_the_kv_high_water` feeds two tokens, restores one and asserts `_kv_high == 1` and the upload length. |
| Q3. OOM recovery matches an exception name and prints | **fixed**. `cache._is_oom` accepts `MemoryError`, a `kindi_oom` marker and the `OutOfMemoryError`/`OutOfMemory` names; the parked-restore message goes through `Runner.log` and the existing `cache_errors`/`last_cache_error` counters. `test_oom_detection_accepts_memory_error_and_a_declared_marker` pins the classifier. |

### Already fixed

| finding | evidence in the current tree |
|---|---|
| Q4. publisher presence path takes the full row per token | **already fixed** in the 2026-12-08 round below: `Sampler._presence_candidates` selects top-k plus the additive-penalty band before the penalty, and `server._mark_presence_seen` updates one mask incrementally. This report was written before that tree; no new change in this round. |

### Deferred or dismissed

| finding | verdict |
|---|---|
| Q5. `AGENTS.md` at 448 lines, history at 2,047 | **deferred**: `tests/test_agents_handoff.py` already fails at 450 lines and asserts the history link; this round adds one line (449) and the rollover rule remains a mechanical docs move. No code or correctness risk. |
| H1. Arc state path is O(state) at every checkpoint | **deferred**: Q1 removes the whole-prefix part, but changing the checkpoint policy needs a per-event bytes counter and a measured A770 A/B. |
| H2. engine state is exposed through side-effecting properties | **deferred**: an explicit `host_state()` API changes every cache/engine call site; needs a device A/B and a migration, not a review-pass patch. |
| H3. `server.py` is a god module | **deferred**: a multi-step API extraction; the report's own plan is one surface at a time. |
| H4. hardware tests are all-or-nothing per file | **deferred**: a test-harness split and `hardware` marker, but no defect and no hardware time in this round. |
| H5. Qwen4 external Vulkan path is not bridged | **deferred**: a config/docs lane for an external engine is a product decision; the native expert path is a separate kernel project. |
| S1. token-axis Arc GEMV | **done, 2026-12-09**: 4-/5-trit T kernels, split/reduce forms and the A770 exactness gates (4-trit CPU oracle, 5-trit Arc-loop oracle); the 27B rate is a measured miss (see finding 4). |
| S2. claim stability field | **deferred**: cross-cutting claims-schema change; the unstable Qwen4 prefill range stays labelled in its page. |
| S3. config registration per `KINDI_*` reader | **deferred**: the generated reference already gates the declared source; a registration layer is a larger refactor. |
| S4. proxy synthetic token ids need a contract | **deferred**: needs an id-dependent-route policy and a live proxy run; the class attribute and `docs/BACKENDS.md` note remain the current guard. |
| S5. re-baseline the Arc design document | **done 2026-12-09**: section 0.4 now records the OpenCL resident path (device state, host f16 K/V prefix mirror, 5-trit 20.08 tok/s / 645 enqueues, 8-row GEMV no-go) and marks the SYCL C ABI and kernel-per-op diagram as the original proposal. |

### `Buffy_ReviewAudit_202612081402.txt`: HIF-1..HIF-3 and SU status

| finding | evidence in the current tree |
|---|---|
| HIF-1. engine-error cleanup ran on the event-loop/request thread | **already fixed**: `_engine_error_plan` only counts/logs and returns the mutation; `_after_engine_error` submits it as a `PRIO_TURN` job and waits, and `_after_engine_error_async` awaits the same job with `asyncio.wrap_future`, so `reset`/`drop_state`/CUDA probes run on the engine thread. |
| HIF-2. prompt preflight can activate a LoRA adapter on a worker | **already fixed**: `qwen4exp_gen.generate` calls `use_adapter(req)` only when `_kindi_check` is absent; the check path renders and returns ids. `tests/test_kindi_check_contract.py` covers the served backends' check return values. |
| HIF-3. preflight semaphore bounds active checks, not the queue | **already fixed**: `_bounded_async` takes a non-blocking slot before `run_in_executor` and raises `QueueFull`, so at most two check tasks can be submitted; request bodies also pass a bounded `body_slots` gate before parsing. `test_prompt_preflight_refuses_when_its_bounded_workers_are_full` and `test_prompt_preflight_counts_inside_and_releases_its_slot` pin the slot behavior. |
| HIF-4. two HTTP servers duplicate transport/auth/validation | **deferred**: a shared `kindi/api` extraction, not a single-review patch. |
| SU-1. CI tests a modern FastAPI/Pydantic stack only | **already fixed**: the `runtime-compat` Python 3.10 job installs the legacy pins on the CPU-only server subset; recorded in the 2026-12-08 handoff bullet and `docs/CI.md`. |
| SU-2. no packaging metadata | **already fixed**: `pyproject.toml` builds the wheel, exposes the `kindi` console entry point and derives `PACKAGE_VERSION` from `VERSION`; `tests/test_packaging.py` passed in the 2026-12-08 round. |
| SU-3. quality/type/coverage ratchets permit blind spots | **deferred**: diff coverage and per-file new-code rules are a separate ratchet change; no new debt is added here. |
| SU-4. GPU regression coverage is manual only | **deferred**: a nightly self-hosted GPU lane is CI infrastructure, not a code fix; the deterministic `tools/arc_regression.py` harness already exists for it. |

### Verification for this round

- `python -m compileall -q kindi` -> exit 0.
- `python -m pytest -q tests/test_intel_engine.py tests/test_intel_step.py tests/test_cache_decisions.py tests/test_agents_handoff.py tests/test_docs_links.py tests/test_claims.py tests/test_repeat_window_bench.py` -> **169 passed / 9 skipped**.
- A770 2B hardware gate at ctx 512: `python -m pytest -q tests/test_intel_server.py -k "token_exact or branch or park_resume"` -> **3 passed / 1 deselected in 17.98 s**.
- `python tools/check_python_quality.py` -> exit 0 (ruff 177/189, mypy 53/53, pyright 796/829, pylint 243/245); the QW-4 benchmark tool's three new findings are fixed.
- Full CPU suite after this batch: `python -m pytest -q tests/` -> **2,887 passed / 67 skipped / 5 warnings in 544.57 s** (exit 0). The first run had one failure, the stale generated `docs/CONFIGURATION-REFERENCE.md`; `python -m kindi.config_reference` regenerated it and the focused test passed.
- `git diff --check` -> clean.
- No 27B geometry or server HTTP run; `Turns.load` is now fake-device pinned by `test_a_saved_turn_restores_the_turn_prefix_to_the_mirror` (the 2B hardware test covers the same `_state_restored` path via the saved opening).

### Cause versus symptom

Q1 was fixed at the transfer boundary (the device read/write calls now accept an offset) rather than
by copying the whole cache and slicing on the host, so every mirror caller gets the smaller transfer.
Q2 was fixed at the restore contract (`state_restored(n)` owns the high-water mark, and the cache
passes the restored length) rather than by clearing the mirror after a restore, which would have
re-read and hidden the stale rows instead of removing them. Q3 replaced the name-only OOM test with
an explicit classifier plus a marker, and routes the operator message to the existing log instead of
a separate print path. The deferred rows are kernel, engine-API, CI and docs work that need the card
or a multi-step migration; changing them without that evidence would only move the symptom.

## 2026-12-09 Buffy audit triage (`Buffy_ReviewAudit_202612091809.txt`)

Reviewed against `2e89011` plus this round's uncommitted changes. Every row below was re-checked
against the tree, not the report prose. No report row was dismissed as a false positive; the two
design departures are named under the table.

| row | finding | verdict |
|---|---|---|
| H1 | a stream outliving `close()`'s first wait loses its turn | **fixed**: `begin_turn(cancel_event)` registers in `_active_cancels`; after the first bounded wait `close()` sets every registered event, waits a second bounded interval for `turn_done()`, and keeps `runner`/the writer alive if a stream still ignores cancellation. The stream logs its turn as unsaved rather than clearing the runner underneath it. `tests/test_turn_durability.py::test_close_cancels_a_stream_that_outlives_the_wait`. |
| H2 | truncated GGUF tensor data reaches native repackers | **fixed**: local `GGUF` files validate `data_start + offset + nbytes` against the file size for every standard GGML type in `GGUF.GGML_BLOCK` (including Q2_K/Q3_K and F8), and the Gemma 4 mapping readers check the view they return; `fn_cpu`, `a3b_cpu` and `qwen4exp_ref` check the actual slice length before `fc_repack`/`Q.decode`. Header-only `RangeReader` fingerprinting still works because the size check is local-only. `tests/test_gguf_bounds.py`, `tests/test_tensor_extents.py`. |
| H3 | an unbounded `stop` list makes every token a linear scan | **fixed**: both `_validate_request` and `dsv41_server.validate_request` reject more than 16 sequences or 4,096 total UTF-8 bytes with a 400 (`param: stop`). `tests/test_server_boundaries.py`, `tests/test_dsv41_server.py`. |
| M1 | a damaged turn index can restore the wrong K/V rows | **fixed**: `Turns._validate_saved_turn` checks token count/dtype, unique block keys, and recomputes `_kv_block_keys(tokens[:p])`; it runs at startup and again in `load()` before any block file is opened. `tests/test_turn_blocks.py`. |
| M2 | `/v1/responses` never runs the inner response's `_end_turn` background | **fixed**: the outer streaming response carries the inner background task, and the non-stream branch awaits it exactly once in a `finally` (including disconnect/error paths). `test_responses_releases_the_chat_turn_registration` covers both shapes, and `test_responses_releases_the_turn_when_the_client_disconnects` sends `http.disconnect` after generation starts and checks the counter. |
| M3 | the SSE/NDJSON relay queue is unbounded for a slow client | **fixed**: each stream uses a `threading.BoundedSemaphore(64)` acquired by the producer before each scheduled put; the queue itself is unbounded, so the semaphore is the single bound and a put from a loop callback cannot raise `QueueFull`. A full budget blocks the producer; a disconnect or shutdown cancel wakes it. The existing `call_soon_threadsafe` test path is kept. `tests/test_relay_slot.py::test_the_relay_queue_is_bounded_and_backpressures_the_producer`. |
| M4 | `intel_step` float/sign loads trust `index.json` | **fixed**: `_checked_array_span` and `_validate_pack_arrays` check alignment, sign, count and file span for `f32`, `dpm16` and `signs_*` before allocation. The same trust in `intel_layer._f32`/`_signs` is also bounded. `tests/test_intel_step.py`, `tests/test_intel_layer.py`. |
| M5 | `ArcStep.__init__` leaks the OpenCL device on setup failure | **fixed**: `_load_pack`, `_allocate` and `reset` run in a `try` that calls the idempotent `_Device.release()` on any failure. `tests/test_intel_step.py`. |
| M6 | `expert()` does not check the expert index or rank | **fixed**: it requires rank 3, an integer (not bool) index, and `0 <= e < ne[2]`, then names the tensor and bound in the error. `tests/test_tensor_extents.py`. |
| L1 | the request benchmark's first decode step is synthetic | **fixed**: prefill is `ids[:-1]` and the last prompt token is stepped first; returned tokens feed decode, so TTFT is one step and `decode_tok_s` divides by `generated - 1`. `tests/test_bench_json.py`. |
| L2 | `tool_choice` is ignored without tools | **fixed**: `required` or a named function with no tools raises `ValueError`, which the server maps to 400; `auto`/`none` stay accepted. `test_responses_rejects_tool_choice_without_tools`. |
| L3 | MiB L3 cache is parsed as KiB | **fixed**: `parse_lscpu` parses the unit and converts MiB/GiB to KiB, refusing unknown units; `12 MiB` and `12288 KiB` compare equal. `tests/test_caps.py`. |

Design departures: the relay uses a bounded queue plus semaphore rather than
`run_coroutine_threadsafe(q.put(...))` so the producer does not submit one coroutine per token; a
stream that ignores its cancel event keeps the engine alive instead of being cleared mid-save, which
is the explicit trade the report asked for. The new stop cap is shared by chat, Anthropic and
Responses because all three enter `_validate_request`.

What was run: `test_gguf_bounds`, `test_tensor_extents`, `test_intel_step`, `test_caps`,
`test_bench_json`, `test_turn_blocks` and `test_turn_durability` -> **157 passed, 9 skipped**;
the server/boundary/relay/DSv4.1/Responses files -> **137 passed** and the Responses-focused
`test_server` selection -> **11 passed**; `test_intel_layer` -> **7 passed**. No GPU, model pack
or full-suite run was needed for these host-side changes.

Cause versus symptom: the stream fix changes the shutdown contract (registered cancel plus a second
bounded wait) rather than adding another retry around the lost save; the tensor fixes validate at
the real slice sites instead of trusting the header; the cache fix recomputes the content keys
instead of trusting `meta.json`; and the queue fix applies backpressure at the producer instead of
dropping chunks. `_end_turn` is still the single owner of the turn counter - the Responses path now
runs the existing background task instead of adding a second decrement.

### Post-audit follow-up (2026-12-09)

The mandatory second-pass auditor reproduced one real hole left in H2: `GGUF` only validated the
types in `qwen4exp_quant.BLOCK`, so a header-only Q3_K file (a type Gemma 4 accepts) passed the
header check and `gemma4.TensorFile.raw` returned a short view. `kindi/gguf.py` now owns a complete
standard GGML block table, and both the Gemma 4 mapping reader and its tensor-parallel slice check
the view length; three tests in `tests/test_gguf_bounds.py` pin the Q3_K refusal and the two raw
guards. The same pass found that a request arriving during shutdown was registered as untracked and
still generated: all three routes (OpenAI chat, Ollama and Anthropic) now return 503 when
`begin_turn` refuses, and non-stream requests register their cancel event so `close()` can cancel
them too; `test_a_closing_server_refuses_new_chat_work` covers both shapes. The relay now has one
bound (the semaphore; the queue is unbounded), so a put from a loop callback cannot raise
`QueueFull`. Smaller: `intel_step` reuses the validated `_signs` arrays instead of reading each file
twice, and the standalone DSv4.1 server adds `param: stop` to its stop-limit 400. The Responses
disconnect path is pinned by `test_responses_releases_the_turn_when_the_client_disconnects`, which
sends `http.disconnect` after generation starts.

Follow-up run: the 13 focused server/boundary/relay/durability/DSv4.1/Responses/GGUF/tensor/Intel/
caps/bench/turn files -> **421 passed, 9 skipped in 20.85 s**; the server/relay/durability/DSv4.1/
runtime-compat subset after the close-helper cleanup -> **319 passed in 12.71 s**; claims/docs/handoff
-> **32 passed**; `compileall`, `tools/project_memory.py --check` and `git diff --check` exited 0.
No GPU, model pack or full-suite run.

## 2026-12-09 test-gap audit (`MistralLarge4_ReviewAudit_202612092357.txt`)

This report is a static test-gap audit at `9e448fe`. Its two highest rows are checked below against
the current tree; no row is accepted from the report prose alone.

### Fixed in this round

| row | finding | change and pin |
|---|---|---|
| T-QW-1 | token-axis prefill has only on-card tests | **fixed off-card**. `test_feed_batch_splits_at_the_step_width_and_advances_each_token` checks the `pf_T` chunk sequence, one state upload, five host advances and the final device/mirror values (not only the chunk list); `test_a_mid_batch_failure_refuses_decode_until_reset` fails the second chunk and pins the refusal until reset; `test_feed_batch_falls_back_to_single_token_feed_when_unsupported` checks the old per-token contract; `test_feed_batch_refuses_a_chunk_outside_the_context` checks the boundary; `test_the_token_axis_prefill_refuses_unsupported_modes_and_bad_chunks` pins the q8_0, missing-GDN-path, oversized-chunk and past-context refusals; `test_fold_rows_matches_the_single_row_reference` compares the batched fold with `intel_layer.ref_fold` row by row. The hardware oracle remains `tests/test_intel_server.py`. |
| T-QW-2 | restore functions have no direct unit tests | **false premise for the named functions**, one missing path added. `tests/test_intel_engine.py` already calls `state_restored()` at lines 126/650/726/758 and `begin_restore()` at 732/756; `test_a_shorter_restore_clamps_the_kv_high_water` pins the clamp and prefix upload, and `test_the_server_uses_the_resident_step_and_fills_the_host_kv_mirror` pins capture-before-overwrite. The only uncovered branch was `restore_failed()`: `test_a_failed_restore_refuses_decode_until_reset` now pins the refusal and reset recovery. |
| T-QW-4 | no hardware/pack markers | **fixed for the documented selector**: `pytest.ini` registers `hardware` and `needs_pack`; the eight live Intel tests in `test_intel_step.py` and the one in `test_intel_mtp.py` carry `hardware`, and the pack tests in `test_dory.py`, `test_cpu_layers.py`, `test_cpu_kv.py`, `test_arc_regression.py`, `test_cpu_avx_fallback.py` and `test_qwen4exp_layers.py` carry `needs_pack` on the individual tests, not the whole mixed file. `pytest -m "hardware or needs_pack" --collect-only` over those files now collects **19** tests (previously 0 in the five unmarked files). The module-level skipifs and the separate manual `.github/workflows/gpu-smoke.yml` stay; the main `ci.yml` has no GPU runner, which remains deferred. |

### Post-audit follow-up (2026-12-09)

The mandatory second pass found one real cross-layer hole and one harness contract mismatch. The
fake step advanced only the device buffers, while `ArcStep.prefill_batch` advances the host
`M`/conv and K/V arrays; the new test therefore uploaded zeros and would have passed a regression
that dropped the state. `_FakeStep` now has a host-only `_advance_host` path, and the test asserts
the final device `M`/conv values and host K/V row. Separately, a chunk failing after the first left
`_restore_error` unset and the next `feed`/`step` allowed. `ArcEngine.feed_batch` now calls
`restore_failed()` before re-raising, so the engine refuses decode until reset;
`test_a_mid_batch_failure_refuses_decode_until_reset` pins it. The selector docs were also wrong:
`pytest -m "hardware or needs_pack"` previously reached none of the five unmarked live/pack files.
The individual tests now carry the markers, and the same `--collect-only` selects 19 rows.

### Deferred or dismissed

| row | verdict |
|---|---|
| T-QW-3 | **fixed from the measured full run**: the seven modules now have floors in `tests/coverage_floors.json` at ten points below the 2026-12-09 measurement: `intel_engine` 89.14 -> 79, `intel_gate` 94.44 -> 84, `backends/llamacpp` 92.61 -> 82, `jsonbody` 90.28 -> 80, `request_limits` 90.67 -> 80, `convert` 49.38 -> 39 and `dory` 88.57 -> 78. `tests/test_check_coverage.py` requires all seven keys and rejects any floor below its measured value; `tools/check_coverage.py` passes 69 modules. |
| T-QW-5 | **partially fixed on 2026-12-10; the broad 44-tool gap remains deferred (see the 2026-12-10 section below)**: the A/B tools parse recorded artifacts, but the report names no wrong number. A golden test per tool is a separate harness pass; the tested gates (`arc_regression`, `repeat_window_bench`, `prefix_gate`, `zero_tile_combine`) stay the priority. |
| T-H1 | **deferred**: the upstream CUDA/ROCm engines cannot be exercised on this host; CPU contract tests already exist for A3B/Qwen4 (`test_upstream_096.py`, Qwen4 layer tests). A CI rule for every unverified module is a process change, not a review patch. |
| T-H2 | **fixed**: the 2026-12-09 full run (2,943 passed / 70 skipped) is the new floor measurement, and the skip inventory in `tests/README.md` is refreshed from its 54 `-rs` groups. The GPU runner remains deferred under T-QW-4, not hidden by the inventory. |
| T-H3 | **already fixed**: `tests/test_cache_decisions.py` covers branch/park/resume decisions and failed-upload retry, and `test_a_saved_turn_restores_the_turn_prefix_to_the_mirror` covers the prefix upload; only the bit-exact device comparison stays on card. |
| T-S1 | **deferred**: a commit hook that requires a test file for every `kindi/intel_*.py` edit would misfire on docs/type-only changes and needs a maintained allowlist. The new tests above cover the case that motivated it. |
| T-S2 | **deferred**: an independent cache-Runner property model and a request-validation table are multi-day harness work; the existing example tests and the property suites for grammar/sampling/sessions stay green. |
| T-S3 | **deferred**: adding a required test field to 87 claim JSONs changes the claims schema; the current claims gate already ties every number to a tracked artifact. The new tests are named here and in the prefill design note instead. |

## 2026-12-09 performance audit (`MistralLarge4_ReviewAudit_202612092315.txt`)

This is a read-only performance review at `9e448fe`; every row is a measurement request or a
quoted number, not a new run. The measured rows below are tracked elsewhere and are not re-claimed.

| row | verdict |
|---|---|
| P-QW-1 attention tiling | **deferred**: needs an A770 run at 512/2048/4096/8192; the fused device form is already a measured negative at pos 400 (-19%). |
| P-QW-2 norm/delta fusion | **already measured, no new change**: the 2026-12-09 `norm_fold` block batching and `gdn_delta` row batching moved the resident path to 56.77 ms (4-trit) / 49.69 ms (5-trit); the remaining GEMV-epilogue fusion needs a device A/B. |
| P-QW-3 submit/argument caching | **deferred**: needs a fresh exclusive profile at `9e448fe`; the old 22.4 ms submit and 19.7 ms argument setup rows predate the resident path. |
| P-QW-4 sparse repeat penalty | **deferred**: the presence path has an additive-margin proof, but the multiplicative repeat penalty can promote a seen token from outside the top-k; a sparse version needs its own bound and exactness test. |
| P-QW-5 cache dirty flags | **deferred**: making `M`/`conv` cached properties changes the engine API and every cache caller; the current prefix-only K/V read is already landed. |
| P-QW-6 Qwen4 native stages | **deferred**: the external Vulkan path is the measured 20-50 tok/s lane; a native grouped expert kernel is a new engine, not a pass. |
| P-H1 prefill cliff | **already answered, not resolved by a new kernel**: the token-axis path is in the tree and its measured 8-token 27B chunk is **3.1 s vs 0.5 s** for the resident loop (`docs/development/ARC-PREFILL-20261209.md`), so it stays opt-in. The 4K/8K prefill matrix is still open. |
| P-H2 served decode target | **open**: 18.01 tok/s served vs the 30 tok/s floor is recorded; no new speed claim. |
| P-H3 device attention | **closed negative**: fused device attention lost 19% at pos 400; host attention stays the default. |
| P-H4 transport overhead | **measured, no change**: the loopback A/B records a -2.14% socket cost at 4-trit and no change at 5-trit. |
| P-H5 Qwen4 external lane | **documented**: the Vulkan lane is recorded as external evidence, not a Kindi backend or support claim. |
| P-S1 target arithmetic | **open strategy**: the target gap is a roadmap item; this round makes no model-speed claim. |
| P-S2 MTP | **closed negative**: 8.0% acceptance and 0.213x acceptance-model are already recorded. |
| P-S3 hardware selection | **partly fixed**: the markers above make `pytest -m hardware` selectable; the GPU CI runner is deferred. |
| P-S4 claim stability field | **deferred**: an optional variance/stability field is a claims-schema change across 87 files; the unstable Qwen4 prefill range stays labelled in its page. |

Round checks: `python -m pytest -q tests/test_intel_engine.py tests/test_intel_step.py` -> **120 passed / 9 skipped**; the marker selection `pytest -m "hardware or needs_pack" --collect-only` over the eight live/pack files -> **19 selected** (was 0 in the five unmarked files); the full suite is **2,943 passed, 70 skipped, 0 failed in 565.51 s**. The final coverage rerun is recorded in the close-out below; its `coverage.json` passes all **69** floors.

### Full-run close-out (2026-12-09)

The first complete coverage run exposed four harness defects that the focused tests had not:

| failure | cause and fix |
|---|---|
| 18 `test_plan.py` failures | `_validate_tensor_extents` now rejects a declared tensor whose bytes lie past the file end, and the MOE fake-GGUF fixture declared rows without writing them. `write_fake_gguf` now pads to `data_start` and writes zero-filled declared extents; the validator is unchanged because the old fixture was invalid. |
| `test_config_reference.py::test_reference_is_current` | the source line numbers moved after the Arc prefill edits; regenerated `docs/CONFIGURATION-REFERENCE.md` from `python -m kindi.config_reference`. |
| `test_no_secrets.py` (two rows) | the new benchmark pages copied machine paths from the run logs. The pages now use `~/.kindi` or `<models>`; the raw JSON/JSONL values were sanitized with the same redaction and `test_no_secrets.py` passes all 10 checks. |
| `test_secret_history.py` | the same paths are already committed history, so the five rows (two local-home hits and nine local-drive hits across three logs, the prefill page and the design note) are recorded in `tools/secret_history_baseline.json` with a reviewed note; history is not rewritten. |

Cause versus symptom: the fixture and the generated reference were repaired at their source; the secret gate was not weakened - the current-tree files were redacted and only the immutable history rows were baselined. The skip inventory was regenerated rather than padded by hand.

## 2026-12-10 remaining open findings

The two newest reports, `MistralLarge4_ReviewAudit_202612092357.txt` and
`MistralLarge4_ReviewAudit_202612092315.txt`, are already triaged above. This pass checked the
remaining actionable test-harness row and re-checked the performance deferral that the report left
open.

| row | verdict |
|---|---|
| T-QW-5 | **partially fixed**: the named `qwen4_arc_finish_ab.py` example was already covered indirectly by `test_claims.py`, but its summary trusted the separately printed `median`. It now derives every median from `token_s`, refuses `--runs < 1` and a negative warm-up before loading a model, and `tests/test_qwen4_arc_finish_ab.py` pins a stale-median row, the first-legacy-run exclusion, missing-arm refusal, the bad shapes, alternating arm rows, expert cleanup and hook restoration on success and failure. A one-token run remains allowed for prompt timing. `qwen4_arc_reference.py` already had JSON-path coverage; `test_qwen4exp_cli.py` now also pins its ids/prompt conflict and `--n-new 0` refusal. The other 40-plus tools stay deferred as a separate harness pass. |
| P-QW-4 | **deferred, reason verified**: the sparse repeat-penalty idea cannot reuse the presence bound while `repeat_penalty` accepts any value above zero. A value below 1 increases a seen logit, so a seen token outside the raw top-k can enter the final band. The full-row path stays until a sparse proof includes the seen ids and the maximum movement of the band threshold. No code change. |
| T-S3 | **fixed for the new page**: the 2026-12-10 Qwen4 native page now names the five gate nodes behind its test claim and states that the 1.21 tok/s rate is the benchmark command's result, not a pytest assertion. A global required `tests` field in every claim JSON remains schema work. |
| P-H2 / P-S1 | **open strategy, no code change**: the best served Bonsai rate is still 18.01 tok/s against the 30 tok/s floor. This pass makes no new speed claim. |

### Verification for this round

`tests/test_qwen4_arc_finish_ab.py tests/test_qwen4exp_cli.py tests/test_claims.py` passed; the
new summary reproduces the tracked `ab_summary.json` values from raw times. `compileall`,
`tools/check_claims.py` and `git diff --check` passed. No GPU, model pack or full-suite run.

**Cause versus symptom:** the harness now computes from the raw timings and rejects an empty
benchmark shape before model setup; the docs point at the exact gate nodes. The remaining
tool-test gap is explicit debt, not hidden by a passing summary test.


## 2026-12-14 Qwen4 performance audit (`MistralLarge4_ReviewAudit_202612141237.txt`)

The report is a read-only backlog at HEAD `f2e5421`. It states that the tree is unchanged since
`MistralLarge4_ReviewAudit_202612111610.txt`, so this pass triages both reports together. The
report has no claimed defect and ran no test, build or model. Every row was checked against this
tree.

| row | verdict |
|---|---|
| P-QW-1 (pin the expert file in host RAM) | **deferred**: `mlock`/pre-fault needs a host-memory A/B on the c-host harness. The 3x page-cache effect is quoted from `qwen4-iq4nl-mmap-20261211`, not reproduced here. |
| P-QW-2 (give the hot set the auto budget) | **already fixed in the two named tools** (`qwen4_arc_reference.py` and `qwen4_arc_c_host.py` already default `--hot-gb` to `None`); **fixed the two stale callers**: `tools/qwen4_arc_finish_ab.py` and `tools/arc_regression.py` defaulted to `10.0` and silently halved the budget. Both now default to `None` (device auto-size), and `arc_regression` omits `--hot-gb` unless the operator sets it. `ArcExperts` already logs the chosen budget. Pinned by `test_qwen4_arc_finish_ab.py` and `test_arc_regression.py`. |
| P-QW-3 (cross-layer expert batching) | **deferred**: needs a device A/B. `pack_gemv*_group` exists, but the report's own negative (`persist` +36.8%) says measure first. |
| P-QW-4 (q8_0 K/V on Qwen4) | **deferred**: the C host keeps its own f16 K/V; `KINDI_KV` is the Bonsai host-attention path. Wiring it changes the Qwen4 math path, so it needs a fixed-id plus speed A/B on the card. |
| P-H1..P-H5, P-S1..P-S3 | **deferred, design**: the resident dense layer, the 2-bit expert pack, card prefill, MTP acceptance and the server route are multi-day, hardware-bound work. The 50 tok/s budget stays open; no speed claim is made. |

Two defects found while verifying the two named tools:

- `tools/qwen4_arc_c_host.py`: the default text summary (no `--json`) referenced an undefined
  `hot`, so a full run ended in `NameError` after the model work. It now prints
  `result["hot"]["hot_gb"]`; `test_the_default_text_summary_prints_the_hot_set` runs the text path.
- The same tool accepted `--n-new 1` but `summary()` then took the median of an empty decode list
  (`statistics.StatisticsError`). It now reports `None` (printed as `-`) and the same test pins it.

### Verification for this round

`tests/test_qwen4_arc_c_host.py tests/test_qwen4_arc_finish_ab.py tests/test_arc_regression.py`
**46 passed / 1 skipped**; `compileall` on the three tools, `tools/check_claims.py` (96 gates,
1,076 numbers) and `git diff --check` passed. No GPU, model pack, host-memory run or full suite was
run.


## 2026-12-15 review audit (`Buffy_ReviewAudit_202612151048.txt`)

All 12 findings in the report were checked against the tree; each was real in the current
checkout. The fixes below were made directly and verified with focused CPU tests. Hardware
tests, the Arc workflow and the full suite were not run from this CPU session.

| finding | outcome | evidence and change |
|---|---|---|
| QW-1 saved-session key traversal | **fixed** | `kindi/kvsave.py` now has `_valid_key` (`KEY_RE` rejects `.` and `..`, plus a realpath containment check in `_dir`). `Store.put/get/drop` and `Sessions.save/restore` validate keys; `kv_drop` maps `ValueError` to 400. `tests/test_kvsave.py` covers `.`, `..`, separators, long keys, failed temp cleanup and the HTTP bad-key path. |
| QW-2 `/v1/kv` body guard bypass | **fixed** | `kindi/http_guard.py` owns the capped streamed JSON reader; `server._read_json_body` delegates to it and `server.py` passes `_read_body` (including `body_slots`) to `kvsave.add_routes`. Oversized bodies return 413, bad JSON/depth returns 400, and `QueueFull` still uses the server 429 handler. `tests/test_kvsave.py` and `tests/test_server_sessions.py` cover declared-over-limit, streamed-over-limit, nested JSON and valid-body paths. |
| QW-3 `norm_fold` lane count | **fixed** | `kindi/intel_step.py` selects the largest power of two in `[RMS_LANES, min(1024, max_work_group)]` and refuses a device with fewer than `RMS_LANES` lanes. `tests/test_intel_step.py` covers 1024, 768, 512, 256 and 128 limits. |
| QW-4 hot-set fixed temp and bare path | **fixed** | `qwen4exp_cache.save_hot` uses `statefile.atomic_write_text` (unique temp, atomic replace, cleanup, missing parents and bare filenames). `tests/test_statefile.py` covers a bare filename and a forced replace failure. |
| QW-5 unclosed files and fixed temp names | **fixed** | `qwen4exp_cli.verify` and `fn_cpu._load_mtp` use `with open(...)`; `dsv41_xcal` and `dsv41_server._remember` use the shared atomic writer. Existing CLI and dsv41 tests cover the paths; compile checks pass. |
| HIF-1 native model free path | **fixed** | `fc_free` and `fm_free` were added to `fncpu.c`/`fnmodel.c` (including a mapping-size header for POSIX `mmap`, all tensor buffers, layer state, work/MTP/checkpoint buffers, and safe NULL). `qwen4moe_c` and `fn_cpu` export/bind them; `Tensor` and `Model` have idempotent `close()`, context managers, `__del__`, closed guards and constructor cleanup on failure. `tests/test_qwen4moe_c.py` exercises real `fc_free`/`fm_free`, fake close-once behaviour and partial-model close; `tests/test_fn_cpu_lifecycle.py` covers the `fn_cpu` wrapper. |
| HIF-2 ArcDense and tool lifecycle | **fixed** | `ArcDense` has `_closed`, idempotent `close()` clearing keys, `__enter__/__exit__/__del__`, and `__call__` returns `False` after close. `tools/qwen4_arc_c_host.py` creates model/experts inside the try/finally and closes dense, head, experts and model in teardown. `tests/test_qwen4arc_dense.py` and `tests/test_qwen4_arc_c_host.py` cover double close, closed calls, failed construction and failed experts construction. |
| HIF-3 Arc batch/decode coverage | **fixed tests** | Device tests for homogeneous 2, 4, 16 and 17-group batches (including `tokens=2`) were added to `test_intel_q5k.py`, `test_intel_q4k.py` and `test_intel_iq4xs.py`; the 16/17 boundary checks the multi kernel vs loop kernel. `test_qwen4exp_arc.py` adds a fake-device `_forward_one` test for duplicate slots with distinct weights, mixed kernel families and batched calls, plus the budget-overflow fallback. Device execution remains hardware-bound. |
| HIF-4 duplicated boundary guards | **fixed body-guard extraction; route split deferred** | The shared `http_guard` reader now backs server routes and the extension `/v1/kv` routes, with the server admission slots passed through. `test_kv_routes_share_the_server_body_guard` pins 413/400 on `/v1/kv`. Moving protocol route families out of the 3,600-line server remains a larger refactor with no behavior fix, so it is deferred rather than mixed into this change. |
| S-1 Intel Arc verification lane | **workflow added; execution deferred** | `.github/workflows/arc-smoke.yml` is a dispatch-only self-hosted `[self-hosted, intel-arc]` lane for the focused device suites and the 27B `tools/arc_regression.py` check with report validation and artifact upload. `docs/CI.md` documents labels, setup and commands. It cannot be executed without the Arc runner. |
| S-2 cross-process durable state | **fixed** | `kindi/statefile.py` provides a portable file lock, unique temp atomic writes, fsync and cleanup. `kvsave.Store` locks mutations across processes with it and uses unique temp directories; `qwen4exp_cache`, `dsv41_xcal`, `dsv41_server`, `qwen4exp_cli` and `fn_cpu` use the shared write/read helpers. `tests/test_kvsave.py` runs two concurrent processes on one store and checks no key is lost; `tests/test_statefile.py` covers temp cleanup. |
| S-3 allocation failure classification | **fixed** | `intel_cl.CLAllocationError(ValueError)` carries the operation and status for `clCreateBuffer` failures; `qwen4exp_arc._allocation_failure` accepts only that type with codes -4/-5/-6. `tests/test_qwen4exp_arc.py` verifies a plain `ValueError` with the old hex text and a launch error do not evict the hot set; `tests/test_intel_cl.py` checks the typed status code. |

### Performed verification

- `python -m pytest -q tests/test_kvsave.py tests/test_intel_step.py tests/test_server_boundaries.py::test_json_body_has_a_node_budget_not_only_a_depth_limit tests/test_qwen4exp_cli.py` -> 105 passed, 10 skipped (before the final multi-process test; later `test_kvsave.py` -> 6 passed, 1 platform skip).
- `python -m pytest -q tests/test_intel_cl.py tests/test_qwen4exp_arc.py` -> 29 passed; then with the added Arc batch/decode tests `test_qwen4exp_arc.py`, `test_intel_q5k.py`, `test_intel_q4k.py`, `test_intel_iq4xs.py` -> 62 passed (device-only cases skipped).
- `python -m pytest -q tests/test_qwen4moe_c.py -k "native or close or exports or host_library_builds"` -> 5 passed, including the C host build, real `fc_free`/`fm_free`, and fake close tests.
- `python -m pytest -q tests/test_qwen4arc_dense.py tests/test_qwen4_arc_c_host.py` -> 22 passed, 1 skipped.
- `python -m pytest -q tests/test_statefile.py tests/test_fn_cpu_lifecycle.py` -> 6 passed.
- `python -m pytest -q tests/test_server_sessions.py -k kv_routes` -> 1 passed; YAML parse of `.github/workflows/arc-smoke.yml` -> ok; `compileall` on changed modules -> ok.
- Not run: Intel Arc hardware tests, the self-hosted Arc workflow, model-pack regression (`arc_regression.py`), full pytest suite, coverage floors and claims/project-memory gates; run those on the hardware lane or a clean full-suite pass.

## 2026-12-16 review audit (`Buffy_ReviewAudit_202612162354.txt`)

The fresh audit was triaged against the current tree. No finding was a false positive. QW-1..QW-4
were resolved first; this round also fixed HIF-2, HIF-4 and HIF-5 and extended the Windows CPU
boundary lane (S-3). HIF-1, HIF-3, HIF-6, S-1 and S-2 are deferred with the technical reasons
below. Focused CPU checks are listed under Performed verification; no GPU, model pack, live
serving or full-suite run was made.

| finding | outcome | evidence and change |
|---|---|---|
| QW-1 parked-block refcount leak | **fixed; both branches tested** | `Runner._park` now calls `_release_blocks` for each near-duplicate entry it filters out. The `KINDI_PROMPT_CACHE=0` reset moved into `Runner._reset_cache_off`, which calls `_release_blocks` for each parked entry, clears `_kv_blocks`, resets the engine and clears tokens/ckpt/parked. `tests/test_cache_decisions.py` has `test_near_duplicate_park_releases_the_replaced_entrys_blocks` and `test_cache_off_reset_releases_parked_blocks_and_clears_cache`; both assert block refs/`_held()` return to zero. |
| QW-2 Windows lock contention | **fixed** | `kindi/statefile.py` centralizes `lock_fd`/`unlock_fd`; Windows loops on `msvcrt.LK_NBLCK` with a short delay (no 9-second `LK_LOCK` failure). `cache._cache_lock` wraps open/lock failures in `CacheLockError`, and `Runner._prepare` keeps the saved opening when only the lock fails instead of deleting it as corrupt. `tests/test_kvsave.py` covers the mocked Windows retry and the shared lock through the two-process store test; `tests/test_cache_decisions.py` covers startup waiting for a live writer. |
| QW-3 `/v1/kv` slot parsing | **fixed** | `kvsave._slot_param` accepts only non-bool integers or integer strings, rejects null/list/float/negative/out-of-range before the engine call, and both routes return 400 with a `slot` message. `tests/test_kvsave.py` covers `"bad"`, `True`, `None`, a list, `-1`, `1.5` and `99` for save and restore. |
| QW-4 `/v1/responses` non-stream cancellation/errors | **fixed** | The non-stream path now cancels and awaits the drain task before `gen.aclose()`, returns 400 on cancellation, and retrieves/logs inner task exceptions as 500. The BaseHTTPMiddleware replacement is a pure-ASGI `_RequestMetaMiddleware` preserving request id, security headers, `_CURRENT` and request-state metadata while passing `receive` unchanged. `tests/test_server.py` covers disconnect-while-awaiting and producer-exception paths. |
| HIF-1 decode slots unwired | **fixed on CPU; hardware validation deferred** | `SlotScheduler` gives slot mode one worker per slot, and the completions, Ollama, Anthropic and Responses routes run streaming, non-streaming and keepalive work on checked-out views (`Gate(active=N)` admits N active plus queue waiters). The pool adds `acquire_slot`, named `checkout_slot` (used by KV save/restore), one-shot `release_slot`, in-flight error cleanup that keeps the failed view checked out until reset, and shutdown closing `SlotScheduler`, `Batcher` and `SlotSet` once. KV routes register with the close waiter, close cancels active streams and waits for live KV slot work, and queued pumps cancelled at shutdown release the gate. Views share one `Openings` and one `Turns` store, with target-view engines passed through save/load/capture and an index lock/drop for shared openings. `tests/test_slots_server.py` (17 tests) covers pool ownership, two concurrent HTTP requests, all route dialects, streaming disconnect and active-stream close, worker-failure cleanup ordering, close waiting for live KV work, KV save/restore slot targeting, shared-store and real Runner turn targets, real Batcher two-slot batching, real `SlotSet.close`, queued relay gate release and slot cleanup; the Windows CPU lane runs it. Hardware validation (`KINDI_TC=1`, `KINDI_SLOTS>=2`, token-exact concurrency and shutdown on CUDA cards) is still required. |
| HIF-2 unbounded opening writers/snapshots | **fixed** | `Openings` now uses one long-lived `kindi-opening-writer` and a bounded waiting deque (`Openings.MAX_QUEUED=1`; the oldest waiting snapshot is dropped when full and counted in `save_failures`). `_pending_bytes` reserves each snapshot's estimated host bytes in `_reserve` and is included in `_room_for`, so the writer can hold only one active plus one waiting snapshot within the half-free-RAM budget. `_threads` is gone; `wait()` waits on the writer condition. `Openings.close()` drains, stops the writer thread and releases its engine reference; `Kindi.close` calls it (and falls back to `wait` for test doubles). The host snapshot still occurs while the engine is parked because the API requires a point-in-time copy; the queue/budget bounds the copies. Tests: burst with slow `_write_arrays` (one thread name, at most `MAX_QUEUED` queued, no `_threads`, all drained), queued-byte host-RAM rejection, writer-close weakref engine release, existing close-drain and background-save tests. HIF-2 follow-up (2026-12-17): `Openings.close` marks closed before waiting, `wait()` waits for host snapshots still copying engine state (`_preparing`), the idle writer stays alive while an admitted snapshot copies, and a timed-out `Kindi.close` leaves the engine and runner open instead of releasing buffers under the copy; added `test_close_waits_for_an_inflight_host_snapshot_and_drains_it`, `test_close_keeps_an_idle_writer_alive_for_an_admitted_host_snapshot` and `test_kindi_close_does_not_release_the_engine_during_a_host_snapshot_timeout` (`tests/test_cache_decisions.py`). |
| HIF-3 cache lock held across disk reads/writes/restores | **deferred** | Verified still present: `_cache_lock` combines a process-global `RLock` with the file lock, `_write_arrays` holds it across `savez`/fsync/swap/GC, and `Openings.load` holds it through reads, validation and engine copies. A correct fix needs per-root locking plus a safe cross-process pin/GC protocol and a way to release before engine copies without reopening the GC race pinned by `test_a_saved_opening_load_cannot_race_a_gc_that_removes_it`. That is a 1-2 day concurrency redesign; no safe partial edit was made. |
| HIF-4 KV validation/atomic disk replacement | **fixed** | `kvsave._Dense._validate_blob` validates metadata kind/nM/nC/nK, exact array-key sets, token list/type/count (< ctx), M/C shapes/dtypes and K/V shapes/dtypes with row count == token count before `_park` or `_set_state`; failures raise `ValueError` (HTTP 400) without mutation. `Sessions._validate_blob` rejects malformed dict/meta/tokens/arrays/token-count blobs before any backend import, and `qwen4exp_gen.CPUDecode.state_import` validates kind, exact arrays, token count/context, uint8 state arrays and (when present) a `(1, H)` float32 pending array before mutating (and clears history/row if `state_load` fails); `state_export` omits a `None` pending array so pending-free prompt snapshots round-trip as `None`. Unexpected dense copy failures reset the engine and clear runner tokens/ckpt/turn state. `_replace_store_dir` swaps a complete temp directory with a recoverable `~old` backup (safe for keys ending `.old`, since `~` is outside `KEY_RE`), restores a backup-only entry before a new swap, restores the old entry if the swap fails, and startup recovers/cleans leftovers. `_disk_meta` rejects non-dict or non-finite/non-numeric `tokens`/`bytes`/`saved`/`used` fields; `Store.list` skips such entries and `_disk_get` validates array names/tokens/load errors (`allow_pickle=False`). Tests cover the dense validation matrix, copy-failure rollback, generic/CPU-decode validation before mutation, a `CPUDecode` pending-free snapshot export through HTTP save/restore and disk storage, simulated rename failure keeping the old entry, backup-only recovery, crash-backup recovery, `.old` keys and corrupt disk entries (including numeric metadata and listing/GC). |
| HIF-5 KV disk I/O on GPU thread/event loop | **fixed** | `Sessions` is split into engine-thread `export` / `prepare_restore` / `apply_restore` and I/O-thread `store_export` / `load_saved`, with direct `save`/`restore` preserved for API compatibility. `add_routes` accepts an optional `io_thread`; its default is a single-worker `kindi-kv-io` executor owned by `Sessions`, shut down by `Sessions.close()` through the app shutdown event and `Kindi.close` (idempotent). Save runs export on the engine executor then store on I/O; restore runs prepare on engine, load+fingerprint check on I/O, apply on engine; `kv_list` and `kv_drop` run on I/O. Route paths, status mapping and response keys are unchanged. `tests/test_kvsave.py` records thread names per operation, blocks both `store.put` and `store.list` to prove engine work and the event loop continue while disk I/O is blocked, and asserts the default pool is shut down. |
| HIF-6 Python-quality ratchet red | **deferred (3 findings fixed)** | `python tools/check_python_quality.py` now reports 193 regressed `(tool, file, rule)` entries (down from 196; 192 tracked + one untracked benchmark), with no new entries from this round. Two `kindi/kvsave.py` pyright findings and one `kindi/server.py` optional-member finding were fixed in passing. The baseline `review.head` is still 1,496 commits behind HEAD and the remaining entries span unrelated modules; refreshing the baseline/excludes is a CI policy change that requires triaging those existing entries, so the gate/baseline is unchanged and edited files are verified with targeted Ruff/Pyright. |
| S-1 server god-module decomposition | **deferred** | `kindi/server.py` remains 3,626 lines with the large `create_app` closure mixing auth, validation, relay, sessions, KV wiring and responses. Extracting slices is behavior-preserving refactoring with a large review surface and needs module-level seam tests; no unrelated decomposition was mixed into these correctness fixes. |
| S-2 session listing/write scaling | **deferred** | Verified still present: `SessionStore.list()` opens, parses and validates every `*.json` file and `_write_text` rewrites+fsyncs the whole record per mutation under the store lock. A summary cache/sidecar needs an mtime/size invalidation contract, corrupt-file parity and quota interaction tests; preserving the one-file source-of-truth format makes this a separate design round. |
| S-3 verification gaps (KV/lock/Responses/slots) | **fixed on CPU** | Added behavioral CPU tests for corrupt/partial KV restore, atomic swap rollback/recovery, slot parsing, lock retry, opening burst/budget, Responses disconnect/error and fake two-slot server routing (`tests/test_slots_server.py` from HIF-1). The Windows lane in `.github/workflows/ci.yml` runs `test_kvsave.py`, `test_slots_batcher.py`, `test_slots_server.py`, `test_cache_decisions.py` plus a targeted `test_server.py -k responses_non_stream` step, and `docs/CI.md` describes the lane. GPU token-exact slot validation remains hardware-bound. |

### Performed verification

- `python -m compileall -q kindi` -> passed.
- Focused pytest: `tests/test_server.py tests/test_server_sessions.py tests/test_cache_decisions.py tests/test_kvsave.py tests/test_cache_atomic.py tests/test_turn_durability.py tests/test_slots_batcher.py -q` -> **278 passed, 3 skipped, 2 warnings**; includes new cache, KV, CPU-snapshot round-trip, lock, writer-shutdown, executor-shutdown and Responses boundary tests (platform-skipped POSIX mode-bit tests remain skips).
- Targeted Ruff check of edited Python files (`kindi/cache.py`, `kindi/kvsave.py`, `kindi/server.py`, `kindi/sessions.py`, `kindi/statefile.py`, `tests/test_cache_decisions.py`, `tests/test_kvsave.py`, `tests/test_server.py`) -> passed.
- `.github/workflows/ci.yml` YAML parse -> `ci yaml ok`.
- `python tools/check_python_quality.py` -> 193 regressed entries (down from 196; fixed two `kvsave.py` pyright findings and one `server.py` optional-member finding, none added; HIF-6 baseline refresh deferred).
- HIF-1 follow-up (2026-12-17): `python -m compileall -q kindi` -> passed; focused pytest `tests/test_slots_server.py tests/test_slots_batcher.py tests/test_server.py tests/test_server_sessions.py tests/test_cache_decisions.py tests/test_cache_atomic.py tests/test_turn_durability.py tests/test_kvsave.py tests/test_relay_slot.py tests/test_upstream_096.py -q` -> **329 passed, 3 skipped, 2 warnings**; targeted Pyright on `kindi/cache.py`, `kindi/kvsave.py`, `kindi/slots.py` -> clean; `tests/test_slots_server.py` added to the Windows CPU lane and `docs/CI.md` updated.
- Not run: full repository pytest suite, GPU/OpenCL/CUDA tests (including CUDA decode-slot token-exact/concurrency/shutdown validation), model-pack regression, live serving/load, actual hosted Windows CI runner.

## 2026-12-17 review reports triage (Buffy)

Scope: `MistralLarge4_ReviewAudit_202612172344.txt`, `MistralLarge4_ReviewAudit_202612172328.txt`, `Gemini4Hydrogen_ReviewAudit_202612172321.txt` and the pasted Gemini architecture audit, checked against `main` at `789b7b24` (not the stale `21fadf29` snapshot in the reports).

| finding | outcome | evidence and change |
|---|---|---|
| QW-1 `Runner._park` TP `Dist` slicing | **fixed** | `kindi/cache.py` now uses `_host_rows(a, lo, hi)` for blocks and tail instead of `a[lo:hi]`; `Dist.__getitem__` rejects non-zero starts. Added `test_parking_uses_host_rows_for_nonzero_dist_slices` with a start-rejecting `DistLike`. |
| QW-2 `THINK_CLOSE` budget overshoot | **fixed** | After the forced-close loop `kindi/server.py` sets `finish = "length"` and breaks when `len(gen) >= max_new`; `test_forced_think_close_does_not_overshoot_max_tokens` pins `completion_tokens == 11` for `max_tokens=11`. |
| QW-3 slot worker CUDA device context | **fixed** | `SlotSet.step`, `Slot._run` and the `SlotSet.warm()` call in `__init__` now enter `cp.cuda.Device(self.s.card)`; tests record the card on `SlotSet.step`/`Slot._run`. |
| QW-4 Arc split cap and `run_step` profiling | **fixed** | `_attn_split_k` accepts `2 <= k <= 32` (matching `auto` for 8/24 heads; `33` refused); `run_step` calls `runner.profile_finish()` before `runner.close()` when `profile_mode == "queue"`; `test_attn_split_env_is_opt_in` updated. |
| QW-5 `f0e51299` kernel hardening | **mostly fixed/already present** | Current `main` already had the `gdn_mix_fold_norm` lane loop and clamp, `_fold_lanes` device clamp, GDN row alignment and `fwht` shifts. Added remaining guards: `_gemv_pub` handles `limit < parts`; `_gemv_queue` clamps parts and keys the cache by `(name, out, parts, trit_pack)`; `_gemv_group` falls back when `parts0 > max_work_group` and keys the cache by parts/trit; `_gdn_resident` checks `dev.max_work_group`; `argmax_row` initializes to `as_float(0xff800000u)`. Some hardware-bound fp16-scale checks remain deferred to Arc hardware. |
| QW-6 CLI/config bounds and dsv41 hygiene | **fixed** | `serve` registers `--slots` and rejects `< 1`; `config._validate` bounds `slots`, `turn_save`, `turn_keep`, `turn_disk_mb`, `turn_min`, `repeat_stop`, `draft_k`; restored `draft_model`/`draft_k` defaults, docs and config reference (47 keys, 652 env reads); dsv41 500 body is generic while details stay in the log; `--slot-dir` defaults to `tempfile.gettempdir()`; tests added. |
| QW-7 `admission.py` and Windows import crashes | **partly dismissed/fixed** | Kept `kindi/admission.py`: `tests/test_alternatives.py` imports it and checks parity/docstring (documented superseded reference); removing it would break an existing contract. `container.py` has optional `fcntl`, portable disk stats and lock/unlock helpers, and drops the nonexistent `kindi_dense`/`convert.choose_backend` check; `bridge/kindi_bridge/runtime.py` has guarded `_try_lock`. `docs/BACKENDS.md` notes the unwired upstream backends. |
| HI-1 `Turns` race/lifecycle and `kv_save` slot barrier | **fixed** | `Turns.load` holds `_cache_lock` across metadata/blocks/state reads and validation; `drop` holds one lock around `rmtree` and `_gc` and logs `CacheLockError` instead of failing a request or deleting a valid turn; writer error GC runs under the lock with lock-error logging; `Runner._prepare` counts turn-load failures in `cache_errors` and keeps the entry on a lock error; `Turns.close(timeout)` drains/stops the writer and `Kindi.close` uses it. Follow-up 2026-12-18 (REQ-0038): `Slot.state_guard()` holds the device context and `SlotSet.lock`, activates the slot and restores the previous active slot; `Slot._run` uses it too; `Sessions.export`/`apply_restore` hold the guard inside `V.lock`; `Kindi.checkout_slot(slot, cancel=None)` supports cancellation; `/v1/kv` routes shield checkout and engine jobs on cancellation and release any checked-out view directly. `tests/test_slots_server.py` covers guard serialization, save/restore guard depth, a property-based guarded round-trip, double-cancelled save release, cancelled checkout release and cancelled restore waiting for apply. |
| HI-2 shutdown ordering and global env mutation | **deferred** | Reordering `Openings` close behind stream cancellation/scheduler drain and removing import-time env/global `MODEL_SAMPLING` mutation cross engine lifecycles; deferred with the current shutdown tests as the guard. |
| HI-3 189 new quality-ratchet findings | **deferred** | `python tools/check_python_quality.py` still reports the same 189 pre-existing findings (mostly `arc/*` B023 and upstream type/pylint debt); this change adds none. Burn-down is a standalone large cleanup. |
| HI-4 server duplication, Vulkan wiring, bridge prompt dedup | **partly documented, remainder deferred** | `docs/VULKAN.md`, `kindi/vk/backend.py` and `docs/BACKENDS.md` now state Vulkan/dense are not wired in this fork; `.github/workflows/arc-smoke.yml` uses `--attn-split auto`; server decomposition and `dsv41_server` middleware reuse remain deferred. |
| ST-1/ST-2 decomposition and hardware CI | **deferred** | Module splits and self-hosted Arc/OpenCL hardware matrix are larger follow-ups; existing focused tests cover CPU-side boundaries. |
| earlier Arc speed findings (adaptive folds, pub16/parts37, GDN split, env cache, fwht) | **already resolved** | Present in `2d248363`/`789b7b24`; this change only added the remaining guards and smoke-workflow update. |
| packaging of Arc/Vulkan resources | **fixed** | `pyproject.toml` adds `kindi.arc` `*.cl` and `kindi.vk.shaders` `*.spv/*.comp/*.glsl`; `tests/test_packaging.py` asserts the declarations and built wheel contents. |

### Performed verification (this section)

- `python -m kindi.config_reference` -> wrote 47 config keys, 652 environment reads.
- `python -m compileall -q kindi bridge` and `git diff --check` -> passed.
- Focused pytest `tests/test_config.py tests/test_config_reference.py tests/test_cache_decisions.py tests/test_property_cache.py tests/test_slots_batcher.py tests/test_dsv41_server.py tests/test_intel_step.py -q` -> 273 passed, 11 skipped after fixing two newly added test expectations.
- `tests/test_slots_batcher.py` -> 5 passed; `tests/test_server.py` + new config/slots checks -> all passed; `tests/test_packaging.py` -> 15 passed (includes wheel build/install).
- `python tools/check_python_quality.py` -> unchanged 189 pre-existing findings; no new baseline growth.
- Follow-up audit fixes: `tests/test_turn_durability.py` and `tests/test_slots_server.py` fixtures updated for `Turns._closed` and `Slot._ss.s.card`; `tests/test_startup.py` covers the CLI `--slots` upper bound; `tests/test_intel_step.py` covers `_gemv_pub` workgroup limits; container lock helpers reuse `statefile.lock_fd` and `getuid` is Windows-guarded; `docs/BACKENDS.md` sentence repaired.
- Re-ran `tests/test_turn_durability.py tests/test_slots_server.py tests/test_cache_atomic.py tests/test_property_cache.py tests/test_startup.py tests/test_slots_batcher.py tests/test_cache_decisions.py tests/test_intel_step.py -q` -> 222 passed, 11 skipped; compileall and import checks passed.
- 2026-12-18 REQ-0038 slot KV follow-up: `tests/test_slots_server.py tests/test_kvsave.py tests/test_slots_batcher.py -q` -> 48 passed, 1 skipped; `tests/test_server_sessions.py -q` -> 10 passed; broader focused (slots, KV, batcher, sessions, cache decisions/property, turn durability, server, startup) -> 313 passed, 3 skipped; audit follow-up fixed checkout cancellation leak and added restore cancellation and Hypothesis round-trip tests; no GPU hardware run.
- 2026-12-18 prompt-cache slot guard follow-up: `kindi/slots.py` owns the shared `engine_guard`, and `kindi/cache.py` plus `kindi/kvsave.py` hold `Slot.state_guard()` around engine-state replacements in `Openings.load`, `Turns.load`, `Runner._set_state` and `Runner._unpark` and saved-session copies (read-only side-stream copies stay unlocked); added guard-depth and failure-path tests in `tests/test_cache_decisions.py` -> 50 passed, 2 skipped. Unavoidable follow-ups (CUDA hardware gate, close ordering, CPU/Arc memory preflight, full suite, global env/state cleanup) are listed in `docs/ROADMAP.md`; shared CPU/Arc weights stay a proposed feature.
- 2026-12-18 CPU/Arc slot hardware validation: `tests/test_slots_batcher.py tests/test_slots_server.py -q` -> 30 passed; `KINDI_CPU_PACK=... KINDI_ARC_PACK=... python -m pytest tests/test_slots_hardware.py -q` -> 2 passed (CPU Bonsai 2B and Arc A770 Bonsai 2B). The new `slots.EngineSlots` per-engine adapter was exercised with two concurrent HTTP slot requests (token-exact baselines and two-row batched passes), blocked-pass KV save/restore (zero copy/pass overlaps, max one copy), restored-slot reply/cached prefix, cancelled KV save/restore cleanup and a real streaming disconnect; no slot leaks or batcher leftovers. CUDA plan-engine hardware concurrency remains unrun.
- Not run: full suite, CUDA hardware tests, live serving, actual wheel on a non-Windows host.
