# Cline audit triage (2026-11-28, report `Cline_ReviewAudit_202611281427.txt`)

Reviewed at `fcc818d` (3 commits behind this branch's tip at triage time); line
numbers below are triage-time. Every finding was re-checked against the code, not
the report's prose. Verdicts: **fixed** (this branch), **closed** (false positive
or already handled, with the reason), **deferred** (real but not safely fixable
here: needs a GPU, a C compiler, or a bigger blast radius than a review pass).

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
| S15 | batch arena aliasing | **deferred**: needs the C compiler this host lacks; the in-tree `kc_batch_reuse_ok` exposure is the existing mitigation. |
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
| nit | `tp.py:265-273` warmup/timed tensor mismatch | **open**: the warmup runs `run()` before the `for W5 in Wt` loop, so it warms one tensor while timing several. Changing the loop means re-measuring a tuned path on the Arc; recorded for the next device window. |
| nit | `tandem.py:856` dead statement | **fixed**: the unused `max(1, ...)` line is a comment explaining that the sum is not used. |
| nit | `spec.py:1455` bare traceback on a bad `KINDI_SPEC_K` | **open (deliberate)**: an `int()` of the raw value still raises `ValueError` with the variable's name only in the config docs; a typed parse is queued with the other config reads rather than added here. |
| nit | `engine.py:359` pre-reserve log wording | **open**: the wording is cosmetic; the reserve itself is the `engine.py:355-358` fix the report already verified. |
| nit | `slots.py:198-217` stale results after a slot thread dies | **open**: closing it means tracking runner liveness in the batcher, which needs the multi-slot path on a card (no such run here). |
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
| S2 | `mtp_draft()` rebuilt the head from the sidecar every call (~700 MB I/O + full dequant) | **fixed**: one head per draft length kept on the instance (`_mtp_heads`), safe because the sidecar is immutable. |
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
