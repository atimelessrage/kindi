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
