# Triage: the areas the last two review passes could not assess (2026-11-28)

The two newest review reports (`MiniMax-M3.1-Flash_ReviewAudit_202611282115.txt` and `...2119.txt`, in the
main checkout on the reviewer's side) both end with a "WHAT I COULD NOT ASSESS" section whose largest
entry is:

> GPU / CUDA / ROCm / Arc runtime behaviour, `kindi/kcpu.c`, every C-compiler path: out of reach.

This round took the three concrete pieces named there and audited them against the tree at `5c31c1d`
(plus the four uncommitted fixes of this session): `kindi/tp.py` lines 900-2100, the `kindi/kcpu.c`
batch arena, and the Windows monitor's C-buffer call. Every row below was checked against the code, not
against the earlier reports.

## Method

- **Source read.** `tp.py:900-1972` (both `build_plans` variants, `TPEngine`, `Dist`, `build_batch_plan`,
  `_feed_batch`), `kcpu.c:640-1400` (`Batch`, `batch_prepare`, `batch_fits`, `rows8_multi`, `gemv_multi`,
  `attn_b`/`gdn_b`/`ffn_b`/`head_b`, `kc_batch_rollback`, `kc_batch_release_owned`, the state block),
  `mmproj.py:255-290` (`rss_bytes`).
- **The C is runnable here, and the earlier note was wrong.** `docs/development/AUDIT-TRIAGE-20261128.md`
  row S15 recorded the arena as "needs the C compiler this host lacks". `cpu._find_cc()` finds clang
  18.1.8 under `C:\Program Files\LLVM`, and `tests/test_cpu_batch_arena.py` (8 passed) plus
  `tests/test_cpu_batch_synth.py` (10 passed) compile `kindi/kcpu.c` and execute it against synthetic
  packs. The C path was testable all along; the "deferred" note was an assumption, not a measurement.
- **The monitor was run** on this Windows host, and compared against a fully-declared ctypes call.
- **Every behavioural fix has a test that fails without it** (mutation-checked, see each row).

## `kindi/tp.py` 900-2100

| # | finding | status |
|---|---|---|
| T1 | `_run()` (the per-token two-card loop) and `TPEngine.feed_batch` (`_feed_batch`) switch `cuCtxSetCurrent` per card per segment but restored the previous context only on the success path: a launch failure (`RuntimeError`, `tp.py:1568` and `tp.py:1964`) escaped with the current context left on card 1. CuPy follows the current context, so the next CuPy call (sampling, `_ylog_get`, `s.y` reads) would run on the wrong device. The tandem path `_launch()` already had the `try`/`finally`. **Fixed**: both loops now restore in `finally` (`tp.py:1557-1573` in `_run`, `tp.py:1955-1969` in `feed_batch`), with the reason in a comment. **Test**: `tests/test_tp_launch_guard.py` drives both loops with a fake driver; removing the two restores fails 3 of its 3 assertions-carrying tests. | fixed |
| T2 | Event ring in `_run` (`tp.py:1557-1571`): records every 8th segment, syncs the event of 16 segments back, 8 reusable events. Checked the index arithmetic: the record at `i%8==7` uses slot `(i//8)%8`, the pop at `i%8==0 && i>=16` always has an entry recorded at `8(m-2)+7` in the same slot, so a plan with ≥16 segments never pops an empty ring, and a shorter plan never pops at all. | verified, no defect |
| T3 | `_host_buffers` (`tp.py:1420-1424`): `PinnedMemory(9*4*4*D)` = 9 slots × 2 parities × 2 cards × D floats, matching the `xbuf_ptr`/`flag_ptr` layout the exchange kernels and `_feed_batch` use. | verified, no defect |
| T4 | `_ylog_get` (`tp.py:1688-1704`) takes card 0's rows as `head_split[1]` and card 1's as `c1.R_head`; `Shard.R_head = head_split[card+1] - head_split[card]` (`tp.py:462`), so the gathered logits row matches the head the sampler reads for both the half and the VRAM auto-split layouts. | verified, no defect |
| T5 | `Dist` (`tp.py:1617-1680`), the cache's multi-card state view: `nbytes`, `__array__` and `__setitem__` agree on the layout (parts concatenated on the column axis for the K/V cache, on the flat byte axis for the GDN state), and `__setitem__` writes in place so a full card needs no second device copy. | verified, no defect |
| T6 | Every kernel launch, the `g5`/`gemm` tuning choice and the exchange timing remain device-bound: the fake-driver test proves the launch loop's bookkeeping, not that a launch does the right arithmetic. No Arc or CUDA run was made. | deferred (device) |

## `kindi/kcpu.c` batch arena

| # | finding | status |
|---|---|---|
| K1 | `batch_prepare` could report a prepared arena with a NULL buffer. `b_rows()` returns 0 and records nothing when `_aligned_malloc`/`posix_memalign` fails (`kcpu.c:686-690`), so the "every tracked block is non-NULL" loop over `keep_p` could never see the failure (it only holds successes), and the function fell through to `return 1`. Worse, `B.owner = m` is set before the allocations (`kcpu.c:733`), so `batch_fits()` then handed the half-built arena back as a cache hit for the life of the process: the first write goes through NULL instead of `kc_step_batch` returning -2. The function's own comment promises "Returns 0 on ENOMEM". **Fixed**: a `b_oom` flag (`kcpu.c:674`, set at `:687`/`:689`, cleared in `batch_drop` at `:698`) and the check now drops the arena on failure (`kcpu.c:772`), so `owner` goes back to 0. **Test**: `tests/test_cpu_batch_arena.py::test_an_allocation_that_fails_is_not_a_prepared_arena` (a 64 GiB `B.LOG` request; asserts `0` and that reuse is refused; skips only on a host whose allocator grants it). | fixed |
| K2 | `B.nt` is the arena's *capacity*, but `kc_batch_rollback`, `kc_batch_logits`, `kc_batch_hidden` and `kc_batch_vocab` used it as the *last batch's row count*. One arena is reused for a smaller batch (`batch_fits` accepts `B.nt >= nt`), so a 2-row pass in a 4-row arena left rows 2-3 holding the previous batch's vectors: `batch_rollback(keep)` with `keep` up to `B.nt` replayed those stale rows into the GDN state, and `batch_logits(row)` returned their logits as this batch's. **Fixed**: `B.nlast` records the rows `kc_step_batch` actually ran (`kcpu.c:1245`), is zeroed when the arena is (re)prepared (`kcpu.c:733`), and bounds all four readers (`kcpu.c:1275-1279`, `:1307`, `:1311`, `:1390`). `kindi/cpu.py` now raises instead of returning a NULL view (`cpu.py:1006`, `:1013`). **Test**: `tests/test_cpu_batch_synth.py::test_a_smaller_batch_does_not_expose_the_previous_batchs_rows`; reverting the two guards in C fails it. | fixed |
| K3 | `attn_b` keeps one q/k row in `float tmp[512]` and `gdn_b` the delta scratch in `float sk[128]`, with no dimension guard: a pack with `head_dim > 512` or `state_size > 128` would smash the stack on the first batched pass. No such pack exists today (Bonsai 2.5 27B is 128/128; `cpu.py`'s default is 256/128), and plain decode does not share these buffers. **Fixed (guard)**: `batch_check` refuses with -5 (`kcpu.c:1221-1223`). No test: a pack with those dims cannot be converted today, so the guard is a fail-closed default rather than a covered path. | fixed (guard) |
| K4 | Pair-table stride: `tabp = (MW+1)/2` with `MW = max(D, NFF, NV*HK, NH*HD)` (`kcpu.c:733-743`). Every GEMV input in the batch is one of those widths (q/k/v and the FFN gate/up take D, the FFN down takes NFF, `attn_output` takes NH*HD, `ssm_out` takes NV*HK, the head takes D), so `pairs = A[0]->C/2 <= tabp` holds, and the 32-byte alignment `_mm256_load_ps` needs holds too (`b_alloc` is 32-byte aligned, `tabp*8` floats is a multiple of 32 bytes, and both `g*512` and `8*p` floats are). **Test**: `tests/test_cpu_batch_arena.py::test_the_pair_table_stride_covers_the_widest_gemv_input` prepares four geometries (D, NFF, NV*HK and NH*HD each widest) through a new `kc_batch_pair_rows` probe and asserts the allocated stride equals `(max(D, NFF, NV*HK, NH*HD)+1)/2`; sizing it from max(D, NFF) again fails with "pair stride 32, but the widest GEMV input (128) needs 64". | verified, no defect; pinned |
| K5 | SNAP sizing: `soff` charges each GDN layer `NV*HK*HK + 3*CC` floats (`kcpu.c:762-769`), exactly the two `memcpy`s in `kc_step_batch` and the restore in `kc_batch_rollback`; a model with no GDN layer leaves `len == 0` and skips `SNAP` entirely. | verified, no defect |
| K6 | The reuse key checks every field `batch_prepare` sizes from, `RT` tracks `omp_get_max_threads()`, and `kc_batch_release_owned` only frees its own arena. **Tests**: the reuse key and the owner-checked release were already pinned (`tests/test_cpu_batch_arena.py`, 8 tests); the sizing is now pinned too — `test_the_replay_scratch_holds_one_slot_per_thread` reads the allocated totals back through `kc_batch_replay_slots` and asserts `RT == omp_get_max_threads()` and `R1/R2/R3 = RT * max(CC, 2*NK*HK) / RT * 2*NK*HK / RT * 2*NV`, and a foreign Model gets -1. A fixed 64 slots or `RT = 1` fails it. | verified, no defect; pinned |
| K7 | The arena needs 30 tracked blocks and `keep_p` holds 40 (`kcpu.c:669`); the overflow branch now sets `b_oom` instead of silently dropping the block. | verified, no defect |
| K8 | The batched and plain entry points check their arguments before touching the arena, a weight or the K/V cache: `kc_step_batch` refuses `2 <= nt <= KC_MAXB`, `pos0 >= 0`, `pos0 + nt <= ctx` and every `0 <= tok < emb.R`; `kc_step` refuses a token or position outside the model; and `embed()`/`embed_b()` clamp a 4-bit code above 8 to 8 (the both-zero pair) instead of indexing the 9-entry W0/W1 tables past their end. Untested before. **Tests**: `test_step_batch_refuses_bounds_before_it_prepares_the_arena` (each bound -1, the arena still unprepared, and two in-range calls reaching the stack guard's -5 so the bounds are not over-strict), `test_plain_decode_refuses_a_token_or_position_outside_the_model`, and `test_a_damaged_weight_code_is_clamped_to_the_zero_pair` (a code-15 embedding row gives a zero token vector, with a code-0 control proving the harness runs embed). Removing the token-id check, the position check or the clamp fails the matching test. | verified, no defect; pinned |

## Windows monitor (`kindi/mmproj.rss_bytes`)

| # | finding | status |
|---|---|---|
| M1 | `GetCurrentProcess()` was called without `restype`, so its `-1` pseudo-handle came back as a default `c_int` (`0xFFFFFFFF`) and only sign-extension when passed as `c_void_p` restored the pointer the kernel needs. It worked on this host, but by accident on the ctypes argument conversion, not by the declaration. **Fixed (nit)**: `kernel32.GetCurrentProcess.restype = ctypes.c_void_p` (`mmproj.py:275-276`, with the reason in a comment). | fixed (nit) |
| M2 | The `PROCESS_MEMORY_COUNTERS` mirror is the OS layout: x64 `sizeof` 72 bytes, `WorkingSetSize` at offset 16 (MSDN's field order, `PeakWorkingSetSize` before `WorkingSetSize`), `cb` set to `sizeof` before the call. A fully-declared ctypes version of the same call returned the same number as the code under audit (16,084,992 and 16,134,144 bytes in two runs of this host's Python). | verified, no defect |
| M3 | The failure path is honest: the call returns 0 → `rss_bytes()` returns `None` → the report records `rss_before/after = None` rather than a number. `AttributeError` (a host without `K32GetProcessMemoryInfo`, i.e. pre-Vista) is caught and yields `None`. | verified, no defect |
| M4 | **Test**: `tests/test_mmproj.py::test_rss_bytes_reads_the_working_set_on_windows` pins the Windows path to a plausible value (> 1 MiB); it skips on POSIX, where the `/proc/self/statm` branch runs and is already covered. | added |

## Correction to the earlier triage

`docs/development/AUDIT-TRIAGE-20261128.md` row S15 ("batch arena aliasing — deferred: needs the C
compiler this host lacks") is wrong on its reason: the compiler is present and the arena suite compiles
and runs `kcpu.c`. The aliasing question itself was closed by the reuse-key work; nothing about it is
still deferred.

## What is still not verified

- No device was touched: the `tp.py` finding is proven by a fake driver, not by watching a real launch
  fail and CuPy recover. Phase 4's live MTP/Arc gates remain open.
- K3's guard has no test (no convertible pack has those dimensions).
- Nothing here measured anything: no tok/s, no timing, and no claim file was touched.
