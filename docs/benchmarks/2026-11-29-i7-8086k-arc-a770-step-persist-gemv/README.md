# Arc A770: the persistent work-list GEMV costs the decode step 37% (built, measured, reverted)

Host: i7-8086K, Windows 10, 12 cores, Python 3.13. Card: Intel(R) Arc(TM) A770 Graphics,
driver 32.0.101.9175, OpenCL C 1.2. Date: 2026-11-29. Branch `merge/upstream-0.8.0`.

The item on the step-time list was "1,959 enqueues per step is roughly 200 ms of host overhead,
so land the persistent work-list GEMV plus a grouped reduce". Both halves of that premise were
already wrong: a submit measures 0.0183 ms (35.9 ms for 1,959), and the step's GEMV stream is
41.6 ms against this card's 49.88 ms weight floor
([host profile](../2026-11-29-i7-8086k-arc-a770-step-host-profile/README.md)). This page prices
the merge itself on the card instead of assuming it: the grouped work list is **token-exact and
37% slower**, so it was not landed.

## What was built

`ArcStep` gained a persistent work list per layer phase: `attn_qkv.weight` + `attn_gate.weight`
(48 GDN layers), `ffn_gate.weight` + `ffn_up.weight` (64), and `attn_q`/`attn_k`/`attn_v` (16) each
became **one** `pack_gemv_persist` launch instead of one `pack_gemv4` plus a `pack_gemv_reduce` per
matrix. Because the kernel walks a whole list into one output buffer, the consumers gained offsets:
`concat4` took a `boff`/`doff` pair and `silu_mul` a `uoff`, so the gate/up rows could be read out of
the shared group buffer without a copy. Scales were concatenated per group (element offsets, ~0.5 GB
of extra f32 on the 27B) and a group whose matrices straddle a 2 GiB codes chunk fell back to the
per-matrix path. 128 groups on the 27B, one launch each.

## Measured, same window

Both runs are the tracked teacher-forced command on the parent commit (`baseline`) and with the
grouped work list (`persist`), 3 timed steps after the first token:

| run | 27B ms/step | 27B enqueues | 2B ms/step | 2B enqueues |
|---|---:|---:|---:|---:|
| baseline (`27b-baseline-step.txt`, `2b-baseline-step.txt`) | **241.70 ms/step** | 1,959 | **65.82 ms/step** | 739 |
| persist (`27b-persist-step.txt`, `2b-persist-step.txt`) | 330.63 ms/step | 1,530 | 75.96 ms/step | 577 |
| delta | **+88.93 (+36.8%)** | -429 (-21.9%) | **+10.14 (+15.4%)** | -162 |

Against the recorded 233.70 ms/step baseline the merge is +96.93 ms (+41.5%); the 3.4% drift
between that run and this window's baseline is the same card on the same command. Both models stay
**token-exact 3/3** with the grouped list, so the rejection is device time, not numerics.

The 429 fewer submits are worth ~6.3 ms at the profile's measured 0.0147 ms/launch. The device
side gained ~95 ms.

## Why it is slower

`_gemv_queue` launches `pack_gemv4` as a 2-D grid, `(rows + 3) // 4` by
`parts = min(64, cols // 128)` - 40 at the 27B's 5,120 columns. Each work-item walks one
128-weight phase of four rows, so a 34,816-row FFN matrix gets 348,160 work-items.

`pack_gemv_persist` is `parts=1` by construction: `rows / 8` work-items, each walking **all 40
phases** of its eight rows, stepping `32 * rows` bytes between phases. The same FFN group is 4,352
work-items, ~8.5 per CU, and every item is a chain of 40 strided loads - not enough independent
work to cover DRAM latency. That is exactly the shape the 2026-11-26 ternary run measured at
2.307 ms against 0.475 ms for one work-group per phase on 4096 x 5120 (the 5x the phase split was
landed to remove), and the step change undoes it.

The pack page's 221-228 GB/s does not contradict this: that pass is **one** work list over the
whole 7.14 GB pack, all ~136 matrices in a single launch. A decode step cannot form such a list
because every layer folds its own input, and one layer's group is about 1/136 of that grid. The 2B
moves the same way with smaller groups, which points at the grid, not at the extra buffers.

## What a grouped reduce alone would buy

Keeping the phase split (`parts=40`) and merging a phase's 2-3 per-matrix `pack_gemv_reduce`
launches into one over a shared partial buffer saves ~128 launches/step on the 27B - **~1.9 ms,
under 1%** - and needs the same offset plumbing. It is independent of this kernel and was not
landed: it does not move the step, and the phase split already writes its parts in one buffer.

## The defect this found

`intel_pack.work_lists` built `soffs` from `rows * phases * 4` (bytes), but `pack_gemv_persist`
declares `scales` as `float *` and indexes it with `soff + ph * rows + r0` - an **element** offset.
In any multi-tensor list, every matrix after the first therefore read its scales four times too far,
usually past its own slice. The kernel's bit-exact validation used a single tensor (offset 0) and
the timed pass checked no output, so both passed. Fixed to element offsets in `kindi/intel_pack.py`
and pinned by `tests/test_intel_pack.py`; timings are unchanged (same bytes, wrong addresses), but
any consumer of a multi-tensor list was getting wrong numbers.

## Outcome

- The step wiring is reverted; the default step is the phase split, 241.70 ms/step in this window
  (233.70 recorded) and 65.82 on the 2B, both token-exact.
- The `soffs` unit fix and its test are the only code change.
- The launch-count item is closed with a negative result: at 0.0147 ms/submit the remaining 1,959
  enqueues are 28.8 ms. The phase table's 58.5/61.5/46.4 ms rows are inclusive timers that overlap
  the read/write rows (they sum past the step); the nesting-aware profile prices the exclusive rows
  at `_norm_fold` 9.0, `_gdn_delta` 5.2 and `_attn` 22.5 ms/step. Details:
  [step host profile](../2026-11-29-i7-8086k-arc-a770-step-host-profile/README.md).

## What this is not

- **Not a support claim.** Windows and OpenCL C only, no `libksycl.so`, no `KINDI_DEVICE=intel`, no
  `kindi serve` or `kindi verify` on the card.
- **Not an end-to-end change.** No step-path code changed; the numbers above are the A/B of the
  reverted patch.
- **Not a bandwidth result.** The isolated pack benchmark is unchanged; this page measures the
  per-layer group size a decode step can actually offer the kernel.
