# Split-K attention on the Arc A770 — 2B auto and 27B control

**Result (2026-12-11):** The opt-in split-K path (explicit K=4) kept the
id and the logits and cut 2B prefill on the Arc A770:

| case | current `attn_decode_wg` | split-K, K=4 | split / current | speedup | max abs dlogit | ids |
|---|---|---|---|---|---|---|
| 4K | **63.996 s** | **37.149 s** | 0.580 | **1.72x** | 2.49e-5 | 128 / 128 |
| 8K | **199.862 s** | **92.306 s** | 0.462 | **2.17x** | 6.16e-5 | 128 / 128 |

The first step also fell: 4K 26.286 -> 13.052 ms, 8K 43.581 -> 17.500 ms. The top-1
logit was 128 in all four runs. `np.allclose` at `atol=rtol=2e-3` passed at both
lengths; the observed maximum difference is far below that bound.

A separate 512-token smoke test compared the split arm with the **CPU oracle**:
prefill 3.718 s on the A770, id 128, max abs dlogit **8.63e-5**. This is a correctness
check, not a speed claim; the CPU prefill took 18.992 s. The step report counts 3,054
split calls in that run.

## Auto K and the 27B control (2026-12-11)

`KINDI_INTEL_ATTN_SPLIT=auto` picks the measured K per head count: **K=8 for the 8-head
2B**, K=4 for the 16-head 4B/9B, and K=0 above that (the 24-head 27B keeps the existing
kernel). The 8-head K=8 came later (17.21 s against 18.67 s at K=4 on 2K; 74.80 s against
92.91 s on 8K); the 16-head K=4 came from the 4K sweep (see
[`../2026-12-11-i7-8086k-arc-a770-speed-matrix/`](../2026-12-11-i7-8086k-arc-a770-speed-matrix/README.md)).
The table below is the earlier K=4 auto run; the current 2B auto is K=8.

| case | path | prefill | K | split calls | ids | max abs dlogit |
|---|---|---:|---:|---:|---|---:|
| 2B 4K | auto | **38.145 s** | 4 | 24,558 | 128 | **2.49e-5** vs earlier K=4 |
| 27B 4K | reference | **285.417 s** | 0 | 0 | 128 | - |

The 2B auto logits are allclose to the earlier K=4 reference at `atol=rtol=2e-3`; the
top-1 is 128 in both. The earlier 2B reference was 63.996 s, so the auto result is
**1.68x** faster than the old kernel. The earlier explicit K=4 run was 37.149 s; auto
and K=4 use the same kernel, so the 1.0 s difference is one-run drift, not an auto
speedup. Auto removes the K choice; it does not change the math.

**The 27B split is a negative.** The 27B 4K reference finished in 285.417 s. The first
auto rule picked K=2 for its 24 heads; that run did not finish in 10 minutes, so it was
stopped with no report; no K=2 time is claimed. A second 27B 512-token auto check also
did not finish in six minutes, so that attempt has no report. The final auto rule returns
0 for 24 heads; a clean-GPU re-run on 2026-12-11 finished the same 512-token case in
**24.53 s** with **K=0 and 0 split calls** (`docs/benchmarks/2026-12-11-i7-8086k-arc-a770-server-ttft/`,
`check-27b-auto.py`). This is a guard against a regression, not a 27B speedup.

The 16-head case was unmeasured on this page. The 4B and 9B packs at 4K first took K=2:
**93.54 -> 69.89 s (1.34x)** and **127.33 -> 104.20 s (1.22x)**. A sweep then found K=4
faster: **58.08 s (1.61x)** and **92.10 s (1.38x)**, same ids, and K=4 is now the rule
([`../2026-12-11-i7-8086k-arc-a770-4b-9b-4k-attn-split/`](../2026-12-11-i7-8086k-arc-a770-4b-9b-4k-attn-split/README.md),
[`../2026-12-11-i7-8086k-arc-a770-speed-matrix/`](../2026-12-11-i7-8086k-arc-a770-speed-matrix/README.md)).

`auto-gate.py` checks the 2B auto report, its saved logits, and the 27B reference
control; it writes `auto-gate.json`.

## What changed

- `kindi/intel_step.py`: two new kernels, `attn_split` and `attn_split_combine`.
  `attn_split` gives one work-group to each (head, key slice) and writes the partial
  max, sum and weighted V. `attn_split_combine` merges the K partials for each head
  and applies the same sigmoid gate as `attn_decode_wg`.
- `KINDI_INTEL_ATTN_SPLIT` selects K. It is **0 (off) by default**; 2..16 is accepted,
  and `auto` picks K=4 for the 8-head 2B and 0 for the 24-head 27B. The measured
  speed runs use explicit K=4. The split path is used only on the existing fast path
  (`attn_decode_wg`, `pos+1 <= attn_cap`, `HD <= 256`), only when `pos+1 >= K`, and
  only in the **resident per-token `feed`/`step` path**. The constructor refuses the
  env without resident mode or with `KINDI_INTEL_ATTN_FUSED=1`. `feed_batch` accepts a
  split step since 2026-12-11: its token-axis path never launches the split kernel.
- The partial buffers are allocated once per `(NH, K, HD)`: `NH*K` floats for max,
  `NH*K` for sum, `NH*K*HD` for weighted V. At 2B K=4 this is 32 + 32 + 8,192 floats.
- `tools/arc_regression.py`: `--attn-split` sets the env after its clean-env setup;
  `--save-logits` writes the final logits for the gate. The report records
  `attn_split`.
- `tests/test_intel_step.py`: the env parser and the split/combine math are checked
  against `_attn_decode_numpy` at K=2, 4 and 8.
- `docs/CONFIGURATION-REFERENCE.md` was regenerated for the new env read.

The existing `attn_decode_wg` kernel remains the reference. The split path changes
the summation order only; it does not change the score, max-shift, gate or V math.

## Why it can help

The 2B pack has 24 layers, 8 heads, 2 KV heads, head_dim 256 and 6 full-attention
layers (every fourth layer). The current kernel launches one work-group per head:
8 groups. The A770 has 32 Xe cores. With K=4 the split kernel launches 32 groups,
one per (head, slice), and lane 0's serial max/sum/weight passes cover one quarter
of the keys. The combine is 8 groups and adds little. The rest of the model is GDN
and FFN, so the end-to-end gain is limited by the attention share; the 8K gain is
larger because the serial lane-0 work grows with n.

## Gate

`split-gate.py` reads the four regression JSONs and the four saved logits and writes
`gate.json`:

```sh
python docs/benchmarks/2026-12-11-i7-8086k-arc-a770-attn-split-k/split-gate.py
```

The gate requires:

- the reference requested `attn_split == 0` and launched no split kernel;
- the split arm requested `attn_split == 4` and launched at least one split kernel
  (`attn_split_calls > 0`);
- both reports have `ok: true`, the same `ctx`, `prefix_ids`, `n_new` and pack source;
- `got_ids == [128]` for both arms at both lengths;
- top-1 logit 128 for both arms;
- `np.allclose(split, reference, atol=2e-3, rtol=2e-3)`.

The launch counter is read from the step report, so the gate does not accept a copied
reference pair. `tests/test_attn_split_gate.py` pins that rejection.

The 512 smoke used the CPU oracle and the harness's own `max_abs_dlogit`; its JSON is
`smoke-512-cpu.json`.

## Commands

The four A/B runs:

```sh
bash docs/benchmarks/2026-12-11-i7-8086k-arc-a770-attn-split-k/run.sh
```

`run.sh` uses `C:/Users/ICH/.kindi/packs/bonsai-2b`; set `KINDI_2B_PACK` to use another
pack. It runs, in order, 4K reference, 4K split, 8K reference, 8K split. Each run uses
`--fill-to 4096` or `8192`, `--ctx 12288`, `--n-new 1`, `--expected-ids 128`, and
`--save-logits`.

The 512 CPU smoke:

```sh
python tools/arc_regression.py --check 2b \
  --pack-2b "C:/Users/ICH/.kindi/packs/bonsai-2b" \
  --fill-to 512 --ctx 12288 --n-new 1 --attn-split 4 \
  --json-out docs/benchmarks/2026-12-11-i7-8086k-arc-a770-attn-split-k/smoke-512-cpu.json
```

The auto check:

```sh
bash docs/benchmarks/2026-12-11-i7-8086k-arc-a770-attn-split-k/run-auto.sh
```

It runs the 2B auto arm, the 27B reference, and `auto-gate.py`. The initial 27B K=2
arm is not in the script because it was stopped; its command was the same as the 2B
auto command with `--check 27b --pack-27b ... --ctx 8192`.


## Files

- `regression-4k-ref.json`, `regression-4k-split4.json`,
  `regression-8k-ref.json`, `regression-8k-split4.json`: harness reports.
- `logits-4k-ref.npy`, `logits-4k-split4.npy`, `logits-8k-ref.npy`,
  `logits-8k-split4.npy`: final logits, 248,320 float32 each.
- `run-4k-ref.txt`, `run-4k-split4.txt`, `run-8k-ref.txt`, `run-8k-split4.txt`:
  command output.
- `gate.json`: id, top-1, max dlogit and timing comparison.
- `smoke-512-cpu.json`, `smoke-512-cpu.txt`: 512-token split arm against the CPU
  oracle, including 3,054 split calls.
- `2b-4k-auto.json`, `2b-4k-auto.txt`, `logits-2b-auto.npy`: 2B auto arm.
- `27b-4k-ref.json`, `27b-4k-ref.txt`, `logits-27b-4k-ref.npy`: 27B reference.
- `auto-gate.py`, `auto-gate.json`: auto checks and the 27B control.
- `run.sh`, `run-auto.sh`, `split-gate.py`: the commands above.

## Limits

- **One run per arm.** The final batch ran 4K reference, 4K split, 8K reference,
  8K split. The 4K reference was the first arm, after earlier runs. There is no repeat
  in this batch; the 8K pair is the cleaner control. The page reports the order.
- **27B split is negative.** The 27B 4K reference finished in 285.417 s. K=2 did not
  finish in 10 minutes, and a 512-token auto attempt did not finish in six minutes; both
  were stopped with no report. Auto leaves 24 heads at K=0; a clean-GPU check now finishes
  512 tokens with K=0 and 0 split calls (24.53 s, 2026-12-11). No 27B split speedup is
  claimed.
- **K=16 is measured (2026-12-14); 27B 8K is still open.** K=16 on the 24-head 27B
  gives 62.64 ms/token at 2,049 keys and 70.86 at 4,097, against 79.18 and 106.27 with
  no split, so `auto` now returns 16 for 17 or more heads (page
  `../2026-12-14-i7-8086k-arc-a770-driver-9261/`). The earlier 27B K=2 "did not finish"
  lines below are about the CPU oracle's wall time in `tools/arc_regression.py`, not a
  hung split path: the same sweep now completes every K in seconds. Auto now uses K=8 on the 8-head 2B, K=4 on the
  16-head 4B/9B and K=16 on 27B. The 2B K=8 sweep is 17.21/32.66/74.80 s at 2K/4K/8K
  against 18.67/37.11/92.91 s at K=4 (id 128 every time), so K=8 is the 8-head rule.
  The 16-head 4B did not gain at 4K or 8K (K=8 58.46/92.34 s, K=4 58.08/92.10 s).
- **Resident per-token only.** The split kernel runs only in the non-fused resident
  `feed`/`step` path; the non-resident probe, the fused path and `feed_batch`/
  `prefill_batch` do not launch it. The constructor refuses the env there, and
  `feed_batch` accepts a split step since 2026-12-11. The measured runs use `ArcEngine.feed`.
- **No CPU oracle at 4K/8K.** Those gates compare with the existing kernel. The 512
  smoke is the CPU check.
- **The split path starts at 4 tokens.** The first three tokens use `attn_decode_wg`;
  at 4K/8K this is negligible.
- **Prototype, later made the server default.** `KINDI_INTEL_ATTN_SPLIT` was 0 unless set in this run; on 2026-12-11 the Arc server started to select `auto` itself (`KINDI_INTEL_ATTN_SPLIT=0` opts out) — see `docs/benchmarks/2026-12-11-i7-8086k-arc-a770-server-ttft/`. No commit
  or claim file was made; this page and the code are uncommitted.

## Hardware and model

- Intel Arc A770 16 GB, driver 32.0.101.9175, OpenCL C 1.2, 32 Xe cores (the OpenCL
  report says 512 compute units), 64 KiB local memory.
- Host: Intel i7-8086K, 32 GB RAM, Windows 10 19045, CPython 3.13.6.
- Pack: `bonsai-2b`, 24 layers, width 2,048, 8 heads, 2 KV heads, head_dim 256,
  6 attention layers, context 12,288. The 27B control uses `bonsai-2.5-27b`, 64 layers,
  24 heads, 4-trit, context 8,192.
- Prompt: the four-id prefix `[128, 2562, 2027, 31823]` repeated to 4,096 or 8,192
  tokens; one greedy token; expected id 128.
