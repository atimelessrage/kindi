# C3: CPU thread-scaling curve, 1–12 threads on 2B and 27B (2026-11-26)

Brainstorm item **C3** (`brainstormed_next_steps.txt`): publish the decode tok/s curve at
1, 2, 3, 4, 6, 8 and 12 threads on the 2B and the 27B, find the knee, and record the SMT
verdict — so the CPU backlog knows whether it is bandwidth-bound (C4/C5 first) or ALU-bound
(kernel work first). Gate: knee identified, SMT recorded as a measured no-go if it does not
help. No code changed; this is a pure measurement.

## Method

- Host: Intel i7-8086K (6 physical cores / 12 logical), native Windows, clang 18.1.8,
  `avx2-fma-f16c` build. One fresh process per thread setting; `OMP_NUM_THREADS=N`
  (the engine default is otherwise 6 physical cores, `OMP_PROC_BIND=close`,
  `OMP_PLACES=cores`).
- 2B (`bonsai-2b` pack): full `kindi bench --split-at none`, ctx 24576 (the engine default).
  Table columns are the bench prompt-read rate and the generation-curve decode rate at
  position 100 (the full 100/2000/8000/16000/24000 curve is in the per-setting JSONs).
  The 6- and 8-thread settings were run twice; the table carries the first run.
- 27B (`bonsai-2.5-27b` pack): a full bench per setting would take hours (its prompt-read
  phase feeds 20,000 tokens at ~2–3 tok/s), so a lean untracked harness
  (`bench-logs/thread_scale_27b.py`) loads the engine once per setting at ctx 2048, feeds
  8 warmup tokens, times a 256-token feed at position 108 (prompt read) and 10 decode steps
  at position 364. Same token ids and positions at every setting, so the curve is comparable
  even though the absolute rates are protocol-specific (short context, mid-K/V).
- Command shape (2B shown; 27B via the harness):
  `OMP_NUM_THREADS=N KINDI_DEVICE=cpu python -m kindi --pack <pack> bench --split-at none --json <out>`.

## 2B: prompt read and decode at position 100 (tok/s)

| threads | read | decode@100 |
|---|---:|---:|
| 1 | 14.5 | 10.6 |
| 2 | 26.1 | 19.3 |
| 3 | 35.7 | 23.9 |
| 4 | 44.6 | 29.9 |
| 6 | 44.0 | 32.5 |
| 8 | 54.5 | 39.8 |
| 12 | 39.4 | 29.7 |

Repeat runs: 6 threads read 45.1 / decode 29.9 at position 100, 8 threads read 55.2 /
decode 41.5 — within a few percent of the first runs, and the ranking (8 fastest, 12 below
6) is preserved in both runs.

## 27B: 256-token feed and 10 decode steps (tok/s)

| threads | read | decode |
|---|---:|---:|
| 1 | 0.77 | 0.73 |
| 2 | 1.6 | 1.49 |
| 3 | 2.1 | 1.99 |
| 4 | 2.16 | 2.13 |
| 6 | 2.6 | 2.46 |
| 8 | 3.12 | 2.95 |
| 12 | 2.39 | 2.26 |

## What the curves say

- **Knee:** 2B decode rises steeply 1→4 threads (10.6 to 29.9 tok/s) and flattens 4→6; 27B
  decode roughly doubles 1→2 (0.73 to 1.49 tok/s), climbs to 1.99 at 3, and the 3→4 step is
  nearly flat (1.99 to 2.13 tok/s). Past the knee both models still gain through 8 threads.
- **Peak at 8 on both models:** 2B decode 39.8 tok/s at 8 threads is 1.22x the 6-thread
  32.5 tok/s; 27B decode 2.95 tok/s at 8 threads is 1.20x the 6-thread 2.46 tok/s. Prompt
  read scales the same way (2B 44.0 to 54.5 tok/s, 27B 2.60 to 3.12 tok/s).
- **12 is a measured no-go on both:** 2B decode falls to 29.7 tok/s at 12 threads, 0.75x
  the 8-thread rate and below the 6-thread rate; 27B falls to 2.26 tok/s, 0.77x the
  8-thread rate and below 6 threads. Doubling all six cores loses everywhere.
- **SMT verdict is split, and it moved since 2026-11-10:** two SMT pairs (8 threads) now
  help on native Windows on both models, while full doubling (12) hurts on both. The
  2026-11-10 native sweep measured 8 threads *slower* than 6 (28.4 vs 43.2 tok/s on 2B);
  the engine has changed since (pair-code layout, GEMV kernels), the protocols differ
  (that sweep's block medians vs this sweep's bench curve), and this sweep is one run per
  setting (two for 2B at 6/8) — so 8 stays an explicit opt-in (`OMP_NUM_THREADS=8`), not a
  new default, until a median-of-runs re-check confirms it.
- **Re-aim for the backlog:** adding threads still pays through 8 on both models, so the
  decode is not ALU-bound in the 1–8 range — it is the GEMV stream stalling on memory, and
  the 2026-11-10 stage split already priced GEMV at ~90% of the token. That aims C3's
  answer at the bandwidth side first (C4 huge pages / prefault, C5 self-filling exactness
  matrix are pure wins under any curve), while ALU kernel work (C2 batched prefill, CP
  batch-GEMV family) has to clear a higher bar: it must beat simply running more threads.

## Files

- `t<NN>-2b.json`: full `kindi bench --json` output per thread setting (read rate plus the
  100/2000/8000/16000/24000 generation curve); `t06-2b-rep.json` / `t08-2b-rep.json` are
  the repeat runs.
- `t<NN>-27b.json`: harness records (`threads_requested`, `threads_engine`, `isa`, `ctx`,
  `load_s`, 256-token `read_tok_s` at position 108, 10-step `gen_tok_s` at position 364).
- Claim `cpu-thread-scale-20261126` re-derives every number quoted on this page.
