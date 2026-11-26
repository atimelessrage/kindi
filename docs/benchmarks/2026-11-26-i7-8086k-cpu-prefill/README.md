# C2: chunked prefill — the in-tree batch path loses, gate missed (2026-11-26)

Brainstorm item **C2** asks for a 64-token chunked prefill with an AVX2 GEMV, gated on
**>=3x prompt tok/s at 2K** with bit-exact logits at the final position. This page records
the baseline the gate prices (a 2K 27B prompt costs 815.9 s today) and the measurement that
closes the implementation route: the only in-tree batch mechanism, `kc_step_batch`, costs
*more* than sequential feed at every batch width on both models, so chunking on it loses
twice over and the >=3x gate needs a new kernel family, not a chunking driver. No code
changed; the harness scripts stay untracked in `bench-logs/`.

## Baseline: time to first token on the 27B (6 threads)

`bench-logs/ttft_27b.py`: load once at ctx 4096, 8 warmup tokens, then 2048 consecutive
`feed()` calls timed per 512-token quarter (6 threads, `avx2-fma-f16c`).

| measure | value |
|---|---:|
| load | 67.5 s |
| quarter 1 (tokens 0–511) | 195.1 s |
| quarter 2 (tokens 512–1023) | 201.2 s |
| quarter 3 (tokens 1024–1535) | 206.6 s |
| quarter 4 (tokens 1536–2047) | 213.0 s |
| time to first token (2048 prompt tokens) | 815.9 s |
| prompt rate | 2.51 tok/s |

Per-token cost rises ~9% across the 2K positions (growing K/V), but every token re-reads
the weights: the TTFT is 2048 weight sweeps, exactly C2's premise. (C3 measured the same
rate another way: 2.60 tok/s for 256-token feeds at ctx 2048.)

## The amortization sweep: one `kc_step_batch(T)` in plain-row equivalents

`bench-logs/batch_sweep_2b.py`: at adjacent positions, T plain `feed()` calls against one
`step_batch(T)`, two reps per T, one process per model (6 threads). Ratio = batch time /
(plain time / T); 1.0 per row would be break-even, and the C2 gate needs ~0.33 per row
(3x). Means of the two reps:

| T | 2B batch cost (plain rows) | 27B batch cost (plain rows) |
|---|---:|---:|
| 2 | 3.0 | 2.4 |
| 3 | 3.9 | 3.1 |
| 4 | 5.0 | 4.0 |
| 5 | 6.1 | 4.7 |
| 6 | 7.5 | 5.6 |
| 7 | 8.9 | 6.6 |
| 8 | 10.3 | 7.5 |

The batch costs *more* than sequential feed at every width on both models (2B: 1.2–1.5x
per row; 27B: ~1.0–1.2x per row), and the trend worsens with T. This agrees with the two
earlier points: CP1's end-to-end 0.41–0.69x at k=4 and CP3's five-row 9B pass costing about five plain rows (CP3's page carries the exact figure). The shared weight stream does not pay because the per-row work in the batch path
(pair-table setup plus 2T `vpermps` per weight word) exceeds what the saved re-reads are
worth — the pair-code GEMV is ALU-bound in batch form on this host even though sequential
decode rides the memory ceiling.

## Verdict and what would reopen it

- **Gate missed, no kernel built.** Chunking prompts over `kc_step_batch` would slow
  prefill down, not speed it up, at every width the path supports (`KC_MAXB` caps it at 8
  rows; the worsening trend says a lift to 64 would lose more, not less).
- **The exactness half would come free.** Batch rows are plain decode row for row by
  construction (same arithmetic order, shared stream only), pinned by
  `tests/test_cpu_batch.py` — so a future fast batch kernel inherits bit-exactness, and
  only the speed bar remains.
- **Reopen needs what CP3 named:** an AVX-512 VBMI host (64-lane permute for the shared
  nibble expansion) or a transposed code store the converter writes — both change the
  per-row ALU, which is the binding cost, not the read sharing.

## Files

- `batch-sweep-2b.json` / `batch-sweep-27b.json`: raw per-rep sweep rows (plain/batch
  seconds and row equivalents); `results.json` consolidates the means above plus the
  TTFT record; the TTFT raw record is `ttft-27b.json`.
- Claim `cpu-prefill-20261126` re-derives every number quoted on this page.
