# Arc A770 server matrix: 2B, 4B, 9B and 27B at 2K, 4K and 8K (2026-12-11)

The Arc server now uses **K=8 split-K on the 8-head 2B, K=4 on the 16-head
4B/9B and K=16 on the 24-head 27B** (the 27B rule changed on 2026-12-14; this page's
27B rows are the earlier K=0 cells, see
[`../2026-12-14-i7-8086k-arc-a770-driver-9261/`](../2026-12-14-i7-8086k-arc-a770-driver-9261/README.md)),
where the 5-trit 27B is **269.83 s TTFT / 15.60 tok/s** at 4K and **128.20 / 17.78**
at 2K with the same reply hashes. The old auto rule gave the 2B K=4 and the 4B/9B K=2. Sweeps found K=8
and K=4 faster, so the rule changed. This page records the new matrix: three
loopback requests per cell at a 2,295-token, 4,580-token or 7,902-token prompt,
with cold TTFT, warm TTFT and decode tokens per second. It also has the 5-trit
27B pair and the 2B/4B/9B 8K rows.

## Method

`tools/arc_server_ab.py` on the real app through loopback uvicorn, one process
per cell, `KINDI_INTEL_ATTN_SPLIT=auto`, ctx 4,096 for the 2K prompt and 8,192
for the 4K prompt, 32 greedy tokens. Each JSON records
`engine.attn_split`/`attn_split_auto`/`attn_split_calls` from the engine's own
report, so the K column is measured, not inferred. (The older K=2 rows on the
server pages predate that field.) The two 5-trit 27B cells use the same command
with `--pack ~/.kindi/packs/bonsai-2.5-27b-trit5`, and the 8K cells use
`prompt-8k.txt` at ctx 12,288. Run 1 is cold; runs 2-3 hit the default
prompt cache. The 4-trit packs are the measured Bonsai 2 2B/4B/9B and Bonsai 2.5
27B; the last two rows use the 5-trit 27B pack.

## Result

| model | prompt tokens | split K | cold TTFT s | warm TTFT s | decode tok/s | per-run tok/s |
|---|---:|---:|---:|---:|---:|---|
| Bonsai 2 2B | 2,295 | 8 | **17.79** | 0.139 | **107.2** | 107.2, 102.6, 108.2 |
| Bonsai 2 2B | 4,580 | 8 | **37.87** | 0.176 | **93.5** | 96.0, 91.5, 93.5 |
| Bonsai 2 2B | 7,902 | 8 | **72.36** | 0.209 | **81.7** | 81.7, 77.5, 81.7 |
| Bonsai 2 4B | 2,295 | 4 | **30.74** | 0.300 | **63.7** | 63.8, 62.5, 63.7 |
| Bonsai 2 4B | 4,580 | 4 | **67.92** | 0.397 | **52.8** | 53.2, 50.8, 52.8 |
| Bonsai 2 9B | 2,295 | 4 | **49.27** | 0.349 | **41.3** | 41.3, 38.8, 41.3 |
| Bonsai 2 9B | 4,580 | 4 | **105.69** | 0.436 | **36.6** | 36.6, 36.0, 36.6 |
| Bonsai 2 4B | 7,902 | 4 | **135.46** | 0.459 | **42.8** | 42.9, 38.7, 42.8 |
| Bonsai 2 9B | 7,902 | 4 | **201.14** | 0.546 | **31.0** | 31.0, 30.6, 31.4 |
| Bonsai 2.5 27B | 2,295 | 0 | 135.06 | 1.004 | 13.7 | 13.7, 13.7, 13.7 |
| Bonsai 2.5 27B | 4,580 | 0 | 327.43 | 1.278 | 10.4 | 10.4, 10.4, 10.4 |
| Bonsai 2.5 27B (5-trit) | 2,295 | 0 | **121.03** | 0.967 | **14.9** | 15.0, 14.0, 14.9 |
| Bonsai 2.5 27B (5-trit) | 4,580 | 0 | **299.60** | 1.315 | **11.1** | 11.1, 11.2, 11.1 |

The 27B 2K cells stopped at 3 tokens (EOS; `completion_tokens_per_request` is
3), so their decode median covers 3 tokens. Every other cell ran 32 tokens, and
the 27B 4K cells are the stable 32-token decode comparison.

Against the earlier 2026-12-11 run (K=2 on the 16-head packs, K=4 on the 2B):

| cell | then TTFT / decode | now TTFT / decode | change |
|---|---|---|---|
| 2B 2K | 19.00 s / 93.8 | 17.79 s / 107.2 | -6.4% / +14.3% |
| 2B 4K | 43.64 s / 76.8 | 37.87 s / 93.5 | -13.2% / +21.8% |
| 4B 2K | 34.23 s / 52.6 | 30.74 s / 63.7 | -10.2% / +20.9% |
| 4B 4K | 83.27 s / 39.2 | 67.92 s / 52.8 | -18.4% / +34.5% |
| 9B 2K | 53.24 s / 36.3 | 49.27 s / 41.3 | -7.5% / +13.6% |
| 9B 4K | 121.00 s / 29.6 | 105.69 s / 36.6 | -12.7% / +23.8% |

The 27B rows moved by run drift only; its split choice did not change. The 2B
cells changed from K=4 to K=8 (see the K sweep), and the 5-trit rows are new
cells, not drift.

`engine.attn_split_calls` in the JSONs: 2K 14,370 (2B) and 19,192 (4B/9B), 4K
28,080 and 37,472, 8K 48,012 (2B) and 64,048 (4B/9B), and 0 for the 27B at both
sizes.

A second full matrix run earlier the same evening (`<cell>-run1.json`) moved cold
TTFT by at most 1.4% and median decode by at most 2.5% for the old 4-trit cells.
Run 1 predates the `engine` field but used the same `KINDI_INTEL_ATTN_SPLIT=auto`
command. The 2B K=8 cells and the 2B 8K cell are one run each (three requests);
their K=4 comparison is the earlier 2B server cells.

### Context scaling: 2K, 4K and 8K

Cold TTFT and decode for the 2B: **17.79 / 37.87 / 72.36 s** and **107.2 / 93.5 /
81.7 tok/s**; for the 4B: **30.74 / 67.92 / 135.46 s** and **63.7 / 52.8 / 42.8
tok/s**; for the 9B: **49.27 / 105.69 / 201.14 s** and **41.3 / 36.6 / 31.0 tok/s**.
The 8K prompt has 7,902 tokens (1.73x the 4K prompt), and TTFT grows 1.91x (2B),
1.99x (4B) and 1.90x (9B), so the per-token prefill cost rises about 10%, 15% and
10%. Decode falls 23.8% (2B), 32.8% (4B) and 24.9% (9B) from 2K to 8K.

### The 27B 5-trit pack is faster with the same reply

The 27B is the slowest cell. The 5-trit pack (18.75% fewer code bytes, same
weights) at K=0 moves it from **135.06 to 121.03 s** cold TTFT at 2K (**-10.4%**,
and the 3-token decode median is 13.66 to 14.95), and **327.43 to 299.60 s** and
**10.4 to 11.1 tok/s** at 4K with 32 tokens (**-8.5% / +6.7%**). Both prompts
return the same reply hash
as the 4-trit pack, so this is a speed choice, not a different answer on these
two prompts. Pack `~/.kindi/packs/bonsai-2.5-27b-trit5`; engine evidence
[`../2026-12-11-i7-8086k-arc-a770-27b-5trit/`](../2026-12-11-i7-8086k-arc-a770-27b-5trit/README.md).

## The K sweep that changed the rule

The 2B (8 heads) takes **K=8**. One run per K at each size, id 128 every time:

| size | K=4 prefill s | K=8 prefill s |
|---|---:|---:|
| 2K | 18.67 | **17.21** |
| 4K | 37.11 | **32.66** |
| 8K | 92.91 | **74.80** |

K=8 is 1.08x/1.14x/1.24x faster, so `_attn_split_auto` returns 8 for 8 heads. The
16-head 4B did not gain at 8K (K=4 140.01 s, K=8 140.50 s), so 16 heads keep K=4. The six engine runs are tracked as `2b-prefill-<size>-k<4|8>.json`
(`tools/arc_regression.py --check 2b --ctx 12288 --fill-to <2304|4096|8192> --n-new 1
--expected-ids 128 --attn-split <4|8>`).

For the 16-head packs: same 4,095-token prefix, ctx 8,192, 3 greedy ids from the
split-0 CPU golden, one run each. All rows return the same ids.

| split K | 4B prefill s | 4B tok/s | 9B prefill s | 9B tok/s |
|---:|---:|---:|---:|---:|
| 0 | 93.54 | 43.8 | 127.33 | 32.2 |
| 2 | 69.89 | 58.6 | 104.20 | 39.3 |
| 3 | 62.26 | 65.8 | 96.37 | 42.5 |
| **4** | **58.08** | **70.5** | **92.10** | **44.5** |
| 8 | 58.46 | 70.0 | 92.34 | 44.3 |

K=4 beats the old K=2 by **1.20x** on the 4B and **1.13x** on the 9B, and split 0
by **1.61x** and **1.38x**. K=8 is within run drift of K=4, so the gain stops at
4. `kindi/intel_step.py::_attn_split_auto` now returns 4 for 16 heads; 8 heads took 4 before the K=8 sweep and the 24-head 27B stays at 0. Tests pin the
new values.

## Files

- `<model>-<2k|4k>.json`: the current matrix cells, with the engine split fields.
- `2b-2k-server-k4.json`, `2b-4k-server-k4.json`: the earlier 2B K=4 server cells.
- `2b-8k.json`: the 2B 8K cell; `run-2b-k8.log` is its start/exit log.
- `2b-prefill-<size>-k<4|8>.json`: the six engine prefill runs behind the 2B sweep.
- `<model>-<2k|4k>-run1.json`: the first run of each cell (repeatability).
- `4b-8k.json`, `9b-8k.json`: the 8K cells; `run-8k.log` is their start/exit log.
- `27b-5trit-<2k|4k>.json`: the 5-trit 27B cells.
- `run-5trit.log`: start and exit time of the two 5-trit cells.
- `<model>-4k-k<3|4|8>.json`: the sweep rows that are not on the A/B page; the
  K=0 and K=2 rows are the `*-split0.json`/`*-auto.json` files on the
  [`4K A/B page`](../2026-12-11-i7-8086k-arc-a770-4b-9b-4k-attn-split/README.md).
- `run.log`: start and exit time of each cell.
- `run.sh`: regenerates the three prompts and runs the 13 cells into `$KINDI_BENCH`.

## Limits

- One A770, one Windows host, three sequential requests per cell. No concurrent
  load, no 16K row and no 27B 8K row, no repeated-process claim.
- Decode is the server's `timing.gen_tok_s` with the prompt already read; TTFT
  covers the whole prompt plus the first token. Timings are diagnostic, not a
  support claim.
- The 27B keeps K=0: K=2 did not finish a 4K prefill in 10 minutes. Its 4K cold
  TTFT of 327 s is that per-token path, not a regression.
- The 5-trit row is a quality/speed trade. It matches the 4-trit reply on these
  two prompts, not on a quality suite. Those two cells are one run each, and the
  27B 2K decode median covers 3 tokens.
- The 8K rows cover the 2B, 4B and 9B; the 27B was not run at 8K. Its 4K row is
  already 327 s.
- The prompts are fixed text files, not sampled text: 2K is 11,000 chars (sha256
  `0156ccb0...e14485e`), 4K is 22,000 (`ffb2c004...c76f1a7`), 8K is 38,000
  (`02156386...ad4239`); every cell records the hash in
  `request.messages[0].content`. The tokenizer reports 2,295, 4,580 and 7,902
  tokens.
