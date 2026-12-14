# Arc A770 server: tokens per second and first-token time by model and context (2026-12-11)

This page measures the real `kindi serve` Arc path with a fixed prompt size per
case, on four packs and two or three prompt lengths. Split-K attention is now the Arc
server default: it lowers the first-token wait and the decode time on the 8- and
16-head packs, with the same 32-token reply.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 16 GiB, driver 32.0.101.9175, OpenCL C 1.2 |
| engine | `ArcEngine` resident layer loop, f16 K/V, full logits row |
| packs | `bonsai-2b`, `bonsai-4b`, `bonsai-9b`, `bonsai-2.5-27b` (all 4-trit) |
| server | `tools/arc_server_ab.py`, real loopback uvicorn, one HTTP connection |
| request | greedy (temperature 0, top_p 1, top_k 0), `max_tokens` 32 |
| runs | 2 per case: cold prompt, then the same prompt from the server cache |

## Method

* The prompt is fixed text: one English paragraph repeated to a target length.
  The tables report the tokenizer's own `usage.prompt_tokens`, not the target.
* **Cold TTFT** is the first request's `timing.ttft_s`: the whole prompt plus the
  first generated token. **Warm TTFT** is the second request on the same prompt
  (prompt cache hit).
* **Decode tok/s** is the server's `timing.gen_tok_s`, the median of the two runs.
  Both per-run values are in the linked JSON.
* The context is the prompt plus spare room: `ctx` is 4,096 for the ~2.3K prompts
  and 8,192 for the ~4.6K and ~6.2K prompts.
* The server keeps `ArcEngine.batch_max = 1`, so it feeds a prompt one token at a
  time through the decode step. The split kernel therefore covers the prompt and
  the reply; that is why TTFT changes too.
* When this run was made, `auto` gave K=4 to the 2B (8 heads), K=2 to the 4B/9B
  (16 heads) and K=0 to the 27B (24 heads); the default is `auto` and
  `KINDI_INTEL_ATTN_SPLIT=0` turns it off. **Now K=4 on the 16-head packs:** a 4K
  sweep after this run made K=4 the rule, so the 4B/9B rows here are the K=2
  history (their JSONs predate the `engine.attn_split` field). The K=4 rows are in
  [`../2026-12-11-i7-8086k-arc-a770-speed-matrix/`](../2026-12-11-i7-8086k-arc-a770-speed-matrix/README.md).

## Result

| model | prompt tok | split | cold TTFT s | warm TTFT s | decode tok/s |
|---|---:|---|---:|---:|---:|
| Bonsai 2 2B | 2,295 | 0 | 27.66 | 0.200 | 56.7 |
| Bonsai 2 2B | 2,295 | auto K=4 | **19.10** | 0.145 | **94.1** |
| Bonsai 2 2B | 4,580 | 0 | 77.12 | 0.283 | 36.7 |
| Bonsai 2 2B | 4,580 | auto K=4 | **43.64** | 0.193 | **76.7** |
| Bonsai 2 2B | 6,241 | auto K=4 | **76.85** | 0.200 | **67.8** |
| Bonsai 2 4B | 2,295 | 0 | 41.39 | 0.336 | 39.8 |
| Bonsai 2 4B | 2,295 | auto K=2 (then) | **34.23** | 0.335 | **52.6** |
| Bonsai 2 4B | 4,580 | auto K=2 (then) | **83.27** | 0.376 | **39.2** |
| Bonsai 2 9B | 2,295 | 0 | 60.41 | 0.409 | 29.5 |
| Bonsai 2 9B | 2,295 | auto K=2 (then) | **53.24** | 0.375 | **36.3** |
| Bonsai 2 9B | 4,580 | auto K=2 (then) | **121.00** | 0.435 | **29.6** |
| Bonsai 2.5 27B | 2,295 | auto K=0 | **135.28** | 1.025 | **13.0** |
| Bonsai 2.5 27B | 4,580 | auto K=0 | **327.71** | 1.312 | **10.4** |

Bold rows are the measured faster arm or the only arm. Gains over split 0: 2B
**1.45x** TTFT and **1.66x** decode at 2.3K, **1.77x** and **2.09x** at 4.6K; 4B
**1.21x** and **1.32x**; 9B **1.13x** and **1.23x**. Warm TTFT runs from 0.145 s
(2B, 2.3K) to 1.312 s (27B, 4.6K). The 32-token reply hash is identical in every
split pair (`content_sha256` in each JSON).

## 27B auto check (clean GPU)

`auto` resolves to **K=0** for the 24-head 27B, so the split kernel never runs.
Two bounded runs on an idle card (`27b-auto-check.log`, `check-27b-auto.py`):

| case | tokens | prefill s | first step s | K | split calls | id |
|---|---:|---:|---:|---:|---:|---:|
| env `auto` | 512 | 24.53 | 0.053 | 0 | 0 | 128 |
| engine default (no env) | 64 | 2.92 | 0.048 | 0 | 0 | 128 |

Both runs finished, and the 512-token case is the size that once produced no
report. The card was idle: no other Python process ran during the check, and the
pack loaded in 6.5 s. `check-27b-auto.py` asserts K=0, zero split calls and id
128, and exits non-zero on a miss, so the gate cannot pass silently. Auto stays
enabled for the 27B: `_attn_split_auto(24)` is 0, so it costs nothing and leaves
the existing kernel in place.

## What changed

* `kindi/intel_engine.py`: the server engine turns on `auto` split-K for a
  resident, unfused step when `KINDI_INTEL_ATTN_SPLIT` is unset; an explicit value
  (including 0) wins, and a 24-head pack stays at K=0. `feed_batch` also accepts a
  split step now: the token-axis prefill never launches the split kernel and syncs
  the host state before and after the chunk.
* `tools/arc_server_ab.py`: new `--prompt-file` for long-context cases (the report
  keeps the file name, character count and SHA-256, not 22 KB of text), and the
  loopback read timeout is 1800 s so a 27B 4.6K prompt can finish.
* Correctness gate with the new default, ctx 2048, token-exact against the CPU
  oracle (`2b-server-tests-default.log`, `4b-server-tests-default.log`,
  `9b-server-tests-default.log`): `tests/test_intel_server.py` is **6 passed /
  1 skipped** on each pack, in **32.35 s / 65.85 s / 138.19 s**. The same file at
  split 0 took 114.97 s on the 4B and 208.23 s on the 9B, so the whole server
  contract runs **1.75x / 1.51x** faster with split on. The skipped test is the
  5-trit-only prefill case.

## Limits

* One prompt text and one seed per length, two requests per case. The numbers are
  the server's own `timing` fields, not an external clock.
* 4B/9B are measured at 2,295 and 4,580 prompt tokens only. Their 32-token reply
  is identical to the split-0 arm, and their server gate is token-exact at ctx
  2048; no other length is checked.
* The 27B has no split-K result: auto gives K=0 (24 heads already fill the device)
  and an explicit K=2 did not finish earlier.
* **The chunked token-axis prefill (`KINDI_INTEL_PREFILL=1`) is 10x slower on the
  27B and fails at 4K.** Same 552-token prompt and pack at ctx 4,096: the token arm
  prefills in **24.50 s**, the chunk arm in **244.98 s** (10.0x slower), and both
  return the same 4-token reply (`content_sha256 1e5d2360...`, so the ids match).
  Files `27b-512-prefill-token.json` and `27b-512-prefill-chunked.json` (the prompt
  is the first 2,600 characters of `prompt-4k.txt`, SHA-256 `85e71ac3...`). At
  4,580 tokens and ctx 8,192 the chunk arm returned **no first token within
  1,800 s**: the loopback read timed out and the server did not stop, so the run
  was killed (`27b-4k-prefill-chunked.log`). The token arm on that prompt is
  **299.60 s** (`../2026-12-11-i7-8086k-arc-a770-speed-matrix/27b-5trit-4k.json`).
  The earlier 4B retry at 4,580 tokens stopped after 6 min 9 s with no result
  against 68.42 s per token (`4b-4k-prefill-chunked.log`). The server keeps
  `batch_max=1`; no chunked speedup is claimed.
* This is a speed page, not a support claim. `kindi verify`, the installer path and
  the 8K/24K stability gate stay open.
