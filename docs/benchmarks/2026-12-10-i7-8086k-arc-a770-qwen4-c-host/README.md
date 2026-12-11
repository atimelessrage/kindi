# Qwen4-35B-A3B on the Arc A770 with the C host: 4.93 tok/s decode

**Result (2026-12-10):** the Qwen4 host path (PLE n-gram embeddings, dense products, mixers, Gated DeltaNet,
Qwen Sparse Attention, the router and the shared expert) runs in C (`fnmodel.c`, FM_Q4). Its first measured
decode was **2.492 tok/s** on the Intel Arc A770, **2.1x** the Torch-host native reference on the same machine
(1.209 tok/s). The routed experts stay on the card; the host loads 2.5 GB, not the file's 17.00 GiB of
experts.

**Later the same day** the expert bridge reads once per phase and the output head runs on the card: the same
prompt measures **4.925 tok/s** (`--batch on --head on`) and **4.291 tok/s** with the engine's own head.
The old per-matrix read was 2.359 tok/s, so the expert batching alone is **+81.9%**.  Both A/Bs return the
same eight ids (see *The two native wins* below).  A 22-token sentence prompt also runs end to end.

**2K prompt (2026-12-11):** with the default host head, a 2,048-token prompt measures **4.93
prompt tok/s** (415.42 s) and 8 tokens at **1.06 tok/s** ([page](../2026-12-11-i7-8086k-arc-a770-qwen4-native-2k/README.md));
the 5-id head-off control is 4.291 tok/s.

Eight greedy ids: `[11751, 13, 561, 6511, 314, 17163, 369, 23327]`. The Torch reference gives
`[11751, 13, 561, 6511, 314, 9564, 369, 19241]` for the same 5-id prompt: the first **five** ids match, then the
greedy choice diverges (see *Token agreement* below). One prompt and eight tokens is a plausibility check,
not a quality gate.

## Hardware and model

| Part | Value |
|---|---|
| CPU | Intel Core i7-8086K (6 cores / 12 threads) |
| Host RAM | 32 GB |
| Card | Intel Arc A770 16 GB, driver `32.0.101.9175` |
| Runtime | Windows, Python 3.13.6, NumPy 2.5.1, clang 22 (`C:/Program Files/LLVM/bin/clang.exe`) |
| Model | `T:/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` + shard 2 |
| Host weights | 2.5 GB repacked, 40 main layers, library build + load 14.2 s |
| Expert hot set | 10.00 GiB budget; 1,528 experts / 2.53 GiB resident; 0 evictions |
| Context | 8 generated tokens from a 5-id prompt |

## Command

```bash
python tools/qwen4_arc_c_host.py \
  --model "T:/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf" \
  --ids 760,6511,314,9338,369 --n-new 8 --runs 3 --warmup 1 --json
```

The host group size is `KINDI_QWEN4_THREADS`, else the **physical** core count (6 here); `--threads N` sets it.
The routed experts are the same `ArcExperts` hot set the Torch reference uses.

## Results

`decode tok/s` counts the **seven post-first-token intervals** and excludes the prompt.

| Host threads | Prompt | Decode | tok/s decode | tok/s end-to-end | Ids |
|---|---:|---:|---:|---:|---|
| 1 | 3.673 s | 0.65-0.90 s/token | 1.334 | 0.897 | same 8 |
| **6 (default)** | **1.192 s** | **0.38-0.43 s/token** | **2.492** | **1.987** | same 8 |
| 12 | 30.538 s | 1.21-9.95 s/token | 0.263 | 0.140 | same 8 |
| Torch host (reference) | 1.764 s | 0.824 s/token | 1.209 | 1.058 | reference |

The 6-thread rows are three measured runs after one warm-up (2.513 / 2.421 / 2.492 tok/s, median **2.492**);
the 1- and 12-thread rows are one run each with the same build. The Torch row is the recorded native
reference ([`../2026-12-10-i7-8086k-arc-a770-qwen4-native/`](../2026-12-10-i7-8086k-arc-a770-qwen4-native/README.md)).

SMT hurts: 12 logical threads are **5x slower** than the 6 physical cores, because the mixers and the
DeltaNet recurrence meet at spin barriers and the paired threads wait on each other. The default is now the
physical core count.

Phase counters over the whole session (one 5-token prompt + one warm-up run + three measured runs; seconds):

| Phase | Seconds |
|---|---:|
| routed experts (Arc callback) | 16.32 |
| Gated DeltaNet | 1.46 |
| embedding + head | 0.84 |
| mixers | 0.57 |
| attention | 0.42 |
| router + shared expert | 0.17 |
| GDN recurrence | 0.13 |
| PLE n-gram embeddings | 0.04 |

The Arc expert callback is **82%** of the profiled time; the whole C host (all other rows) is 3.6 s.

## A normal 22-token prompt

"The capital of France is Paris, and the capital of Germany is Berlin, which is a city in Europe." encodes to
**22 ids** and runs through the same path (the 16+ token calls take `fncpu.c`'s fp32 GEMM): prompt **13.75 s**,
8 greedy ids `[19592, 383, 411, 1928, 11, 369, 279, 2614]`, **0.820 tok/s** decode, 0.359 tok/s end-to-end.
The first two decode steps take 2.5 s each while the expert hot set fills; the rest take 0.58-0.84 s. No
reference ids exist for this sentence, so it shows that the path runs, not that it is token-exact.

## The dense Q8_0 products on the Arc (2026-12-10, no gain)

`kindi/intel_q8k.py` (a Q8_0 GEMV kernel) and `kindi/qwen4arc_dense.py` keep the file's Q8_0 dense
matrices on the card: the 10 attention layers' `attn_q`/`attn_k`/`attn_v`/`attn_output` and all 40
layers' `ffn_gate_shexp`/`ffn_up_shexp`/`ffn_down_shexp`, **423 MB** in one `Q8KMatVec` session.
`fnmodel.c` calls them through `fm_set_dense_hook` (kind 0 Q/K/V, 1 the attention output, 2 the whole
shared FFN); RoPE, the KV cache, the head split, the QSA indexer, softmax and the output gate stay on the
host. `tools/qwen4_arc_c_host.py --dense ab` alternates the two arms in one process (one warm-up pair,
three measured pairs):

| Prompt | Arm | Decode tok/s | End-to-end tok/s | Prompt s | Ids |
|---|---|---:|---:|---:|---|
| 5 ids, 8 new | **host (default)** | **2.460** | **2.011** | 1.130 | `[11751, 13, 561, 6511, 314, 17163, 369, 23327]` |
| 5 ids, 8 new | Arc dense | 2.349 | 1.922 | 1.181 | `[11751, 13, 561, 6511, 314, 9564, 369, 19241]` (the Torch reference) |
| 25 ids, 4 new | **host (default)** | **2.443** | **0.856** | 3.455 | `[271, 57590, 11, 279]` |
| 25 ids, 4 new | Arc dense | 2.346 | 0.841 | 3.474 | same 4 |

The card is **4.5% slower** in decode (19.2 ms more per token). The page's `router+shared` profile row falls
to 0.01 s because the shared expert now runs after `prof_mark(3)` and its time lands in the `experts` row
(0.246 s more there in the same run). The cause is per-call latency, not bandwidth: on its own, one Q8_0 GEMV
(512x2048) measures **324 us**, of which **247 us** is the blocking readback, 18 us the input buffer and 59 us
the launch (the same `Q5KMatVec` path as the expert kernels). A decode token makes **120** such calls (3 Q/K/V
and 1 output per attention layer, 2 per shared expert); the hook spent 1.287 s over the 1920 calls of the four
8-token runs (0.67 ms per call, higher than the isolated figure because the 5-token prompt rows share one
call), **26.8 ms per row**. The matrix work itself is a few microseconds per call, so a driver path with
persistent mapped buffers, or a fused per-layer kernel, would be needed before the card can win.

On the eight decode tokens the device arm reproduced the Torch reference's ids exactly, while the host arm's
int8 activation quantization differs at steps 6 and 8 (see *Token agreement*); the device keeps activations
in f32, so its rounding is the closer of the two to the weights. It stays available as `--dense on`; the
default is the host path. The two arms agree to rounding: the five-id prompt's logits differ by at most 0.31
and rank the same token first (`tests/test_qwen4arc_dense.py` runs that check against the real file).

## The token step loop in C (2026-12-10, no material gain)

`Model.generate` used to run the decode loop in Python: one `fm_forward` ctypes call per token, one
`np.argmax` over the 248,320 logits, and a 1 MB logits copy into a fresh NumPy array. `fm_generate` in
`fnmodel.c` now runs the prompt forward, the greedy argmax and every later step in C (first maximum, as
`np.argmax`) and writes the per-step times; `Model.generate` is one Python call per request and the
arithmetic per step is the same `fm_forward`. `--loop ab` alternates the two in one process (5 pairs after
one warm-up, dense off):

| Step loop | Decode tok/s | End-to-end tok/s | Prompt s | Five runs | Ids |
|---|---:|---:|---:|---|---|
| **C (`fm_generate`, default)** | **2.459** | **2.010** | 1.123 | 2.390 / 2.459 / 2.487 / 2.468 / 2.426 | same 8 |
| Python (`forward` + argmax) | 2.445 | 1.996 | 1.148 | 2.364 / 2.427 / 2.470 / 2.459 / 2.445 | same 8 |

The median moves **+0.6%**, and 4 of the 5 paired runs favour the C loop (+0.026 / +0.032 / +0.017 / +0.009 /
-0.019 tok/s), but the run-to-run spread is wider: this is not a speed claim. The reason is the size of the
removed work, measured on this host: `np.argmax` over 248,320 float32 is **29.3 us** and the 1 MB copy is
**33.2 us**, so the loop removes about **0.06 ms of 400 ms per token (0.015%)**. The step loop was never the
bottleneck. `times` now reports the C forward time per step; the Python loop also counted its argmax (29 us,
0.007%), so the two spans differ by that much.

Where the per-token time actually goes ([`step-split.log`](step-split.log): same process, hot set warmed, 8
tokens, wrappers around `Q5KMatVec.matmul`/`add`): the expert hook is 3.602 s of the run, 2.763 s in 9,756
device GEMVs at **283 us** each, 0.515 s in 648 expert uploads at **795 us** each, and **0.323 s (40.4 ms per
token, 8.5% of that run's 475.6 ms token) of pure Python** inside `ArcExperts.forward` (33 us per matvec: the
per-expert loop, the SiLU product and the weighted sum; the wrappers add ~1-2 us per call). That Python loop is
the remaining per-step Python cost, and it is where a native C expert path would pay.

## MTP speculative decode (2026-12-10, faster only above ~50% draft acceptance)

`blk.40` is the release's MTP head. The C host path now loads the converted head file
(`MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf`, `KINDI_MTP_FILE`) as layer 40: its decoder layer (Q4_K; its own 256
experts run on the host), `nextn.enorm`/`hnorm`, the two column halves of `nextn.eh_proj`
(`[embedding | hidden]`; the head's two input matrices, kept as BF16) and `nextn.hc_head_{down,up,norm}`
(the output mixer). The draft head is the draft vocabulary's 40,960 rows of the model's own
`output.weight` (`kindi/qwen4exp-draft-vocab.json`, as the card engine). `fnmodel.c` gains one rule
(`MAIN_L`): the expert and dense hooks (the Arc cards) own layers 0 .. 39 only; layer 40 uses the
engine's own products, as the Linux engine does.

`Model.generate_spec(ids, n, k)` drafts k tokens with the head, checks k + 1 tokens in one forward
(`FM_ALL_LOGITS`) and keeps the accepted prefix (`fm_rollback`; the checkpoints cover 4 rows). Each pass
drafts only what the reply still needs, so no token is committed past `n`. The tokens must equal the
plain greedy ones: the main model's argmax decides every token, the head only proposes. `--spec ab`
alternates the two loops in one process (one warm-up run, then three measured runs, or two for the long
prompt):

| Case | k | Plain tok/s | Spec tok/s | Change | Accepted per pass | Check cost | Break-even | Ids |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 5 ids, 8 new | 1 | 2.469 | 2.873 | +16.4% | 0.75 (3/4 drafts) | 1.5 steps | 0.47 | same 8 |
| 5 ids, 8 new | 2 | 2.478 | **3.166** | **+27.7%** | 1.33 (4/5 drafts) | 1.8 steps | 0.82 | same 8 |
| 5 ids, 8 new | 3 | 2.462 | 2.884 | +17.1% | 1.33 (4/7 drafts) | 2.0 steps | 1.00 | same 8 |
| 25 ids, 16 new | 2 | 2.366 | 2.080 | -12.1% | 0.67 (6/16 drafts) | 1.9 steps | 0.88 | same 16 |

The check pass costs more than one token because the expert hook reads the union of the window's experts
(8 for one row, up to 24 for three): 0.74-0.81 s against 0.40-0.42 s for one token. A pass pays when
the mean accepted drafts exceed the break-even column, so a k = 2 pass needs about 0.8-0.9 of them: the
short prompt accepted 1.33 and gained 27.7%, the longer one 0.67 and lost 12.1%. The head's own work is
cheap on the host: 7.9-8.7 ms per draft (1.9-2.1% of a token), and the rollback costs 1.3-3.4 ms per
pass. The pass also leaves the recurrent state and the head cache at position `pos` for the next call.
`--spec` is off by default; the gain is not a general speed claim until the acceptance is measured on
the target text.

## The two native wins (2026-12-10): 2.36 -> 4.62 tok/s

The first pass left two device-side costs.  This pass removes both; each row is a paired A/B in one process
(one warm-up run, three measured runs, the same eight ids in both arms):

| Change | Arm | Decode tok/s | End-to-end tok/s | Change |
|---|---|---:|---:|---:|
| one read per expert phase | one per matrix (old) | 2.359 | 1.938 | - |
| | **one read (default)** | **4.291** | **3.704** | **+81.9%** |
| the output head on the card | host head | 4.575 | 3.848 | - |
| | **Arc head** | **4.925** | **4.195** | **+7.7%** |

**Why the reads were the cost.**  One token runs 960 small GEMVs (8 experts x 3 matrices x 40 layers), about
2 MB of weights each.  One ``matmul`` waited for its own blocking read of 2 KiB: 273 us of a 283 us call.
The kernels now take ``xo``/``yo`` element origins, so ``matmul_batch`` packs a whole layer's inputs and
outputs into one buffer pair and reads once per phase (gate + up, then down).  The arithmetic is the same
kernel in the same order: the arms return identical values, pinned by
``tests/test_intel_q5k.py::test_device_batch_matches_matmul_for_every_call``.

**Why the head.**  ``output.weight`` is 248,320 x 2,048 (417 MB, Q6_K); the host path read it once per token
with int8 activations (24 ms of the token).  ``kindi/qwen4arc_head.py`` keeps it on the card (Q6_K GEMV,
9.1 ms per call) and the C engine calls it through ``fm_set_head_hook``; a failed call falls back to the
engine's own head, so the card cannot take the logits away (a hook that returns False recomputes the row in
the engine: `tests/test_qwen4moe_c.py::test_the_head_hook_is_used_and_a_failure_falls_back_to_the_same_logits`).
The card multiplies in f32 and the host path quantizes the activations to int8: the first row's 248,320
logits differ by at most **0.118**, and the eight ids are the same.

Control: 12 host threads is **0.188 tok/s** (the host phases thrash once the card waits dominate), so 6
threads stays.  Split at 4.62 tok/s, per 8 tokens: experts 1.29 s, gdn 0.38 s, mixers 0.15 s, attention
0.11 s, head 0.08 s.  The next target is the expert GEMV itself: one work-group per (row, token) is 131,072
groups for a 512 x 2,048 matrix, and the card is group-scheduling-bound (150-190 us per matrix; 46 GB/s on
the 417 MB head).

## Token agreement

The C host quantizes activations to int8 with one scale per 32 values, as the Linux FM_Q4 engine does; the
Torch reference multiplies fp32. That is a different arithmetic, so step 6 (id `9564` against `17163`) and
step 8 (`19241` against `23327`) differ when the top-2 logits are close. The ids are **deterministic**: 1, 6
and 12 threads give the same eight ids on every run.

## Defects fixed in this pass

The first build crashed the process (`0xc0000374`, heap corruption) on any prompt of **16 or more tokens**:
`rows_gemm` and `rows_short` freed their `_aligned_malloc` scratch with plain `free`, and so did the two
tiled-attention scratch buffers in `fnmodel.c`. All five now use `aligned_free`. The 16- and 20-token
forwards and the 22-token prompt above run after that fix.

The Linux guard was also broken by the port: the non-Windows `FM_TLS` had become self-referential, which no
POSIX compiler accepts; it is `__thread` again. `kindi/fn_cpu.py`'s Linux build is untouched otherwise.

## The thread-count defect found and fixed

`fnmodel.c`'s dynamic row blocks take row blocks from a shared counter and learn each call's base from a
thread-local offset (`dyn_base`). That needs a persistent pool. This build starts one thread group per call
(`fncpu_pool.c`), so the offsets of the new threads did not line up and some rows of a product were never
written; 1 thread was exact and 4-12 threads returned wrong tokens. With the mode off (fixed 16-row slices,
the same arithmetic) every thread count gives the same bits. `Model` now sets bit 2 of `fm_set_gemm` and also
`KINDI_FNCPU_DYN=0` at import time: the library is compiled with a static CRT, which does not see
`os.environ` changes made after the DLL is loaded.

## What this does and does not show

- **Does:** the whole Qwen4 host path runs in C on Windows without OpenMP; the Arc expert hook is called once
  per layer; 6 threads give 2.49 tok/s decode and 1.99 tok/s end-to-end; the ids are stable across thread
  counts and runs; a 22-token sentence prompt also runs.
- **Does not:** prove token equality with the Torch fp32 reference beyond five ids, a server rate, prompt
  cache, long context or quality. No Qwen4 server route exists.
- The 12-thread and 1-thread rows are single runs, not medians.

## Raw evidence

- [`result.json`](result.json): the default 6-thread run, three measured rows, phase counters and hot-set counters.
- [`run.log`](run.log): the loader and Arc log of that run.
- [`threads1.json`](threads1.json), [`threads12.json`](threads12.json): the 1- and 12-thread rows with their logs.
- [`prompt-run.json`](prompt-run.json): the 22-token sentence run and its log.
- [`dense-ab-decode.json`](dense-ab-decode.json) and [`dense-ab-decode.log`](dense-ab-decode.log): the dense on/off
  pairs for the 5-id prompt (default tool path).
- [`dense-ab.json`](dense-ab.json) and [`dense-ab.log`](dense-ab.log): the dense on/off pairs for the 25-token
  sentence prompt.
- [`loop-ab.json`](loop-ab.json) and [`loop-ab.log`](loop-ab.log): the C step loop against the Python forward
  loop, five pairs with the same 8 ids.
- [`step-split.log`](step-split.log): the per-token split (device GEMVs, expert uploads, Python remainder).
- [`spec-ab.json`](spec-ab.json) and [`spec-ab.log`](spec-ab.log): plain against MTP drafts (k = 2) on the 5-id
  prompt, three pairs with the same 8 ids.
- [`spec-ab-k1.json`](spec-ab-k1.json), [`spec-ab-k2.json`](spec-ab-k2.json), [`spec-ab-k3.json`](spec-ab-k3.json)
  and their logs: k = 1, 2 and 3 on the same prompt (`spec-ab.json` is the k = 2 run).
- [`spec-ab-long.json`](spec-ab-long.json) and [`spec-ab-long.log`](spec-ab-long.log): k = 2 on a 25-token
  sentence prompt, 16 new tokens, two pairs with the same ids in both arms.
- [`batch-ab2.json`](batch-ab2.json) and [`batch-ab2.log`](batch-ab2.log): one read per expert phase against one
  per matrix, three pairs, the same 8 ids.
- [`head-ab.json`](head-ab.json) and [`head-ab.log`](head-ab.log): the output head on the A770 against the
  host int8 head, three pairs, the same 8 ids.
- [`head-12t.json`](head-12t.json) and [`head-12t.log`](head-12t.log): the 12-thread control.
