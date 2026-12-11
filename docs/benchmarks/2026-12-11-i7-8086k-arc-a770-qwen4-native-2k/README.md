# Native Qwen4-35B-A3B with a 2,048-token prompt on the Arc A770: 4.93 prompt tok/s, 1.06 decode tok/s

**Result (2026-12-11):** the native Kindi Qwen4 path (routed experts on the A770; dense,
attention and the int8 output head on the host) reads a **2,048-token prompt in 415.42 s
(4.93 prompt tok/s)** and then decodes 8 greedy tokens at **1.06 tok/s** (7 intervals,
0.431-3.034 s/token; median interval 0.6043 s = 1.65 tok/s).
End to end the run is 422.03 s, or **0.019 tok/s** for 8 tokens after a 2K prompt.

The reply is ` The capital of France is Paris.` (ids `[561, 6511, 314, 9338, 369, 11751, 13, 271]`).
This is one prompt and one run, a rate check, not a quality gate.

The 2K prompt is much slower than the 5-id prompt: the same head-off configuration measured
**4.291 tok/s** in the 2026-12-10 batch A/B (the head A/B's host arm is 4.575; the card head is
4.925).  The run's own counters name the cause: the 10 GiB expert hot set records **46,476
misses and 40,483 evictions**, and the experts take **385.66 s of the 422.03 s run** (91.4%; the
profile is cumulative for the run).  The 2K prompt touches too many of the file's 17.00 GiB of routed
experts for the 10 GiB hot set, so expert traffic, not attention (8.92 s) or GDN (14.65 s),
sets the rate.

## Hardware and model

| Part | Value |
|---|---|
| CPU / RAM | Intel Core i7-8086K (6 cores / 12 threads) / 32 GB |
| Card | Intel Arc A770 16 GB, driver `32.0.101.9175` |
| Runtime | Windows 10 build 19045, CPython 3.13.6, clang 22 |
| Model | `T:/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` + shard 2 |
| Host weights | 2.5 GB repacked, 40 main layers, load + build 30.827 s |
| Expert hot set | 10.00 GiB budget; 5,993 experts / 10.00 GiB resident; 46,476 misses |
| Context | 2,048-token prompt + 8 generated tokens (ctx 2,064) |
| Threads | 6 host threads (physical cores) |

## Prompt

[`prompt-2k.py`](prompt-2k.py) takes the first context tokens from `docs/BENCHMARKS.md` and ends
with `User: What is the capital of France?\nAssistant:`.  It encodes the context and the
question separately with the model's tokenizer and asserts exactly **2,048** ids
([`prompt-2k.json`](prompt-2k.json), tail text and the context file's SHA-256 in the file).  The
command passes those ids directly, so tokenization is outside the measured run.

## Command

```bash
IDS=$(cat docs/benchmarks/2026-12-11-i7-8086k-arc-a770-qwen4-native-2k/prompt-2k.ids)
python tools/qwen4_arc_c_host.py \
  --model "T:/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf" \
  --device Arc --hot-gb 10 --ids "$IDS" --n-new 8 --runs 1 --warmup 0 --json
```

One fresh process, one measured run, no separate warm-up: the 2K prompt loads the hot set before
decode starts.

## Results

| Measure | Value |
|---|---:|
| Prompt tokens | **2,048** |
| Prompt time | **415.42 s** |
| Prompt rate | **4.93 tok/s** |
| Decode (7 intervals) | **1.06 tok/s** |
| Per-token intervals | 0.748 / 0.708 / 0.431 / 0.604 / 0.547 / 0.529 / **3.034** s |
| Median interval | 0.6043 s (**1.65 tok/s**) |
| End-to-end (prompt + 8 tokens) | 0.019 tok/s (422.03 s) |
| Reply | ` The capital of France is Paris.` |

The last interval (3.034 s) is 5x the median; it is kept in the mean rather than dropped, so the
headline decode rate is the conservative one.  The 5-id, 8-token head-off row in the 2026-12-10
C host page is 4.291 tok/s, so the 2K context costs **75%** of the decode rate on this path.
This run leaves `--head` at its default (off, the engine's host int8 head), like that control.

## Where the run time goes

`prof` is cumulative for the 422.03 s run; the expert rows are the routed-expert bridge.

| Phase | Seconds |
|---|---:|
| experts (A770) | **385.66** |
| GDN | 14.65 |
| attention | 8.92 |
| mixers | 6.99 |
| GDN recurrence | 3.06 |
| router + shared expert | 1.60 |
| PLE | 0.84 |
| embed + head | 0.23 |

| Hot-set counter | Value |
|---|---:|
| experts resident | 5,993 |
| bytes resident | 10,736,238,592 (10.00 GiB) |
| hits / misses | 6,865 / **46,476** |
| evictions | **40,483** |
| uploads | 139,428 |

## What this shows and does not show

- **Shows:** one fresh native Kindi Qwen4 run on the A770 read 2,048 prompt tokens at 4.93 tok/s
  and decoded 8 tokens at 1.06 tok/s, with the expert counters and phase profile that explain
  the slow pass; the greedy reply is correct.
- **Does not show:** a warm second run, a stable multi-run median, a server or batched-prefill
  rate, a 4K/8K context, a quality score, or a claim about llama.cpp (the external Vulkan path is
  not measured here).  One prompt, one run, one host and driver.
- The native path is a reference, not a serving engine: it has no Qwen4 server, prompt cache or
  batched prefill.

## Raw evidence

- [`prompt-2k.py`](prompt-2k.py), [`prompt-2k.json`](prompt-2k.json),
  [`prompt-2k.ids`](prompt-2k.ids), [`prompt-2k.txt`](prompt-2k.txt): the exact prompt and its
  construction.
- [`native-2k.json`](native-2k.json): the raw tool result (prompt ids, intervals, tokens, hot set,
  profile).
- [`native-2k.txt`](native-2k.txt): load and hot-set lines from the run.
- [`summarize.py`](summarize.py), [`summary.json`](summary.json): the derived prompt/decode rates.
