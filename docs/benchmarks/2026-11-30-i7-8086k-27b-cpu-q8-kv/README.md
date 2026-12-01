# 27B on the CPU engine with q8_0 K/V: f16-vs-q8 tokens and cache sizes

Host: i7-8086K, Windows, Python 3.13.6, clang 18.1.8, 6 threads. Model:
`Ternary-Bonsai-2.5-27B` from `prism-ml/Ternary-Bonsai-2.5-27B-GGUF`, converted to a
6.8 GiB pack (851 tensors; the manifest's dimensions are in `sizes.json`). Date: 2026-11-30.

## What was done

```sh
KINDI_CPU_PACK=<packs>/bonsai-2b python -m pytest -q tests/test_cpu_kv.py tests/test_cpu_batch_synth.py
python run_kv.py --pack <packs>/bonsai-2.5-27b --kv f16  --out f16.json --tokens 8 --ctx 512
python run_kv.py --pack <packs>/bonsai-2.5-27b --kv q8_0 --out q8.json  --tokens 8 --ctx 512
python sizes.py --pack <packs>/bonsai-2.5-27b --out sizes.json
```

The two engine runs are separate processes, one at a time, on the same prompt and the same 8-token
greedy budget. `run_kv.py` records the prompt, the reply ids and text, the load/generate times, and
the exact K/V allocation the engine made. `sizes.py` is the allocation arithmetic
`2 * attention_layers * kv_heads * row_bytes * ctx` from the pack manifest.

## Results

| K/V | load | 8 tokens | reply ids | text | K/V at ctx 512 | per token |
|---|---:|---:|---|---|---:|---:|
| f16 | 114.61 s | 13.89 s | `[32, 69184, 640, 4528, 369, 264, 4528, 303]` | `A ternary weight is a weight in` | 33,554,432 B | 65,536 B |
| q8_0 | 60.16 s | 13.12 s | `[32, 69184, 640, 4528, 369, 264, 4528, 303]` | `A ternary weight is a weight in` | 17,825,792 B | 34,816 B |

Both runs fingerprint the ids as `4f6fe38adea4ea6c`: **8/8 greedy tokens identical**. The q8 engine
reported `ctx 512, kv q8_0`, 16 attention layers, a `(512, 4, 272)` uint8 K/V row per layer (256
int8 values + 8 fp16 scales per K/V head), and 17,825,792 bytes of K/V in total. The f16 row is
`(512, 4, 256)` uint16 and 33,554,432 bytes. The f16 run's load was first and cold; the q8 run's
load included a first-use C library build, so the two load times are observations, not a layout
comparison.

The synthetic test pack (four layers, one attention layer) also compares f16 and q8 greedily and
pins the dtype/shape and the q8 head-dim guard. The q8 batch test compares every row's full logits
with single-token decode. The opt-in real-pack test did the same on the 2B:
the prompt `The capital of France is` produced `[11751, 13, 198, 760, 6511, 314]` under both
layouts, with 1,572,864 bytes f16 against 835,584 bytes q8 at ctx 128.

## Cache sizes, 27B

The 27B has 64 layers with full attention every fourth layer: 16 attention layers, 4 K/V heads and
head dimension 256. One f16 row is 512 bytes; one q8_0 row is 272 bytes (256 int8 values + 8 fp16
scales). K and V each get one row per position and head, on every attention layer.

| context | f16 bytes | f16 MiB | q8_0 bytes | q8_0 MiB | q8_0 share |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 134,217,728 | 128 | 71,303,168 | 68 | 53.12% |
| 8,192 | 536,870,912 | 512 | 285,212,672 | 272 | 53.12% |
| 32,768 | 2,147,483,648 | 2,048 | 1,140,850,688 | 1,088 | 53.12% |
| 65,536 | 4,294,967,296 | 4,096 | 2,281,701,376 | 2,176 | 53.12% |

The engine allocates the whole context once. At 4K the same formula gives 256 MiB f16 / 136 MiB
q8_0, and at 16K 1,024 MiB / 544 MiB, matching the 27B row in `docs/CONTEXT-GROWTH.md`. These are
K/V only: the live GDN state (149.6 MiB on the 27B) is separate. The 2K/8K/32K/64K figures are
allocation arithmetic from the manifest; only the ctx-512 row was read back from a loaded engine.
The exact bytes are in `sizes.json`.

## Batched q8_0 (2026-11-30)

The T-row kernel now reads the q8_0 row layout too, so `step_batch` no longer refuses the cache.
On the same 27B pack and a fresh engine (`ctx=64`, 6 threads), eight prompt rows took **3.088 s
batched against 3.464 s one token at a time (1.12x)**, and the eight returned tokens were equal.
This is one prompt and one run, not a throughput claim; the batch path is still primarily the
chunked-prompt/verifier path, and f16 remains the recommended cache when exactness against a f16
reference matters. Reproduce with `python docs/benchmarks/2026-11-30-i7-8086k-27b-cpu-q8-kv/q8_batch.py`;
the run is in `q8-batch.txt`.

Exercising the batch path exposed a latent scratch bug: the arena was malloc'd while plain decode
uses calloc, so a short Q projection (the synthetic pack's `attn_q` has no gated half) or a GDN gate
narrower than the widest gate left uninitialized tail values, and a batch could disagree with
single-token decode from process to process. The arena now zeroes every scratch allocation at
prepare and zeroes the short Q/gate tails per batch; the synthetic q8 batch check compares all
logits, not only tokens.

## What this shows

- The CPU engine uses the same q8_0 encoding as the GPU and Arc paths (int8 values plus one fp16
  scale per 32 values) and the same 53.1% footprint; the CPU packs both in one row, while those
  paths keep separate value and scale arrays. f16 remains the default and its row layout is
  unchanged.
- On this 27B prompt the q8_0 cache is token-identical to f16 for 8 greedy tokens, and the 2B check
  is identical for 6 tokens. The single-token, per-layer and batched decode paths all read q8_0.
- The mode is refused for a head dimension that is not a multiple of 32 and for `k8v4`.

## What this does not show

- No llama.cpp reference for this 2.5 release (none exists here), so this is not an exactness
  result against another engine. q8_0 is lossy and one prompt's 8 tokens do not establish
  token identity for other prompts, longer replies or other models.
- No long-context run: the 64K row is arithmetic, not a 64K decode. No quality, KLD or
  speed claim is made; the load, generate and batch times are single runs, not a benchmark ranking.
- No saved-turn/`Turns` exercise on the 27B: the focused CPU tests round-trip a synthetic q8
  cache, but this page did not resume a 27B saved turn.
