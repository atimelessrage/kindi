# Dory 1.0 — headless reference capture for the D1 gate (k=1)

Status: **reference evidence, not Kindi support.** D1 is still in progress; this page fixes the reference
output the token-exact comparison is made against, so the gate stops depending on a console transcript.

## What was run

The pinned reference is llama.cpp **PR 30306** (`refs/pull/30306/head`, tip `8481bd0fd`, build string
`b12641-8481bd0fd`) built CPU-only with LLVM 23.1.6 + MSVC 14.51 + Ninja + CMake 4.4
(`-DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_SYCL=OFF -DLLAMA_CURL=OFF`). No Arc backend was built, so this
is a CPU reference.

```
llama-cli -m <MODELS>/dory-q5_k_m.gguf \
  -p "The capital of France is" \
  -n 8 -c 512 -t 12 \
  --temp 0 --seed 0 --no-warmup --verbose-prompt \
  --show-timings --no-display-prompt --single-turn < /dev/null
```

Artifact: the released `dory-q5_k_m.gguf`, **3,673,288,864 bytes**, sha256
`96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0`, `ftype: Q5_K - Medium`.

Why each flag: `-c 512` because the file's own default context is 262,144 tokens, which asks for a
25,769,803,776-byte KV buffer and fails to allocate on this host; `--temp 0 --seed 0` for a deterministic
greedy continuation; `--no-warmup` so the timings describe the real pass; `--single-turn` plus a closed
stdin because this build has no `-no-cnv` — the binary still prints its chat banner, but it runs exactly
one turn and exits 0 instead of waiting for input.

## What the capture records

Raw log (verbatim, one sanitised line: the model path reads `<MODELS>/dory-q5_k_m.gguf`): 
[`llama-cli-headless-k1-q5km.txt`](llama-cli-headless-k1-q5km.txt).

| field | value |
|---|---|
| prompt | `The capital of France is` |
| prompt token ids (`llama-tokenize`) | `[1784, 8961, 1307, 5498, 1395]` |
| generated text (8 tokens) | `[Start thinking]` then `The user is asking a simple factual question` |
| timings, as the binary printed them | **13.1 t/s prompt, 3.7 t/s generation** (12 threads, CPU) |
| exit | 0 |

The prompt ids are authoritative: they are what `llama-tokenize` produces from the same text with the same
vocabulary, and they are the inputs the Python reference (`tools/dory_reference.py`) must decode from.

## The one thing this capture cannot give

`llama-cli` prints the completion as **text**, not as sampled token ids, and this build has no
`--logits-file`. Re-tokenising the visible text is *not* the sampled sequence: `llama-tokenize` splits
`[Start thinking]\n\nThe user is asking a simple factual question` into 12 tokens
(`[1091, 8431, 11483, 3563, 1784, 3330, 1395, 16798, 1261, 6165, 121606, 4098]`), which is more than the
8 the model generated — the segmentation differs from the sampling path. So:

- the gate compares **the visible continuation** (byte text) at k=1, and
- a per-step token comparison needs either a build that dumps logits/ids, or a detokeniser for the GGUF
  vocabulary on the Kindi side. The Kindi reference already produces ids; only the id → text direction is
  missing.

## Determinism notes

- Greedy (`--temp 0`, `--seed 0`), one prompt, one run; CPU path, 12 threads.
- The counts drift with the machine (the same build measured 12.1 t/s prompt on an earlier run), so the
  **text and the prompt ids are the reference**; the two timings are context, not a threshold.
- The KV cache was not persisted between runs (`--prompt-cache` unused): a rerun with a warm cache would
  report different prompt throughput.

D1's gate in [`../../DORY.md`](../../DORY.md) stays open until the Kindi reference reproduces this
continuation at k=1 (4/4 prompts, 1K–2K context).

## Python reference against this capture (2026-11-29)

`tools/dory_reference.py --model <MODELS>/dory-q5_k_m.gguf --ids 1784,8961,1307,5498,1395 --n-new 1`
streams the weights one physical block at a time (peak RSS **4,543 MiB** on a host with 16.7 GiB free)
and is deterministic across two runs:

| field | value |
|---|---|
| first greedy token | **1395** (`" is"`), top-5 `[1395, 1278, 5498, 8689, 1317]` |
| capture's first generated token | **1091**, the opening-bracket token; rank 2,338 here, logit 1.97 against a top of 14.57 |
| timing | 192 block loads; forward 179.6 s and 189.5 s; load 8.7-9.1 s |

Mismatch, so the k=1 gate is **not** met. See [DORY.md](../../DORY.md) for the open points this narrows.

## Correction and settings (2026-11-29)

`[Start thinking]` is printed by llama-cli itself (`tools/cli/cli-ui.h`), not emitted by the model, so the
earlier reading that the binary's first token was `[` (1091) was a UI marker mistaken for a token. NVIDIA
publishes one sampler for both modes (temperature 1.0, top_p 0.95, top_k 0, min_p 0, repeat_penalty 1) and
recommends two loops over the file's four; thinking and fast differ only in the template's generation prompt.

| run | settings | first token |
|---|---|---|
| binary, raw capture prompt | file loops 4, temp 0 | `The` (1784) |
| Python reference, raw capture prompt | loops 4, greedy | 1395 (` is`) - mismatch |
| binary, rendered thinking prompt | loops 2, temp 0 | `The` (1784) |
| Python reference, same 20 ids | loops 2, greedy | 1073 (`I`) - mismatch |
