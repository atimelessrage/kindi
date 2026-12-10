# Qwen4-35B-A3B IQ1_S on one Arc A770: 50.34 tok/s generation benchmark

**Result (2026-12-09):** the Unsloth `Qwen4-35B-A3B-UD-IQ1_S` first shard, with all 40 trunk
layers' experts on one Intel Arc A770, measures **50.34 ± 0.12 tok/s** for a 64-token
`llama-bench` generation. A repeat with lazy loading off measures **50.35 ± 0.21 tok/s**.
This crosses the 50 tok/s target for the benchmarked 64-token generation.

The warm served path is slightly below 50: three 128-token `/v1/completions` requests measure
**49.57, 49.66 and 49.71 tok/s** (best **49.71**), and a 256-token request measures
**49.61 tok/s**. The model uses 1.5625 bits per weight; this is a speed/quality trade, not a
quality claim.

The same placement with the larger `UD-IQ2_XXS` file (2.0625 bpw) measures **46.20 ± 0.06
tok/s**. IQ1_S is the first quant in this set that crosses 50.

**At 2,048-token context (2026-12-10)** generation measures **51.16 ± 0.15 tok/s with a q8_0 K/V
cache and 51.43 ± 0.12 with q4_0** (`llama-bench -p 2048 -n 128`), against 49.16 ± 0.11 with the
f16 default; see *2k context* below.

This is the **external llama.cpp b13065 Vulkan path**, not Kindi's native Arc engine. No
`kindi serve`, pack, catalog entry or support claim is added.

## Hardware and model

| Part | Value |
|---|---|
| CPU | Intel Core i7-8086K (6 cores / 12 threads) |
| Card | Intel Arc A770 16 GB, driver 101.9175, `Vulkan0` |
| Runtime | llama.cpp b13065, commit `5bc3f57a4`, official Windows x64 Vulkan build |
| Main shard | `Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf`, 9,752,076,384 bytes (9.08 GiB) |
| Expert table | `...-00002-of-00002.gguf`, 11,520,258,240 bytes (10.73 GiB); the PLE table |
| Quant | UD-IQ1_S, 1.5625 bpw, 56.38 B parameters, 19.80 GiB total |
| Server context | 2,048 tokens, one slot |

Paths are sanitized: `<models>` is the model root on the benchmark host (the drive was redacted)
and `~/.kindi` is the pack root. The first shard's SHA-256 is
`4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee`, which matches the
Hugging Face LFS hash. The second shard is the same `per_layer_token_embd` table used by the
IQ2_XXS and IQ4_NL files; its SHA-256 is
`419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`.

## Placement

The PLE table is too large to share the 16 GB card with the main shard, so it stays in host
memory. Every trunk expert layer stays on the card:

```text
-dev Vulkan0 -ngl 99 -ncmoe 0
-ot per_layer_token_embd=CPU
-lm mmap -lzm on -fa on -t 1 --poll 75
```

`-ncmoe 0` is the change from the previous IQ4_NL placement, which kept 12 expert layers on
the CPU. IQ1_S is small enough that all 40 layers fit. One CPU thread and `--poll 75` were the
best of the measured thread and poll sweeps.

## Results

| Measurement | Tokens/s | Notes |
|---|---:|---|
| Generation, 64 tokens | **50.34 ± 0.12** | `llama-bench`, `-p 0 -n 64 -r 3 -t 1 --poll 75`, lazy mode on |
| Generation, 64 tokens, lazy mode off | **50.35 ± 0.21** | same command, `-lzm off` |
| Generation, 64 tokens, IQ2_XXS control | 46.20 ± 0.06 | default 6 threads, no `--poll 75`; 2.0625 bpw file |
| Warm 128-token completion | **49.57 / 49.66 / 49.71** | `/v1/completions`, 2K context, q4_0 K/V |
| Warm 256-token completion | 49.61 | same server, q4_0 K/V |
| IQ1_S Paris answer | 48.44 | chat request, 24 completion tokens; content below |

The `llama-bench` rows use the tool's default f16 K/V cache; the served rows above use q4_0 K/V.
They are not the same cache configuration, so compare the 64-token benchmark with itself, not with
the served rate.

The IQ2_XXS control was also swept: 1 CPU thread gave 47.50 tok/s against 46.20 at the default
6 threads, and `--poll 75` gave 47.60. It still did not reach 50.

The 1-bit file is the difference that crosses the line. The saved bytes are the reason: the
main shard falls from 11.88 GB (IQ2_XXS) to 9.75 GB (IQ1_S), and no expert layer needs the
CPU.

### 2k context (2026-12-10)

The rows above start from an empty cache.  This run starts from a **2,048-token prompt**
(`-p 2048 -n 128`, three repetitions, same placement) and measures generation at that context:

| K/V cache | Generation, 128 tokens | Prefill at 2,048 |
|---|---:|---:|
| f16 (the tool default) | 49.16 ± 0.11 tok/s | 194.33 ± 2.57 tok/s |
| `q8_0` | **51.16 ± 0.15 tok/s** | 197.38 ± 2.46 tok/s |
| `q4_0` | **51.43 ± 0.12 tok/s** | 185.13 ± 2.29 tok/s |

The table and [`results-2k.json`](results-2k.json) are re-derived from the three tracked logs and
[`served-2k.json`](served-2k.json) by `tools/qwen4_iq1_bench.py --check`; a drifted cell fails
that command.  The K/V type is the measured difference here: q8_0 holds half the f16 bytes and q4_0 a quarter,
and both cross 50 where f16 does not.  This run does not split the gain between cache traffic and
kernel time.  The same placement serves a 1,895-token prompt through `/v1/completions`
(128 tokens, q8_0 K/V) at **48.41 tok/s** with an 8.68 s prefill (218 tok/s), about 6% below the
raw benchmark, so the HTTP path does not cross 50 at 2k.  The reply is correct: ` Paris.` followed
by a coherent continuation of the prompt.

## Correctness spot check

The IQ1_S chat request returned:

```json
"The capital of France is Paris."
```

A raw 256-token completion starts with coherent text:

```text
" a story of the city's evolution from a small island in the middle of the Seine River to a
bustling metropolis. The city's origins can be traced back to the 3rd century BC when the
Parisii tribe settl"
```

This is one prompt and one continuation, not a quality gate. UD-IQ1_S is an aggressive
1.5625-bpw quant; expect lower quality than IQ2_XXS or IQ4_NL. The chat reply also spends
tokens in `reasoning_content` before the short answer.

## Commands

Set `LLAMA_DIR` to the extracted `llama-b13065` directory and `MODEL` to the first IQ1_S shard.

```bash
"$LLAMA_DIR/llama-bench.exe" -m "$MODEL" \
  -dev Vulkan0 -ngl 99 -ncmoe 0 \
  -ot "per_layer_token_embd=CPU" \
  -lm mmap -lzm on -fa on \
  -p 0 -n 64 -r 3 -t 1 --poll 75
```

The served rows used:

```bash
"$LLAMA_DIR/llama-server.exe" -m "$MODEL" \
  -dev Vulkan0 -ngl 99 -ncmoe 0 \
  -ot "per_layer_token_embd=CPU" \
  -lm mmap -lzm on -fa on -t 1 --poll 75 \
  -ctk q4_0 -ctv q4_0 \
  -c 2048 -np 1 --host 127.0.0.1 --port 8097 --no-webui
```

The 128-token request body is in [`request-128.json`](request-128.json). Send it with:

```bash
curl -sS http://127.0.0.1:8097/v1/completions \
  -H 'Content-Type: application/json' --data @request-128.json
```

The MTP path was also tested and rejected: the 1.58 GB `mtp-Qwen4-35B-A3B-Q4_K` draft head
with `--spec-type draft-mtp` gave **3.6-4.4 tok/s** on the IQ4_NL model, both with the draft on
the card and on the CPU. Its draft work cost more than the accepted tokens saved. That check is
from the earlier IQ4_NL session; no raw MTP log is stored in this directory and it is not part of
this IQ1_S claim.

## Raw evidence

- [`bench-iq1s.txt`](bench-iq1s.txt): 64-token IQ1_S run, 3 repetitions.
- [`bench-lzmoff.txt`](bench-lzmoff.txt): the same run with lazy mode off.
- [`bench-iq2xxs.txt`](bench-iq2xxs.txt): IQ2_XXS control at 46.20 tok/s.
- [`server-128-1.json`](server-128-1.json), [`server-128-2.json`](server-128-2.json),
  [`server-128-3.json`](server-128-3.json): the three warm 128-token responses.
- [`server-256.json`](server-256.json): the warm 256-token response.
- [`paris.json`](paris.json): the Paris chat response.
- [`bench-2k-f16.txt`](bench-2k-f16.txt), [`bench-2k-q8_0.txt`](bench-2k-q8_0.txt) and
  [`bench-2k-q4_0.txt`](bench-2k-q4_0.txt): the three 2,048-token runs, three repetitions each.
- [`served-2k.json`](served-2k.json): the 1,895-token `/v1/completions` response with its timings.
- [`results-2k.json`](results-2k.json): the derived 2k numbers used by the claim.
- [`results.json`](results.json): the derived numbers used by the claim.

## Limits

- **External path.** This is llama.cpp, not Kindi's native Arc engine. It adds no Kindi
  backend, pack, catalog entry, route or `kindi verify` gate.
- **Served rate is below 50.** The 64-token benchmark crosses 50, but 128- and 256-token warm
  completions are 49.6-49.7, and at 2k context the raw benchmark crosses 50 only with a quantized
  K/V cache while the HTTP path measures 48.41. Do not quote the benchmark as a long-reply serving
  rate.
- **Quality is reduced.** The file is 1.5625 bpw. Only two prompts were checked; no quality
  benchmark, token-exact gate or long-context test was run.
- **Quant-specific fit.** `-ncmoe 0` applies to this 9.75 GB shard on this 16 GB card. A
  different quant, context or driver can move the fit boundary.
- **One host, one session.** The numbers come from one A770 and one i7-8086K. The 128-token
  rows were stable, but no thermal or clock trace was recorded.
