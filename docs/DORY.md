# Dory1.0-4B: long-term looped-model support goal

Status: **D1 in progress, 2026-11-26. Kindi recognizes the file, checks its recurrence metadata and
prints the virtual layer map for any loop count (`kindi/dory.py`, `kindi loop-info --loops K`), and
`kindi convert` refuses it with that reason. There is still no Dory converter, nGPT sublayer,
looped engine, pack, catalog entry, installer offer or measured result, so this remains a goal and
an acceptance contract, not a support claim.**

The target is an OpenAI-compatible Kindi server for `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B`, with a
runtime-selectable number of recurrent loops. Dory is the first model in this project whose depth is
a *parameter of the request*, not a property of the checkpoint: the same weights run 72 physical-layer
applications at one loop and 192 at four. That, plus the normalized-GPT (nGPT) residual rule, is why
this needs its own backend rather than a catalog row.

Official sources:

- <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16>
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4>
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF>
- [Dory1.0-4B: A Looped Normalized-GPT](https://arxiv.org/abs/2611.03998) (arXiv 2611.03998)

## Model contract

Read from the released `config.json` unless marked otherwise. Anything not listed must be checked
against the reference implementation before implementation; do not infer it from a dense engine.

| item | value |
|---|---|
| parameters | **4 B** (BF16 checkpoint reported at 3,975,229,440 parameters) |
| architecture | **looped (latent-recurrent) normalized-GPT**, `model_type: dory`, `DoryForCausalLM` |
| physical layers | **72**, each a single sublayer: attention or MLP, never both |
| block partition | **16 input + 40 shared recurrent + 16 output** layers |
| loops | `n_recurrent_loops: 2` in the checkpoint; **1-4** supported by the release, base model evaluated to 8 |
| attention | **27 sliding-window + 9 full-attention** layers, a 3:1 pattern inside each eight-layer group |
| sliding window | **1,024 tokens** |
| RoPE | sliding θ = **1e4**, full θ = **1e7**, applied to all Q/K dimensions |
| heads | **16 query / 4 KV** (GQA), `head_dim: 256` |
| hidden / FFN | **2,560** / **7,168**, SwiGLU, no biases |
| vocab | **131,072**, untied embeddings and LM head |
| context | **262,144 tokens** (256K), validated by NVIDIA |
| normalization | nGPT **L2 (`justnorm`)** only; no LayerNorm or RMSNorm anywhere |
| residual | learned per-channel blend of normalized sublayer output with the normalized residual, then L2; initial effective rate 0.05 |
| license | **OpenMDW 1.1** (commercial and non-commercial use) |
| release | 2026-10-16 |
| formats | BF16 (W16A16), MXFP8 (W8A16), **NVFP4** (W4A16), **GGUF Q5_K_M** |
| GGUF reference | `dory-q5_k_m.gguf`, **3,673,288,864 bytes**, sha256 `96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0` |
| sampling | temperature 1.0, top_p 0.95, top_k 0, min_p 0, repeat penalty 1 |
| chat | `<|im_start|>`/`<|im_end|>`, ` thinking` blocks (reasoning always on), XML `<tool_call>`/`<tool_response>` |
| reference runtimes | vLLM PR 60149 and llama.cpp PR 30306 (both unreleased as of this date) |

### Execution model

`k` is the loop count. `N` is a per-token L2 normalization; `x` is the input block's output, which is
re-injected before every loop and never updated:

```
x = input_block(embed(tokens))        # 16 physical layers, one pass
s = x
for t in 1..k:
    u = N(s + x)                      # loop-boundary add + normalize
    s = N(recurrent_block(u))         # 40 physical layers, weights shared across loops
out = output_block(s)                 # 16 physical layers, one pass
logits = lm_head(out)                 # untied
```

Effective forward depth is `32 + 40k`: **72, 112, 152 and 192** physical-layer applications for
k = 1..4. Two loops are the recommended default; the second loop carries most of the accuracy gain.

Two properties matter for the engine design:

1. **Loop count is deterministic and part of the model definition.** k=1 and k=2 are different
   functions with the same weights, not an approximation of each other. Exactness is always relative
   to the reference at the *same* k.
2. **The layers are heterogeneous.** Even indices are attention (three sliding, then one full, per
   eight-layer group); odd indices are MLP. A loop over "decoder layers" that assumes attention +
   MLP as a pair does not match this stack.

### KV cache modes

- **Per-loop** (default, exact): every recurrent attention layer has one cache per loop, so KV grows
  with k. This is the reference-equivalent path.
- **Last-loop** (opt-in, lossy): one cache per recurrent attention layer, overwritten each loop. KV
  footprint becomes independent of k. NVIDIA measures a −2.12 to +0.42 point change at k=4 versus
  per-loop, with nearly unchanged output lengths. It therefore cannot be token-exact and must be a
  named, tested mode behind a flag, in the same spirit as `k8v4`.

### Reference semantics (pinned 2026-11-26)

Transcribed from the D0 reference - llama.cpp PR 30306, `src/models/dory.cpp` at `1c3cdd2`, the
revision the goldens were produced with. These were the plan's open questions 1-3; nothing below is
inferred from a dense engine, and `kindi/dory.py` mirrors the checks of `load_arch_hparams`
(`n_loops` 1-4, `block_count` = input + recurrent + output, a `layer_pattern` over `S`, `*` and `-`,
a RoPE profile of 1 or 2, `per_loop` or `last_loop`).

| step | reference behaviour |
|---|---|
| loop boundary | at the first recurrent layer of every pass: `cur = L2(cur + x)`, where `x` is the input block's output and never changes during the run |
| normalization | L2 (ggml's GDN L2 norm, epsilon 1e-6) after every sublayer; no RMSNorm or LayerNorm anywhere |
| MLP (pattern `-`) | `g = ffn_gate*h`, `u = ffn_up*h`, `g *= suv_gate*sqrt(n_embd)`, `u *= suv_up*sqrt(n_embd)`, `h = L2(silu(g)*u)`, `h = ffn_down*h` |
| attention (pattern `S` or `*`) | q, k, v from `attn_q/k/v`; RoPE on q and k over all `head_dim` dims with the layer's own base; then `q = L2(q) * (sqk*sqrt(head_dim)/init_std)^2` and `k = L2(k)` |
| output gate | `gate = sigmoid((attn_gate*h) * (gate_scale*sqrt(gate_init)/init_std)^2)`, then `h = L2(attn(q,k,v) * gate)` and `h = attn_output*h` |
| residual | `a = L2(residual)`, `b = L2(h)`, `alpha = abs(alpha_vec * alpha_init/init_std)`, `h = L2(a + (b - a)*alpha)` |
| loop end | after the last recurrent layer of a pass: `h = L2(h)` |
| logits | `logits = (output*h) * (logit_scale / init_std)`, untied head |
| RoPE bases | profile entry `2` uses `freq_base_2` (1e4, the sliding layers), entry `1` uses `freq_base` (1e7, the full layers) |
| KV | `per_loop` keeps one cache per loop for the recurrent attention layers, `last_loop` reuses one cache and is lossy; the input and output attention layers always have a single cache, because their layers run once |

Two consequences the map check now enforces: the layer pattern is *not* "attention then MLP" per
decoder layer - each physical block is a single sublayer, `S` or `*` for attention and `-` for MLP -
and the loop count is file metadata, not a runtime approximation, so a plan for a different `k` is a
different function over the same weights.

## What "supported" means

The claim uses the same contract as [CARD-SUPPORT.md](CARD-SUPPORT.md#what-supported-means-here):

1. The installer offers the setup only after the measured gates below pass.
2. The model loads from a checksummed Kindi pack, reports the fitted context and answers chat.
3. Greedy output is token-exact against a **pinned reference command** at the same loop count, for
   k=1 and k=2, on the same quantized file.
4. All four loop counts run; k=3 and k=4 are exact against the reference, and a repeat run is
   deterministic.
5. Per-loop KV is the exact default; last-loop KV is opt-in, documented as lossy, and its measured
   delta is recorded.
6. Long-context retrieval passes at 32K, 128K and 262,144 tokens for the configurations that fit,
   with the allocated context and peak memory recorded; no silent truncation or context shift.
7. A real server run covers non-stream, stream, cancellation and prompt-cache restart.
8. The measured result is recorded in the project docs.

Until then, Dory is a roadmap item. It must not appear in the installer, the catalog or the generated
support matrix as supported.

## Why the current engines cannot run it

| area | current reality | implication for Dory1.0-4B |
|---|---|---|
| `kindi/engine.py` | dense Bonsai: RMSNorm, `h += f(x)` residuals, attention + dense FFN pairs | needs L2-only normalization, per-channel residual blending, single-sublayer layers, gated attention output, gated GQA |
| layer schedule | fixed dense stack, one shape for all models | 72 heterogeneous physical layers with a 3:1 sliding/full pattern |
| `kindi/cache.py` | per-sequence K/V, dense attention | sliding-window eviction and the per-loop/last-loop cache mode |
| `kindi/spec.py`, `kindi/plan` | fixed decode graphs, speculative drafting | the graph shape depends on k; self-speculation (k=1 draft, k=4 verify) is a later option |
| `kindi/tp.py` | two-card dense split | no expert or loop dimension; a single rank is enough for a 4 B model |
| `kindi/convert.py` | Bonsai packs, Gemma 4 and Nanbeige GGUF | needs a Dory tensor map and the `dory.*` GGUF metadata |
| `kindi/catalog.py` | dense and MoE entries without Dory | no id, URL, checksum or size until the pack exists |
| server / installer | dense profiles, fixed context | loop count is a request/config value; no offer yet |

The design must add a **new model backend**. A flag on the Bonsai engine would only hide the nGPT
math and the loop schedule.

## Memory envelope

All numbers are planning envelopes computed from the released config and parameter count. They are
not pack measurements; block scales and metadata add overhead, and the final numbers must come from
the released files.

### Weights

| format | bytes per parameter | ~4 B weights | fit on 8 GB |
|---|---:|---:|---|
| BF16 | 2 | **7.95 GB** (7.4 GiB) | no, before KV |
| MXFP8 | ~1.03 | **~4.1 GB** | tight with KV |
| NVFP4 | ~0.56 | **~2.24 GB** | yes |
| GGUF Q5_K_M | measured | **3.67 GB** (3.42 GiB) | yes |

### K/V

One token in one full-attention layer costs `2 × 4 heads × 256 dims × 2 B = 4 KiB`. Sliding layers
hold at most 1,024 positions, so their cost is fixed at `27 × 1,024 × 4 KiB = 108 MiB` per cache set.

| mode | full-attention layers | KV per token | 8K | 32K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|
| k=1 (per-loop = last-loop) | 9 | 36 KiB | 288 MiB | 1.125 GiB | 4.5 GiB | **9.0 GiB** |
| k=2, per-loop | 14 | 56 KiB | 448 MiB | 1.75 GiB | 7.0 GiB | **14.0 GiB** |
| k=4, per-loop | 24 | 96 KiB | 768 MiB | 3.0 GiB | 12.0 GiB | **24.0 GiB** |
| last-loop, any k | 9 | 36 KiB | 288 MiB | 1.125 GiB | 4.5 GiB | **9.0 GiB** |

The one-loop number already exceeds an 8 GB card at 256K even with NVFP4 weights: the full 262,144
context needs a 16 GB card for last-loop, or a larger card for per-loop k=2. The 8 GB target tops out
around **32K comfortable / 64K maximum** on Q5_K_M.

| card | first realistic configuration | what it cannot do |
|---|---|---|
| 8 GB | Q5_K_M, k=2, last-loop, 32K (≈ 3.4 GiB weights + 1.1 GiB KV) | 256K; per-loop k=2 beyond ~48K |
| 16 GB | Q5_K_M or NVFP4, 256K **last-loop** (≤ 9.0 GiB KV) | 256K per-loop k=2 |
| 24 GB | Q5_K_M, 256K **per-loop k=2** (14.0 GiB KV) | 256K per-loop k=4 |
| 32 GB+ | BF16, 256K per-loop k=2; k=4 256K only with last-loop or more memory | — |

## Phased plan

Each phase produces evidence for the next; no phase is skipped because a later one looks easier.

### D0 — architecture and reference audit

- download the BF16 config, tokenizer and the Q5_K_M GGUF; record sizes and checksums;
- enumerate every tensor and the `dory.*` GGUF metadata: block partition, loop count, cache mode,
  tensor naming and quant types;
- pin the reference: llama.cpp PR 30306 revision `1c3cdd23787750814aa21a070dc4d6dc451af871` for the
  CPU audit (the earlier `98a74c97ea09ac72f6ceda1559808fc0a2f447ce` pin predates the Dory CPU-placement
  fixes); vLLM PR 60149 for NVFP4, with the exact greedy command, chat template and sampling;
- write the numeric performance gate from measured layer and expert-free size, before optimizing.

**Gate:** a tensor manifest, a reproducible golden command and a recorded greedy baseline at k=1, 2
and 4. No model code is merged before this exists.

**D0 reference run (2026-11-29):** the pinned reference now runs the released file. Built from llama.cpp PR 30306 head `8481bd0fd` (CPU; LLVM 23.1.6 + MSVC) it accepts the file, needs an explicit small context - the file's own default is a 25.7 GB KV allocation that fails - and generates text; `llama-tokenize` supplies the prompt ids the D1 comparison needs. The commands and measured rates are in the `AGENTS.md` handoff; D1's token-exactness gate stays open.

**D0 result (2026-11-11):** reference audit complete; the numeric performance gate remains
provisional. The Q5_K_M file is 3,673,288,864 B with SHA-256
`96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0`; the BF16 metadata and its
checksums are under `bench-logs/dory-d0/bf16/`. The 507-tensor manifest and 44-key metadata are in
`bench-logs/dory-d0/tensor-inventory.json` (252 Q5_K, 36 Q6_K, 219 BF16). The GGUF declares
`dory.num_loops=4` while the BF16 config declares `n_recurrent_loops: 2`; every golden run therefore
passes an explicit `dory.num_loops` override. The tested llama.cpp PR 30306 tip is `1c3cdd…` (the
older `98a74…` pin predates CPU-placement fixes). A four-prompt, 32-token greedy suite at k=1/2/4 is
in `bench-logs/dory-d0/goldens/goldens.json`; all 12 runs exited 0 and the k=2 repeat matched
token-for-token. This is reference evidence, not Kindi support; D1 is still pending.

### D1 - GGUF import and CPU reference

- extend `kindi/convert.py` with a Dory tensor map and pack manifest (no new quant format yet);
- implement a straightforward CPU reference for the nGPT sublayer, the layer schedule, the loop
  boundaries and greedy decode;
- verify against the pinned llama.cpp golden at k=1 on short prompts
  (`bench-logs/dory-d0/goldens/goldens.json`).

**Gate:** 4/4 greedy prompts token-exact at k=1, 1K-2K context; peak RSS within the BF16 or Q5_K_M
envelope; no runtime disk reads.

**D1 reference capture (2026-11-29): the gate's reference output is stable now.** The pinned llama.cpp build
(PR 30306, `b12641-8481bd0fd`, CPU) runs the released file headlessly - one turn, no chat input, exit 0 -
and the capture records the exact command, the prompt token ids (`[1784, 8961, 1307, 5498, 1395]`), the
8-token continuation and its two timings: [benchmarks/dory-d1-reference/README.md](benchmarks/dory-d1-reference/README.md).
The continuation is text, not sampled ids (this build prints no logits), so the k=1 comparison is made on
the text; Kindi's reference detokenises the file's own `gpt2` vocabulary now (next paragraph).

**D1 measurement (2026-11-29): the reference now decodes one block at a time, and its first token disagrees with the binary.**
`tools/dory_reference.py --model dory-q5_k_m.gguf --ids 1784,8961,1307,5498,1395 --n-new 1` (the capture's
prompt ids, "The capital of France is") runs in **4,543 MiB peak RSS** with the file's own 16.7 GiB free:
`StreamingWeights` keeps `token_embd`, `output` and `logit_scale` (about 2.7 GiB of f32) and dequantizes the
physical block `forward` is applying, dropping the last one - 192 block loads for this pass, since the 40
recurrent blocks are revisited. Load 8.7-9.1 s; forward 179.6 s and 189.5 s on two runs. The eager
`load_gguf_weights` (about 16 GiB, one OOM on this host before the change) stays for tests and small packs.

The result is **not** the gate: both runs put id **1395 (" is")** first, with top-5
`[1395, 1278, 5498, 8689, 1317]`, while the binary's first generated token is **1091** (the opening bracket), which ranks
2,338th here (logit 1.97 against 14.57 for the top). The reference is deterministic and reproducible, so this
is a forward-pass disagreement, not noise: the open D1 points below (L2 eps placement, RoPE mode, the
provisional tensor-name map, per-channel scales) are where it has to be found. The gate's "no runtime disk
reads" describes the shipping runtime; this loader reads per block on purpose, as evidence gathering.

**Q5_K device path (2026-11-29): the verified file's Q5_K projections run on the A770.** `tools/dory_reference.py --device Arc` uploads the 252 Q5_K tensors (1,918.1 MiB) in their GGUF block layout and runs one dequantizing OpenCL GEMV per projection; the other 36 Q6_K matrices, the BF16 embeddings/head and the nGPT arithmetic stay on the host. On the five-id "The capital of France is" prompt plus one greedy token, the step is **8.6 s vs 60.6 s** at loops=1 and **18.6 s vs 163.0 s** at the file's loops=4, with the same first token (1395) and top-5 `[1395, 1278, 5498, 8689, 1317]` as the host path in both cases; at k=1 the full 131,072-value logits differ by at most 3.48e-05 (mean 5.92e-06). Setup is separate (8.2 s load, 7.2 s upload). This is a device-backend measurement, not a D1 exactness change: the reference still disagrees with the pinned binary at token 0. Kernel and CPU-reference tests: [benchmarks/2026-11-29-i7-8086k-arc-a770-dory-q5k/README.md](benchmarks/2026-11-29-i7-8086k-arc-a770-dory-q5k/README.md).

**Q6_K `ffn_down` device path (2026-11-30): the Q6 `ffn_down` host cost is removed.** The 18 Q6_K `ffn_down` matrices now stay in their GGUF blocks on the A770 and run through `kindi/intel_q6k.py`, a 210-byte-block dequantizing OpenCL GEMV with compensated (Kahan) lane sums; the 18 Q6_K attention-V matrices deliberately stay on the host and are not part of this gate. The device upload is **270 tensors, 2,176.5 MiB, 7.6 s**; Q5_K and Q6_K compile their kernels on one shared OpenCL context and command queue, and the Q6 upload selects the `ffn_down` tensor role rather than a filename suffix. On the same five-id prompt plus one greedy token: **2.0 s at loops=1 against 61.6 s host**, and **4.6 s at loops=4 against 163.1 s** (30.8x/35.5x), with the same first token **6993 `' Paris'`** and top-5 `[6993, 2549, 1957, 1603, 1605]`. The k=1 golden gate is **3/4**, unchanged: p1/p3/p4 are 32/32 (125.2, 124.3, 121.5 s); p2 stops at token 4 with its golden at rank 2 and a 0.1082 gap (was 0.0247). This is still a reference-tool device measurement, not a D1 exactness change or a support claim. Page: [benchmarks/2026-11-30-i7-8086k-arc-a770-dory-q6/README.md](benchmarks/2026-11-30-i7-8086k-arc-a770-dory-q6/README.md).

**Q6_K attention-V follow-up (2026-12-04): opt-in, and it loses the gate.** `--device-q6v` uploads
18 more Q6_K `attn_v` matrices (288 tensors, 2,213.4 MiB) through the same compensated kernel. On
p2 it narrows the near-tie from a 0.1082 to a 0.0128 gap without changing the `village` token, but
it breaks p3 at token 8 (`return` instead of `else`, a 0.3389 gap), taking the k=1 gate from 3/4 to
**2/4**; p1 and p4 stay 32/32. At k=2 p2 moves from 0 to 1 matched token under device V and still
misses at token 1. `--trace-compare` on the 12-token p2 prefix puts the first host/device
non-zero at `l_out-0` (3.35e-07) and the first amplified node at `l_out-2` (2.56e-04), matching the
p4 trace's amplification boundary; the first surviving V-only difference is at `l_out-4`, consistent with F16 K/V masking
(the control that removes it also disables flash), and it first amplifies at `l_out-8`. The default stays host-side V. Page:
[benchmarks/2026-12-04-i7-8086k-arc-a770-dory-p2-q6v/README.md](benchmarks/2026-12-04-i7-8086k-arc-a770-dory-p2-q6v/README.md). The 7.6 s upload, 2.0/4.6 s steps and 3/4 gate in the 2026-11-30 paragraph are the pre-shared-session measurements; they were not rerun after the 2026-12-04 refactor, which changes device-session ownership and routing, not the kernel math or the gate.

**Output-buffer reuse (2026-12-04).** `Q5KMatVec.matmul` keeps one output buffer per kernel family
instead of allocating and releasing it on every call; a larger output reallocates it. The input is
still a fresh `CL_MEM_COPY_HOST_PTR` upload because that measured faster than host-writing a
reused input. A synthetic 2,048 x 2,048 Q5_K matvec, 100 calls: 0.457-0.493 ms/call after the
change against 0.501 ms/call in one pre-change run, which is recorded as an allocation reduction,
not a speed claim. The real file through `--device Arc` at loops 4 still returns first token 6993
and top-5 `[6993, 2549, 1957, 1603, 1605]` in a 4.7 s step, and the Q5_K/Q6_K reference tests are
22 passed. The released file's 3/4 k=1 gate is unchanged; `--device-q6v` stays opt-in and loses
p1/p3 goldens (2/4), so Q6_K attention-V remains host-side. The input upload is released in a
`finally` even when the output-scratch allocation fails (2026-12-06), so a failed call cannot leak
the input buffer.

**D1 text comparison (2026-11-29, later): the reference detokenises its own ids, and the 8-token continuation is degenerate.**
`tools/dory_reference.py` gained `--text`/`--expect`, which read the file's `tokenizer.ggml.tokens`
(`gpt2`, 131,072 pieces) through the GPT-2 byte table; the round trip is checked on the capture's prompt
(`[1784, 8961, 1307, 5498, 1395]` -> `'The capital of France is'`). Eight greedy tokens from those ids are
`[1395]*8` = `' is is is is is is is is'`, against the captured `'The user is asking a simple factual question'`:
**MISMATCH at char 0**, and greedy repeats the token rather than drifting (top-5 unchanged). Cost: 8
re-prefills in 3,093 s, 1,536 block loads (192/forward), peak RSS 4,543 MiB. The loader is pinned equal to
the eager path on synthetic weights, so the open points remain the forward-pass choices. Artifact:
[kindi-reference-greedy-8.txt](benchmarks/dory-d1-reference/kindi-reference-greedy-8.txt).
The first-token logits price the divergence: our top-1 `1395 ' is'` is **14.5688**, while the binary's
`The` (1784) is **rank 548, logit 3.7862** - a 10.78 gap, not a near-tie, and greedy then repeats `' is'`.
Token-for-token ids against the pinned build remain unavailable for now: that build was a removed
throwaway worktree and llama-cli has no `--logits-file`; the host's MSVC 14.51 and LLVM 23.1.6 are
recorded in [WINDOWS-TOOLCHAIN.md](WINDOWS-TOOLCHAIN.md), so a patched id-dumping build is the next step,
and the PR ref still resolves to `8481bd0fd`. Logits:
[first-token-logits.txt](benchmarks/dory-d1-reference/first-token-logits.txt).

**D1 golden comparison (2026-11-29, k=1): 0/4 prompts and the first token is already wrong.** `tools/dory_reference.py` gained `--goldens`, which runs every tracked k=1 prompt through the streaming forward and stops at the first differing token (`greedy_match` pins the stop-and-report logic). The target is the goldens' own `generated_ids`, not the retracted llama-cli marker: for "The capital of France is" the binary's id is **6993 (`' Paris'`)**, ours is **1395 (`' is'`)**. All four mismatch at token 0:

| prompt | reference | ours |
|---|---|---|
| The capital of France is | 6993 `' Paris'` | 1395 `' is'` |
| Once upon a time, there was a | 3709 `' small'` | 1261 `' a'` |
| def fibonacci(n): | 1693 `' if'` | 4244 `'):'` |
| The sky appears blue because | 1307 `' of'` | 3147 `' because'` |

0 reference tokens matched; forwards took 145.7-181.9 s each after a 14.4 s load. This answers the earlier question directly: the reference forward is **not exact**, and at k=1 the recurrent blocks are applied once, so the loop schedule is not the cause - four unrelated prompts diverge at the first position, which points at weight layout or the pinned math (L2 eps, RoPE, per-channel scales). D1 stays open; the full command, top-5s and log are in [benchmarks/2026-11-29-i7-8086k-dory-reference-k1-goldens/README.md](benchmarks/2026-11-29-i7-8086k-dory-reference-k1-goldens/README.md).

**D1 golden comparison (2026-11-30): the NeoX RoPE and the reference's L2 composition move the gate to 1/4 exact.**
The pinned tree resolves the two provisional math points: `src/llama-model.cpp` maps `LLM_ARCH_DORY` to
`LLAMA_ROPE_TYPE_NEOX` (element `i` pairs with `i + head_dim/2` at `-2i/head_dim`) and `src/models/dory.cpp`
calls `ggml_rope_ext(..., hd, rope_type, ...)`; its `build_gdn_l2_norm(x, 1e-6f)` is
`ggml_scale(ggml_rms_norm(x, eps/n), 1/sqrt(n))` in `src/models/models.h`. `tools/dory_reference.py` now
transcribes both, and `tests/test_dory_reference.py` pins the NeoX pair/frequency, the running-theta angle
sequence and a bit-exact scalar `build_gdn_l2_norm` composition. Re-run
at k=1: **1/4 prompts exact** - `def fibonacci(n):` matches all 32 reference tokens; the others match 5, 4 and
5 tokens, with the golden token at rank 4, 2 and 2 respectively. The first remaining mismatch is **p1 token 5**: the golden's
first five tokens are reproduced (`' Paris. The capital of'`), then ours is `1278 ' the'` while the golden's
`9591 ' Canada'` is rank 4, 0.1419 nats behind the top. p2 misses at token 4 (`11525 ' village'` against
`8256 ' town'`, 0.0719 behind), p4 at token 5 (`2813 ' As'` against `1531 ' The'`, 0.0107 behind - the
closest miss). The host path reproduced all four Arc rows token for token (439.7, 332.5, 2398.0 and
437.5 s; p3 32/32 and p4 the same rank-2 miss at token 5); the four-prompt run is the Arc device path
(66.5, 53.4, 364.3 and 65.0 s). That run predates the four-stage emulation below. Page:
[benchmarks/2026-11-29-i7-8086k-dory-reference-k1-goldens/README.md](benchmarks/2026-11-29-i7-8086k-dory-reference-k1-goldens/README.md).

**D1 golden comparison (2026-11-30, CPU flash attention): 3/4 exact on the Arc, gate still open.**
`Emulation` now carries four pinned-binary behaviours: Q8_K activations, the BF16 head activation, the
F16 K/V cache, and CPU flash attention. The last is the one that moved the gate: the kernel converts Q
to F16 for the score dot, keeps the weighted-V accumulator in F16 (rounding after every rescale and
multiply-add), and multiplies by `1.0f/sqrtf(hd)` and `1/S` instead of dividing. `flash_attention`
reproduces that order (F16 score operands with F32 accumulation, as `ggml_vec_dot_f16` sums; the
1,024-token sliding-window mask follows `is_masked_swa`'s `key - query >= window` rule and is
unit-tested, but it is inactive at 32 tokens and no long-context run has exercised it).
p4 (`The sky appears blue because`) went from 5/10 to 10/10 at the token-5
near-tie and then to **32/32** on the Arc; p3 is **32/32**, and the reciprocal-order correction also
moved p1 from 5/32 to **32/32**. p2 still stops at token 4, now with its golden `' town'` at rank 2 and
a 0.0247 gap (was 0.0894). A final one-process gate at this code matched p1, p3 and p4 in 343.8,
363.7 and 371.6 s (p2 stops after 48.9 s with the same 0.0247 gap), so correcting the score dot
from F16 to F32 accumulation did not move any of the four rows.
The host path is **not** exact either, but it is much closer than the old token-5 probe
suggested: the last full host p4 run (before the score-dot correction, which moved no Arc row)
matches **15/32** and first misses at token 15 (`1319 ' ('` against the
golden `1307 ' of'`, rank 2, 0.0760 behind) in 983.8 s, so the CPU row is 15/32 and still not a
support claim; p1/p2/p3 were not re-run on the host at this code. Page:
[benchmarks/2026-11-29-i7-8086k-dory-reference-k1-goldens/README.md](benchmarks/2026-11-29-i7-8086k-dory-reference-k1-goldens/README.md).

**D1 k=2 gate (2026-11-30): 3/4 exact, with p2 failing at its first token.** The same four prompts at `--k 2` (112 physical-layer applications) in one Arc gate: p1, p3 and p4 match all 32 reference tokens (520.4, 511.8 and 496.1 s), while p2 misses at token 0 (`1894 ' man'` against `3709 ' small'`, rank 2, 0.0839 behind) after 13.5 s. The k=2 function is therefore reproduced as closely as k=1 on three prompts; the remaining difference is still the last-bit forward arithmetic, now crossing p2's first-token boundary. The support contract's k=2 row (4/4) stays open. Page:
[benchmarks/2026-11-29-i7-8086k-dory-reference-k1-goldens/README.md](benchmarks/2026-11-29-i7-8086k-dory-reference-k1-goldens/README.md).

**Dory 1.0 generation settings (2026-11-29): one published sampler, and a corrected comparison target.**
The model card and `generation_config.json` (`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`) give one sampler,
not a different one per mode: **temperature 1.0, top_p 0.95, top_k 0, min_p 0, repeat_penalty 1**
(`do_sample: true`, eos `[2, 11]`, bos 1). The card's llama-server line passes exactly those with
`--jinja --reasoning on` and `--override-kv dory.num_loops=int:2` - NVIDIA recommends **two loops**, while
the released file itself carries 4. Thinking and fast share the sampler and differ only in the template's
generation prompt: `enable_thinking` true renders `<|im_start|>assistant
 thinking
` and false renders
`<|im_start|>assistant
 thinking</think>` (driven by `--reasoning on|off`); `medium_effort` appends
`{reasoning effort: efficient}` to the last user turn. The pinned build's own defaults are *not* the published
ones (temp 0.80, top_k 40, min_p 0.05), so every value has to be passed explicitly. `tools/dory_reference.py`
now exposes the same knobs - `--temp --top-p --top-k --min-p --repeat-penalty --seed`, `--card-sampling`, and
`sample_token` - and keeps greedy (`--temp 0`) as the default, because at temperature 1.0 the token depends on
the RNG stream and cannot be compared across implementations token for token.

The correction matters: `[Start thinking]` is printed by llama-cli itself (`tools/cli/cli-ui.h`), not emitted
by the model, so the earlier reading of "the binary's first token is 1091 (the opening bracket)" was a UI
marker mistaken for a token. The binary's first generated token for the raw capture prompt is `The` (1784).
Re-measured with the card's settings on the rendered thinking prompt (20 ids, 2 loops, greedy), the reference
**still disagrees**: it puts **`I` (1073)** first with top-5 `[1073, 13, 1411, 12598, 44053]` against the
binary's `The` (1784), in 503.1 s at 4,542 MiB peak RSS and 112 block loads. So the gap is in the forward
pass, not in the sampling settings. Next: the node dump from `llama-eval-callback` (built in the pinned tree)
against a traced forward, to name the first differing layer.

**D1 progress (2026-11-26): the intake half has landed; the reference forward is next.**

- `kindi/dory.py` recognizes `general.architecture = dory`, checks every recurrence key against the
  reference's own contract (`problems`) and returns a validated spec only when the file would pass
  `dory.cpp`'s checks; a broken value names itself instead of being guessed.
- `dory.plan(spec, k)` returns the virtual order - physical block, phase (`input`/`loop`/`output`),
  loop pass, sublayer kind (`attn-swa`/`attn`/`mlp`) and RoPE base - for k = 1..4; the stored index
  is the identity here, so the map is the run order, not a second name for a block.
- `dory.kv_envelope(spec, k, mode, context)` computes the per-configuration KV footprint from the
  file's own heads and window, which re-derives the planning table above instead of quoting it.
- `kindi loop-info FILE.gguf --loops K` prints that plan; `kindi convert` now refuses a Dory file
  with the family, the block partition, the loop count and this document's path, instead of the
  generic "expected a qwen35" error.
- `tests/test_dory.py` pins the metadata contract (17 broken-value cases), the four plans, the
  attention counts, the per-layer RoPE bases and the KV envelope; the released file is checked when
  `KINDI_DORY_GGUF` points at it.

Measured on the pinned Q5_K_M file (the one named in the D0 section; `KINDI_DORY_GGUF` points at it
for the test):

```text
$ python -m kindi loop-info NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf --loops 2
Dory1.0-4B (dory)
  physical blocks: 72 = 16 input + 40 recurrent + 16 output; every block is stored
  loops: file declares 4; this plan runs 2 -> 112 layer applications (prefix 32 + 40 x recurrent)
  attention: 42 sliding-window + 14 full (window 1024, heads 16/4, key 256); RoPE 1e+07 / 10000
  plan: input 0-15; loop pass 1 16-55; loop pass 2 56-95; output 96-111
  KV per_loop at 262144 tokens, 2 B/element: 14.16 GiB (sliding 0.16 + full 14.00)
  KV last_loop at 262144 tokens, 2 B/element: 9.11 GiB (sliding 0.11 + full 9.00)
  no Dory nGPT sublayer or looped engine is implemented (D1 in docs/DORY.md); this is a map and metadata check.
```

The same command at `--loops 1` (72 applications) reports 9.11 GiB for both cache modes and at
`--loops 4` (192 applications) 24.28 / 12.11 GiB, so the envelope table above is re-derived from the
file's own metadata rather than quoted.

**Reference forward started (2026-11-27):** `tools/dory_reference.py` transcribes the fetched `dory.cpp` graph (loop boundary/end norms, L2 justnorm, suv-gated MLP, sqk/gate-gated attention, per-channel residual blend, scaled untied head) with exact Q5_K/Q6_K/BF16 dequantization and the virtual order from `kindi/dory.py`; `tests/test_dory_reference.py` pins the dequant wiring and the nGPT math on synthetic weights (14 tests). Resolved 2026-11-30 from the same tree: L2 eps placement (`build_gdn_l2_norm`) and RoPE mode (NeoX split-half). Still provisional: the GGUF tensor-name map (fails loudly) and no KV cache (re-prefill decode). Still open for D1: the four pinned prompts at k=1 against the released Q5_K_M plus the pinned binary for 4/4 exactness, and the peak-RSS measurement. Nothing in this paragraph is a speed or support claim.

### D2 — GPU nGPT core

- add kernels for L2 normalization (eps 1e-6), the per-channel residual blend, the gated attention
  output and the pre-projection normalizations;
- implement the 3:1 sliding/full schedule with a position-indexed sliding cache and full-attention
  KV plane;
- implement GQA 16/4 with `head_dim` 256 and per-layer RoPE bases;
- run k=1 end to end on the GPU.

**Gate:** output identical to D1 at k=1; `/health` reports VRAM, host RSS and the fitted context.

### D3 — loop counts and KV modes

- make k a build/request parameter for 1..4, with the graph built per k and cached;
- implement per-loop KV (exact default) and last-loop KV (opt-in), including sliding-window handling;
- compare each k against the pinned reference; measure the last-loop delta on the project's prompts.

**Gate:** k=1, 2, 3 and 4 are 4/4 greedy-exact versus the reference; last-loop is measured, named as
lossy, off by default, and never mixed with an exactness claim.

### D4 — long context

- extend the full-attention KV pool and the sliding cache to 32K, 128K and 262,144 tokens;
- add retrieval tests at the beginning, middle and end of the context;
- record the context that fits per configuration and fail loudly above it.

**Gate:** 32K and 128K retrieval pass; 256K passes on at least the 16 GB last-loop configuration;
memory and latency are recorded; no silent truncation or context shift.

### D5 — server and chat contract

- wire the engine into `kindi serve`: non-stream, stream, cancellation and prompt cache;
- implement the Dory chat template, ` thinking` blocks and the tool-call format, with a documented
  reasoning-parser behaviour;
- expose loop count as a config key and a request field, with a per-model default of 2;
- add model/loop metrics to `/health` and `/metrics`.

**Gate:** a real server cold/warm/restart cycle, stream `[DONE]`, prompt-cache resume, cancellation,
no 5xx, and identical greedy output between CLI and server at the same k.

### D6 — quantization

- ship Q5_K_M first (it is the only official GGUF);
- add a BF16 converter for the reference path;
- add an NVFP4 dequantizing import path (4-bit data + FP8 block scales); sm_89 has no native FP4, so
  the first implementation dequantizes to BF16 for compute and is measured as such;
- MXFP8 is optional and later.

**Gate:** Q5_K_M and BF16 are token-exact against their own reference; NVFP4 is compared against
BF16 with the divergence measured and documented, not called exact.

### D7 — performance and support claim

- benchmark on the 8 GB target and at least one larger card, at k=1, 2 and 4;
- compare against the pinned llama.cpp CUDA build on the same GPU, file and prompt;
- publish loop-count scaling, KV footprint and the chosen cache mode next to tokens/s;
- add catalog, installer profile and support-matrix rows only after all gates pass.

**Gate:** the numeric gate below passes, the acceptance matrix is green and the measured result is in
the docs. Until then the model remains "planned".

## Provisional performance gate

Fixed properly after D0. The provisional floor on the 8 GB RTX 4060 Ti with Q5_K_M at a 4K prompt:

- **k=1: ≥ 20 tok/s** decode; **k=2: ≥ 12 tok/s**; **k=4: ≥ 8 tok/s**;
- **loop scaling:** k=2 ≥ 0.55x k=1 and k=4 ≥ 0.30x k=1 (ideal compute ratios are 0.64x and 0.38x);
- **≥ 0.75x** the pinned llama.cpp CUDA build at k=2 on the same file and prompt;
- read ≥ 200 tok/s at 4K with the prompt processed once;
- greedy repeat is deterministic; no OOM, no silent fallback, no output change between runs.

A lower number is allowed only by changing the recorded gate before the measurement.

## Acceptance matrix

All cells are pending. A checked cell requires a measured result and a link to its evidence; a
"builds" result is not support.

| setup | loops | 1K exact | 8K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU reference, BF16 | 1 | pending | pending | pending | — | — | — |
| 8 GB, Q5_K_M, last-loop | 2 | pending | pending | pending | pending | no fit | no fit |
| 16 GB, Q5_K_M, last-loop | 2 | pending | pending | pending | pending | pending | pending |
| 24 GB, Q5_K_M, per-loop | 2 | pending | pending | pending | pending | pending | pending |
| 32 GB, BF16, per-loop | 4 | pending | pending | pending | pending | pending | pending |

## Operating envelope and eval guidance (external reports, not gates)

The items below were agreed from the Dory community report and
`LOOPING_MODELS_PLAN_20261126.md` (both untracked scratch, 2026-11-27). They are
**vendor and community reports, not Kindi measurements, and they gate nothing**:
no acceptance cell in this document changes because of them.

- **Operating envelope:** k=2 default (k=1 fast routing, k=4 complex edits),
  `last_loop` KV on local GPUs, temp 1.0 / top-p 0.95, reasoning on, ctx 16-64K.
- **Tool calls:** `--jinja` (llama.cpp) or `qwen3_coder` + `nemotron_v3` parsers
  (vLLM PR #60149, pinned in D0 alongside llama.cpp #30306).
- **Eval/speed guidance:** judge scoped in-context tasks (SWE-bench/IFBench-style),
  not terminal exploration or factual recall (looping buys reasoning depth, not
  parametric knowledge); English-only while reasoning is on. L6 records wall-clock
  task completion with output-token counts beside tok/s (community report: 1.3-2.5x
  fewer output tokens offsets the k=2->k=4 tok/s drop). No speculative drafting on
  the loop graph, so MTP-for-Dory stays parked.
- **Plan alignment:** phased engine approach (K-quant reference forward -> k=1 exact
  -> k>1 -> backend/CPU, per-k claims); multi-GPU/tandem and speculation stay parked
  until k=1 exactness lands; the plan sketch's metadata key names are superseded by
  `kindi/dory.py`'s reference-mirrored checks.
- **Adaptive looping (parked extension, agreed shape):** request-level routing (fast
  1x/2x tier + deep 4x tier, orchestrator picks per sub-task) and
  try-fast-escalate-on-failure (2x first, retry the turn at 4x when tests/lint/patch
  fail) need no engine changes and come first once the base engine exists.
  Engine-level early-exit stays parked behind k>1 exactness, per-pass state/logit
  exposure and a calibration gate, with guardrails min floor / patience / hard
  ceiling -- the ceiling is the trained maximum k=4, not the plan file's
  `max_passes: 8`. Adaptive-with-thresholds-zero must equal fixed-K exactly; any
  delta/entropy constants stay uncalibrated proposals until measured here.

## Risks and stop conditions

| risk | consequence | mitigation / stop condition |
|---|---|---|
| nGPT residual approximated as `h += f(x)` | output diverges immediately; no verify passes | implement the released blend and L2 rules; unit-test each sublayer against the reference |
| normalization folded into RMSNorm | silent quality and token drift | keep L2 (`justnorm`) separate; exactness tests per layer |
| loop count treated as a flag on a fixed graph | wrong depth or stale graph cache | build and cache a graph per k; test all four counts |
| last-loop cache claimed exact | unverifiable support claim | keep it opt-in and lossy, with the measured delta recorded |
| sliding-window off-by-one | long-context answers change subtly | pin the window boundary with a dedicated test against the reference |
| 256K on an 8/16 GB card | OOM or silent truncation | publish the per-configuration fit; fail loudly above it |
| NVFP4 needs dequant on Ada | slow path or wrong scales | dequantize to BF16, measure, and do not call it native FP4 |
| reference is an unreleased PR | golden command can disappear | pin a revision and keep its outputs and checksums in `bench-logs/` |
| chat template and reasoning blocks | answers differ from the reference harness | use the released template verbatim; test thinking and tool-call paths |
| untied 131K head | extra VRAM and logits cost | budget the LM head separately; do not tie embeddings |

## Open questions

1. **Answered 2026-11-26** by the pinned reference: it is a per-channel blend, not a slerp -
   `alpha = abs(alpha_vec * alpha_init/init_std)`, `h = L2(a + (b - a)*alpha)` where `a` and `b` are
   the L2-normalized residual and sublayer output; the per-channel parameter is
   `blk.<p>.residual_alpha`.
2. **Answered 2026-11-26:** RoPE first, then L2 on q and k; q additionally takes the per-channel
   `(sqk*sqrt(head_dim)/init_std)^2` scale, k does not. Both cover all `head_dim` dims.
3. **Answered 2026-11-26:** nothing per-checkpoint is needed - the released file has
   `gate_init = 50.596` and a per-channel `blk.<p>.attn_gate_scale`; the gate is
   `sigmoid((attn_gate*h) * (gate_scale*sqrt(gate_init)/init_std)^2)`, multiplied into the
   normalized attention output before `attn_output`.
4. What is the exact tokenizer and chat template, and how are reasoning blocks delimited?
5. **Answered by D0:** 507 tensors (252 Q5_K, 36 Q6_K, 219 BF16) and 44 metadata keys; see
   `bench-logs/dory-d0/tensor-inventory.json`.
6. What is the NVFP4 block-scale layout in the NVIDIA export, and what reference reproduces it?
7. **Partly answered by D0:** k=1, 2 and 4 run with `per_loop` on CPU and k=2 repeated
   token-for-token; k=3, `last_loop`, GPU and a second rebuild remain untested.
8. Which configuration does NVIDIA validate at 256K, per-loop or last-loop?

No answer here should be inferred from the Bonsai engine. D0 resolves 5 and part of 7; the rest
remain open.

## Related design records

- [HOW-IT-WORKS.md](HOW-IT-WORKS.md) — the current dense Bonsai execution path.
- [CARD-SUPPORT.md](CARD-SUPPORT.md#what-supported-means-here) — the support contract.
- [RAON-1-MINI.md](RAON-1-MINI.md) — the other long-term model goal; an MoE cache problem, not a
  looped-depth problem.
- [TANDEM-RUNTIME.md](TANDEM-RUNTIME.md) — the dense CPU/GPU layer split.
- [ROADMAP.md](ROADMAP.md) — the project index and archived no-go decisions.
- [SUPPORT-MATRIX.md](SUPPORT-MATRIX.md) — generated capability table; Dory is absent until it has a
  catalog entry and a verified status.
