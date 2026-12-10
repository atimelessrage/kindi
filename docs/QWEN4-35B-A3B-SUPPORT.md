# Qwen4-35B-A3B: support plan

Status: **Q0 header inventory complete (2026-12-05); no backend, pack, catalog entry, installer
offer or support claim.** This page is the acceptance contract for a future Qwen4-35B-A3B text
path. It records what the local Unsloth IQ4_NL download actually contains and how the existing
`qwen4exp` engine maps onto it. It does not claim that Kindi can load, convert, verify or serve the
model yet.

The first target is **text-only, short context**. Vision/video, the 1M-token context, the in-file
MTP block and speed are later gates. The model is Apache-2.0 according to its GGUF metadata, which
keeps a commercial-use path open, but the reference runtime and every gate below still have to be
pinned.

## Why this model is on the roadmap

Qwen4-35B-A3B is interesting here because only about 3B of its 35B core parameters are active per
token, while its ~20B PLE n-gram table can live in host RAM or on disk. The published model card
also claims a 1M-token context, QSA instead of full attention at long range, and a much smaller KV
cache than Qwen3.8-27B. Those are the properties that make a low-VRAM, host-resident experiment
worth a roadmap slot.

The following are **external positioning numbers supplied with the request (2026-12-05), not Kindi
measurements or gates**: Artificial Analysis Intelligence Index 25; DeepSWE 61.8 vs 58.7, NL2Repo
51.7 vs 48.1 and HealthBench 47.4 vs 34.8 against Qwen3.8-Flash-Next; Flash-Next still leads
FrontierCode-AA 2.0 (27.1 vs 16.1) and GPQA (91.7 vs 86.9), and dense Qwen3.8-27B leads GPQA (89.2
vs 86.9) and Plotly Analytics Bench (38 vs 34). The model is reported as roughly 2-3x faster to
generate than Qwen3.8-27B and verbose by default. No ternary variant was known at the time of the
request. None of these numbers may appear as a support or speed claim without a Kindi run.

## 1. Measured local artifact

The download is one model split into two GGUF shards. Header inspection read the metadata and
tensor directories only; no tensor payload was hashed and no forward pass was run.

| shard | file bytes | header sha256 (header only) | data start | tensors |
|---|---:|---|---:|---:|
| `Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` | 21,581,766,752 | `53287913959e05749d3af89fa3124653bc53ac359a4e881c2d44ff73c516bc81` | 11,006,560 | 911 |
| `Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf` | 11,520,258,240 | `32f2c96b5a92756a497112459f901baf16d8f3d27729c412b6cbd9b8dfd114ad` | 192 | 1 |

Total file bytes: **33,102,024,992** (about 30.8 GiB). The second shard contains one tensor,
`per_layer_token_embd.weight`, shape `[128, 160003584]`, type IQ4_NL. That table is about 20.5B
values and 11.5 GB; it is the part a low-VRAM host should keep in RAM or read from disk by row. The
first shard carries the rest of the model.

The header's `general.size_label` value is `256x23B`. It is publisher metadata, not an independently
counted parameter total; this page does not use it as one.

### Header facts

| field | measured value |
|---|---|
| `general.architecture` | `qwen4exp` |
| `general.name` | `Qwen4-35B-A3B` |
| `general.license` | `apache-2.0` |
| `general.quantized_by` | `Unsloth` |
| `general.file_type` | `25` (IQ4_NL) |
| `general.sampling` | temp 1.0, top_k 20, top_p 0.95 |
| `block_count` | 41 |
| `nextn_predict_layers` | 1 |
| trunk layers | 40: 30 GDN + 10 QSA, pattern `(Ges Ges Ges Aes) x10` |
| MTP block | layer 40: a QSA/MoE decoder block with the QSA indexer, `compress_ratios = 4`, `nextn.*` and `hc_head_*` |
| `context_length` | 1,048,576 |
| `embedding_length` | 2,048 |
| attention | 16 Q heads, 2 KV heads, key/value length 256, RoPE dimension 64 |
| QSA indexer | 4 heads, key length 128, top_k 2,048 |
| experts | 256 routed, top-8, expert and shared intermediate 512 |
| hyper-connections | 4 streams, low rank 256 |
| GDN | inner 4,096, state 128, groups 16, time-step rank 32, conv kernel 4 |
| PLE | n-gram 3, 8 heads per n-gram, layer 1, EOS 248044, image token 248056 |
| vocabulary | 248,320 |
| tokenizer pre-tokenizer | `qwen4` |
| RoPE sections | `[11, 11, 10, 0]`, base 10,000,000 |

The tensor type census is
`{F32: 335, F16: 1, Q8_0: 412, Q4_K: 56, Q5_K: 33, Q6_K: 1, BF16: 24, IQ4_NL: 2, IQ4_XS: 48}`
(912 tensors). `kindi/qwen4exp_quant.py` already has a decoder for every one of these types, including
BF16 and IQ4_NL, so the quant format itself is not a blocker.

The block pattern is also carried by
`qwen4exp.attention.recurrent_layers` (30 true and 10 false trunk entries, then false for the MTP
block) and `qwen4exp.attention.compress_ratios` (a 4 on every QSA block and on the MTP block).

## 2. What the repository already has

Qwen4-35B-A3B is not a from-scratch architecture for this tree. Its GGUF architecture string is the
same `qwen4exp` family the engine already serves for Qwen3.8-Flash-Next, and the major pieces are
present:

| area | existing code | what it means for Qwen4 |
|---|---|---|
| recognition and routing | `kindi/qwen4exp_cli.py` (`is_qwen4exp`), `kindi/convert.py`, `kindi/server.py` | a `qwen4exp` file already reaches the Qwen engine; Qwen4 needs a distinct model id, not a new dispatcher |
| quant decode | `kindi/qwen4exp_quant.py` | all observed tensor types are already decodable |
| GDN, QSA, MoE, PLE, hyper-connections | `kindi/qwen4exp_ref.py`, `kindi/qwen4exp_gpu.py` | the execution model exists; the Qwen4 tensor names and a few shapes differ |
| CPU experts | `kindi/qwen4exp_ref.py` (`cpu_experts` hook), `kindi/qx_cpu.py` | a host-side reference can keep routed experts out of f32 host RAM instead of expanding the whole model |
| CPU server | `kindi/qwen4exp_gen.py` -> `kindi/fn_cpu.py` | `fn_cpu` knows only the separate Flash-Next names and sets `nl = block_count`; it must share the new layout adapter or Q3 cannot be a CPU server |
| C host path (measured) | `kindi/qwen4moe_c.py`, `kindi/fncpu_pool.c`, `kindi/fnmodel.c` (FM_Q4), `tools/qwen4_arc_c_host.py` | the host PLE and dense path now runs in C on Windows with the routed experts on the Arc card: **2.49 tok/s** decode ([benchmark](benchmarks/2026-12-10-i7-8086k-arc-a770-qwen4-c-host/README.md)); first five ids match the Torch reference, then the int8-activation arithmetic diverges; a 22-token prompt also runs. The Q8_0 attention projections and the shared expert can also run on the card (`--dense on`, `kindi/intel_q8k.py`, `kindi/qwen4arc_dense.py`): measured **4.5% slower** decode (2.349 against 2.460 tok/s) because a token needs 120 latency-bound GEMV calls, so the host stays the default. The greedy token loop itself runs in C (`fm_generate`): a paired A/B measured 2.459 against 2.445 tok/s (median +0.6%, inside the run-to-run spread and **not a speed claim**), because the Python work it removes is only ~0.06 ms of a 400 ms token |
| chat and tokenizer | `kindi/lightning_chat.py`, `kindi/lightning_tokenizer.py`, `kindi/qwen4exp_gen.py` | template rendering exists, but Qwen4's reasoning-effort values and the `qwen4` pre-tokenizer are not wired |
| MTP | `kindi/qwen35moe_gpu.py` (`_split_eh_proj`), `kindi/a3b_cpu.py` (`_load_mtp_builtin`), `kindi/qwen4exp_ref.py` (`mtp_logits`) | there is already an in-file `nextn` block pattern to copy; Qwen4's head names differ |
| placement | `kindi/place.py` (`a3b` entry) | a placement profile for a 35B/3B-active model exists; Qwen4 needs its own row and measured dense bytes |

The missing work is therefore **loader/layout compatibility, model identity and the gates**, not a
new inference engine.

## 3. Layout contract and planned deltas

The engine expects the separate names that Flash-Next uses. Qwen4 fuses three of them and moves the
MTP head into the main file. The tensor names and shapes below are measured from the directory; the
**split order inside each fused matrix is inferred from the names and must be proven** by a
byte-level fixture and a reference-logit comparison before it is treated as a contract.

| area | Qwen4 tensor(s) | existing engine expects | change |
|---|---|---|---|
| GDN qkv + gate | `blk.N.attn_qkv_gate.weight` `[2048, 12288]` | `attn_qkv.weight` `[2048, 8192]` + `attn_gate.weight` `[2048, 4096]` | split the fused matrix by output columns: the first 8,192 values are qkv, the next 4,096 are the gate |
| GDN beta + alpha | `blk.N.ssm_beta_alpha.weight` `[2048, 64]` | `ssm_beta.weight` + `ssm_alpha.weight` `[2048, 32]` each | split by columns: 32 beta, 32 alpha |
| hyper-connection down + inject | `blk.N.hc_attn_down_inject.weight` and `hc_ffn_down_inject.weight` `[8192, 260]` | `hc_*_down.weight` `[8192, 256]` + `hc_*_inject.weight` `[8192, 4]` | split by columns: 256 down, 4 inject |
| full attention | `blk.N.attn_q.weight` `[2048, 8192]`, no `attn_gate` | `attn_q.weight` with Q and gate; `q_layout = "head"` already exists | verify the existing per-head `[q | gate]` split against a reference; likely no shape change |
| MTP | `blk.40.nextn.{enorm,hnorm,eh_proj}`, `blk.40.nextn.hc_head_*` | separate `qwen4exp-mtp.gguf` under `mtp.*` plus `blk.L.*` | alias the in-file block and split `eh_proj` into the two `mtp.fc_*` halves; skip the MTP block in the trunk loop |
| hidden size | metadata 2,048 | module-level `H = 2560` in `qwen4exp_ref.py` and `qwen4exp_gpu.py` | read H from the file and use it in the group RMS, mixers, PLE and GPU kernels; `qwen35moe_gpu` already sets `G.H` dynamically |
| model id | `general.name = Qwen4-35B-A3B` | `qwen4exp_cli.MODEL_IDS["qwen4exp"] = "qwen38-flash-next"`; `model_id(kv)` sees metadata only | widen the call to `model_id(kv, tensors=())`, pass `g.tensors` from `convert()` only (the generator reads the id already recorded in the pack), and identify Qwen4 by the `attn_qkv_gate` / in-file `nextn` markers; do not mislabel it as Flash-Next |
| tokenizer | `tokenizer.ggml.pre = qwen4` | `LightningTokenizer` hardcodes pixtral in at least one path | add the Qwen4 pre-tokenizer or prove the existing tokenizer on the file's own token table; pin token ids |
| reasoning | template accepts `reasoning_effort` `off/low/high/xhigh`, default high | `lightning_chat.render` passes only `enable_thinking` | plumb the parameter and its default through the Qwen4 backend; keep the generic API contract |
| vision/video | no mmproj/vision tensors in either downloaded file | server rejects image parts | text-only first; a separate multimodal artifact and encoder are later work |

The MTP block needs one extra correction: `qwen4exp_ref.Model` currently sets `self.L =
block_count`, so it would run block 40 as a 41st trunk layer. It must use
`block_count - kv.get("nextn_predict_layers", 0)` **only when the last block carries the in-file
`nextn` marker**, and otherwise keep `block_count` for Flash-Next, which has no
`nextn_predict_layers` key. Treat block 40 as the in-file head only in the marker case.

The existing `qwen4exp_gpu` head loader also looks for a separate `qwen4exp-mtp.gguf` next to the
model. Qwen4's head is inside the first shard, so `KINDI_MTP`/`KINDI_MTP_FILE` must not be the only
path: the engine needs an in-file alias path like the one `qwen35moe_gpu._split_eh_proj` uses.

## 4. Open questions and assumptions

These are the questions that change the plan, not routine implementation choices.

1. **Reference runtime.** Which pinned llama.cpp fork/revision supports Qwen4's `qwen4exp` QSA
   layout? The existing Flash-Next reference is not automatically a Qwen4 reference; the gate needs
   a fixed greedy run from a runtime that loads this exact file, or a vendor logits dump.
2. **Full payload hashes.** The header hashes above are not full-file SHA-256 values. Are the two
   shards complete and stable enough to record full hashes now, or should Q0 wait for the download
   to finish? The plan treats them as observed local files, not yet as a reproducible release pin.
3. **Hardware target.** `qwen4exp_gpu` is CUDA. This host's Arc A770 has no Qwen4 backend, so the
   first gate is CPU-reference or a separate NVIDIA host, not an Arc run. Is the intended first
   target an 8 GB NVIDIA card with CPU experts, or CPU-only?
4. **Scope of the first claim.** This plan assumes text-only, 2K-8K context, no MTP drafting and no
   vision. The 1M context, QSA long-context retrieval, MTP acceptance and images/video are separate
   gates. Confirm that ordering.
5. **Where the public name lives.** This page uses `qwen4-35b-a3b` as the provisional model id and
   `docs/QWEN4-35B-A3B-SUPPORT.md` as the planning page. A catalog/installer entry is deliberately
   not added before the gates pass.

If any answer changes the first target, change the gate row before writing engine code.

## 5. Execution plan

### Q0 - artifact and contract pin (current)

Target files: this page, `docs/ROADMAP.md`, `tests/test_qwen4_support.py` (new).

1. Finish the download and record full SHA-256 values, byte sizes and the license chain for both
   shards. Keep the model outside the repository; do not commit weights.
2. Keep the header inventory above as the contract: block pattern, tensor names/shapes, quant types,
   tokenizer pre-tokenizer and chat-template hash.
3. Add a header-only test fixture (a small synthetic GGUF or a serialized header summary) that checks
   the 41-block map, the 30/10/MTP split, H=2048, the three fused tensors plus the already-supported
   combined `attn_q`, the MTP aliases and that every tensor type is in `qwen4exp_quant`'s decoder
   table. The test must not require the 33 GB download.
4. Add the roadmap row and this page only. Do not add a catalog entry, installer asset or support
   matrix row.

Fast verification:

```bash
python -m pytest -q tests/test_qwen4_support.py
python -m pytest -q tests/test_agents_handoff.py tests/test_docs_links.py tests/test_project_memory.py
git diff --check
```

Gate: the synthetic header test passes and the real header can be reproduced by the same reader; no
payload hash or token is claimed yet.

### Q1 - layout adapter and a text-only CPU reference

Target files: `kindi/qwen4_layout.py` (new, one owner), `kindi/qwen4exp_ref.py`,
`kindi/qwen4exp_cli.py`, a small `tools/qwen4exp_cpu_check.py` (new),
`tests/test_qwen4_support.py`.

1. Parameterize H from `embedding_length`; remove the module-level 2560 assumption from the CPU
   reference. Keep `qwen35moe_gpu`'s dynamic-H pattern as the precedent.
2. Add `kindi/qwen4_layout.py` as the single owner of the fused names, split boundaries, trunk
   length and in-file MTP alias. It must be importable without torch so `fn_cpu` can use it too.
   Define one `Layout` profile with at least `hidden`, `block_count`, `trunk_layers`, `gdn_heads`,
   `q_layout`, a canonical-name-to-`(source, axis, start, stop)` alias table for the three fused
   tensors, and the block-40 `nextn`/`hc_head_*` map. `detect(kv, tensor_names)` returns it, or a
   Flash-Next profile when the in-file marker is absent. Expose narrow split views where possible;
   if a copy is needed, keep it per layer and release it after use. Ref, GPU and CPU server engines
   all consume this module rather than re-implementing the splits.
3. Set trunk `L = block_count - kv.get("nextn_predict_layers", 0)` only when the in-file marker is
   present; keep `L = block_count` for Flash-Next. Skip block 40 in `logits` only in the Qwen4
   branch. Alias block 40's `nextn.enorm/hnorm` and `hc_head_*` to the existing MTP names; split
   `eh_proj` exactly as `qwen35moe_gpu._split_eh_proj` does. The Q1 split fixture must assert the
   inferred boundary, but only Q2's reference comparison may mark the split order verified.
4. Add a CPU check that loads a short prompt with routed experts streamed through the existing
   `cpu_experts` hook rather than expanding all 256 experts to f32. It must print top-5 ids and the
   token list, not just "loaded".
5. Do not add a new public `Model` signature. Read the layout from the GGUF metadata/tensor names so
   a Flash-Next file keeps its current behavior.

Fast verification:

```bash
python -m pytest -q tests/test_qwen4_support.py
python -m compileall -q kindi
python tools/qwen4exp_cpu_check.py --model <SHARD-00001> --ids <FIXED-IDS> --cpu-experts
```

Gate: the split fixture matches the expected boundaries and the CPU check loads the real header and
produces finite top-5 logits. This is a load/forward smoke gate, not an exactness claim; the split
order remains unverified until Q2's reference comparison passes.

### Q2 - pinned greedy exactness and pack conversion

Target files: `kindi/qwen4exp_cli.py`, `kindi/qwen4exp_gen.py`, `kindi/fingerprint.py`,
`kindi/families.json`, `tests/test_qwen4_support.py`.

1. Add `qwen4-35b-a3b` as the model id. `qwen4exp_cli.model_id` currently receives metadata only,
   so change its interface to `model_id(kv, tensors=())` (or pass the `kindi/qwen4_layout.py`
   profile); `convert()` passes `[t[0] for t in g.tensors]`. The generator does not call `model_id`:
   it consumes the id recorded in the pack, so the pack manifest is the one place to change there.
   Identify Qwen4 by the `attn_qkv_gate` / in-file `nextn` markers, not by a filename guess.
2. Add a Qwen4 family profile so `kindi plan`/`kindi verify` classify the file as Qwen4, and keep
   Flash-Next's profile selectable. A file with the Qwen4 marker must never report the Flash-Next id.
3. Make `qwen4exp_cli.convert` write a pack pointing at the two shards, with the model id and source
   path; it already writes a JSON pack and does not copy the 33 GB payload.
4. Replace the Flash-Next hardcoded `DENSE_GB = 4.17` / `HEAD_GB = 0.82` reservation in
   `qwen4exp_gen.py` with a per-layout dense-byte figure measured from this file, so a small card is
   not refused by another model's reserve.
5. Record the fixed prompt, tokenizer ids, reference logits/tokens and the exact reference command
   in the page and in a reference file. Use the pinned runtime from Q0; a near-tie rule is allowed
   only if it is explicitly recorded, as the Flash-Next gate does.

Fast verification:

```bash
python -m kindi convert <SHARD-00001> --out <TEMP-PACK>
python -m pytest -q tests/test_qwen4_support.py tests/test_convert.py tests/test_plan.py
python -m pytest -q tests/test_chat_template.py
```

Gate: `kindi convert` recognizes the file, the pack carries the Qwen4 model id and shard sizes, and
the CPU reference is **4/4 greedy-exact** at 1K-2K against the pinned reference. No GPU or speed
claim yet.

**Q2b - QSA-exercising exactness.** The 1K-2K gate cannot exercise Qwen4's sparse attention:
`attention.indexer.top_k` is 2,048, so at those lengths the mask is not selective. Add a fixed
greedy 4K/8K prompt whose reference is produced by the same pinned runtime, and require
token-for-token agreement before any QSA support claim. If the reference runtime cannot run that
length, record QSA as unverified rather than inferring it from Q2.

### Q3 - CPU server path

Target files: `kindi/qwen4exp_gen.py`, `kindi/fn_cpu.py`, `kindi/server.py`,
`kindi/lightning_chat.py`, `kindi/lightning_tokenizer.py`, `tests/test_server.py`,
`tests/test_chat_template.py`.

1. Teach `fn_cpu` the shared `kindi/qwen4_layout.py` view: the three fused tensors, the combined
   `attn_q` layout, trunk `L=40` and in-file block 40. Confirm its decoders cover Qwen4's BF16, Q6_K,
   IQ4_XS and IQ4_NL tensors and fail loudly on any missing type. Without this, `qwen4exp_gen`
   selects `fn_cpu.Model` for a `qwen4exp` CPU server and it silently skips the fused tensors while
   running 41 layers. Add a one-token real-file smoke before any server claim.
2. Route the model id through the existing Qwen server and pass the template's reasoning-effort
   values (`off/low/high/xhigh`, default high) plus `preserve_thinking` where the API allows them.
   Read Qwen4's sampling defaults from `general.sampling` (temp 1.0, top_p 0.95, top_k 20) rather
   than inheriting Qwen3.8's constants.
3. Wire the `qwen4` pre-tokenizer; prove tokenization parity on the fixed prompt before comparing
   ids. A tokenizer mismatch is a gate failure, not a model-quality result.
4. Keep image parts rejected with a specific text-only error until Q7; do not silently drop them.
5. Check `/v1/models`, non-stream and stream completions, reasoning content, tool calls and a
   restart with prompt reuse. No speed or long-context claim.

Fast verification:

```bash
python -m kindi serve --pack <PACK> --host 127.0.0.1 --port 8093
curl -s http://127.0.0.1:8093/v1/models
python -m pytest -q tests/test_server.py tests/test_chat_template.py tests/test_tokenizer.py
```

Gate: `fn_cpu` runs a one-token real-file smoke through the shared layout, then the fixed prompt
answers text-only through the server. The model id is Qwen4 (not Flash-Next), sampling comes from
Qwen4's metadata, tool calls and reasoning fields follow the existing OpenAI contract, and an image
part gets a clear 400.

### Q4 - NVIDIA GPU exactness and memory envelope

Target files: `kindi/qwen4exp_gpu.py`, `kindi/qwen4exp_gen.py`, `kindi/place.py`,
`tests/test_intel_engine.py`-style fake-device tests, plus a hardware-gated test.

1. Bind the GPU path to the shared `kindi/qwen4_layout.py` splits and dynamic H; do not copy a
   second split implementation. The existing `qwen4exp_gpu` code reads the separate names in `_gdn`
   and its attention/head helpers.
2. Load block 40's dense and expert tensors as the MTP head; keep them off the trunk split and give
   the head the last card, matching the separate-head placement.
3. Compute dense bytes per layer from the file and use them for the layer split; do not inherit
   Flash-Next's 125B constants. Add a Qwen4 `place.py` row only after the measured dense bytes are
   known.
4. Compare GPU logits/tokens with the CPU reference on the fixed prompt. Keep the CPU-expert lane
   as the reference for a card that cannot hold all experts.
5. Record peak host RSS, PLE-table page/read behavior, expert reads and swap/OOM at 2K and 8K with
   the 11.5 GB PLE table left out of resident weights. The low-VRAM premise is not established by
   device bytes alone; a run that silently faults or swaps fails this gate.

Fast verification:

```bash
python -m pytest -q tests/test_qwen4_support.py tests/test_plan.py
python -m pytest -q tests/test_qwen4_gpu.py   # new fake-device + hardware-gated file
```

Gate: GPU and CPU agree token-for-token on the fixed prompt, the layer/expert placement respects
free VRAM, and the engine reports the Qwen4 model id and in-file MTP state. No speed claim.

### Q5 - long context and QSA

Target files: `kindi/qwen4exp_gpu.py`, `kindi/qwen4exp_gen.py`, context/KV tests.

1. Measure the actual KV/state envelope at 8K, 32K, 128K and the full 1,048,576 tokens; report host
   and device bytes separately, with the QSA indexer/top-k memory included.
2. Run retrieval prompts at each length and compare with the reference at short context. Record
   allocated versus requested context; never silently truncate.
3. Keep the default context conservative until the measurements support a larger one.

Fast verification:

```bash
python -m pytest -q tests/test_qwen4_support.py tests/test_cache_decisions.py
```

Gate: no truncation, measured memory at every claimed length, and a documented no-go where the
envelope does not fit. The 1M figure from the card is not a Kindi measurement.

### Q6 - MTP (optional)

Target files: `kindi/qwen4exp_ref.py`, `kindi/qwen4exp_gpu.py`, `kindi/qwen4exp_gen.py`,
MTP tests.

1. Alias `blk.40.nextn.*` and `hc_head_*` to the existing head names; verify `eh_proj` orientation
   and `hc_head` output mixer on the CPU before enabling drafts.
2. Treat drafting as acceptance-only until a verified loop exists; the Flash-Next evidence is that
   an acceptance rate alone is not a wall-clock speedup.

**2026-12-10 update (C host path only):** `kindi/qwen4moe_c.py` loads the converted head as layer 40
(its own experts on the host) and `Model.generate_spec` runs the draft/check/rollback loop. On the A770
the measured change is **+27.7%** (k = 2, 1.33 accepted drafts per pass, 5-id prompt) and **-12.1%**
(k = 2, 0.67 per pass, 25-id prompt), with the same tokens in each A/B; see
`docs/benchmarks/2026-12-10-i7-8086k-arc-a770-qwen4-c-host/`. The card engine's own loop and the
support claim are unchanged.

**2026-12-10 native engine wins (C host path):** the expert bridge reads once per phase instead of once
per matrix (2.359 -> 4.291 tok/s, +81.9%) and `output.weight` runs on the A770 through
`fm_set_head_hook` (4.575 -> 4.925, +7.7%); both A/Bs return the same eight ids, and the 12-thread
control is 0.188 tok/s.  Evidence: the same benchmark page.
3. Keep `KINDI_MTP=0`/plain decode exact and make the in-file head opt-in until its acceptance and
   exactness are measured.

Gate: plain output is unchanged with the head disabled; any drafting claim names acceptance and a
measured verifier.

### Q7 - multimodal (deferred)

The two downloaded files contain no vision tower or mmproj tensors. Text + images/video needs a
separate encoder artifact, a projector path, image/video tokenization and the server's image input
contract. It is not part of the first support claim; server image requests stay a named 400 until
this gate exists.

### Q8 - catalog, installer and support matrix (only after Q1-Q5)

Add the model id, URL, checksum, size, pack recipe and measured rows only after the gates above
pass. Until then the roadmap row and this page are the only entries, and no installer or catalog
row may imply support.

## 6. Acceptance matrix

| gate | artifact | required result | status |
|---|---|---|---|
| Q0 | two shards + header inventory | full SHA-256, 41-block map, quant/tokenizer/template inventory, pinned reference command | header inventory done; full hashes and reference open |
| Q1 | CPU reference | loads real header; finite top-5; fused splits and MTP skip tested | proposed |
| Q2 | pinned reference | 4/4 greedy-exact at 1K-2K, text-only, no MTP/vision | proposed |
| Q2b | QSA reference | 4K/8K greedy-exact where the 2,048-token top-k is active | proposed |
| Q3 | CPU server | `fn_cpu` one-token smoke, correct model id/sampling, stream/non-stream, reasoning/tools, prompt reuse; image 400 | proposed |
| Q4 | GPU | CPU/GPU token agreement, host-RAM/PLE/expert envelope and placement | proposed |
| Q5 | long context | no truncation; measured 8K-1M envelope and retrieval | proposed |
| Q6 | MTP | plain output unchanged; acceptance and verifier measured | deferred |
| Q7 | multimodal | separate encoder/projector; image/video contract | deferred |
| Q8 | release surfaces | catalog/installer/matrix only after Q1-Q5 | not started |

## 7. Fast verification commands

Run the currently implemented checks now:

```bash
python -m pytest -q tests/test_convert.py tests/test_plan.py tests/test_chat_template.py
python -m pytest -q tests/test_agents_handoff.py tests/test_docs_links.py tests/test_project_memory.py
python tools/project_memory.py --check
python -m compileall -q kindi
git diff --check
```

After Q0/Q1 exist, add the new unit and real-file checks:

```bash
python -m pytest -q tests/test_qwen4_support.py
python -m kindi convert <SHARD-00001> --out <TEMP-PACK>
python tools/qwen4exp_cpu_check.py --model <SHARD-00001> --ids <FIXED-IDS> --cpu-experts
python -m kindi verify --pack <TEMP-PACK>
python -m kindi serve --pack <TEMP-PACK> --host 127.0.0.1 --port 8093
```

The first two commands are allowed to fail with a named missing gate; a silent fallback to
Flash-Next or a generic "unsupported" message is a bug in this plan's implementation.
