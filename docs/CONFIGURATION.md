# Configuration

Kindi reads its settings in this order - later sources win:

1. built-in defaults;
2. a config file: `--config FILE`, else `$KINDI_CONFIG`, else `./kindi.conf`, else `~/.kindi/kindi.conf` (INI, one
   `[kindi]` section). Unknown keys are an error, so typos do not pass silently;
3. environment variables `KINDI_<KEY>` (for example `KINDI_PORT=9000`, `KINDI_API_KEY=...`);
4. command-line flags (`--pack`, `--state-dir`, `--ctx`, and for `serve`: `--host`, `--port`, `--api-key`, `--head`).

For the complete list, including the engine switches that have no config key, see the generated
[CONFIGURATION-REFERENCE.md](CONFIGURATION-REFERENCE.md).

`kindi info` prints the final values and the config source. It does not track the origin of each
individual value. The Docker image sets
`KINDI_PACK=/data/pack`, `KINDI_STATE_DIR=/data/state` and `KINDI_HOST=0.0.0.0`.

## Keys

### Paths

| key | default | |
|---|---|---|
| `pack` | `~/.kindi/pack` | the converted model (`kindi convert` writes it) and, optionally, `head_clusters.npz` |
| `state_dir` | `~/.kindi/state` | the kernel cache (`kernels/`), saved prompt openings (`openings/`) and the head mode set by `kindi head` |

Relative path values are resolved against the server process's current working directory, not against the directory containing the config file. Start the server from the intended directory, or use absolute paths (or `~/...`) in `pack`, `state_dir` and the corresponding `KINDI_*` environment variables.

The supported topology is one process per `state_dir`: `kindi serve` and `kindi chat` may both build a cache, but their opening/turn entries and LRU decisions are process-local. Writes are serialized by a best-effort cross-process lock, yet a shared root can still evict another process's entries; run each server with its own `--state-dir` (for example one per GPU). The session store has its own cross-process lock and keeps working independently.

### Server

| key | default | |
|---|---|---|
| `host` | `127.0.0.1` | address to listen on; `0.0.0.0` serves your network - then also set `api_key` |
| `port` | `8093` | |
| `api_key` | (empty) | if set, every `/v1` request needs `Authorization: Bearer <api_key>`; `/health` stays open for liveness but its queue, GPU, uptime and usage details need the same header. With no key, those details are available only on a loopback bind (`host=127.0.0.1`, `localhost` or `::1`); a non-loopback bind gets only liveness, version, model and context |
| `model_name` | `auto` | the model id `/v1/models` reports; `auto` takes it from the pack (the Bonsai ids are `bonsai2-2b`, `bonsai2-4b`, `bonsai2-9b` and `bonsai2-27b`; Nanbeige and Gemma packs use their own ids); clients may send any model name |
| `max_body_mb` | `16` | maximum HTTP request body in MiB; larger requests get `413` before the engine is touched |
| `queue_max` | `8` | requests allowed to wait behind the active one; further requests get `429` with `Retry-After: 1` |
| `rate_limit_per_min` | `0` | generation requests allowed per source address per fixed minute; further requests get `429` with `Retry-After`; `0` disables it. Health, metrics and model listing are exempt. Behind a reverse proxy, all clients share the proxy address |
| `log_json` | `0` | `1`: one JSON line per inference request on stdout (`request_id`, `status`, `duration_ms`, `queue_wait_ms`, token counts and `gen_tok_s`); the response also carries `X-Request-ID` |
| `turbo` | `0` | `1`: the settings measured faster whose output is not bit-identical; [TURBO.md](TURBO.md) lists each one with its speed and its output change. `kindi serve --turbo` and `KINDI_TURBO=1` do the same; a setting's own environment variable still wins |

### Engine

| key | default | |
|---|---|---|
| `ctx` | `24576` | context length in tokens (prompt + answer). For GPU memory, see the notes below the table |
| `slots` | `1` | requests written at the same time (`kindi serve --slots N`, `KINDI_SLOTS=N`, at most 8). Each slot is one conversation with its own K/V cache, recurrent state and prompt cache. On the plan engine one batched pass writes one token for every slot that is writing, so the weight reads are shared; that path needs one card with the tensor-core plans (`KINDI_TC=1`, and `KINDI_TP=1` for the 2B, 4B and 9B). On the CPU and Arc engines each slot has its own engine and state, and a batched pass steps each writing slot under the shared slot lock (KV state copies hold the same lock); those engines duplicate the model in RAM/card memory per slot, so size memory for `slots` copies. Each slot's greedy output is the same as when it runs alone. The context fit gives every slot the same context. Speculative decoding (drafting: `KINDI_SPEC`, the MTP head, DSpine) is off with more than one slot; the log says so. The default is one slot, and nothing sets more by itself: the installer leaves it at 1. On an engine without decode slots, the server writes one log line that it ignores the setting |
| `draft_model` | (empty) | dense Llama-family files: a smaller GGUF of the same vocabulary for lossless speculative decoding; empty turns it off |
| `draft_k` | `4` | dense speculative decoding: drafted tokens per round |
| `lora` | (empty) | LoRA adapter for the dense Ternary-Bonsai models: a PEFT folder (`adapter_config.json` + `adapter_model.safetensors`), an `.npz` with GGUF tensor names, or the 16-character hash of one already converted into the pack (`PACK/lora/<hash>/`). `kindi --lora FOLDER serve`, `--lora`, `KINDI_LORA`. The A rows are folded into the activation rotation at conversion, so no rotation runs per token, and `ssm_alpha`/`ssm_beta` adapters are merged into the fp32 weights (zero cost per token). Embeddings and the output head are not adapted. Needs the plain single-card GPU engine: the plan engine (`KINDI_TP=1`, the default for the 2B/4B/9B on one card), the tandem engine and the CPU engine refuse it with a message, so set `KINDI_TP=0`. The converted adapter is part of the prompt-cache fingerprint |
| `head` | `exact` | `exact` = full output head (token-exact with llama.cpp); `fast` = shortlist head (needs `kindi fast-head`). `kindi head exact\|fast` overrides it at run time |
| `mmproj_place` | `ram` | Where the vision projector (`mmproj-*.gguf`, the separate vision tower of a multimodal model such as Bonsai 2.5 27B, ~600-930 MB) is held: `ram` keeps it in host RAM so the card stays with the language model and its K/V cache, `vram` accounts it against the card, `auto` resolves to `ram` (the projector is off the decode path). `KINDI_MMPROJ_PLACE`, `kindi mmproj PATH --place ram` prices the file and holds it. No Kindi build implements the vision encoder yet, so image requests are refused with a 400 and this key only decides where the weights would live. `kindi mmproj FILE --record PACK` records the projector's size in the pack manifest, and `kindi plan` and `/health` both report the decision from it: with `ram` the planner names the card memory kept (the projector is not in its budget), with `vram` it adds those bytes to the reserve, so the split sees the card the projector actually leaves |
| `fast_clusters` | `256` | clusters the fast head scores exactly (of 1,024). Fewer is faster and less exact (see the notes below the table) |
| `tandem_vram_mb` | `0` | ceiling in MiB for the GPU side of a CPU+GPU tandem split; `0` = no explicit ceiling. The planner uses `min(free - reserve, tandem_vram_mb)`, so a 6 GiB P106-100 can use `6144` and a display card can keep a lower barrier (`KINDI_TANDEM_VRAM_MB` is the same setting) |
| `tandem_reserve_mb` | `512` | free card memory the tandem planner leaves for the display, driver and allocation noise. `KINDI_TANDEM_RESERVE_MB` is the same setting; lower it only when the card is dedicated |
| `kv_cache` | `auto` | AH-Nanbeige4.3-33B only: the K/V cache, `auto`, `f16` or `q8_0` (`KINDI_KV_CACHE=q8_0`). `q8_0` keeps K and V as int8 with an fp16 scale for each 32 values: half the memory (64K tokens: about 6.6 GiB instead of 13 GiB), so the 33B gets a 64K context on one 24 GB card. Needs compute capability 6.1 or later. `auto` uses `f16` when the model and its f16 cache fit on the cards at `ctx`, and `q8_0` when they do not. `kindi verify` checks `q8_0` against llama.cpp: the tokens that agree with the f16 reference must be at least as many as llama.cpp's own q8_0 cache keeps (on 2x RTX 3080: Kindi 475, llama.cpp 471, of 586) |

Notes:

- `tandem_vram_mb` / `tandem_reserve_mb`: the dense tandem planner's ceiling and headroom. `auto` and `rate` fit the CPU/GPU split to the resulting budget; a ceiling below the full model forces a split even when the card currently has more free memory. For example, `--ctx 24576 --vram-budget-mib 6144 --vram-reserve-mib 512` plans for a 6 GiB P106-100, while `--vram-budget-mib 7168` leaves 1 GiB of an 8 GiB display card unused. The command-line flags are `--vram-budget-mib` and `--vram-reserve-mib` on `plan`, `verify`, `bench`, `calibrate`, `serve`, `chat` and `autotune`; the two config keys are the persistent form. A card's live free figure still wins when it is lower than the ceiling.
- `ctx`: GPU memory is ~12 KiB per token for the fp16 K/V cache, on top of ~570 MB for weights and buffers.
- `KINDI_KV=q8_0` (environment, not a config key): the plain engine keeps its K/V cache in q8_0 instead of fp16 (~half the per-token memory, the plan engine's kernels and arithmetic). The prompt is then fed one token per call (the chunked prompt path needs the fp16 cache), and the cache is lossy against the fp16 references, so a q8 run does not reproduce a fp16 `kindi verify`. The tandem's plain GPU owner always uses q8_0, so an offloaded layer frees its K/V as well as its weights. The Arc step's host-attention path accepts the same variable (`f16` default, `q8_0` = int8 plus one fp16 scale per 32 values, and `k8v4` = q8_0 K plus symmetric 4-bit V, which also needs `KINDI_KV_EXPERIMENTAL=1` like the CUDA mode). `KINDI_INTEL_ATTN=1` is refused with either quantized mode because the device attention kernels read f16. Measured on the A770 27B: at 8,192 context f16 512 MiB / 222.747 ms/step, q8_0 272 MiB / 229.532, k8v4 208 MiB / 228.123; all three produce the same 16 tokens. k8v4 is 40.6% of the f16 cache and remains lossy. The CPU engine reads the same variable: `f16` is the default and `q8_0` stores one int8 row plus one fp16 scale per 32 values for each position and K/V head. The single-token, per-layer and batched paths read both layouts. On the 27B the CPU cache is 34 KiB/token instead of 64 KiB: 68/272/1,088/2,176 MiB of K/V at 2K/8K/32K/64K, against 128/512/2,048/4,096 MiB f16. Evidence `docs/benchmarks/2026-11-30-i7-8086k-27b-cpu-q8-kv/`.
- `ctx`: 24,576 leaves ~115 MB of the K420's 980 MB free. Lower it if something else needs the card.
- `fast_clusters`: 128 clusters found the full head's top token 98.1 % of the time, 256 clusters 99.4 %.

### Prompt cache

| key | default | |
|---|---|---|
| `checkpoint_every` | `256` | interval between recurrent-state checkpoints (host RAM, ~19 MB each). Smaller = less to read again after a change, more RAM |
| `prefix_max` | `8` | saved openings kept on disk (each ~12 KiB per token + 19 MB; ~80 MB for a 5,000-token opening) |
| `opening_disk_mb` | `4096` | total disk budget for saved openings, in MiB; `0` = unlimited. The least recently used opening is dropped when the budget is exceeded. A single opening larger than the whole budget is not saved |
| `prefix_min` | `512` | the shortest opening that Kindi saves |
| `park_max` | `3` | other conversations kept in host RAM (each: its checkpoints + its K/V cache) |
| `checkpoint_budget_mb` | `0` | host RAM for the checkpoints and the parked conversations; `0` = 20 % of the RAM. When the cache is full, Kindi drops copies in this order: the checkpoints that only a parked conversation holds, the oldest checkpoints of the active conversation, then whole parked conversations (the oldest first) |
| `turn_save` | `1` | save the state at the end of each turn to disk, in the background, so that after a restart a conversation resumes where its last turn ended. This applies to the dense Runner path; served and native backends (Nanbeige, Lightning, Flash-Next/Qwen, KQ, Inkling and native Gemma) do not persist turns yet and report `saved_turns=false`. `saved_turns` is a backend capability, not the value of this key: it can be true while `turn_save=0`. `0` = off. A save that fails removes its temporary copy, and a restart removes one that a stopped process left |
| `turn_keep` | `4` | saved turns: the number of conversations kept on disk (the newest turn of each) |
| `turn_disk_mb` | `4096` | saved turns: the disk space that they can use. The K/V rows are in blocks of 1,024 tokens that the turns of one conversation share, so a new turn writes only its new rows and its recurrent state |
| `turn_min` | `64` | saved turns: the shortest conversation that Kindi saves (tokens) |

### Chat sessions

| key | default | |
|---|---|---|
| `session_max` | `0` | maximum number of chat sessions kept in `state_dir/sessions`; `0` = unlimited. A create that would exceed it gets HTTP `507` with an `insufficient_storage` envelope, and nothing is written |
| `session_disk_mb` | `0` | total disk budget for the session JSON files, in MiB; `0` = unlimited. A record that alone exceeds the budget gets HTTP `413`; a write that would put the store over its budget gets `507`. An update that shrinks an existing record is still allowed at the cap. Nothing is deleted automatically. The server logs a warning for a non-loopback bind when both limits are unlimited |

The two budgets live at the store's single write boundary, so they cover `POST /sessions`, `kindi sessions import`, and `kindi chat` recordings/appends alike. `kindi sessions prune` remains the explicit retention action; a full store refuses new writes instead of silently deleting protected or recent sessions.
The byte count includes crash-left `*.tmp` files in the store directory; normal failed writes remove their temp, but a killed process can leave one until an operator removes it.

### API for agent harnesses

| endpoint | |
|---|---|
| `GET /v1/models` | the model and its real context: `context_length`, `max_model_len`, `max_context_length` and `meta.n_ctx` |
| `POST /v1/tokenize` (also `/tokenize`) | `{"content": text}` counts plain text. `{"messages": [...], "tools": [...]}` counts the whole chat prompt, as the chat endpoint builds it. The answer is `count`, `tokens`, `max_model_len` and `fits` |
| `POST /v1/detokenize` (also `/detokenize`) | `{"tokens": [...]}` gives the text (`prompt` and `content`) |
| `GET /sessions?status=&tag=` | summaries of the host-only chat sessions in `state_dir/sessions`, newest first |
| `POST /sessions` | create a session from `{"title", "messages": [{"role", "content"}], "tags", "status", "protected"}`; returns the full record (`201`). A configured `session_max`/`session_disk_mb` budget refuses with `507` (full store) or `413` (one record larger than the budget) |
| `GET /sessions/<id>` | the full session record, messages included; `GET /sessions/<id>/export` is raw markdown |
| `POST /sessions/<id>/status`, `/tags`, `/read` | triage status, add a tag, or clear unread; all return the updated summary |
| `POST /v1/chat/completions` with `"dry_run": true` | the exact `usage.prompt_tokens` and `fits`, without generation |
| `POST /v1/responses` | OpenAI Responses API shape over the same chat path, including `stream: true`; stateless, so `previous_response_id`/`store` are refused rather than ignored |
| `response_format` on `/v1/chat/completions` | `json_object`, `json_schema` and `grammar` (GBNF) constrain the reply while it is written, so it parses by construction. Supported on the dense Qwen3.5/Bonsai and Gemma 4 engines; the other engines, and a request that also sends `tools`, get HTTP 400 naming `response_format`. A recursive grammar is refused unless `KINDI_GBNF_MAX_DEPTH=N` opts into a bounded unroll |

A prompt that does not fit gets HTTP 400 at once, also while another request uses the engine. The body is
`{"error": {"code": "context_length_exceeded", "type": "invalid_request_error", "message": "This model's maximum
context length is ..."}}`, OpenAI's wording, so that litellm and the OpenAI SDKs report a context-window error and
the harness shortens the conversation. Note: harnesses that use litellm (terminus-2, hermes) do not read
`/v1/models`. Give them the window yourself (for example harbor's `model_info` with `max_input_tokens`), or they
assume a much larger one.

While a stream waits for the engine or reads a long prompt, Kindi sends an SSE comment every 10 s
(`KINDI_KEEPALIVE_S`, a positive number of seconds up to 3600; `serve` refuses a zero, a
negative, a non-numeric or larger value naming the variable. The ceiling rejects an absurd value, not
every client's idle deadline: a client with a shorter timeout needs a shorter interval): `: kindi progress {"phase": "queued"}`, then `{"phase": "reading prompt", "read": ...,
"to_read": ..., ...}`. SSE clients ignore comments. A non-streaming request can send `"kindi_keepalive": true` (or
the header `X-Kindi-Keepalive: 1`) to get a space every 10 s before its JSON answer. JSON allows the spaces, but
the status is then 200 before the answer is known, so an error comes as an `{"error": ...}` body with status 200.

### Generation defaults

Used when a request does not set them: `max_tokens` (`1024`), `temperature` (`0.7`; `0` = greedy), `top_p`
(`0.8`), `top_k` (`20`). These are the model publisher's recommended non-thinking settings.

`presence_penalty` (`0`; -2..2) is OpenAI's additive presence penalty: the logit of every token already in the
prompt or the reply is lowered by that value once, however often it appears there. The Bonsai backends apply it;
Gemma 4 and Nanbeige do not. `sampling_profile = publisher` fills the sampling values that the user did not set
explicitly from the Bonsai publisher's profile: non-thinking 0.7 / 0.8 / 20 with presence 1.5; thinking 1.0 /
0.95 / 20 with presence 1.0 and an 8192-token default output. For **Bonsai 2.5 27B** (`bonsai2.5-27b`) the
profile is the 2.5 card's full set: thinking 1.0 / 0.95 / 20 with presence 0.0, instruct 0.7 / 0.80 / 20 with
presence 1.5, and `min_p` 0 with `repeat_penalty` 1.0 in both. The default (`default`) keeps the values above.

Off by default: `min_p` (`0`) and `repeat_penalty` (`1.0`), with `repeat_last_n` (`64`; `-1` = the full context).
They work as in llama.cpp. When `repeat_penalty` is not 1.0, the output is not token-exact with the greedy output,
and Kindi does not use speculative drafts for that request. The Bonsai models use them. The Gemma 4 and Nanbeige backends
do not use them yet.

### Output controls and model-specific keys

| key | default | |
|---|---|---|
| `repeat_stop` | `0` | `1` stops a reply caught in a repeating loop. A loop while thinking closes the thinking block early and lets the model answer |
| `lookup` | `5` | Nanbeige prompt-lookup drafting, up to this many tokens per check; `0` turns it off |
| `mtp_head` | (empty) | Nanbeige MTP head file, a draft source for `kindi serve` only (the registry gateway and `kindi verify`/`bench` are non-drafting); empty = none |
| `reasoning_effort` | (empty) | 27B template: `xhigh`, `high`, `medium` or `low`; empty = the template default (`xhigh`). The 2.5 card does not support `low` (the model behaves close to `xhigh`), so `low` renders the `xhigh` instruction; `high` is accepted as the same alias, and any other name is a 400 naming `param: reasoning_effort` |
| `sampling_profile` | `default` | `default` or `publisher`; the publisher profile is described above |

## Environment variables for the engine

These variables have no config key. Use them to test or to compare. The generated reference also lists every
`KINDI_*` read in the code, including the tensor-core and speculative-decoding switches (`KINDI_TC`, `KINDI_SPEC`
and the rest).

| variable | default | |
|---|---|---|
| `KINDI_DEVICE` | `gpu` | `cpu` = the CPU engine (2B, 4B, 9B, 27B and the 2.5 27B, which is slower than a card and needs the pack in host RAM; `docs/CPU-SUPPORT.md`). `intel` = the Arc decode engine for the dense Bonsai 2.5 27B, including the `kindi serve`/prompt-cache path (`docs/INTEL-ARC.md`); its saved cache needs f16 K/V, resident/device attention keeps a host mirror, and the smaller packs remain `intel-step` probes. Kindi also uses the CPU engine when CuPy is not installed |
| `KINDI_INTEL_DEVICES` | `0` | the one Arc device index used by `KINDI_DEVICE=intel`; multiple indices are refused because the server path is single-card |
| `KINDI_INTEL_DEVICE_NAME` | (auto) | a device-name hint passed to the OpenCL picker for `KINDI_DEVICE=intel` when more than one eligible device is visible |
| `KINDI_INTEL_SERVER_RESIDENT` | `1` | `KINDI_DEVICE=intel`: run the resident layer loop on the server path with a host K/V mirror; `0` keeps the old host-attention path for A/B. Resident requires f16 K/V and the device gates/delta (the defaults); the mirror is read at checkpoints/saves and written on restore, not per token. On the A770 27B the A/B is 5.59 -> 15.68 tok/s decode and 3.606 -> 1.737 s cold TTFT; `docs/benchmarks/2026-12-07-i7-8086k-arc-a770-server-resident/` |
| `KINDI_INTEL_FUSE` | `1` | resident path: `1` fuses each resident small-kernel pair (`norm_fold`, `silu_fold`, `gdn_mix_fold`) into one launch, `0` keeps the split `rms_sum`/`fold_sign`/`silu_mul`/`gdn_mix` pairs for A/B. It has no effect on the host-attention path (`KINDI_INTEL_SERVER_RESIDENT=0`); the resident server path uses it. The paired A770 27B run saves 4.212 ms/token and 241 enqueues; `docs/benchmarks/2026-12-05-i7-8086k-arc-a770-resident-fusions/` |
| `KINDI_INTEL_PREFILL` | `0` | `KINDI_DEVICE=intel`: `1` lets `cache.Runner` send prompt chunks through the token-axis `ArcEngine.feed_batch` (up to 16 rows). It is off by default because the host-state chunk measured 3.1 s against 0.5 s for the resident loop on an 8-token 27B prompt; direct `feed_batch` calls always use it. f16 K/V only; `docs/development/ARC-PREFILL-20261209.md` |
| `KINDI_CPU_CACHE` | `~/.cache/kindi` | the folder for the built CPU library; the file is keyed by host CPU and compiler (`libkcpu-<key>.so`) |
| `KINDI_TP` | (auto) | `1` = the plan engine (the default for every model it supports: 1.5-1.9x the single-card engine on the measured card), `0` = the single-card engine |
| `KINDI_TP_SPLIT` | `equal` | Two-card plan: `auto` gives each card a share of GDN groups, attention heads, FFN blocks and output-head rows from its free VRAM (after a 512 MiB reserve; aligned to the pack's Hadamard block, so on the 27B the GDN and attention splits stay equal while FFN and head move). `equal` keeps the historical 50/50 layout. The 10% deadband keeps equal-capacity cards equal under `auto`. The installer selects `auto` for a pair of unequal-capacity cards (for example 6 GB + 8 GB), while equal-capacity pairs retain `equal` |
| `KINDI_CARDS` | (all, at most 2) | the number of cards for the plan engine |
| `KINDI_TP_SPLIT` | `auto` | two cards: when the halves do not leave room for the context on the card with less free memory, `auto` gives the other card a larger part of the FFN and of the output head, so both cards have the same room for the context. That card then does more of the work, so the halves stay whenever they fit. `even` = the halves; a number (0.1 to 0.9) = card 0's part |
| `KINDI_CHUNK` | `256` | prompt tokens per chunk; `0` = one token at a time. The default is `128` on Kepler (sm_30) |
| `KINDI_CHUNK_MIN` | `32` | the smallest part of a prompt that goes through a chunk |
| `KINDI_CHUNK_Q8` | `1` | sm_61 and later: int8 activations in the chunk products (dp4a). `0` = fp32 |
| `KINDI_CHUNK_TILE` | (auto) | `128` = the 128 x 128 tile for the 2-bit chunk products |
| `KINDI_CHUNK_ATT` | `flash` | `exact` = chunk attention with the same arithmetic as one token at a time (slower) |
| `KINDI_G5L` | `1` | sm_61 and later: the 5-trit lane-per-byte GEMV; `0` = one row per thread |
| `KINDI_DENSE_SPACING` | `256` | the spacing of the dense checkpoints in an agent opening; `0` = none |
| `KINDI_MTP_MODE` | `q40` | the Arc MTP head's compute mode: `q40` = the stored Q4_0 sidecar dequantized to float32 rows (the token-identity path), `i8` = the same sidecar requantized once at load into resident int8 codes with one fp32 scale per row (about 1 byte per weight instead of 4). The sidecar file is the same in both modes; `i8` is lossy (its row lands in a tolerance band, not token identity) and has not been through the live gate, so `q40` stays the default. `kindi.intel_mtp.open_head` reads it; no serving path drafts |
| `KINDI_MEM_RESERVE_MB` | `96` (`32` for the plan engine) | GPU memory that the context fit keeps free |
| `KINDI_FD` | `0` (`1` with drafting) | `1` = the split flash-decode attention of the 27B on one card (with `KINDI_TC=1`). When drafting is on (`KINDI_SPEC` set) with `KINDI_TC=1` and `KINDI_FD` is not set, Kindi uses `1`: with `0`, a drafted answer can differ from plain decoding at near-ties |
| `KINDI_TC_DP4A` | `0` | `1` = the Pascal dp4a kernels of the `KINDI_TC=1` path (tcp.cu) on a newer card, for tests. On sm_61 they are always used |
| `KINDI_D1` | `0` (`1` on Pascal) | `1` = the one-pass RMS fold (Hadamard block 512 or 1024, with `KINDI_TC=1`) |
| `KINDI_TC_HP` | `0` | `1` = the `KINDI_TC=1` products take two int8 rows per token (about 14 bits of activation precision instead of 8), at most 4 tokens per pass. The 8-bit products move the logits by up to about 0.15 from the default path, which changes the token at near-ties (#31) |
| `KINDI_ATT_TC` | `0` | `1` = the attention of the prompt chunks on the tensor cores (sm_80 and later, with `KINDI_TC=1`) |
| `KINDI_CKPT_VRAM` | `0` | `1` = checkpoints in card memory; the copy to the host waits until the server is idle (one card). A saved turn takes its boundary checkpoint from the slot, finishing that copy when it is queued |
| `KINDI_CKPT_PINNED` | `1` under WSL2, else `0` | `1` = the host copies of the checkpoints are in pinned memory. Under Windows (WDDM), this makes the first token faster. A copy that cannot get pinned memory falls back to a pageable one and is counted by `kindi_ckpt_pinned_fallback_total` in `/metrics` |
| `KINDI_HOST_RAM_CHECK` | `1` | before the weights of a card load, the plan engine stops when the free host RAM is too small. `0` = no check |
| `KINDI_BLOCKING_SYNC` | `1` | the host thread sleeps while it waits for the card, and does not use a CPU core. `0` = it waits in a loop (the driver default) |
| `KINDI_PREWARM_GRAMMAR` | `1` | `kindi serve` builds the served structured-output vocabulary index and trie (dense, Gemma 4, Lightning, Nanbeige) in a background thread after the engine loads, so the first `json_schema` or `grammar` request does not pay the cold build. `0` = lazy build on the first constrained request |
| `KINDI_MASK_CACHE_MB` | `64` | the byte budget (MiB) of a grammar's per-state allowed-id cache. A broad mask on the 2B vocabulary is 248,320 int64 ids (~2 MB), so the cache is a bounded LRU: the recurring states of a long constrained generation stay and the churn is evicted. `0` = no caching (every token recomputes its mask) |
| `KINDI_LLAMACPP_BASE_URL` | `http://127.0.0.1:8080` | the llama.cpp proxy backend (the generic fallback for models no specific adapter serves): the `llama-server` base URL it forwards `/completion` requests to |
| `KINDI_LLAMACPP_API_KEY` | (unset) | the bearer token sent to that `llama-server` (`--api-key`), when it has one |
| `KINDI_FN_CPUS` | physical cores | CPU list for Flash-Next inference. For example, `0-19,40-59` selects those logical CPU IDs. |
| `KINDI_FNCPU_CHUNK` | `1024` | Tokens per Flash-Next CPU prefill chunk, from 1 to 4,096. Larger chunks compile with more CPU scratch capacity. |
| `KINDI_FNCPU_WARM_PLE` | `bg` | Warms the 28.8 GB per-layer embedding table into the page cache when RAM allows: `bg` in the background while serving, `1` before serving, `0` off. |
| `KINDI_QXG_PROFILE` | `1` | The 0.8 Flash-Next prompt-read profile, used on one Ampere or newer card with page-locked experts (`KINDI_QXG_PIN=1`). It sets the upload, ring, staging, expert-batch and selected-key attention settings by prompt length and fits the expert batch to the free card memory. In fast mode it also uses fp16 prompt GEMMs, the fused prompt kernels and causal key limits. `0` turns it off. A variable set in the environment overrides the profile's value. |
| `KINDI_LT_ADAPT_PREFILL` | `1` | `0` keeps Lightning at 512-token chunks. On, Lightning batches up to 1,024 prompt tokens on eligible cards that normally use 512. It reuses GPU scratch and preserves attention tile boundaries and single-token tails. Set a fixed `KINDI_LT_CHUNK` to override the adaptive path. |
| `KINDI_QXG_WIN_FREE` | auto | `1` releases Flash-Next verification graphs before prompt prefill. `0` keeps them resident. The automatic policy releases them unless it can retain them for a short staged MTP read. |
| `KINDI_FN_DRAFT_K` | `2` | Maximum Flash-Next tokens proposed by the MTP head before target verification. |
| `KINDI_FN_DRAFT_CACHE` | `0` | `1` keeps one pair of Flash-Next target and MTP prompt states in VRAM. An exact append can reuse completed prefill chunks, then rereads the previous partial chunk with the new suffix. |
| `KINDI_CKPT_STREAM` | `1` with decode slots, else `0` | `1` = the prompt cache copies the recurrent state (checkpoints, parked conversations, saved turns) on a side stream into pinned host memory, so that another slot's pass does not wait for the copy. Without slots it is a speed option for hosts with RAM to spare: the copies are about 10% faster (27B on a PCIe x1 link), but pinned memory then holds up to the whole checkpoint budget (`checkpoint_budget_mb`, default 20% of the RAM) |
| `KINDI_SLOTS_ROWS` | `1` | decode slots: `0` = the batched pass launches the per-token kernels once per slot (slower; for tests) |
| `KINDI_SLOTS_WAIT_MS` | `2` | decode slots: how long a writing slot waits for the others to hand in their tokens before a pass runs without them |
| `KINDI_DENSE_FUSE` | `1` | `0` turns off the fused recurrent and attention kernel launches in the single-card Bonsai engine. The GTX 1080 replay verified exact generated tokens and final logits on 2B, 4B and 9B. |
