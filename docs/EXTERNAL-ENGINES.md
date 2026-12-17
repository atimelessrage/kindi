# Prior art: what llama.cpp v1.0.0, Strata 0.2.13 and tandem.cpp (2026-11-11) change for Kindi

Reviewed 2026-11-14, with ik_llama.cpp added 2026-11-29. Three external engines moved in one week;
this page records what each one changed, what we take from it, and what we deliberately leave. The
work items it creates are in [ROADMAP.md](ROADMAP.md) under "Prior-art follow-ups (2026-11-14)" and
"ik_llama.cpp follow-ups (2026-11-29)"; this page is the evidence.

Sources, as read on 2026-11-14 (numbers in this page are **theirs**, not ours):

| project | release | what it is |
|---|---|---|
| [llama.cpp v1.0.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.0.0) | 2026-11-13 (ggml 1.0.0) | the reference implementation of the formats we convert from; v1.0.0 prunes the deprecated API and lands FP8 K/V, a MoE expert cache with a CPU share, and MTP/NextN in the public header |
| [Strata 0.2.13](https://github.com/Niko1221/Strata/releases/tag/v0.2.13) | 2026-11-09 | a packaged multi-engine distribution (CUDA/HIP/SYCL/Metal) with per-card tuned defaults; runs the same Bonsai-class ternary models we do |
| [tandem.cpp](https://github.com/ewhacc/tandem.cpp) | update 2026-11-11, base llama.cpp `f5222f25c` | a patch set that keeps MoE experts in host RAM and splits *missed* experts between CPU compute and GPU upload by a **measured** CPU/PCIe ratio; this is the design our tandem-scheduler goal names |

## What we take

| # | learning | source | verdict for Kindi |
|---|---|---|---|
| 1 | The CPU/GPU split follows **measured** CPU speed vs PCIe upload speed (tandem.cpp uses factor 2.25 versus Strata's 1.85; +2.7% on one CPU), not a fixed byte budget | tandem.cpp | **adopt** — our `auto` planner is capacity-only and `gdn:16` is hand-picked |
| 2 | Tuning is **calibrated once per machine+model+build and cached** (`~/.cache/tandem/<key>.json`; 1-2 min on first start, reused after; `--calibrate` redoes it) | tandem.cpp | **adopt** — we re-tune 5-trit kernel shapes at every start and throw the result away |
| 3 | Quality of a lossy change is measured as **teacher-forced KL divergence + same-top-token share + PPL ratio** against the same build with the feature off, at 8-token batches | tandem.cpp quality table | **adopt** — our only evidence for `k8v4` is "2 of 4 prompts differ", which cannot rank two lossy formats |
| 4 | A same prompt must give the **same answer on every run**: Strata replaced oneMKL's bf16 matmul on Arc with a fixed-order kernel because results varied between launches (50/50 identical afterwards, against 3-5 differences in 5 runs before) | Strata 0.2.13 | **adopt as a test** — we assert exactness against llama.cpp but never run-to-run determinism |
| 5 | A launcher that prints **the plan, one reason per choice, a dry run and `--assume-vram-gib/--assume-ram-gib/--assume-cores`** for hardware you do not own | tandem.cpp | **done 2026-11-14** (`kindi plan`; ROADMAP prior-art #5 carries the gate record) |
| 6 | Checkpoints are **reference-counted instead of deep-copied** (server-side context slots) | llama.cpp v1.0.0 | **partly already done** — our checkpoints copy only the recurrent state (K/V is position-indexed and stays live). The copies that remain are parked conversations and saved openings, which *do* duplicate a shared prefix per session |
| 7 | MoE cache as a first-class engine feature: `moe_cache_size`, `moe_cache_cpu_share`, LRFU/ClassLRU replacement, missed experts computed on the CPU, no CPU wait on cache hits | llama.cpp v1.0.0 (+ tandem.cpp's split on top) | **adopt the semantics, not the code** — our MoE row is design-only; this is the reference to match when a backend lands |
| 8 | FP8 E4M3 K/V cache with optional **static per-tensor scales** (`-ctk/-ctv f8_e4m3`); 8 bits per value against q8_0's 8.5, wider dynamic range, hardware conversion on Ada+ | llama.cpp v1.0.0 | **measure** — 6% smaller than our q8_0 for a possibly better distribution; our FP8 kernels and `KINDI_KV` plumbing already exist |
| 9 | Thread defaults count **physical cores inside the process's CPU set**, not `os.cpu_count()` (a 6c/12t CPU or an E-core host otherwise gets ~half or double) | tandem.cpp | **adopt** — our CPU half defaults to `os.cpu_count()` |
| 10 | Host-side copies use **huge pages when RAM allows** (a fragmented host lost up to 30%) | tandem.cpp | **note for the MoE/expert-cache work** — nothing in the dense tandem copies weights per token |
| 11 | Windows gets an **unbuffered model load** mirroring the Linux DirectIO path | llama.cpp v1.0.0 | **measure later** — we already drop the page cache per chunk on Linux (`posix_fadvise`), nothing on Windows |

## ik_llama.cpp (2026-11-29)

A user-supplied summary of [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) proposed nine
mechanisms. Each was checked against this tree and against the upstream README, `docs/parameters.md`,
`examples/quantize/quantize.cpp` and `examples/imatrix/README.md`, read on 2026-11-29. Three are
worth work, two are already present in a different form, and the rest do not fit Kindi's formats or
placement model. The follow-ups are in [ROADMAP.md](ROADMAP.md#ik_llamacpp-follow-ups-2026-11-29).

| # | ik_llama.cpp mechanism | what Kindi already has | verdict |
|---|---|---|---|
| 1 | `--custom-q "regex=type,..."` ordered regex rules plus `--dry-run` to print the resolved per-tensor types and sizes | `kindi/inkling2_quant.py` has three fixed presets (`nvfp4`, `iq2_m`, `iq2_xxs`) and assigns IQ2_XS to two gate-up ranges, IQ2_XXS elsewhere, Q4_0 to attention/output and Q8_0 to loop control. There is no declarative rule list, no dry-run report and no generic mixed-quant path; `kindi convert` is ternary-pack-only. | **adopt as a profile layer** - keep the format-specific encoders, add ordered rules with a default and record the resolved type per tensor in the output. |
| 2 | `--imatrix` with real or `--estimate-imatrix`/`--analytical-imatrix` importance data | `inkling2_quant.py` already loads an IKIMAT1 matrix and uses it for the IQ2 encoders; the engine can collect one (`ik_imatrix_start`/`stop_and_save`). There is no generic imatrix input and no analytical estimator. | **adopt for the same profile layer** - calibrate which tensors the rules keep high; do not add a second estimator until a real imatrix shows the gate. |
| 3 | Trellis `IQ1_KT`-`IQ4_KT` and Gyro Trellis `TQ2_T`/`TQK6`/`TQK7`/`TQP5`-`TQP7` | No trellis codec. The tree ships IQ2_XXS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_NL/IQ4_XS grid formats for specific engines, and Bonsai is its own 4-trit pack. | **leave for now** - a trellis needs a new encoder and CPU/CUDA kernels, while the formats we ship already sit at the low-bit end; revisit only if an Inkling IQ2 pack misses a quality gate at fixed bytes. |
| 4 | Hadamard transforms on the K-cache and V-cache before quantization | We quantize K/V directly: q8_0 (token-exact so far), FP8 (lossy, experimental) and `k8v4` (quarantined; 4-bit V, 1.29e-04/2.27e-04 nats at 2K/8K on the 2B). No rotation. | **measure** - a V-only Walsh-Hadamard rotation before the 4-bit encoder is the cheapest candidate to cut `k8v4`'s error; it is orthogonal, so attention needs no new approximation beyond the quantizer. |
| 5 | MLA and FlashMLA on CPU and CUDA, fusing latent decompression with attention | No MLA attention path: `kindi/moe_compat.py` names it as the missing piece for GLM-4.7-Flash, and Raon-1 mini's gated-MLA layers have no backend. | **park behind the first MLA backend** - when one lands, fuse decompression into the attention pass from the start; materializing latent K/V first would give the right tokens and the wrong memory result. |
| 6 | Fused DeltaNet for Qwen3-Next / Qwen3.5-MoE | The GDN path is already fused and wired (K3-K7; `_gdn_delta` is one of the four largest phases of the 27B Arc step at 61.5 ms inclusive). | **already have** - no item. |
| 7 | `-rtr` warning: a row-interleaved repack makes quant types without a CUDA kernel run on the CPU; `-cuda graphs=0` when split-mode graph and partial offload produce garbage | No runtime repack selector: the ternary GEMV layout is fixed at load, and unsupported packs are refused by name. Graphs are per-engine; `qwen4exp`'s GraphDecoder keeps CPU experts behind a mapped-mailbox and restricts one-pass graph mode to one card with in-process experts, and `spec.py` names the failing graph node. | **already covered** - no silent fallback to guard; add a preflight only if a future partial-offload graph mode appears. |
| 8 | `--moe-cache-cpu-share`, LRFU/ClassLRU slots, `--prefetch-experts`, `--defer-experts`, auto-fit offloaded tensors | `moe.py` placement, `moe_tandem.py` card/copy/cpu lanes, `lightning.py`'s pinned expert cache and cold-reader prefetch, `kindi plan`/`autotune` auto-fit. The CPU expert lane lost its measured gate (3.06x slower than the copy lane), and the missing part is a Lightning pack/backend, not cache semantics. | **already have the pieces** - no generic cache to port; the existing MoE roadmap row stays blocked on a backend. |
| 9 | Split mode graph (graph-parallel multi-GPU) | `tp.py` is tensor-parallel with per-card graphs; mixed-card asymmetric splits are planned, not graph-parallel. | **leave** - our path is TP, and the upstream warning is about exactly the implicit graph/partial-offload interaction we avoid by explicit placement. |

## What we leave

- **llama.cpp's multimodal, TTS, web-UI, MCP and server-security work.** We are a single-model
  inference engine, not a multi-modal server; the SSRF/CORS/DNS-rebinding items target a server
  that proxies URLs, which ours does not.
- **NextN/`llama.h` API churn.** Our speculative path is our own (`kindi/spec.py`, `kindi/mtp.py`);
  there is no ABI to follow.
- **Approximate expert skipping** (Strata's `STRATA_ROUTE_TAIL_SKIP`, tandem.cpp's
  `LLAMA_MOE_TAIL_SKIP=7`: 127 tok/s and 123 tok/s against 97 exact on their benchmark). Faster,
  and explicitly approximate. Kindi's contract is token-exactness against the pinned reference, so
  this stays out of the tree; if it is ever offered it is an off-by-default flag with a KLD number
  attached (item 3 above is what would measure it).
- **Their throughput numbers as targets for us.** They run MoE models on 16-128 GB cards; our gates
  are our own rows on the hardware in `docs/benchmarks/`.

## What this changes in our expectations

Two of our recorded results now have external corroboration, and one is qualified:

- *A tandem only pays when capacity forces the offload.* tandem.cpp's own summary is that models
  which nearly fit gain least (1.04x for a fitting Qwen3.6-35B against 1.4-1.9x for a budget-bound
  one), and their launcher leaves the expert cache out when the model fits. Our measured
  "tandem does not beat GPU-only when it fits" is the same finding, so the ≥25% scheduler gate
  should be tested against a *capacity-bound* row, not the fitting one.
- *Quantised K/V costs accuracy, but far less than 4-bit weights.* Our q8_0 K/V is token-exact at
  verify length on 2B/9B/27B; their published q8_0 perplexity cost is +0.03% while q4_0 is +3.31%.
  That is consistent with `k8v4`'s measured failures and argues for a graded, measured decision
  (item 3) rather than more spot checks.
- *Speed work on our list is the same shape as theirs.* Their biggest single wins came from
  scheduling and staging (measured split, read-ahead, pinned/huge-page copies, kept graphs), not
  from new math. Our plan-engine work was the same kind of win (peak 6,004 MiB against 7,721 MiB
  at the same placement). The overlap scheduler remains the open half.

## Strata, KTransformers and BigMoeOnEdge (2026-11-17)

A user-supplied comparison of Kindi 0.6.0 with **Strata**, **KTransformers**,
**BigMoeOnEdge** and **tandem.cpp** was checked against the tree, not taken at face value. The
public sources read for it are BigMoeOnEdge's repository and its `docs/` pages (`moe-streaming`,
`hardware-planning`, `benchmarks`, `comparison`, `roadmap`); Strata is a closed-source desktop
engine and KTransformers' CPU path is documented in its own repository. Every number below is
theirs, on their hardware; none is a Kindi measurement.

The comparison's shape is right on its three big items, but two of its premises are stale for this
tree: **the host tier is already pinned** (`kindi/lightning.py` stages experts into pinned RAM, which
is why it survives the 8 GB cards), and **the slot count is not a hardcoded 10** — 10 is the default
of `KINDI_LT_DCACHE`, floored at `n_used` and weighted by `kindi/ltfit.py`'s slot cost. `kindi plan`,
`kindi caps` and `kindi autotune` already print hardware, reasons and measured candidates, so the
`--auto` gap is narrower than "no planner": the missing input was this host's I/O rates, now
measured by `kindi io`.

| # | their mechanism | what we have | verdict and gate |
|---|---|---|---|
| 1 | **NVMe cold-expert streaming** (BigMoeOnEdge): the dense core and attention stay in RAM, routed experts come from the pack file with `O_DIRECT` and a read-ahead queue; hot experts sit in a GPU cache. `--no-mmap` forces the path, the benchmark separates flash bytes from compute, and it is explicitly **n=1 decode only** — batching and speculation are incompatible. | `kindi/lightning.py` now has the opt-in reader: `KINDI_LT_COLD=1` keeps the hottest host experts pinned under `KINDI_LT_HOST_MB` and makes only the overflow file-backed, unbuffered where possible, coalesced with a bounded lookahead prefetch queue and byte-accounted (`kindi/cold_experts.py`, `Engine.cold_stats()`); a routed cold expert keeps its pinned slot across steps (only an unrouted owner can be evicted), so a warm slot takes no read. `kindi io` measures the disk rate (2,547.5 MiB/s unbuffered here on 2026-11-20). | **started, gate open** (ROADMAP memory-tier #1): a Lightning pack larger than RAM, `kindi verify` 4/4, decode tok/s against the same model's recorded mmap-fault path, and flash MiB/token with the compute/I/O split. Must run at n=1; our drafters stay off for that row. No tok/s is claimed from the CPU tests. |
| 2 | **Compute misses on the CPU** instead of shipping weights (Strata's hybrid mode keeps most experts on the CPU; tandem.cpp splits by the measured CPU/PCIe ratio; KTransformers tiles CPU experts for AVX-512/AMX). | More than the comparison credits: `kindi/moe_tandem.py` already schedules `card`/`copy`/`cpu` lanes with a deterministic `cpu_share`, and prior-art row 1 below is our measured CPU/PCIe ratio (8.0 vs 7.9). What is missing is still the real thing: CPU expert **kernels** and a backend that uses them. | **expert gate passed 2026-11-19** (ROADMAP #2): `tools/moe_expert_lane.py` (experiment, moved out of `kindi/`) is bit-identical to `lt_mv_q2`/`lt_mv_q2_down` for the Lightning Q2_0 format (0 differing elements on both matrices with device-resident or host-mapped weights), but the CPU lane is 3.06x slower than the 0.783 ms copy lane and 3.62x slower than the engine's direct host-mapped GPU read (2.395 vs 0.662 ms per expert); the host-mapped read is also 1.18x faster than the copy lane, so the CPU lane is off by default; the mixed card/CPU combine contract now exists and is gated (`Q2Matrix.partials`, `lt_mv_q2_down_parts`, `lt_q2_shared_parts`, `lt_q2_combine`), but Engine wiring and the capacity-bound model row remain blocked by the absent Lightning pack. |
| 3 | **Measured `--auto` planner**: probe the machine and the model in a separate process, choose cache/threads/device, print the reason for each choice; re-rank for asymmetric cards. | `kindi caps` (CPU/GPU/pack facts), `kindi plan` (placement with reasons and `--assume-*`), `kindi autotune` (measured candidates incl. two-card and `dcache-*`). The gap was a measured **I/O** input, not a planner. | **partly adopted 2026-11-17**: `kindi io` measures RAM/disk/PCIe, and `kindi plan`/`kindi autotune` now consume those rates for the decode-slot count. The gate - predicted slots within 10% of the measured best on a Lightning pack - is still open because no Lightning pack is on this host. |
| 4 | **Any MoE GGUF**: BigMoeOnEdge is a llama.cpp patch, so it inherits every MoE GGUF and expert layout llama.cpp loads, plus OpenAI and Anthropic servers. | Custom per-family CUDA kernels; `kindi/moe_compat.py` recognizes and refuses what it cannot run; T4.4's proxy is undecided; the server is OpenAI-shaped (REQ-0028 proposes the Anthropic surface). | **already tracked** (T4.4, REQ-0028); no new row here. Nothing to port: their generic path is llama.cpp's, and we do not ship llama.cpp. |
| 5 | **Mixed-precision tiers**: Strata's native FP4/hybrid quants on newer cards; KTransformers repacks CPU experts into cache-line-aligned INT4/INT8 tiles. | Both tiers use the same format. `MoESpec` already carries per-layer expert bytes and Q2_0/PQ2_0/FP8 codecs exist, so the plumbing for a different format per tier is partly there. | **parked** (ROADMAP #4): gate on bytes/token for the same served share, exactness where the format is exact, KLD where it is not. No codec work before a measured memory wall. |
| 6 | **Cache-aware routing** (BigMoeOnEdge): re-rank the top-k toward experts already cached, reported as +62% decode at 1-4% perplexity cost. | Kindi's contract is token-exactness against the pinned reference. Approximate skipping/substitution is already in [What we leave](#what-we-leave), with the reason. | **rejected as a default**, and not a roadmap row. If ever offered it is off by default with a KLD gate, like `k8v4` was. |

What this changes in our expectations: nothing about our numbers, and one thing about our plans. The
disk tier is no longer blocked on "we do not know what flash costs here" — it is blocked on the
engine work in ROADMAP #1, whose gate is written above. The comparison's "full model in RAM" limit is
real for the engine as it stands (pinned host tier), and it is the one external claim in the list
that matches a Kindi limitation exactly.

## Ada forks: Adamant, basalt_ada and Halocline (2026-11-20)

All three are Ada (sm_89) forks in the Basalt/Strata line, built around Qwen3.8 models and measured on
a 24 GB RTX 4090. They are not independent confirmations: Adamant and basalt_ada are separate Basalt
forks, and Halocline merges basalt_ada's Ada port into a one-machine Qwen4 engine. The claims below
were checked against the repositories at the named revisions on 2026-11-20; they are their
measurements, not Kindi's, and we did not build or run the forks.

- **Adamant** ([`main@518b3173`](https://github.com/nixcat-dev/adamant/tree/518b3173),
  [README](https://github.com/nixcat-dev/adamant/blob/518b3173/README.md), [Ada
  validation](https://github.com/nixcat-dev/adamant/blob/518b3173/docs/precision/ada.md)): the sm_89
  build passes its Linux test suite on a 4090, and its kernel parity plus memory/race checks pass. Its
  450 W development run holds 17.4 GiB of experts in VRAM and 29.4 GiB page-locked host RAM (IQ3_S,
  int8 KV); MTP off→on gives 115→190 conv, 116→372 struct, and 116→169 prose tok/s. It explicitly
  leaves numerical quality and headline performance open.
- **basalt_ada** ([`fork_4090@871dc9f4`](https://github.com/Ex3c4Def/basalt_ada/tree/871dc9f4),
  [port notes](https://github.com/Ex3c4Def/basalt_ada/blob/871dc9f4/ADA_PORT_NOTES.md)): the Ada work
  is this branch, not the repository's default `main`. Its 120/89-only build runs the 122.6 GiB NVFP4
  Flash-Next pack end to end on a 4090 at 450 W; with int8 KV, three greedy and two sampled cases match
  its `fork_4090` baseline. Its Windows-build quality gate reports KLD 0.0619 / top-1 91.79%. No 27B
  pack has been run.
- **Halocline** ([`main@11d268e0`](https://github.com/T-Crypt/halocline/tree/11d268e0),
  [README](https://github.com/T-Crypt/halocline/blob/11d268e0/README.md),
  [SPECS](https://github.com/T-Crypt/halocline/blob/11d268e0/SPECS.md)): sm_89-only, on a 24 GB 4090
  at 350 W; 18.2 GiB of experts in VRAM and 41.3 GiB pinned host RAM. Its reference int8-KV run scores
  0.08195 mean KLD and 90.45% top-1 against BF16; fp16 scores 0.08230 and 90.33%, a paired +0.00035
  KLD from int8 (95% interval -0.00061 to +0.00131). The dense 27B path (UD-Q4_K_XL) reports 0.00582 /
  96.67% with int8 KV. It states every number is one machine's and must be re-measured elsewhere.

### Why the 24 GB recipe does not transfer

The 4060 Ti has 8,188 MiB of VRAM, 34 SMs and about 288 GB/s; the 4090 has 24,564 MiB, 128 SMs and
1,008 GB/s. The expert sets alone (17.4 and 18.2 GiB) exceed the 4060 Ti's entire VRAM before dense
weights, K/V, drafter and buffers; basalt_ada's 122.6 GiB pack is further outside it. On 8 GB the
overflow lives in pinned host RAM and is read over PCIe. Halocline's own table says the 12 and 16 GB
cards do this and that their rates measure the link more than the kernels; none of the three publishes
an 8 GB run.

The sm_89 code is the part that transfers: the Ada branches all build for 8.9, and the 4060 Ti is
8.9. What does not transfer is the placement and tuning that assume 24 GB. Do not use their 4090 tok/s
as targets, and do not count three related forks as three independent confirmations.

### The one gap worth testing: Lightning q8 KV

The transferable result is the KV format, not a kernel. The runs above use int8 KV, and Halocline's
paired int8-vs-fp16 KLD interval includes zero. Kindi's dense engines already expose q8_0 K/V; the
Lightning backend does not: `kindi/lightning.py` allocates f16 `kc`/`vc`, and
`docs/CONTEXT-GROWTH.md` states there is no q8_0 path. Lightning's six attention layers use
6,144 B/token at f16; q8_0 (34 bytes per 32 values) would use 3,264 B/token. That is 192 to 102 MiB
at 32K and 1,536 to 816 MiB at 262K, about 720 MiB of headroom at long context on the 8 GB card.

That is a test, not a win. The gate is: add q8_0 storage and dequantization to the Lightning
attention path, compare token/tie results with llama.cpp's `-ctk q8_0 -ctv q8_0` and with the current
f16 path on the same 12-prompt gate, then measure expert count, peak VRAM and prefill/decode at 8K
and 32K on the 4060 Ti. Adopt it only if exact/tie parity holds and the freed memory buys experts or
context. The 9.47 GB Lightning pack is not on this host, so this is scheduled work, not a result.

## OpenVINO GenAI and OpenVINO tokenizers (2026-11-30)

Reviewed from source, not installed or linked into Kindi: GenAI at
[`49218634355835b16aeec04c1d643354958d3927`](https://github.com/openvinotoolkit/openvino.genai/tree/49218634355835b16aeec04c1d643354958d3927/src)
and tokenizers at
[`87947a48e07b867061b1c5ae75e4f309811baf40`](https://github.com/openvinotoolkit/openvino_tokenizers/tree/87947a48e07b867061b1c5ae75e4f309811baf40).
GenAI is a C++ serving runtime over OpenVINO IR graphs; its GPU plugin reaches the Arc through
oneDNN/Level Zero. It is therefore a **separate runtime and a possible external baseline**, not a
replacement backend for Kindi's ternary packs, `KINDI_DEVICE=intel`, the prompt cache or
`kindi verify`. None of its code is copied here.

| # | mechanism in the reviewed source | fit for this tree | verdict |
|---|---|---|---|
| 1 | PagedAttention KV blocks with continuous batching (`ContinuousBatchingPipeline`, block tables, scheduler) | Serves several requests at once. Kindi is batch-1 and its own concurrency measurement is a **NO-GO** (batch-4 0.69x); the CPU 8-row q8 batch is 1.12x, not a serving design. | **no now.** A block allocator alone does not make a request faster; reopen only with a new concurrency gate that beats 0.69x |
| 2 | Prefix caching with saved decoder state, including linear-attention state checkpoints | Kindi already has `cache.Openings` (tokens + GDN/KV state) and `Turns`; its quantum is 256 tokens. A Bonsai 27B GDN state is 149.6 MiB, so a checkpoint ring is memory-expensive and must be measured, not assumed. | **measure the existing cache first.** The stable-prefix agent gate in [ROADMAP.md](ROADMAP.md#agent-speed-experiments-2026-11-20) is the right test; no new OpenVINO-derived code |
| 3 | KV eviction and low-bit KV cache | Kindi's q8_0 and k8v4 caches already exist and are measured; eviction is lossy and there is no long-context quality gate here. | **no.** Do not add a second eviction policy without a token-exact/long-context gate |
| 4 | Fused scaled-dot-product attention / sparse prefill | The Arc step's host attention is the measured default; device attention loses at long positions, and the CPU flash emulation is pinned for Dory's goldens. | **no code.** Keep the measured split; fuse only after an A/B that holds exactness |
| 5 | Fast tokenizer (HuggingFace tokenizers backend, trie/regex pretokenization) | Kindi's Python tokenizer is exact and decode is not tokenizer-bound in the measured paths; a new C++/native dependency would need a profile showing it is a material share. | **measure only.** A long-prompt tokenizer profile is the precondition, not a dependency swap |
| 6 | Speculative decoding / MTP scheduling | Kindi already has drafters and a measured MTP k=1 result (3/45 accepted; CPU 0.27x, Arc head 64.8 ms/draft). OpenVINO's scheduler does not change that arithmetic. | **no.** The measured acceptance, not the scheduler, is the blocker |
| 7 | GGUF/IR loading and tokenizer metadata | GenAI consumes OpenVINO IR (and GGUF through its own path), not Kindi packs; a Kindi backend would still need its ternary kernels, cache and exactness contract. | **external baseline only.** Already covered by the llama.cpp SYCL/oneAPI baseline |

### What this means for the three models

- **Bonsai 2 27B, CPU:** unchanged by OpenVINO. This pass adds q8_0 batched decode and fixes the
  batch arena's uninitialized Q/gate tails; the 27B q8 8-row run is 1.12x single-token decode.
- **Bonsai 2 27B, Arc A770:** unchanged by OpenVINO. The useful Arc result this pass is Dory's Q6_K
  `ffn_down` kernel, which cuts the reference step to 2.0 s at k=1; Bonsai's own Arc engine still
  has no server/cache/verify contract.
- **Inkling 2 Mini:** unchanged and unmeasured. There is no Inkling GGUF on this host; CPU is
  upstream code that has not run here, and Arc has no Inkling backend at all (`inkling2_gpu.cu` is
  CUDA/NVRTC). OpenVINO has no Inkling converter/IR path or published support for it, and the
  Q4_K_M file is 16.6 GB against this card's 15.93 GiB. The next real step is an OpenCL IQ2/IQ4 MoE
  dispatch plus the host expert lane, not a tokenizer or PagedAttention port.
- **Dory 1.0:** the Q6_K `ffn_down` device path is the measured improvement; Q6_K attention-V stays
  host-side and is outside that measured gate. The D1 4/4 gate remains open.

No roadmap row is added by this review: the stable-prefix cache already has a roadmap gate, while a
long-prompt tokenizer profile is only an unstarted measurement and has no pass/fail threshold yet;
the rest are measured no-gos or a different runtime. This is a triage, not a claim that OpenVINO can
run a Kindi pack or `kindi verify`.

## XeStrata (2026-12-14)

[XeStrata](https://github.com/MistVVK/XeStrata) is an all-in-one local-AI platform (chat, images,
video, translation, LoRA training) built as a fork of upstream Strata 0.2.23, LGPL-3.0-or-later. It
matters here for one reason: it runs 30B-125B MoE models on **Intel Arc** without CUDA, and it reports
the numbers for that. Read on 2026-12-14: `README.md`, `docs/DETAILS.md`, `docs/BENCH.md`.

Their measured rig is an **Arc Pro B70 (32 GB)** with an i7-14700 and 96 GB of RAM; the 125B
Qwen3.8-Flash-Next model (3B active, MTP on) decodes at **78.5-96.4 tok/s** at 1K-4K and prefills at
**726-1,834 tok/s**, and the 35B-A3B class (Qwen3.6-35B-A3B, UD-Q4_K_XL 22.9 GB) is a supported
family. Those are their numbers on their card; none of them is a Kindi measurement, and the B70 has
twice the VRAM and newer Xe cores than our A770.

| # | mechanism in XeStrata | what this tree does | verdict |
|---|---|---|---|
| 1 | **One SYCL code base** using Intel XMX, AMD WMMA and NVIDIA tensor cores, with **DP4a** where a GPU has no matrix engine. Prefill products run on XMX; a card without XMX takes DP4a and prefills about 1.6x slower. | Our Arc path is OpenCL C **scalar/vector float GEMV**, one work-item per four rows and a phase split. No matrix engine, no int8 dot product, in any kernel. | **adopt: the single useful trick.** The A770 exposes the same primitives to plain OpenCL 3.0, checked 2026-12-14 with the engine's own device report: `cl_khr_integer_dot_product` (**DP4a**), `cl_intel_subgroup_matrix_multiply_accumulate` (**XMX**) and `cl_intel_subgroups` are all present. No SYCL rewrite is needed. Gate: DP4a in the Qwen4 int8 K-quant kernels (`Q4_K`/`IQ4_XS`/`Q5_K`/`Q6_K`) on the c-host harness, 5-id prompt, same ids, median decode at least +10% over 3 runs, else drop it. |
| 2 | **Hot experts in VRAM, cold experts computed on the CPU in place** (AVX-512 / AVX2, ggml kernels) while the GPU works the cached ones, plus a PCIe share for the rest. | `qwen4exp_arc.py` keeps an LRU hot set sized from the device (**11.7 GiB auto** on the A770) and **uploads** a missed expert over PCIe; there is no CPU compute lane for Qwen4. Our Lightning CPU lane measured **3.06x slower** than the 0.783 ms copy lane (2026-11-19). | **already measured, no-go on this host.** Their CPU pool has AVX-512 VNNI and many cores; ours is a 6-core i7-8086K, and the copy lane already wins here. Reopen only on a host whose measured CPU/PCIe ratio flips, which is what the `kindi plan` inputs measure. |
| 3 | **The expert cache adapts to the conversation** while you chat, not just at load. | The hot set is filled by LRU and kept for the process; nothing persists across runs and nothing re-ranks from the conversation. | **cheap candidate.** Persist a per-pack expert frequency profile and prefill the hot set from it. Gate: hot-set misses and decode tok/s on the c-host harness at 2K, 3 runs, same ids. |
| 4 | **MTP speculation**: the model's own MTP layer drafts up to 3 tokens and one pass verifies them; on the B70 a check advances **2.1-3.4 tokens**. | We have the MTP scaffolding (`kindi/intel_mtp.py`, `kindi/qwen4exp_mtp.py`); the measured Bonsai result is **3/45 accepted** and Arc candidate drafting cost 240.0 ms/token against 218.5 without it. | **parked behind acceptance, not scheduling.** Their gain comes from a model trained with the MTP head and a high accept rate. Gate: measured acceptance >= 40% on a real pack before any wiring. |
| 5 | **Prefill in chunks of up to 32,768 tokens** with experts streamed to the card. | Chunked prefill is implemented and measured negative: the 27B is **10.0x slower** at 552 tokens (244.98 vs 24.50 s) and produced no first token in 1,800 s at 4,580. | **no-go on the current kernels.** Their chunked prefill rides on matrix engines; it becomes worth re-testing only after #1 lands. |
| 6 | **CPU share of prefill** (`STRATA_PREFILL_CPU_SHARE`): while a short prompt is read, the idle decode CPU pool computes the experts outside VRAM, with the share chosen by measured CPU and GPU time per expert. | Same blocker as #2: no CPU expert kernels on this path, and the CPU lane lost its gate. | **parked behind #2.** Not plannable while the CPU lane is a measured loss. |
| 7 | **mlock the RAM expert copy**, and `madvise WILLNEED` read-ahead in 128 KiB steps at load. | P-QW-1 (pin the expert file in host RAM) is **deferred** in the audit triage; the tree already does `MADV_WILLNEED` in `qwen4exp_ref.py` row prefetch and `qwen4exp_gpu.py` embedding tables. | **adopt as the cheap step**, with our own outside evidence: the same IQ4_NL file on the Vulkan path moves **24.43-26.43 -> 27.69 tok/s** with `-lm mmap+mlock` (claim `qwen4-iq4nl-mmap-20261211`). Gate: c-host A/B, 3 runs each, same ids, median at least +3%. |
| 8 | **Approximate expert skipping**: a missed expert routed at rank 8-10 contributes zero; and `STRATA_KVA` reads late layers of a long prompt approximately (KL 0.0027-0.0053, top-1 97.8-99.1%). | Our contract is token-exactness against the pinned reference. | **rejected**, consistent with "What we leave" above. If ever offered it is an off-by-default flag with a KLD number, like `k8v4`. |
| 9 | **int8 KV by default above 8K**, and at 64K+ only the most-read KV window stays in VRAM while the rest streams from RAM. | `q8_0` K/V exists and is token-exact on 2B/9B/27B; the 27B `k8v4` is quarantined. A resident window with host-resident rows is a cache change we do not have. | **note only.** Gate: an 8K row that frees VRAM for the expert cache and holds token identity; their own B70 table shows the win is small at 4K and only appears at 64K+, which no pack here reaches. |
| 10 | **Prompt lookup-chain drafting**: reuse the earlier copy of text the reply repeats (B70: rewriting 109.6 -> 129.2 tok/s, ordinary chat 71.1 -> 68.3). | No lookup drafter. | **rejected for chat**, which is what our gates measure. Reconsider only for a documented rewrite/echo workload. |

**What this changes.** Nothing about our numbers; one thing about the next speed step. XeStrata and our
own external row say the same thing from two sides: on this card the model is not the limit, the
kernel family is. Our measured Qwen4 rows are **4.53-4.89 tok/s** native (prompt 4.93 tok/s at 2K),
while llama.cpp Vulkan on the same A770 reaches **50.34 tok/s** with an IQ1_S pack and **27.69** with
IQ4_NL, and XeStrata reaches 78-96 tok/s on a 125B model of the same 3B-active shape on a bigger card.
The transferable difference is DP4a/XMX in the matrix products, which OpenCL already exposes here.
Their platform features (image, video, translation, MTP at 125B) do not transfer and are not proposed.

## Xenithium (2026-12-14)

[Xenithium](https://github.com/Niluthon/Xenithium) is an Apache-2.0 C++20 engine and OpenAI-compatible
server for **Arc Pro B-series (Battlemage / Xe2)** on Linux. Read on 2026-12-14: `README.md` and the
pull requests it links (#8, #9, #20, #27). Its numbers are on 1-4 Arc Pro B70/B60 cards at 220 W:
Qwen3.8-27B decodes at **155 tok/s** with its DSpine b16 drafter and **94** without it, prefills at
**2,470 tok/s** on an 8K prompt, and a 125B MoE reaches 353 tok/s across four cards.

Its kernels are SYCL + **ESIMD compiled ahead of time for the `bmg` target**, memory and queues go
through **Level Zero directly**, and prefill matrix products use **oneDNN**'s W4A8 GEMM. None of that
builds for Alchemist as it stands, which is why the user's note about Battlemage is correct: the
kernels, not just the flags, are Xe2-tuned. What transfers is the shape of the work, not the code.

| # | mechanism in Xenithium | what this tree does | verdict |
|---|---|---|---|
| 1 | **Step graphs**: a decode step submits about 1,000 kernels per card; the sequence is recorded once per step shape and replayed, so the launches cost almost nothing on the host. Measured on a host limited to 1/4 of one core: **98 -> 165 tok/s** at one stream (+68%), 251 -> 378 at four. | We submit every launch from Python through `ctypes`. The measured cost is **1.37 of 9.06 ms per 2B step (15%, 97 GEMV calls)** at 2,049 keys. The 27B is less clear: 13.1 of 81.5 ms on the split-0 profile and 2.9 of 55.0 ms after the split-16 rule, which is run state as much as dispatch. `_Device.flush()` per layer already overlaps the queue, so what is left is host submit time. | **adopt the idea, in OpenCL form.** OpenCL 3.0 has no command list, but the same effect is reachable in two steps: a small C replayer (a recorded array of kernel, args and ranges, one call per step) or a Level Zero command-list path (the loader is installed on this host since 2026-12-14). Gate: 2B and 27B step A/B at 2,049 keys, 3 runs each, identical tokens, median decode at least +10%; if the C replayer does not reach that, stop. |
| 2 | **SYCL + ESIMD kernels AOT-compiled for `bmg`**, Level Zero queues, oneDNN W4A8 prefill GEMM. Prefill on the 27B is 2,470 tok/s at 8K. | OpenCL GEMV kernels with a float dot product; prefill is one token at a time (chunked prefill measured 10.0x slower). | **no code.** Alchemist has XMX but not the `bmg` target or these kernels; porting is a backend project, not a trick. The transferable half is DP4a/XMX, already row 1 of the XeStrata section. Their prefill number is the reason that row matters. |
| 3 | **Block drafters** (DFlash 2, DSpine b16) verify a tree of drafted tokens: on the 27B, **94 -> 155 tok/s** (1.65x). They are separate checkpoints (3.6 GiB bf16, 1.4 GiB GPTQ int4). | We use the model's own MTP layer; measured acceptance 3/45, and Arc candidate drafting cost 240.0 ms/token against 218.5 without it. | **parked on the artifact, not the code.** Their speed comes from a trained drafter with a high accept rate. Gate: a drafter pack for one of our families, measured acceptance >= 40%, before any tree-verify work. Their own 8-row vs 12-row tree result (segment kernel faster below 12 rows) is a useful tuning note for that day. |
| 4 | **int8 q·k attention with an int8 P**, K8V4 K/V and page-selected attention. | `q8_0` K/V is token-exact; `k8v4` is quarantined for measured error; attention is the `attn_decode_wg`/`attn_split` pair with float scores. | **reject for the exact path.** Their own gates are quality-based (34 checkable questions), which our `kindi verify` contract does not allow. The K8V4 half is the same row our roadmap already has (Hadamard-rotated V). |
| 5 | **16-slot batching** and 1/2/4-card tensor parallelism. | Batch-1 with a bounded queue; the batching gate is a measured **NO-GO** (batch-4 = 0.69x). `tp.py` is CUDA-only. | **no.** Different regime (four cards, 16 streams); our own measurement is the counter-evidence for this host. |
| 6 | **`XEN_HOT_RANK=auto`**, and 22 CPU expert threads beating 32 on a 9950X. | The hot set is LRU-filled at load and sized from the device; no persisted ranking. Our CPU expert lane lost its gate (3.06x slower than the copy lane). | **the profile half merges with the XeStrata row** (persist a per-pack hot profile). The CPU-thread half is **no** on this 6-core host. |

**What this changes.** One new candidate, and it is the cheapest kind: the host, not the card, costs
**15-16% of every decode step**, and Xenithium shows that removing it is worth 68% when the host is
slow. Our host is an i7-8086K, so the replay idea is worth a measured try before any more kernel work.
The rest of Xenithium confirms what the XeStrata section already concluded: the card's matrix engines
are the real gap, and a drafter checkpoint is the other.

## llama.cpp v1.2.0 (2026-12-16)

[llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0) (tag `7b923e6`, ggml
v1.3.0) and the Vulkan pre-releases `b13391`-`b13393` that followed it on 2026-12-16 were read on
2026-12-17 from the release notes and linked PRs. Numbers below are upstream's, not Kindi's. The
release itself is mostly model, server and UI work; the engine changes that touch us are in the MoE
cache and draft buffering. The one Arc A770 kernel measurement is in post-release `b13391` and is
marked as such.

| # | mechanism | what this tree does | verdict |
|---|---|---|---|
| 1 | **Vulkan IQ1/IQ2 integer-dot prefill tiles** ([#34096](https://github.com/ggml-org/llama.cpp/pull/34096), post-release `b13391`, not v1.2.0): 32 values per int8 tile, float block scale outside the int32 accumulator, two-term scale for IQ2_S/XS/IQ1_M, +/-1/8 delta folded into `k = 8g +/- 1`; scale assembly must use 32-bit ALU because `u16vec4` shifts are pathologically slow on this driver. Measured Arc A770M (DG2, Vulkan): Qwen4-35B-A3B IQ2_S **pp512 444 -> 619 t/s (+38.8%)**, decode unchanged; single-type 8B models **+138..+165%** on pp512. | `kindi/intel_q4k.py`, `intel_iq4xs.py`, `intel_q5k.py` and `intel_q6k.py` dequantize every block to float per weight and run float dots; `intel_pack.py` ternary GEMV uses float `TRI_DOT`. The A770 exposes `cl_khr_integer_dot_product` (2026-12-14). | **strongest A770 kernel lead; add the prompt path to XeStrata row 1.** The 32-value int8 tile suits Qwen4 prefill (int8 activations per 32 values, scale outside the int32 accumulator), not only decode. v1.2.0's `#32510` OpenCL DP4A GEMM is Adreno A7 only, and `#31764` Vulkan IQ4_NL scalar MMQ is the same integer-dot idea upstream; neither carries A770 code. |
| 2 | **Dequantize once per row for several columns / multi-token MoE MMVQ** ([#33704](https://github.com/ggml-org/llama.cpp/pull/33704) in v1.2.0; [#33903](https://github.com/ggml-org/llama.cpp/pull/33903), commit `cc08aba60` in the v1.2.0 changelog): the loop swap dequantizes each weight block once and reuses it for all `NUM_COLS` columns (Mali Q4_0 decode **+17-22%** at B=1..4 with the dequant path preferred; the loop swap removes the B>=3 falloff, 9.86 -> 13.11 and 9.67 -> 13.28; prompt unchanged); multi-token MoE MMVQ keeps 1-8 tokens on the matvec path instead of the grouped prefill GEMM (Arc Pro B70, Qwen4-35B-A3B UD-Q4_K_XL with MTP: **70.7 -> 79.4 t/s** short **+12.3%**, **69.3 -> 76.4 t/s** at 4K **+10.2%**). | The Qwen4 kernels have a `tokens` dimension and `*_gemv_multi`, and the C host already runs prompt chunks of 256 tokens (`PROMPT_CHUNK`; `qwen4exp_arc._forward_validated` receives the chunk and batches its calls). But one work-group handles one `(row, token)`, so each token repeats the weight read, block dequant and barriers: a 512 x 2,048 gate/up matrix at T=256 is **131,072 work-groups**, measured group-scheduling-bound at **150-190 us** per matrix. | **adopt: new A770 native row.** Reuse the weight block across the chunk's T tokens in the Qwen4 GEMV kernels; the gate uses the current chunked batch path as baseline. Gate in [ROADMAP.md](ROADMAP.md#llamacpp-v120-follow-ups-2026-12-16). |
| 3 | **MoE cache on the host: pin mmap'd experts in place, skip the fetch when pinned, pipelined direct I/O** ([#33612](https://github.com/ggml-org/llama.cpp/pull/33612), [#33966](https://github.com/ggml-org/llama.cpp/pull/33966), [#33698](https://github.com/ggml-org/llama.cpp/pull/33698), [#34038](https://github.com/ggml-org/llama.cpp/pull/34038)): pinning gives Qwen3.8-Flash-Next RTX 5090 tg128 **40.5 -> 59.3 t/s** and Qwen3-30B-A3B RTX 4090 pp512 **490 -> 950 t/s**, tg128 **47.1 -> 83.4 t/s** (load +17 s). Pipelined direct I/O (32 pinned 2 MiB slots per device, 8 reader threads) gives DGX Spark prompt **15.6 -> 9.5 s**, decode **4.18 -> 4.50 t/s**, and Windows RTX 5060 Ti prompt **42 -> 130 t/s**, decode **13.6 -> 15.2 t/s**; it auto-enables when mapped experts exceed 1.2x available RAM. | Each forward (one token or a 256-token chunk) uploads every missed expert synchronously before launching kernels (the per-expert path had a 273 us blocking read inside a 283 us 2 KiB GEMV; batch mode groups device reads per phase). `kindi/lightning.py` has an unbuffered, coalesced lookahead cold reader, but the Arc experts do not use it. | **adopt in two parts.** `mlock` is the existing XeStrata row 2; **new A770 row** pipelines or overlaps miss uploads with cached-expert compute, against the recorded 2K profile (10 GiB: experts **385.66 of 422.03 s = 91.4%**, **46,476 misses**, **139,428 uploads**; 13 GiB: 10,435 misses, paired prompt **510.89 -> 288.97 s**; auto now 11.7 GiB). Direct I/O's 1.2x trigger is not met on this host, so gate the staging ring/overlap, not the disk path. |
| 4 | **In-graph MoE lookup/fill and prefill-scratch reuse** ([#33963](https://github.com/ggml-org/llama.cpp/pull/33963), [#33473](https://github.com/ggml-org/llama.cpp/pull/33473)): lookup and fill become three CUDA graph ops for ubatches 1-8, requiring pinned host experts and no CPU share, per-expert scales or Hadamard; RTX PRO 6000 Qwen3.5-35B-A3B Q8_0 decode **8.19 -> 7.70 ms/token** at a 12 GB cache, -2.8% at 3.3 GB, prompt up to 2.5% slower in one cell. Borrowing idle prefill scratch as the decode cache gives **+12%** decode on Qwen3.8-Flash-Next + MTP (RTX 5090, `-ub 8192`, 18.5 GB cache), no prefill change, -2.9% for 64 tokens; CUDA/HIP only, Metal/Vulkan/SYCL excluded. | A770 is OpenCL with no graph; its 4095 MiB maximum allocation forces split buffers, and the native prompt runs in 256-token chunks with no GB-scale idle prefill scratch. `qwen4exp_arc` lookup is host-side over an LRU hot set. | **no code transfer.** The useful half is two-pass overlap (compute cache hits while misses copy), which belongs to row 3 above and roadmap row 2. |
| 5 | **Shared draft/target compute buffers and compact `d2t` draft vocab** ([#34202](https://github.com/ggml-org/llama.cpp/pull/34202), [#29143](https://github.com/ggml-org/llama.cpp/pull/29143)): buffer sharing changes no speed or output; RTX 5090 Qwen4-35B-A3B MTP peak VRAM **31,629 -> 29,811 MiB**, and 651+644 -> 645 MiB in the small test. Compact draft vocab loads FastMTP-style heads with a `d2t` map: 248,320 -> 32,768 rows, draft LM head about 87% smaller; author's RTX PRO 6000 **36.2 -> 80.7 t/s** at N=3 and **104.5 t/s** at N=5 with 82.9% acceptance, greedy tokens unchanged. Stock MTP heads carry no `d2t`. | The Qwen4 C host runs its own MTP loop on the A770 path (`Model.generate_spec`, **2.478 -> 3.166 t/s** at k=2 on the 5-id prompt, head experts on the host) and already uses a 40,960-row draft vocab (`qwen4exp-draft-vocab.json`). Upstream's shared compute-buffer pool is a ggml allocator feature that does not map to our C host/OpenCL path. | **note only; no A770 row.** Kindi already has the compact-draft-vocab idea in Qwen4 host draft; `d2t` loading is for external FastMTP GGUFs, not a Kindi speed item. Shared buffers save VRAM only. |
| 6 | **Qwen4-Exp op changes:** direct PLE conv ([#34164](https://github.com/ggml-org/llama.cpp/pull/34164): Vulkan 2197 -> 20 us at ub512 and 8873 -> 91 us at ub2048 on a 5090; Arc B390 15,831 -> 762 us and 62,227 -> 2744 us), QSA K/V row lists ([#33007](https://github.com/ggml-org/llama.cpp/pull/33007): CUDA-only, Vulkan/SYCL/WebGPU fail `kv_rows` and keep the mask path; RTX PRO 6000 64K/131K decode +6.7%, attention kernel -36%, 16K within noise), Hadamard-folded weights ([#34647](https://github.com/ggml-org/llama.cpp/pull/34647): loader allowlist, smoke test only, no equality or speed result), fused QKV [#33853](https://github.com/ggml-org/llama.cpp/pull/33853), MTP `eh_proj` [#33702](https://github.com/ggml-org/llama.cpp/pull/33702), hyper-connection norm [#34461](https://github.com/ggml-org/llama.cpp/pull/34461). | `kindi/arc/qwen4.cl` already has `k_ple_conv`, and `kindi/arc/qwen4.py` has `qsa_score_rows.cl`; the QSA engine is Battlemage-only (`ze.py` refuses DG2), and A770 native runs only routed experts. | **already present or no A770 transfer.** No row. |
| 7 | **ggml v1.3.0 Vulkan/Arc and other items:** Vulkan coopmat on Alchemist is Mesa-only ([#32706](https://github.com/ggml-org/llama.cpp/pull/32706): A380 f16/bf16/iq4_nl n>=128 **2.9-3.8x**, quantized types ~1.0x; A770 comment reports a Qwen 35B Q2_K pp512 drop **947.6 -> 77.4 t/s**; final rule keeps Windows Alchemist dGPU off). Xe FA q8/q4 KV ([#30641](https://github.com/ggml-org/llama.cpp/pull/30641)) and dequant+transpose Q4_0/Q5_1/Q5_0/Q4_1/IQ4_NL KV ([#30738](https://github.com/ggml-org/llama.cpp/pull/30738), [#34371](https://github.com/ggml-org/llama.cpp/pull/34371): Qwen4 64K prefill 100.9-107.4 -> 174.6-183 t/s on a 5090) need quantized KV. Runtime compile ([#33639](https://github.com/ggml-org/llama.cpp/pull/33639)) and epilogue fusion ([#33412](https://github.com/ggml-org/llama.cpp/pull/33412), `b13393`; explicitly disallows ADD_ID epilogue on Intel) are Vulkan, no Arc measurement. FP8 matmul [#33830](https://github.com/ggml-org/llama.cpp/pull/33830) has no Alchemist hardware; `topk_moe` [#33170](https://github.com/ggml-org/llama.cpp/pull/33170) is about 0.4% of decode; CPU prefetch [#34580](https://github.com/ggml-org/llama.cpp/pull/34580) is s390x-only. | Kindi's Vulkan Bonsai engine uses fp16 split attention and A770 native stores fp16 KV. | **no A770 row.** Treat Vulkan coopmat on Windows A770 as a caution, not a fallback plan. |
| 8 | **PTQ1_0 at group 128 in ggml** ([#29672](https://github.com/ggml-org/llama.cpp/pull/29672), 28 bytes per 128 weights, 1.75 bits/weight). | Kindi already converts and runs the same PTQ1_0 format on CPU/CUDA/Vulkan/Arc (2B/4B/9B/27B verified). Upstream adds the format, not an A770 kernel; the CUDA kernel PR [#29676](https://github.com/ggml-org/llama.cpp/pull/29676) remains open. | **no action.** It confirms the shared format; no speed claim. |

**What this changes.** The transferable v1.2.0 changes are MoE-cache host overhead and VRAM sharing,
not A770 kernels. For the A770, the post-release `b13391` result (row 1) turns XeStrata row 1 into a
measured prompt lever and motivates the two new native-Qwen4 rows. Order: the recorded 2K native run
is **91.4% expert time** (385.66 of 422.03 s) with **46,476 misses, 40,483 evictions and 139,428
uploads** at the 10 GiB hot set; the 13 GiB point cut misses to **10,435** and the paired prompt
**510.89 -> 288.97 s**, and auto now chooses 11.7 GiB. First split that expert time into GEMV and
upload at the current budget; if uploads dominate, pipeline them (row 3 and roadmap row 2), otherwise
reuse weight blocks across the 256-token prompt chunk (row 2 and roadmap row 1). DP4a/int8 prompt
tiles remain the larger kernel change (XeStrata row 1). The native path stays **4.53-4.89 tok/s**
decode and **4.93 tok/s** prompt at 10 GiB, against llama.cpp Vulkan's **50.34 tok/s** IQ1_S decode
and **27.69 tok/s** IQ4_NL. No code or benchmark was added by this review.
