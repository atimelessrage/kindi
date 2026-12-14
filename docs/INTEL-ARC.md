# Intel Arc A770 support: goal and implementation plan

Status: **M2 probe measured on the Windows test rig; a runnable OpenCL Arc path exists; M3 and M4
measured for the Bonsai 2 2B; the server gate is also measured for Bonsai 2 4B and 9B;
saved-cache identity is pack-aware; support gate not passed**
(planning and architecture audit 2026-11-10, updated 2026-12-09). The `KINDI_DEVICE=intel` path now builds `ArcEngine` and
`intel-step`/`intel-run` execute on the A770. M3 and M4 now pass for the Bonsai 2 2B pack: `kindi
verify` is 4/4 exact against the bundled llama.cpp reference, and the server serves non-stream and
stream replies from the same tokens with the prompt cache exercised. The installer path and the
support claim remain open. The 27B server path's live check is the 2026-12-04 hardware run below;
on 2026-12-07 it moved to the resident layer loop with a host K/V mirror and measured 5.59 -> 15.68
tok/s decode (2.81x), still below the 30 tok/s floor and not a support gate. The original SYCL/oneAPI plan is a
candidate in the open backend decision, not the current implementation. The A770 16 GB is **installed in the Windows test rig**,
and M1 hardware qualification has been measured there: the card is visible at 16 GiB, its display
driver registers a Level Zero driver, and the loader enumerates one driver and one device
([run](benchmarks/2026-11-22-i7-8086k-arc-a770/README.md)). Both M2 halves now run on the same host
without oneAPI: `kindi intel-smoke` round-trips 16 MiB through Level Zero device/shared USM, and
`kindi intel-cl` compiles and runs exact vector-add and GEMM kernels with the driver's OpenCL C
compiler, and `kindi intel-ternary` runs a packed ternary GEMV over the pack's 4-trit/byte layout
with a bit-exact host check, split over the 128-weight phases (5.75x-14.14x the one-work-item
shape at layer-sized matrices, [run](benchmarks/2026-11-24-i7-8086k-arc-a770-parallel-gemv/README.md))
and now also four rows per work-item with 4-byte vector loads (1.357x that kernel at 4096x8192,
[run](benchmarks/2026-11-25-i7-8086k-arc-a770-gemv-rows4/README.md)),
and `kindi intel-gemm` runs the engine's q8 arithmetic (`k_q8x_T2` port feeding a `k_mm_g5q`-shaped
GEMM) bit-exact at 4.2-36.9 GFLOP/s ([run](benchmarks/2026-11-24-i7-8086k-arc-a770-ternary-gemm/README.md)),
and `kindi intel-pack` streams a converted 27B pack's own ternary bytes through the persistent work
list at about 1.5x its per-shape path
([run](benchmarks/2026-11-25-i7-8086k-arc-a770-pack/README.md)),
and `kindi intel-step` runs a full 2B decode step with norm/fold and every ternary GEMV on the
device (host: conv, delta rule, attention, FFN elementwise), matching the CPU engine 8/8 tokens
at max |Δlogit| 2.63e-04 ([run](benchmarks/2026-11-26-i7-8086k-arc-a770-step/README.md)).
(The pack kernels those pages timed truncated the folded input to int32 before the dot product;
they and the host model now accumulate in float32 - same page.)
There is still no SYCL backend; the 2B server run through the OpenCL engine is the 2026-12-07 check
below, and no support claim. The plan's first support
target remains Linux; the Windows run qualifies the hardware, the memory path and the device kernel
path, not Kindi support (tracked as [REQ-0020](development/requirements/REQ-0020.md)). The pinned
llama.cpp PR 30306 does now build and run on the card through oneAPI/Level Zero: Dory Q5_K_M with
73/73 layers on the A770 measures 8.84 t/s prompt and 11.06 t/s generation at 512 context
([run](benchmarks/2026-11-29-i7-8086k-arc-a770-sycl-llamacpp/README.md)) - an external baseline, not
a Kindi backend. The reference tool now also has its own Q5_K and Q6_K `ffn_down` path: `--device
Arc` keeps 252 Q5_K tensors plus the 18 Q6_K `ffn_down` matrices on the A770 (270 tensors, 2,176.5
MiB, 7.6 s), with both kernel families on one shared OpenCL context and queue, and dequantizes them
inside OpenCL GEMVs, so the five-id Dory prompt runs in **2.0 s at
loops=1 and 4.6 s at loops=4**, against 61.6/163.1 s on the host, with the same first token 6993 and
top-5 (30.8x/35.5x). The k=1 golden gate stays 3/4; the 18 Q6_K attention-V matrices stay host-side
and are not part of this gate
([run](benchmarks/2026-11-30-i7-8086k-arc-a770-dory-q6/README.md), earlier Q5-only
[run](benchmarks/2026-11-29-i7-8086k-arc-a770-dory-q5k/README.md)). Those timings and the 3/4
gate are the 2026-11-30 pre-shared-session measurements; they were not rerun after the
2026-12-04 refactor. The nGPT arithmetic remains host-side; this is a reference tool, not a Dory
engine or support claim. The Arc step's
host-attention K/V cache also takes a q8_0 mode now
(`KINDI_KV=q8_0`, int8 plus one fp16 scale per 32 values): the 27B keeps the same 16 tokens
with 272 MiB instead of 512 MiB at 8,192 context at ~3% more ms/step, while the ARC-1 device
path stays f16 and refuses the combination
([run](benchmarks/2026-11-29-i7-8086k-arc-a770-q8-kv/README.md)). The same host path also takes
`KINDI_KV=k8v4` (q8_0 K, symmetric 4-bit V, gated by `KINDI_KV_EXPERIMENTAL=1`): 208 MiB instead
of 272 (q8_0) or 512 (f16) at 8,192 context, the same 16 tokens, 228.123 ms/step versus 229.532
and 222.747 ([run](benchmarks/2026-11-29-i7-8086k-arc-a770-k8v4-kv/README.md)). The v0.8.0 merge
had dropped CUDA's `q4_block` helper while keeping `k_store_k8v4`; it is restored and pinned by a
source test (no CUDA compiler on this host).

**Qwen4-35B-A3B (2026-12-05).** Unsloth's 2-part `UD-IQ4_NL` file (30.8 GiB, 41 blocks) now has a Qwen4 expert path:
`tools/qwen4_arc_reference.py --device Arc` runs the routed Q4_K/IQ4_XS/Q5_K gate/up/down matvecs on the A770 through
`kindi/intel_q4k.py`, `kindi/intel_iq4xs.py` (next to the existing Q5_K/Q6_K kernels) and
`kindi/qwen4exp_arc.py`, with an auto-sized LRU hot set over whole experts (a quarter of device
memory, clamped to 2-4 GiB and capped at 13 GiB; after the 2026-12-11 S2 reserve fix the 16 GiB
A770 keeps 11.7 GiB, and the recorded 13 GiB rows use the old rule or an explicit budget). The dense layers, attention, the shared expert
and the 10.7 GiB per-layer embedding table stay in the fp32/host reference. `blk.40` is the file's MTP block
(`nextn_predict_layers=1`), so the reference and CPU engines run 40 main layers, not 41. This is a reference forward,
not a serving engine: no OpenAI server, batched prefill, prompt cache or tok/s claim, and no full-device residency
(the main-layer experts alone are 17.0 GiB). `kindi intel-support FILE --device-name Arc` reports the geometry and the
command. Live on the A770, the 5-token prompt `The capital of France is` gave ` Paris.` (ids `[11751, 13]`), 40
layers, prompt 91.243 s, one decode 2.393 s and 1,093 cached experts (1.95 GiB, 0 evictions); no token-exact gate or
speed claim
([run](benchmarks/2026-12-05-i7-8086k-arc-a770-qwen4/README.md)).

**2026-12-08 external Vulkan fast path.** llama.cpp b13065 (`5bc3f57a4`, Vulkan) loads the
same two-shard IQ4_NL file and runs two 64-token sessions at **25.43 ± 0.57** and
**26.18 ± 0.52 tok/s** generation. At 2,048-token server context, warm OpenAI requests
measured **25.95 / 26.20 tok/s** in one session and **21.89 / 20.36 tok/s** in a later one
(**20.36-26.20 tok/s** warm overall). Prefill was **65.79 ± 2.32 tok/s** at 512 and **70.30** at
2,048 in the first session, and **186.03 ± 9.67** / **199.80** in a second session; the
cause of that difference was not isolated, so generation is the stable figure. The working placement is
`-dev Vulkan0 -ngl 99 -ncmoe 12 -ot per_layer_token_embd=CPU -lm mmap -lzm on -fa on`:
28 layers' experts on the A770, 12 layers' experts and the 10.7 GiB PLE table in host RAM.
This is an external llama.cpp path, not Kindi's native Arc engine; it has no Kindi pack or
server route, does not run the file's MTP block, and the native Qwen4 Arc reference remains
at about 1.3-1.4 tok/s. Commands and raw logs:
[run](benchmarks/2026-12-08-i7-8086k-arc-a770-qwen4-vulkan/README.md).

**2026-12-07 Qwen4 sync cleanup.** `Q5KMatVec.matmul` relied on a blocking
`clEnqueueReadBuffer` but called `clFinish` first, adding a second host round trip to every
Q4_K/IQ4_XS/Q5_K/Q6_K GEMV (960 per Qwen4 token). A clean same-tree warm A/B removes the
finish and moves Qwen4 decode medians from 0.843 s to 0.732 s (about 13.2%), with the same
ids; warm prompt stays ~1.6-2.0 s. A failed read best-effort drains the queue before the
input buffer is released, and tests pin both the no-extra-finish
success path and the error path. This is still only ~1.3-1.4 tok/s warm and far from the
20-25 tok/s target because the reference's dense, attention, shared-expert and PLE work stays
on the host. Focused Arc suites: 57 passed.
[run](benchmarks/2026-12-07-i7-8086k-arc-a770-qwen4-clfinish/README.md)


The kernel inventory - every op one 27B decode step needs, what the Arc code has of it, and the
cheapest-first build order - is kept separately in [INTEL-ARC-KERNELS.md](INTEL-ARC-KERNELS.md).
It is a planning review: its estimates are labelled, and the measured figures it quotes come from
the pages below.

### Qwen4 host path in C (2026-12-10, no claim)

The 35B-A3B Qwen4 host path (PLE embeddings, dense products, mixers, Gated DeltaNet, QSA, router, shared expert)
now runs in C on this host (`kindi/fnmodel.c` FM_Q4 through `kindi/qwen4moe_c.py`, portable pool in
`kindi/fncpu_pool.c`, routed experts on the card) and measures **2.49 tok/s decode** with the same 5-id prompt,
2.1x the Torch-host native reference; 1.99 tok/s end-to-end. The first five ids match that reference, then the
int8-quantized dense arithmetic diverges. A 22-token sentence prompt also runs (0.82 tok/s decode). 12 logical
threads are 5x slower than 6 physical cores, so the pool defaults to the physical core count. Numbers and commands:
[`benchmarks/2026-12-10-i7-8086k-arc-a770-qwen4-c-host/`](benchmarks/2026-12-10-i7-8086k-arc-a770-qwen4-c-host/README.md).
This is a native reference path, not a server or a support claim.

**Q8_0 dense products on the card (2026-12-10).** `kindi/intel_q8k.py` adds a Q8_0 GEMV kernel (34-byte block:
fp16 scale + 32 signed values, dequantized inside the dot product) and `kindi/qwen4arc_dense.py` keeps the
Qwen4 file's Q8_0 dense group on the card: the 10 attention layers' Q/K/V/output projections and all 40 shared
experts, 423 MB, called from `fnmodel.c` through `fm_set_dense_hook`. It is correct but **not faster**: with
both arms alternating in one process the host path gives 2.460 tok/s decode and the card 2.349 (4.5% slower;
a 25-token prompt: 2.443 against 2.346), because one GEMV round trip on this driver costs ~324 us, 247 us of
it the blocking readback, and a decode token needs 120 of them. The card arm matches the Torch reference's 8
ids where the host arm differs at steps 6 and 8. `--dense on` selects it; the default stays the host path.
The greedy token loop also runs in C now (`fm_generate`: prompt chunks, the argmax and every later step, with
per-step times), and its paired A/B is **2.459 against 2.445 tok/s** decode: the loop was not the bottleneck
(the Python work it removes is ~0.06 ms of a 400 ms token). The measured per-token Python cost left in the
step is **40.5 ms (8.4%)** inside `ArcExperts.forward`, beside 284 us per expert GEMV and 806 us per upload.
Numbers: [`benchmarks/2026-12-10-i7-8086k-arc-a770-qwen4-c-host/`](benchmarks/2026-12-10-i7-8086k-arc-a770-qwen4-c-host/README.md).

## M2 next kernel: norm+fold and the embedding row (2026-11-26)

The kernel plan (`INTEL-ARC-KERNELS.md`) put K1 `norm_fold` first - 193 calls a token, a dependency of
every matvec - and K2 `embed_row` at half a day. Both are now OpenCL C in `kindi/intel_layer.py`,
transcribed from `kcpu.c`'s `rmsfold()`/`fold()` and checked against a numpy transcription of it; the
run is [the norm+fold page](benchmarks/2026-11-26-i7-8086k-arc-a770-norm-fold/README.md) (claim
`arc-a770-norm-fold-20261126`).

**One call costs 43.09 us at the 2B's width, and 45.99 / 45.50 / 54.33 us at the 27B's 5,120 / 6,144
/ 17,408**, two enqueues each. Priced at the plan's 193 passes that is **9.38 ms/token in 386
enqueues**. Most of it is the launch: a no-op kernel costs **10.99 us per enqueue** here and one
launch from idle costs **317.30 us**, so the floor alone is ~4.2 ms. K1 as two kernels per call is
not the shipped shape - the fold belongs inside the layer's own launch, beside the matvec that reads
`xp`.

**There is no fp64 on this driver.** `kcpu.c` sums the squares in double; the same sum carried as a
two-float pair reproduces the CPU's float in **8 of 12** random vectors at width 2,048 and **10 of
12** at 6,144, and when its last bit differs the folded vector moves by one ulp - `xp` differs by at
most **2.86e-06** and **7.15e-07** on those vectors. That is inside the plan's ~1e-5 bar for this
chain, so the Arc path's gate is `kindi verify`, not bit-equality; say it that way in the report.

**K2 needs no kernel.** One `token_embd.weight` row is **544 B** (16 phases x 32 bytes of base-3
trits and one fp16 scale per phase), a host read; its fold is K1's second kernel with unit weight and
unit scale, **27.99 us** and **0 differing** elements against `kcpu.c`'s embed. Half a day of the plan
is therefore zero, and the row decode stays on the host beside the token id.

A butterfly detail worth keeping: walking each stage in blocks leaves the last stage's pairs on one
lane, and those dependent local-memory reads dominate the call; walking the stage flat, one pair per
lane, keeps the CPU's arithmetic and costs less than half. Barriers were never the problem.

## M2 resident decode: 1.7x, and the 80% gap (2026-12-05)

The opt-in `KINDI_INTEL_RESIDENT=1` path (`intel-run --resident`, `intel-step --resident`) now keeps
the residual stream on the card for the whole layer loop. The layer's pending block output is folded
into `h` by `rms_sum` (`add == 2`) at the next norm, and only the embedding row enters and the final
logits row (or argmax) leaves. Measured on the A770, eight greedy tokens per pack: **2B 58.928 ->
34.121 ms/token (1.73x, 29.31 tok/s)**, **4B 86.492 -> 48.223 (1.79x, 20.74)**, **9B 97.838 -> 59.276
(1.65x, 16.87)** and **27B 218.517 -> 126.002 (1.73x, 7.94)**; 22% of the enqueues go away with the
per-layer reads and uploads. The 27B teacher-forced oracle is token-exact for two steps, max
|dlogit| 1.109e-04. This is still M2. The server path stayed host-attention until 2026-12-07, when
it moved to the resident loop with a host K/V mirror (see the 2026-12-07 server A/B below); no
support claim moves. The 27B is at 22% of the P100's 36.0 tok/s, so the 80% row
(~28.8-30.7 tok/s) needs the 4-launch/layer fusion, not a different arithmetic. The 5-trit pack is
implemented (18.75% fewer code bytes and 17.65% fewer ternary bytes on its per-phase layout; 8-token
median-of-run-means 223.632 vs 227.754 ms/token, teacher-forced 130.418 vs 124.642 ms/step) and is not
a speed claim: [5-trit page](benchmarks/2026-12-06-i7-8086k-arc-a770-5trit/README.md).
INT4 is 2x the current 2-bit pack and DPAS does not help a batch-1 GEMV. Full comparison and the
corrected v0.9.0 rows: [resident page](benchmarks/2026-12-05-i7-8086k-arc-a770-resident/README.md).

**2026-12-05 fusion follow-up:** the resident layer now fuses its four small-kernel pairs by
default: residual/RMS/fold (`norm_fold`), FFN silu+fold (`silu_fold`), GDN mix+fold
(`gdn_mix_fold`), and the second norm+fold. The 27B drops from 1,527 to 1,286 launches per token
and the paired A/B saves 4.212 ms/token (2.9%); the 2B saves 6.34% and the 4B/9B 2.86%/5.78%.
The 27B teacher-forced gate is still token-exact (max |dlogit| 1.11e-04). This is **four launches
removed per GDN layer**, not four launches per layer total; applying the 4.212 ms delta to the
tracked 126.002 ms row projects ~121.8 ms, still 3.74x from the 30.72 tok/s target. Evidence
[fusions page](benchmarks/2026-12-05-i7-8086k-arc-a770-resident-fusions/README.md).

**2026-12-07 launch-count follow-up:** the resident 5-trit 27B step is now **119.012 -> 55.025
ms/token (8.40 -> 18.17 tok/s, 2.16x)** with **1,286 -> 645 enqueues** per token on the same
host and prompt. The work-group GEMV keeps the phase split but sums it in local memory, one
launch covers each of qkv+gate, q/k/v and gate+up, `ssm_gates_conv` merges the independent gate and
conv passes, `gdn_delta` folds the L2 normalization in, and `qk_norm_rope_wg` gives each q/k row a
work-group, while `attn_decode_wg` runs one 256-lane work-group per head for up to 2,048 decode
positions (the longer-context path keeps `attn_decode`). The 4-trit pack moves 123.380 -> 62.379 ms/token (1.979x) on the same prompt; the 5-trit
path is the one that reaches 2x. The 30.72 tok/s target is still 1.70x away. Eight greedy tokens are
identical (` Paris.<|im_end|>`); the 27B teacher-forced step is 1/1 token-exact, max |dlogit|
1.69e-04, 645 enqueues. The server path was re-measured on this base-source 5-trit pack on
2026-12-08 (below). Evidence
[speedup page](benchmarks/2026-12-07-i7-8086k-arc-a770-5trit-speedup/README.md).

**2026-12-09 kernel follow-up:** `norm_fold` keeps every Hadamard block in local memory and pays
one stage-barrier set per norm instead of one per block, and `gdn_delta` batches eight `M` rows per
load while keeping the same i-ascending sums. The same 5-trit pack moves **55.025 -> 49.69
ms/token (18.17 -> 20.08 tok/s)** and the 4-trit pack **62.05 -> 56.77 ms (16.11 -> 17.63 tok/s)**,
same tokens, 645 enqueues; the 5-trit queue profile is 35.7 ms GPU + about 13.9 ms unaccounted
overhead (host and launch, not split), with GEMV at ~220 GB/s. An eight-row grouped GEMV was inside run noise (20.00 against 19.96 tok/s) and was
reverted; 1/12/16 phase parts were slower, so the 28-part four-row group stays and the next lever is
launch count. Evidence [page](benchmarks/2026-12-09-i7-8086k-arc-a770-27b-norm-delta/README.md).

**2026-12-07 server resident A/B:** the server now uses these resident kernels by default, with a
host f16 K/V mirror filled lazily at checkpoints/saves and uploaded on a restore. On the dense 4-trit
27B, same host/pack/ctx 2048/prompt/request body, the old host-attention arm was **5.59 tok/s** and
the resident arm **15.68 tok/s (2.81x)**; cold TTFT fell **3.606 -> 1.737 s**, and the first warm
request **1.512 -> 0.862 s**. The engine-only decode is **61.646 ms/token (16.22 tok/s)**. The
teacher-forced token check, saved-opening restore and branch/checkpoint restore pass on the resident
default, and the parked-resume test compares full logits against a fresh CPU read (the branch test
does too); a CPU cache test also resumes a 2,000-token parked conversation across multiple blocks.
The full server test file in one process hit a 32 GiB harness MemoryError, so its four tests were run
separately (with a `T:` basetemp after the C: temp drive filled). The 30/150 tok/s targets remain unmet, and this moves no support claim. Evidence
[server-resident page](benchmarks/2026-12-07-i7-8086k-arc-a770-server-resident/README.md).

## Goal

Kindi should support the Intel Arc A770 16 GB as a first-class Kindi platform:

- one A770, without a CPU layer worker;
- two A770 cards in one process;
- one or two A770 cards with the CPU in tandem (layer split), not merely a separate CPU server.

The CPU-only engine remains supported and unchanged. The target is the same contract as the NVIDIA
cards in [CARD-SUPPORT.md](CARD-SUPPORT.md#what-supported-means-here): the installer offers the setup,
the advertised model loads and serves, `kindi verify` passes, the prompt cache works, two-card and
tandem modes pass the same checks, and the result is documented with measured numbers.

A working llama.cpp or OpenVINO installation on the same card is useful as a baseline, but it is not
Kindi support. The Kindi engine, pack format, prompt cache and server contract must be the ones that
run.

## Scope

| configuration | target |
|---|---|
| one Arc A770 16 GB | first support target |
| two Arc A770 16 GB | second target, two independent cards; this is not SLI/CrossFire |
| CPU + one A770 | tandem layer split; first for the models the CPU engine already supports |
| CPU + two A770 | last target; more exchange and scheduling surface |
| Arc A770 8 GB, A750, integrated Arc | not in the first support claim; integrated graphics are a separate investigation ([INTEL-IGPU-TANDEM.md](INTEL-IGPU-TANDEM.md), [REQ-0021](development/requirements/REQ-0021.md)), retargeting the same GPU layer |
| Windows | not the first target; the installer, Docker images and current GPU stack are Linux-first |
| mixed Arc + NVIDIA/AMD | not supported; the two-card path requires two identical Arc devices |

The A770 16 GB is the target because it leaves room for the 27B weights, its K/V cache and a useful
context. The official specification lists 16 GB GDDR6, 32 Xe cores, a 256-bit memory interface and
oneAPI/OpenVINO/OpenCL/Vulkan support. The relevant question for Kindi is not the marketing TOPS
number; it is whether the custom ternary kernels and the exact output can be reproduced.

## Host prerequisites

The first environment is Linux x86-64:

- an Intel Arc A770 16 GB with the kernel driver loaded and a render node under `/dev/dri`;
- a supported Ubuntu release and a pinned oneAPI DPC++/SYCL release with Level Zero and the Intel
  compute runtime (do not assume the CUDA image's Ubuntu 18.04 userland is supported);
- Docker with `/dev/dri` passed into the container and the user in the `video`/`render` groups;
- Resizable BAR/Above 4G Decoding enabled in UEFI for an advertised performance result;
- enough PCIe slots and power for two cards; there is no NVLink on Arc.

Intel's guidance is that Arc can work without Resizable BAR but loses expected performance. Kindi
will therefore record ReBAR, PCIe link width/generation and the UEFI state for every benchmark. A
no-ReBAR machine may be functionally correct, but it is not a performance-supported configuration.

## Why this is a new backend

The CUDA, ROCm and CPU paths cannot run this model on Arc, so a new GPU backend is required; the current OpenCL implementation is that backend's first runnable path:

| path | why it does not work for Arc |
|---|---|
| CUDA/CuPy | CuPy targets CUDA; Arc needs Level Zero/SYCL |
| ROCm | the ROCm/HIP path is for AMD GPUs |
| CPU engine | runs on the CPU only; it has no GPU kernels |
| llama.cpp SYCL | a useful reference and baseline, but replacing Kindi's engine would lose the pack format, cache, server and exactness contract |
| OpenVINO | a separate model runtime; it would not run Kindi's ternary kernels or `kindi verify` |
| ZLUDA/CUDA translation | unsupported, driver-fragile and not something to advertise as a Kindi backend |

The original plan selected **SYCL/oneAPI with Level Zero**, but that is not the current
implementation. The runnable Arc path is **OpenCL C** (`intel_step`/`ArcEngine`); the backend
decision remains open because the existing OpenCL GEMV and q8/ternary GEMM have no same-workload
SYCL/ESIMD comparison. The `llama.cpp` SYCL backend shows that the hardware and toolchain are
viable; it is not the Kindi implementation. Do not treat SYCL as selected until the prefill DPAS
bake-off is recorded.

### Backend decision status (2026-12-04)

The external proposal to choose a backend from GEMV bandwidth and int8 matrix throughput is
directionally right, but those two numbers are not yet a like-for-like comparison:

- **OpenCL GEMV:** 219-228 GB/s on the real 27B pack (persistent work list), with 253 GB/s on the
  synthetic work list and a 385 GB/s raw-read ceiling. This is vector-code bandwidth, not XMX.
- **OpenCL q8/ternary GEMM:** 62.2-67.8 GFLOP/s at 512x512x4096 across the recorded sessions; the
  kernel uses q8 activations, ternary weights and byte-wise dots, not dense int8 x int8 XMX.
- **ESIMD DPAS pilot:** correct on 5/5 selftests at ~1e-7, but 78.1 GB/s at M=1 (about 14% of
  560 GB/s) against its 336 GB/s gate. It is evidence against a DPAS decode rewrite, not a
  controlled comparison with the OpenCL GEMV.
- **SYCL/Level Zero:** only the vector-add smoke exists; there is no SYCL GEMV or int8 kernel. The
  probe does not currently discover `icpx`/`sycl-ls` on this shell, so no new SYCL number can be
  produced without setting `KINDI_ONEAPI_ROOT`.
- **OpenCL DPAS:** the driver advertises `cl_intel_subgroup_matrix_multiply_accumulate`, and
  `intel-caps` records it as advertised-but-unverified. No tracked kernel has launched the builtins
  or checked their output/throughput; do not treat the extension string as a working DPAS path.

**Decision for now:** keep OpenCL as the engine implementation and do not port the backend to SYCL
on the current evidence. The only performance case for SYCL is a prefill DPAS win. Before any
rewrite, run the same shapes through OpenCL DPAS and SYCL/ESIMD: exact output on 17,408 x 5,120 GEMV
and 512 x 512 x 4096 / 512 x 17,408 prefill, with at least 1.3x prefill GFLOP/s and no decode
regression as the switch gate. Record the result as a claim page; until then this is a decision
record, not a support claim.

## Current code reality (audit, 2026-11-10)

| area | current behaviour | impact |
|---|---|---|
| engine selection | `KINDI_DEVICE=intel` builds `kindi.intel_engine.ArcEngine` for dense Bonsai packs (2026-12-04); `KINDI_DEVICE=cpu` and the default CUDA/ROCm path are unchanged | the 27B, 2B, 4B and 9B server paths are hardware-checked; the installer path is still pending |
| kernels | 22 `.cu` files with CUDA/HIP preambles; runtime compilation through CuPy/NVRTC or hipRTC | an OpenCL host launcher and kernels exist (`intel_step.py`, `intel_layer.py`, `intel_pack.py`); there is still no SYCL port |
| plan engine | `kindi/spec.py`, `kindi/tp.py`, `kindi/tcf.cu` and `kindi/tc*.cu` use CUDA driver functions, CUDA graphs and tensor-core plans | the first Arc path must use the plain engine; graphs and TC plans come later |
| prompt cache | `ArcEngine` presents CPU-shaped host `M`/`conv`/`Kc`/`Vc`; resident/device attention keeps K/V on the card and fills the host mirror lazily for checkpoints/saves, uploading it after a restore. Saved openings/turns need f16 K/V; the fingerprint also names the pack's model, dimensions, trit layout, source format and source SHA, so different Arc packs cannot share state | `Openings`/`Turns` work on the Arc; q8_0/k8v4 stay probe-only; a pack/layout change is a cache miss, not a wrong resume |
| server | dense `kindi serve` routes `KINDI_DEVICE=intel` through `make_engine`/`BonsaiBackend` to `ArcEngine`; the resident layer loop is the default (`KINDI_INTEL_SERVER_RESIDENT=0` keeps the host-attention A/B) and the server samples from the full NumPy logits row (K11 stays off); the server goes to `auto` split-K by default (K=8 on the 8-head 2B, K=4 on the 16-head 4B/9B, K=16 on the 24-head 27B; `KINDI_INTEL_ATTN_SPLIT=0` opts out; the 27B rows below predate K=16, which measures 79.18 -> 62.64 ms/token at 2,049 keys, `docs/benchmarks/2026-12-14-i7-8086k-arc-a770-driver-9261/`) | 27B, 2B, 4B and 9B server/cache tested on the A770 (27B 2 passed, 151.99 s; 2B 3 passed, 16.46-21.14 s; 4B and 9B `tests/test_intel_server.py` 6 passed / 1 skipped each, 114.97 s and 208.23 s at ctx 2048, a 4K saved-opening restore is bit-identical on both (4,095-token prefix, 48 device K/V rows scribbled before the load, a K row read back byte-exact, max |dlogit| 0), `kindi verify` is token-exact on both against the bundled llama.cpp references (4/4 prompts; the 4B 40/40 each, the 9B 40/40, 40/40, 13/13, 40/40; the 3,014-token row 32/32; ctx 3,072), and the regression harness now has `4b`/`9b` cases whose 4K prefill is **93.54 -> 58.08 s (1.61x)** at 4B and **127.33 -> 92.10 s (1.38x)** at 9B in an explicit K=4 sweep (K=2 was 69.89/104.20; K=8 did not beat it at 58.46/92.34), same ids, and auto now selects K=4 for these 16-head packs; a three-run 2K/4K server matrix with K=4 is 4B **30.74 s / 63.7 tok/s** and **67.92 / 52.8**, 9B **49.27 / 41.3** and **105.69 / 36.6**, 2B **17.79/107.2**, **37.87/93.5** and **72.36/81.7** (K=8), 27B 135.06/13.7 and 327.43/10.4 (K=0, 0 split calls), 4B/9B at 8K are **135.46/42.8** and **201.14/31.0** (ctx 12,288), and the 5-trit 27B pack is **121.03 / 14.9** (3-token decode) and **299.60 / 11.1** (32 tokens) with the same reply hash; the 2B file with split auto is 6 passed / 1 skipped, 32.64 s); the 27B resident A/B is 5.59 -> 15.68 tok/s; split-K on the 2B server takes a 2,295-token prompt from 27.66 to **17.79 s TTFT** and decode from 56.7 to **107.2 tok/s**, and 4,580 tokens from 77.12 to **37.87 s** and 36.7 to **93.5 tok/s** (K=8; the earlier K=4 arm was 19.10/94.1 and 43.64/76.7); the 2B HTTP test streams the same content and checks `/metrics` counters; device counts/fit reporting includes Arc (`cards`, `models`, `intel-support`) |
| installer | `install.sh` detects NVIDIA with `nvidia-smi` and AMD through `/dev/kfd`; there is no Intel path | detection and a container image are release work, not the first correctness milestone |
| CPU engine | whole-model C engine; verified for 2B/4B/9B, not 27B; per-layer `kc_embed`/`kc_layer`/`kc_head` entry point added 2026-11-11, but no placement or GPU handoff | CPU+Arc tandem now has the CPU primitive; it still needs layer placement, state ownership and an Arc backend |
| CPU+GPU tandem | dense Bonsai `TandemEngine` exists (token-exact on 2B/9B); CPU+Arc still needs an Arc backend and layer placement/ownership — the NVIDIA tandem does not transfer | CPU+Arc tandem is the last milestone, not an offload flag |

The 22 kernel files include the core Bonsai path (`kindi.cu`), prompt/chunk GEMM
(`chunk.cu`, `chunk1.cu`), speculative/plan kernels (`spec*.cu`, `tcf.cu`, `tcl.cu`, `tcp.cu`),
tensor-core variants (`tc*.cu`, `tca*.cu`), Gemma 4 kernels and Nanbeige kernels. A single-card 2B
path does not need all 22; it does need the core ternary matvec/GEMM, attention, GDN/recurrent
state, norms and the output head.

## Backend design

### Selection and packaging

- `KINDI_DEVICE=intel` selects the new backend; the default `gpu` stays NVIDIA/AMD until Arc is
  verified. Auto-detection is added only after the single-card path passes.
- `KINDI_INTEL_DEVICES=0` or `0,1` selects the visible Arc devices. `KINDI_CARDS=2` keeps the
  existing two-card meaning.
- `kindi/info` must report the device name, PCI/Level Zero identity, oneAPI/Level Zero versions,
  driver version, VRAM, ReBAR state and the fitted context.
- `docker/Dockerfile.intel` is a separate image with oneAPI/SYCL, Level Zero, the Intel compute
  runtime, Python and the existing server dependencies. It must not inherit the CUDA 10.2 image.
- `install.sh` gets an Intel branch only when the backend can pass the acceptance gate; a detection
  message alone is not support.

### Python/C++ boundary

The engine will use a small C++/SYCL library with a C ABI, called through `ctypes` like
`kindi/kcpu.c`, rather than requiring a new Python array library:

```
kindi/intel.py          Engine, backend selection, pack upload, exact-head path
kindi/sycl/ksycl.cpp    SYCL kernels and USM allocation/copy/launch entry points
kindi/sycl/CMakeLists.txt or a documented icpx command
libksycl.so             built for the pinned oneAPI image and DG2 target
```

The library owns `sycl::queue`, USM allocations, kernel launches and events. Python owns the pack
layout, tokenizer, cache policy and server contract, as it does for the CPU and CUDA engines. Start
with an AOT build for the DG2 target so the image does not depend on a runtime compile on the user's
machine.

Do not use XMX as the first correctness step. The ternary weights are not a native XMX format; the
first port should preserve Kindi's arithmetic with plain SYCL work-items/subgroups, then measure
whether INT8/INT4 packing or XMX improves the memory-bound decode path without changing the output.

### Kernel order

1. Pack upload and the exact output head; a synthetic vector-add/GEMM smoke test proves the device,
   USM and launch path before a model is loaded.
2. The 2B plain path: embedding, RMS norm, ternary matvec/GEMM, attention, GDN/recurrent state and
   the exact head. No fast head, plan engine, tensor cores or speculative drafting.
3. Chunked prompt/prompt cache, then the server's non-stream and stream paths.
4. 4B and 9B; then 27B and its context fit.
5. The two-card engine and CPU+Arc tandem only after the single-card 2B verify is stable.

The first port keeps the existing pack layout. Re-packing for a different memory layout is a
performance step, not a prerequisite for correctness.

### Two Arc cards

Two cards are independent devices. Start with a layer split:

- contiguous layer ranges per card, with one worker/queue per device;
- hidden-state exchange through host-visible USM unless measured peer access is available;
- K/V state stays with the layers that own it;
- a context reserve derived from the smaller card;
- exact output and no race under repeated runs.

Tensor parallel/sharded weights can follow if the layer split does not meet the performance gate.
The CUDA `kindi/tp.py` is a design reference, not reusable code; it depends on CUDA graphs and
CuPy device handles.

### CPU + Arc tandem

This is not "run an Arc server and a CPU server at the same time". It means one model whose layers
are split between the CPU engine and one/two Arc cards:

- add a per-layer CPU execution API to the CPU engine (the current C engine runs a whole model);
- define a layer scheduler and pinned/host-visible staging path that works with SYCL USM;
- keep the CPU and Arc copies of the model state consistent at every boundary;
- preserve exact output;
- measure against Arc-only and CPU-only on the same model and context.

The dense Bonsai CPU+GPU tandem runtime exists on the measured NVIDIA host ([TANDEM-RUNTIME.md](TANDEM-RUNTIME.md)),
and the CPU engine has a per-layer entry point. No CPU+Arc tandem runtime exists: Intel Arc still needs
its own backend, so CPU+Arc tandem starts with 2B/4B/9B once that backend exists and waits for the
relevant models, not merely an Arc port.

### Configuration

Provisional names (not implemented):

| name | meaning |
|---|---|
| `KINDI_DEVICE=intel` | select the Arc backend |
| `KINDI_INTEL_DEVICES=0` / `0,1` | visible Arc devices |
| `KINDI_CARDS=2` | two-card layer split |
| existing `KINDI_CTX` | context request; fit to the card/available memory |
| existing `KINDI_HEAD=exact` | required for the first support claim |

Unsupported acceleration switches must fail clearly on Intel, not silently fall back to a different
arithmetic path: no `KINDI_TC`, `KINDI_SPEC`, `KINDI_FD`, fast head or `k8v4` in the first claim.

## Milestones

| milestone | deliverable | gate |
|---|---|---|
| **M0** Architecture audit | this page; 22-kernel inventory; backend boundary and scope | this page names every affected path and the unsupported options |
| **M1** Hardware qualification | one A770 16 GB on Linux; oneAPI/SYCL/Level Zero; `sycl-ls`; ReBAR and PCIe state | device is visible with 16 GB; ReBAR state recorded; CPU and llama.cpp SYCL baselines run |
| **M2** Backend smoke test | memory path, runtime-compiled OpenCL vector-add/GEMM and the phase-parallel pack-layout ternary GEMV: measured on the Windows rig through OpenCL; still needs `libksycl.so` and Kindi device selection | the smoke binary runs on the A770 with no CPU fallback |
| **M3** Single-card 2B exact | plain engine, exact head, `kindi verify` | **passed for Bonsai 2 2B (2026-12-07): 4/4 prompts, 40/40 tokens each, exact head; no fast/spec/TC** |
| **M4** Server and cache | `kindi serve`, non-stream/stream, prompt cache, health/metrics | **passed for Bonsai 2 2B (2026-12-07): 3 hardware tests (HTTP stream/metrics plus cache), 10-token cache hit; installer remains M8** |
| **M5** 4B/9B/27B | model matrix and context fit | exact verify for each advertised model; 8K/24K stability measured |
| **M6** Two Arc cards | layer split, two queues, host exchange | 27B exact; dual is at least 1.3x single-card at the same context; no exchange race |
| **M7** CPU + Arc tandem | per-layer CPU API, scheduler, 1/2 Arc | exact; at least 1.15x Arc-only, or it enables a model/context that Arc-only cannot fit |
| **M8** Installer and support claim | Intel container, detection, docs, CI/manual matrix | installed setup passes the same checks as the NVIDIA rows; no hidden environment override |

M1 is **partly measured on the Windows host (2026-11-22)**. The card is installed and enumerable:

| evidence | value |
|---|---|
| device | Intel Arc A770, PCI `8086:56A0`, 16,384 MiB |
| driver | 32.0.101.9175; the display class also registers `ze_intel_gpu64.dll` 32.0.101.9175 |
| Level Zero | loader 1.33.1, `zeInit` 0, 1 driver / 1 device |
| CPU baseline | 2B/4B/9B `verify` 4/4 token-exact, 22.2/11.1/6.5 tok/s at ctx 1,024 |
| open | oneAPI/SYCL (`sycl-ls`), ReBAR, PCIe link state, llama.cpp SYCL baseline |

That is hardware qualification, **not M1 passed**: the gate also asks for the pinned oneAPI/SYCL
toolchain, the ReBAR/PCIe record and the llama.cpp baseline, and none of those exist on this host.
Windows is not the first support target, so this run does not move the support claim either. M2's
memory and device-kernel halves are now measured (Level Zero copies and runtime-compiled OpenCL);
`libksycl.so`, a SYCL kernel and Kindi device selection remain open. The next step is the SYCL
vector-add smoke planned below (oneAPI on Windows; a Linux host is the plan's target); record every
future run in
`docs/benchmarks/<date>-<host>-arc-a770/`.

### M2 memory path (partial, 2026-11-22)

`python -m kindi intel-smoke --mib 16 --json` passes on the Windows A770 through the installed Level
Zero loader. It creates a context, allocates one device-USM buffer and two shared-USM staging
buffers, fills a known byte pattern into the source, copies host -> device -> host through a command
list and a synchronous command queue, and compares all 16 MiB. Measured: **pass, 0 mismatches,
11.6 ms** ([l0-smoke.json](benchmarks/2026-11-22-i7-8086k-arc-a770/l0-smoke.json)). The command is
implemented with `ctypes` in `kindi/intel_l0.py`; there is no compiled kernel and no CPU fallback.

Three driver findings are recorded because each one made a successful-looking call produce zeros:

- `zeMemCopy` is absent from loader 1.33.1; copies must go through a command list and queue.
- Queue group 0 advertises `COMPUTE|COPY|COOPERATIVE` (`flags=0x7`) and accepts copy commands, but the
  copy does not happen. Group 1 is the copy-only engine (`flags=0x2`) and executes it. Selection now
  prefers a copy-only group instead of assuming ordinal 0.
- A host-USM destination produced zeros after the copy; shared USM is the working host-side staging
  buffer on this driver.

This is the memory/queue half of M2 only. It does not run a kernel, GEMM, model or Kindi engine, and
it is **not M2 passed** and not an Intel support claim.

### M2 kernel path (partial, 2026-11-22)

`python -m kindi intel-cl --json` compiles two OpenCL C kernels with the driver's own runtime
compiler and runs them on the A770, with no oneAPI/icpx and no CPU fallback: a 1,048,576-element
float32 vector-add and a 128x128 float32 GEMM (5 launches timed). Inputs are small integers, so every
partial sum is exactly representable and the host reference must match bit for bit. Measured:
**pass**, 0 mismatches on both, vector-add 6.5 ms, GEMM 0.666 ms for 5 launches at 31.5 GFLOP/s wall
([cl-smoke.json](benchmarks/2026-11-22-i7-8086k-arc-a770/cl-smoke.json)). The driver reports 512
compute units, 15,932 MiB, OpenCL C 1.2 and driver 32.0.101.9175.

Three API findings from the first run are recorded because each one made the probe fail or mislabel
the device:

- `CL_PLATFORM_NAME` and `CL_PLATFORM_VENDOR` are `0x0902`/`0x0903`; the `0x0900`/`0x0901` pair is
  profile/version, which labelled the platform `FULL_PROFILE`.
- `clCreateBuffer` returns `CL_INVALID_HOST_PTR` (-37) for a non-NULL host pointer unless
  `CL_MEM_COPY_HOST_PTR` is set; output buffers must pass NULL.
- `CL_DEVICE_MAX_COMPUTE_UNITS` is `0x1002`; `0x1003` is the work-item dimension count and read 3.

This is the kernel/GEMM half of M2 measured through OpenCL, not SYCL: it proves device compute and
exactness on the card, but there is no `libksycl.so`, no Kindi backend or engine path, no model and
no support claim. `kindi intel-cl` is a qualification probe, not a backend entry point.

### M2 packed ternary GEMV probe (2026-11-23)

`kindi intel-ternary` is the first probe over the pack's actual ternary layout instead of dense
float kernels. It builds a matrix with `convert.phase_bytes` (4 trits per byte, byte = t0 + 3*t1 +
9*t2 + 27*t3, stored `[column/4][row]`) and one fp16 scale per 128 weights (`[column/128][row]`,
widened to float32 on the host), uploads those two buffers unchanged, and runs one OpenCL C GEMV
kernel on the A770. The host reference decodes the same packed bytes; the activations are small
integers and the scales are 1.0/0.5/2.0/1.5, so every result must match bit for bit rather than
within a tolerance.

Measured on the A770 (driver 32.0.101.9175), one work-item per row, one warm-up and five timed
launches:

| rows x cols | mismatches | warm-up | 5 launches | GFLOP/s (wall) |
|---|---|---|---|---|
| 64 x 1024 | 0 | 4.989 ms | 0.944 ms | 0.694 |
| 128 x 4096 | 0 | 4.637 ms | 2.470 ms | 2.123 |
| 512 x 4096 | 0 | 4.807 ms | 2.437 ms | 8.604 |

Reports: `docs/benchmarks/2026-11-23-i7-8086k-arc-a770/`. This is the on-disk pack layout, not the
engine's load-time 5-trit lane repack (`kindi/layout.py`); the activation is not quantized and one
work-item per row is not a throughput design, so the rates are observations, not a claim. It adds no
backend, model, SYCL path or support row: M2 stays partial. (The 2026-11-24 kernel below keeps this
layout and splits the phase axis instead of running one work-item per row.)

### M2 packed ternary GEMV: phase-parallel kernel (2026-11-24)

One work-item per row left most of the card idle (512 work-items on 512 EUs), so the probe now splits
the 128-weight phase axis: work-item `(row, part)` handles the phases whose `ph % parts == part` and
writes one partial per row, and a second kernel `ternary_gemv_reduce` adds the parts. `--parts`
defaults to one part per phase (capped at 64) because that measured fastest at every shape tried;
`--parts 1` is the 2026-11-23 one-work-item shape. Rows stay the fastest-varying axis, so the loads
that were coalesced before still are.

The split cannot change the result: a part sums at most 64 exactly representable products and the
reduction at most 64 such floats, all integer-valued below 2^24. The probe also checks that on the
host before it launches — `kindi.intel_ternary.partials` computes the same decomposition and the run
refuses a shape where summing the parts differs from the reference — and the device result is still
compared bit for bit.

Measured on the same Windows A770 (driver 32.0.101.9175), 20 launches, three runs per shape, median
run quoted ([page](benchmarks/2026-11-24-i7-8086k-arc-a770-parallel-gemv/README.md)):

| rows x cols | parts | mismatches | 20 launches | GFLOP/s | `--parts 1` | speedup |
|---|---|---|---|---|---|---|
| 64 x 1024 | 8 | 0 | 1.054 ms | 2.49 | 2.825 ms | 2.68x |
| 128 x 4096 | 32 | 0 | 1.081 ms | 19.40 | 8.870 ms | 8.21x |
| 512 x 4096 | 32 | 0 | 1.111 ms | 75.54 | 8.880 ms | 7.99x |
| 1024 x 8192 | 64 | 0 | 1.224 ms | 274.12 | 17.306 ms | 14.14x |
| 2048 x 4096 | 32 | 0 | 1.152 ms | 291.15 | 9.001 ms | 7.81x |
| 4096 x 4096 | 32 | 0 | 1.577 ms | 425.60 | 9.064 ms | 5.75x |

This is still the on-disk pack layout with an unquantized activation, not the engine's 5-trit lane
repack or its Q8 GEMV, and a launch costs about 1 ms of fixed overhead at these sizes. No backend,
model, engine or support claim is added; M2 stays partial. What it does establish is that the layout
decodes exactly at a useful rate with the parallelism spread over phases, which is the shape the
backend's kernel order needs.

### M2 packed ternary GEMV: four rows per work-item (2026-11-25)

The phase split above still left each work-item doing 1,024 single-byte loads with a row-sized
stride. The layout stores a slot's bytes as consecutive **rows**, so `ternary_gemv_part4` loads four
rows of a slot with one 4-byte `vload4`, decodes the trits with `(b * 171) >> 9` instead of integer
division, and keeps the same per-phase int32 accumulation, so its partials are bit-identical to the
scalar kernel. `--kernel auto` (the default) takes it when four rows fit, `--kernel scalar` keeps the
2026-11-24 shape, and a row count that is not a multiple of four takes a guarded path.

Three runs of 20 launches per arm, medians, on the same Windows A770
([page](benchmarks/2026-11-25-i7-8086k-arc-a770-gemv-rows4/README.md)):

| rows x cols | scalar per call | rows4 per call | speedup | effective GB/s (rows4) |
|---|---|---|---|---|
| 1024 x 2048 | 0.0461 ms | 0.0433 ms | 1.065x | 13.13 |
| 2048 x 4096 | 0.0571 ms | 0.0467 ms | 1.223x | 48.29 |
| 4096 x 8192 | 0.0936 ms | 0.0690 ms | 1.357x | 129.88 |
| 4096 x 128 (floor) | 0.0432 ms | 0.0410 ms | 1.054x | 3.80 |

Every arm reports 0 mismatches against the host reference. The 4096x128 shape moves 128 KB and still
costs 0.041 ms per call, so two enqueued kernels cost about 40 microseconds on this driver: below
roughly 2 MiB of packed weights a GEMV is dispatch-bound, and that - not the decode arithmetic - is
what a backend would have to remove next (a single-launch design has to give up either the coalesced
row-major reads or the exact float sum order). No backend, model or support claim; M2 stays partial.

### M2 GEMV: where a decode token's time goes (2026-11-25)

The pack probe above left one question: 143 GB/s against a 560 GB/s spec is either a slow kernel or a
launch-bound one. A sweep over the 27B's own 401 ternary matrices (6.800 GB of codes and scales per
token) answered it on this card
([page](benchmarks/2026-11-25-i7-8086k-arc-a770-gemv-overhead/README.md); every arm is bit-exact
against the host reference at a small shape):

| component of the shipped per-matrix pattern | ms/token | share |
|---|---|---|
| CPU-side enqueue, 802 launches at 8.78 us | 7.04 | 15% |
| reading 6.800 GB at the card's measured 384.8 GB/s | 17.67 | 37% |
| GPU ramp, drain and idle around 401 small launches | 22.67 | 48% |

What the card actually does, so the next round does not measure it again:

- **Practical read bandwidth is 385 GB/s, 69% of the spec**, from a plain `uint4` streaming read over
  318 MB; the same read reaches only 288 GB/s at 8K threads and 375-385 GB/s at 64K-1M threads, so
  the grid has to be large before the memory system saturates. No GEMV arm beat the streaming read.
- **A launch costs 8.78 us** when 802 are enqueued in a batch (9.47 us for a lone one), and a
  `clFinish` after every matrix costs 65 us each: the token goes from 47.4 ms queued to 99.1 ms with
  a finish per matrix.
- **One persistent launch over the work list is 1.76x the per-matrix pattern** (26.87 ms against
  47.38 ms, 253 GB/s), at `parts=1`, which also removes the reduce kernel and the partial scratch. A
  larger grid would lose it: the same single launch at 16K threads takes 91.5 ms because the card
  starves.
- **Work per thread flattens at eight rows**: with the card full, 1/2/4/8/16 rows per work-item take
  46.81 / 36.67 / 31.66 / 29.93 / 29.84 ms. More `vload` width past eight buys nothing.
- **The 401 matrices are small**: 400 of them are at most 23.7 MB, and only the 338 MB output
  projection streams on its own (263 GB/s). That, not the arithmetic, is why the token total is low.
- **Zero-filled weights read up to 2.4x faster than random bytes** at the same configuration
  (memory compression). Every number here uses random weights; a probe on zeros flatters the card.
- A whole-token `parts>1` work list needs a 664 MB partial scratch (4,147,712 rows x 40 parts),
  which is the other reason `parts=1` is the shape to build.

No backend, model or support claim; M2 stays partial.

### M2 pack-reading GEMV probe: a real model's shapes (2026-11-25)

`kindi intel-pack --pack DIR` answers the question before a backend: how fast can the card read a
**converted model's** packed weights at the shapes that model really has? It reads `bcodes.bin`,
`dpm.bin` and `index.json` exactly as `kindi convert` wrote them, uploads the two buffers unchanged,
and runs the four-row phase-split GEMV at every distinct `(rows, cols)` among the pack's ternary
tensors. One tensor of the real pack (the smallest) is decoded on the host at `parts=1` and compared
bit for bit, so "the bytes are read correctly" is checked rather than assumed; the timed runs use
the default phase split.

No Intel-specific converter is needed for this, and none was added: the pack's on-disk 4-trit/byte
layout is exactly what the kernel consumes, and the engine's load-time 5-trit lane repack is a CUDA
detail, not a pack format. A second converter would only appear if a DPAS-specific 2-bit swizzled
layout is adopted as a measured win - that is roadmap row I2, gated like every other idea from this
round (`docs/ROADMAP.md`, "Intel Arc A770 decode hypotheses (2026-11-25)").

The report is a **projection**: the sum of one pass over every ternary tensor, i.e. the memory floor
of a decode token. Attention, norms, the GDN state update and the output head's f32 work are
excluded, so a backend will be slower. It is not a model run, engine result or support claim, and
M2 stays partial (Windows, OpenCL probe, no `libksycl.so`, no device selection in the engine).

### M2 device-capability probe: the hypotheses' premises (2026-11-26)

`kindi intel-caps [--device-name Arc] [--json]` records the capability fields the decode
hypotheses rest on: the OpenCL C profile, the extension list, compute units and clocks,
global memory, the per-allocation cap and local memory. It launches no kernel and allocates
no device buffer, so it is read-only like `intel-info`. Its verdicts are premises, not results:
the OpenCL C 1.2 profile does not itself expose DPAS/XMX, but the A770 advertises
`cl_intel_subgroup_matrix_multiply_accumulate`, so the report marks it advertised-but-unverified
rather than ruling it out; a kernel must build, launch and match a host reference (roadmap row I1)
before it is a path. Whether one 27B code buffer fits decides if the step must chunk codes on
tensor boundaries.
The live run corrects one premise in each direction: `cl_khr_fp16` and the Intel subgroup
extensions (`cl_intel_subgroups` and friends) **are** advertised, so fp16 arithmetic and
subgroup operations are candidates again â€” but an advertised extension is not working
arithmetic. Before any norm, RoPE, or attention work claims fp16, an OpenCL kernel that
computes in half (with the extension pragma enabled) must match a host reference element for
element; before any design leans on subgroups, a kernel using sub-group shuffle or reduce must
prove the reported sub-group size and the result against the same host check. Until those two kernel tests pass, fp16 and subgroups stay premises with the same status as the DPAS row.
The probe also answers which hardware identity a run can claim: neither KHR identity extension
delivers on this driver â€” the UUID query succeeds but writes only a stub, and the PCI bus id comes
back empty â€” so the report records both as null and identifies the card by its (name, memory, driver)
triple instead of guessing. No backend, model, engine or support claim; M2 stays partial.

### M2 cold-tier gate probe (A3, 2026-11-26)

`kindi intel-tier [--mib N] [--json]` asks whether the A770 can serve as the cold-expert
store instead of NVMe: it allocates one expert-sized device buffer, writes a pattern once,
times blocking device-to-host reads with byte-exact verification, and compares against a
rough same-host disk baseline measured in-process. The gate clears only when host-visible VRAM reads beat that baseline by a clear multiple with the chunk fitting the per-allocation
cap; otherwise wiring the tier is not built. The first live run missed against a warm page-cache
baseline, and a re-check against the unbuffered `kindi io` disk rate on the same host still
misses, so no tier is wired and A3 is closed as measured. Copies only: no kernel, model,
engine, tier or support claim.

### M2 Arc-aware placement estimate: `plan --device intel` (A6, 2026-11-26)

`kindi --pack PACK --ctx N plan --device intel` sizes the dense placement (weights plus K/V
at the requested context) against the caps-probed Arc memory instead of CUDA, with no CUDA
needed on the host. The vram line names the probed card and says capacity estimate; the
follow-up and verify lines say there is no runnable Arc command yet and point at `intel-step`
as the probe path. MoE packs and `--portfolio` stay on the existing paths: the former still
needs `--assume-vram-gib`, and the latter compares CUDA placements and refuses `--device
intel`. No backend, engine, model or support claim; M2 stays partial.

This also fixed a shadowing bug that predates the flag: the plan subparser declared its own
`--ctx`, which overwrote a global `--ctx N` with None, so every plan silently ran at the
configured default. The plan-level flag now leaves the global value alone, so the global and
plan-level positions both reach the planner.

### Arc readiness: `kindi intel-support`, Arc in `cards`/`models` (2026-12-04)

Three families now have one read-only answer for "what will the A770 do with this file?"
`kindi intel-support PACK|GGUF` reads only the pack manifest or the GGUF header/tensor index and
prints the family, the path Kindi actually has, resident bytes, the host K/V sizes at `--ctx`,
the fit against the probed card (with a 512 MiB reserve), and the exact command:

- **Bonsai 2.5 27B** - `server` for the measured 2.5 27B pack (model tag plus
  `width=5120`, 64 layers) in the 4-trit layout or the measured base-source 5-trit layout;
  the 5-trit path is refused for the `-mtp` source. The report prices `bcodes`/`dpm`/`f32`
  separately, says whether the code blob must be chunked against the card's per-allocation
  cap, and gives f16/q8_0/k8v4 host K/V at the chosen context. Smaller Bonsai packs and a same-shaped
  Bonsai 2 27B are reported as `probe` (`intel-step`), not as a server path: no Bonsai 2 27B
  pack was run on the card here. `kindi/intel_gate.py` owns that gate for the engine, plan and
  report, so they cannot drift.
- **Dory 1.0** - `reference`; the Q5_K plus Q6_K `ffn_down` tensors are the 270 uploaded
  tensors, the wide/BF16 and Q6_K attention-V bytes stay host-side, and the KV envelope comes
  from `kindi.dory.kv_envelope`. It states that there is no serving engine or KV-cached decode.
- **Inkling 2 Mini** - `none`; the report names the CUDA/NVRTC-only kernels, the device-resident
  weight bytes, and the CPU command. It does not present the CUDA modes as an Arc path.

`kindi cards` now lists the Arc (it previously printed "no GPU found" on this host), and
`kindi models` adds an Arc line plus an `Arc server / CPU` label for the checked
`bonsai-2.5-27b` / `bonsai-2.5-27b-mtp` / `bonsai25-27b` / `bonsai-2b` rows; the Bonsai 2 27B
row stays CPU until its own pack is run on the card. Neither counts Arc as a CUDA card in the
existing `fits` arithmetic. The device row comes from the same
read-only `intel_caps.run_probe` as `intel-caps`; no kernel, model or support claim.

**27B server path, live:** on the A770 with the released 2.5 27B pack, the two hardware tests
pass in 151.99 s: three teacher-forced tokens are token-exact against `cpu.Engine` with logits
within 2e-3, a saved opening restores and decodes the same next token, and a branch restores the
boundary checkpoint including the device-side recurrent state. The actual `kindi serve` route
(after `[kindi] kindi-arc ready` and `engine=ArcEngine`) answered `/v1/models` and a one-token
`/v1/chat/completions` request (`content: "The"`, `finish_reason: "length"`).
`kindi intel-step` on the same pack reports `match: true`, 240.569 ms for the measured step, 1,959 enqueues, and
`kv.device_bytes: 0`. That was the old host-attention default; since 2026-12-07 the server default is
the resident/device-attention path with the f16 device K/V allocated and a host mirror, so
`kv.device_bytes` is nonzero on the server path (the `intel-step` probe's own default is still host
attention). The host-attention path itself no longer allocated the two device vectors: that was
128 MiB not reserved at 2,048 context and 1.5 GiB at 24,576, with no kernel or token change (the
opt-in device-attention path still allocates them). Evidence:
[benchmarks/2026-12-04-i7-8086k-arc-a770-bonsai27b-server/README.md](benchmarks/2026-12-04-i7-8086k-arc-a770-bonsai27b-server/README.md).
Both measured 27B source packs (base and `-mtp`) pass the same token-exact/saved-opening test;
the `-mtp` pack took 87.27 s on 2026-12-07.
That run is a 27B server-path check, not a support claim. The separate Bonsai 2 2B gate passed on
2026-12-07:

**Bonsai 2 2B, exact and served (2026-12-07).** `KINDI_DEVICE=intel python -m kindi --pack
~/.kindi/packs/bonsai-2b verify` builds `ArcEngine`, loads the exact head, and passes all four
bundled llama.cpp prompts at **40/40 tokens each** (`ALL PASS`, **21.9-23.4 tokens/s** across two
runs).
The three hardware checks pass on the same pack in **16.46 s** (**17.12 s** and **21.14 s** in
earlier/later runs;
teacher-forced tokens and logits
against `cpu.Engine`, saved-opening resume, branch/checkpoint restore, and the real HTTP app
streaming the same content as non-stream while `/metrics` reports its counters). The live server
route reports `engine=ArcEngine`, `kv_cache=f16`, and returns the same
`The capital of France is **Paris**.` for non-stream and stream; the repeat request reports
`cached_tokens: 10` and cuts prompt time from 0.83 s to 0.35 s, and `/health` and `/metrics`
answer with the post-request counters (1 request, 17 prompt tokens, 8 completion tokens). A one-off
CPU server comparison returned the same content and usage; CPU equality is not an automated test.
A 2B pack
from another source quantization (`PQ2_0`/`Q2_0`) or the five-trit layout, and a same-shaped
Bonsai 2 27B, remain `intel-step` probes: the server gate names the measured 27B base/`-mtp` and
2B PTQ1_0 source SHAs by model tag, dimensions and source format. The **27B five-trit base-source**
pack is now a server path too (2026-12-08, below); a five-trit 2B and a five-trit 27B converted
from the `-mtp` source remain probes. This is M3 and M4 for the 2B, not M8: the installer, the
Linux target and the support claim remain open. Evidence:
[benchmarks/2026-12-07-i7-8086k-arc-a770-2b-server/](benchmarks/2026-12-07-i7-8086k-arc-a770-2b-server/RESULTS.md).

**Bonsai 2.5 27B 5-trit server (2026-12-08).** `kindi/intel_gate.py` now carries the accepted
layouts per artifact: the 27B accepts `None`/`0`/`4`/`5`, and layout `5` additionally requires
the measured **base-source** SHA-256; the 2B still accepts only the 4-trit layout. On the A770,
`kindi intel-support` reports `Ternary-Bonsai-2.5-27B [server]` (5.57 GiB of weights, 9.49 GiB
headroom at ctx 2048). The token-exact/saved-opening hardware test passes in 491.32 s, the HTTP stream/metrics test in
14.31 s and the branch/checkpoint test in 509.35 s. Six real-app requests per arm, greedy, eight
generated tokens, on the default resident server path: **18.01 tok/s** for 5-trit against
**16.08 tok/s** for the base-source 4-trit control (**1.12x**), with warm TTFT **0.821 s**
against **0.891 s**; both arms emitted the same eight-token content (token ids were not
recorded). The parked-resume cache test now passes on this pack too: **1 passed / 914.93 s**
at ctx 2048 with `KINDI_ARC_EXPECT_TRIT_PACK=5`, after the fix that re-uploads parked
K/V rows; it checks the restored boundary, the next token and the full logits against
a fresh CPU read. A re-run in 2026-12-09 on `0a895a3` plus three uncommitted refactors
(no kernel or arithmetic change) passed again in **587.03 s** with the same pack and an
unchanged test file. The 2026-12-08 4-trit control failed the same assertion in 14.53 s,
so the layout proof is in the test. Evidence:
[benchmarks/2026-12-08-i7-8086k-arc-a770-5trit-server/](benchmarks/2026-12-08-i7-8086k-arc-a770-5trit-server/README.md).
This is still not M8, `kindi verify`, the installer or a support claim.

### The work list on a real pack (2026-11-25)

`kindi intel-pack` now runs both paths on the same bytes: the per-shape four-row GEMV with its reduce
launch per matrix, and the persistent kernel from the sweep above - eight rows per work-item, one work
list over every ternary tensor, `parts=1` so no reduce pass is needed.

Two things the synthetic harness hid. The pack cannot be uploaded in one allocation: the A770 reports
4095 MiB (`CL_DEVICE_MAX_MEM_ALLOC_SIZE`) and the 27B's codes are 6.7 GB, so the pass takes two chunks
sized from that limit, and the chunk count matters (the same pack measured 154 GB/s at seven 1 GiB
chunks against 235 GB/s at two). And the sweep pointed every matrix at buffer offset zero, so
same-shape matrices re-read the same bytes; a pack cannot.

On the pack's own bytes at their real offsets, six runs across the 2.5 `-mtp` and Bonsai 2 27B packs
read 219-228 GB/s persistently against 138-149 GB/s for the per-shape path (221.3 GB/s and 1.489x on
the first `-mtp` run), with the best chunk alone at 238.1 GB/s. So the sweep's 253 GB/s is a
per-launch figure that this pack does not reach, and the honest pack number is ~1.5x, not 1.76x.
Both validation paths report 0 mismatches: the work-list kernel reproduces the host model's rows bit
for bit at `parts=1`. Full table: `docs/benchmarks/2026-11-25-i7-8086k-arc-a770-pack/README.md`.

### M2 blocked layout: the read pattern was already saturated (2026-11-26)

The overhead sweep's verdict named the access pattern - "how many independent byte streams a
work-item walks" - as the next lever. A 256-row-blocked layout tests that directly
([page](benchmarks/2026-11-26-i7-8086k-arc-a770-layout/README.md)): repacking each matrix from
`[phase][slot][row]` to `[tile][phase][slot][row]` turns a wave's 32 slot loads per phase into one
contiguous 8 KB run instead of 32 loads a `rows`-byte stride apart.

- It helps, but only 4%: 27.44 ms/token (247.8 GB/s) on the pack's own layout against
  26.31 ms/token (258.5 GB/s) blocked, faster in 13 of 14 paired samples, for a one-time ~75 ms
  repack pass.
- **The pattern was not the limiter.** With the decode deleted and the same addresses, the shipped
  layout reads at 405.0 GB/s and the blocked one at 376.7 GB/s - both at or near the 384.8 GB/s
  `uint4` anchor, and the blocked layout is the slower of the two. The 4% comes from cheaper
  address arithmetic (a shift instead of a `rows` multiply in a 64-bit address chain), not from
  more bytes per second.
- So the remaining ~8 ms of the 26 ms token is `TRI_DOT` - four multiply-shifts, four subtracts
  and four multiply-accumulates per weight, eight rows deep - not the byte pattern. The measured
  ceiling if the decode were free is 16.8 ms/token, so the next arm cuts the decode, not the
  layout.

No backend, model or support claim; M2 stays partial.

### M2 ternary GEMM in the engine's q8 shape (2026-11-24)

`kindi intel-gemm` runs the arithmetic the engine's prompt path does, at the CUDA kernels' tile,
bit-exact. `q8x` ports `k_q8x_T2` (one 256-wide group per 128-column group and 64-token band, one
threshold pair per token, `rint` round-half-even, four int8 per word) and its XQ/XS output feeds
`gemm_tile` directly; `gemm_tile` mirrors `k_mm_g5q`: 128 tokens x 128 rows per 256-work-item
block, int32 dots per 128-column group, one `f * (xs * dj)` per group, fp32 accumulate in group
order. The weight bytes are still the pack's on-disk 4-trit layout (the engine repacks to 5-trit
lanes at load), there is no local-memory staging, and OpenCL C 1.2 has no dot-product instruction,
so the int32 dot is computed byte by byte - exactly the integers `dp4a` computes.

Measured on the same Windows A770, 10 launches per shape:

| rows x tokens x cols | mismatches | 10 launches | GFLOP/s |
|---|---|---|---|
| 128 x 128 x 512 | 0 | 40.204 ms | 4.173 |
| 256 x 128 x 1024 | 0 | 85.832 ms | 7.819 |
| 256 x 256 x 2048 | 0 | 283.782 ms | 9.459 |
| 512 x 512 x 4096 | 0 | 581.610 ms | 36.923 |

The quantizer is bit-exact with the host model at every shape (XQ 0, XS 0), so the GEMM input is
the proven one. The rate rises with tile count because a launch is ~4 ms of fixed overhead at
these sizes (the 128-token quantizer alone took 3.766 ms); the 36.9 GFLOP/s at the large shape is
the un-tiled, global-load, byte-dot shape - the baseline a local-memory-staged variant gets
measured against. Exactness is by construction (activations bounded by 127 with every group's
maximum forced to 127, so the quantizer passes through at xs = 1.0; fp16-exact scales), and the
host reference is checked against an independent float64 dot before the device is launched.

No backend, model, engine or support claim is added; M2 stays partial. The local-memory-staged
variant and the 5-trit-lane unpack were named as follow-ups; the first is measured below, the second
is still open.

([page](benchmarks/2026-11-24-i7-8086k-arc-a770-ternary-gemm/README.md))

### M2 next: pinned work-group (+1.71x) and local staging (+1.02-1.05x) (2026-11-24)

Two changes followed, and the larger one was not the tiles. First, the GEMM now always launches one
256-wide work-group per 128-token x 128-row tile (`(256,1)` local size). The first page left the
work-group shape to the runtime, which cost **1.71x** at 512 x 512 x 4096 (555.1 -> 323.4 ms, three
runs per arm, bit-identical output) and - worse - let a work-group span two tiles once the tiles
were staged in local memory, which made the result wrong at more than one tile. Pinning is therefore
a correctness fix first. Second, `--staging local` (the default) stages each group's activation
words and decoded weight words in local memory as `k_mm_g5q` does; it is exact and a further
1.02-1.05x over the pinned global load (67.77 vs 66.17 GFLOP/s at the large shape), small because
the bottleneck is the byte-wise dot and the 4-trit decode, not global traffic. **A paired re-check
later the same day (arms alternated, three runs each) holds 1.05x and 1.06x at the two smaller
shapes but measures 0.97x at 512 x 512 x 4096**, so staging is a small win, not a consistent one:
the 1.02x above is that session's number, not a property of the shape. Either way the bottleneck is
the byte-wise dot and the 4-trit decode, so `dp4a`-shaped packing, not more staging, is the lever.

OpenCL's device order is **not stable on this host**: the driver has returned the integrated UHD 630
first and the Arc A770 second, and the reverse on other runs, so `--device 0` can silently benchmark
the iGPU. All three OpenCL probes now take `--device-name SUBSTR` and put a warning in the report
(and the printed output) when the selected device is not an Arc; every number below was measured
with `--device-name Arc` and records `Intel(R) Arc(TM) A770 Graphics`.

([page](benchmarks/2026-11-24-i7-8086k-arc-a770-gemm-tiled/README.md)) No backend, model, engine or
support claim: M2 stays partial.

### M2 step: SYCL vector-add smoke (ran 2026-11-24 on Windows; M2 still needs the Linux target)

The OpenCL probe proved exact device compute, but the M2 gate names the SYCL runtime (`libksycl.so`)
and SYCL device selection, and OpenCL C is not that path. The smoke is now implemented and has run
on this Windows A770 through oneAPI DPC++ on the **Level Zero** backend: `kindi intel-sycl` builds
`tools/intel_sycl_vecadd.cpp` with the installed `icpx`, runs it with
`ONEAPI_DEVICE_SELECTOR=level_zero:gpu`, and validates the child's report. Result: `pass`,
0 mismatches and `max_abs_error = 0` at 1,048,576, 1 and 1,000,003 elements, backend
`ext_oneapi_level_zero`, device `Intel(R) Arc(TM) A770 Graphics`, driver `1.17.39894+6`, all ten
acceptance checks below met ([page](benchmarks/2026-11-24-i7-8086k-arc-a770-sycl/README.md)).

Two findings from the run are in the code. The Level Zero adapter is only loaded from the oneAPI
`bin` directories, so a `sycl-ls` run without them on `PATH` lists OpenCL devices and no Level Zero
device at all - which is what made the earlier session record "no L0" on a host that has one;
`kindi/intel.py` now locates the install and prepends those directories. And the current `sycl-ls`
prints `[backend:kind][backend:index]`, not the older `[backend:kind:index]`; the parser dropped
every line of the new shape, so `intel-info` reported no Level Zero device while `sycl-ls` listed
the Arc. Both layouts parse now.

This is a host-local precursor, not M2: the plan's Linux target still needs the same smoke, and one
exact vector-add is not a model, engine or Kindi kernel. No support claim, and
`docs/SUPPORT-MATRIX.md` and the installer are unchanged.

**Toolchain (oneAPI first).** Intel oneAPI Base Toolkit for Windows, pinned to the release that is
actually installed; record `icx-cl --version` and `sycl-ls --version` rather than writing a version
that was not observed. It supplies the DPC++ compiler driver (`icx-cl` on Windows), the SYCL runtime
(`sycl*.dll`), the Level Zero plugin and `sycl-ls.exe`. What the host has today:

| part | state on this host, 2026-11-23 | check |
|---|---|---|
| graphics driver + Level Zero device | present, driver 32.0.101.9175 | `python -m kindi intel-info --json` |
| Level Zero loader and SDK | `ze_loader.dll`; SDK 1.33.1 under `%ProgramFiles%/LevelZeroSDK/1.33.1` | `python -m kindi intel-smoke --mib 16` |
| Visual Studio C++ toolset | VS Community 2026 18.9.1, MSVC 14.51 (record its install path) | `vcvars64.bat`, then compile a hello-world with `cl` |
| Windows SDK | not at the default `%ProgramFiles(x86)%/Windows Kits/10` path; `vcvars64.bat` must find it | the same hello-world build |
| oneAPI Base Toolkit | **installed 2026-11-24**: 2026.2 (`icpx`, `icx-cl`, `dpcpp`, `sycl-ls`); `intel-info` finds it through `KINDI_ONEAPI_ROOT` or the default root | `icx-cl --version`; `sycl-ls --verbose` |
| SPIR-V tools (fallback only) | absent (`llvm-spirv`, `spirv-val`) | `llvm-spirv --version` |

Installation is an owner action (`docs/MANUAL-HELP-NEEDED.md` section 4a), not part of this planning
change. Check the installed oneAPI release's supported Visual Studio version before choosing the
compiler: this host has VS 2026, so if that release is validated only against VS 2022, the owner
decides between the 2022 Build Tools and a newer oneAPI; record the decision instead of working
around it.

**Code.** One C++ file and a thin Python driver, mirroring `intel-cl`'s report surface:

| file | content |
|---|---|
| `tools/intel_sycl_vecadd.cpp` | enumerate the GPUs, keep only devices whose backend is `ext_oneapi_level_zero`, and refuse (exit 1, naming what the runtime offered) when there is none; assert the device name contains `A770`, allocate USM, launch the vector-add, compare with an exact host reference, print one JSON report with `--compiler-version` and `--selector` echoed |
| `kindi/intel_sycl.py` | `smoke(n=..., repeats=..., compiler=None, builder=None, runner=None)`: locate the toolchain, build with `icpx -fsycl -O2` after `vcvars64.bat`, run under `ONEAPI_DEVICE_SELECTOR=level_zero:gpu`, validate the child report (a child that says pass but names another backend is a failure), `render()`/`dumps()`; builder and runner injectable so the tests need no toolkit or GPU |
| `kindi/__main__.py` | `kindi intel-sycl [--n N] [--repeats K] [--compiler PATH] [--selector S] [--json]`, exit 0 on pass and 1 on fail (the `intel-smoke`/`intel-cl` convention) |
| `tests/test_intel_sycl.py` | fake builder/runner: compiler absent, build failure, no `level_zero:gpu` device, child report with mismatches, a child claiming another backend, and pass; no GPU |

**Kernel and inputs.** One `nd_range<1>` vector-add with local size 64 and an `i < n` bounds guard.
Inputs are integer-valued float32 (`a[i] = (31*i) % 1000`, `b[i] = (17*i) % 1000`), so every sum is
exactly representable; the host reference is computed independently and compared bit for bit after
the copy back. Sizes: 1,048,576 elements (five timed repeats), 1 element, and 1,000,003 (not a
multiple of the local size, so the guard runs).

**Acceptance checks** (all must hold; a failure records `result: fail` and the stage):

| # | check | exact condition |
|---|---|---|
| A1 | the runtime sees the card | `sycl-ls --verbose` exits 0 with one `[level_zero:gpu:N]` line naming `Intel(R) Arc(TM) A770 Graphics`; the whole line is recorded |
| A2 | selection is explicit | `ONEAPI_DEVICE_SELECTOR=level_zero:gpu sycl-ls` lists only the A770 (no `host`, no `opencl` device) |
| A3 | build | after `vcvars64.bat`, `icpx -fsycl -O2 -o intel_sycl_vecadd.exe tools/intel_sycl_vecadd.cpp` exits 0; binary sha256 and build log recorded |
| A4 | the child asserts its device | backend `ext_oneapi_level_zero`, `is_gpu()` true, name contains `A770`, at least 15,000 MiB of global memory (SYCL reports 15,932 MiB of the card's 16,384); driver version recorded |
| A5 | exactness | 0 mismatches and `max_abs_error = 0` for every size and every repeat, over all 1,048,576 elements, not a sample |
| A6 | bounds guard | 1,000,003 elements pass with 0 mismatches; no out-of-range element is read or written |
| A7 | no CPU/OpenCL fallback | with `ONEAPI_DEVICE_SELECTOR=opencl:gpu` the child exits 1 naming the missing `level_zero:gpu` device and does not run on OpenCL or the CPU; a child report whose backend is not Level Zero is a failure even when the sums match |
| A8 | failure is fail | a build, module or launch error gives `result: fail`, exit 1 and the first error string; a failed launch never prints the host reference as the result |
| A9 | report | `--json` prints `probe: "intel-sycl-smoke"`, `schema: 1`, `support_claim: false`, `scope`, `toolchain`, `device`, `build`, `vector_add` (sizes, repeats, mismatches, max_abs_error, elapsed_ms), `result`, `error` |
| A10 | host tests | `python -m pytest -q tests/test_intel_sycl.py` passes with no oneAPI, compiler or GPU; the full CPU suite still passes |

**Evidence and scope.** The pass is recorded in
[`benchmarks/2026-11-24-i7-8086k-arc-a770-sycl/`](benchmarks/2026-11-24-i7-8086k-arc-a770-sycl/README.md)
as `sycl-smoke.json` and a text copy, with the `sycl-ls` listing, the selector-restricted listing and
the OpenCL-selector refusal, plus an M2 evidence bullet in REQ-0020. It changes neither
`docs/SUPPORT-MATRIX.md` nor the installer and adds no support claim: Windows is not the M2 target,
this kernel is not Kindi's kernel, and one exact vector-add is not a model, engine or GEMM result.
Timings are observations, not a throughput claim. The Linux target still has to run the same smoke
before M2 passes.

The OpenCL fallback below stays on record as a diagnostic and is no longer needed on this host.

**Stop conditions** (what a failing host must do). No oneAPI (`sycl-ls` absent) or no
`level_zero:gpu` line: record the toolchain failure and stop; do not fall back to OpenCL, the CPU or
a host device. On this host the Level Zero line needs the oneAPI `bin` directories on `PATH`, so
check that before recording "no device". Build failure: keep the log,
record the compiler and VS versions, stop. Exactness failure: record the first mismatch index and
both values, stop. Do not weaken the kernel or the acceptance values to get a pass.

**Fallback if oneAPI cannot be installed (raw Level Zero SPIR-V).** The Level Zero SDK 1.33.1
headers/libs and the clang 18.1.8 install the CPU engine already uses are on the host; the missing
piece is a SPIR-V producer: `clang -target spir64 -x cl -cl-std=CL2.0 -O0 -emit-llvm -c vecadd.cl -o
vecadd.bc`, then `llvm-spirv vecadd.bc -o vecadd.spv` (SPIRV-LLVM-Translator matching LLVM 18) and
`spirv-val --target-env spv1.2 vecadd.spv`; launch through `zeModuleCreate` with
`ZE_MODULE_FORMAT_IL_SPIRV`, `zeKernelCreate`, group size 64 and `zeCommandListAppendLaunchKernel`
on the existing USM/copy path in `kindi/intel_l0.py`. It must meet A3-A10 with the module build log
and SPIR-V hash recorded. It proves a kernel through the loader, not the SYCL runtime or SYCL device
selection M2 gates, so it is a diagnostic and does not close M2; when oneAPI is installed this path
is unnecessary.

### Arrival checklist (M1, run when the card is installed)

Host assumptions: Linux x86-64, UEFI with Resizable BAR / Above 4G Decoding enabled, the card in a
PCIe x16 slot. Record the output of every step; do not skip the ReBAR/PCIe state — a no-ReBAR result
is functionally possible but is not a performance-supported configuration.

```sh
# 1. Device visible with the kernel driver loaded
ls -l /dev/dri/
lscpu                              # CPU/feature baseline for intel-info and the CPU comparison
lspci -nnk | grep -A3 -i 'vga\|display'   # BDF, device id and driver in use
ls -l /dev/dri/by-path/            # render node -> PCI slot mapping
lspci -vv -s <bdf> | grep -Ei 'resizable|lnkcap|lnksta'  # ReBAR and link width/generation

# 2. Toolchain: pin oneAPI/SYCL/Level Zero + Intel compute runtime (Open Decision 1);
#    verify against Intel's current oneAPI system-requirements matrix, not the CUDA image.
sycl-ls --verbose
clinfo
#    Optional OpenVINO baseline: read-only, no model load. Record absence explicitly.
python - <<'PY'
try:
    import openvino as ov
except ImportError:
    print("OpenVINO: not installed (optional)")
else:
    print("OpenVINO:", ov.__version__)
    print("Available devices:", ", ".join(ov.Core().available_devices))
PY

# 3. CPU baseline (same host, same packs): the 2B/4B/9B CPU verify rows.
KINDI_DEVICE=cpu python -m kindi --pack <pack> verify

# 4. llama.cpp SYCL baseline (same model, context, token count) — a reference, never a
#    substitute for a Kindi result.
#    (record build commit + backend flags alongside the numbers)
```

M1 passes when: the device is visible with 16 GB, the ReBAR state is recorded, and both baselines
run. The M2 memory and device-kernel halves are already measured on Windows; a Linux host still has
to repeat the kernel/GEMM check through `libksycl.so` before M2 can pass.

### CPU tuning hypotheses from `cputune.py` (record during M1)

Two host-tuning hypotheses survive the `cputune.py` review. They are experiments, not adopted
settings, and neither changes the M1 pass condition. Run them on the A770 host with the same pack,
context, token stream and exact head; keep every `--json` report. A result inside run-to-run noise
is a useful no-go, not a failure.

**THP.** Kindi disables transparent huge pages for ROCm processes today (`engine._no_thp()`), not
for Intel. First record the host policy (`cat /sys/kernel/mm/transparent_hugepage/enabled`) and
screen it on the M1 CPU baseline: three `KINDI_DEVICE=cpu ... bench` passes with THP left at the
host default (`KINDI_THP=1`), and three with `PR_SET_THP_DISABLE` set by a launcher before Kindi
starts. The launcher must check the `prctl` return and the process flag; if either check fails, it
stops before the bench. Then repeat both arms on the M7 CPU+Arc tandem, where host compaction is
the actual concern. Keep `thp-host.state`, `thp-off.state` and every `--json` report.

```sh
cat /sys/kernel/mm/transparent_hugepage/enabled > thp-host.state

# Control: host THP policy (KINDI_THP=1 prevents Kindi's own disable on ROCm).
KINDI_DEVICE=cpu KINDI_THP=1 python -m kindi --pack <pack> --ctx 8192 bench --json thp-on.json

# Experiment: set THP off, verify both calls, then run the bench in the same process.
KINDI_DEVICE=cpu python - <<'PY' > thp-off.state 2>&1
import ctypes, runpy, sys

libc = ctypes.CDLL(None, use_errno=True)
rc = libc.prctl(41, 1, 0, 0, 0)  # PR_SET_THP_DISABLE
if rc != 0:
    raise SystemExit("PR_SET_THP_DISABLE failed: rc=%d errno=%d" % (rc, ctypes.get_errno()))
state = libc.prctl(42, 0, 0, 0, 0)  # PR_GET_THP_DISABLE
print("THP state before bench: PR_SET_THP_DISABLE=0, PR_GET_THP_DISABLE=%d" % state, flush=True)
if state != 1:
    raise SystemExit("THP disable did not take effect: PR_GET_THP_DISABLE=%d" % state)
sys.argv = ["kindi", "--pack", "<pack>", "--ctx", "8192", "bench", "--json", "thp-off.json"]
runpy.run_module("kindi.__main__", run_name="__main__")
PY
```

Decide on the M7 tandem result: add the Intel THP call only if the three-pass 8K decode median
improves by at least 3% over THP-on, the three-pass ranges do not overlap, and `kindi verify` stays
exact. If the M1 CPU screen is within noise, record that and do not add an Intel hook on CPU-only
evidence. If the CPU screen wins but the M7 tandem does not, leave THP enabled on Intel.

**P-core pinning.** If `lscpu` and `cpu_capacity` show a hybrid part, compare Kindi's all-core
default with a pin to the CPUs whose `cpu_capacity` is maximal. Choose one logical CPU from each
max-capacity physical core (deduplicate by `thread_siblings_list`), set `OMP_NUM_THREADS` to the
P-core count, and run the same three-pass M1 CPU `bench` at 8K. Record the capacity map, chosen CPU
list, thread count and raw reports.

```sh
# Show capacity per logical CPU, highest first (skip this arm if cpu_capacity is absent).
for c in /sys/devices/system/cpu/cpu[0-9]*; do
  printf '%s %s\n' "${c##*/}" "$(cat "$c/cpu_capacity" 2>/dev/null)"
done | sort -k2,2nr

# After choosing the deduplicated P-core list and count:
KINDI_DEVICE=cpu taskset -c "$PCORES" env OMP_NUM_THREADS="$PCORE_COUNT" \
  python -m kindi --pack <pack> --ctx 8192 bench --json pcore.json
```

Adopt a `cpu_capacity`-based default only if the 8K decode median improves by at least 3% over the
all-core default, the three-pass ranges do not overlap, and neither prompt-read nor exactness
regresses; otherwise keep the current thread default and record the no-go. If the CPU arm wins,
repeat the comparison on the M7 tandem before making it the Arc-host default.

## Acceptance matrix

All cells are pending until a measured, exact result is recorded. "P" refers to the milestone that
must pass; it is not a support claim.

| setup | 2B | 4B | 9B | 27B | 33B (Nanbeige) |
|---|---:|---:|---:|---:|---:|
| one A770 16 GB | P3 | P5 | P5 | P5 | out of first claim |
| two A770 16 GB | P3 | P5 | P5 | P6 | P6, after the Nanbeige backend |
| CPU + one A770 | P7 | P7 | P7 | after CPU per-layer 27B | out of first claim |
| CPU + two A770 | P7 | P7 | P7 | after CPU per-layer 27B | out of first claim |

A checked cell needs the installer option, the model loaded, `kindi verify` exact, the server/cache
check and a measured benchmark row. Do not claim two cards from a one-card run, 27B from a 2B run,
or tandem from two independent servers.

### The 27B cell, 2026-11-26: it runs, exactly, and slowly

The 27B column is no longer "2B only, never run". `kindi intel-step` and the new `kindi intel-run`
now load the real `bonsai-2.5-27b` pack (6.72 GB of codes, 64 layers, D 5120) on one A770 and
produce **the CPU engine's tokens** (4/4 teacher-forced, max |Δlogit| 2.18e-04; 779.14 ms/step,
1366 enqueues/step). Three things blocked it before, all fixed: the driver's **4095 MiB
per-allocation cap** (codes are now chunked on tensor boundaries), the 27B's **untied
`output.weight` head** (read from the pack manifest — with the tied name the model decoded to
non-Latin tokens), and a **7.1 GB codes blob read into RAM** (now memory-mapped).

That is a correctness result, not the cell: the P5 performance gate is **5 tokens/s at 2K** and this
is **1.3 tokens/s**, because the step still pays one blocking read per GEMV group and runs the delta
rule, conv, attention and softmax on the host for all 64 layers. The cell stays open.
`docs/benchmarks/2026-11-26-i7-8086k-arc-a770-bonsai25-27b/` has the runs.

**2026-11-29 update: the GEMV stream now takes its phase split.** Every ternary GEMV was launched as one work-item per four rows (`parts=1`); at one work-group per 128-weight phase plus a `pack_gemv_reduce` the same kernel is 2.307 -> 0.475 ms on a 4096 x 5120 tensor (0 mismatches both, `kindi intel-ternary --parts 1` vs `--parts 40`). The 27B step is **233.70 ms/step (4.3 tokens/s) and still token-exact** (teacher-forced 3/3 vs `cpu.Engine`), the 2B **62.97 ms/step** (4/4 exact). The ternary stream now runs at 41.6 ms against this card's 49.88 ms weight floor, so what remains is launch count and the small per-layer kernels (`_norm_fold` 129 calls, `_gdn_delta`, `_attn`), not the matvec; the P5 gate (5 tokens/s at 2K) is still open and this is one prompt at 5 tokens of context. Evidence: [page](benchmarks/2026-11-29-i7-8086k-arc-a770-step-phase-split/README.md).

The **`-mtp` release file runs too**, and means what it means elsewhere: `blk.64` is the draft head
and stays out of the pack (`mtp_head` in the manifest), so what loads on the card is the 64-layer
language model. Its teacher-forced step is 4/4 tokens exact at 869.65 ms/step and its greedy tokens
are the plain file's, with the same CPU reference tokens at the compared positions. The Arc does not
draft — nothing does with the 27B head yet (`docs/MTP.md`). Evidence:
`docs/benchmarks/2026-11-26-i7-8086k-arc-a770-bonsai25-27b-mtp/`.

### The server and prompt-cache path, 2026-12-04

`KINDI_DEVICE=intel` now selects `kindi/intel_engine.ArcEngine` for the dense Bonsai 2.5 27B:
the server's `make_engine` gateway reaches it through the Bonsai backend, and
`make_engine_legacy` routes to it directly. The smaller packs stay `intel-step` probes until a
server run exists; `ArcEngine` refuses a pack that is not 5120 wide and 64 layers. `ArcEngine` presents the CPU engine's contract (`M`, `conv`, `Kc`, `Vc`,
`feed`, `step`, `reset`, a NumPy `ylog`), so the existing `Runner`, `Openings` and `Turns` cache
code runs with one optional `state_restored` hook rather than a copy of the cache.

The default measured path keeps the GDN `M` and conv state on the device (`KINDI_INTEL_GATES=1`,
`DELTA=1`). A checkpoint reads those buffers into the host arrays the cache stores; loading an
opening or a turn copies the host arrays and then uploads them through the optional
`state_restored` hook before the next token. On the resident default the K/V rows are a lazy host
mirror of the device f16 cache: `Kc`/`Vc` fill it at a checkpoint/save, and `state_restored` uploads
it after a restore. The old host-attention path wrote those rows directly; both save and restore
like the CPU engine's rows.

Two limits are deliberate. The server forces **full logits** (K11 off) because sampling,
penalties and JSON grammars need the row; the cost is the 993 KiB read at the 27B vocabulary.
The server path requires **f16 K/V**: the q8_0/k8v4 caches keep scale rows that
`Openings`/`Turns` do not store. Resident/device attention is now the server default and exposes
the host mirror; the quantized caches remain available only to `kindi intel-step`/`intel-run`,
which are probes rather than serving paths. The installer still does not offer Arc; the recorded
server runs are the 27B check above and the 2B M3/M4 check, and the latest measured 27B resident
engine decode is 61.646 ms/token (16.22 tok/s, 2026-12-07).

Run the cache and token comparison on a host with the card and a 27B pack:

```
KINDI_ARC_PACK=~/.kindi/packs/bonsai-2.5-27b \
  python -m pytest -q tests/test_intel_server.py
```

The test is teacher-forced: it compares the Arc token and logits row with `cpu.Engine`, saves an
opening, resets the engine, restores it and checks the next token, then restores a branch
checkpoint through `cache.Runner`. Without `KINDI_ARC_PACK` it skips.

## Performance gates

Correctness comes first; a fast wrong result is not support. The following gates are fixed before
the backend work starts:

- **Single card, 2B/4B/9B:** at 2K context, generation must be at least 1.0x the CPU engine on the
  same host; the target is 2x. Record prompt read, generation and 8K/24K behavior.
- **Single card, 27B:** must be stable and useful at the documented context; the initial floor is
  5 tokens/s at 2K. Record the exact context and memory headroom.
- **Two cards:** 27B generation at the same context must be at least 1.3x one card, or the second
  card is not a support target.
- **CPU + Arc tandem:** must be at least 1.15x Arc-only, or enable a model/context that Arc-only
  cannot run. If it does neither, it is a no-go like the existing CPU+GPU tandem experiment.
- **Comparison:** record a llama.cpp SYCL baseline at the same model, context and token count, but
  do not substitute it for a Kindi result. A speed win is reported only from three-run medians.

## Risks

- **Hardware is present, the toolchain is not.** The Windows host has an enumerable A770 and no
  SYCL compiler; a Linux host with pinned oneAPI is still the first support target. No amount of
  code review substitutes for `sycl-ls` and a token-exact run.
- **Kernel-port effort.** The core Bonsai path is custom CUDA; a thin CuPy replacement does not
  exist. The 22 kernels, plan engine and tensor-core paths are not a configuration change.
- **Numerical exactness.** Subgroup sizes, FP16/FMA contraction and reduction order can change
  logits. The same reference prompts and accumulation policy are mandatory.
- **CUDA graphs and launch-bound plans.** `kindi/spec.py` and `kindi/tp.py` depend on CUDA driver
  graphs; the first Arc path must be the plain engine, which will be slower until an event/queue
  plan exists.
- **Driver/toolchain churn.** Pin oneAPI, Level Zero, compute runtime and the kernel driver; record
  all versions with every benchmark.
- **Two-card exchange.** Arc has no NVLink; host-mediated exchange can dominate token time. The
  1.3x gate exists to reject a second card that only adds synchronization.
- **CPU tandem.** The CPU engine has a per-layer entry point and the dense NVIDIA-host tandem runtime
  exists, but there is no Arc backend and therefore no CPU+Arc tandem runtime.
- **ReBAR and power.** Without ReBAR, performance results are not representative. Two cards need
  two suitable slots and power; measure before advertising a dual setup.

## Open decisions

1. Which Ubuntu/oneAPI/Level Zero/compute-runtime combination is pinned? Verify Intel's current
   system-requirements matrix; do not infer it from the CUDA image.
2. C ABI/`ctypes` (favoured for consistency with `kcpu.c`) or pybind11 for the SYCL library?
3. AOT for DG2 at image build (favoured) or JIT at first use? The CUDA image's runtime-compile
   pattern is not automatically the right model here.
4. Is the two-card path a layer split or a tensor-parallel split? Start with layers; measure.
5. Does CPU+Arc tandem meet its 1.15x/fit gate, or does it become a documented no-go?
6. Is 33B/Nanbeige in the first Intel claim, or a follow-on after 27B? The first claim is Bonsai
   unless the Nanbeige backend is also ported.
7. Are 8 GB A770/A750 and Windows in scope? Not for the first claim.
8. How strictly is ReBAR enforced? Functional support may exist without it, but a performance
   support claim requires it and must record it.

## Definition of done

The Intel goal is complete only when:

1. one A770 and two A770 configurations are offered by the installer;
2. the advertised Bonsai models load and serve through Kindi's own engine;
3. `kindi verify` is token-exact on every advertised model;
4. prompt cache, streaming, health and metrics work;
5. two-card output is exact and meets the 1.3x gate;
6. CPU+Arc tandem either meets the 1.15x/fit gate or is explicitly closed as a no-go;
7. the documentation records the tested card, driver, oneAPI, context and tokens/s;
8. no manual environment override is needed for a supported setup.

Until then, `docs/CARDS.md`, the README and the installer must not list Arc as supported.

## External Intel work (tracked, not used)

[`red-raine/kindi-intel`](https://github.com/red-raine/kindi-intel) is an AGPL-3.0 fork of
`ahtx/kindi`, created 2026-11-01. Its default `main` branch is stock Kindi 0.3.0 with no Intel path;
all Intel work is on `intel-npu-gpu-acceleration-7749e` (head `ad227a8`, three `qwen.ai[bot]`
"task snapshot" commits, last 2026-11-01), not on `main` and not merged upstream. The branch adds
`kindi/intel.py`, `kindi/ov_build.py`, `kindi/cputune.py` and `kindi/diskp2p.py`, plus small
engine/server/CLI hooks.

- It selects an **OpenVINO** backend (`KINDI_DEVICE=intel` / `openvino`, `KINDI_OV_DEVICE=CPU` /
  `GPU` / `NPU`, `KINDI_INTEL_GPU`/`KINDI_INTEL_NPU`), probes Intel PCI IDs and Level Zero devices,
  and advertises Intel CPUs, integrated Arc and discrete Arc A/B-series through OpenVINO's GPU
  plugin.
- The ternary-pack path is not runnable: `kindi/ov_build.py`'s `build()` is a stub, and its `main()`
  prints "weights are staged, graph emission pending" and returns 0 without writing `model.xml`.
  `kindi export-openvino` therefore cannot produce the IR that `Engine` needs.
- Its GGUF fallback calls `openvino-genai` (`ov_genai.LLMPipeline`) and bypasses Kindi's pack,
  kernels, prompt cache and token-exact contract.
- There is no test, benchmark, reference output or A770 run in the branch; its README is unchanged
  from 0.3.0. Nothing in it is an Arc measurement or a Kindi support claim.

**What to take:** the device naming, `discover()`/Level Zero probe and `KINDI_OV_DEVICE` handling are
useful prior art for `kindi info` and the M1 checklist. **What not to take:** OpenVINO is not the SYCL/Level Zero backend
chosen above, and an unbuilt IR or an `ov_genai` shortcut cannot pass M3/M4. Do not merge it or cite
it as Arc support. Re-check the branch only if it gains a working IR, an A770 run and token-exact
output.

### Verdict on `diskp2p.py` and `cputune.py` (read 2026-11-19)

Neither is worth adapting. Both are read-only prior art for the A770, and nothing here is merged or
copied.

- **`diskp2p.py` — no.** Its `stream_load` re-implements what `kindi/engine.py::file_to_card`
  already does (chunked upload with `posix_fadvise(POSIX_FADV_DONTNEED)` behind each chunk;
  `kindi/tp.py` does the same for the 5-trit cache). `pin_file`'s `MADV_WILLNEED`/`MADV_HUGEPAGE`
  read-ahead is a Linux host-DMA micro-optimization aimed at the iGPU/NPU case and has no Arc
  measurement, and `p2p_enable` is CUDA-only (`cuCtxEnablePeerAccess`), so it does not describe a
  two-A770 exchange. The module's docstring also advertises a `unified_hint(dev)` helper that it
  never implements. If M2/M3 load times turn out disk-bound, the one experiment worth running is a
  pinned staging ring against `file_to_card` on the Arc rig — as a measurement, not an import.
- **`cputune.py` — mostly already in Kindi.** `kindi/cpu.py` already defaults to one thread per
  physical core, sets `OMP_PROC_BIND=close` and binds the workers, so the OpenMP block duplicates
  existing behaviour. Two ideas survive as hypotheses, not code, and are folded into the M1
  arrival checklist above with their decision measurements: disabling THP on Intel too (Kindi's
  `engine._no_thp()` is gated on ROCm today, and host-memory compaction is what a CPU+Arc tandem
  decode would feel), and P-core pinning through `cpu_capacity` if the Arc rig is a hybrid part.
  The cpufreq-governor report is a diagnostic worth copying into the M1 checklist output, not a
  runtime feature.

### Verdict on `intel.py` and `ov_build.py` (read 2026-11-19)

Read at fork head `ad227a8`; nothing here is merged or copied. The useful material is the probe/report
shape, not the backend.

**`intel.py`: probe/report ideas worth reimplementing independently.** The one-machine profile is
the right scope for `kindi intel-info` and M1: CPU vendor/model/family/stepping/cores and feature
flags (`avx2`, `fma`, `avx_vnni`, `amx`), Intel display devices, NPU presence, Level Zero devices,
OpenVINO version/available devices, and oneAPI presence. Keep the current `/sys/class/drm` discovery
as the primary device source and use `lspci` only as corroboration. Preserve the PCI BDF, device id,
driver and render node for each device, and distinguish integrated from discrete entries.

The fork's Level Zero names are useful M1 evidence, but its ctypes probe guesses a
`ze_device_properties_t` layout in a 512-byte buffer and reads the name at a fixed offset; that is
not a stable ABI, so take the names from `sycl-ls --verbose` or a maintained loader binding instead.
Treat `KINDI_OV_DEVICE` and OpenVINO's device list as diagnostic fields only. Kindi's
`KINDI_DEVICE=intel` must remain the Arc selector; the backend under it is OpenCL today and a
future SYCL backend would keep the same selector. Do not adopt the fork's OpenVINO
GPU -> NPU -> CPU fallback. A missing probe should be explicit in the report (an error/absence
field), not silently omitted, and the layout must be testable with synthetic sysfs/command output
on a CPU-only host.

The M1 checklist now records `lscpu`, the feature flags, `lspci -nnk` for every Intel display device,
the `/dev/dri/by-path` render-node-to-slot mapping, `sycl-ls --verbose`, and optional OpenVINO
versions/devices as a baseline. The fork does not probe ReBAR or PCIe link state, so the existing
manual `lspci -vv`/sysfs capture stays mandatory.

**Not worth taking from `intel.py`:** `_gen_of`/`_SKU_MODELS` (duplicated and contradictory model
mappings; the profile stores the stepping-derived value in a field named `model`), broad `lspci`
substring matching, `pick_backend`'s OpenVINO precedence, `spec_ready`, and the OpenVINO
`Engine`/`export_ir` path.

**`ov_build.py`: no backend code worth reimplementing.** It is a non-runnable OpenVINO IR builder:
`main()` prints "weights are staged, graph emission pending" and returns 0 without writing
`model.xml`, its `Builder.build()` bodies are `pass`/`raise`, `attn_body()` returns `None`, and
`embed_body()` is a placeholder. `export_ir()` therefore cannot produce the IR `Engine` needs, and
there is no test, benchmark or A770 run. The only transferable test idea is a reduced-dimension
(`--tiny`) synthetic graph for an eventual backend smoke, which belongs in M2/M3, not M1. The graph
and state inventory (residual, GDN convolution/M state, KV cache) is design documentation, not
verified arithmetic. Do not adopt OpenVINO IR or `ov_genai`; M1/M2 remain SYCL/Level Zero and
Kindi's pack format.

## References

- [Intel Arc A770 16 GB specifications](https://www.intel.com/content/www/us/en/products/sku/229151/intel-arc-a770-graphics-16gb/specifications.html)
- [Intel oneAPI system requirements](https://www.intel.com/content/www/us/en/developer/articles/system-requirements/oneapi-base-toolkit/2025.html)
- [Intel: run LLMs on Intel GPUs with llama.cpp and SYCL](https://www.intel.com/content/www/us/en/developer/articles/technical/run-llms-on-gpus-using-llama-cpp.html)
- [Intel: Resizable BAR on Arc A-series](https://www.intel.com/content/www/us/en/support/articles/000092416/graphics.html)
- [llama.cpp SYCL backend](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md)
- [Kindi CPU+GPU tandem design](CPU_GPU_TANDEM_DESIGN.md)
- [Kindi current CPU/GPU support boundaries](CARD-SUPPORT.md)
