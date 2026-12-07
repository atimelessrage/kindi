# vllm-pascal review: Pascal speed candidates for Kindi

Status: **research only, 2026-12-07.** No Pascal card was available for this review, no Kindi
kernel was changed, and no speed claim is made. The source is `uaysk/vllm-pascal` at
`36e14f2c10081d020c4b372884ad67345804c6b7` (2026-03-13), whose fork commits sit on vLLM
`5d6aae4`; `git diff --stat 5d6aae4..HEAD` is 44 files, +2,846/-149 over five commits.

## Verdict

`vllm-pascal` is a **Tesla P40 compatibility fork, not a performance fork.** It makes vLLM run
on `sm_61` by adding build targets and replacing unsupported fast paths with portable ones.
The README publishes task timings for MinerU but no before/after throughput, no tok/s and
no comparison against another Pascal build. There is no new measured speed trick to port.

Two gates survive, both recorded as gates and not claims. V1 is Kindi's own `KINDI_TC=1`
sm_61 path, which has a 27B GTX 1070 user-report speed signal and has never been validated on
the P4000 or P106. V2 is the closest portable analogue of vLLM's single-launch Pascal decode:
Kindi's existing `KINDI_FD` path, which is off on the plain 2B run and unmeasured on sm_61.

## What the fork actually changes

- Builds CUDA for `6.0;6.1;6.2` in `CMakeLists.txt` and sets
  `TORCH_CUDA_ARCH_LIST="6.1"`; this is build compatibility, not a kernel optimization.
- Skips FlashMLA, QuTLASS and vLLM-FlashAttention external projects when a Pascal architecture
  is selected and falls back to Triton/Torch paths.
- Adds `CUDA_PAGED_ATTN` for pre-sm_80 cards. Its prefill paths call Torch
  `scaled_dot_product_attention` (with the math backend on the Pascal fallbacks) per request;
  its decode path uses the existing CUDA paged-attention v1/v2 kernels. This is a working
  fallback, not a measured win.
- Adds a per-request Torch SDPA fallback in `chunked_prefill_paged_decode.py` for Pascal decode,
  and a float32 output-buffer fallback in `triton_unified_attention.py` for pre-sm_80.
- Lowers minimum capability for bitsandbytes and compressed-tensors WNA16 from 70/75 to 60,
  and disables `moe_wna16` CUDA kernels on Pascal. These are compatibility/quantization
  fallbacks. Kindi already has its own ternary, dp4a and fp16 paths.
- Replaces BF16 packing helpers with `__halves2bfloat162`/`__float2bfloat16` for CUDA 12.2 and
  disables Qwen3 `torch.compile` and Gemma RMSNorm compile on pre-sm_70. Kindi does not use
  torch.compile and already uses FP16 for Pascal.
- Adds no benchmark, no performance gate and no speed claim.

## Candidate-by-candidate assessment

| candidate | Kindi today | verdict |
|---|---|---|
| `TORCH_CUDA_ARCH_LIST=6.1`, add sm_60/61 build targets | Kindi supports sm_30+ and runs sm_60/61; `spec.py` compiles `tcp.cu` for Pascal and the Docker image includes CUDA 10.2 for the GTX 1080 | Already covered; not a speed change |
| Force FP16 and avoid BF16 | Kindi's attention arithmetic is FP32; K/V storage is FP16 or q8_0 int8 + FP16 scales, the sm_60 fp16 prompt path is measured, and sm_61 prompt products use dp4a int8 | Already covered |
| Skip FlashAttention/FlashInfer/FlashMLA and use stable fallbacks | Kindi has no FlashAttention dependency; its attention kernels are custom CUDA | Not applicable |
| CUDA paged attention with 16/32-token blocks | Kindi uses contiguous q8/K8V4 caches, `ATV_CH=256` decode chunks and optional `KINDI_FD_CH=512` split flash-decode. A paged cache is a structural rewrite, and there is no A/B showing it beats the current cache | Reject as a speed bet; only revisit with a measured paged-cache experiment |
| Torch SDPA math prefill/decode fallback | Per-request Python loop, Torch dependency, no Pascal measurement | Reject; no measured Pascal win and outside Kindi's dependency model |
| Per-KV-head query grouping in the decode kernel | Kindi's `k_attn_sq8t`/`k_attn_vq8w` already group `G` query heads per K/V head (`G <= 8`) | Already present |
| Split long-context decode into 512-position blocks | `KINDI_FD_CH` defaults to 512 (128 on tested 80-SM cards); `KINDI_FD` defaults to `0` on the plain 2B path (auto-on for the Bonsai 2.5 27B MTP and drafting paths) and replaces four attention kernels with `k_fd_q8` + `k_fd_comb` (shared `k_q8row` remains) | Already implemented but untested on sm_61; gate as V2 |
| FP32 attention output/accumulator on pre-sm_80 | Kindi's attention kernels already accumulate in FP32 and use exact integer/dp4a score paths | Already present; the vLLM change is a correctness fallback, not a speed lever |
| `--enforce-eager`, no CUDA graphs, no prefix cache, no chunked prefill, `max-num-seqs=1`, 0.85 memory | These remove optimizations or match Kindi's existing one-request server. Kindi's CUDA-graph question is already Pascal roadmap row 2; disabling graphs would not make decode faster | Reject as a speed recipe |
| Lower quantization capability to 60 | Compatibility gate; Kindi's dp4a path starts at sm_61 and its fp16 prompt path covers sm_60 | Not a speed trick |
| No-repeat-ngram logits processor | Quality/API behavior, CPU-side work, not a Pascal kernel optimization | Out of scope |

## Why the conservative profile is not a speed recipe

The vLLM README's P40 command intentionally sets `--enforce-eager`, `--max-num-seqs 1`,
`--gpu-memory-utilization 0.85`, `--disable-log-stats`, `--no-enable-prefix-caching`,
`--no-enable-chunked-prefill` and `--no-async-scheduling`. Those choices keep a P40 server
stable, but they are not acceleration: they turn off CUDA graphs, prefix reuse, chunked prefill
and asynchronous scheduling. Kindi already serializes requests and fits the context to free
memory; adopting the rest would remove features, not add speed.

## Gates worth opening after ARC

The GTX 1070 user report in [CARDS.md](../CARDS.md) records `KINDI_TC=1` moving the 27B from
20.4 to 27.7 tokens/s at position 100 and from 18.7 to 23.0 at 24K. That is the only Pascal
speed signal in this tree with a before/after, and the P4000's `pascal8` profile still leaves
`KINDI_TC` off. The report does not separately record `kindi verify` under TC, and no
P4000 or P106 has run it.

V1 opens after the Arc A770 focus: exactness and p50 speed for `KINDI_TC=1` versus
`KINDI_TC=0` on a P4000/P106 for the 2B, with `KINDI_FD` and chunk/tile settings held fixed.
It is a plain-TC control for roadmap row 1, not a vLLM-pascal port and not a second run of its
MTP cell; run it first, and let row 1 reuse its `KINDI_TC=0` cells. The P4000 is the `pascal8`
profile and the P106-100 is `maxwell`; both leave `KINDI_TC` off. If 9B is added, set
`KINDI_TC_HP=1`: the default int8 TC path is known to flip one 9B prompt on the 4060 Ti, so a
default-TC 9B failure would be a false no-go.

V2 is the vLLM-adjacent launch-count analogue: the existing `KINDI_FD=1` path replaces the
four attention kernels (`k_attn_sq8t`, `k_softmax_rows`, `k_attn_vq8w`, `k_attn_combn`)
with `k_fd_q8` + `k_fd_comb`; the shared `k_q8row` launch remains, so five launches become
three. It is off on the plain 2B path (auto-on for the 2.5 27B MTP and drafting paths) and
lives on the plan engine, so run it with `KINDI_TC=1` even if V1's best plain setting is TC=0.
Test it after V1; require token identity, `kindi verify` 4/4, and a repeatable p50 win.

## If this is revisited

Open only one of these, and only with a measurement:

1. A paged-cache A/B: same 2B/9B pack, same token budget, current contiguous q8 vs a paged
   q8/fp16 cache, at 2K/8K, requiring `kindi verify` 4/4 and a repeatable p50 win. If it does
   not beat the current path, record the no-go and stop.
2. A Pascal attention tile/block-size sweep. This is already roadmap Pascal row 3; add the
   16/32-block geometry from vLLM only as another cell, not as a separate architecture.
3. A float32 attention-output fallback only if a Pascal exactness failure is observed. It is a
   correctness control, not a speed candidate.

## Provenance

```sh
git clone --depth 1 https://github.com/uaysk/vllm-pascal /tmp/vllm-pascal
cd /tmp/vllm-pascal
git fetch --deepen=100 origin
git log -1 --format='%H %ad %s' --date=short
git diff --stat 5d6aae4..HEAD
```

Reviewed files: `README.md`, `CMakeLists.txt`, `vllm/platforms/cuda.py`,
`vllm/v1/attention/backends/cuda_paged_attn.py`,
`vllm/v1/attention/ops/chunked_prefill_paged_decode.py`,
`vllm/v1/attention/ops/prefix_prefill.py`,
`vllm/v1/attention/ops/triton_unified_attention.py`,
`vllm/v1/attention/backends/fa_utils.py`, and the quantization/compile fallbacks in the same
diff. No file from the clone is imported by Kindi.
