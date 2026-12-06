# Bonsai 2.5 27B: 5-trit pack on the Arc A770 (2026-12-06)

This is the A/B for a second packed weight layout. The existing pack stores four balanced trits in a
byte (32 code bytes per 128 weights); the new one stores five trits in 24 bytes and the last eight
columns in two four-trit bytes (26 code bytes per 128 weights). The 4-trit layout stays the converter
default. `kindi convert --trit-pack 5` writes the new layout and records `trit_pack: 5` in
`kindi_pack.json` and `bcodes_index.json`; `intel-step`/`intel-run` select `pack_gemv5` from that
manifest. The Arc step reads it directly. The CPU engine transcodes each tensor to its own 4-trit
layout at load time; the 2B 5-trit pack loaded and emitted the same first token as the 4-trit pack,
but the 27B CPU load was not run, so that scale's transcode cost and peak memory are unmeasured. The
CUDA/ROCm, tensor-parallel, tandem and fast-head paths keep the 4-trit path and explicitly refuse a
5-trit pack.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 16 GiB, driver 32.0.101.9175, OpenCL C 1.2 |
| source | `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`, 851 tensors, 64 layers / D 5120 / FFN 17408 |
| packs | `bonsai-2.5-27b` (4-trit, existing) and `bonsai-2.5-27b-trit5` (new, same source) |

## Bytes

| component | 4-trit | 5-trit | change |
|---|---:|---:|---:|
| `bcodes.bin` | 6,717,440,000 | 5,457,920,000 | **-18.75%** |
| `dpm.bin` | 419,840,000 | 419,840,000 | 0 |
| `f32.bin` | 104,953,856 | 104,953,856 | 0 |
| ternary weights (codes + scales) | 7,137,280,000 | 5,877,760,000 | **-17.65%** |
| pack core (codes + scales + f32) | 7,242,233,856 | 5,982,713,856 | **-17.39%** |

The converter reported 7,242 MB and 5,983 MB. Against the 4-trit control the pack cuts code bytes
18.75%, ternary weights (codes + scales) 17.65%, and the pack core (codes + scales + f32) 17.39%.
The 18.75% is the floor for a 128-weight phase packed on its own in whole bytes: 128 trits need 25.6
bytes at five per byte, so 26 is the minimum, and the CUDA layout's split (24 five-trit bytes plus
two four-trit bytes) keeps every group byte-aligned. Packing five phases together (640 trits = exactly
128 bytes) would reach the requested 20% code cut, but it changes the kernel's phase addressing; that
layout is not implemented here.

## Commands

```text
python -m kindi convert Ternary-Bonsai-2.5-27B-PTQ1_0.gguf \
  --out bonsai-2.5-27b-trit5 --trit-pack 5

python -m kindi intel-run --pack <PACK> --prompt "The capital of France is" \
  --tokens 8 --device-name Arc --json

KINDI_INTEL_ARGMAX=0 python -m kindi intel-step --resident --pack <PACK> \
  --steps 4 --device-name Arc --json

python -m kindi intel-pack --pack <PACK> --repeats 2 --device-name Arc --no-persist --json
```

## Results

### Eight-token limit, default decode

Both packs emitted the same tokens: `[11751, 13, 248046]` = `" Paris.<|im_end|>"` (the model hit
EOS after three emitted tokens under the eight-token limit). Four runs each; each run reports its own
mean ms/token, and the summary is the median of those four run means:

| pack | run means (ms/token) | median of run means | tokens |
|---|---|---:|---|
| 4-trit | 224.353, 227.674, 227.834, 233.112 | 227.754 | identical |
| 5-trit | 222.548, 218.849, 263.274, 224.715 | **223.632** | identical |

The summary values differ by 1.8%, inside this host's run-to-run noise (one 5-trit run hit 263 ms).
The eight-token result is a token-identity check, not a speed claim or a per-step median.

### Teacher-forced resident gate

`--resident` with `KINDI_INTEL_ARGMAX=0`, four steps after the four-token prefix. Both packs matched
the CPU engine token for token:

| pack | tokens | max abs Δlogit | ms/step (four steps) |
|---|---|---:|---|
| 4-trit | 4/4 | 1.66e-04 | 125.584, 124.271, 124.546, 124.169 — mean **124.642** |
| 5-trit | 4/4 | 1.87e-04 | 156.388, 121.761, 123.085, 120.440 — mean **130.418** |

The 5-trit first step carries a 156 ms warm-up; the next three are 120.4–123.1 ms. A separate
two-step gate measured 121.662 and 168.218 ms (mean 144.940), so the step timing is noisy enough
that no speed claim is made. The token and logit gates are the correctness result.

### Pack GEMV projection

`intel-pack --no-persist --repeats 2` times every distinct ternary shape once (the persistent
eight-row kernel is 4-trit only and is skipped for the 5-trit pack). Each pack was launched three
times, alternating packs; the table is the median of those three launches, whose measured ranges are
61.891-65.136 ms (4-trit) and 55.916-56.487 ms (5-trit):

| pack | projected GEMV | projected tok/s | validation |
|---|---:|---:|---|
| 4-trit | 63.825 ms (median) | 15.668 | 0 mismatches on `blk.3.attn_k.weight` (1024 × 5120) |
| 5-trit | **56.173 ms (median)** | **17.802** | 0 mismatches on the same tensor |

The medians differ by 12.0%, less than the 17.65% byte cut because the 5-trit kernel does the same
five multiply-adds per byte and has a two-slot tail. Effective GB/s is lower by construction: the
5-trit pack moves 5.88 GB instead of 7.14 GB (104.6 vs 111.8 GB/s median). This is still a
short projection over one process launch per row, not a model run or a support claim.

## What is not claimed

- One A770, one Windows host, one driver; no second Arc and no Linux/oneAPI run.
- One prompt for the eight-token check and one prefix for the teacher-forced gate.
- The 5-trit pack is Bonsai/qwen35 only; `--trit-pack 5` refuses other architectures. The Arc
  step reads it and the CPU engine transcodes it; the CUDA/ROCm, tensor-parallel, tandem and
  fast-head paths refuse it by name.
- The 27B CPU load was not measured; only the 2B 5-trit pack was loaded in the CPU engine.
- `intel-pack`'s persistent eight-row kernel remains 4-trit only; the 5-trit pack uses the per-shape
  kernel and the step path (which was already per-shape).
- No model-quality change: both packs re-encode the same source trits and scales.

Raw reports: `run-27b-*.json`, `step-27b-*-resident*.json`, and `pack-27b-*.json` in this directory.
