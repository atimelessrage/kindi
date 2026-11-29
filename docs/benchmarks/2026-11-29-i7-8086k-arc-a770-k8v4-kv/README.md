# q8-K/q4-V on the Arc A770 host attention path (2026-11-29)

Status: **measured probe, experimental.** The 27B decode step's host-attention cache can now
store K as q8_0 and V as symmetric 4-bit (`KINDI_KV=k8v4`), the CUDA plan engine's
asymmetric cache mode. It is gated exactly as on CUDA: `KINDI_KV_EXPERIMENTAL=1` is required,
because 4-bit V is lossy beyond q8_0. The ARC-1 device-attention path is f16-only and refuses
the combination rather than falling back.

## What changed

`kindi/intel_step.py` gains `q4_encode`/`q4_decode` (16 packed bytes + one fp16 scale per 32
values, `d = amax / 7`, values round to nearest ties-to-even into [-8, 7] and store as
nibble + 8, low nibble first; a zero block stores `d = 0` and the neutral nibble 8) and the
`k8v4` branch in `_kv_mode`, `reset`/allocation, the footprint report and `_attn`. K keeps the
q8_0 codec; V uses the 4-bit codec.

The same commit restores CUDA's `q4_block`, which the v0.8.0 merge dropped while keeping
`k_store_k8v4`: the `.cu` referenced an undefined device function. It is back at its original
place and `tests/test_kernel_arity.py` fails if the definition disappears again. No CUDA
compiler or driver exists on this host, so that compile path is source-pinned, not run.

## Run

```bat
set KINDI_KV=k8v4
set KINDI_KV_EXPERIMENTAL=1
python -m kindi intel-run --pack <PACK>/bonsai-2.5-27b --device-name Arc ^
  --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --ctx 8192 --json
```

f16 and q8_0 rows are the same command/window from the
[q8_0 page](../2026-11-29-i7-8086k-arc-a770-q8-kv/README.md); k8v4 is this run.

| context | mode | K/V bytes | fraction of f16 | 16 tokens | median ms/step |
|---|---|---:|---:|---|---:|
| 2,048 | f16 | 134,217,728 | 1.000 | identical | 220.143 |
| 2,048 | q8_0 | 71,303,168 | 0.531 | identical | 229.695 |
| 2,048 | k8v4 | **54,525,952** | **0.406** | identical | 230.095 |
| 8,192 | f16 | 536,870,912 | 1.000 | identical | 222.747 |
| 8,192 | q8_0 | 285,212,672 | 0.531 | identical | 229.532 |
| 8,192 | k8v4 | **218,103,808** | **0.406** | identical | 228.123 |

All three modes produce the same 16 ids at both contexts:

`[220, 22, 11, 220, 16, 16, 11, 220, 16, 18, 11, 220, 16, 22, 11, 220]`

so this prompt does not move under either quantization. That is not an exactness claim: 4-bit V
is lossy, which is why the mode is behind `KINDI_KV_EXPERIMENTAL=1` and why the CUDA page records
its KLD at 1.3e-04/2.3e-04 nats at 2K/8K. On this host attention path k8v4 is not slower than
q8_0 (228-230 ms/step vs 229-230), and it stores 76.5% of q8_0's cache and 40.6% of f16's.

## Limits

- **Host attention only.** `KINDI_INTEL_ATTN=1` with `k8v4` exits; the ARC-1 kernels read f16 K/V.
- **Gated and lossy.** `KINDI_KV_EXPERIMENTAL=1` is required, as on the CUDA plan engine.
- **One prompt, greedy, 16 tokens.** No KLD/verify sweep on the Arc; the CUDA KLD numbers above are
  the plan engine's, not this path's.
- **CUDA path not compiled here.** The restored `q4_block` is checked by source, not nvcc.

Artifacts: [`run-2048-k8v4.json`](run-2048-k8v4.json), [`run-8192-k8v4.json`](run-8192-k8v4.json)
(16 step rows each, pack/home paths sanitised).
