# ARC-1f online softmax at 27B geometry (2026-11-27)

Greedy `intel-run`, prompt `The first sixteen prime numbers are 2, 3, 5,`, 16 tokens
each. The `attn_fused` single pass now decodes with online softmax (running max +
running sum with rescaling) instead of the three score passes, so two K-cache read
passes per layer are gone on top of the launch and the `qr`/`kro` round-trips.
`KINDI_INTEL_ATTN=0` is the K7 code path (host attention) for A/B;
`KINDI_INTEL_ATTN_FUSED=0` keeps the split K9+K10 kernels for A/B (it is the default).

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 512 CU, 15932 MiB, driver 32.0.101.9175 |
| pack | `bonsai-2.5-27b`, 64 layers / D 5120 / NH 24 / NKV 4 / HD 256, 16 attention layers |
| code | `kindi/intel_step.py` (`attn_fused` online decode, `KINDI_INTEL_ATTN_FUSED`; spec twins `_attn_decode_online_numpy` + `test_attn_decode_online_matches_batch`, composition `test_attn_fused_order_matches_host_math`, live gate `test_attn_fused_matches_fallback`) |
| gate | the fused online pass must reproduce the split path's and the host path's tokens (it does: identical greedy sequences at 2B and 27B) and measure against K7 |

## Token-time A/B against the K7 path

| run | file | ms/step | queue ops/step |
|---|---|---|---|
| K7: host attention (`KINDI_INTEL_ATTN=0`) | `run-host.json` | **580.275** (steps 573.5-584.1) | 1558.0 |
| ARC-1: split K9+K10 (`KINDI_INTEL_ATTN=1`) | `run-split.json` | **584.330** (steps 574.9-593.2) | 1542.0 |
| ARC-1f: fused single pass, online softmax (`KINDI_INTEL_ATTN_FUSED=1`) | `run-fused.json` | **580.434** (steps 571.8-589.5) | 1526.0 |

**Dead even with K7, not strictly faster: 580.434 vs 580.275 ms/step (+0.03%, inside the
overlapping per-step ranges).** The online pass closed the ~2% gap the three-pass fusion
had (593.423 on 2026-11-27): the barrier cost is now paid for by the two saved K-cache
read passes. The op count is down (16 fewer launches, no `qr`/`kro` traffic, one K/V
pass per layer instead of three K passes), but the time is even -- so the K7 path stays
the default and the split kernels stay the `KINDI_INTEL_ATTN=1` default, per the
strictly-faster bar. Against the K5/K6 baseline the tree still stands at **-29%**
(833.134 -> 580.275) -- that gain is K7's and ARC-1/ARC-1f keep it.

## Exactness

The 2B greedy runs (same harness shape as the live gate, `KINDI_INTEL_ARGMAX=0` so logits
come back): fused, split and host agree on all 16 tokens. `fused-vs-split max|dlogit|`
is **2.91e-04** over all 16 x 248,320 logits -- no longer exactly 0.0, as expected: the
online rescaling rounds differently from the batch max-shift softmax. The twin
simulation bounds the kernel-level difference at 4e-09 on realistic-scale data, and the
fused path stays in the pre-existing device-vs-host band (fused-vs-host 3.45e-04 vs
split-vs-host 2.64e-04). The gate is token identity, and it passes: the 27B greedy
sequences here are identical across all three runs.

## Commands

    KINDI_INTEL_ATTN=0 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-host.json
    KINDI_INTEL_ATTN=1 KINDI_INTEL_ATTN_FUSED=0 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-split.json
    KINDI_INTEL_ATTN=1 KINDI_INTEL_ATTN_FUSED=1 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-fused.json
