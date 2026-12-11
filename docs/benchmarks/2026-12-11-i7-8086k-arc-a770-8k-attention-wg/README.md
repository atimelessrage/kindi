# Bonsai 2B at 8K on the Arc A770: work-group attention covers 8,192 keys, 227.60 s prefill

**Result (2026-12-11):** `ATTN_WG_MAX` moves **4,096 -> 8,192**.  The work-group attention kernel
now covers the full **8,192-key** case: 8,191 head-less prefill steps take **227.60 s**, the
headed step is 0.0482 s, and the id is `[128]`.  Above 4K the one-work-item-per-head fallback
made 8K unusable.  The same
2B case at 5,120 tokens moves **1,126.18 -> 110.61 s (10.18x)** with only the cap changed.  The
4,096-token case stays at **77.56 s** (recorded 77.88 s), so the larger local-memory reservation
costs no measurable 4K rate.

The score and weight rows are `2 x 4 bytes x 8,192 = 64 KiB`, the full local-memory budget of one
Xe core.  The cap is chosen at device open from its reported local memory: a 64 KiB device gets
8,192 keys, a 32 KiB device keeps 4,096, so a smaller card falls back instead of failing the
eager build.  The kernel's arithmetic and order are unchanged; only the array sizes and the
dispatch boundary change, so the output stays `[128]` at every measured length.

## Hardware and pack

| Part | Value |
|---|---|
| CPU / RAM | Intel Core i7-8086K (6 cores / 12 threads) / 32 GB |
| Card | Intel Arc A770 16 GB, driver `32.0.101.9175`, OpenCL C 1.2 |
| Runtime | Windows 10 build 19045, CPython 3.13.6 |
| Pack | `~/.kindi/packs/bonsai-2b`, f16 K/V, 24 layers |
| Harness | `tools/arc_regression.py --check 2b`, `--expected-ids 128` |

## Results

Same command, one cap value changed:

```bash
python tools/arc_regression.py --check 2b \
  --pack-2b "$HOME/.kindi/packs/bonsai-2b" \
  --fill-to 8192 --ctx 12288 --n-new 1 --expected-ids 128
```

| Prompt | Cap 4,096 | Cap **8,192** | Change | Id | First step |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 77.88 s (recorded) | **77.56 s** | -0.4% (noise) | 128 | 0.030 s |
| 5,120 | **1,126.18 s** | **110.61 s** | **10.18x faster** | 128 | 1.140 -> 0.035 s |
| 8,192 | not run (fallback above 4K) | **227.60 s** | — | 128 | 0.0482 s |

`prefill_s` times the first N-1 head-less steps; the headed step is separate.  Rates over those
steps: 4,096 **52.80 tok/s** prefill, 5,120 **46.28 tok/s**, 8,192 **35.99 tok/s**.  The rate falls
with length because every step scans more keys; it no longer falls off a cliff.

The recorded 2026-12-08 8K point was **7,052.51 s** with the old 2,048 cap.  Against that row the
new 8K time is **31.0x** shorter, but that old row also predates the 4K fix; the same-code 5,120
A/B above is the clean attribution for this change.

## Why 8,192 fits

The kernel keeps one score row and one weight row in local memory, 4 bytes per key each.  At
4,096 keys that is 32 KiB; at 8,192 keys it is **64 KiB**, exactly `LOCAL_MEM_BYTES`.  The build
option `-DATTN_WG_MAX=8192` and the Python constant are generated from the same value, and the
kernel compiled and ran on the A770 in the short `intel-step` check before the 8K case; the A770
reports `local_mem_kib=64`, so its selected cap is 8,192.  A final 4,096 control after the
device-aware selection measures **77.53 s** (id 128).  Occupancy is one work-group per Xe core; the 2B has 8 attention heads, so at most 8 of the
32 cores hold a group, and the 4,096 control shows no loss from the larger reservation.

## What this shows and does not show

- **Shows:** the resident/device-attention path (`ArcEngine`, the default server resident mode)
  now covers 8,192 keys on the work-group kernel; the 2B 8K case prefills 8,191 steps in
  227.60 s (headed step 0.0482 s, id 128); the same-case 5,120 A/B is 10.18x faster; 4K is
  unchanged.
- **Does not show:** a 27B 8K run, a served 8K request, a 2B 8K CPU oracle (the id is the recorded
  expected id, not a fresh CPU comparison), a context above 8,192 (it still takes the fallback),
  or a tiled/online-softmax kernel.  One run per point, one host and driver.

## Raw evidence

- [`regression-2b-8192-cap8192.json`](regression-2b-8192-cap8192.json),
  [`regression-2b-8192-cap8192.txt`](regression-2b-8192-cap8192.txt): the 8K case.
- [`regression-2b-5120-cap4096.json`](regression-2b-5120-cap4096.json),
  [`regression-2b-5120-cap8192.json`](regression-2b-5120-cap8192.json): the clean 5,120 A/B.
- [`regression-2b-4096-cap8192.json`](regression-2b-4096-cap8192.json): the 4K control.
- [`regression-2b-4096-final-cap8192.json`](regression-2b-4096-final-cap8192.json): the 4K
  control after the device-aware cap selection (77.53 s).
- The `.txt` companions hold the one-line `2b PASS ids=[128]` result for each run.
