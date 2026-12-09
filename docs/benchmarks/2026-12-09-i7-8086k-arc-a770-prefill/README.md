# A770 token-axis prefill: exactness and a measured miss

Date: 2026-12-09. Host: i7-8086K, Intel Arc A770 16 GB, Windows, OpenCL C path.
Packs: `bonsai-2.5-27b` (4-trit) and `bonsai-2b` (4-trit).
Code: `kindi/intel_pack.py`, `kindi/intel_step.py`, `kindi/intel_engine.py`.
Design: `docs/development/ARC-PREFILL-20261209.md`.

## What was tested

The token-axis kernels take T folded input rows and return T output rows. The chunk
path batches the projections, keeps the GDN delta/conv and the attention K/V append in
token order, and uploads the host state once at the chunk boundary.

The exactness gate is the CPU engine, not the per-token Arc loop:

```
KINDI_DEVICE=intel KINDI_INTEL_DEVICE_NAME=Arc \
KINDI_ARC_PACK=C:/Users/ICH/.kindi/packs/bonsai-2.5-27b \
KINDI_ARC_CTX=2048 KINDI_ARC_EXPECT_TRIT_PACK=4 \
python -m pytest -q tests/test_intel_server.py -k "token_axis or feed_batch_restores"
```

## Results

### Exactness

| pack | prompt | token-axis result | reference | max abs logit difference |
|---|---|---|---|---|
| 2B | 17 tokens | 83 | 83 | 5.1e-4 |
| 27B, 4-trit | 17 tokens | 25 | 25 | 2.5e-4 |
| 27B, 5-trit | 6 tokens | 30 | 30 | 3.1e-4 (Arc loop oracle) |

The one-token kernel check (four rows, three 27B matrices) reports `0.0` against the
single-token GEMV for every row.

### Rate (27B, 8-token prompt)

| path | prefill time |
|---|---|
| token-axis host-state chunk | 3.1 s |
| resident `feed` loop | 0.5 s |

The chunk is slower. A single 27B FFN gate matrix measured about 3.4 ms in the
8-token token-axis launch against 1.2 ms for one single-token launch; the host
delta-rule/attention stages and the blocking per-matrix readback cost more than the
projection reuse saves. This is why `ArcEngine.batch_max` stays 1 unless
`KINDI_INTEL_PREFILL=1`.

## Scope

The result is a correctness and checkpoint foundation, not a served-speed claim. The
next phase must keep the GDN/attention state and the norms on the device; the design
page names the two kernels that need writing.
