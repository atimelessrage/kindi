# Zero-tile density audit

Status: **measured 2026-12-05; NO-GO for a structured skip on the Bonsai packs.**

This page records the design, test contract and result of roadmap item 5 in
[Ternary speed proposals](../ROADMAP.md#ternary-speed-proposals-2026-11-20). The
roadmap proposed a metadata skip only when an aligned tensor has at least 15%
all-zero tiles. The four local Bonsai packs do not come close, so no kernel,
pack format or engine code changed.

Evidence: [2026-12-05 zero-tile run](../benchmarks/2026-12-05-i7-8086k-cpu-zero-tile-audit/README.md)
and its [machine-readable summary](../benchmarks/2026-12-05-i7-8086k-cpu-zero-tile-audit/results.json).

## Contract

- A ternary trit of `1` is a zero weight when its scale is nonzero
  (`weight = (trit - 1) * scale`). The tile gate counts trits. A zero scale also
  makes its 128-weight group zero, so zero scales are measured and reported
  separately rather than silently folded into the trit gate.
- A tile is counted only when its full row and column extent fits the tensor.
  Partial edge tiles are not extrapolated; tensors that do not align are
  reported separately.
- Shapes are 8x8, 16x16 and 1x128. The last is one 128-value scale group.
- The candidate bar is 15% all-zero tiles in an aligned tensor. A candidate is a
  signal to prototype a skip, not permission to ship one; the roadmap still
  requires `kindi verify` 4/4, p50 decode >=1.05x and no peak-VRAM growth.
- The scanner validates the pack first: `bcodes.bin`, `bcodes_index.json`,
  `kindi_pack.json` and `dpm.bin` must exist, every tensor must be positive,
  byte-aligned and a whole multiple of 128 columns (the engine's scale phase),
  every byte region must fit `bcodes.bin`, every `dpm_off` must address enough
  fp16 scales in `dpm.bin`, and every byte must be in the ternary alphabet
  (0..80). A corrupt pack is a readable failure, not a silent undercount.

## Measurement

The scan ran read-only over the local 2B, 4B, 9B and 2.5 27B packs on one
i7-8086K. Individual zero trits are common:

| pack | zero trits | zero scales | 8x8 all-zero | 16x16 all-zero | 1x128 all-zero |
|---|---:|---:|---:|---:|---:|
| 2B | 32.638608% | 224 / 14,688,256 | 0 / 29,376,512 | 0 / 7,344,128 | 224 / 14,688,256 |
| 4B | 31.731285% | 0 / 32,819,200 | 0 / 65,638,400 | 0 / 16,409,600 | 0 / 32,819,200 |
| 9B | 32.757442% | 0 / 69,894,144 | 0 / 139,788,288 | 0 / 34,947,072 | 0 / 69,894,144 |
| 2.5 27B | 32.759002% | 0 / 209,920,000 | 0 / 419,840,000 | 0 / 104,960,000 | 0 / 209,920,000 |

All three shapes covered 100% of each pack's weights. The only non-zero 1x128
trit count is 224 groups in the 2B's `blk.0.attn_qkv.weight` (0.227865% of that
tensor), and the same tensor holds all 224 zero fp16 scales; the 4B, 9B and 27B
have no zero scales. No aligned tensor in any pack reaches 15%, so the
candidate list is empty and the decision is a no-go. The per-tensor rows are in
[`per-tensor.csv`](../benchmarks/2026-12-05-i7-8086k-cpu-zero-tile-audit/per-tensor.csv),
including zero scales; the trit gate is not silently merged with them, and the
no-go holds on the trit tiles alone.

## Decision

Do not add a structured all-zero-tile skip for these packs. The individual zero
rate does not imply tile sparsity: the model's zeros are scattered, and a
per-weight branch would add work for every non-zero. Reopen only when a new
pack shows an aligned tensor at or above the 15% bar; then apply the roadmap's
exactness and speed gates before changing a kernel.

This is a measurement of four local Bonsai packs, not a claim about ternary
models in general. No GPU, model load, speed test or support claim is involved.

## Test specification

`tests/test_zero_tile_audit.py` pins the external behavior, not private calls;
`tests/test_zero_tile_combine.py` owns the committed aggregate rebuild:

- a synthetic pack with known all-zero and mixed tiles gives exact zero-trit
  and tile counts at all three shapes;
- a tile containing one non-zero weight is not all-zero, and an unaligned tensor
  is excluded rather than partially counted;
- coverage, aligned/unaligned tensor counts and the exact 15% candidate boundary
  are checked (12 of 80 tiles is a candidate; 0.1500000001 is not);
- zero scales are counted separately from trit tiles, and the committed
  per-tensor CSV aggregates back to every pack total;
- the committed `results.json` is rebuilt exactly from the four full per-pack
  reports, so the aggregate and the per-pack evidence cannot drift apart;
- slot batching is an implementation choice that cannot change the report, and
  accepted custom tile shapes are tile-aware even when they do not divide the
  default 32-slot batch;
- a truncated pack, a missing `bcodes.bin`, `bcodes_index.json`,
  `kindi_pack.json` or `dpm.bin`, a tensor without whole 128-column phases, an
  odd `dpm_off`, a non-object manifest, an empty tensor set and a byte outside
  0..80 are refused with the offending file/tensor named;
- the CLI writes the JSON report and per-tensor CSV (including a custom tile
  set), prints the summary, and returns 2 for invalid geometry, thresholds,
  tile shapes or output paths;
- a Hypothesis property compares the vectorized scan with a direct per-tile
  model on random 16x16 ternary matrices.

The test file passes 34 tests on the CPU-only host. The live measurement is
reproducible with:

```sh
python -m tools.zero_tile_audit PACK --json report.json --csv tensors.csv --top 5
python -m tools.zero_tile_combine report-2b.json report-4b.json report-9b.json report-27b.json \
  --measured 2026-12-05 --host "i7-8086K, Windows, CPU only" --json results.json
```

Limits: only the four local packs were measured; a future pack or a different
ternary format needs its own run. The report counts stored trits, zero scales
and full trit tiles, so it does not price branch-prediction or decode overhead. Those are reasons to
be conservative about a skip, not gates this audit can decide.
