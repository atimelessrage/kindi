# Zero-tile density audit (2B/4B/9B/2.5 27B)

**Result: NO-GO for a structured all-zero-tile skip on these packs.** The
individual zero trits are common (31.7-32.8%), but they are not arranged in
the tiles a packed-data skip would need: every 8x8 and 16x16 tile has at least
one non-zero trit, and the 1x128 shape has only one non-trivial tensor, far
below the roadmap's 15% bar.

- Date: 2026-12-05
- Host: one i7-8086K, Windows, CPU-only; the scan reads pack files and runs no
  model.
- Tool: [`tools/zero_tile_audit.py`](../../../tools/zero_tile_audit.py)
- Contract and test record: [ZERO-TILE-AUDIT.md](../../development/ZERO-TILE-AUDIT.md)
- Roadmap row: [zero-tile density](../../ROADMAP.md#ternary-speed-proposals-2026-11-20)

## Method

A pack byte stores four balanced trits in base 3:
`byte = t0 + 3*t1 + 9*t2 + 27*t3`; a trit of `1` is the exact zero weight
(`weight = (trit - 1) * scale`). The tool reads the pack's own
`bcodes.bin`/`bcodes_index.json`/`dpm.bin`, validates whole 128-column scale
phases and every tensor region, and counts:

- every zero trit (the individual zero-trit fraction);
- full 8x8, 16x16 and 1x128 tiles whose every trit is zero;
- zero `dpm` scales separately, since a zero scale also makes its whole group
  zero even when the stored trits are not.

Only full tiles are counted. A tensor whose rows or columns do not divide the
tile shape is reported as unaligned rather than having its edge counted as a
partial tile; all four packs were 100% covered at all three shapes. `1x128` is
one scale group. Scale values are not folded into the trit tile test: the gate
is about the stored trits, which a packed skip can inspect without reading
scales, and the zero-scale count is reported alongside it rather than silently
merged.

The equivalent command for any pack is:

```sh
python -m tools.zero_tile_audit PACK
python -m tools.zero_tile_audit PACK --json report.json --csv tensors.csv --top 5
```

`results.json` aggregates the four full per-pack JSON reports kept under
[`reports/`](reports/); `per-tensor.csv` is the concatenation of their `--csv`
rows. Rebuild the aggregate from those reports with:

```sh
python -m tools.zero_tile_combine \
  docs/benchmarks/2026-12-05-i7-8086k-cpu-zero-tile-audit/reports/bonsai-2b.json \
  docs/benchmarks/2026-12-05-i7-8086k-cpu-zero-tile-audit/reports/bonsai-4b.json \
  docs/benchmarks/2026-12-05-i7-8086k-cpu-zero-tile-audit/reports/bonsai-9b.json \
  docs/benchmarks/2026-12-05-i7-8086k-cpu-zero-tile-audit/reports/bonsai-2.5-27b.json \
  --measured 2026-12-05 --host "i7-8086K, Windows, CPU only" \
  --json docs/benchmarks/2026-12-05-i7-8086k-cpu-zero-tile-audit/results.json
```

Pack order follows the argument order, so the four paths above reproduce the
committed order (a glob would sort 2.5 27B first). `decision` is `no-go` when no
report lists a tile candidate and `candidate` otherwise; the combiner does not
apply the roadmap's timing, exactness or memory gates.

The committed-data tests rebuild `results.json` from the four reports and
re-sum every CSV row back to each pack total, so the aggregate cannot drift
silently from the per-pack evidence.

## Results

`zero trits` is the individual count and `zero scales` is the separate scale
count. Tile cells are `all-zero / full tiles`; every tile shape covered 100% of
the weights.

| pack | tensors | weights | zero trits | zero scales | 8x8 all-zero | 16x16 all-zero | 1x128 all-zero |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bonsai 2 2B | 151 | 1,880,096,768 | 613,637,416 (32.638608%) | 224 / 14,688,256 | 0 / 29,376,512 | 0 / 7,344,128 | 224 / 14,688,256 (0.001525%) |
| Bonsai 2 4B | 201 | 4,200,857,600 | 1,332,986,098 (31.731285%) | 0 / 32,819,200 | 0 / 65,638,400 | 0 / 16,409,600 | 0 / 32,819,200 |
| Bonsai 2 9B | 202 | 8,946,450,432 | 2,930,628,287 (32.757442%) | 0 / 69,894,144 | 0 / 139,788,288 | 0 / 34,947,072 | 0 / 69,894,144 |
| Bonsai 2.5 27B | 402 | 26,869,760,000 | 8,802,265,084 (32.759002%) | 0 / 209,920,000 | 0 / 419,840,000 | 0 / 104,960,000 | 0 / 209,920,000 |

Source pack sha256 values recorded by the manifests:

- 2B: `36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa`
- 4B: `56711263ec9a9ffeaa74a3a0e58dece8127cf9268404746c721113ca76994d60`
- 9B: `3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b`
- 2.5 27B: `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`

The entire 1x128 count on the 2B is 224 zero groups in
`blk.0.attn_qkv.weight` (224 / 98,304 = 0.227865% of that tensor); every other
aligned tensor in that pack has zero 1x128 groups. The same tensor also holds
all 224 zero `dpm` scales in the 2B (224 / 98,304); the 4B, 9B and 27B have no
zero scales. No tensor in any pack reaches the 15% candidate bar, so the tool
reports no candidates at the default threshold.

The full per-tensor report is [`per-tensor.csv`](per-tensor.csv) (956 rows: every
tensor's zero trits, zero scales and 8x8/16x16/1x128 counts and fractions). It
is the audit behind the "no aligned tensor reaches 15%" claim. Only one tensor
in all four packs has any all-zero trit tile:

| pack | tensor | shape | 1x128 all-zero |
|---|---|---:|---:|
| Bonsai 2 2B | `blk.0.attn_qkv.weight` | 6,144 x 2,048 | 224 / 98,304 (0.227865%) |

Every other tensor has zero all-zero trit tiles at all three shapes, and every
8x8 and 16x16 count in the CSV is zero. A zero `dpm` scale with non-zero codes
would also be mathematically zero but is outside the trit count; it is reported
separately and is not needed for the decision, because the 2B's 224 zero-scale
groups are in the same qkv tensor and no tensor has a non-zero 8x8/16x16 trit
count. The no-go does not depend on merging the two counts.

## Decision

No metadata skip kernel, no kernel change and no speed claim. The zero trits
are mostly isolated: a per-weight branch would add decode work for the 1-in-3
zeros, and a tile skip would find essentially no tiles. Reopen only if a new
pack family shows an aligned tensor at or above 15% all-zero tiles at 8x8,
16x16 or 1x128; then the roadmap's exactness and speed gates apply before a
kernel lands.

The measurement is read-only; no model was loaded, no GPU was used and no
support claim is made. The four packs are the local Bonsai family, not a claim
about ternary models in general.
