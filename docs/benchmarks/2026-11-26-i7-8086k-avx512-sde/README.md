# C7: the archived AVX-512 kernels, settled under Intel SDE

The wip snapshot (`81cf295:kindi/kcpu.c`) holds three AVX-512 functions that never
made it into the tree: `fwht_block_avx512`, `rows16_avx512`, and
`rows16_avx512_vnni`. The ledger (`docs/AUTOTUNE.md`) kept them parked on the
grounds that no host here has AVX-512, so they could not be compiled or verified.
Intel SDE removes that excuse: it emulates AVX-512 on this AVX2-only i7-8086K,
so the C7 gate is a functional bit-exactness check against the shipped kernels,
five shapes each, ship-if-exact else delete-with-evidence.

## Method

- Emulator: Intel SDE `sde-external-10.13.1-2026-07-28-win`
  (`downloadmirror.intel.com/924984/...`, 34.5 MB, SHA256 verified
  `74e626ed...f335f651`), chip `-skx` (Skylake-Server: AVX512F/CD/BW/DQ/VL,
  VNNI). SDE 10.x needs no license click for the tarball itself.
- Harness: `bench-logs/avx512_sde_probe.c` (untracked scratch). It compiles the
  archived functions **verbatim** (renamed only) next to two references: the
  snapshot's own `rows8_avx2` (arithmetically identical to the shipped
  `kindi/kcpu.c` `rows8` with FMA) and a plain-C scalar oracle that replays the
  rows8 accumulation order with `fmaf`. The scalar `fwht_block` is also
  verbatim. Seed `0xC7`; pair codes uniform 0..8 (code 8 exercises the
  both-zero mask path); scales and inputs uniform +-2 with exact zeros.
- Builds (clang 18.1.8, engine flags): ref
  `-O3 -mavx2 -mfma -mf16c -ffp-contract=off -fno-vectorize -fno-slp-vectorize`
  runs natively; avx512 adds `-mavx512f -mavx512vl -DWITH_AVX512` and runs
  under `sde -skx`. The `-fno-vectorize` pair keeps the scalar oracle at its
  written summation order (auto-vectorized reductions would re-round it).
- Reference validation, native: ref-vs-scalar 16/16 exact, maxabs 0, on all
  five GEMV shapes. The comparison that follows is therefore
  archived-AVX-512 versus the shipped kernel, transitively.
- Raw console output is `sde-run.log` (four consecutive SDE runs printed
  byte-identical lines); machine-readable values are `results.json`.

## Results: GEMV `rows16_avx512` vs shipped `rows8`

R = 16 rows (one 16-wide block), C across real engine widths.

| C | ref vs scalar | archived first 8 lanes | archived lanes 8-15 |
|---|---|---|---|
| 256 | 16/16 | 8/8 | 0/8, maxabs 32 |
| 2048 | 16/16 | 8/8 | 0/8, maxabs 116 |
| 5120 | 16/16 | 8/8 | 0/8, maxabs 167 |
| 6144 | 16/16 | 8/8 | 0/8, maxabs 175 |
| 17408 | 16/16 | 8/8 | 0/8, maxabs 355 |

Reading: the 16-wide arithmetic port itself is sound (first 8 lanes
bit-identical on every shape, maxabs 0), but the blocking is broken. The
shift-count vector wraps mod 32, so lanes 8-15 re-decode the same 8 codes as
lanes 0-7, and the 16-wide scale load eats the next group's 8 scales; lanes
8-15 are therefore duplicates times wrong scales (maxabs 32 at C=256 growing
to 355 at C=17408). Fixing it means re-blocking (128 words per 16-row group),
not re-tuning.

## Results: FWHT `fwht_block_avx512` vs scalar

| hb | exact | maxabs |
|---|---|---|
| 128 | 0/128 | 3.25e+04 |
| 256 | 0/256 | 7.39e+04 |
| 512 | 0/512 | 9.81e+04 |
| 1024 | 0/1024 | 8.09e+04 |
| 2048 | 0/2048 | 1.22e+05 |

Reading: structurally wrong, not borderline. The vector loop strides 16 for
every stage including h = 1, 2, 4, 8, computing overlapping 16-wide sums
instead of pairwise butterflies (outputs are off by 1e4 on O(1) inputs), and
those stages read and write up to 15 floats past the end of the block for
every hb. The run only completes because the harness pads the buffers; the
first unpadded attempt died inside SDE's dispatcher on the heap corruption.
The engine's live width is hb=1024: 0/1024.

## The third kernel, by inspection

`rows16_avx512_vnni` is an unfinished stub: its inner loop decodes weights
into stack arrays but never accumulates into `s0`/`s1`, so it returns zeros
for every input, and even the snapshot's own `kc_set_isa` maps the VNNI tier
back to `rows16_avx512`, never to this function. No emulation needed; there
is nothing to verify. It stays out with the rest.

## Decision

Neither kernel ships. The C7 bargain is discharged as delete-with-evidence:
the code is not in the tree (only in the wip snapshot branch), and this page
is the evidence it must not be ported as-is. Reopening either kernel needs
(a) a corrected blocking (rows16) or a stage-aware vectorization (fwht),
(b) this same SDE harness showing bit-exactness on all ten shapes, and
(c) an AVX-512 host or SDE-in-CI before it lands, since an unverifiable
kernel would be a claim, not a feature. Roadmap row 10 carries the verdict.
Claim `cpu-avx512-sde-20261126` (25 numbers).
