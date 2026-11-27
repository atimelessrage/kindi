# K11 at 27B geometry: device argmax (2026-11-27)

Greedy `intel-run`, prompt `The first sixteen prime numbers are 2, 3, 5,`, 16 tokens
each. All three runs produce the identical 16-token sequence -- the kernel changes no
greedy decision. `KINDI_INTEL_ARGMAX=0` keeps the host argmax over the downloaded
logits row for A/B measurement.

`argmax_row` reduces the resident head row with one 256-lane work-group: each lane
strides the 248,320 logits keeping its local best with strict `>`, then lane 0 reduces
the 256 locals in lane order -- first max wins, like `np.argmax` and kcpu.c's head loop.
The index (plus the value bits for debugging) comes back as 8 bytes instead of the
993 KiB logits row. The oracle path returns no logits, so dlogit comparison is skipped
there and token identity is the gate.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 512 CU, 15932 MiB, driver 32.0.101.9175 |
| pack | `bonsai-2.5-27b`, 64 layers, vocab 248320 |
| code | `kindi/intel_step.py` (`argmax_row`, `KINDI_INTEL_ARGMAX`, default on) |
| gate | identical greedy sequence with the 993 KiB download gone |

## Token-time delta

| run | file | ms/step | queue ops/step |
|---|---|---|---|
| host argmax (K7 path) | `run-noargmax.json` | **586.314** (steps 583.4-590.4) | 1558.0 |
| device argmax | `run-argmax.json` | **583.914** (steps 578.6-589.7) | 1558.0 |
| device argmax, repeat | `run-argmax-repeat.json` | **583.310** (steps 579.9-590.9) | 1558.0 |

**586.314 -> 583.914/583.310 ms/step (-0.4%/-0.5%)**: win-or-wash, directionally
consistent across both runs and the 2B pair (-1.4%). The op count is unchanged by
design -- the GEMV, the reduction and the read were already counted; only the bytes
shrank (993 KiB -> 8 B). The default stays on.

Against the K5/K6 baseline the tree stands at **-30%** (833.134 -> 583.310); the P5
gate (>= 5 tok/s, i.e. <= 200 ms/step) is still ~2.9x away.

## Exactness

The 2B teacher-forced oracle (`../2026-11-27-i7-8086k-arc-a770-bonsai25-2b-argmax/`)
is 16/16 token-exact with argmax on and off (the device path records null dlogits;
identity is the gate). The 27B greedy sequences here are identical across all runs.

## Commands

    python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-argmax.json
    KINDI_INTEL_ARGMAX=0 python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --json > run-noargmax.json

(`pack.dir` in the JSONs is sanitized to `~/` before staging.)

## What this is not

- **Not a 27B oracle.** Same caveat as the ARC-1 page: `intel-step` at 27B was never
  run in this tree (CPU+device co-resident fails in `_allocate`); exactness at 27B
  rests on identical greedy sequences.
