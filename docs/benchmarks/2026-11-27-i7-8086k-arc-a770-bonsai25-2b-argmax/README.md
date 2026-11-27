# K11 at 2B geometry: device argmax (2026-11-27)

Teacher-forced `intel-step` against `kindi.cpu.Engine`, 16 steps each. Both paths
verify (`ok: true`, every step matches the CPU token); the token sequences are
identical. The device path returns no logits row, so its steps record null dlogits
and token identity is the gate.

| run | file | tokens | ms/step | queue ops/step |
|---|---|---|---|---|
| device argmax | `run-argmax.json` | 16/16 match | 116.136 | 588.0 |
| host argmax | `run-noargmax.json` | 16/16 match | 117.802 | 588.0 |

The op count is identical (the GEMV, the reduction and the read were already counted;
only the bytes shrank). 2B is the exactness gate -- the 27B page carries the verdict.

## Commands

    python -m kindi intel-step --pack ~/.kindi/packs/bonsai-2b --device-name Arc --steps 16 --json > run-argmax.json
    KINDI_INTEL_ARGMAX=0 python -m kindi intel-step --pack ~/.kindi/packs/bonsai-2b --device-name Arc --steps 16 --json > run-noargmax.json

(`pack.dir` in the JSONs is sanitized to `~/` before staging.)
