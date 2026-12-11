# Bonsai 2.5 27B 5-trit on the Arc A770: 20.10 tok/s, 291.28 s at 4K

**Result (2026-12-11):** the 5-trit Bonsai 2.5 27B pack is rebuilt from the same
`Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` source with the current `1.0.0-fork` converter.  It decodes
at **20.10 tok/s** (median of 19.46 / 20.10 / 20.20) at ctx 2,048, against **17.55 tok/s** for
the 4-trit pack in the 2026-12-10 1.0.0 run (**+14.5%**).  A 4,096-token prompt prefills in **291.28 s**,
against **320.21 s** for the 4-trit pack (**9.0% shorter**).

Every run returns the same ids as the 4-trit pack: `[11751, 13, 248046]` (` Paris.<|im_end|>`,
EOS after three tokens) at short context, and id `128` at 4K.  The 27B number is therefore not
limited to the 4-trit pack.

## Hardware and tree

| Part | Value |
|---|---|
| Card | Intel Arc A770 16 GB, driver `32.0.101.9175`, OpenCL 3.0 |
| CPU / RAM | Intel Core i7-8086K (6 cores / 12 threads) / 32 GB |
| OS / Python | Windows 10 build 19045 / CPython 3.13.6 |
| Tree | `7a59bcf` on `main`, `kindi 1.0.0-fork+7a59bcf` |
| Pack | `T:/kindi-packs/bonsai-2.5-27b-trit5` (5-trit, 64 layers, D 5120) |
| 4-trit control | `~/.kindi/packs/bonsai-2.5-27b`, 17.55 tok/s and 320.21 s in the 1.0.0 run |

## The rebuilt pack

`python -m kindi convert ~/.kindi/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf --out
T:/kindi-packs/bonsai-2.5-27b-trit5 --trit-pack 5 --force`

| Property | Value |
|---|---|
| Source | `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`, 5,993,834,848 bytes |
| Source SHA-256 | `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe` |
| `trit_pack` | **5** (26 code bytes per 128 weights, 24 five-trit + 2 four-trit bytes) |
| Code bytes | **5,457,920,000** (4-trit: 6,717,440,000; **18.75% fewer**) |
| Scales / f32 | 419,840,000 / 104,953,856 bytes |
| Pack size | **5,983 MB** |
| Build | 316 s, converter `1.0.0-fork+7a59bcf` |

The source SHA is the same one the 4-trit pack and the 5-trit gate pin, so both packs re-encode
the same weights.

## Short-context decode

`python -m kindi intel-run --resident --pack T:/kindi-packs/bonsai-2.5-27b-trit5 --prompt
"The capital of France is" --tokens 8 --ctx 2048 --device-name Arc --json`, three separate
processes.

| Run | Decode tok/s | TTFT | Tokens |
|---|---:|---:|---|
| r1 | 19.46 | 0.306 s | `[11751, 13, 248046]` |
| r2 | 20.10 | 0.303 s | same |
| r3 | 20.20 | 0.307 s | same |
| **median** | **20.10** | **0.306 s** | same |

The 4-trit control on the same merged engine is 17.55 tok/s (17.56 / 17.54 / 17.55, from the
[1.0.0 run](../2026-12-10-i7-8086k-arc-a770-1.0.0/README.md)); the 5-trit pack is 2.55 tok/s
higher (+14.5%).  The recorded 5-trit value from 2026-12-09 is 20.08 tok/s, so the rebuilt pack
and the current engine reproduce it.

## 4,096-token prefill

Resident probe: 4,096 ids from the repeated seed `128, 2562, 2027, 31823`, ctx 8,192,
`head=False` prefill, one headed step.

| Pack | Prefill | Fast bucket (0-2,047) | Slow bucket (2,048+) | Last step | Id |
|---|---:|---:|---:|---:|---:|
| 4-trit | 320.21 s | 66.37 ms | 89.86 ms | 101.23 ms | 128 |
| **5-trit** | **291.28 s** | **59.49 ms** | **82.94 ms** | **93.53 ms** | 128 |
| Change | **9.0% shorter** | 10.4% lower | 7.7% lower | 7.6% lower | same |

The 4-trit row is the 2026-12-11 probe from
[`../2026-12-10-i7-8086k-arc-a770-1.0.0/27b-4096.json`](../2026-12-10-i7-8086k-arc-a770-1.0.0/27b-4096.json);
both runs use the same prompt, context and probe pattern.

## What this shows and does not show

- **Shows:** the current converter can rebuild the 5-trit 27B pack from the pinned source; the
  current engine runs it on the A770 at 20.10 tok/s and 291.28 s for 4K, with the same ids as
  the 4-trit pack; the 5-trit layout saves 18.75% of the code bytes.
- **Does not show:** a server or long-reply rate, a 2,100-token A/B, a 5-trit **quality** claim
  (both packs re-encode the same source weights), an 8K run, or a second GPU/host.  One prompt,
  one context per row.

## Raw evidence

- [`convert.txt`](convert.txt): the rebuild, `pack written ... (5983 MB) in 316s`.
- [`intel-support.txt`](intel-support.txt): the pack's fit and geometry.
- [`5trit-short-r1.json`](5trit-short-r1.json), [`r2`](5trit-short-r2.json),
  [`r3`](5trit-short-r3.json): the three short decodes.
- [`5trit-4k.json`](5trit-4k.json): the 4,096-token probe.
- [`5trit-4k.txt`](5trit-4k.txt): the probe's output.

The probe is a temporary script (not tracked): it builds
`ArcStep(pack, ctx=8192, device_name="Arc", resident=True)`, feeds 4,095 ids with `head=False`,
then one headed step.
