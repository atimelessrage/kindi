# Bonsai 2.5 27B 5-trit on the Arc A770: 20.10 tok/s, 291.28 s for 4,096 ids

**Result (2026-12-11):** the 5-trit Bonsai 2.5 27B pack is rebuilt from the same
`Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` source with the current `1.0.0-fork` converter.  It decodes
at **20.10 tok/s** (median of 19.46 / 20.10 / 20.20) at ctx 2,048, against **17.56 tok/s**
(17.61 / 17.56 / 17.53) for the 4-trit pack at the same engine commit (**+14.5%**).  A
4,096-id prompt takes **291.28 s** in 4,095 head-less prefill steps, against **317.22 s** for
the 4-trit pack with the same probe (**8.2% shorter**).

Every run returns the same ids as the 4-trit pack: `[11751, 13, 248046]` (` Paris.<|im_end|>`,
EOS after three tokens) at short context, and id `128` at 4K.  The 27B number is therefore not
limited to the 4-trit pack.

## Hardware and tree

| Part | Value |
|---|---|
| Card | Intel Arc A770 16 GB, driver `32.0.101.9175`, OpenCL 3.0 platform (OpenCL C 1.2) |
| CPU / RAM | Intel Core i7-8086K (6 cores / 12 threads) / 32 GB |
| OS / Python | Windows 10 build 19045 / CPython 3.13.6 |
| Tree | `7a59bcf` for the 5-trit runs, `76be3bb` for the 4-trit control; `git diff 7a59bcf..76be3bb -- kindi/ tools/` is empty, so both packs run the same engine code |
| Pack | `~/.kindi/packs/bonsai-2.5-27b-trit5` (5-trit, 64 layers, D 5120) |
| 4-trit control | `~/.kindi/packs/bonsai-2.5-27b`, same prompt and probe |

## The rebuilt pack

`python -m kindi convert ~/.kindi/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf --out
~/.kindi/packs/bonsai-2.5-27b-trit5 --trit-pack 5 --force`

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
the same weights.  The manifest is tracked as [`kindi_pack.json`](kindi_pack.json).

## Short-context decode

`python -m kindi intel-run --resident --pack PACK --prompt "The capital of France is" --tokens 8
--ctx 2048 --device-name Arc --json`, three separate processes per pack.

| Pack | Run 1 | Run 2 | Run 3 | Median | Tokens |
|---|---:|---:|---:|---:|---|
| 5-trit | 19.46 | 20.10 | 20.20 | **20.10** | `[11751, 13, 248046]` |
| 4-trit | 17.61 | 17.56 | 17.53 | **17.56** | same |

The 5-trit pack is 2.54 tok/s higher (+14.5%).  Its TTFT is 0.303-0.307 s (median 0.306 s).
The recorded 5-trit value from 2026-12-09 is 20.08 tok/s, so the rebuilt pack and the current
engine reproduce it.

## 4,096-id prefill

[`probe-4k.py`](probe-4k.py), resident, ctx 8,192: 4,095 ids with `head=False` are timed as the
prefill, then the 4,096th id gets a headed step and the output head.

| Pack | Prefill (4,095 steps) | Fast bucket (0-2,047) | Slow bucket (2,048+) | Headed step | Id |
|---|---:|---:|---:|---:|---:|
| 4-trit | 317.22 s | 65.75 ms | 88.93 ms | 100.25 ms | 128 |
| **5-trit** | **291.28 s** | **59.49 ms** | **82.94 ms** | **93.53 ms** | 128 |
| Change | **8.2% shorter** | 9.5% lower | 6.7% lower | 6.7% lower | same |

The head costs 3.85-3.90 ms after the headed step.  The 291.28 s covers the 4,095 prefill
steps, not the headed 4,096th step.

## What this shows and does not show

- **Shows:** the current converter can rebuild the 5-trit 27B pack from the pinned source; the
  current engine runs it on the A770 at 20.10 tok/s and 291.28 s for 4,096 ids, with the same
  ids as the 4-trit pack at the same engine commit; the 5-trit layout saves 18.75% of the code
  bytes.
- **Does not show:** a server or long-reply rate, a 2,100-token A/B, a 5-trit **quality** claim
  (both packs re-encode the same source weights), an 8K run, or a second GPU/host.  One prompt,
  one context per row.

## Raw evidence

- [`kindi_pack.json`](kindi_pack.json): the rebuilt pack's manifest.
- [`convert.txt`](convert.txt): the rebuild log, `pack written ... (5983 MB) in 316s`.
- [`intel-support.txt`](intel-support.txt): the pack's fit and geometry.
- [`5trit-short-r1.json`](5trit-short-r1.json), [`r2`](5trit-short-r2.json),
  [`r3`](5trit-short-r3.json): the three 5-trit decodes.
- [`4trit-control-r1.json`](4trit-control-r1.json), [`r2`](4trit-control-r2.json),
  [`r3`](4trit-control-r3.json): the same-tree 4-trit decodes.
- [`5trit-4k.json`](5trit-4k.json), [`5trit-4k.txt`](5trit-4k.txt): the 5-trit prefill probe.
- [`4trit-4k.json`](4trit-4k.json), [`4trit-4k.txt`](4trit-4k.txt): the same-tree 4-trit probe.
- [`probe-4k.py`](probe-4k.py): the tracked probe that produced both 4K rows.
