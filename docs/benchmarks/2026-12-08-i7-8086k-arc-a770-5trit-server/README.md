# Bonsai 2.5 27B 5-trit on the Arc A770 server path: 18.01 tok/s (2026-12-08)

The Arc server gate now admits the measured **5-trit Bonsai 2.5 27B** pack when it was
converted from the measured **base** GGUF. The previous gate accepted only the 4-trit
layout, so a pack that had already been measured on the card (`18.17` engine-only tok/s)
could not be served at all. This page records the gate widening, the end-to-end server
checks, and a same-host A/B against the 4-trit pack built from the same base source.

The measured 5-trit artifact is the base-source conversion
(`Ternary-Bonsai-2.5-27B`, `PTQ1_0`, width 5120, 64 layers,
source SHA-256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`).
It is not the `-mtp`-source pack: that source has a different SHA and was not the file
this 5-trit measurement used. A 5-trit 2B or a 5-trit `-mtp`-source 27B therefore stays
an `intel-step` probe.

## Result

| | 4-trit base | 5-trit base |
|---|---:|---:|
| decode, median of six requests | **16.08 tok/s** | **18.01 tok/s** |
| decode range | 16.04-16.11 | 17.88-18.10 |
| first request, cold TTFT | 1.775 s | **1.617 s** |
| warm requests, median TTFT | 0.891 s | **0.821 s** |
| completion | 8 tokens | 8 tokens |
| content | `The capital of France is **Paris**.` | same |

The 5-trit pack is **1.12x** the 4-trit pack's decode rate on this body, and its median
warm TTFT is **1.09x** shorter (0.891 / 0.821). Both arms generated the same eight-token content
and the same content SHA-256, so the comparison is not trading output for speed.
Token ids were not recorded; the equality is the returned text and its hash.

The benchmark used six measured requests per arm in one server process, `temperature: 0`,
`max_tokens: 16`, ctx 2048, on the default resident loop with the host f16 K/V mirror.
The first request is cold; the later five are warm and report `cached_tokens: 10`. The
server stopped each request at EOS after eight tokens; this is a short decode sample,
not a long-generation or prompt-read measurement.

## Loopback transport check (2026-12-09)

The 2026-12-08 A/B used `fastapi.testclient.TestClient`, which runs the ASGI app in the test
process and never opens a socket. The same two arms were re-run through a real `uvicorn` 0.54.0
server on `127.0.0.1`. The server used one reused `http.client` connection (a reconnect on close
is allowed), the same body and 20 requests per arm. Two batches per arm ran in opposite order
(TestClient then uvicorn, then uvicorn then TestClient) and are pooled below, so a slow first
batch or host drift cannot favor one transport. The host state differed from 2026-12-08, so the
TestClient controls are same-day runs.

| arm | transport | decode median | decode mean | decode p95 | warm TTFT median | warm TTFT mean | warm TTFT p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| 4-trit base | TestClient | 15.920 tok/s | 15.783 tok/s | 16.060 tok/s | 0.784 s | 0.794 s | 0.826 s |
| 4-trit base | uvicorn loopback | 15.580 tok/s | 15.199 tok/s | 15.960 tok/s | 0.793 s | 0.822 s | 0.951 s |
| 5-trit base | TestClient | 17.520 tok/s | 17.016 tok/s | 17.760 tok/s | 0.751 s | 0.778 s | 0.950 s |
| 5-trit base | uvicorn loopback | 17.545 tok/s | 17.239 tok/s | 17.940 tok/s | 0.737 s | 0.742 s | 0.768 s |

Loopback against TestClient: 4-trit decode **-2.14% median, -3.70% mean**, warm TTFT **+1.21%
median, +3.51% mean**; 5-trit decode **+0.14%, +1.31%**, warm TTFT **-1.86%, -4.67%**. The
4-trit decode deficit repeats in both batch orders (batch medians 15.855 against 15.390 and
16.000 against 15.720), so a socket has a small cost there. The 5-trit arm does not repeat it
(17.320 against 17.545 and 17.545 against 17.515) and is unchanged. The warm-TTFT p95 moves
+15% and -19%, but each tail is one slow run, so those p95 values are not a stable transport
effect. Cold TTFT was lower through uvicorn in both batches (4-trit 1.71/1.77 against
1.79/1.78 s; 5-trit 1.60/1.60 against 1.75/1.64 s), but it is one sample per batch.

The 5-trit/4-trit median decode ratio is **1.10** on TestClient and **1.13** on loopback; the
5-trit advantage stays, and the exact ratio depends on the 4-trit transport cost. All 160 runs
returned the same eight-token content and SHA-256. The central decode and TTFT changes are at
most a few percent, smaller than the observed per-run spread (10.37-17.99 tok/s across all arms).

These same-day controls differ from the 2026-12-08 table (15.920 against 16.075, 0.784 against
0.891, 17.520 against 18.005, 0.751 against 0.821) because the host state differed; the
transport check uses within-day pairs and does not replace the 2026-12-08 result. The 4-trit
control is the existing `bonsai-2.5-27b` pack (`trit_pack: null`, the 4-trit layout), not the
deleted `bonsai-2.5-27b-trit4` copy; the model and base-source SHA match the 2026-12-08 control.

The 5-trit pack was rebuilt from `~/.kindi/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` with
`kindi convert --trit-pack 5` (5,983 MB, 321 s); its manifest keeps `trit_pack: 5` and the measured
base-source SHA. Raw rows: `server-ab-testclient-4trit.json`, `server-ab-uvicorn-4trit.json`,
`server-ab-testclient-5trit.json`, `server-ab-uvicorn-5trit.json` (batch 1) and the same names with
`-run2` (batch 2); pooled summaries and deltas are in `server-ab-transport.json`.

## What changed

`kindi/intel_gate.py` had one global rule: only `trit_pack` `None`, `0` or `4` could be a
server pack. The gate now carries the accepted layouts per measured artifact. The 27B
artifact allows `None`, `0`, `4` and `5`; layout `5` additionally requires the exact
base-source SHA. The measured 4-trit `-mtp` source and the measured base source remain
accepted as before; the 2B artifact still accepts only the 4-trit layout, and a 5-trit
2B remains a probe. No kernel, pack or model output changed in this pass; the 5-trit
kernels and conversion were already measured on 2026-12-06/07.

`kindi intel-support` now reports the same pack as `Ternary-Bonsai-2.5-27B [server]`
(5.57 GiB of weights, 9.49 GiB headroom at ctx 2048) instead of a probe.

## Verification

```text
KINDI_ARC_PACK=$PACK KINDI_ARC_CTX=512 python -m pytest -q tests/test_intel_server.py \
  -k 'token_exact'
# 1 passed in 491.32 s

KINDI_ARC_PACK=$PACK KINDI_ARC_CTX=512 python -m pytest -q tests/test_intel_server.py \
  -k 'http'
# 1 passed in 14.31 s

KINDI_ARC_PACK=$PACK KINDI_ARC_CTX=512 python -m pytest -q tests/test_intel_server.py \
  -k 'branch'
# 1 passed in 509.35 s

KINDI_ARC_PACK=$PACK KINDI_ARC_EXPECT_TRIT_PACK=5 KINDI_ARC_CTX=2048 \
  python -m pytest -q tests/test_intel_server.py -k 'park_resume'
# 1 passed in 914.93 s

KINDI_ARC_PACK=$PACK KINDI_ARC_EXPECT_TRIT_PACK=5 KINDI_ARC_CTX=2048 \
  python -m pytest -q tests/test_intel_server.py::test_the_arc_server_park_resume_reuploads_the_parked_kv
# 1 passed, 1 warning in 587.03 s (2026-12-09 re-run; HEAD 0a895a3 + 3 refactors)

python -m pytest -q tests/test_property_intel_gate.py tests/test_intel_engine.py tests/test_intel_support.py
# 59 passed in 3.84 s

python tools/arc_server_ab.py --pack "$PACK" --out "$OUT" --runs 6
# six measured requests; first cold, later warm/cached

python tools/arc_server_ab.py --pack "$PACK" --out "$OUT" --runs 6 --transport uvicorn
# the same requests through a real loopback uvicorn server

python -m kindi intel-support $PACK --ctx 2048
# Ternary-Bonsai-2.5-27B [server]: ArcEngine serves the measured Bonsai 2.5 27B pack
# weights: 5.57 GiB (codes 5.08 + scales 0.39 + f32 0.10), codes chunked
# fit: yes, headroom 9.49 GiB
```

The token-exact test compares the next three tokens and full logits against a fresh
`cpu.Engine`, then resets and restores a saved opening and checks the next token and
logits again. The HTTP test boots the real app and checks that streamed content equals
the non-stream reply and that `/health` and `/metrics` report the request/token counters.
All four ran with the 5-trit pack; the full server file was not run in one process
because its four hardware tests together previously hit the 32 GiB harness `MemoryError`.
The branch/checkpoint test passed in 509.35 s. The parked-resume test passed in
914.93 s at ctx 2048 with `KINDI_ARC_EXPECT_TRIT_PACK=5`: after an unrelated
conversation parked the first one, resuming the branch restored at least the
three-token boundary, produced the same next token as a fresh CPU read, and matched
the full logits within 2e-3. A re-run of the same test on 2026-12-09, with the same
pack and an unchanged test-file SHA-256, passed again in **587.03 s**; the 914.93 s
figure stays as the first recorded run. The tested tree was `0a895a3` plus the
uncommitted Python-quality edits in `kindi/intel_layer.py`, `kindi/intel_step.py` and
`kindi/intel_ternary.py` (a profiling-guard condition, an import order, one class
annotation and `zip(strict=True)`; no kernel source, arithmetic or model bytes
changed), and the new record stores each file's SHA-256. The same assertion driven
against the 4-trit base pack in the 2026-12-08 run failed in 14.53 s with `pack layout
is 4, expected '5'`, so the layout proof is in the test rather than only in the command
path.

`tests/test_intel_engine.py` pins the gate matrix: the 27B accepts the base 5-trit pack,
refuses the `-mtp`-source 5-trit pack, and the 2B still refuses 5-trit.
`tests/test_property_intel_gate.py` checks the same predicate over generated model,
shape, format, SHA and layout combinations. `tests/test_intel_support.py` pins the
reported server/probe choice.

## What is not claimed

- One A770, one Windows host, one driver, one prompt; no Linux/oneAPI, second card,
  multi-user or installer measurement. This is not M8 or a `kindi verify` support claim.
- A short eight-token decode only. The 30 tok/s usable floor and 150 tok/s target remain
  unmet; this page does not claim a long-context or prompt-read rate.
- The parked-resume result is one short prompt at ctx 2048, not a long-context or
  multi-turn parked-conversation sweep. It closes the cache-path gate that the 5-trit
  server pass had left open; it does not add a speed claim.
- The 4-trit control is the base-source pack, not the older `-mtp`-source server arm.
  The two server rows are therefore a layout comparison on the same base source.
- A 5-trit 2B, a 5-trit `-mtp`-source 27B and same-shaped packs from other source
  quantizations remain probes until measured and gated individually.

## Raw evidence

- `server-ab.json` - both arms, all six runs, summaries, request body, host/device, the
  computed ratio, the hardware-check durations and the focused test count. The committed
  `tools/arc_server_ab.py` sends the same request body and writes the same per-run rows.
- `server-ab-testclient-4trit.json`, `server-ab-uvicorn-4trit.json`,
  `server-ab-testclient-5trit.json`, `server-ab-uvicorn-5trit.json` and the four `-run2.json`
  files - the 2026-12-09 transport check, one raw file per arm, transport and batch.
  `server-ab-transport.json` holds the pooled summaries and computed deltas for all four
  arm/transport combinations.
- `parked-resume-20261208.json` - the follow-up command, pack identity, context, assertions
  and **1 passed / 914.93 s** result.
- `parked-resume-20261209.json` - the 2026-12-09 re-run with the same pack and test
  (HEAD `0a895a3` plus three uncommitted refactors, each file SHA-256 recorded) and the
  same assertions: **1 passed / 587.03 s**. It records the 4-trit control as carried from
  the 2026-12-08 file, since the test file SHA-256 did not change.
