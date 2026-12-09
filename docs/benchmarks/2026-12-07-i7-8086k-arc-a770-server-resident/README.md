# Arc A770 27B server: resident layer loop + host K/V mirror, 5.59 -> 15.68 tok/s (2026-12-07)

This page records the server-path follow-up to the 2026-12-07 review. The server used to refuse the
resident and device-attention modes because it kept attention on the host; it now runs the resident
layer loop by default and keeps a **host K/V mirror** for saved openings, turns, checkpoints and
branches. The A/B arms below differ only in `KINDI_INTEL_SERVER_RESIDENT`; both use the same pack,
context, prompt, request body and server code.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 16 GiB, driver 32.0.101.9175, OpenCL C 1.2 |
| pack | `bonsai25-27b`, 4-trit dense 2.5 27B, ctx 2048 |
| request | `The capital of France is`, 16 completion tokens, temperature 0.7, top_p 0.8, top_k 20 |
| host arm | `KINDI_INTEL_SERVER_RESIDENT=0`, old host-attention path |
| resident arm | `KINDI_INTEL_SERVER_RESIDENT=1` (default), resident layers + device attention + mirror |

## Result

`timing` is the server's own report; three requests per arm, the first has an empty prompt cache and
the next two reuse 10 prompt tokens.

| arm | run | decode tok/s | TTFT s | prompt new tokens |
|---|---:|---:|---:|---:|
| host | 0 cold | 5.59 | 3.606 | 17 |
| host | 1 warm | 5.27 | 1.512 | 7 |
| host | 2 warm | 5.55 | 1.528 | 7 |
| **resident** | **0 cold** | **15.68** | **1.737** | 17 |
| **resident** | **1 warm** | **15.69** | **0.862** | 7 |
| **resident** | **2 warm** | **15.14** | 0.925 | 7 |

The cold arms compare directly: decode **5.59 -> 15.68 tok/s (2.81x)** and TTFT
**3.606 -> 1.737 s (2.08x shorter)**. The first warm runs compare at **5.27 -> 15.69 tok/s** with
TTFT **1.512 -> 0.862 s (1.75x shorter)**. The resident arm is 2.8x the old server decode on this
short request, not the 2.9x the earlier resident probe suggested against a different prompt.

The engine-only decode from the same tree, with a 4-token prompt and 15 generated steps at ctx 2048,
is **61.646 ms/token median (16.22 tok/s)**, with the same token ids as the CPU engine in the
teacher-forced check. That is the server's upper bound before cache/sampler work; the server measured
15.68 tok/s including the HTTP request and sampler on the 8-token reply.

## What changed

| change | effect |
|---|---|
| `ArcEngine` now builds the resident step by default (`KINDI_INTEL_SERVER_RESIDENT=1`) | the layer loop, residual stream and attention stay on the card instead of returning through the host every layer |
| `ArcStep.read_kv_mirror(n)` reads each attention layer's `[0:n)` f16 prefix at its layer offset into `Kc`/`Vc` | the host cache sees valid K/V only when it asks, not per token |
| `ArcStep.write_kv_mirror(n)` uploads only the restored prefix, per layer, with blocking raw writes | a restored opening/turn can resume on device attention without a whole-cache temporary |
| `ArcEngine` keeps `_kv_dirty`/`_kv_high` and syncs lazily in `Kc`/`Vc` | no per-token K/V drain; saves pay once |
| `begin_restore` captures the device K/V before the cache replaces the host state | a branch restore no longer uploads stale host rows and loses its prefix |
| `cache.Runner._unpark` calls `state_restored` after copying the parked rows | a parked conversation resumed on the resident path uploads its own K/V instead of keeping the next conversation's device cache |
| `_unpark` rebuilds the parked K/V before releasing its blocks and commits the parked entry only after the upload succeeds | a multi-block resume no longer raises `KeyError`, and a failed upload leaves the conversation retryable |
| the server gate accepts resident/device-attention steps only when they expose both mirror methods | an old fake/probe step cannot silently drop saved state |

There is no new K/V layout, quantized cache or kernel. The device cache is the same f16 buffer the
resident probe already used. The mirror transfers only the needed prefix, with one read or write
per attention layer; the first 2026-12-07 implementation read and wrote the whole cache, and the
2026-12-09 change removed that full-cache read/temporary (pinned by fake-device offset tests and
the 2B A770 token-exact/saved-opening/branch/park gate).
Decode itself reads no K/V.

## Correctness

- `tests/test_intel_engine.py`: **28 passed**. The fake mirror step proves no per-token read, one
  lazy read for `Kc`/`Vc`, a write on `state_restored`, and a read before `begin_restore`; the env
  switch is pinned on/off, and a non-resident device-attention step is refused.
- `tests/test_intel_server.py` on the 27B pack at ctx 512: the teacher-forced token exactness and
  saved-opening test passed in **79.95 s**, the branch/checkpoint restore passed in **72.73 s**, and
  the parked-conversation resume passed in **74.42 s**, and the real HTTP stream/metrics test passed
  in **13.01 s**, all on the resident default. The branch and parked tests compare **full logits**
  against a fresh CPU read, not just the next greedy token.
- The first cold host and resident server requests returned the same content hash
  (`359ff433...`) for `The capital of France is **Paris**.`; the branch test is the stronger
  token-level check (a four-token prefix, a checkpoint restore and a CPU oracle).
- The full `tests/test_intel_server.py` file in one process is not reported as a pass: with the 27B
  CPU oracle and four engine boots it hit a pytest `MemoryError` on the 32 GiB host, so each of its
  four tests was run separately. That is a host-memory limit of the test harness, not a decode
  failure.

## Commands

```text
KINDI_ARC_PACK=<PACK> KINDI_DEVICE=intel KINDI_INTEL_SERVER_RESIDENT=0 python -m <A/B harness>
KINDI_ARC_PACK=<PACK> KINDI_DEVICE=intel KINDI_INTEL_SERVER_RESIDENT=1 python -m <A/B harness>
KINDI_ARC_PACK=<PACK> KINDI_ARC_CTX=512 python -m pytest -q tests/test_intel_server.py -k token_exact --basetemp=T:/kindi-pytest-token
KINDI_ARC_PACK=<PACK> KINDI_ARC_CTX=512 python -m pytest -q tests/test_intel_server.py -k branch --basetemp=T:/kindi-pytest-branch
KINDI_ARC_PACK=<PACK> KINDI_ARC_CTX=512 python -m pytest -q tests/test_intel_server.py -k park_resume --basetemp=T:/kindi-pytest-park
KINDI_ARC_PACK=<PACK> KINDI_ARC_CTX=512 python -m pytest -q tests/test_intel_server.py -k http --basetemp=T:/kindi-pytest-http
```

The A/B harness is a `fastapi.testclient.TestClient` over `server.create_app` with the request body in
`server-ab-host.json` / `server-ab-resident.json`; those files hold the per-run `timing`, usage,
content and content hash. `engine-decode.json` holds the direct engine steps.

On this host the C: temp drive filled during the test runs, so the hardware commands use a `T:`
`--basetemp`; that is an environment detail, not a product requirement. The cache also has a CPU
test for a parked conversation longer than one block (`tests/test_cache_decisions.py`), because the
hardware prompt below is only four tokens.

## What is not claimed

- One A770, one Windows host, one 4-trit pack, ctx 2048, one short prompt; no long-context decode,
  multi-user load or second card.
- The 30 tok/s usable floor and the 150 tok/s target remain unmet. This pass moves the server from
  5.59 to 15.68 tok/s, not to either target.
- No 5-trit server measurement: the measured 5-trit pack was not converted/present on this host in
  this pass, and `kindi/intel_gate.py` still accepts only the measured 4-trit server packs.
- `Turns.load` is not separately exercised on hardware; it uses the same `_restore_begin`/
  `_state_restored` path as the tested saved opening. The 24K-prefix mirror cost is documented
  but not measured here.
- No support claim and no change to the installer/Linux path.
