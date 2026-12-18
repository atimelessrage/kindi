# Arc A770 server: 4B and 9B gate, 2K decode and TTFT (2026-12-11)

The Arc server gate used to accept only the Bonsai 2 2B and the Bonsai 2.5 27B.
This run adds the **4-trit Bonsai 2 4B** and **9B** packs to
`kindi/intel_gate.py`, runs the complete hardware server file on each, and
measures the server at 2K (decode and TTFT, three runs).

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 16 GiB, driver 32.0.101.9175, OpenCL C 1.2 |
| 4B pack | `~/.kindi/packs/bonsai-4b`, 4-trit, width 2560, 32 layers, source SHA `56711263...94d60` |
| 9B pack | `~/.kindi/packs/bonsai-9b`, 4-trit, width 4096, 32 layers, source SHA `3561df7a...b4e8b` |
| context | 2048 for the gate (the HTTP fixture uses 1024); 4096 for the 2K decode/TTFT run |
| split-K | 0 for the gate (it predates the auto default); `auto` gave K=2 for the 2K decode/TTFT run (now K=4) |

## Result

`tests/test_intel_server.py` runs the token-axis prefill against the CPU oracle,
the teacher-forced token/saved-opening check, the feed-batch checkpoint, the
branch/checkpoint restore, the parked-conversation resume and the real HTTP
stream/metrics check.

| pack | result | wall |
|---|---|---:|
| Bonsai 2 4B | **6 passed, 1 skipped** | **114.97 s** |
| Bonsai 2 9B | **6 passed, 1 skipped** | **208.23 s** |

The skipped test is `test_the_arc_5_trit_token_axis_prefill_is_token_exact`, which
skips on any 4-trit pack, including these two. The run logs
(`4b-server-tests.log`, `9b-server-tests.log`) were local and are not tracked;
the benchmark JSON and the rerun commands are in this directory.

The gate run is a **capability** result: it proves the server/cache contract
works on these packs. The decode/TTFT block below is a separate measurement.

## Server decode and TTFT at 2K (added 2026-12-11)

`tools/arc_server_ab.py` on the real app through loopback uvicorn, one process
per pack, three requests. Fixed 2,295-token prompt, 32 greedy tokens, ctx 4,096,
split-K `auto` (K=2 when this block ran; the rule is now K=4). Run 1 is cold;
runs 2-3 hit the prompt cache, which is on by default.

| pack | run | TTFT s | decode tok/s | wall s |
|---|---:|---:|---:|---:|
| Bonsai 2 4B | 1 | 34.419 | 52.22 | 35.282 |
| Bonsai 2 4B | 2 | 0.302 | 51.65 | 1.014 |
| Bonsai 2 4B | 3 | 0.312 | 52.20 | 0.935 |
| Bonsai 2 9B | 1 | 53.210 | 36.37 | 54.196 |
| Bonsai 2 9B | 2 | 0.397 | 36.28 | 1.371 |
| Bonsai 2 9B | 3 | 0.370 | 36.39 | 1.259 |

Median decode over the three runs is **52.2 tok/s** (4B) and **36.37 tok/s**
(9B). Cold TTFT is **34.42 s** and **53.21 s**; the warm median is **0.307 s**
and **0.384 s**. All three replies have one content hash per pack
(`0bd8a3c0...`, `4d260ad3...`). These rows match the two-run matrix on the server
TTFT page (34.23 s / 52.6 and 53.24 s / 36.3) within run drift. After the K=4
sweep the same cells are **30.74 s / 63.7** (4B) and **49.27 s / 41.3** (9B) in
the
[`speed matrix`](../2026-12-11-i7-8086k-arc-a770-speed-matrix/README.md).

## What changed

`kindi/intel_gate.py` now carries the measured source SHA-256, exact model tag
and geometry for both packs:

| artifact | width / layers | source SHA-256 |
|---|---|---|
| Bonsai 2 4B | 2560 / 32 | `56711263ec9a9ffeaa74a3a0e58dece8127cf9268404746c721113ca76994d60` |
| Bonsai 2 9B | 4096 / 32 | `3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b` |

Both accept the 4-trit layouts (`trit_pack` absent, 0 or 4) and refuse another
source SHA, another geometry, another model tag and the 5-trit layout. The
catalog ids `bonsai-4b` and `bonsai-9b` are in `SERVER_PACK_IDS`, so `kindi
models`, `kindi plan` and `kindi intel-support` agree with the engine.

`tests/test_intel_server.py` now derives its `model_name` from the pack
directory instead of hard-coding `bonsai2-2b`, so the health/model line names
the pack that actually ran.

Focused checks: the engine gate selection **7 passed**; the full
`tests/test_intel_support.py` **26 passed** (the new 4B/9B gate and support path
tests included).

## 4K saved opening (added 2026-12-11)

The 2K gate saves a four-token opening, so it does not exercise a long K/V
restore. `check-opening-4k.py` feeds **4,095 tokens** of a fixed pseudo-random
prompt at ctx 8,192, saves that opening to disk, resets the engine, writes zeros
over three visible K/V rows of every attention layer (0, 2,048 and 4,094; 48
device rows), loads the opening, and requires the next two greedy ids and the
full logits to match the uninterrupted run. Split-K is on (K=2 for the 16 heads then; K=4 now)
in both runs.

The scribble closes a false pass: `reset()` leaves the device K/V in place, so
without it a no-op `write_kv_mirror` still passed on the first branch's rows.
After the load the script also reads row 0 of the device K cache back and
compares it with the host row byte for byte (1,024 f16 values for both packs).

| pack | feed 4,095 s | save s | restore s | first step s | ids | device row | max abs dlogit | split calls |
|---|---:|---:|---:|---:|---|---|---:|---:|
| Bonsai 2 4B | 70.19 | 0.83 | 0.30 | 0.025 | 198, 248069 | match | **0.0** | 32,784 |
| Bonsai 2 9B | 103.86 | 0.82 | 0.31 | 0.034 | 248046, 198 | match | **0.0** | 32,784 |

Both runs exit 0 (`4b-4k-opening.log`, `9b-4k-opening.log`). This is a
state-restore check at 4K, not a CPU oracle there; the 2K file remains the
token-exact CPU gate.

## `kindi verify` at 40 tokens (added 2026-12-11)

`KINDI_DEVICE=intel python -m kindi --pack <pack> verify` against the bundled
llama.cpp references (`kindi/reference-4b.json`, `kindi/reference-9b.json`).
Each file has four short prompts and one 3,014-token prompt with 32 expected
tokens. The 9B reference holds 13 expected tokens for its third prompt, so that
row passes at 13/13. Both runs used ctx 3,072, f16 K/V and device attention.

| pack | prompt 1 | prompt 2 | prompt 3 | prompt 4 | 3,014-token row | average | exit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bonsai 2 4B | 40/40 | 40/40 | 40/40 | 40/40 | 32/32 | 64.6 tok/s | 0 |
| Bonsai 2 9B | 40/40 | 40/40 | 13/13 | 40/40 | 32/32 | 42.1 tok/s | 0 |

Both end `ALL PASS: token-exact with llama.cpp (speculation off)`. Logs
`4b-verify-40.log` and `9b-verify-40.log`. The average covers prompt and
generated tokens over the run and is not a speed claim.

## Commands

```text
KINDI_ARC_PACK=~/.kindi/packs/bonsai-4b KINDI_ARC_CTX=2048 KINDI_INTEL_ATTN_SPLIT=0 \
  KINDI_ARC_EXPECT_TRIT_PACK=4 python -m pytest -q tests/test_intel_server.py \
  --basetemp=T:/kindi-pytest-4b

KINDI_ARC_PACK=~/.kindi/packs/bonsai-9b KINDI_ARC_CTX=2048 KINDI_INTEL_ATTN_SPLIT=0 \
  KINDI_ARC_EXPECT_TRIT_PACK=4 python -m pytest -q tests/test_intel_server.py \
  --basetemp=T:/kindi-pytest-9b

KINDI_ARC_PACK=~/.kindi/packs/bonsai-4b python \
  docs/benchmarks/2026-12-11-i7-8086k-arc-a770-4b-9b-server/check-opening-4k.py
KINDI_ARC_PACK=~/.kindi/packs/bonsai-9b python \
  docs/benchmarks/2026-12-11-i7-8086k-arc-a770-4b-9b-server/check-opening-4k.py
```

On Windows the paths are
`~/.kindi/packs/bonsai-4b` and `.../bonsai-9b`. The `T:` basetemp
keeps the pytest state off the full `C:` temp drive.

## Limits

- One A770, one Windows host; ctx 2,048 for the server gate, 4,096 for the 2K
  server run, 3,072 for `kindi verify`, 8,192 for the 4K opening check. No
  concurrent load.
- Both verify logs say `pack files: no record`: the token check stands, but the
  packed files were not re-hashed against a manifest.
- Decode and TTFT are measured at 2,295 tokens only, in one process per pack;
  this is not a repeated-process, 4K or concurrent-load claim. No 4K/8K prefill
  speed claim: the 4K opening check records its own feed time only. The verify
  average is not a speed claim.
- The full M3/M5 verify matrix, the installer, Linux `libksycl.so` path, support
  claim and M8 remain open.
