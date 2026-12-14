# Qwen4 fallback and Intel server checks on the A770

**Result (2026-12-11):** both hardware checks pass. The real Qwen4 35B model
survived two injected device allocation failures, halved the hot set once, then
disabled it and streamed. The real Intel server tests passed **6**, skipped **1**
on the 4-trit 2B pack. The saved-opening cache test passed **1** by itself too.

## Qwen4 allocation failure

The real model is `T:/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf`
(21.58 GB, 40 layers). The prompt is still the 5-id
`The capital of France is` (`[760, 6511, 314, 9338, 369]`). The hot set starts at
1.0 GiB.

The failure is **injected**, not a real card exhaustion. `Q4KMatVec.add` raises
`clCreateBuffer gate returned 0xfffffffc` on the first two calls. That is the same
text the fallback matches. The log shows:

```text
Qwen4 Arc experts: Intel(R) Arc(TM) A770 Graphics, hot set 1.0 GiB
Qwen4 Arc experts: device allocation failed; hot set 1.0 -> 0.5 GiB, retrying
Qwen4 Arc experts: allocation failed again; hot set disabled, streaming experts
```

The answer still matches the reference: tokens `[11751, 13]`, text `" Paris."`.
After the turn, `oom_fallbacks` is **2**, the hot set is **0 experts / 0 bytes**,
and the remaining experts stream. The run had 3,972 uploads and 1,326 misses.
Load was 6.441 s, prompt 22.288 s, and decode 2.127 s.

This checks the Arc fallback branches with the real model on the real A770. It
does **not** prove a full-card OOM: the 5-id prompt and its LRU cap never allocate
enough to exhaust 16 GB. A real OOM run needs a larger prompt or a real squeeze;
the fault injection is the deterministic stand-in.

## Intel server and opening cache

The full file with the 4-trit 2B pack at ctx 2048 and no split-K:

```text
6 passed, 1 skipped in 32.23s
```

The skip is the 5-trit case, which needs a 5-trit pack. The saved-opening test
alone:

```text
1 passed in 9.30s
```

The `/health` route used to call `K.cp.cuda.runtime.memGetInfo()` on the non-CPU
path without checking for a CUDA driver. This CUDA-less Arc host raised
`cudaErrorInsufficientDriver`, so the route failed even though the opening cache
worked. `kindi/server.py` now guards that telemetry call. The opening test passed
in the full run and by itself.

## Hardware

- Intel Arc A770 16 GB, driver 32.0.101.9175, OpenCL C 1.2.
- Intel Core i7-8086K, 32 GB RAM, Windows 10 19045, Python 3.13.6.
- Intel pack: `C:/Users/ICH/.kindi/packs/bonsai-2b` (4-trit).
- `KINDI_ARC_CTX=2048`, `KINDI_INTEL_ATTN_SPLIT=0`.

## Commands

```bash
KINDI_ARC_PACK="C:/Users/ICH/.kindi/packs/bonsai-2b" KINDI_ARC_CTX=2048 \
  KINDI_INTEL_ATTN_SPLIT=0 python -m pytest -q tests/test_intel_server.py

KINDI_ARC_PACK="C:/Users/ICH/.kindi/packs/bonsai-2b" KINDI_ARC_CTX=2048 \
  KINDI_INTEL_ATTN_SPLIT=0 python -m pytest -q \
  tests/test_intel_server.py::test_the_arc_server_path_is_token_exact_and_resumes_a_saved_opening

python docs/benchmarks/2026-12-11-i7-8086k-arc-a770-qwen4-fallback-server/qwen4-fallback.py
```

`run.sh` runs all three and writes the logs in this folder. The Qwen4 harness
replaces `Q4KMatVec.add` for the first two calls and restores it after the turn.

## Files

- `qwen4-fallback.py`: live fault-injection runner, exits 0 only when tokens,
  `oom_fallbacks`, and the empty hot set match.
- `qwen4-fallback.json`: Qwen4 result (`ok: true`).
- `qwen4-fallback.txt`: Qwen4 stderr, including both fallback lines.
- `intel-server.txt`: full Intel server run (6 passed, 1 skipped).
- `intel-opening.txt`: opening test alone (1 passed).
- `run.sh`: reproduces all three.

## Limits

- The Qwen4 failure is injected; no real 16 GB exhaustion. The 5-id run caps the
  hot set at 1.0 GiB.
- One Qwen4 run with deterministic tokens; no token-speed claim.
- Intel test uses the 4-trit 2B pack; the 5-trit case is skipped and no 27B model
  was run.
- The page and the `/health` guard are uncommitted.
