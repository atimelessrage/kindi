#!/usr/bin/env python3
"""Bounded 27B auto check: K must resolve to 0 and no split kernel may run.

Run on an idle card. The 512-token case is the size that once produced no report;
the 64-token case uses the engine default (no env var), the way a server starts.
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

PACK = os.environ.get("KINDI_27B_PACK",
                      str(Path(os.environ.get("KINDI_PACKS", Path.home() / ".kindi" / "packs"))
                          / "bonsai-2.5-27b"))
SEED = [128, 2562, 2027, 31823]


def run(label, toks, env):
    os.environ.pop("KINDI_INTEL_ATTN_SPLIT", None)
    os.environ.update(env)
    os.environ["KINDI_DEVICE"] = "intel"
    from kindi import intel_engine

    started = time.perf_counter()
    eng = intel_engine.ArcEngine(PACK, ctx=2048, log=lambda *a, **k: None)
    load_s = time.perf_counter() - started
    step = eng.step_impl
    prefix = (SEED * (toks // len(SEED) + 1))[:toks]
    t0 = time.perf_counter()
    for pos, tok in enumerate(prefix):
        eng.feed(tok, pos)
    prefill_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = eng.step(prefix[-1], len(prefix) - 1)
    first_s = time.perf_counter() - t0
    print("%s: load %.2f s, toks %d, prefill %.2f s, first step %.3f s, id %d"
          % (label, load_s, toks, prefill_s, first_s, out))
    calls = int(step.report.get("attn_split_calls", 0))
    ok = step.attn_split == 0 and calls == 0 and out == 128
    print("   attn_split %d, auto %s, calls %d, NH %d, checks %s"
          % (step.attn_split, step.report.get("attn_split_auto"),
             calls, step.NH, "ok" if ok else "FAIL"))
    eng.close()
    return ok


if __name__ == "__main__":
    # K must be 0, no split kernel may launch, and the recorded id must hold.
    results = [run("27b auto 512", 512, {"KINDI_INTEL_ATTN_SPLIT": "auto"}),
               run("27b engine default 64", 64, {})]
    sys.exit(0 if all(results) else 1)
