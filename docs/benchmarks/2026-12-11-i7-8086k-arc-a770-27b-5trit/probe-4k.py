#!/usr/bin/env python
"""Resident 4,096-token prefill probe for the A770 evidence pages.

Usage: python probe-4k.py PACK OUT.json [CTX]

Feeds 4,095 ids with head=False and times that stretch as the prefill, then
times one headed step (the 4,096th id) and the output head separately.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
from kindi import intel_step  # noqa: E402

PACK = sys.argv[1]
OUT = sys.argv[2]
CTX = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
SEED = [128, 2562, 2027, 31823]
TOKENS = 4096

ids = (SEED * (TOKENS // len(SEED) + 1))[:TOKENS]
r = intel_step.ArcStep(PACK, device_name="Arc", ctx=CTX, resident=True)
t0 = time.perf_counter()
fast, slow = [], []
for pos, tok in enumerate(ids[:-1]):
    t1 = time.perf_counter()
    r.step(int(tok), pos, head=False)
    dt = (time.perf_counter() - t1) * 1e3
    (fast if pos < 2048 else slow).append(dt)
prefill_s = time.perf_counter() - t0
t1 = time.perf_counter()
h = r.step(int(ids[-1]), len(ids) - 1, head=False)
last_ms = (time.perf_counter() - t1) * 1e3
t2 = time.perf_counter()
r._norm_fold(h, "output_norm.weight")
got = int(np.argmax(r._gemv(r.head)))
head_ms = (time.perf_counter() - t2) * 1e3
r.close()
res = {
    "measured": time.strftime("%Y-%m-%d"),
    "pack": PACK,
    "ctx": CTX,
    "prefix_len": len(ids),
    "prefill_steps": len(ids) - 1,
    "prefill_s": round(prefill_s, 3),
    "fast_bucket_ms": {"mean": round(sum(fast) / len(fast), 3),
                       "median": round(float(np.median(fast)), 3)},
    "slow_bucket_ms": {"mean": round(sum(slow) / len(slow), 3),
                       "median": round(float(np.median(slow)), 3)},
    "last_step_ms": round(last_ms, 3),
    "head_ms": round(head_ms, 3),
    "got_id": got,
    "enqueues": r.dev.enqueues,
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res))
