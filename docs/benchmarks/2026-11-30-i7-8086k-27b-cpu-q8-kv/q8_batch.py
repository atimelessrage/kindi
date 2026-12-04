#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Time one 8-row q8_0 batch against the same rows decoded one at a time.

The invariant this measures (the synthetic batch and single-token decode return equal tokens on a
q8_0 K/V cache) is pinned without a model by `tests/test_cpu_kv.py`; this script adds only the
model-scale timing.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from kindi import cpu, tokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=os.path.expanduser("~/.kindi/packs/bonsai-2.5-27b"))
    ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--rows", type=int, default=8)
    args = ap.parse_args()
    eng = cpu.Engine(args.pack, ctx=args.ctx, threads=args.threads, log=None, kv="q8_0")
    tok = tokenizer.Tok(eng.vocab, os.path.join(args.pack, "merges.txt"))
    ids = (tok.encode("The capital of France is") * 4)[:args.rows]
    eng.reset()
    t0 = time.perf_counter()
    batch = eng.step_batch(ids, 0)
    batch_s = time.perf_counter() - t0
    eng.reset()
    t0 = time.perf_counter()
    single = [eng.step(t, i) for i, t in enumerate(ids)]
    single_s = time.perf_counter() - t0
    print("# pack=%s ctx=%d threads=%d kv=q8_0 rows=%d"
          % (os.path.basename(args.pack), args.ctx, args.threads, len(ids)))
    print("ids %d batch %.3fs single %.3fs speedup %.2fx tokens equal %s"
          % (len(ids), batch_s, single_s, single_s / batch_s, batch == single))
    eng.close()


if __name__ == "__main__":
    main()
