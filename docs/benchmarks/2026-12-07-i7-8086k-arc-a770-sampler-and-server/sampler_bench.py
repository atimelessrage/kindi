"""Reproduce the sampler component rate recorded in sampler-throughput.json.

Run from the repository root: python docs/benchmarks/2026-12-07-i7-8086k-arc-a770-sampler-and-server/sampler_bench.py
The only printed quantities are tokens per second; this is not an end-to-end model rating.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
from kindi.sampling import Sampler

N = 248320
RAW = (np.random.default_rng(7).standard_normal(N) * 4).astype(np.float32)


class Engine:
    ylog = RAW
    ylog_n = N
    ylog_map = None


class Rng:
    def choice(self, idx, p=None):
        return int(idx[0])


def old_path(sampler, ids):
    z = np.asarray(RAW).astype(np.float64)
    return Sampler._pick(ids, z, 0.7, 0.8, 20, Rng())


def new_path(sampler, ids):
    return sampler(0, 0.7, 0.8, 20, Rng())


def rate(fn, sampler, ids, repeats=200):
    for _ in range(5):
        fn(sampler, ids)
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn(sampler, ids)
    return repeats / (time.perf_counter() - t0)


def main():
    sampler = Sampler(Engine())
    ids = np.arange(N, dtype=np.int64)
    old = rate(old_path, sampler, ids)
    new = rate(new_path, sampler, ids)
    print(json.dumps({"logits": N, "top_k": 20, "pre_change_tokens_per_s": round(old),
                      "post_change_tokens_per_s": round(new), "speedup": round(new / old, 2)}))


if __name__ == "__main__":
    main()
