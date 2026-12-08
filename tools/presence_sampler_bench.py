# SPDX-License-Identifier: AGPL-3.0-only
"""Host sampler A/B: full-vocabulary presence path versus the candidate band.

This measures the sampler stage only, not a model or server token rate.  It builds a synthetic
row with the top-k logits separated from a cold tail, marks a deterministic seen set, and times the
old path (``_logits`` + ``apply_presence`` + the final band) against the presence candidate path on
the same row.  The final candidate sets are compared before timing, so a speedup from dropping a
token the old path would keep cannot pass.

    python tools/presence_sampler_bench.py
    python tools/presence_sampler_bench.py --n 248320 --top-k 20 --presence 1.5 --runs 50
"""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kindi.sampling import BAND_T, Sampler, apply_presence  # noqa: E402


class _Engine(object):
    """The host-logit shape the CPU and Arc sampler paths expose."""

    def __init__(self, z):
        self.ylog = np.asarray(z, dtype=np.float32)
        self.ylog_n = self.ylog.size
        self.ylog_map = None


def _row(n, top_k, seed):
    z = np.full(n, -50.0, dtype=np.float32)
    z[:top_k] = 100.0 + np.arange(top_k, dtype=np.float32)
    seen = np.zeros(n, dtype=bool)
    seen[np.random.default_rng(seed).choice(n, size=max(1, n // 20), replace=False)] = True
    return z, seen


def _banded(cand, z, temperature):
    band = z >= z.max() - BAND_T * temperature
    return cand[band], z[band]


def _full(sampler, temperature, pp, seen):
    cand, z = sampler._logits()
    return _banded(cand, apply_presence(cand, z, pp, seen), temperature)


def _band(sampler, temperature, top_k, pp, seen):
    cand, z = sampler._presence_candidates(temperature, top_k, pp)
    return _banded(cand, apply_presence(cand, z, pp, seen), temperature)


def _median_ms(fn, runs):
    for _ in range(10):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=248320)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--presence", type=float, default=1.5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    z, seen = _row(a.n, a.top_k, a.seed)
    sampler = Sampler(_Engine(z))
    full_ids, _ = _full(sampler, a.temperature, a.presence, seen)
    band_ids, _ = _band(sampler, a.temperature, a.top_k, a.presence, seen)
    if not np.array_equal(np.sort(full_ids), np.sort(band_ids)):
        raise SystemExit("candidate sets differ")
    full_ms = _median_ms(lambda: _full(sampler, a.temperature, a.presence, seen), a.runs)
    band_ms = _median_ms(lambda: _band(sampler, a.temperature, a.top_k, a.presence, seen), a.runs)
    result = {"n": a.n, "top_k": a.top_k, "presence": a.presence,
              "temperature": a.temperature, "runs": a.runs, "seed": a.seed,
              "candidates": int(len(full_ids)), "full_ms": full_ms, "band_ms": band_ms,
              "ratio": full_ms / band_ms}
    print(json.dumps(result, sort_keys=True))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, sort_keys=True)
            f.write("\n")


if __name__ == "__main__":
    main()
