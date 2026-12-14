#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Paired decode sweep for the Arc resident step (GEMV parts, split-K, profile).

One process builds the pack once, so model load is paid once and every arm runs on
the same device queue.  Arms are interleaved round by round, so host drift hits every
arm the same number of times; the reported number is the median of all timed steps.

`--profile` drains a profiled warm step, resets the counters, then profiles the timed
steps, so the per-kernel totals describe decode, not prefill.

This is a measurement tool for a speed experiment.  It does not change the engine and
makes no support claim.
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kindi import intel_step  # noqa: E402

FILL = (128, 2562, 2027, 31823, 11, 13, 369, 6511)


def fill_ids(n):
    return [FILL[i % len(FILL)] for i in range(n)]


def reset_caches(step):
    """Drop the per-name kernel/group caches so a new parts value rebuilds."""
    step.__dict__.pop("_gemv_kernels", None)
    step.__dict__.pop("_gemv_groups", None)


def run_steps(step, tok, pos, n):
    times = []
    toks = []
    for _ in range(n):
        t0 = time.perf_counter()
        out = step.step(tok, pos)
        times.append((time.perf_counter() - t0) * 1e3)
        toks.append(int(out[0]) if isinstance(out, tuple) else int(out))
        pos += 1
    return times, toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--fill", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--arms", default="")
    ap.add_argument("--split", default="")
    ap.add_argument("--splits", default="")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    if args.profile:
        # Queue mode keeps every event and totals it later, without serialising the queue.
        os.environ["KINDI_INTEL_PROFILE"] = "queue"
    if args.split:
        os.environ["KINDI_INTEL_ATTN_SPLIT"] = args.split
    os.environ.setdefault("KINDI_INTEL_RESIDENT", "1")
    os.environ.setdefault("KINDI_INTEL_ATTN_SPLIT", "auto")

    t0 = time.time()
    step = intel_step.ArcStep(args.pack, ctx=args.ctx, device_name="Arc")
    load_s = time.time() - t0
    ids = fill_ids(max(args.fill, 1))
    t1 = time.time()
    for i, tok in enumerate(ids):
        step.step(tok, i)
    prefill_s = time.time() - t1
    pos = len(ids)

    # Warm drain before any timing (builds every kernel and every group variant).
    step.step(ids[0], pos)
    pos += 1
    t2 = time.time()
    if args.profile:
        step.profile_finish()
        step.profile_finish()  # second drain after the caches settle
        step.report["profile"] = {}
    profile_warm_s = time.time() - t2

    parts_arms = [int(a) for a in args.arms.split(",") if a.strip()] or [int(
        os.environ.get("KINDI_INTEL_PARTS") or 28)]
    split_arms = [int(s) for s in args.splits.split(",") if s.strip()] or [None]
    arms = [(p, s) for p in parts_arms for s in split_arms]
    per_arm = {a: [] for a in arms}
    toks_arm = {a: [] for a in arms}
    for _ in range(args.rounds):
        for a in arms:
            parts, split = a
            os.environ["KINDI_INTEL_PARTS"] = str(parts)
            reset_caches(step)
            if split is not None:
                step.attn_split = split
            step.step(ids[0], pos)          # rebuild the arm's kernels, untimed
            pos += 1
            times, toks = run_steps(step, ids[0], pos, args.steps)
            per_arm[a].extend(times)
            toks_arm[a].append(toks)
            pos += args.steps

    report = {"pack": os.path.basename(str(args.pack).rstrip("/\\")), "ctx": args.ctx,
              "fill": len(ids), "steps_per_block": args.steps, "rounds": args.rounds,
              "load_s": round(load_s, 2), "prefill_s": round(prefill_s, 3),
              "profile_warm_s": round(profile_warm_s, 2),
              "arms": {}}
    for a in arms:
        v = per_arm[a]
        label = "parts=%d" % a[0] + ("" if a[1] is None else " split=%d" % a[1])
        report["arms"][label] = {"median_ms": round(statistics.median(v), 3),
                                  "tokens": toks_arm[a][0],
                                  "mean_ms": round(statistics.fmean(v), 3),
                                  "min_ms": round(min(v), 3), "n": len(v),
                                  "tok_s": round(1000.0 / statistics.median(v), 2)}
    if args.profile:
        step.profile_finish()
        prof = step.report.get("profile") or {}
        total = sum(e["ms"] for e in prof.values()) or 1.0
        rows = []
        for key, e in sorted(prof.items(), key=lambda kv: -kv[1]["ms"]):
            rows.append({"op": key, "ms": round(e["ms"], 2), "calls": e["calls"],
                         "pct": round(100.0 * e["ms"] / total, 1)})
        # The queue holds the untimed kernel-rebuild step as well as the timed ones, so
        # the divisor is steps + 1 (the call counts in each row confirm it).
        report["profile"] = {"per_step_ms": round(total / max(1, args.steps + 1), 2),
                             "steps_profiled": args.steps + 1, "rows": rows}
    report["attn_split"] = step.report.get("attn_split")
    report["enqueues"] = step.report.get("enqueues")
    print(json.dumps(report, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
