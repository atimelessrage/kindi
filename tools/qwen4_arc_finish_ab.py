#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Same-tree A/B for the Q5K-family GEMV completion wait.

The legacy arm calls ``clFinish`` immediately before the blocking read; the
current arm lets the blocking read be the only completion wait.  Both arms use
the same model, expert hot set, prompt and greedy ids, so the only difference is
the extra host synchronization.  This is the harness behind
``docs/benchmarks/2026-12-07-i7-8086k-arc-a770-qwen4-clfinish/``.
"""
import argparse
import json
import os
import statistics
import sys
import time


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Qwen4 GGUF first shard")
    parser.add_argument("--device", default="Arc")
    parser.add_argument("--ids", default="760,6511,314,9338,369")
    parser.add_argument("--n-new", type=int, default=8)
    parser.add_argument("--hot-gb", type=float, default=None,
                        help="expert hot-set budget in GiB (default: auto-sized from the device; "
                             "KINDI_QWEN4_HOT_GB overrides)")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=2, help="runs per arm")
    args = parser.parse_args(argv)
    # A zero-run arm emits no rows and a negative warm-up is not a warm-up;
    # refuse both before loading the model.  A one-token run is still useful for
    # prompt/TTFT timing, so it is allowed even though it has no decode median.
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.n_new < 1:
        parser.error("--n-new must be at least 1")
    return args


def _row_median(row):
    """Median of the raw token times; never trust the independently printed median."""
    times = row.get("token_s")
    if not times:
        raise ValueError("row has no token_s; a benchmark row needs timed decode intervals")
    return statistics.median(times)


def summarize(rows):
    """The stable warm medians and reduction from the harness's JSONL rows.

    The first legacy run is the post-warmup outlier the page calls out; the
    current arm is stable from its first run.  Keeping this function here means
    the tracked summary can be re-derived from ``ab.jsonl`` by a test instead of
    being a second hand-maintained measurement.  The summary is derived from
    ``token_s`` so a stale printed ``median`` field cannot change a claim.
    """
    legacy = [_row_median(row) for row in rows if row["legacy_finish"] and row["run"] != 0]
    current = [_row_median(row) for row in rows if not row["legacy_finish"]]
    if not legacy or not current:
        raise ValueError("need at least one stable row from each arm")
    legacy_s = round(statistics.median(legacy), 3)
    current_s = round(statistics.median(current), 3)
    return {
        "stable_legacy_s": legacy_s,
        "stable_current_s": current_s,
        "improvement_pct": round((legacy_s - current_s) / legacy_s * 100.0, 3),
    }


def main(argv=None):
    args = parse_args(argv)
    # qwen4exp_ref reads this at import time; set it before importing it.
    os.environ.setdefault("KINDI_ROWS_PREFETCH", "0")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    from kindi import intel_q5k as q5
    from kindi import qwen4exp_ref
    from kindi.qwen4exp_arc import ArcExperts

    ids = [int(part) for part in args.ids.split(",") if part.strip()]
    original_read = q5._read_back
    original_finish = q5._finish
    legacy = {"on": False}

    def read_with_finish(lib, queue, handle, elements, report, key, blocking=1):
        if legacy["on"]:
            original_finish(lib, queue, report, "clFinishAB")
        return original_read(lib, queue, handle, elements, report, key, blocking=blocking)

    q5._read_back = read_with_finish
    experts = None
    try:
        model = qwen4exp_ref.Model(args.model)
        experts = ArcExperts(model, device_name=args.device, hot_gb=args.hot_gb,
                             log=lambda *a: print(*a, file=sys.stderr))
        object.__setattr__(model, "cpu_experts", experts)
        if args.warmup:
            legacy["on"] = False
            model.generate(ids, args.warmup)
        for index in range(args.runs):
            # Alternate arm order so a clock/thermal warm-up cannot favor the
            # current arm just because it always ran second.
            for on in ((True, False) if index % 2 == 0 else (False, True)):
                legacy["on"] = on
                start = time.time()
                tokens, prompt_s, times = model.generate(ids, args.n_new)
                print(json.dumps({
                    "run": index,
                    "legacy_finish": on,
                    "prompt_s": round(prompt_s, 3),
                    "wall_s": round(time.time() - start, 3),
                    "tokens": tokens,
                    "token_s": [round(t, 3) for t in times],
                    "median": round(statistics.median(times), 3),
                    "mean": round(statistics.mean(times), 3),
                }), flush=True)
    finally:
        if experts is not None:
            experts.close()
        q5._read_back = original_read


if __name__ == "__main__":
    main()