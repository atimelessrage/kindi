# SPDX-License-Identifier: AGPL-3.0-only
"""Paired A/B of the resident decode's fused versus split small-kernel pairs.

The same process loads one pack, resets the recurrent/KV state before every arm,
and alternates `KINDI_INTEL_FUSE=1` and `KINDI_INTEL_FUSE=0` for several cycles.
Each measured arm feeds the same prompt prefix and then takes `--steps` headed
steps with a fixed token sequence (the previous arm's greedy output, asserted
identical); the state is reset between arms.  Alternating inside one process
removes the process-start and GPU-clock ramp that makes single-process A/B
numbers disagree by several percent.

    python tools/intel_resident_fuse_ab.py --pack ~/.kindi/packs/bonsai-2.5-27b \\
      --prompt "Once upon a time," --steps 64 --cycles 3 --out bench.json

This is a probe: one A770, one Windows driver, resident mode only.  The default
(output) path is unchanged by the fusion; the split pair path is the fallback.
"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from kindi import intel_step  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").strip().splitlines()[0])
    ap.add_argument("--pack", required=True, help="a converted dense Bonsai pack")
    ap.add_argument("--prompt", default="Once upon a time,")
    ap.add_argument("--steps", type=int, default=64, help="headed steps per arm")
    ap.add_argument("--cycles", type=int, default=3, help="A/B cycles (2 arms each)")
    ap.add_argument("--out", required=True, help="output JSON path")
    args = ap.parse_args()

    os.environ["KINDI_INTEL_RESIDENT"] = "1"
    # The fused kernels are compiled only for a fused device.  Force that before
    # construction; an inherited FUSE=0 must not make the fused arm launch None.
    os.environ["KINDI_INTEL_FUSE"] = "1"
    tokenizer = intel_step.load_tokenizer(args.pack)
    prefix = [int(t) for t in tokenizer.encode(args.prompt)]
    stop = intel_step._stop_ids(tokenizer)
    runner = intel_step.ArcStep(args.pack, device_name="Arc")
    assert runner.use_resident, "the A/B is for the resident path"
    runner.use_fused = True   # construct the kernels before either arm is timed
    assert runner.use_fused

    # Warm both arms and the page cache with real weight traffic.  The first
    # arm after a cold process is consistently slower on this driver, so it
    # must not be one of the measured cycles.
    for fused in (True, False):
        runner.use_fused = fused
        runner.reset()
        for pos, tok in enumerate(prefix[:-1]):
            runner.step(tok, pos, head=False)
        runner.dev.enqueues = 0
        for _ in range(2):
            runner.step(prefix[-1], len(prefix) - 1, head=True)

    rows, tokens = [], {}
    for cycle in range(args.cycles):
        order = (True, False) if cycle % 2 == 0 else (False, True)
        for fused in order:
            runner.use_fused = fused
            runner.reset()
            for pos, tok in enumerate(prefix[:-1]):
                runner.step(tok, pos, head=False)
            runner.dev.enqueues = 0
            got_tokens, ms = [], []
            pos, cur = len(prefix) - 1, prefix[-1]
            for _ in range(args.steps):
                t0 = time.perf_counter()
                got, _ = runner.step(cur, pos, head=True)
                ms.append((time.perf_counter() - t0) * 1e3)
                got_tokens.append(int(got))
                pos += 1
                cur = int(got)
                if got in stop:
                    break
            rows.append({"cycle": cycle, "fused": fused, "ms": ms,
                         "median_ms": round(statistics.median(ms), 3),
                         "mean_ms": round(statistics.mean(ms), 3),
                         "enqueues": runner.dev.enqueues,
                         "enqueues_per_step": round(runner.dev.enqueues / len(ms), 3),
                         "tokens": got_tokens})
            if fused not in tokens:
                tokens[fused] = got_tokens
            elif got_tokens != tokens[fused]:
                raise SystemExit("token identity broken in cycle %d (%s)"
                                 % (cycle, "fused" if fused else "split"))
            print(json.dumps({k: rows[-1][k] for k in
                              ("cycle", "fused", "median_ms", "mean_ms", "enqueues")}),
                  flush=True)

    if tokens.get(True) != tokens.get(False):
        raise SystemExit("token identity broken: %s vs %s"
                         % (tokens.get(True), tokens.get(False)))
    fused_ms = [x["ms"] for x in rows if x["fused"]]
    split_ms = [x["ms"] for x in rows if not x["fused"]]
    result = {
        "pack": args.pack,
        "prompt": args.prompt,
        "prefix": prefix,
        "steps": args.steps,
        "cycles": args.cycles,
        "rows": rows,
        "tokens": tokens[True],
        "fused_median_ms": round(statistics.median([m for row in fused_ms for m in row]), 3),
        "split_median_ms": round(statistics.median([m for row in split_ms for m in row]), 3),
        "fused_mean_ms": round(statistics.mean([m for row in fused_ms for m in row]), 3),
        "split_mean_ms": round(statistics.mean([m for row in split_ms for m in row]), 3),
        "fused_enqueues": next(x["enqueues_per_step"] for x in rows if x["fused"]),
        "split_enqueues": next(x["enqueues_per_step"] for x in rows if not x["fused"]),
        "fused_enqueues_total": next(x["enqueues"] for x in rows if x["fused"]),
        "split_enqueues_total": next(x["enqueues"] for x in rows if not x["fused"]),
    }
    result["saved_ms"] = round(result["split_median_ms"] - result["fused_median_ms"], 3)
    result["saved_percent"] = round(100.0 * result["saved_ms"] / result["split_median_ms"], 2)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print("fused %.3f ms, split %.3f ms, saved %.3f ms (%.2f%%), enqueues %d -> %d"
          % (result["fused_median_ms"], result["split_median_ms"], result["saved_ms"],
             result["saved_percent"], result["split_enqueues"], result["fused_enqueues"]))
    print("written", args.out)
    runner.close()


if __name__ == "__main__":
    main()
