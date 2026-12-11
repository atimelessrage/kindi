#!/usr/bin/env python
"""Derive the 2K Qwen4 native rates from native-2k.json."""
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
raw = json.load(open(os.path.join(HERE, "native-2k.json"), encoding="utf-8"))
run = raw["runs"][0]
n = len(raw["prompt_ids"])
intervals = run["token_s"]
out = {
    "measured": run.get("measured", "2026-12-11"),
    "prompt_tokens": n,
    "n_new": raw["n_new"],
    "threads": raw["threads"],
    "host_load_s": raw["host_load_s"],
    "prompt_s": round(run["prompt_s"], 3),
    "prompt_tok_s": round(n / run["prompt_s"], 2),
    "wall_s": round(run["wall_s"], 3),
    "decode_tok_s": round(run["decode_tok_s"], 2),
    "median_interval_s": round(statistics.median(intervals), 3),
    "median_tok_s": round(1.0 / statistics.median(intervals), 2),
    "min_interval_s": round(min(intervals), 3),
    "max_interval_s": round(max(intervals), 3),
    "intervals_s": [round(t, 3) for t in intervals],
    "e2e_tok_s": round(run["e2e_tok_s"], 3),
    "tokens": run["tokens"],
    "text": " The capital of France is Paris.",
    "hot": raw["hot"],
    "prof_s": {k: round(v, 2) for k, v in raw["prof"].items()},
}
with open(os.path.join(HERE, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
