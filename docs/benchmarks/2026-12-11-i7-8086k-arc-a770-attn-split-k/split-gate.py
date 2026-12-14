#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compare the split-K arm with the existing kernel at 4K and 8K.

Reads the four regression JSONs and saved final logits in this directory.  The
id gate is exact; the logit gate uses the harness tolerance (atol=rtol=2e-3)
and also reports the observed maximum absolute difference.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ATOL = RTOL = 2e-3
SPLIT_K = 4


def load(root, label):
    report = json.loads((root / ("regression-%s.json" % label)).read_text(encoding="utf-8"))
    logits = np.load(root / ("logits-%s.npy" % label))
    return report, logits


def compare(root, label):
    ref, ref_logits = load(root, "4k-ref" if label == "4k" else "8k-ref")
    split, split_logits = load(root, "4k-split4" if label == "4k" else "8k-split4")
    if ref_logits.shape != split_logits.shape:
        raise SystemExit("%s logits have different shapes" % label)
    diff = np.abs(ref_logits.astype(np.float64) - split_logits.astype(np.float64))
    max_abs = float(diff.max())
    allclose = bool(np.allclose(split_logits, ref_logits, atol=ATOL, rtol=RTOL))
    ids_ref = [int(value) for value in ref.get("got_ids") or []]
    ids_split = [int(value) for value in split.get("got_ids") or []]
    top_ref = int(np.argmax(ref_logits))
    top_split = int(np.argmax(split_logits))
    pref_ref = float(ref["timings"]["prefill_s"])
    pref_split = float(split["timings"]["prefill_s"])
    step_ref = float(ref["timings"]["first_step_s"])
    step_split = float(split["timings"]["first_step_s"])
    checks = {
        "ref_requested_split_k": ref.get("attn_split") == 0,
        "split_requested_k4": split.get("attn_split") == SPLIT_K,
        "ref_no_split_calls": int(ref.get("attn_split_calls", 0)) == 0,
        "split_called": int(split.get("attn_split_calls", 0)) > 0,
        "ref_ok": ref.get("ok") is True,
        "split_ok": split.get("ok") is True,
        "same_ctx": ref.get("ctx") == split.get("ctx"),
        "same_prefix": ref.get("prefix_ids") == split.get("prefix_ids"),
        "same_n_new": ref.get("n_new") == split.get("n_new"),
        "same_pack": (ref.get("pack") or {}).get("source_sha256")
                     == (split.get("pack") or {}).get("source_sha256")
                     and (ref.get("pack") or {}).get("model")
                     == (split.get("pack") or {}).get("model"),
        "ids_exact": ids_ref == ids_split and ids_ref == [128],
        "top1_expected": top_ref == 128,
        "top1_same": top_ref == top_split,
        "logits_allclose": allclose,
    }
    return {
        "case": label,
        "ids_ref": ids_ref,
        "ids_split": ids_split,
        "ids_exact": ids_ref == ids_split and ids_ref == [128],
        "top1_ref": top_ref,
        "top1_split": top_split,
        "top1_same": top_ref == top_split,
        "max_abs_dlogit": max_abs,
        "logits_allclose": allclose,
        "attn_split_calls_ref": int(ref.get("attn_split_calls", 0)),
        "attn_split_calls_split": int(split.get("attn_split_calls", 0)),
        "checks": checks,
        "atol": ATOL,
        "rtol": RTOL,
        "prefill_ref_s": pref_ref,
        "prefill_split_s": pref_split,
        "prefill_delta_s": pref_split - pref_ref,
        "prefill_ratio": pref_split / pref_ref,
        "first_step_ref_s": step_ref,
        "first_step_split_s": step_split,
        "first_step_delta_s": step_split - step_ref,
        "ok": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    root = Path(args.dir)
    rows = [compare(root, "4k"), compare(root, "8k")]
    report = {"cases": rows, "ok": all(row["ok"] for row in rows)}
    (root / "gate.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                    encoding="utf-8")
    for row in rows:
        print("%s ids=%s max|dlogit|=%.6g prefill %.3f -> %.3f s (%.3fx) ok=%s"
              % (row["case"], row["ids_split"], row["max_abs_dlogit"],
                 row["prefill_ref_s"], row["prefill_split_s"], row["prefill_ratio"],
                 row["ok"]))
    print("OVERALL %s" % ("PASS" if report["ok"] else "FAIL"))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
