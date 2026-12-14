#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Check the auto-K 2B result and the 27B no-split control."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    rows = []
    ok = True
    data = json.loads((HERE / "2b-4k-auto.json").read_text(encoding="utf-8"))
    ref = np.load(HERE / "logits-4k-ref.npy")
    split = np.load(HERE / "logits-2b-auto.npy")
    max_abs = float(np.max(np.abs(ref.astype(np.float64) - split.astype(np.float64))))
    checks = {
        "report_ok": bool(data.get("ok")),
        "ids": data.get("got_ids") == [128],
        "split_k": int(data.get("attn_split") or 0) == 4,
        "auto": bool(data.get("attn_split_auto")),
        "calls": int(data.get("attn_split_calls") or 0) > 0,
        "allclose": bool(np.allclose(ref, split, atol=2e-3, rtol=2e-3)),
        "top1": int(np.argmax(ref)) == int(np.argmax(split)) == 128,
    }
    ok = ok and all(checks.values())
    rows.append({
        "case": "2b-4k-auto", "ok": all(checks.values()), "checks": checks,
        "attn_split": data.get("attn_split"),
        "attn_split_calls": data.get("attn_split_calls"),
        "prefill_s": (data.get("timings") or {}).get("prefill_s"),
        "max_abs_dlogit": max_abs,
        "top1": int(np.argmax(split)),
    })

    control = json.loads((HERE / "27b-4k-ref.json").read_text(encoding="utf-8"))
    control_checks = {
        "report_ok": bool(control.get("ok")),
        "ids": control.get("got_ids") == [128],
        "no_split": int(control.get("attn_split") or 0) == 0,
    }
    ok = ok and all(control_checks.values())
    rows.append({
        "case": "27b-4k-ref", "ok": all(control_checks.values()),
        "checks": control_checks,
        "attn_split": control.get("attn_split"),
        "prefill_s": (control.get("timings") or {}).get("prefill_s"),
    })
    result = {"ok": bool(ok), "cases": rows}
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
