# SPDX-License-Identifier: AGPL-3.0-only
"""The split-K evidence gate must prove the split arm actually ran.

The gate is page-local, but its checks are part of the request: an id/logit match
alone would accept a copied reference pair.  These tests feed the gate synthetic
reports and logits and assert both the rejection and the acceptance path.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "docs/benchmarks/2026-12-11-i7-8086k-arc-a770-attn-split-k/split-gate.py"


def _report(split, calls):
    return {
        "schema": 1,
        "check": "2b",
        "ok": True,
        "ctx": 12288,
        "prefix_ids": [128, 2562, 2027, 31823],
        "n_new": 1,
        "got_ids": [128],
        "attn_split": split,
        "attn_split_calls": calls,
        "pack": {"source_sha256": "test-source", "model": "Ternary-Bonsai-2-2B"},
        "timings": {"prefill_s": 1.0 + split, "first_step_s": 0.1},
    }


def _write(root, split, calls):
    logits = np.zeros(256, dtype=np.float32)
    logits[128] = 1.0
    cases = {
        "4k-ref": (0, 0),
        "4k-split4": (split, calls),
        "8k-ref": (0, 0),
        "8k-split4": (split, calls),
    }
    for label, (requested, launched) in cases.items():
        (root / ("regression-%s.json" % label)).write_text(
            json.dumps(_report(requested, launched)), encoding="utf-8")
        np.save(root / ("logits-%s.npy" % label), logits)


def _run(root):
    return subprocess.run([sys.executable, str(SCRIPT), "--dir", str(root)],
                          capture_output=True, text=True, check=False)


def test_gate_rejects_reference_reports_in_both_arms(tmp_path):
    _write(tmp_path, 0, 0)
    got = _run(tmp_path)
    assert got.returncode == 1, got.stdout + got.stderr
    gate = json.loads((tmp_path / "gate.json").read_text(encoding="utf-8"))
    assert gate["ok"] is False
    for row in gate["cases"]:
        assert row["checks"]["split_requested_k4"] is False
        assert row["checks"]["split_called"] is False


def test_gate_accepts_a_real_split_arm(tmp_path):
    _write(tmp_path, 4, 6)
    got = _run(tmp_path)
    assert got.returncode == 0, got.stdout + got.stderr
    gate = json.loads((tmp_path / "gate.json").read_text(encoding="utf-8"))
    assert gate["ok"] is True
    for row in gate["cases"]:
        assert row["checks"]["split_requested_k4"] is True
        assert row["checks"]["split_called"] is True
        assert row["checks"]["ref_no_split_calls"] is True
