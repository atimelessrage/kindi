# SPDX-License-Identifier: AGPL-3.0-only
"""The same-rows artifact: offline rescoring matches score_drafts exactly.

Only the device-free parts run here (artifact round-trip, the scorer, structural
validation). record needs the CPU engine + GGUF, replay needs the Arc; both are
untested in this file by construction.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

from mtp_same_rows import load_artifact, rescore, rescore_prompt, save_artifact  # noqa: E402

from kindi import mtp_cpu  # noqa: E402

IDS = [7, 8]
TOKS = [10, 20, 30, 40]
# round r drafts from base 3+r; in-range positions are 3..6 (tokens[1..])
DRAFTS4 = [[20, 21, 22, 23],   # 1 hit (d0)
           [30, 40, 41, 42],   # 2 hits (d0, d1)
           [40, 99, 98, 97]]   # d0 hits pos 6; d1..d3 past the end, not offered


def _artifact_prompts(drafts):
    return [{"ids": list(IDS), "tokens": list(TOKS), "base0": len(IDS) + 1,
             "rowpos": [len(IDS) - 1 + r for r in range(len(TOKS) - 1)],
             "resid": np.zeros((3, 4), np.float32), "rowvec": np.zeros((3, 4), np.float32),
             "drafts": [list(d) for d in drafts]}]


def test_rescore_results_rederives_k_from_a_depth_histogram(tmp_path):
    """A tracked results.json stores depth + the k=4 offered count, not the rounds: the smaller k
    follow from the score_drafts rule (n - 1 rounds, min(k, n - 1 - r) offers in round r)."""
    import json

    from mtp_same_rows import rescore_results

    page = {"rows": [{"ids": [1, 2], "tokens": [10, 20, 30, 40], "k": 4,
                      "depth": [1, 0, 0, 0], "accepted": 1, "offered": 6},
                     {"ids": [1, 2], "tokens": [11, 21, 31, 41], "k": 4,
                      "depth": [0, 1, 0, 0], "accepted": 1, "offered": 6}]}
    path = str(tmp_path / "results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(page, f)
    got = rescore_results(path)
    assert got[4]["offered"] == 12 and got[4]["matched"] == 2
    assert got[4]["offered"] == sum(row["offered"] for row in page["rows"]), "k=4 is the page's own count"
    assert got[1]["offered"] == 6 and got[1]["matched"] == 1      # 3 rounds x 1 per prompt
    assert got[2]["offered"] == 10 and got[2]["matched"] == 2     # 2+2+1 offers per prompt
    assert got[2]["depth"] == [1, 1]
    for t in got.values():
        assert abs(t["E[1+a]"] - (1.0 + t["matched"] / float(t["rounds"]))) < 1e-3  # rounded to 4 dp


def test_gate_and_report_read_a_replayed_artifact(tmp_path, capsys):
    from mtp_same_rows import gate, report

    prompts = _artifact_prompts(DRAFTS4)
    prompts[0]["arc_drafts"] = [list(d) for d in DRAFTS4]
    path = str(tmp_path / "rows.npz")
    save_artifact(path, prompts, {"k_stored": 4, "identity": "3/3", "rowvec_gap": 1e-6,
                                  "verify_ms": 2379.972})
    assert gate(path) == "3/3"
    assert "PASS" in capsys.readouterr().out
    meta = report(path)
    out = capsys.readouterr().out
    assert "identity: 3/3" in out and "verify_ms: 2379.972" in out
    assert meta["k_stored"] == 4
    # one arc row differs: the gate says FAIL and names the count
    prompts[0]["arc_drafts"][1] = [30, 40, 41, 0]
    save_artifact(path, prompts, {"k_stored": 4})
    assert gate(path) == "2/3"
    assert "FAIL" in capsys.readouterr().out


def test_save_load_roundtrip_preserves_rows(tmp_path):
    path = str(tmp_path / "rows.npz")
    save_artifact(path, _artifact_prompts(DRAFTS4), {"k_stored": 4})
    meta, ps = load_artifact(path)
    assert meta["k_stored"] == 4 and len(ps) == 1
    assert ps[0]["ids"] == IDS and ps[0]["tokens"] == TOKS
    assert ps[0]["drafts"] == DRAFTS4
    assert ps[0]["base0"] == 3


def test_rescore_matches_score_drafts_at_k_1_2_4():
    class Eng(object):
        seq = IDS + TOKS

        def reset(self):
            pass

        def feed(self, t, i):
            pass

        def step(self, tok, pos):
            return self.seq[pos + 1]

        def get_hidden(self):
            return np.zeros(4, np.float32)

    class Dr(object):
        def __init__(self):
            self.i = 0

        def reset(self):
            self.i = 0

        def draft(self, prefix, hin, k=None):
            d = DRAFTS4[self.i][:k if k else 4]
            self.i += 1
            return d

    meta, ps = {"k_stored": 4}, _artifact_prompts(DRAFTS4)
    for k in (1, 2, 4):
        out, stats = mtp_cpu.score_drafts(Eng(), IDS, len(TOKS), Dr(), k=k)
        assert out == TOKS                     # drafts never substituted
        t = rescore(meta, ps, k)
        assert t["offered"] == stats["offered"]
        assert t["matched"] == stats["matched"]
        assert t["depth"] == stats["depth"]
        assert t["rounds"] == len(TOKS) - 1


def test_hand_computed_k2_numbers():
    # offered 5 (r2's d1 is past the end), matched 4, depth [3, 1],
    # extra 1+2+1 = 4 -> E = 1+4/3, model = E/3
    t = rescore_prompt(IDS, TOKS, DRAFTS4, 2)
    assert (t["offered"], t["matched"], t["depth"], t["extra"]) == (5, 4, [3, 1], 4)
    assert t["E[1+a]"] == round(1 + 4 / 3, 4)
    assert t["model_speedup"] == round((1 + 4 / 3) / 3, 3)


def test_load_refuses_misshapen_artifacts(tmp_path):
    ps = _artifact_prompts(DRAFTS4)
    bad = dict(ps[0])
    bad["drafts"] = DRAFTS4[:2]               # 2 draft rows for 3 rounds
    path = str(tmp_path / "bad.npz")
    save_artifact(path, [bad], {"k_stored": 4})
    with pytest.raises(ValueError):
        load_artifact(path)
    bad2 = dict(ps[0])
    bad2["rowpos"] = [1, 2, 99]               # not consecutive from len(ids)-1
    save_artifact(path, [bad2], {"k_stored": 4})
    with pytest.raises(ValueError):
        load_artifact(path)
