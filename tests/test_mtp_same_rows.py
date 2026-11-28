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


def test_rescore_scores_the_replayed_arm_and_says_which_it_used():
    """An A/B between two replay modes is only meaningful on the Arc head's drafts.

    ``drafts`` is the CPU head's; if ``rescore`` kept reading it after a replay, both modes of an
    A/B would report one set of numbers, so a stored ``arc_drafts`` wins unless asked otherwise.
    """
    ps = _artifact_prompts(DRAFTS4)
    ps[0]["arc_drafts"] = [[20, 99, 99, 99], [30, 99, 99, 99], [40, 99, 99, 99]]
    arc, rec = rescore({}, ps, 4), rescore({}, ps, 4, arm="recorded")
    assert (arc["arm"], rec["arm"]) == ("arc", "recorded")
    assert (arc["matched"], rec["matched"]) == (3, 4)
    with pytest.raises(SystemExit):
        rescore({}, _artifact_prompts(DRAFTS4), 4, arm="arc")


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


def test_each_mode_is_gated_by_its_own_band():
    """i8 is a requant arm, so its band comes from the measured requant error, not the f32 one.

    Measured 2026-11-28 (docs/development/MTP-MODE-GATE-20261128.md): round-to-nearest int8 costs
    at most 0.5 step of a row's scale per weight (3.94e-03 of that row's max), and the head's row
    lands 0.117 of its own max from the f32 row at worst over the 45 recorded rounds. The gate
    must cover that worst row with margin and stay far under a hand-opened f32 band.
    """
    from kindi import intel_mtp

    assert intel_mtp.row_band("q40") == (intel_mtp.F32_ROW_ATOL, intel_mtp.F32_ROW_RTOL)
    assert intel_mtp.row_band("i8") == (intel_mtp.I8_ROW_ATOL, intel_mtp.I8_ROW_RTOL)
    assert intel_mtp.I8_ROW_RTOL > 1000 * intel_mtp.F32_ROW_RTOL, (
        "int8 is not floating-point noise; it must not share the f32 band")
    assert 0.117 < intel_mtp.I8_ROW_RTOL <= 0.25, (
        "the band must cover the measured worst row (0.117) without becoming an opened f32 band")
    assert intel_mtp.I8_ROW_ATOL == 0.0
    assert 0.0 < intel_mtp.I8_ACCEPT_SHARE <= 0.85, (
        "promotion is judged by the accept share (measured 0.85), not by token identity")


def test_replay_calls_the_step_and_head_apis_that_exist(tmp_path, monkeypatch):
    """B1/B2 of the 19:54 report, as behaviour: replay must build the step class the module actually
    has (with the keywords it takes) and hand the head the pack's Hadamard block, not a default one.

    The device is the boundary, so `ArcStep` and `intel_mtp.Head` are stubs that reject the wrong call
    shape; the artifact, the replay loop and the identity count are the tool's own code.
    """
    import mtp_same_rows as tool

    from kindi import intel_mtp, intel_step

    drafts = [[20, 21, 22, 23]]
    prompts = _artifact_prompts(drafts * 3)
    path = str(tmp_path / "rows.npz")
    save_artifact(path, prompts, {"k_stored": 4})
    made = {}

    class _Step(object):
        def __init__(self, pack, loader=None, opener=None, device=0, device_name=None, ctx=2048):
            made["step"] = (pack, device_name)
            self.D, self.HB, self.signs = 4, 512, {4: np.ones(4, np.float32)}

        def _mtp_eng(self):
            return object()

        def _mtp_embed(self, tok):
            return np.zeros(4, np.float32)

        def close(self):
            made["closed"] = True

    class _Head(object):
        def __init__(self, sidecar, eng, embed, signs, hb, k=4, window=64, log=print):
            made["head"] = (sidecar, hb, k)

        def reset(self):
            made["resets"] = made.get("resets", 0) + 1   # one per prompt: each is its own trajectory

        def row(self, emb, hin, pos):
            return 20, np.zeros(4, np.float64)

        def draft(self, prefix, hin, k=None):
            self.row(None, hin, 0)                 # the replay spies on the first row's vector
            return list(drafts[0])[:int(k)]

    # the gate must take its band from the mode, not from a constant in the tool
    monkeypatch.setattr(intel_mtp, "row_band", lambda mode: (0.5, 0.25))
    monkeypatch.setattr(intel_step, "ArcStep", _Step)
    monkeypatch.setattr(intel_mtp, "Head", _Head)
    identity = tool.replay(path, "/pack", "/pack/mtp_blk64.npz", log=lambda *a: None)
    assert made["step"] == ("/pack", "Arc"), "the Arc must be selected by name, not by device order"
    assert made["head"][1:] == (512, 4), "the head needs the pack's HB (512), not the 1024 default"
    assert identity == "3/3" and made["closed"] is True
    assert made["resets"] == 1, "the head must be reset at the start of each prompt"
    meta, _rows = tool.load_artifact(path)
    assert (meta["band_atol"], meta["band_rtol"]) == (0.5, 0.25), (
        "the replay must gate with the mode's band and record it in the artifact")

def test_the_cpu_head_engine_reports_the_packs_fold_inputs():
    """B2 of the 19:54 report: `record()` builds `mtp_cpu.Head` over this shim, and that constructor
    reads `engine.pack` for `signs_<D>.f32` and `engine.HB` for the Hadamard block. A shim without
    them either fails at init or folds the output head with the 1024 default instead of the pack's."""
    from mtp_same_rows import _CpuHeadEng

    class _Eng(object):
        pack, HB = "/pack", 512
        head_name, ylog_n, head_off = "output.weight", 4, 0

        def gemv_rows(self, name, rows, x):
            return x

    shim = _CpuHeadEng(_Eng())
    assert (shim.pack, shim.HB) == ("/pack", 512)
    assert shim.gemv_rows("output.weight", (0, 2), [1.0, 2.0]) == [1.0, 2.0]
