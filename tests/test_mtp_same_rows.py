# SPDX-License-Identifier: AGPL-3.0-only
"""The same-rows artifact: offline rescoring matches score_drafts exactly.

Only the device-free parts run here (artifact round-trip, the scorer, structural
validation). record needs the CPU engine + GGUF, replay needs the Arc; both are
untested in this file by construction.
"""
import sys

import numpy as np
import pytest

sys.path.insert(0, "tools")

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
