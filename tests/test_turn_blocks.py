# SPDX-License-Identifier: AGPL-3.0-only
"""A saved turn's block list must be the content keys of its own token prefix.

The K/V blocks are shared by content hash, so a valid block key from another turn is a file
that exists and has the right shape.  Without recomputing the keys, an edited or damaged
``meta.json`` could make ``Turns.load`` restore another conversation's attention state and
return wrong output with no error.
"""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from kindi.cache import Turns


def _engine(ctx=4096):
    return SimpleNamespace(
        ctx=ctx,
        Kc=[np.zeros((ctx, 2), np.float32)],
        Vc=[np.zeros((ctx, 2), np.float32)],
        M=[np.zeros(2, np.float32)],
        conv=[np.zeros(2, np.float32)],
    )


def _turns(tmp_path, eng):
    return Turns(eng, str(tmp_path / "turns"), keep=4, disk_mb=64,
                 log=lambda *a, **k: None)


def _save(turns, tokens):
    assert turns.capture(list(tokens)) is True
    assert turns.wait(20.0) is True
    return turns.key_of(tokens)


def _rewrite_meta(path, **changes):
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    meta.update(changes)
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)


def test_a_valid_turn_with_one_full_block_still_loads(tmp_path):
    eng = _engine()
    turns = _turns(tmp_path, eng)
    key = _save(turns, range(Turns.B))
    assert len(turns.entries[key]["blocks"]) == 1

    p, Ms, Cs = turns.load(key)
    assert p == Turns.B
    assert len(Ms) == len(eng.M) and len(Cs) == len(eng.conv)


def test_a_duplicate_block_key_is_refused_before_any_restore(tmp_path):
    eng = _engine()
    turns = _turns(tmp_path, eng)
    key = _save(turns, range(Turns.B))
    block = turns.entries[key]["blocks"][0]
    path = os.path.join(turns.root, "turns", key)
    _rewrite_meta(path, blocks=[block, block])
    turns.entries[key]["blocks"] = [block, block]

    eng.Kc[0][:] = 7.0
    before = eng.Kc[0].copy()
    with pytest.raises(ValueError, match="duplicate block keys"):
        turns.load(key)
    assert np.array_equal(eng.Kc[0], before)

    # A restart must skip the same damaged entry instead of resurrecting it.
    restarted = _turns(tmp_path, eng)
    assert key not in restarted.entries


def test_a_block_key_from_another_turn_is_refused(tmp_path):
    eng = _engine()
    turns = _turns(tmp_path, eng)
    key_a = _save(turns, range(Turns.B))
    key_b = _save(turns, range(2 * Turns.B, 3 * Turns.B))
    other = turns.entries[key_b]["blocks"][0]
    assert other != turns.entries[key_a]["blocks"][0]
    path = os.path.join(turns.root, "turns", key_a)
    _rewrite_meta(path, blocks=[other])
    turns.entries[key_a]["blocks"] = [other]

    eng.Kc[0][:] = 9.0
    before = eng.Kc[0].copy()
    with pytest.raises(ValueError, match="blocks do not match its tokens"):
        turns.load(key_a)
    assert np.array_equal(eng.Kc[0], before)
