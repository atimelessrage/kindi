# SPDX-License-Identifier: AGPL-3.0-only
"""Durable state helpers and the hot-set save path: unique temps, cleanup and bare paths."""
import json
import os

import numpy as np
import pytest

from kindi import statefile


def test_atomic_write_uses_a_unique_temp_and_cleans_it_up_on_failure(tmp_path, monkeypatch):
    target = tmp_path / "state.json"
    target.write_text("old", encoding="utf-8")
    real_replace = os.replace

    def fail_replace(src, dst):
        assert src != str(target) and str(src).endswith(".tmp")
        raise OSError("replace refused")

    monkeypatch.setattr(statefile.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace refused"):
        statefile.atomic_write_text(target, "new")
    assert target.read_text(encoding="utf-8") == "old"
    assert not list(tmp_path.glob("*.tmp"))
    monkeypatch.setattr(statefile.os, "replace", real_replace)
    statefile.atomic_write_text(target, "new")
    assert target.read_text(encoding="utf-8") == "new"
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_write_creates_missing_parents(tmp_path):
    target = tmp_path / "a" / "b" / "state.txt"
    statefile.atomic_write_text(target, "value")
    assert target.read_text(encoding="utf-8") == "value"


def _hot_cache(path, owner):
    pytest.importorskip("torch")
    from kindi import qwen4exp_cache

    cache = qwen4exp_cache.CardCache.__new__(qwen4exp_cache.CardCache)
    cache.g = type("G", (), {"hotset_path": path})()
    cache.adapt = object()
    cache.cls_of = [0]
    cache.owner = owner
    return cache


def test_save_hot_handles_a_bare_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cache = _hot_cache("hot.json", {0: np.array([[0, 2], [0, 1]])})
    cache.save_hot()
    data = json.loads((tmp_path / "hot.json").read_text(encoding="utf-8"))
    assert data == {"hot": {"0": [2, 1]}}
    assert not list(tmp_path.glob("*.tmp"))


def test_save_hot_removes_its_temp_when_replace_fails(tmp_path, monkeypatch):
    path = tmp_path / "hot.json"
    path.write_text('{"hot":{"keep":[]}}', encoding="utf-8")

    def fail_replace(src, dst):
        raise OSError("replace refused")

    monkeypatch.setattr(statefile.os, "replace", fail_replace)
    cache = _hot_cache(str(path), {0: np.array([[0, 2]])})
    cache.save_hot()
    assert path.read_text(encoding="utf-8") == '{"hot":{"keep":[]}}'
    assert not list(tmp_path.glob("*.tmp"))
