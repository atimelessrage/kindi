"""The saved-session disk tier holds prompt tokens and K/V rows, so only this user may read it."""
import os
import stat

import numpy as np
import pytest

from kindi import kvsave


def _blob():
    return {"tokens": [11, 12, 13], "arrays": {"M0": np.arange(4, dtype=np.float32)},
            "meta": {"kind": "test"}}


def _store(tmp_path):
    return kvsave.Store(str(tmp_path / "kv"), ram_mb=0, disk_mb=8, log=lambda *a, **k: None)


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits")
def test_the_disk_tier_directories_and_files_are_private(tmp_path):
    store = _store(tmp_path)
    assert store.put("session-a", _blob(), "disk") == ["disk"]
    root = tmp_path / "kv"
    entry = root / "session-a"

    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert stat.S_IMODE(entry.stat().st_mode) == 0o700
    for name in ("tokens.npy", "a_M0.npy", "meta.json"):
        assert stat.S_IMODE((entry / name).stat().st_mode) == 0o600, name

    # A store made before the private modes: the recency rewrite repairs its meta.json.
    os.chmod(entry / "meta.json", 0o644)
    assert store.get("session-a")[1] == "disk"
    assert stat.S_IMODE((entry / "meta.json").stat().st_mode) == 0o600


def test_the_disk_tier_marks_every_file_private(tmp_path, monkeypatch):
    """Runs on every platform: `_private_file` skips Windows, so record the paths instead."""
    marked = []
    monkeypatch.setattr(kvsave, "_private_file", lambda path: marked.append(os.fspath(path)))
    store = _store(tmp_path)
    assert store.put("session-a", _blob(), "disk") == ["disk"]

    assert {os.path.basename(path) for path in marked} == {"tokens.npy", "a_M0.npy", "meta.json"}
    assert all(path.startswith(os.fspath(tmp_path / "kv")) for path in marked)
