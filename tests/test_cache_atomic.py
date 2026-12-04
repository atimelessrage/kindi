# SPDX-License-Identifier: AGPL-3.0-only
"""Cache directory swaps keep the previous entry when the second rename fails."""
import os

import pytest

from kindi import cache


def test_a_failed_directory_swap_restores_the_old_entry(tmp_path, monkeypatch):
    dest = tmp_path / "entry"
    dest.mkdir()
    (dest / "meta.json").write_text("old", encoding="utf-8")
    tmpd = tmp_path / "entry.tmp"
    tmpd.mkdir()
    (tmpd / "meta.json").write_text("new", encoding="utf-8")

    real_replace = os.replace

    def fail_new(src, dst):
        if os.fspath(src) == os.fspath(tmpd):
            raise OSError("disk full")
        return real_replace(src, dst)

    monkeypatch.setattr(cache.os, "replace", fail_new)
    with pytest.raises(OSError, match="disk full"):
        cache._replace_dir(tmpd, dest)
    assert (dest / "meta.json").read_text(encoding="utf-8") == "old"
    assert not (tmp_path / "entry.old").exists()


def test_recovery_failure_keeps_the_backup_for_the_next_attempt(tmp_path, monkeypatch):
    backup = tmp_path / "entry.old"
    backup.mkdir()
    (backup / "meta.json").write_text("old", encoding="utf-8")

    def fail_replace(src, dst):
        raise OSError("permission denied")

    monkeypatch.setattr(cache.os, "replace", fail_replace)
    cache._recover_dir_swaps(tmp_path)
    assert backup.exists(), "a failed recovery deleted the last valid entry"

    cache.Openings(__import__("types").SimpleNamespace(ctx=8), str(tmp_path), 1, lambda *a: None)
    assert backup.exists(), "the startup scan deleted an unrecovered backup"


def test_turns_scan_skips_an_unrecovered_backup(tmp_path, monkeypatch):
    turns = tmp_path / "turns"
    backup = turns / "conversation.old"
    backup.mkdir(parents=True)
    (backup / "meta.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(cache.os, "replace", lambda src, dst: (_ for _ in ()).throw(OSError("busy")))
    cache.Turns(__import__("types").SimpleNamespace(ctx=16), str(tmp_path), 1, 1, lambda *a: None)
    assert backup.exists(), "an unrecovered turn backup was deleted or loaded as a turn"


def test_recovery_restores_an_old_backup_when_the_new_entry_is_missing(tmp_path):
    dest = tmp_path / "entry"
    backup = tmp_path / "entry.old"
    backup.mkdir()
    (backup / "meta.json").write_text("old", encoding="utf-8")

    cache._recover_dir_swaps(tmp_path)
    assert (dest / "meta.json").read_text(encoding="utf-8") == "old"
    assert not backup.exists()


def test_recovery_removes_a_stale_backup_after_a_successful_swap(tmp_path):
    dest = tmp_path / "entry"
    backup = tmp_path / "entry.old"
    dest.mkdir()
    backup.mkdir()
    (dest / "meta.json").write_text("new", encoding="utf-8")
    (backup / "meta.json").write_text("old", encoding="utf-8")

    cache._recover_dir_swaps(tmp_path)
    assert (dest / "meta.json").read_text(encoding="utf-8") == "new"
    assert not backup.exists()
