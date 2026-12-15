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


def test_keys_cannot_escape_the_store(tmp_path):
    """'.' and '..' passed KEY_RE before the negative lookahead; drop('..') removed the parent."""
    store = _store(tmp_path)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    for bad in (".", "..", "", "a/b", "a\\b", "x" * 129, "abc\n"):
        with pytest.raises(ValueError):
            store.put(bad, _blob(), "disk")
        with pytest.raises(ValueError):
            store.get(bad)
        with pytest.raises(ValueError):
            store.drop(bad)
    assert victim.exists()
    assert not list((tmp_path / "kv").glob("*.tmp*"))


def test_a_failed_disk_write_removes_its_temporary_directory(tmp_path, monkeypatch):
    store = _store(tmp_path)
    real_save = kvsave.np.save

    def fail_arrays(path, *args, **kwargs):
        if str(path).endswith("a_M0.npy"):
            raise OSError("disk full")
        return real_save(path, *args, **kwargs)

    monkeypatch.setattr(kvsave.np, "save", fail_arrays)
    with pytest.raises(OSError, match="disk full"):
        store.put("session-a", _blob(), "disk")
    assert not list((tmp_path / "kv").glob("session-a.tmp*"))
    assert not list((tmp_path / "kv").glob("*.tmp*"))


def test_kv_http_rejects_bad_keys_and_oversized_bodies(tmp_path):
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    class _Engine(object):
        ctx = 16

    class _K(object):
        eng = _Engine()
        variant = None
        pack_id = None

    def err(code, msg, typ="invalid_request_error", headers=None):
        return JSONResponse({"error": {"message": msg, "type": typ}}, status_code=code)

    app = FastAPI()
    app.state.max_body_bytes = 64
    kvsave.add_routes(app, _K(), {"state_dir": str(tmp_path)}, lambda request: True, err,
                      lambda: None, log=lambda *a: None)
    with TestClient(app) as client:
        r = client.post("/v1/kv/save", json={"key": ".."})
        assert r.status_code == 400 and "key" in r.json()["error"]["message"]
        r = client.post("/v1/kv/save", json={"key": "x" * 100})
        assert r.status_code == 413, r.text
        r = client.post("/v1/kv/save", content=b"{bad", headers={"content-type": "application/json"})
        assert r.status_code == 400, r.text
        r = client.get("/v1/kv")
        assert r.status_code == 200 and r.json()["sessions"] == {}


def test_http_guard_caps_streamed_bodies_without_a_content_length():
    import asyncio

    from kindi import http_guard

    class _Request(object):
        headers = {}

        async def stream(self):
            yield b"1234"
            yield b"5"

    def run(coro):
        # A private loop: asyncio.run() clears the process loop, which breaks later tests.
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    with pytest.raises(http_guard.RequestTooLarge):
        run(http_guard.read_json_body(_Request(), 4, http_guard.parse_json))
    assert run(http_guard.read_json_body(_Request(), 5, http_guard.parse_json)) == 12345


def test_two_processes_mutate_the_same_store_without_losing_keys(tmp_path):
    """The store's cross-process lock and unique temp dir must keep two writers' keys intact."""
    import subprocess
    import sys
    import textwrap
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    store_dir = tmp_path / "shared-kv"
    script = textwrap.dedent("""
        import os, sys, time
        from pathlib import Path
        import numpy as np
        from kindi import kvsave

        root, wid = sys.argv[1], sys.argv[2]
        store = kvsave.Store(root, ram_mb=0, disk_mb=64, log=lambda *a, **k: None)
        ready = Path(root + ".ready-" + wid)
        ready.write_text("1")
        deadline = time.time() + 10.0
        while time.time() < deadline:
            if len(list(Path(root).parent.glob(Path(root).name + ".ready-*"))) >= 2:
                break
            time.sleep(0.02)
        blob = {"tokens": [1, 2], "arrays": {"M": np.arange(4, dtype=np.float32)}, "meta": {"w": wid}}
        for i in range(8):
            key = "%s-%d" % (wid, i)
            assert store.put(key, blob, "disk") == ["disk"]
            store.list()
            got, tier = store.get(key)
            assert got is not None and tier == "disk"
        drop_key = "%s-drop" % wid
        store.put(drop_key, blob, "disk")
        assert store.drop(drop_key)
    """)
    procs = [subprocess.Popen([sys.executable, "-c", script, str(store_dir), wid], cwd=str(root),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for wid in ("a", "b")]
    for proc in procs:
        out, err = proc.communicate(timeout=30)
        assert proc.returncode == 0, (out, err)
    store = kvsave.Store(str(store_dir), ram_mb=0, disk_mb=64, log=lambda *a, **k: None)
    keys = set(store.list())
    assert {"a-0", "a-7", "b-0", "b-7"} <= keys
    assert "a-drop" not in keys and "b-drop" not in keys
