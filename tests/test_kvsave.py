"""The saved-session disk tier holds prompt tokens and K/V rows, so only this user may read it."""
import json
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


def _dense_blob(n=3):
    return {"tokens": list(range(n)),
            "arrays": {"M0": np.full((2,), 7, np.float32), "C0": np.full((2,), 8, np.float32),
                       "K0": np.full((n, 2, 2), 9, np.float16), "V0": np.full((n, 2, 2), 10, np.float16)},
            "meta": {"kind": "dense", "nM": 1, "nC": 1, "nK": 1}}


class _DenseEng(object):
    ctx = 8

    def __init__(self):
        self.M = [np.ones((2,), np.float32)]
        self.conv = [np.ones((2,), np.float32)]
        self.Kc = [np.ones((8, 2, 2), np.float16)]
        self.Vc = [np.ones((8, 2, 2), np.float16)]
        self.resets = 0

    def reset(self):
        self.resets += 1


class _DenseRunner(object):
    def __init__(self, eng):
        self.eng = eng
        self.tokens = [1, 2]
        self.ckpt = {2: ("old",)}
        self.parked_calls = 0
        self.set_calls = 0

    def _park(self):
        self.parked_calls += 1

    def _set_state(self, Ms, Cs):
        self.set_calls += 1
        for dst, src in zip(self.eng.M, Ms, strict=False):
            np.copyto(dst, src)
        for dst, src in zip(self.eng.conv, Cs, strict=False):
            np.copyto(dst, src)


def test_dense_state_import_validates_before_mutating():
    # A valid state imports normally.
    eng, runner = _DenseEng(), None
    runner = _DenseRunner(eng)
    kvsave._Dense(runner).state_import(_dense_blob())
    assert runner.tokens == [0, 1, 2] and set(runner.ckpt) == {3}
    assert runner.parked_calls == 1 and runner.set_calls == 1
    assert eng.Kc[0][2, 0, 0] == 9 and eng.Vc[0][2, 0, 0] == 10

    bad_blobs = []
    b = _dense_blob(); b["meta"]["nC"] = 0; bad_blobs.append(b)
    b = _dense_blob(); b["meta"]["kind"] = "other"; bad_blobs.append(b)
    b = _dense_blob(); b["arrays"].pop("V0"); bad_blobs.append(b)
    b = _dense_blob(); b["arrays"]["extra"] = np.zeros(1, np.float32); bad_blobs.append(b)
    b = _dense_blob(); b["arrays"]["K0"] = np.zeros((2, 2, 2), np.float16); bad_blobs.append(b)
    b = _dense_blob(); b["arrays"]["M0"] = np.ones((2,), np.float16); bad_blobs.append(b)
    b = _dense_blob(); b["arrays"]["V0"] = np.ones((3, 2, 2), np.float32); bad_blobs.append(b)
    b = _dense_blob(); b["tokens"] = "123"; bad_blobs.append(b)
    b = _dense_blob(); b["tokens"] = [-1, 2, 3]; bad_blobs.append(b)
    b = _dense_blob(8); bad_blobs.append(b)
    for bad in bad_blobs:
        eng, runner = _DenseEng(), None
        runner = _DenseRunner(eng)
        old_ckpt = dict(runner.ckpt)
        with pytest.raises(ValueError):
            kvsave._Dense(runner).state_import(bad)
        assert runner.tokens == [1, 2] and runner.ckpt == old_ckpt
        assert runner.parked_calls == 0 and runner.set_calls == 0
        assert eng.M[0][0] == 1 and eng.Kc[0][0, 0, 0] == 1 and eng.Vc[0][0, 0, 0] == 1


def test_dense_state_import_copy_failure_resets_runner_to_empty_state():
    class _FailKV(object):
        shape = (8, 2, 2)
        dtype = np.dtype(np.float16)

        def __setitem__(self, key, value):
            raise RuntimeError("device copy failed")

    eng = _DenseEng()
    eng.Kc = [_FailKV()]
    runner = _DenseRunner(eng)
    with pytest.raises(RuntimeError, match="device copy failed"):
        kvsave._Dense(runner).state_import(_dense_blob())
    assert eng.resets == 1
    assert runner.tokens == [] and runner.ckpt == {}
    assert runner._turn_saved is None and runner._boundary is None


def test_a_failed_kv_directory_swap_keeps_the_previous_state(tmp_path, monkeypatch):
    store = _store(tmp_path)
    old = _blob()
    assert store.put("session-a", old, "disk") == ["disk"]
    new = {"tokens": [21, 22], "arrays": {"M0": np.full(4, 9, np.float32)}, "meta": {"kind": "test"}}
    real_replace = kvsave.os.replace

    def fail_new(src, dst):
        if "~tmp-" in os.path.basename(os.fspath(src)):
            raise OSError("rename failed")
        return real_replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(kvsave.os, "replace", fail_new)
        with pytest.raises(OSError, match="rename failed"):
            store.put("session-a", new, "disk")
    got, tier = store.get("session-a")
    assert tier == "disk" and got["tokens"] == old["tokens"]
    assert np.array_equal(got["arrays"]["M0"], old["arrays"]["M0"])
    names = os.listdir(tmp_path / "kv")
    assert not any("~tmp-" in name or name.endswith("~old") for name in names), names


def test_store_startup_recovers_a_backup_left_by_a_crash(tmp_path):
    store = _store(tmp_path)
    assert store.put("session-a", _blob(), "disk") == ["disk"]
    root = tmp_path / "kv"
    os.replace(root / "session-a", root / "session-a~old")
    restarted = kvsave.Store(str(root), ram_mb=0, disk_mb=8, log=lambda *a, **k: None)
    got, tier = restarted.get("session-a")
    assert tier == "disk" and got["tokens"] == _blob()["tokens"]
    assert not (root / "session-a~old").exists()


def test_a_key_ending_in_old_is_not_treated_as_a_backup(tmp_path):
    store = _store(tmp_path)
    assert store.put("session.old", _blob(), "disk") == ["disk"]
    restarted = kvsave.Store(str(tmp_path / "kv"), ram_mb=0, disk_mb=8, log=lambda *a, **k: None)
    got, tier = restarted.get("session.old")
    assert tier == "disk" and got["tokens"] == _blob()["tokens"]


def test_kv_routes_keep_disk_io_off_the_engine_thread(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    events = []

    class _Backend(object):
        def state_export(self):
            events.append(("export", threading.current_thread().name))
            return {"tokens": [1, 2, 3], "arrays": {"M0": np.arange(4, dtype=np.float32)},
                    "meta": {"kind": "fake"}}

        def state_import(self, blob):
            events.append(("import", threading.current_thread().name))

    backend = _Backend()
    monkeypatch.setattr(kvsave, "_backend", lambda K: backend)

    class _Eng(object):
        ctx = 16

    class _K(object):
        eng = _Eng()
        variant = "fake"
        pack_id = None
        lock = threading.Lock()

    def err(code, msg, typ="invalid_request_error", headers=None):
        return JSONResponse({"error": {"message": msg, "type": typ}}, status_code=code)

    engine_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fake-engine")
    try:
        app = FastAPI()
        app.state.max_body_bytes = 4096
        S = kvsave.add_routes(app, _K(), {"state_dir": str(tmp_path)}, lambda request: True, err,
                              lambda: engine_pool, log=lambda *a: None)
        store = S.store
        for name in ("put", "get", "drop", "list"):
            real = getattr(store, name)

            def make(method, fn):
                def spy(*a, **k):
                    events.append((method, threading.current_thread().name))
                    return fn(*a, **k)
                return spy

            setattr(store, name, make(name, real))
        with TestClient(app) as client:
            r = client.post("/v1/kv/save", json={"key": "k1", "where": "disk"})
            assert r.status_code == 200, r.text
            saved = r.json()
            assert {"key", "tokens", "bytes", "tiers", "copy_s", "store_s"} <= set(saved)
            assert saved["key"] == "k1" and saved["tiers"] == ["disk"]
            r = client.post("/v1/kv/restore", json={"key": "k1"})
            assert r.status_code == 200, r.text
            restored = r.json()
            assert {"key", "tokens", "from", "read_s", "load_s"} <= set(restored)
            assert restored["from"] == "disk"
            imports_before = sum(1 for name, _ in events if name == "import")
            S.store.ram["bad"] = {"meta": {"fp": S.fp, "tokens": 2}, "tokens": [1], "arrays": {}}
            r = client.post("/v1/kv/restore", json={"key": "bad"})
            assert r.status_code == 400, r.text
            assert sum(1 for name, _ in events if name == "import") == imports_before
            S.store.ram.pop("bad", None)
            r = client.get("/v1/kv")
            assert r.status_code == 200 and "k1" in r.json()["sessions"]
            r = client.delete("/v1/kv/k1")
            assert r.status_code == 200 and r.json()["dropped"] is True
        assert S._io_pool is None
        S.close()
    finally:
        engine_pool.shutdown(wait=True)
    by_name = {}
    for name, thread in events:
        by_name.setdefault(name, set()).add(thread)
    for name in ("put", "get", "list", "drop"):
        assert by_name[name] and all("kindi-kv-io" in t for t in by_name[name]), (name, by_name[name])
    for name in ("export", "import"):
        assert by_name[name] and all("fake-engine" in t for t in by_name[name]), (name, by_name[name])


def test_corrupt_kv_disk_entries_are_rejected_cleanly(tmp_path):
    store = _store(tmp_path)
    root = tmp_path / "kv"
    bad_names = root / "bad-names"
    bad_names.mkdir()
    (bad_names / "meta.json").write_text(json.dumps({"arrays": ["../escape"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid array metadata"):
        store.get("bad-names")
    bad_meta = root / "bad-meta"
    bad_meta.mkdir()
    (bad_meta / "meta.json").write_text("[1, 2]", encoding="utf-8")
    assert store.get("bad-meta") == (None, None)
    truncated = root / "truncated"
    truncated.mkdir()
    (truncated / "meta.json").write_text(json.dumps({"arrays": ["M0"], "tokens": 3}), encoding="utf-8")
    np.save(truncated / "tokens.npy", np.array([1, 2, 3], np.int32))
    (truncated / "a_M0.npy").write_bytes(b"broken npy")
    with pytest.raises(ValueError, match="unreadable"):
        store.get("truncated")
    bad_fields = root / "bad-fields"
    bad_fields.mkdir()
    (bad_fields / "meta.json").write_text(json.dumps(
        {"arrays": [], "tokens": 0, "bytes": "x", "saved": "y", "used": "z"}), encoding="utf-8")
    assert store.get("bad-fields") == (None, None)
    assert "bad-fields" not in store.list()
    assert store.put("good", _blob(), "disk") == ["disk"]
    assert "good" in store.list()


def test_a_backup_only_kv_entry_is_restored_before_a_new_swap(tmp_path, monkeypatch):
    store = _store(tmp_path)
    old = _blob()
    assert store.put("session-a", old, "disk") == ["disk"]
    root = tmp_path / "kv"
    os.replace(root / "session-a", root / "session-a~old")
    new = {"tokens": [21, 22], "arrays": {"M0": np.full(4, 9, np.float32)}, "meta": {"kind": "test"}}
    real_replace = kvsave.os.replace

    def fail_new(src, dst):
        if "~tmp-" in os.path.basename(os.fspath(src)):
            raise OSError("rename failed")
        return real_replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(kvsave.os, "replace", fail_new)
        with pytest.raises(OSError, match="rename failed"):
            store.put("session-a", new, "disk")
    got, tier = store.get("session-a")
    assert tier == "disk" and got["tokens"] == old["tokens"]
    assert not (root / "session-a~old").exists()
    assert store.put("session-a", new, "disk") == ["disk"]
    got, tier = store.get("session-a")
    assert tier == "disk" and got["tokens"] == new["tokens"]


def test_kv_disk_io_does_not_block_engine_work_or_the_event_loop(tmp_path, monkeypatch):
    import asyncio
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    import httpx
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    class _Backend(object):
        def state_export(self):
            return {"tokens": [1, 2, 3], "arrays": {"M0": np.arange(4, dtype=np.float32)},
                    "meta": {"kind": "fake"}}

        def state_import(self, blob):
            pass

    backend = _Backend()
    monkeypatch.setattr(kvsave, "_backend", lambda K: backend)

    class _Eng(object):
        ctx = 16

    class _K(object):
        eng = _Eng()
        variant = "fake"
        pack_id = None
        lock = threading.Lock()

    def err(code, msg, typ="invalid_request_error", headers=None):
        return JSONResponse({"error": {"message": msg, "type": typ}}, status_code=code)

    engine_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fake-engine")
    put_started, put_release = threading.Event(), threading.Event()
    list_started, list_release = threading.Event(), threading.Event()
    S = None
    try:
        app = FastAPI()
        app.state.max_body_bytes = 4096
        S = kvsave.add_routes(app, _K(), {"state_dir": str(tmp_path)}, lambda request: True, err,
                              lambda: engine_pool, log=lambda *a: None)
        store = S.store
        real_put, real_list = store.put, store.list

        def blocked_put(*a, **k):
            put_started.set()
            assert put_release.wait(5), "the test did not release the blocked save"
            return real_put(*a, **k)

        def blocked_list():
            list_started.set()
            assert list_release.wait(5), "the test did not release the blocked list"
            return real_list()

        store.put = blocked_put
        store.list = blocked_list

        async def scenario():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                loop = asyncio.get_running_loop()
                save_task = asyncio.create_task(client.post("/v1/kv/save", json={"key": "k1", "where": "disk"}))
                try:
                    deadline = time.time() + 3
                    while not put_started.is_set() and time.time() < deadline:
                        await asyncio.sleep(0.01)
                    assert put_started.is_set(), "disk save did not start"
                    assert await asyncio.wait_for(
                        loop.run_in_executor(engine_pool, lambda: "engine-alive"), 1) == "engine-alive"
                    put_release.set()
                    response = await asyncio.wait_for(save_task, 5)
                    assert response.status_code == 200, response.text
                    list_task = asyncio.create_task(client.get("/v1/kv"))
                    try:
                        deadline = time.time() + 3
                        while not list_started.is_set() and time.time() < deadline:
                            await asyncio.sleep(0.01)
                        assert list_started.is_set(), "kv list did not start"
                        assert await asyncio.wait_for(
                            loop.run_in_executor(engine_pool, lambda: "engine-alive-2"), 1) == "engine-alive-2"
                        list_release.set()
                        response = await asyncio.wait_for(list_task, 5)
                        assert response.status_code == 200 and "k1" in response.json()["sessions"]
                    finally:
                        list_release.set()
                        if not list_task.done():
                            list_task.cancel()
                            await asyncio.gather(list_task, return_exceptions=True)
                finally:
                    put_release.set()
                    if not save_task.done():
                        save_task.cancel()
                        await asyncio.gather(save_task, return_exceptions=True)

        asyncio.run(scenario())
    finally:
        if S is not None:
            S.close()
        engine_pool.shutdown(wait=True)
    assert S is not None and S._io_pool is None


def test_cpu_decode_state_import_validates_before_mutating():
    from kindi.qwen4exp_gen import CPUDecode

    class _Model(object):
        def __init__(self):
            self.loads = 0
            self.resets = 0
            self.psnap = None
            self.H = 2

        def state_load(self, buf):
            self.loads += 1

        def reset(self):
            self.resets += 1

    obj = CPUDecode.__new__(CPUDecode)
    obj.model = _Model()
    obj.ctx = 8
    obj.history = [1, 2]
    obj.row = object()
    obj._gen = None
    state = np.zeros(4, np.uint8)
    bad = [
        {"meta": {"kind": "fncpu-live"}, "tokens": [1, 2], "arrays": {}},
        {"meta": {"kind": "fncpu-live"}, "arrays": {"state": state}},
        {"meta": {"kind": "fncpu-live"}, "tokens": "12", "arrays": {"state": state}},
        {"meta": {"kind": "fncpu-live"}, "tokens": [1, 2], "arrays": {"state": "bad"}},
        {"meta": {"kind": "fncpu-psnap"}, "tokens": [1, 2],
         "arrays": {"pending": np.zeros((1, 2), np.float32)}},
        {"meta": {"kind": "fncpu-psnap"}, "tokens": [1, 2],
         "arrays": {"state": state, "pending": "bad"}},
        {"meta": {"kind": "fncpu-psnap"}, "tokens": [1, 2],
         "arrays": {"state": state, "pending": np.zeros((1, 2), np.float16)}},
        {"meta": {"kind": "fncpu-psnap"}, "tokens": [1, 2],
         "arrays": {"state": state, "pending": np.zeros((2, 2), np.float32)}},
        {"meta": {"kind": "fncpu-psnap"}, "tokens": [1, 2],
         "arrays": {"state": state, "pending": np.zeros((1, 3), np.float32)}},
        {"meta": {"kind": "other"}, "tokens": [1, 2], "arrays": {}},
        {"meta": {"kind": "fncpu-live"}, "tokens": list(range(8)), "arrays": {"state": state}},
    ]
    for blob in bad:
        with pytest.raises(ValueError):
            obj.state_import(blob)
        assert obj.model.loads == 0 and obj.history == [1, 2] and obj.row is not None
        assert obj.model.psnap is None
    obj.state_import({"meta": {"kind": "fncpu-live"}, "tokens": [3, 4], "arrays": {"state": state}})
    assert obj.model.loads == 1 and obj.history == [3, 4] and obj.row is None
    obj.state_import({"meta": {"kind": "fncpu-psnap"}, "tokens": [5, 6],
                      "arrays": {"state": state}})
    assert obj.model.psnap["tokens"] == [5, 6] and obj.model.psnap["pending"] is None
    assert obj.history == [] and obj.row is None
    pending = np.zeros((1, 2), np.float32)
    obj.state_import({"meta": {"kind": "fncpu-psnap"}, "tokens": [7, 8],
                      "arrays": {"state": state, "pending": pending}})
    assert obj.model.psnap["tokens"] == [7, 8] and obj.model.psnap["pending"] is pending
    assert obj.history == [] and obj.row is None


def test_cpu_decode_snapshot_without_pending_saves_and_restores(tmp_path):
    import threading
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from kindi.qwen4exp_gen import CPUDecode

    class _Model(object):
        def __init__(self):
            self.H = 2
            self.psnap = {"tokens": [5, 6], "state": np.arange(4, dtype=np.uint8), "pending": None}
            self.resets = 0

        def state_load(self, buf):
            pass

        def reset(self):
            self.resets += 1

    obj = CPUDecode.__new__(CPUDecode)
    obj.model = _Model()
    obj.ctx = 8
    obj.history = []
    obj.row = None
    obj._gen = None
    backend = SimpleNamespace(eng=obj, path=None, cpu=True)

    class _K(object):
        eng = obj
        variant = "qwen4exp"
        pack_id = None
        runner = None
        nanbeige = backend
        lock = threading.Lock()

    def err(code, msg, typ="invalid_request_error", headers=None):
        return JSONResponse({"error": {"message": msg, "type": typ}}, status_code=code)

    exported = obj.state_export()
    assert exported["meta"]["kind"] == "fncpu-psnap"
    assert set(exported["arrays"]) == {"state"}
    kvsave.Sessions._validate_blob(exported)
    assert kvsave._nbytes(exported) == 4 + 4 * 2

    app = FastAPI()
    app.state.max_body_bytes = 4096
    S = kvsave.add_routes(app, _K(), {"state_dir": str(tmp_path)}, lambda request: True, err,
                          lambda: None, log=lambda *a: None)
    try:
        with TestClient(app) as client:
            r = client.post("/v1/kv/save", json={"key": "cpu", "where": "disk"})
            assert r.status_code == 200, r.text
            assert r.json()["tiers"] == ["disk"] and r.json()["tokens"] == 2
            obj.model.psnap = None
            r = client.post("/v1/kv/restore", json={"key": "cpu"})
            assert r.status_code == 200, r.text
            assert r.json()["tokens"] == 2 and r.json()["from"] == "disk"
        assert obj.model.psnap["tokens"] == [5, 6]
        assert obj.model.psnap["pending"] is None
        assert np.array_equal(obj.model.psnap["state"], np.arange(4, dtype=np.uint8))
        assert obj.history == [] and obj.row is None
        assert S._io_pool is None
    finally:
        S.close()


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
        for bad in ("bad", True, None, [1], -1, 1.5, 99):
            for path in ("/v1/kv/save", "/v1/kv/restore"):
                r = client.post(path, json={"key": "ok", "slot": bad})
                assert r.status_code == 400, (path, bad, r.text)
                assert "slot" in r.json()["error"]["message"]
        r = client.get("/v1/kv")
        assert r.status_code == 200 and r.json()["sessions"] == {}


def test_windows_lock_retries_while_another_holder_has_the_byte(tmp_path, monkeypatch):
    """The Windows lock loop retries contention instead of giving up after LK_LOCK's timeout."""
    import errno
    import sys

    from kindi import statefile

    fd = os.open(tmp_path / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    modes, delays = [], []

    class FakeMsvcrt(object):
        LK_NBLCK = 2
        LK_UNLCK = 0

        @staticmethod
        def locking(fd_, mode, count):
            modes.append(mode)
            if len(modes) < 3:
                raise OSError(errno.EACCES, "byte is locked")

    monkeypatch.setitem(sys.modules, "msvcrt", FakeMsvcrt)
    monkeypatch.setattr(statefile.time, "sleep", delays.append)
    try:
        statefile._lock_fd_windows(fd)
    finally:
        os.close(fd)
    assert modes == [FakeMsvcrt.LK_NBLCK] * 3
    assert len(delays) == 2 and all(d > 0 for d in delays)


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
