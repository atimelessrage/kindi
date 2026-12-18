"""Prompt-cache decisions that need no engine: prefix matching, spacing, parking, eviction,
and the saved-opening K/V restore path."""
import contextlib
import json
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from kindi import cache
from kindi.cache import Runner, _lcp


def bare_runner():
    """A Runner without __init__: only the attributes the decision under test reads."""
    return Runner.__new__(Runner)


def test_longest_common_prefix():
    assert _lcp([], []) == 0
    assert _lcp([1, 2, 3], [1, 2, 9]) == 2
    assert _lcp([1, 2], [1, 2, 3]) == 2
    assert _lcp([9], [1]) == 0


def test_dense_checkpoint_spacing():
    r = bare_runner()
    r.dense, r.dense_limit = 256, 1024
    assert r._dense(0)
    assert r._dense(256)
    assert not r._dense(300)
    assert not r._dense(1024)          # at the limit and above: only the evenly spaced checkpoints
    r.dense = 0
    assert not r._dense(256)


def test_short_conversations_are_not_parked():
    r = bare_runner()
    r.tokens, r.prefix_min, r.park_max = [0] * 511, 512, 3
    r._park()
    assert not hasattr(r, "parked")    # returned before touching any other cache state


def test_parking_disabled_keeps_the_active_conversation():
    r = bare_runner()
    r.tokens, r.prefix_min, r.park_max = [0] * 2048, 512, 0
    r._park()
    assert not hasattr(r, "parked")


def test_enforce_drops_the_oldest_checkpoints_first():
    r = bare_runner()
    r.ckpt = {100: object(), 200: object(), 300: object(), 400: object()}
    r.parked, r.keep_pos = [], []
    r.state_bytes, r.budget = 10, 25
    r.log = lambda *a, **k: None
    r._enforce()
    assert sorted(r.ckpt) == [300, 400]


def test_enforce_never_drops_an_opening_checkpoint():
    r = bare_runner()
    r.ckpt = {100: object(), 200: object(), 300: object(), 400: object()}
    r.parked, r.keep_pos = [], [100]
    r.state_bytes, r.budget = 10, 25
    r.log = lambda *a, **k: None
    r._enforce()
    assert 100 in r.ckpt
    assert len(r.ckpt) == 3            # the 3 newest are kept when nothing else can go


def test_arithmetic_fingerprint_includes_new_compiled_kernels(tmp_path):
    (tmp_path / "new_kernel.cu").write_text("// kernel\n", encoding="utf-8")
    (tmp_path / "new_kernel.c").write_text("/* kernel */\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("not arithmetic\n", encoding="utf-8")
    files = cache._arith_files(str(tmp_path))
    assert "new_kernel.cu" in files and "new_kernel.c" in files
    assert "notes.txt" not in files
    assert "engine.py" in files and "spec.py" in files


class _CupyLikeKv(object):
    """A CuPy-like K/V array: ``.set`` is the in-place path; plain assignment is not."""

    def __init__(self, shape, fill):
        self.data = np.full(shape, fill, dtype=np.float16)
        self.set_calls = 0

    @property
    def shape(self):
        return self.data.shape

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def nbytes(self):
        return self.data.nbytes

    def __getitem__(self, key):
        return _CupyLikeKvSlice(self, key)

    def __setitem__(self, key, value):
        raise AssertionError("Openings.load used a plain CuPy assignment; use _to_dev/.set")

    def set(self, value):
        self.data[...] = value


class _CupyLikeKvSlice(object):
    def __init__(self, parent, key):
        self.parent, self.key = parent, key

    def get(self):
        return self.parent.data[self.key].copy()

    def set(self, value):
        self.parent.data[self.key] = value
        self.parent.set_calls += 1


class _FakeOpeningEngine(object):
    def __init__(self, ctx=8):
        self.ctx = ctx
        self.M = [np.array([1], dtype=np.float32)]
        self.conv = [np.array([2], dtype=np.float32)]
        self.Kc = [_CupyLikeKv((ctx, 2, 2), 3)]
        self.Vc = [_CupyLikeKv((ctx, 2, 2), 4)]


def _attach_state_guard(eng):
    state = {"depth": 0, "max": 0}

    @contextlib.contextmanager
    def state_guard():
        state["depth"] += 1
        state["max"] = max(state["max"], state["depth"])
        try:
            yield
        finally:
            state["depth"] -= 1

    eng.state_guard = state_guard
    return state


def _track_guard_depth(monkeypatch, state):
    seen = []

    def tracked(fn):
        def wrapper(*a, **k):
            seen.append(state["depth"])
            return fn(*a, **k)
        return wrapper

    monkeypatch.setattr(cache, "_set_host", tracked(cache._set_host))
    monkeypatch.setattr(cache, "_to_dev", tracked(cache._to_dev))
    return seen


def test_saved_opening_load_holds_the_slot_state_guard(tmp_path, monkeypatch):
    eng = _FakeOpeningEngine()
    state = _attach_state_guard(eng)
    hooks = []
    eng.begin_restore = lambda: hooks.append(("begin", state["depth"]))
    eng.state_restored = lambda n=None: hooks.append(("restored", state["depth"], n))
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    seen = _track_guard_depth(monkeypatch, state)
    p, Ms, Cs = openings.load(openings.key_of(tokens), eng=eng)
    assert p == 3 and Ms[0][0] == 7 and Cs[0][0] == 8
    assert seen == [1, 1, 1, 1] and state == {"depth": 0, "max": 1}
    assert hooks == [("begin", 1), ("restored", 1, 3)]


def test_saved_opening_load_failure_runs_restore_failed_inside_the_guard(tmp_path, monkeypatch):
    eng = _FakeOpeningEngine()
    state = _attach_state_guard(eng)
    failed = []
    eng.restore_failed = lambda: failed.append(state["depth"])
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])

    def fail_copy(dst, pos, src):
        raise RuntimeError("K/V copy failed")

    monkeypatch.setattr(cache, "_to_dev", fail_copy)
    with pytest.raises(RuntimeError, match="K/V copy failed"):
        openings.load(openings.key_of(tokens), eng=eng)
    assert failed == [1] and state["depth"] == 0


def test_saved_turn_load_holds_the_slot_state_guard(tmp_path, monkeypatch):
    eng = SimpleNamespace(
        ctx=8,
        M=[np.zeros((1, 1), dtype=np.float32)], conv=[np.zeros((1, 1), dtype=np.float32)],
        Kc=[np.zeros((8, 2), dtype=np.float32)], Vc=[np.zeros((8, 2), dtype=np.float32)])
    state = _attach_state_guard(eng)
    turns = cache.Turns(eng, str(tmp_path / "turns"), keep=4, disk_mb=8, log=lambda *a, **k: None)
    turns.B = 4
    tokens = [1, 2, 3]
    try:
        assert turns.capture(tokens) is True and turns.wait(5.0) is True
        for a in eng.Kc + eng.Vc:
            a[:] = -1
        eng.M[0][:] = -2
        eng.conv[0][:] = -3
        seen = _track_guard_depth(monkeypatch, state)
        p, Ms, Cs = turns.load(turns.key_of(tokens), eng=eng)
        assert p == 3 and Ms[0].shape == (1, 1) and Cs[0].shape == (1, 1)
        assert seen == [1, 1, 1, 1] and state == {"depth": 0, "max": 1}
    finally:
        turns.close(5.0)


def test_runner_state_restores_hold_the_slot_state_guard(monkeypatch):
    r = bare_runner()
    eng = SimpleNamespace(
        ctx=8,
        M=[np.zeros((1, 1), dtype=np.float32)], conv=[np.zeros((1, 1), dtype=np.float32)],
        Kc=[np.zeros((8, 2), dtype=np.float32)], Vc=[np.zeros((8, 2), dtype=np.float32)])
    state = _attach_state_guard(eng)
    r.eng, r.slot, r.log = eng, None, lambda *a, **k: None
    seen = _track_guard_depth(monkeypatch, state)
    r._set_state([np.array([[5.0]], dtype=np.float32)], [np.array([[6.0]], dtype=np.float32)], n=1)
    assert eng.M[0][0, 0] == 5.0 and eng.conv[0][0, 0] == 6.0
    assert seen == [1, 1] and state == {"depth": 0, "max": 1}
    r.parked = [{
        "tokens": [1, 2],
        "end": ([np.array([[7.0]], dtype=np.float32)], [np.array([[8.0]], dtype=np.float32)]),
        "ckpt": {}, "block_keys": (),
        "tail": (("K", [np.full((2, 2), 9.0, dtype=np.float32)]),
                 ("V", [np.full((2, 2), 10.0, dtype=np.float32)])),
    }]
    r.tokens, r.ckpt, r._kv_blocks = [], {}, {}
    seen.clear()
    r._unpark(0, 2)
    assert eng.M[0][0, 0] == 7.0 and eng.conv[0][0, 0] == 8.0
    assert np.all(eng.Kc[0][:2] == 9.0) and np.all(eng.Vc[0][:2] == 10.0)
    assert seen == [1, 1, 1, 1] and state == {"depth": 0, "max": 1}


def test_saved_opening_restores_kv_prefix_through_the_cupy_set_path(tmp_path):
    """The disk restore must use CuPy's in-place ``.set`` path for K/V, not ``dst[:p] = host``.

    A plain CuPy assignment from a NumPy array takes a different path and previously left the K/V
    wrong on the real GPU path.  The fake array rejects that assignment, so this test fails if
    ``Openings.load`` regresses while remaining GPU-free.
    """
    eng = _FakeOpeningEngine()
    log = []
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, log.append)
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])

    for a in eng.Kc + eng.Vc:
        a.data.fill(-1)
    p, Ms, Cs = openings.load(openings.key_of(tokens))

    assert p == 3
    assert Ms[0][0] == 7 and Cs[0][0] == 8
    np.testing.assert_array_equal(eng.Kc[0].data[:p], np.full((p, 2, 2), 3, dtype=np.float16))
    np.testing.assert_array_equal(eng.Vc[0].data[:p], np.full((p, 2, 2), 4, dtype=np.float16))
    assert np.all(eng.Kc[0].data[p:] == -1) and np.all(eng.Vc[0].data[p:] == -1)
    assert eng.Kc[0].set_calls == 1 and eng.Vc[0].set_calls == 1


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits")
def test_saved_openings_and_their_files_are_private(tmp_path):
    """Prompt tokens and K/V state must not be readable by other local users."""
    import stat

    eng = _FakeOpeningEngine()
    root = tmp_path / "openings"
    openings = cache.Openings(eng, str(root), 4, lambda *a: None)
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    openings.save([11, 12, 13], [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    entry = root / openings.key_of([11, 12, 13])
    assert stat.S_IMODE(entry.stat().st_mode) == 0o700
    for name in ("state.npz", "tokens.npy", "meta.json"):
        assert stat.S_IMODE((entry / name).stat().st_mode) == 0o600


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits")
def test_saved_turns_and_their_kv_blocks_are_private(tmp_path):
    """A saved turn holds prompt tokens and K/V rows; only this user may read them."""
    import stat

    eng = SimpleNamespace(ctx=64, Kc=[np.zeros((64, 2), np.float32)], Vc=[np.zeros((64, 2), np.float32)],
                          M=[np.zeros(2, np.float32)], conv=[np.zeros(2, np.float32)])
    root = tmp_path / "turns"
    turns = cache.Turns(eng, str(root), keep=4, disk_mb=8, log=lambda *a, **k: None)
    turns.B = 4                                   # one full block plus a tail, without 1,024 tokens
    tokens = list(range(6))
    assert turns.capture(tokens) is True
    assert turns.wait(5.0) is True
    entry = root / "turns" / turns.key_of(tokens)

    for path in (root, root / "blocks", root / "turns", entry):
        assert stat.S_IMODE(path.stat().st_mode) == 0o700, path
    for name in ("state.npz", "tail.npz", "tokens.npy", "meta.json"):
        assert stat.S_IMODE((entry / name).stat().st_mode) == 0o600, name
    blocks = list((root / "blocks").glob("*.npz"))
    assert blocks, "the turn wrote no K/V block"
    for path in blocks:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, path


def test_turn_writes_mark_the_state_and_kv_blocks_private(tmp_path, monkeypatch):
    """The block file is written outside the turn directory, so it needs its own private mode.

    This half runs on every platform: it checks the paths `Turns._write` marks, while the
    POSIX test above checks the mode bits that result.
    """
    marked = []
    monkeypatch.setattr(cache, "_private_file", lambda path: marked.append(os.fspath(path)))
    eng = SimpleNamespace(ctx=64, Kc=[np.zeros((64, 2), np.float32)], Vc=[np.zeros((64, 2), np.float32)],
                          M=[np.zeros(2, np.float32)], conv=[np.zeros(2, np.float32)])
    turns = cache.Turns(eng, str(tmp_path / "turns"), keep=4, disk_mb=8, log=lambda *a, **k: None)
    turns.B = 4
    tokens = list(range(6))
    assert turns.capture(tokens) is True
    assert turns.wait(5.0) is True

    names = {os.path.basename(path) for path in marked}
    assert {"state.npz", "tail.npz", "tokens.npy", "meta.json"} <= names, names
    assert any(os.path.basename(path).endswith(".tmp.npz") and "blocks" in path for path in marked), marked


def test_a_background_opening_save_finishes_and_can_be_loaded(tmp_path):
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    tokens = [21, 22, 23]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)],
                  background=True)
    assert openings.has(tokens)
    assert openings.wait(5)
    p, Ms, Cs = openings.load(openings.key_of(tokens))
    assert p == 3 and Ms[0][0] == 7 and Cs[0][0] == 8


def test_kindi_close_drains_a_pending_background_opening_save(tmp_path, monkeypatch):
    """A graceful stop must wait for the opening writer thread, not only the turn writer.

    `save(background=True)` takes the host snapshot on the request thread and then
    writes on a daemon thread.  Without the close-time `openings.wait`, a SIGINT path
    kills that daemon thread mid-write and the opening never reaches disk.
    """
    from kindi import server

    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    tokens = [31, 32, 33]
    started, release = threading.Event(), threading.Event()
    real_savez = cache.np.savez

    def blocked_savez(path, **arrays):
        started.set()
        assert release.wait(5), "the test did not release the opening writer"
        return real_savez(path, **arrays)

    monkeypatch.setattr(cache.np, "savez", blocked_savez)
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)],
                  background=True)
    assert started.wait(2)
    entry = os.path.join(openings.root, openings.key_of(tokens))
    assert not os.path.exists(entry)                    # the write is still in flight

    waited = threading.Event()
    real_wait = openings.wait

    def spy_wait(timeout=None):
        waited.set()
        return real_wait(timeout)

    openings.wait = spy_wait
    kv_closed = []
    turns = SimpleNamespace(wait=lambda timeout=None: True)
    obj = SimpleNamespace(eng=None, runner=SimpleNamespace(turns=turns, openings=openings),
                          kv_sessions=SimpleNamespace(close=lambda: kv_closed.append(True)))
    closer = threading.Thread(target=server.Kindi.close, args=(obj,))
    closer.start()
    try:
        assert waited.wait(2), "close did not call openings.wait"
        assert closer.is_alive(), "close returned before the pending opening save drained"
        assert not os.path.exists(entry)
    finally:
        release.set()
    closer.join(5)
    assert not closer.is_alive()
    assert os.path.isdir(entry)                         # the drained save reached disk
    assert openings.wait(5)
    p, Ms, Cs = openings.load(openings.key_of(tokens))
    assert p == 3 and Ms[0][0] == 7 and Cs[0][0] == 8
    assert obj.runner is None
    assert kv_closed == [True] and obj.kv_sessions is None
    assert openings._writer_thread is None


def test_close_waits_for_an_inflight_host_snapshot_and_drains_it(tmp_path, monkeypatch):
    """Close must not stop the writer while a background save is still copying engine state."""
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    tokens = [51, 52, 53]
    entered, release = threading.Event(), threading.Event()
    real_host = openings._host_arrays

    def slow_host(*args):
        entered.set()
        assert release.wait(5), "the test did not release the host snapshot"
        return real_host(*args)

    monkeypatch.setattr(openings, "_host_arrays", slow_host)
    saver = threading.Thread(target=lambda: openings.save(
        tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)], background=True))
    saver.start()
    assert entered.wait(2), "the host snapshot did not start"
    wait_entered, results = threading.Event(), []
    real_wait = openings.wait

    def spy_wait(timeout=None):
        wait_entered.set()
        return real_wait(timeout)

    monkeypatch.setattr(openings, "wait", spy_wait)
    closer = threading.Thread(target=lambda: results.append(openings.close(5)))
    closer.start()
    assert wait_entered.wait(2), "close did not enter wait"
    assert closer.is_alive(), "close did not wait for the in-flight host snapshot"
    entry = os.path.join(openings.root, openings.key_of(tokens))
    assert not os.path.exists(entry)
    release.set()
    saver.join(5)
    closer.join(5)
    assert not saver.is_alive() and not closer.is_alive()
    assert results == [True]
    assert os.path.isdir(entry)
    assert openings._writer_thread is None and openings._preparing == 0
    with openings._pending_lock:
        assert not openings._pending and openings._pending_bytes == 0
    p, Ms, Cs = openings.load(openings.key_of(tokens))
    assert p == 3 and Ms[0][0] == 7 and Cs[0][0] == 8


def test_close_keeps_an_idle_writer_alive_for_an_admitted_host_snapshot(tmp_path, monkeypatch):
    """An idle writer must not exit on close() before an admitted snapshot reaches the queue."""
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    first = [61, 62, 63]
    openings.save(first, [np.array([1], dtype=np.float32)], [np.array([2], dtype=np.float32)], background=True)
    assert openings.wait(5)
    writer = openings._writer_thread
    assert writer is not None and writer.is_alive()
    second = [71, 72, 73]
    entered, release = threading.Event(), threading.Event()
    real_host = openings._host_arrays

    def slow_host(*args):
        entered.set()
        assert release.wait(5), "the test did not release the host snapshot"
        return real_host(*args)

    monkeypatch.setattr(openings, "_host_arrays", slow_host)
    saver = threading.Thread(target=lambda: openings.save(
        second, [np.array([9], dtype=np.float32)], [np.array([10], dtype=np.float32)], background=True))
    saver.start()
    assert entered.wait(2), "the second host snapshot did not start"
    wait_entered, results = threading.Event(), []
    real_wait = openings.wait

    def spy_wait(timeout=None):
        wait_entered.set()
        return real_wait(timeout)

    monkeypatch.setattr(openings, "wait", spy_wait)
    closer = threading.Thread(target=lambda: results.append(openings.close(5)))
    closer.start()
    assert wait_entered.wait(2), "close did not enter wait"
    release.set()
    saver.join(5)
    closer.join(5)
    assert not saver.is_alive() and not closer.is_alive()
    assert results == [True]
    p, Ms, Cs = openings.load(openings.key_of(second))
    assert p == 3 and Ms[0][0] == 9 and Cs[0][0] == 10
    assert openings._writer_thread is None


def test_kindi_close_does_not_release_the_engine_during_a_host_snapshot_timeout(tmp_path, monkeypatch):
    from kindi import server

    monkeypatch.setattr(server, "CLOSE_TURN_WAIT_S", 0.05)
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    entered, release = threading.Event(), threading.Event()
    real_host = openings._host_arrays

    def slow_host(*args):
        entered.set()
        assert release.wait(5), "the test did not release the host snapshot"
        return real_host(*args)

    monkeypatch.setattr(openings, "_host_arrays", slow_host)
    saver = threading.Thread(target=lambda: openings.save(
        [81, 82, 83], [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)], background=True))
    saver.start()
    assert entered.wait(2), "the host snapshot did not start"
    closed, kv_closed = [], []

    class _Eng(object):
        def close(self):
            closed.append(True)

    obj = SimpleNamespace(eng=_Eng(),
                          runner=SimpleNamespace(turns=SimpleNamespace(wait=lambda timeout=None: True),
                                                 openings=openings),
                          kv_sessions=SimpleNamespace(close=lambda: kv_closed.append(True)),
                          log=lambda *a: None)
    closer = threading.Thread(target=server.Kindi.close, args=(obj,))
    closer.start()
    closer.join(5)
    assert not closer.is_alive()
    assert not closed, "engine closed while a host snapshot still holds its buffers"
    assert obj.runner is not None and obj.eng is not None
    assert kv_closed == []
    release.set()
    saver.join(5)
    assert openings.wait(5)
    assert openings.close(5)
    assert os.path.isdir(os.path.join(openings.root, openings.key_of([81, 82, 83])))


def test_opening_writer_close_stops_thread_and_releases_engine(tmp_path):
    import gc
    import weakref

    eng = _FakeOpeningEngine()
    ref = weakref.ref(eng)
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    tokens = [41, 42, 43]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)],
                  background=True)
    assert openings.wait(5)
    thread = openings._writer_thread
    assert thread is not None and thread.is_alive()
    assert openings.close(5)
    assert not thread.is_alive()
    assert openings._writer_thread is None
    del thread, openings, eng
    gc.collect()
    assert ref() is None


def test_an_opening_background_save_burst_uses_one_bounded_writer(tmp_path, monkeypatch):
    """A burst of background saves must not start one thread or keep every snapshot per save."""
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    existing_writers = [t for t in threading.enumerate() if t.name == "kindi-opening-writer"]
    first_started, release = threading.Event(), threading.Event()
    real_write = openings._write_arrays
    calls, threads_used = [], set()

    def slow_write(*args):
        calls.append(args[1])
        threads_used.add(threading.current_thread().name)
        if len(calls) == 1:
            first_started.set()
            assert release.wait(5), "the test did not release the opening writer"
        return real_write(*args)

    monkeypatch.setattr(openings, "_write_arrays", slow_write)
    tokens_list = [[100 + i, 101 + i, 102 + i] for i in range(6)]
    for i, tokens in enumerate(tokens_list):
        openings.save(tokens, [np.array([i], dtype=np.float32)], [np.array([i + 1], dtype=np.float32)],
                      background=True)
    assert first_started.wait(2), "the opening writer did not start"
    deadline = time.time() + 2
    while time.time() < deadline:
        with openings._cv:
            if openings._busy and len(openings._queue) == openings.MAX_QUEUED:
                break
        time.sleep(0.01)
    with openings._cv:
        assert openings._busy
        assert len(openings._queue) <= openings.MAX_QUEUED
    with openings._pending_lock:
        assert 0 < len(openings._pending) <= openings.MAX_QUEUED + 1
    assert not hasattr(openings, "_threads")
    release.set()
    assert openings.wait(5)
    with openings._pending_lock:
        assert not openings._pending and openings._pending_bytes == 0
    with openings._cv:
        assert not openings._queue and not openings._busy
    assert len(calls) <= openings.MAX_QUEUED + 1
    assert threads_used == {"kindi-opening-writer"}
    assert len(openings.entries) <= openings.MAX_QUEUED + 1
    after_writers = [t for t in threading.enumerate() if t.name == "kindi-opening-writer"]
    assert len(after_writers) <= len(existing_writers) + 1


def test_queued_opening_snapshot_bytes_count_against_the_host_ram_budget(tmp_path, monkeypatch):
    from kindi import hostram

    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    Ms, Cs = [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)]
    need = openings._snapshot_need(3, Ms, Cs)
    monkeypatch.setattr(hostram, "available", lambda: 3 * need)
    started, release = threading.Event(), threading.Event()
    real_write = openings._write_arrays

    def blocked_write(*args):
        started.set()
        assert release.wait(5), "the test did not release the opening writer"
        return real_write(*args)

    monkeypatch.setattr(openings, "_write_arrays", blocked_write)
    first = [11, 12, 13]
    second = [21, 22, 23]
    openings.save(first, Ms, Cs, background=True)
    assert started.wait(2), "the opening writer did not start"
    openings.save(second, Ms, Cs, background=True)
    assert openings.has(first) and not openings.has(second)
    assert openings.save_failures == 1
    release.set()
    assert openings.wait(5)
    p, loaded_Ms, loaded_Cs = openings.load(openings.key_of(first))
    assert p == 3 and loaded_Ms[0][0] == 7 and loaded_Cs[0][0] == 8


def test_a_saved_opening_load_cannot_race_a_gc_that_removes_it(tmp_path, monkeypatch):
    """`Openings.load` holds the cache lock while it reads an entry's files.

    A save adds its entry and then calls `_gc()`, which can remove an older entry: its
    index row and its directory.  A load that reads the index just before that GC and
    state.npz just after it fails with FileNotFoundError.  Pausing the load between the
    two reads used to make that window deterministic; with the lock the save waits.
    """
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 1, lambda *a: None)
    old = [11, 12, 13]
    openings.save(old, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    old_key = openings.key_of(old)
    started, release = threading.Event(), threading.Event()
    real_load = np.load

    def blocked_load(path, *args, **kwargs):
        if os.path.basename(str(path)) == "state.npz" and not started.is_set():
            started.set()
            assert release.wait(5), "the test did not release the opening reader"
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(cache.np, "load", blocked_load)
    loaded, errors = [], []

    def read_old():
        try:
            loaded.append(openings.load(old_key))
        except BaseException as e:       # noqa: BLE001 - the assertion below reports it
            errors.append(e)

    reader = threading.Thread(target=read_old)
    reader.start()
    assert started.wait(2)                            # the reader holds the cache lock here

    new = [21, 22, 23]
    saver = threading.Thread(target=lambda: openings.save(
        new, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)]))
    saver.start()
    try:
        saver.join(0.2)
        assert saver.is_alive(), "the save ran while the load held the cache lock"
        assert os.path.isdir(os.path.join(openings.root, old_key))
    finally:
        release.set()
    reader.join(5)
    saver.join(5)
    assert not errors, errors
    assert loaded[0][0] == 3
    assert not os.path.exists(os.path.join(openings.root, old_key))   # GC ran after the load
    assert openings.key_of(new) in openings.entries and old_key not in openings.entries


def test_loading_a_saved_opening_does_not_fsync_its_recency_stamp(tmp_path, monkeypatch):
    """A cache hit must not add a disk flush just to update `used`."""
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])

    def no_fsync(fd):
        raise AssertionError("opening load fsynced a recency stamp")

    monkeypatch.setattr(cache.os, "fsync", no_fsync)
    assert openings.load(openings.key_of(tokens))[0] == 3


def test_the_opening_byte_budget_drops_the_oldest_entry(tmp_path, monkeypatch):
    """Eight long openings can be far more than a small disk budget; count bytes too."""
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 8, lambda *a: None)
    openings.limit = 100
    monkeypatch.setattr(cache, "_dir_bytes", lambda path: 80)
    openings.save([1], [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    openings.save([2], [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    assert len(openings.entries) == 1
    assert openings.has([2]) and not openings.has([1])


def test_saved_opening_save_refuses_a_copy_that_does_not_fit_host_ram(monkeypatch, tmp_path):
    """The opening path had no host-RAM guard; a long context could OOM the container."""
    from kindi import hostram

    eng = _FakeOpeningEngine(ctx=8)
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    monkeypatch.setattr(hostram, "available", lambda: 1)
    openings.save([1, 2, 3], [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    assert openings.save_failures == 1
    assert openings.entries == {}


def test_a_saved_opening_fsyncs_its_data_before_publishing(tmp_path, monkeypatch):
    """meta.json was durable; state/tokens could reach the rename without a flush (HIF-3)."""
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    calls = []
    real_fsync = cache.os.fsync

    def count(fd):
        calls.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(cache.os, "fsync", count)
    openings.save([1, 2, 3], [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    assert len(calls) >= 3          # state.npz, tokens.npy and meta.json
    assert openings.load(openings.key_of([1, 2, 3]))[0] == 3


def test_an_opening_save_that_cannot_lock_is_skipped(monkeypatch, tmp_path):
    """A lock timeout/read-only root is a cache miss, not an exception on the request path."""
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)

    @contextlib.contextmanager
    def fail(root):
        raise OSError("lock unavailable")
        yield

    monkeypatch.setattr(cache, "_cache_lock", fail)
    openings.save([1, 2, 3], [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    assert openings.save_failures == 1
    assert openings.entries == {}


def test_saved_opening_save_failure_is_counted(monkeypatch, tmp_path):
    def fail_savez(*args, **kwargs):
        raise RuntimeError("disk full")

    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    monkeypatch.setattr(cache.np, "savez", fail_savez)
    openings.save([1, 2], [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    assert openings.save_failures == 1
    assert openings.entries == {}


def test_saved_opening_save_leaves_no_temporary_directory(tmp_path):
    """An entry is built in `<key>.tmp` and renamed into place, so the startup scan never sees a
    directory that is still being written."""
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    key = openings.key_of(tokens)
    assert os.listdir(openings.root) == [key]
    with open(os.path.join(openings.root, key, "meta.json"), encoding="utf-8") as handle:
        assert json.load(handle)["p"] == 3


def test_a_json_write_keeps_the_old_file_when_the_new_one_cannot_finish(monkeypatch, tmp_path):
    """`meta.json` decides whether a saved opening exists: a write that dies half-way must leave the
    previous one readable, not a truncated file the startup scan drops (and not a stray .tmp)."""
    target = tmp_path / "meta.json"
    target.write_text('{"p": 3}', encoding="utf-8")

    def half_then_fail(obj, handle):
        handle.write('{"p": ')
        raise RuntimeError("disk full")

    monkeypatch.setattr(cache.json, "dump", half_then_fail)
    with pytest.raises(RuntimeError):
        cache._dump_json(str(target), {"p": 4})
    with open(target, encoding="utf-8") as handle:
        assert json.load(handle) == {"p": 3}
    assert os.listdir(tmp_path) == ["meta.json"]


def test_a_save_is_never_visible_under_its_final_name_until_complete(monkeypatch, tmp_path):
    """`save` used to write straight into the final directory, so a crash after `np.savez` left a
    `state.npz` with no `meta.json`: an entry the scan skips and nothing ever deletes. Writing
    into `<key>.tmp` and renaming it is what makes a partial entry unobservable from outside."""
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    keys, real_savez = [], cache.np.savez

    def check_then_save(path_real, **arrays):
        keys.append(os.path.basename(os.path.dirname(path_real)))
        assert keys[-1].endswith(".tmp"), keys      # still aside, under no final name
        assert not os.path.exists(os.path.join(openings.root, keys[-1][:-4])), keys
        return real_savez(path_real, **arrays)

    monkeypatch.setattr(cache.np, "savez", check_then_save)
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    assert keys and keys[0] == openings.key_of(tokens) + ".tmp"
    assert os.listdir(openings.root) == [openings.key_of(tokens)]


def test_a_save_that_dies_before_the_rename_leaves_nothing_behind(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise RuntimeError("disk full")

    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    monkeypatch.setattr(cache, "_dump_json", fail)
    openings.save([1, 2], [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    assert openings.save_failures == 1 and openings.entries == {}
    assert os.listdir(openings.root) == []


def test_an_opening_left_half_written_by_a_crash_is_removed_at_startup(tmp_path):
    root = tmp_path / "openings"
    half = root / "deadbeef.tmp"
    half.mkdir(parents=True)
    (half / "state.npz").write_bytes(b"PK\x03\x04 truncated")
    openings = cache.Openings(_FakeOpeningEngine(), str(root), 4, lambda *a: None)
    assert openings.entries == {}
    assert not half.exists()          # skipped as an entry, but also reclaimed: otherwise it is disk nobody frees


def test_startup_scan_waits_for_a_live_cache_writer(tmp_path):
    """The startup `.tmp` purge is not allowed to delete a save that is still being written."""
    root = tmp_path / "openings"
    root.mkdir()
    live = root / "live.tmp"
    live.mkdir()
    (live / "state.npz").write_bytes(b"still being written")
    started, finished, errors = threading.Event(), threading.Event(), []

    def construct():
        started.set()
        try:
            cache.Openings(_FakeOpeningEngine(), str(root), 4, lambda *a: None)
        except BaseException as e:       # noqa: BLE001 - the assertion below reports it
            errors.append(e)
        finally:
            finished.set()

    with cache._cache_lock(root):
        thread = threading.Thread(target=construct)
        thread.start()
        assert started.wait(2)
        assert not finished.wait(0.2), "startup scan did not wait for the cache writer lock"
        assert live.exists()
    assert finished.wait(5)
    thread.join(5)
    assert not errors, errors
    assert not live.exists()


def test_metadata_writes_use_distinct_temporary_paths(tmp_path, monkeypatch):
    """Two metadata writes must not share `meta.json.tmp` and remove each other's file."""
    target = tmp_path / "meta.json"
    first_started, release_first, seen = threading.Event(), threading.Event(), []
    real_dump = cache.json.dump

    def blocking_dump(obj, handle):
        seen.append(os.path.basename(handle.name))
        if len(seen) == 1:
            first_started.set()
            assert release_first.wait(5)
        return real_dump(obj, handle)

    monkeypatch.setattr(cache.json, "dump", blocking_dump)
    first = threading.Thread(target=cache._dump_json, args=(str(target), {"p": 1}))
    first.start()
    assert first_started.wait(2)
    cache._dump_json(str(target), {"p": 2})
    release_first.set()
    first.join(5)
    assert not first.is_alive()
    assert len(seen) == 2 and seen[0] != seen[1], seen
    assert all(name.endswith(".tmp") and name != "meta.json.tmp" for name in seen), seen
    assert json.loads(target.read_text(encoding="utf-8"))["p"] in (1, 2)
    assert [name for name in os.listdir(tmp_path) if name.endswith(".tmp")] == []


def _rewrite_opening_state(openings, key, mutate):
    path = os.path.join(openings.root, key, "state.npz")
    with np.load(path) as z:
        arrays = {name: z[name] for name in z.files}
    mutate(arrays)
    np.savez(path, **arrays)


def test_saved_opening_load_rejects_a_shape_mismatch_without_copying_state(tmp_path):
    eng = _FakeOpeningEngine()
    log = []
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, log.append)
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    key = openings.key_of(tokens)
    _rewrite_opening_state(openings, key,
                           lambda a: a.update(K0=np.zeros((2, 2, 2), dtype=np.float16)))

    with pytest.raises(ValueError, match="K0 shape"):
        openings.load(key)

    assert eng.M[0][0] == 1 and eng.conv[0][0] == 2
    assert eng.Kc[0].set_calls == 0 and eng.Vc[0].set_calls == 0


def test_saved_opening_load_rejects_missing_state_keys(tmp_path):
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    key = openings.key_of(tokens)
    _rewrite_opening_state(openings, key, lambda a: a.pop("V0"))

    with pytest.raises(ValueError, match="state keys"):
        openings.load(key)
    assert eng.Kc[0].set_calls == 0


def test_saved_opening_load_rejects_a_foreign_engine_fingerprint(tmp_path):
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None,
                              fingerprint=("engine-a", {"config": "a"}))
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    key = openings.key_of(tokens)
    meta_path = os.path.join(openings.root, key, "meta.json")
    meta = json.loads(open(meta_path).read())
    meta["engine"] = "engine-b"
    json.dump(meta, open(meta_path, "w"))

    with pytest.raises(ValueError, match="another engine"):
        openings.load(key)
    assert eng.M[0][0] == 1


def test_engine_fingerprint_hashes_every_compiled_kernel():
    here = os.path.dirname(os.path.abspath(cache.__file__))
    _, description = cache.engine_fingerprint(SimpleNamespace(), {"head": "exact"})
    compiled = {name for name in os.listdir(here) if name.endswith((".cu", ".c"))}
    assert compiled <= set(description["code"])
    assert "engine.py" in description["code"]


def test_runner_metrics_report_budget_held_and_drops():
    r = bare_runner()
    r.budget, r.state_bytes = 10_000, 100
    r.ckpt = {0: object(), 64: object()}
    r.parked = [{"ckpt": {}, "kv_bytes": 50}]
    r.peak_bytes = r.evictions = r.evicted_bytes = r.checkpoints_dropped = r.parked_dropped = 0
    m = r.metrics()
    assert m["budget_bytes"] == 10_000
    assert m["used_bytes"] == 2 * 100 + 100 + 50   # checkpoints + parked end state + parked K/V
    assert m["peak_bytes"] == m["used_bytes"]
    assert m["checkpoints"] == 2 and m["parked"] == 1
    assert m["evictions"] == m["evicted_bytes"] == 0
    r.peak_bytes = 999                                # the peak never goes down
    assert r.metrics()["peak_bytes"] == 999


def test_runner_metrics_count_parked_drops():
    r = bare_runner()
    r.budget, r.state_bytes = 10_000, 100
    r.ckpt, r.parked = {}, [{"ckpt": {}, "kv_bytes": 30, "session": None}]
    r.peak_bytes = r.evictions = r.evicted_bytes = r.checkpoints_dropped = r.parked_dropped = 0
    r._drop_parked()
    m = r.metrics()
    assert m["parked"] == 0 and m["parked_dropped"] == 1
    assert m["evicted_bytes"] == 100 + 30


# ---------- shared parked K/V blocks ----------

def _share_runner(n_tok=2000, prefix=1536):
    """A Runner whose engine's K/V hold fixed row values, so parked rows are verifiable."""
    r = bare_runner()
    eng = SimpleNamespace(ctx=8192, M=[], conv=[])
    eng.Kc = [np.full((n_tok, 2, 2), 3, dtype=np.float16)]
    eng.Vc = [np.full((n_tok, 2, 2), 4, dtype=np.float16)]
    r.eng = eng
    r.tokens = list(range(prefix)) + list(range(100000, 100000 + n_tok - prefix))
    r.prefix_min, r.park_max, r.session = 1, 10, None
    r.slot = None
    r.state_bytes = 10
    r.budget = 1 << 62
    r.kv_tok = 16
    r.ckpt, r.parked, r.keep_pos = {}, [], []
    r._kv_blocks = {}
    r.log = lambda *a, **k: None
    return r


def test_parked_conversations_share_their_prefix_blocks():
    r1 = _share_runner()
    r1._park()
    one = len(r1._kv_blocks)
    assert one == 1                                     # 1536 tokens = one full 1024 block + a tail
    assert r1._kv_blocks[r1.parked[0]["block_keys"][0]]["refs"] == 1

    # a second conversation with the same 1536-token prefix parks: the shared blocks are
    # referenced again, not copied (one new block set for the tail not shared is impossible here:
    # only the tail differs, and the tail is per-entry, not in the block store).
    r2 = _share_runner()
    r2.tokens = list(range(1536)) + list(range(200000, 200000 + 2000 - 1536))
    r2._kv_blocks = r1._kv_blocks
    r2._park()
    # the second park adds exactly ONE reference per shared block, no new block
    assert len(r2._kv_blocks) == one
    for k in r2.parked[0]["block_keys"]:
        assert r2._kv_blocks[k]["refs"] == 2
    # the tail is relative to the block floor (1024), not the prefix: 2000 - 1024 = 976 rows per entry,
    # and it lives in the entry, not in the block store
    assert len(r2.parked[0]["tail"][0][1]) == 1 and r2.parked[0]["tail"][0][1][0].shape[0] == 976


def test_parking_uses_host_rows_for_nonzero_dist_slices():
    """A TP Dist accepts only [:p]; parking later blocks must not slice with a non-zero start."""
    class DistLike:
        def __init__(self, data):
            self.data, self.p = data, None

        def __getitem__(self, sl):
            if not isinstance(sl, slice) or sl.start not in (None, 0) or sl.step not in (None, 1):
                raise IndexError("Dist supports [:p] on the K/V cache only")
            out = object.__new__(DistLike)
            out.data, out.p = self.data, sl.stop
            return out

        def __array__(self, dtype=None, copy=None):
            arr = self.data if self.p is None else self.data[:self.p]
            return np.array(arr, dtype=dtype, copy=copy) if copy is not None else np.asarray(arr, dtype=dtype)

    r = _share_runner(n_tok=2000, prefix=1536)
    k = np.full((2000, 2, 2), 3, dtype=np.float16)
    v = np.full((2000, 2, 2), 4, dtype=np.float16)
    r.eng.Kc = [DistLike(k)]
    r.eng.Vc = [DistLike(v)]
    r._park()
    P = r.parked[0]
    block = r._kv_blocks[P["block_keys"][0]]
    assert np.array_equal(block["K"][0], k[:1024])
    assert np.array_equal(P["tail"][0][1][0], k[1024:2000])


def test_shared_blocks_restore_the_same_rows():
    r = _share_runner()
    r._park()
    P = r.parked[0]
    Ks, Vs = r._parked_kv(P)
    n = len(P["tokens"])
    assert np.array_equal(Ks[0], np.full((n, 2, 2), 3, dtype=np.float16))
    assert np.array_equal(Vs[0], np.full((n, 2, 2), 4, dtype=np.float16))
    # after a positional slice restore (what _unpark does) the prefix still matches
    pos = 1200
    assert np.array_equal(Ks[0][:pos], np.full((pos, 2, 2), 3, dtype=np.float16))


def test_unpark_restores_a_multi_block_conversation():
    """The parked K/V is rebuilt before its block references are released."""
    r = _share_runner(n_tok=2000, prefix=1536)
    r._park()
    r._unpark(0, 2000)
    assert len(r.tokens) == 2000
    assert np.array_equal(r.eng.Kc[0], np.full((2000, 2, 2), 3, dtype=np.float16))
    assert np.array_equal(r.eng.Vc[0], np.full((2000, 2, 2), 4, dtype=np.float16))


def test_failed_unpark_keeps_the_parked_entry_and_its_blocks():
    """A device failure during resume must leave the conversation retryable."""
    r = _share_runner(n_tok=2000, prefix=1536)
    r._park()
    blocks = dict(r._kv_blocks)

    def fail(n=None):
        raise RuntimeError("device upload failed")

    r.eng.state_restored = fail
    with pytest.raises(RuntimeError, match="device upload failed"):
        r._unpark(0, 2000)
    assert len(r.parked) == 1
    assert set(r._kv_blocks) == set(blocks)
    assert all(r._kv_blocks[k] is blocks[k] for k in blocks)


def test_drop_releases_the_shared_blocks():
    r = _share_runner()
    r._park()
    assert r._kv_blocks
    r._drop_parked()
    assert not r.parked and r._kv_blocks == {}      # refcount hit zero: blocks dropped with the entry


def test_near_duplicate_park_releases_the_replaced_entrys_blocks():
    """The near-duplicate filter drops an entry, so its shared block references must drop too."""
    r = _share_runner()
    r._park()
    first = r.parked[0]
    assert first["block_keys"] and len(r.parked) == 1
    assert all(blk["refs"] == 1 for blk in r._kv_blocks.values())

    # 1900 of 2000 tokens shared (95 %) makes the new park replace the old entry.
    r.tokens = list(first["tokens"][:1900]) + [999999] * 100
    r._park()
    assert len(r.parked) == 1 and r.parked[0]["tokens"] != first["tokens"]
    assert all(blk["refs"] == 1 for blk in r._kv_blocks.values())
    r._drop_parked()
    assert r._kv_blocks == {}                      # no stale reference keeps the blocks alive


def test_cache_off_reset_releases_parked_blocks_and_clears_cache():
    r = _share_runner()
    r._park()
    r.ckpt = {0: object()}
    resets = []
    r.eng.reset = lambda: resets.append(1)
    assert r.parked and r._kv_blocks and r._held() > 0
    r._reset_cache_off()
    assert resets == [1]
    assert r.tokens == [] and r.ckpt == {} and r.parked == []
    assert r._kv_blocks == {} and r._held() == 0


def test_three_parked_sessions_share_their_opening_blocks():
    """Prior-art #6 mechanism: parked sessions sharing a prefix store its K/V blocks once.

    (Not asserted: the original <=1.2x host-RAM gate. It is unsatisfiable in this architecture:
    the 90% dedupe rule only lets sibling sessions coexist if each has >=456 post-opening tokens,
    and the per-conversation end state is not shared; see docs/ROADMAP.md.)
    """
    r = _share_runner(n_tok=4596, prefix=4096)
    r.eng.Kc = [np.full((4596, 2, 2), 1, dtype=np.float16)]
    r.eng.Vc = [np.full((4596, 2, 2), 1, dtype=np.float16)]
    r.tokens = list(range(4096)) + list(range(50000, 50500))   # one shared 4K opening, 500-token tail
    r._park()
    for i, start in enumerate((100000, 200000)):
        r.tokens = list(range(4096)) + list(range(start, start + 500))
        r.eng.Kc = [np.full((4596, 2, 2), i + 2, dtype=np.float16)]
        r.eng.Vc = [np.full((4596, 2, 2), i + 2, dtype=np.float16)]
        r._park()
    assert len(r.parked) == 3
    assert len(r._kv_blocks) == 4                         # four 1024-blocks, referenced 3 times each
    assert all(b["refs"] == 3 for b in r._kv_blocks.values())
    # per-block K held the distinct host values of the conversation that stored it (i==0 => 1)
    assert np.all(r._kv_blocks[r.parked[0]["block_keys"][0]]["K"][0] == 1)
    # and the shared blocks cost exactly one session's worth of K/V (not three)
    assert len(r._kv_blocks) * 1024 * r.kv_tok == 4096 * r.kv_tok
