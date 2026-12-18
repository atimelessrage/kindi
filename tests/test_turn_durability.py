"""Turn durability: a capture no longer replaces the previous turn, the queue is bounded, and
`Kindi.close()` waits for the disk write before the engine goes away.

The 2026-11-29 audit found `Turns` had a single job slot (a second capture dropped the first turn
and its entry) and that `Turns.wait()` - documented as "tests, shutdown" - had no caller at all, so
uvicorn's SIGINT path killed the daemon writer mid-write. The 12:44 review added the VRAM-slot state
(`_State` was discarded, so the boundary turn was saved at the reply's end), the temp directory a
failed write left behind, and the eviction delete under the condition lock.
"""
import collections
import contextlib
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from kindi import server
from kindi.cache import Turns, _cache_lock, _dir_bytes, _State, _turn_state


def bare_turns():
    """A Turns without __init__: the queue, its condition and its log, nothing else."""
    t = Turns.__new__(Turns)
    t.jobs, t.busy = collections.deque(), False
    t.cv = threading.Condition()
    t._closed, t._writer_thread = False, None
    t.log = lambda *a, **k: None
    return t


def job(*tokens):
    return {"tokens": list(tokens), "blocks": [], "new_blocks": {}, "tail": None, "state": None}


def test_drop_survives_a_cache_lock_failure(tmp_path, monkeypatch):
    import kindi.cache as cache

    turns = bare_turns()
    turns.root = str(tmp_path)
    turns.entries = {"k": {"p": 1, "used": 1.0, "blocks": [], "tokens": [1], "bytes": 1}}

    @contextlib.contextmanager
    def busy(root):
        raise cache.CacheLockError("lock unavailable")
        yield

    monkeypatch.setattr(cache, "_cache_lock", busy)
    turns.drop("k")                         # must not raise or delete a valid turn on a busy lock
    assert "k" not in turns.entries


def test_turn_state_is_a_pure_predicate_and_does_not_complete_the_checkpoint():
    """The 18:56 report re-filed the 11/29 blocker: `_turn_state` must not trigger `_State.__iter__`.

    A real `_State` whose slot raises on `complete` pins that the predicate only looks up `__iter__`; a
    future change to `tuple(st)` (the documented action, `_iter_state`) fails here instead of completing a
    checkpoint inside a check.
    """
    class Slot:
        nM = 1

        def complete(self, state):
            raise AssertionError("_turn_state must not complete a checkpoint")

    state = _State(Slot(), [np.zeros(4, np.float16), np.zeros(4, np.float16)], None)
    assert _turn_state(state) is True
    assert _turn_state((np.zeros(1), np.zeros(1))) is True
    assert _turn_state(None) is False
    assert _turn_state(object()) is False


def test_dir_bytes_counts_only_regular_files(tmp_path):
    """N-9: a subdirectory or symlink in a turn directory is not part of its on-disk state.

    The subdirectory assertion runs everywhere; the symlink half runs where link creation is permitted (this
    Windows host without developer mode returns before it).
    """
    turn = tmp_path / "turn"
    turn.mkdir()
    (turn / "state.npz").write_bytes(b"x" * 10)
    nested = turn / "nested"
    nested.mkdir()
    (nested / "payload.bin").write_bytes(b"y" * 4096)
    assert _dir_bytes(str(turn)) == 10
    target = tmp_path / "outside.bin"
    target.write_bytes(b"z" * 4096)
    try:
        os.symlink(target, turn / "link.npz")
    except (OSError, NotImplementedError):
        return
    assert _dir_bytes(str(turn)) == 10


def test_a_directory_in_blocks_is_not_a_saved_block(tmp_path):
    """The block scans use the same regular-file rule: a directory named `*.npz` must not enter the block map."""
    root = tmp_path / "turns"
    (root / "blocks" / "not-a-block.npz").mkdir(parents=True)
    (root / "turns").mkdir()
    turns = Turns(SimpleNamespace(ctx=4096), str(root), keep=4, disk_mb=64, log=lambda *a, **k: None)
    assert "not-a-block" not in turns.blocks


def test_two_captures_are_both_written():
    """Two turns queued back to back (an agent loop) both reach the disk, oldest first."""
    t = bare_turns()
    seen, lock = [], threading.Lock()

    def write(j):
        time.sleep(0.02)                      # a write in flight while the next turn is captured
        with lock:
            seen.append(list(j["tokens"]))

    t._write = write
    threading.Thread(target=t._writer, daemon=True).start()
    t._enqueue(job(1, 2))
    t._enqueue(job(1, 2, 3))
    assert t.wait(5.0) is True
    assert seen == [[1, 2], [1, 2, 3]]


def test_the_queue_is_bounded_and_keeps_the_newest_turns():
    """With no writer running (a stuck disk) the oldest turns go, never the newest."""
    t = bare_turns()
    for i in range(Turns.MAX_QUEUED + 2):
        t._enqueue(job(*range(i + 1)))
    assert len(t.jobs) == Turns.MAX_QUEUED
    assert list(t.jobs[0]["tokens"]) == list(range(3))          # jobs 0 and 1 were dropped
    assert list(t.jobs[-1]["tokens"]) == list(range(Turns.MAX_QUEUED + 2))


def test_a_newer_turn_keeps_the_older_ones_new_blocks():
    """Blocks are content-keyed: the newer turn must not re-read rows the older turn already copied."""
    t = bare_turns()
    t._enqueue({**job(1), "new_blocks": {"a": ("K", "V")}})
    t._enqueue(job(2))
    assert t.jobs[-1]["new_blocks"] == {"a": ("K", "V")}


def test_close_waits_for_the_saved_turn_writer():
    waited = []
    turns = SimpleNamespace(wait=lambda timeout=None: waited.append(timeout) or True)
    obj = SimpleNamespace(eng=None, runner=SimpleNamespace(turns=turns))
    server.Kindi.close(obj)
    assert waited == [5.0]


def test_close_drains_queued_turn_jobs_before_clearing_the_runner(monkeypatch):
    """A scheduled after_turn job must capture before close() clears K.runner."""
    events = []
    monkeypatch.setattr(server.SCHED, "drain",
                        lambda max_prio, timeout: events.append(("drain", max_prio, timeout)) or True)
    turns = SimpleNamespace(wait=lambda timeout=None: events.append(("wait", timeout)) or True)
    obj = SimpleNamespace(eng=None, runner=SimpleNamespace(turns=turns))
    server.Kindi.close(obj)
    assert events == [("drain", server.PRIO_TURN, 5.0), ("wait", 5.0)]
    assert obj.runner is None


def test_close_drains_a_queued_after_turn_behind_a_slow_job():
    """The exact shutdown loss: close() clears runner before a queued after_turn gets its turn."""
    started, release, captured = threading.Event(), threading.Event(), []
    server.SCHED.submit(lambda: (started.set(), release.wait(5)), server.PRIO_CHAT)
    assert started.wait(2)
    turns = SimpleNamespace(wait=lambda timeout=None: True)
    runner = SimpleNamespace(turns=turns, turn_end=lambda: captured.append("turn"))
    obj = SimpleNamespace(runner=runner, lock=threading.Lock(), slot_views=None, eng=None)
    server.SCHED.submit(lambda: server.Kindi.after_turn(obj), server.PRIO_TURN)
    closer = threading.Thread(target=server.Kindi.close, args=(obj,))
    closer.start()
    release.set()
    closer.join(5)
    assert not closer.is_alive()
    assert captured == ["turn"]
    assert obj.runner is None


def test_schedule_turn_is_tracked_and_close_waits_for_it():
    obj = server.Kindi.__new__(server.Kindi)
    obj._closed, obj._closing, obj._turn_saves = False, False, 0
    obj._turn_saves_cv = threading.Condition()
    obj.eng, obj.lock = None, threading.Lock()
    events = []
    obj.runner = SimpleNamespace(turns=SimpleNamespace(wait=lambda timeout=None: True),
                                 turn_end=lambda: events.append("turn"))
    assert server.Kindi.schedule_turn(obj) is True
    server.Kindi.close(obj)
    assert events == ["turn"]
    assert obj._turn_saves == 0


def test_close_waits_for_a_streaming_turn_until_turn_done():
    obj = server.Kindi.__new__(server.Kindi)
    obj._closed, obj._closing, obj._turn_saves = False, False, 0
    obj._turn_saves_cv = threading.Condition()
    obj.eng, obj.lock = None, threading.Lock()
    obj.runner = SimpleNamespace(turns=SimpleNamespace(wait=lambda timeout=None: True))
    assert server.Kindi.begin_turn(obj) is True
    closer = threading.Thread(target=server.Kindi.close, args=(obj,))
    closer.start()
    time.sleep(0.05)
    assert closer.is_alive(), "close cleared the runner while a stream was still registered"
    server.Kindi.turn_done(obj)
    closer.join(5)
    assert not closer.is_alive()
    assert obj.runner is None and obj._turn_saves == 0


def test_close_cancels_a_stream_that_outlives_the_wait(monkeypatch):
    """A live stream must not leave close() clearing the runner underneath it.

    The old sequence waited 5 s, logged, cleared the runner and released the engine; a stream that
    ended later found no owner and silently lost its turn. The fix sets the stream's cancel event,
    waits for its registration, and only then releases.
    """
    monkeypatch.setattr(server, "CLOSE_TURN_WAIT_S", 0.05)
    obj = server.Kindi.__new__(server.Kindi)
    obj._closed, obj._closing, obj._turn_saves = False, False, 0
    obj._turn_saves_cv = threading.Condition()
    obj._active_cancels = set()
    obj.eng, obj.lock = None, threading.Lock()
    messages = []
    obj.log = messages.append
    obj.runner = SimpleNamespace(turns=SimpleNamespace(wait=lambda timeout=None: True))
    cancel = threading.Event()
    assert server.Kindi.begin_turn(obj, cancel) is True

    closer = threading.Thread(target=server.Kindi.close, args=(obj,))
    closer.start()
    assert cancel.wait(2), "close never cancelled the stream"
    assert closer.is_alive(), "close released the runner while the stream was still live"
    assert obj.runner is not None
    assert any("registered streams were cancelled" in line for line in messages), messages

    server.Kindi.turn_done(obj, cancel)
    closer.join(2)
    assert not closer.is_alive()
    assert obj.runner is None and obj._turn_saves == 0


def test_an_inflight_request_can_save_after_close_starts():
    obj = server.Kindi.__new__(server.Kindi)
    obj._closing, obj._turn_saves = True, 1       # the request called begin_turn before close
    obj._turn_saves_cv = threading.Condition()
    obj.lock = threading.Lock()
    saved = threading.Event()
    obj.runner = SimpleNamespace(turns=SimpleNamespace(wait=lambda timeout=None: True),
                                 turn_end=saved.set)
    assert server.Kindi.schedule_turn(obj, force=True) is True
    assert saved.wait(2)
    assert obj._turn_saves == 1                  # its begin_turn registration is still held
    server.Kindi.turn_done(obj)
    assert obj._turn_saves == 0


def test_a_closing_kindi_refuses_new_turn_saves():
    obj = server.Kindi.__new__(server.Kindi)
    obj._closing, obj._turn_saves = True, 0
    obj._turn_saves_cv = threading.Condition()
    obj._active_cancels = set()
    assert server.Kindi.schedule_turn(obj) is False
    assert obj._turn_saves == 0
    assert server.Kindi.begin_turn(obj, threading.Event()) is False
    assert obj._turn_saves == 0 and obj._active_cancels == set()


def test_scheduler_drain_runs_a_queued_turn_job_before_returning():
    s = server.Scheduler()
    started, release, ran = threading.Event(), threading.Event(), []
    s.submit(lambda: (started.set(), release.wait(5)), server.PRIO_CHAT)
    assert started.wait(2)
    s.submit(lambda: ran.append("turn"), server.PRIO_TURN)
    assert ran == []
    release.set()
    assert s.drain(server.PRIO_TURN, 5.0) is True
    assert ran == ["turn"]


def test_close_still_releases_the_engine_and_survives_a_missing_runner():
    closed = []
    obj = SimpleNamespace(eng=SimpleNamespace(close=lambda: closed.append(True)), runner=None)
    server.Kindi.close(obj)
    assert closed == [True] and obj.eng is None


def test_close_does_not_raise_when_the_queue_did_not_drain():
    logged = []
    turns = SimpleNamespace(wait=lambda timeout=None: False)
    obj = SimpleNamespace(eng=None, runner=SimpleNamespace(turns=turns), log=logged.append)
    server.Kindi.close(obj)
    assert logged and "did not drain" in logged[0]

def test_turn_end_keeps_a_vram_slot_state_at_the_boundary():
    """KINDI_CKPT_VRAM=1 stores a `_State` in `ckpt`, not a tuple.

    The 2026-11-29 review found the guard accepted only `tuple`, so the boundary checkpoint - the one state the
    next prompt always starts with - was dropped and the reply's end saved instead (which the chat template does
    not reproduce). The state must be passed through unchanged.
    """
    import numpy as np

    from kindi.cache import Runner, _State

    host = [np.zeros(2, np.float32), np.zeros(2, np.float32)]
    st = _State(SimpleNamespace(nM=1, complete=lambda s: None), host, b"")
    seen = {}

    def capture(toks, state=None):
        seen.update(toks=list(toks), state=state)
        return True

    r = SimpleNamespace(turns=SimpleNamespace(on=True, capture=capture), ckpt={4: st}, _boundary=4,
                        tokens=[1, 2, 3, 4, 5, 6], turn_min=1, _turn_saved=None, log=lambda *a, **k: None)
    Runner.turn_end(r)
    assert seen["toks"] == [1, 2, 3, 4]
    assert seen["state"] is st


def test_capture_copies_a_vram_slot_state(tmp_path):
    """`capture` unpacks by iteration: `_State` is not subscriptable (its iteration finishes the slot copy)."""
    import numpy as np

    from kindi.cache import Turns, _State

    eng = SimpleNamespace(ctx=64,
                          Kc=[np.zeros((64, 2), np.float32)], Vc=[np.zeros((64, 2), np.float32)],
                          M=[np.zeros(2, np.float32)], conv=[np.zeros(2, np.float32)])
    host = [np.ones(2, np.float32), np.full(2, 2.0, np.float32)]
    st = _State(SimpleNamespace(nM=1, complete=lambda s: None), host, b"")
    turns = Turns(eng, str(tmp_path / "turns"), keep=4, disk_mb=8, log=lambda *a, **k: None)
    assert turns.capture([1, 2, 3], st) is True
    ms, cs = turns.jobs[-1]["state"]
    assert [float(m[0]) for m in ms] == [1.0]
    assert [float(c[0]) for c in cs] == [2.0]
    assert turns.wait(5.0) is True


def test_capture_counts_recurrent_state_in_the_host_ram_guard(tmp_path, monkeypatch):
    """A short turn with a large recurrent state was counted as K/V-only and could OOM the copy."""
    from kindi import hostram
    from kindi.cache import Turns

    eng = SimpleNamespace(ctx=64,
                          Kc=[np.zeros((64, 2), np.float32)], Vc=[np.zeros((64, 2), np.float32)],
                          M=[np.zeros(1024 * 1024, np.float16)], conv=[])
    logs = []
    turns = Turns(eng, str(tmp_path / "turns"), keep=4, disk_mb=8, log=logs.append)
    # 16 KiB of K/V rows fit in the 500 KiB half-limit; the 2 MiB state is what pushes it over.
    monkeypatch.setattr(hostram, "available", lambda: 1_000_000)
    assert turns.capture([1, 2, 3]) is False
    assert not turns.jobs
    assert any("recurrent state" in line for line in logs)


def test_a_failed_write_removes_its_temporary_directory(tmp_path, monkeypatch):
    """A full disk must not leave `turns/<key>.tmp/` behind: nothing counted or deleted it, so every failed save
    added a full state past the `turn_disk_mb` the cap promises."""
    import numpy as np

    from kindi.cache import Turns

    eng = SimpleNamespace(ctx=64,
                          Kc=[np.zeros((64, 2), np.float32)], Vc=[np.zeros((64, 2), np.float32)],
                          M=[np.zeros(2, np.float32)], conv=[np.zeros(2, np.float32)])
    turns = Turns(eng, str(tmp_path / "turns"), keep=4, disk_mb=8, log=lambda *a, **k: None)

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(np, "savez", full)
    assert turns.capture([1, 2, 3]) is True
    assert turns.wait(5.0) is True
    left = [p.name for p in (tmp_path / "turns" / "turns").iterdir()]
    assert not [name for name in left if name.endswith(".tmp")], left


def test_a_failed_state_write_does_not_leave_unreferenced_blocks(tmp_path, monkeypatch):
    """Blocks are published before the turn state; a later failure must GC the orphan blocks."""
    import numpy as np

    from kindi.cache import Turns

    eng = SimpleNamespace(ctx=4096,
                          Kc=[np.zeros((4096, 2), np.float32)], Vc=[np.zeros((4096, 2), np.float32)],
                          M=[np.zeros(2, np.float32)], conv=[np.zeros(2, np.float32)])
    turns = Turns(eng, str(tmp_path / "turns"), keep=4, disk_mb=64, log=lambda *a, **k: None)
    real_savez = np.savez

    def fail_state(path, **arrays):
        if os.path.basename(path) == "state.npz":
            raise OSError(28, "No space left on device")
        return real_savez(path, **arrays)

    monkeypatch.setattr(np, "savez", fail_state)
    assert turns.capture(list(range(1500))) is True
    assert turns.wait(20.0) is True
    assert turns.save_failures == 1
    assert turns.blocks == {}
    assert os.listdir(str(tmp_path / "turns" / "blocks")) == []


def test_a_failed_block_write_removes_its_temp_file(tmp_path, monkeypatch):
    """The block temp is outside the turn temp directory; a post-write failure must remove it."""
    import numpy as np

    from kindi.cache import Turns

    eng = SimpleNamespace(ctx=4096,
                          Kc=[np.zeros((4096, 2), np.float32)], Vc=[np.zeros((4096, 2), np.float32)],
                          M=[np.zeros(2, np.float32)], conv=[np.zeros(2, np.float32)])
    turns = Turns(eng, str(tmp_path / "turns"), keep=4, disk_mb=64, log=lambda *a, **k: None)
    real_savez = np.savez

    def fail_after_block(path, **arrays):
        result = real_savez(path, **arrays)
        if os.path.basename(path).endswith(".tmp.npz"):
            raise OSError(28, "No space left on device")
        return result

    monkeypatch.setattr(np, "savez", fail_after_block)
    assert turns.capture(list(range(1500))) is True
    assert turns.wait(20.0) is True
    assert turns.save_failures == 1
    left = os.listdir(str(tmp_path / "turns" / "blocks"))
    assert not [name for name in left if name.endswith(".tmp.npz")], left


def test_a_restart_removes_a_temp_directory_left_by_a_killed_write(tmp_path):
    import numpy as np

    from kindi.cache import Turns

    dead = tmp_path / "turns" / "turns" / "killed.tmp"
    dead.mkdir(parents=True)
    (dead / "state.npz").write_bytes(b"half a state")
    eng = SimpleNamespace(ctx=64,
                          Kc=[np.zeros((64, 2), np.float32)], Vc=[np.zeros((64, 2), np.float32)],
                          M=[np.zeros(2, np.float32)], conv=[np.zeros(2, np.float32)])
    turns = Turns(eng, str(tmp_path / "turns"), keep=4, disk_mb=8, log=lambda *a, **k: None)
    assert not dead.exists()
    assert turns.entries == {}


def test_turn_startup_scan_waits_for_a_live_writer(tmp_path):
    root = tmp_path / "turns"
    (root / "turns").mkdir(parents=True)
    (root / "blocks").mkdir()
    live = root / "turns" / "live.tmp"
    live.mkdir()
    started, finished, errors = threading.Event(), threading.Event(), []

    def construct():
        started.set()
        try:
            Turns(SimpleNamespace(ctx=4096), str(root), keep=4, disk_mb=8, log=lambda *a, **k: None)
        except BaseException as e:       # noqa: BLE001 - the assertion below reports it
            errors.append(e)
        finally:
            finished.set()

    with _cache_lock(root):
        thread = threading.Thread(target=construct)
        thread.start()
        assert started.wait(2)
        assert not finished.wait(0.2), "turn startup scan did not wait for the cache writer lock"
        assert live.exists()
    assert finished.wait(5)
    thread.join(5)
    assert not errors, errors
    assert not live.exists()


def test_gc_deletes_evicted_turns_after_releasing_the_condition(tmp_path, monkeypatch):
    """The engine thread takes `cv` to match a prompt; evicting state under it made the next request wait on the
    filesystem. The delete must run once the lock is free."""
    import kindi.cache as cache

    turns = bare_turns()
    turns.root, turns.keep, turns.limit, turns.blocks = str(tmp_path), 1, 1 << 30, {}
    for name in ("a", "b"):
        (tmp_path / "turns" / name).mkdir(parents=True)
    turns.entries = {"a": {"p": 1, "used": 1.0, "blocks": [], "tokens": [1], "bytes": 1},
                     "b": {"p": 2, "used": 2.0, "blocks": [], "tokens": [2, 3], "bytes": 1}}
    free = []
    real = cache.shutil.rmtree

    def spy(path, *a, **k):
        got = turns.cv.acquire(blocking=False)
        free.append(got)
        if got:
            turns.cv.release()
        return real(path, *a, **k)

    monkeypatch.setattr(cache.shutil, "rmtree", spy)
    turns._gc()
    assert "a" not in turns.entries and "b" in turns.entries
    assert free and all(free), free


def test_two_real_captures_land_on_disk(tmp_path):
    """The end-to-end shape of the bug: capture twice in a row, both turns are resumable."""
    import numpy as np

    from kindi.cache import Turns

    eng = SimpleNamespace(ctx=4096,
                          Kc=[np.zeros((4096, 4), np.float32)], Vc=[np.zeros((4096, 4), np.float32)],
                          M=[np.zeros((2, 4), np.float32)], conv=[np.zeros((2, 4), np.float32)])
    turns = Turns(eng, str(tmp_path / "turns"), keep=4, disk_mb=32, log=lambda *a, **k: None)
    assert turns.capture([1, 2, 3]) is True
    assert turns.capture([7, 8, 9, 10]) is True      # another conversation, while the first write is in flight
    assert turns.wait(20.0) is True
    keys = sorted(os.listdir(str(tmp_path / "turns" / "turns")))
    assert len(keys) == 2
    for key in keys:
        assert os.path.exists(str(tmp_path / "turns" / "turns" / key / "meta.json"))


def test_loading_a_turn_does_not_fsync_its_recency_stamp(tmp_path, monkeypatch):
    """A cache hit is a read path; the LRU stamp is best-effort and must not add a disk flush."""
    turns = _small_turns(tmp_path)
    assert turns.capture([1, 2, 3]) is True
    assert turns.wait(20.0) is True
    key = turns.key_of([1, 2, 3])

    def no_fsync(fd):
        raise AssertionError("load fsynced a recency stamp")

    monkeypatch.setattr(os, "fsync", no_fsync)
    assert turns.load(key)[0] == 3


def test_a_restart_keeps_the_recency_of_a_loaded_turn(tmp_path):
    """`load` is a use: its stamp belongs on disk, or the restart's LRU eviction drops the turn it resumed.

    The stateful cache test found `Openings.load` writing `used` back to `meta.json` while
    `Turns.load` only refreshed it in memory, so after a restart the least recently used turn was
    the one that had just been loaded.
    """
    import numpy as np

    from kindi.cache import Turns

    def make():
        eng = SimpleNamespace(ctx=64,
                              Kc=[np.zeros((64, 2), np.float32)], Vc=[np.zeros((64, 2), np.float32)],
                              M=[np.zeros(2, np.float32)], conv=[np.zeros(2, np.float32)])
        return Turns(eng, str(tmp_path / "turns"), keep=2, disk_mb=8, log=lambda *a, **k: None)

    turns = make()
    for tokens in ([1], [2]):
        assert turns.capture(tokens) is True
    assert turns.wait(20.0) is True
    assert turns.load(Turns.key_of([1]))[0] == 1          # [1] is now the most recent
    restarted = make()                                     # a new process reads meta.json
    assert restarted.capture([3]) is True
    assert restarted.wait(20.0) is True
    kept = sorted(tuple(int(x) for x in e["tokens"]) for e in restarted.entries.values())
    assert kept == [(1,), (3,)], kept                      # [2], not the turned just loaded, went


def _small_turns(tmp_path):
    import numpy as np

    from kindi.cache import Turns

    eng = SimpleNamespace(ctx=64,
                          Kc=[np.zeros((64, 2), np.float32)], Vc=[np.zeros((64, 2), np.float32)],
                          M=[np.zeros(2, np.float32)], conv=[np.zeros(2, np.float32)])
    return Turns(eng, str(tmp_path / "turns"), keep=2, disk_mb=8, log=lambda *a, **k: None)


def test_a_failed_load_does_not_mark_the_turn_used(tmp_path):
    """The 2026-11-29 review: `load` stamped recency before the disk read, so a resume that raised left the
    turn looking freshly used in memory while `meta.json` still held its old age - the two disagreed and the
    LRU order after a restart depended on which one you read."""
    import json
    import os

    turns = _small_turns(tmp_path)
    assert turns.capture([1, 2, 3]) is True
    assert turns.wait(20.0) is True
    key = turns.key_of([1, 2, 3])
    before_mem = turns.entries[key]["used"]
    path = os.path.join(str(tmp_path / "turns" / "turns"), key)
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
        before_disk = json.load(f)["used"]
    os.remove(os.path.join(path, "state.npz"))           # what a partial eviction or a killed writer leaves
    with pytest.raises(FileNotFoundError):
        turns.load(key)
    assert turns.entries[key]["used"] == before_mem
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
        assert json.load(f)["used"] == before_disk


def test_a_failed_turn_save_is_counted(tmp_path, monkeypatch):
    """A full disk skipped the write and only logged it; `Openings` counted the same failure, so /metrics could
    not tell a serving cache from one that had stopped persisting turns."""
    import numpy as np

    turns = _small_turns(tmp_path)

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(np, "savez", full)
    assert turns.save_failures == 0
    assert turns.capture([1, 2, 3]) is True
    assert turns.wait(20.0) is True
    assert turns.save_failures == 1


def test_a_turn_whose_files_do_not_fit_its_metadata_is_refused(tmp_path):
    """`_to_dev` copies `src[:p]`, so a turn claiming more rows than its blocks hold used to leave the
    engine believing `p` tokens were restored over stale K/V - silently wrong output, not an error."""
    import json
    import os

    import numpy as np

    from kindi.cache import Turns

    eng = SimpleNamespace(ctx=4096,
                          Kc=[np.zeros((4096, 4), np.float32)], Vc=[np.zeros((4096, 4), np.float32)],
                          M=[np.zeros((2, 4), np.float32)], conv=[np.zeros((2, 4), np.float32)])
    turns = Turns(eng, str(tmp_path / "turns"), keep=4, disk_mb=64, log=lambda *a, **k: None)
    tokens = list(range(1500))                     # one full block plus a 476-row tail
    assert turns.capture(tokens) is True
    assert turns.wait(20.0) is True
    key = turns.key_of(tokens)
    path = os.path.join(str(tmp_path / "turns" / "turns"), key)
    assert os.path.exists(os.path.join(path, "tail.npz"))
    eng.Kc[0][:] = 7.0                             # a marker: a refused load must not write over it
    before = eng.Kc[0].copy()

    with open(os.path.join(path, "tail.npz"), "rb") as f:
        tail = dict(np.load(f, allow_pickle=False))
    short = {name: a[:10] for name, a in tail.items()}
    np.savez(os.path.join(path, "tail.npz"), **short)
    with pytest.raises(ValueError, match="tail must hold|K/V rows"):
        turns.load(key)
    assert np.array_equal(eng.Kc[0], before)

    np.savez(os.path.join(path, "tail.npz"), **tail)          # restore, then break the metadata
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(dict(meta, p=meta["p"] + 1), f)
    with pytest.raises(ValueError, match="metadata length"):
        turns.load(key)
    assert np.array_equal(eng.Kc[0], before)


def test_a_turn_with_the_wrong_state_keys_or_past_its_context_is_refused(tmp_path):
    import os

    import numpy as np

    turns = _small_turns(tmp_path)
    assert turns.capture([1, 2, 3]) is True
    assert turns.wait(20.0) is True
    key = turns.key_of([1, 2, 3])
    path = os.path.join(str(tmp_path / "turns" / "turns"), key)
    with np.load(os.path.join(path, "state.npz"), allow_pickle=False) as f:
        state = dict(f)
    broken = {name: a for name, a in state.items() if name != "M0"}
    np.savez(os.path.join(path, "state.npz"), **broken)
    with pytest.raises(ValueError, match="state keys"):
        turns.load(key)
    np.savez(os.path.join(path, "state.npz"), **state)
    turns.entries[key]["p"] = 10 ** 9                        # a corrupt index row, not a file
    with pytest.raises(ValueError, match="invalid length"):
        turns.load(key)
    # 0 is valid for an opening but not for a turn: a turn with no token has no block, and the
    # row assembly would index an empty list. Pinned so a later "make the bounds consistent"
    # patch cannot turn this refusal into an IndexError (the 2026-11-29 18:01 audit suggested it).
    turns.entries[key]["p"] = 0
    with pytest.raises(ValueError, match="invalid length"):
        turns.load(key)


def test_after_turn_uses_a_served_backend_turn_hook():
    """HIF-6: a served backend can own the turn snapshot through the optional hook."""
    called = []
    K = server.Kindi.__new__(server.Kindi)
    K.runner, K.lock = None, threading.Lock()
    K.nanbeige = SimpleNamespace(turn_end=lambda: called.append("turn"))
    K.slot_views, K.turn_saves_unsupported = None, 0
    assert server.Kindi._turn_owner(K) is K.nanbeige
    assert server.Kindi.after_turn(K) is True
    assert called == ["turn"]


def test_a_served_backend_turn_hook_saves_a_resumable_turn(tmp_path):
    """HIF-6 contract: the hook runs on answer and its saved turn survives a restart."""
    import numpy as np

    from kindi.cache import Turns

    eng = SimpleNamespace(ctx=64,
                          Kc=[np.zeros((64, 2), np.float32)], Vc=[np.zeros((64, 2), np.float32)],
                          M=[np.zeros(2, np.float32)], conv=[np.zeros(2, np.float32)])
    root = str(tmp_path / "turns")
    turns = Turns(eng, root, keep=4, disk_mb=8, log=lambda *a, **k: None)
    backend = SimpleNamespace(turn_end=lambda: turns.capture([1, 2, 3]))
    K = server.Kindi.__new__(server.Kindi)
    K.runner, K.nanbeige, K.lock, K.slot_views = None, backend, threading.Lock(), None
    K.turn_saves_unsupported = 0
    assert server.Kindi.after_turn(K) is True
    assert turns.wait(5.0) is True
    restarted = Turns(eng, root, keep=4, disk_mb=8, log=lambda *a, **k: None)
    assert restarted.load(Turns.key_of([1, 2, 3]))[0] == 3


def test_after_turn_reports_an_unsupported_backend():
    """HIF-6: no owner must be visible as unsupported, not a silent successful save."""
    logs = []
    K = server.Kindi.__new__(server.Kindi)
    K.runner, K.nanbeige, K.lock, K.slot_views = None, None, threading.Lock(), None
    K.turn_saves_unsupported, K.log = 0, logs.append
    assert server.Kindi.after_turn(K) is False
    assert K.turn_saves_unsupported == 1
    assert any("no turn snapshot" in line for line in logs)


def test_turn_owner_writer_mode_accepts_a_runner_with_only_a_queue():
    """close() drains the queue; after_turn() needs the hook and must not claim this runner."""
    runner = SimpleNamespace(turns=SimpleNamespace(wait=lambda _timeout: True))
    K = SimpleNamespace(runner=runner, nanbeige=None)
    assert server.Kindi._turn_owner(K, writer=True) is runner
    assert server.Kindi._turn_owner(K) is None


def test_turn_owner_prefers_the_runner_then_the_backend_hook():
    runner = SimpleNamespace(turn_end=lambda: None)
    backend = SimpleNamespace(turn_end=lambda: None)
    K = SimpleNamespace(runner=runner, nanbeige=backend)
    assert server.Kindi._turn_owner(K) is runner
    K.runner = None
    assert server.Kindi._turn_owner(K) is backend
    K.nanbeige = SimpleNamespace()
    assert server.Kindi._turn_owner(K) is None


def test_close_on_the_engine_thread_runs_a_queued_turn_job():
    """HIF-5: close() called on the engine thread must run queued turn jobs, not skip them."""
    events = []
    turns = SimpleNamespace(wait=lambda timeout=None: True)
    runner = SimpleNamespace(turns=turns, turn_end=lambda: events.append("turn"))
    obj = SimpleNamespace(eng=None, runner=runner, lock=threading.Lock(), log=lambda *a: None)
    started, release, done = threading.Event(), threading.Event(), threading.Event()

    def close_job():
        started.set()
        release.wait(5)
        server.Kindi.close(obj)
        done.set()

    server.SCHED.submit(close_job, server.PRIO_TURN)
    assert started.wait(2)
    server.SCHED.submit(lambda: server.Kindi.after_turn(obj), server.PRIO_TURN)
    release.set()
    assert done.wait(5)
    assert events == ["turn"]
    assert obj.runner is None
    assert obj.supports_saved_turns is False


def test_close_persists_the_newest_queued_turn(tmp_path):
    """HIF-5 end to end: a turn queued behind a slow job is on disk before close returns."""
    import numpy as np

    from kindi.cache import Turns

    eng = SimpleNamespace(ctx=64,
                          Kc=[np.zeros((64, 2), np.float32)], Vc=[np.zeros((64, 2), np.float32)],
                          M=[np.zeros(2, np.float32)], conv=[np.zeros(2, np.float32)])
    turns = Turns(eng, str(tmp_path / "turns"), keep=4, disk_mb=8, log=lambda *a, **k: None)

    def turn_end():
        turns.capture([1, 2, 3])

    runner = SimpleNamespace(turns=turns, turn_end=turn_end)
    obj = SimpleNamespace(eng=None, runner=runner, lock=threading.Lock(), log=lambda *a: None)
    started, release = threading.Event(), threading.Event()
    server.SCHED.submit(lambda: (started.set(), release.wait(5)), server.PRIO_CHAT)
    assert started.wait(2)
    server.SCHED.submit(lambda: server.Kindi.after_turn(obj), server.PRIO_TURN)
    closer = threading.Thread(target=server.Kindi.close, args=(obj,))
    closer.start()
    release.set()
    closer.join(5)
    assert not closer.is_alive()
    assert turns.entries, "close returned before the queued turn reached the store"
    assert os.listdir(str(tmp_path / "turns" / "turns"))
    assert turns.load(Turns.key_of([1, 2, 3]))[0] == 3      # the write is resumable, not only a directory
