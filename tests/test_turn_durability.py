"""Turn durability: a capture no longer replaces the previous turn, the queue is bounded, and
`Kindi.close()` waits for the disk write before the engine goes away.

The 2026-11-29 audit found `Turns` had a single job slot (a second capture dropped the first turn
and its entry) and that `Turns.wait()` - documented as "tests, shutdown" - had no caller at all, so
uvicorn's SIGINT path killed the daemon writer mid-write.
"""
import collections
import os
import threading
import time
from types import SimpleNamespace

from kindi import server
from kindi.cache import Turns


def bare_turns():
    """A Turns without __init__: the queue, its condition and its log, nothing else."""
    t = Turns.__new__(Turns)
    t.jobs, t.busy = collections.deque(), False
    t.cv = threading.Condition()
    t.log = lambda *a, **k: None
    return t


def job(*tokens):
    return {"tokens": list(tokens), "blocks": [], "new_blocks": {}, "tail": None, "state": None}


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
