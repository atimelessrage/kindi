"""The batcher must not hand a dead request's token to the next request on the same slot.

The second review pass left this open in `docs/development/AUDIT-TRIAGE-20261128.md`
(`slots.py:198-217`): a slot thread that dies between a pass and its own `results.pop()`
leaves the pass's token in `Batcher.results[k]`, and slot indices are reused, so the next
request's first `_step` found `k in results` and returned that stale token - one wrong
decode step with no error anywhere.

CPU-reachable: `Batcher` only touches cupy in `__init__` (a device context and two zero
vectors), so a stub module stands in for it and the scheduler itself runs for real.
"""
import subprocess
import sys
import threading
import time
import types

import numpy as np
import pytest

from kindi import slots


class _Cuda(object):
    entered = []

    class Device(object):
        def __init__(self, card):
            self.card = card

        def __enter__(self):
            _Cuda.entered.append(self.card)
            return self

        def __exit__(self, *a):
            return False


class _Cp(object):
    cuda = _Cuda
    float32 = "f4"
    int32 = "i4"

    @staticmethod
    def zeros(n, dtype=None):
        return [0] * int(n)


class _SS(object):
    """What Batcher reads from the slot-set: n, s.card/s.R_head, log and the batched step."""

    n = 2
    log = staticmethod(lambda *a: None)

    def __init__(self):
        self.s = types.SimpleNamespace(card=0, R_head=4)
        self.calls = 0

    def step(self, rows, keep=None):
        self.calls += 1
        return {k: 100 + k for k in rows}


@pytest.fixture
def batcher(monkeypatch):
    monkeypatch.setattr(slots, "cp", _Cp())
    return slots.Batcher(_SS(), wait_ms=0)


def test_done_drops_what_a_dead_request_left_behind(batcher):
    """`release` is the slot's end-of-request hook: its leftovers must not outlive it."""
    batcher.pending[1] = (3, 3)
    batcher.writing.add(1)
    batcher.results[1] = 7                    # the pass finished, the thread died before its pop
    batcher.done(1)
    assert 1 not in batcher.results
    assert 1 not in batcher.pending
    assert 1 not in batcher.writing


def test_a_new_request_never_gets_the_previous_requests_token(batcher):
    """The stale entry is the exact bug: without the pop, `step` returns 7 and no pass runs."""
    batcher.results[0] = 7                    # left by a thread that died mid-request
    assert batcher.step(0, 5, 9) == 100       # this request's own pass result, not the leftover


def test_two_slots_still_get_their_own_rows(batcher):
    assert batcher.step(0, 5, 9) == 100
    assert batcher.step(1, 6, 9) == 101
    assert batcher.results == {}


def test_slot_worker_paths_enter_the_card_context(monkeypatch):
    """Worker threads default to device 0; Slot._run must switch to the set's card."""
    _Cuda.entered.clear()
    monkeypatch.setattr(slots, "cp", _Cp())
    events = []

    class SS:
        s = types.SimpleNamespace(card=3, R_head=4)
        lock = threading.Lock()
        views = [{"M": None, "conv": None, "Kc": None, "Vc": None}] * 3

        def activate(self, k):
            events.append(("activate", k, list(_Cuda.entered)))

    class Eng:
        chunk_ok = False

        @staticmethod
        def reset():
            events.append(("reset", list(_Cuda.entered)))

    ss = SS()
    ss.eng = Eng()
    slot = slots.Slot(ss, None, 2)
    slot.reset()
    assert events == [("activate", 2, [3]), ("reset", [3])]
    assert _Cuda.entered == [3]


def test_slot_set_step_enters_the_card_context(monkeypatch):
    import kindi.spec as spec
    _Cuda.entered.clear()
    monkeypatch.setattr(slots, "cp", _Cp())
    seen = {}

    class Group:
        plan = types.SimpleNamespace(rv=types.SimpleNamespace(set=lambda arr: seen.setdefault("rv", arr)))

        @staticmethod
        def launch(vals=None):
            seen["launch"] = vals

    ss = object.__new__(slots.SlotSet)
    ss.eng = types.SimpleNamespace(ctx=16)
    ss.s = types.SimpleNamespace(card=3)
    ss.lock = threading.Lock()
    ss.batch = {1: Group()}
    monkeypatch.setattr(spec, "argmaxes", lambda eng, m: {0: 42})
    assert ss.step({0: (7, 3)}) == {0: 42}
    assert _Cuda.entered == [3]
    assert "rv" in seen and seen["launch"]["tok0"] == 7


class _HostEngine(object):
    def __init__(self, slot):
        self.slot = slot
        self.ctx = 16
        self.ylog = np.zeros(4, dtype=np.float32)
        self.ylog_n = 4
        self._M = [np.zeros((2, 2), dtype=np.float32)]
        self.syncs = 0
        self.steps, self.feeds = [], []
        self.closed = 0

    @property
    def M(self):
        self.syncs += 1
        return self._M

    def step(self, tok, pos):
        self.steps.append((tok, pos))
        self.ylog[:] = (pos, tok, self.slot, 0)
        return 100 * self.slot + tok

    def feed(self, tok, pos):
        self.feeds.append((tok, pos))

    def close(self):
        self.closed += 1


def test_engine_slots_run_host_engines_under_the_slot_guard(monkeypatch):
    """CPU/Arc slot adapter: host buffers, dynamic per-engine state and guarded passes."""
    monkeypatch.setattr(slots, "cp", object())        # host path must not touch CuPy
    e0, e1 = _HostEngine(0), _HostEngine(1)
    ss = slots.EngineSlots([e0, e1], log=lambda *a: None)
    batcher = slots.Batcher(ss, wait_ms=0)
    s0, s1 = slots.Slot(ss, batcher, 0), slots.Slot(ss, batcher, 1)
    assert isinstance(batcher.ylog[0], np.ndarray) and isinstance(batcher.aout[0], np.ndarray)
    assert s0.M is e0._M and s1.M is e1._M and e0.syncs == e1.syncs == 1
    keep = ([np.zeros(4, dtype=np.float32) for _ in range(2)],
            [np.zeros(1, dtype=np.int32) for _ in range(2)])
    assert ss.step({0: (5, 3)}, keep=keep) == {0: 5}
    assert e0.steps == [(5, 3)] and e1.steps == []
    assert keep[0][0].tolist() == [3.0, 5.0, 0.0, 0.0] and keep[1][0][0] == 5
    assert ss.step({0: (5, 3), 1: (6, 4)}, keep=keep) == {0: 5, 1: 106}
    assert keep[0][1].tolist() == [4.0, 6.0, 1.0, 0.0] and ss.active == 0
    s0.feed_batch([7, 8, 9], 2)
    assert e0.feeds == [(7, 2), (8, 3), (9, 4)]

    entered = threading.Event()
    before = len(e1.steps)

    def contender():
        entered.set()
        ss.step({1: (4, 5)})

    with s0.state_guard():
        t = threading.Thread(target=contender, daemon=True)
        t.start()
        time.sleep(0.05)
        assert entered.is_set() and len(e1.steps) == before   # the pass waits for the guard
    t.join(2.0)
    assert e1.steps[before:] == [(4, 5)]
    ss.close()
    ss.close()
    assert e1.closed == 1 and e0.closed == 0
    assert s1.M is e1._M and e1.syncs == 2


def test_slots_module_imports_without_cupy():
    """CPU-only installs have no CuPy; the host slot adapter must still import."""
    code = ("import sys; sys.modules['cupy'] = None; import kindi.slots as s; "
            "assert s.cp is None")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
