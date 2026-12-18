"""The batcher must not hand a dead request's token to the next request on the same slot.

The second review pass left this open in `docs/development/AUDIT-TRIAGE-20261128.md`
(`slots.py:198-217`): a slot thread that dies between a pass and its own `results.pop()`
leaves the pass's token in `Batcher.results[k]`, and slot indices are reused, so the next
request's first `_step` found `k in results` and returned that stale token - one wrong
decode step with no error anywhere.

CPU-reachable: `Batcher` only touches cupy in `__init__` (a device context and two zero
vectors), so a stub module stands in for it and the scheduler itself runs for real.
"""
import threading
import types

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
