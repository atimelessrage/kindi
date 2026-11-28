# SPDX-License-Identifier: AGPL-3.0-only
"""Contract: a plan-engine call leaves the process's CUDA context as it found it.

Requirement (docs/CONFIGURATION-REFERENCE.md, `KINDI_CARDS`, and the two-card layout in
`tp.py`'s module docstring): the plan engine runs each card's segments in that card's context, and
CuPy resolves every later call against whatever context is current. The observable post-condition
is therefore about the *caller*, not about the loop: after any call into the engine - returned or
raised - the current context is the one the caller had.

The CUDA driver is a hardware boundary (there is no device in the CPU gate), so it is the only
thing faked here; the fake records the current context, which is exactly what the contract is
about. No internal call count or order is asserted.

A launch error is the interesting case: before 2026-11-28 the restore only ran on the success
path, so a failed exchange left CuPy on card 1 for the rest of the process's life.
"""
import ctypes
from types import SimpleNamespace

import pytest

from kindi import tp

SEGMENTS = 2                    # plan segments per card: 2 cards x 2 = 4 launches per call
CALLER = 0xDEAD                 # the context the caller holds before it calls the engine


class _Drv(object):
    """The CUDA driver boundary: the current context, and a launch that can be told to fail."""

    def __init__(self, current=CALLER, fail_at=None):
        self.current = current
        self.fail_at = fail_at          # the launch number (1-based) that reports an error
        self.launches = 0

    def cuCtxGetCurrent(self, ref):
        ref._obj.value = self.current

    def cuCtxSetCurrent(self, h):
        self.current = h.value if isinstance(h, ctypes.c_void_p) else h

    def cuLaunchKernel(self, *args):
        self.launches += 1
        return 1 if self.fail_at is not None and self.launches >= self.fail_at else 0

    def cuEventSynchronize(self, e):
        return 0

    def cuEventRecord(self, e, stream):
        return 0


def _plan():
    segment = [("fn", (1, 1, 1), (1, 1, 1), None, None)]
    return SimpleNamespace(set=lambda *a: None, segs=[list(segment) for _ in range(SEGMENTS)])


def _card(n):
    return SimpleNamespace(card=n, ctxh=ctypes.c_void_p(0xC0 + n), events=[object() for _ in range(8)],
                           plan_feed=_plan(), plan_body=_plan(), plan_head=_plan(), plan_batch=_plan())


def _engine(chunk_ok=False):
    """A two-card engine over the fake cards: only the attributes the public calls touch."""
    eng = tp.TPEngine.__new__(tp.TPEngine)
    eng.partial = False
    eng.ctx = 64
    eng.cards = [_card(0), _card(1)]
    eng.NB = 2
    eng.batch_ok = True
    eng.chunk_ok = chunk_ok          # the chunked prompt path is off, so feed_batch takes the batch plan
    return eng


def _drive(monkeypatch, drv):
    monkeypatch.setattr(tp, "_drv", lambda: drv)
    return drv


def test_a_fed_token_leaves_the_engine_on_the_callers_context(monkeypatch):
    drv = _drive(monkeypatch, _Drv())
    eng = _engine()
    eng.feed(1, 0)
    assert drv.launches == 2 * SEGMENTS, "the fake plan did not exercise every card's segments"
    assert drv.current == CALLER


@pytest.mark.parametrize("fail_at", [1, 2, 3, 2 * SEGMENTS],
                         ids=lambda n: "fail-at-%d" % n)
def test_a_launch_failure_raises_and_still_returns_the_callers_context(monkeypatch, fail_at):
    """A failure at any point in the exchange (first card, second card, last launch) is contained."""
    drv = _drive(monkeypatch, _Drv(fail_at=fail_at))
    eng = _engine()
    with pytest.raises(RuntimeError, match="kernel launch failed"):
        eng.feed(1, 0)
    assert drv.current == CALLER


def test_a_batch_call_leaves_the_engine_on_the_callers_context(monkeypatch):
    drv = _drive(monkeypatch, _Drv())
    _engine().feed_batch([1, 2], 0)
    assert drv.current == CALLER


@pytest.mark.parametrize("fail_at", [1, 2 * SEGMENTS], ids=lambda n: "fail-at-%d" % n)
def test_a_failed_batch_launch_raises_and_still_returns_the_callers_context(monkeypatch, fail_at):
    drv = _drive(monkeypatch, _Drv(fail_at=fail_at))
    with pytest.raises(RuntimeError, match="kernel launch failed"):
        _engine().feed_batch([1, 2], 0)
    assert drv.current == CALLER


def test_a_second_call_starts_from_the_callers_context_after_a_failure(monkeypatch):
    """State-machine law: a failed call must not leave state that changes the next call's starting point."""
    drv = _Drv(fail_at=2)
    _drive(monkeypatch, drv)
    eng = _engine()
    with pytest.raises(RuntimeError):
        eng.feed(1, 0)
    drv.fail_at = None
    drv.launches = 0
    eng.feed(1, 0)
    assert drv.current == CALLER
