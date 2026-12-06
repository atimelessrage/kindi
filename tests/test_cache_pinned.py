# SPDX-License-Identifier: AGPL-3.0-only
"""A checkpoint copy that cannot get pinned memory is counted, not silently downgraded.

The 2026-11-29 17:36 review called the pinned default a CRITICAL. The default is a measured choice
(WDDM pageable copies: 1.52 s -> 0.98 s to the first token on a GTX 1070, issue #4) and the
fallback is already a plain host copy, so a missing pinned pool cannot fail a request. What was
missing is the other half of `Openings.save_failures`: nothing said how often the fast path was not
taken, so a host running entirely on pageable checkpoints looked the same in /metrics as one that was
not. These tests pin the count (no device needed: `cache.cp` is replaced by a stub).
"""
import threading

import numpy as np
import pytest

from kindi import cache


class _Array(object):
    """Just enough of a CuPy array for `_host_ckpt`/`_host`."""

    nbytes, dtype, size, shape = 32, np.dtype(np.float32), 8, (8,)

    def get(self, out=None):
        if out is None:
            return np.zeros(self.shape, self.dtype)
        out[...] = 0
        return out


class _Cuda(object):
    calls = 0

    @staticmethod
    def alloc_pinned_memory(nbytes):
        _Cuda.calls += 1
        raise MemoryError("pinned pool exhausted")


class _Cp(object):
    ndarray = _Array
    cuda = _Cuda


@pytest.fixture
def stub_cupy(monkeypatch):
    monkeypatch.setattr(cache, "cp", _Cp)
    monkeypatch.setattr(cache, "PINNED", True)
    monkeypatch.setattr(cache, "PINNED_FALLBACKS", 0)
    _Cuda.calls = 0
    return _Cuda


def test_a_failed_pinned_checkpoint_copy_is_counted_and_still_copies(stub_cupy):
    before = cache.pinned_fallbacks()
    h = cache._host_ckpt(_Array())
    assert cache.pinned_fallbacks() == before + 1
    assert stub_cupy.calls == 1
    assert np.array_equal(h, np.zeros((8,), np.float32))       # the plain copy, not an error


def test_a_failed_pinned_block_copy_is_counted_and_asks_for_the_plain_path(stub_cupy):
    before = cache.pinned_fallbacks()
    assert cache._pinned(1024) is None
    assert cache.pinned_fallbacks() == before + 1


def test_the_pinned_fallback_counter_does_not_lose_concurrent_increments(monkeypatch):
    monkeypatch.setattr(cache, "PINNED_FALLBACKS", 0)

    def worker():
        for _ in range(1000):
            cache._note_pinned_fallback()

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert cache.pinned_fallbacks() == 8000


def test_a_successful_pin_is_not_counted(monkeypatch):
    class _Ok(object):
        @staticmethod
        def alloc_pinned_memory(nbytes):
            return bytearray(int(nbytes))

    class _CpOk(object):
        ndarray = _Array
        cuda = _Ok

    monkeypatch.setattr(cache, "cp", _CpOk)
    monkeypatch.setattr(cache, "PINNED", True)
    monkeypatch.setattr(cache, "PINNED_FALLBACKS", 0)
    h = cache._host_ckpt(_Array())
    assert cache.pinned_fallbacks() == 0
    assert h.shape == (8,)
