# SPDX-License-Identifier: AGPL-3.0-only
"""Qwen4 Arc experts: exact routed sums, the bounded hot set and its eviction.

The fake model is a real memmap of Q4_K gate/up and IQ4_XS down expert bytes.  The expected
value decodes those same bytes with ``kindi.qwen4exp_quant.decode`` and does the reference's
softmax-top-k -> SiLU(gate)*up -> down -> weighted-sum arithmetic in NumPy, so a wrong expert
offset, a transposed down matrix or a lost slot weight cannot pass.
"""
import os

import numpy as np
import pytest

from kindi import qwen4exp_arc as arc
from kindi import qwen4exp_quant as Q
from kindi.intel_cl import CLAllocationError

H = 2048
FF = 512
E = 4
GATE_ROWS, GATE_COLS = FF, H
DOWN_ROWS, DOWN_COLS = H, FF


def _q4k_raw(rows, cols, seed=0, d=0.03125, experts=1):
    nb = rows * cols // 256 * experts
    rng = np.random.default_rng(seed)
    raw = np.empty((nb, 144), dtype=np.uint8)
    raw[:, 0:2] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
    raw[:, 2:4] = np.frombuffer(np.float16(d / 2).tobytes(), dtype=np.uint8)
    raw[:, 4:16] = rng.integers(0, 256, size=(nb, 12), dtype=np.uint8)
    raw[:, 16:144] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
    return raw.tobytes()


def _iq4xs_raw(rows, cols, seed=0, d=0.03125, experts=1):
    nb = rows * cols // 256 * experts
    rng = np.random.default_rng(seed)
    raw = np.empty((nb, 136), dtype=np.uint8)
    raw[:, 0:2] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
    raw[:, 2:4] = rng.integers(0, 256, size=(nb, 2), dtype=np.uint8)
    raw[:, 4:8] = rng.integers(0, 256, size=(nb, 4), dtype=np.uint8)
    raw[:, 8:136] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
    return raw.tobytes()


def _round_d(rows, cols, seed, d=0.03125):
    return _q4k_raw(rows, cols, seed=seed, d=d, experts=E)


def _round_down(rows, cols, seed, d=0.03125):
    return _iq4xs_raw(rows, cols, seed=seed, d=d, experts=E)


class _W(object):
    def __init__(self, t):
        self.t = t


class _Model(object):
    L = 1

    def __init__(self, t):
        self.w = _W(t)


def _files(tmp_path, seed=0):
    specs = {
        "ffn_gate_exps.weight": (GATE_COLS, GATE_ROWS, Q.Q4_K,
                                 _round_d(GATE_ROWS, GATE_COLS, seed, d=0.001)),
        "ffn_up_exps.weight": (GATE_COLS, GATE_ROWS, Q.Q4_K,
                               _round_d(GATE_ROWS, GATE_COLS, seed + 1, d=0.001)),
        "ffn_down_exps.weight": (DOWN_COLS, DOWN_ROWS, Q.IQ4_XS,
                                 _round_down(DOWN_ROWS, DOWN_COLS, seed + 2, d=0.001)),
    }
    t = {}
    for i, (name, (cols, rows, ty, raw)) in enumerate(sorted(specs.items())):
        path = tmp_path / ("%d.bin" % i)
        path.write_bytes(raw)
        mm = np.memmap(path, np.uint8, mode="r")
        t["blk.0." + name] = (mm, 0, [cols, rows, E], ty)
    return _Model(t)


def _want(x, ids, weights, model):
    from kindi.qwen4exp_quant import decode

    out = np.zeros_like(x, dtype=np.float32)
    for expert in np.unique(ids).tolist():
        tok, slot = np.where(ids == expert)
        xe = x[tok]
        mats = []
        for name in arc.EXPERT_NAMES:
            mm, base, ne, ty = model.w.t["blk.0." + name]
            n = ne[0] * ne[1]
            size = Q.nbytes(ty, n)
            raw = mm[expert * size:(expert + 1) * size]
            mats.append(decode(ty, bytes(raw), n).reshape(ne[1], ne[0]))
        wg, wu, wd = mats
        ye = (xe @ wg.T)
        ye = (ye / (1.0 + np.exp(-ye))) * (xe @ wu.T)
        ye = ye @ wd.T
        out[tok] += ye * weights[tok, slot][:, None]
    return out


@pytest.fixture(scope="module")
def device_name():
    return os.environ.get("KINDI_QWEN4_ARC_DEVICE") or "Arc"


def _experts(model, device_name, hot_gb):
    try:
        return arc.ArcExperts(model, device_name=device_name, hot_gb=hot_gb, log=lambda *a: None)
    except RuntimeError as exc:
        pytest.skip("Intel OpenCL device %r unavailable: %s" % (device_name, exc))


def test_the_default_hot_set_follows_the_device_memory():
    # A quarter of the card stays free, at least 2 and at most 4 GiB; 13 GiB is the
    # measured A770 cap.  The free figure, when a backend reports one, wins.
    assert arc.auto_hot_gb(15932) == pytest.approx(11.67, abs=0.01)
    assert arc.auto_hot_gb(8192) == 6.0
    assert arc.auto_hot_gb(4096) == 2.0
    assert arc.auto_hot_gb(2048) == 0.0          # no room: stream every expert
    assert arc.auto_hot_gb(1024) == 0.0
    assert arc.auto_hot_gb(65536) == 13.0
    assert arc.auto_hot_gb(None) == arc.DEFAULT_HOT_GB
    assert arc.auto_hot_gb(15932, 2048) == 1.5
    assert arc.auto_hot_gb(15932, 256) == 0.0
    assert arc.auto_hot_gb(15932, 0) == 0.0
    assert arc.auto_hot_gb(4096, 8192) == 3.5      # a free report cannot exceed the card
    assert arc.auto_hot_gb(15932, 65536) == 13.0


def test_duplicate_expert_slots_accumulate():
    """Two slots that name the same expert must add, not overwrite, the contribution."""
    out = np.zeros((1, 2), dtype=np.float32)
    arc._accumulate(out, np.array([0, 0]), np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    np.testing.assert_array_equal(out, np.array([[4.0, 6.0]], dtype=np.float32))


def _oom_device(budget):
    """An ArcExperts shell whose forward path records the budget of each attempt."""
    from collections import OrderedDict

    dev = object.__new__(arc.ArcExperts)
    dev.cache, dev.bytes, dev.budget = OrderedDict({"old": object()}), 123, budget
    dev._drop = lambda key: dev.cache.pop(key, None)
    dev.oom_fallbacks = 0
    dev._closed = False
    dev.log = lambda *a: None
    dev._experts = lambda layer, name: 4
    dev.attempts = []

    def impl(layer, x, ids, weights):
        dev.attempts.append(dev.budget)
        if dev.failures:
            dev.failures -= 1
            raise CLAllocationError("clCreateBuffer_gate", -4)
        return np.zeros_like(x)

    dev._forward_validated = impl
    dev.failures = 0
    return dev


def test_an_allocation_failure_halves_the_hot_set_and_retries():
    """A display/other-process allocation must not turn every request into a failure."""
    budget = 8 << 30
    dev = _oom_device(budget)
    dev.failures = 1
    x = np.zeros((1, 2), dtype=np.float32)
    got = dev.forward(1, x, np.array([[2]], dtype=np.int64), np.array([[0.5]], dtype=np.float32))
    np.testing.assert_array_equal(got, np.zeros_like(x))
    assert dev.attempts == [budget, budget // 2]
    assert dev.budget == budget // 2 and dev.oom_fallbacks == 1
    assert not dev.cache and dev.bytes == 0, "the real hot-set cache must be released"


def test_a_second_allocation_failure_disables_the_hot_set_and_streams():
    budget = 2 << 30
    dev = _oom_device(budget)
    dev.failures = 2
    x = np.zeros((1, 2), dtype=np.float32)
    got = dev.forward(1, x, np.array([[2]], dtype=np.int64), np.array([[0.5]], dtype=np.float32))
    np.testing.assert_array_equal(got, np.zeros_like(x))
    assert dev.attempts == [budget, budget // 2, 0]
    assert dev.budget == 0 and dev.oom_fallbacks == 2
    assert not dev.cache and dev.bytes == 0


def test_a_non_allocation_error_is_not_retried():
    dev = _oom_device(8 << 30)

    def bad(layer, x, ids, weights):
        raise ValueError("ids outside 0..3")

    dev._forward_validated = bad
    with pytest.raises(ValueError, match="outside"):
        dev.forward(1, np.zeros((1, 2), dtype=np.float32), np.array([[2]]),
                    np.array([[0.5]], dtype=np.float32))
    assert dev.budget == 8 << 30 and dev.oom_fallbacks == 0


def test_same_hex_text_or_a_launch_error_does_not_evict_the_hot_set():
    """Only a typed clCreateBuffer failure is a cache-budget signal."""
    budget = 8 << 30
    for exc in (ValueError("clCreateBuffer_gate returned 0xfffffffc"),
                ValueError("clEnqueueNDRangeKernel returned 0xfffffffb"),
                CLAllocationError("clCreateBuffer_weights", -61)):
        dev = _oom_device(budget)

        def bad(layer, x, ids, weights, exc=exc):
            raise exc

        dev._forward_validated = bad
        with pytest.raises(ValueError):
            dev.forward(1, np.zeros((1, 2), dtype=np.float32), np.array([[2]]),
                        np.array([[0.5]], dtype=np.float32))
        assert dev.budget == budget and dev.oom_fallbacks == 0
        assert "old" in dev.cache


def test_auto_hot_set_uses_a_free_memory_report(monkeypatch):
    """A backend that reports 2 GiB free on a 16 GiB card must not pick 11.7 GiB."""
    class FakeQ5(object):
        def __init__(self, *a, **k):
            self.info = {"global_mem_mib": 15932, "free_mem_mib": 2048}
            self.device_name = "fake Arc"

        def close(self):
            pass

    class FakeKernel(object):
        def __init__(self, *a, **k):
            pass

    class Model(object):
        w = {}

    monkeypatch.setattr(arc, "Q5KMatVec", FakeQ5)
    monkeypatch.setattr(arc, "Q4KMatVec", FakeKernel)
    monkeypatch.setattr(arc, "IQ4XSMatVec", FakeKernel)
    monkeypatch.setattr(arc, "Q6KMatVec", FakeKernel)
    dev = arc.ArcExperts(Model(), hot_gb=None, log=lambda *a: None)
    assert dev.hot_auto and dev.budget == int(1.5 * (1 << 30))
    dev.close()


def test_a_bad_hot_env_closes_the_device(monkeypatch):
    class FakeQ5(object):
        made = []

        def __init__(self, *a, **k):
            self.info = {"global_mem_mib": 15932}
            self.device_name = "fake Arc"
            self.closed = False
            FakeQ5.made.append(self)

        def close(self):
            self.closed = True

    class FakeKernel(object):
        def __init__(self, *a, **k):
            pass

    class Model(object):
        w = {}

    monkeypatch.setattr(arc, "Q5KMatVec", FakeQ5)
    monkeypatch.setattr(arc, "Q4KMatVec", FakeKernel)
    monkeypatch.setattr(arc, "IQ4XSMatVec", FakeKernel)
    monkeypatch.setattr(arc, "Q6KMatVec", FakeKernel)
    log = lambda *a: None

    monkeypatch.delenv("KINDI_QWEN4_HOT_GB", raising=False)
    dev = arc.ArcExperts(Model(), hot_gb=None, log=log)
    assert dev.budget == int(arc.auto_hot_gb(15932) * (1 << 30)) and dev.hot_auto
    dev.close()

    monkeypatch.setenv("KINDI_QWEN4_HOT_GB", "1.5")
    dev = arc.ArcExperts(Model(), hot_gb=None, log=log)
    assert dev.budget == int(1.5 * (1 << 30)) and not dev.hot_auto
    dev.close()

    dev = arc.ArcExperts(Model(), hot_gb=4, log=log)
    assert dev.budget == 4 * (1 << 30) and not dev.hot_auto
    dev.close()

    monkeypatch.setenv("KINDI_QWEN4_HOT_GB", "bad")
    before = len(FakeQ5.made)
    with pytest.raises(ValueError, match="hot_gb must be a number"):
        arc.ArcExperts(Model(), hot_gb=None, log=log)
    assert FakeQ5.made[before].closed


def test_a_child_kernel_failure_closes_the_owner(monkeypatch):
    class FakeQ5(object):
        made = []

        def __init__(self, *a, **k):
            self.info = {"global_mem_mib": 15932}
            self.device_name = "fake Arc"
            self.closed = False
            FakeQ5.made.append(self)

        def close(self):
            self.closed = True

    class Good(object):
        def __init__(self, *a, **k):
            pass

    class Bad(object):
        def __init__(self, *a, **k):
            raise RuntimeError("kernel build failed")

    class Model(object):
        w = {}

    monkeypatch.setattr(arc, "Q5KMatVec", FakeQ5)
    monkeypatch.setattr(arc, "Q4KMatVec", Good)
    monkeypatch.setattr(arc, "IQ4XSMatVec", Bad)
    monkeypatch.setattr(arc, "Q6KMatVec", Good)
    before = len(FakeQ5.made)
    with pytest.raises(RuntimeError, match="kernel build failed"):
        arc.ArcExperts(Model(), hot_gb=1, log=lambda *a: None)
    assert FakeQ5.made[before].closed


def test_routed_experts_match_the_decoded_reference(tmp_path, device_name):
    model = _files(tmp_path, seed=3)
    x = np.random.default_rng(4).standard_normal((2, H)).astype(np.float32)
    ids = np.array([[0, 1], [1, 0]], dtype=np.int64)
    weights = np.array([[0.6, 0.4], [0.5, 0.5]], dtype=np.float32)
    dev = _experts(model, device_name, 0)
    try:
        got = dev.forward(0, x, ids, weights)
        want = _want(x, ids, weights, model)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-3)
        assert got.shape == x.shape
        assert dev.stats()["experts"] == 0          # hot_gb=0 streams every expert once
        assert dev.stats()["uploads"] == 6          # two experts x three matrices
    finally:
        dev.close()


def test_the_hot_set_keeps_and_reuses_an_expert(tmp_path, device_name):
    model = _files(tmp_path, seed=5)
    x = np.random.default_rng(6).standard_normal((1, H)).astype(np.float32)
    ids = np.array([[0, 1]], dtype=np.int64)
    weights = np.array([[0.5, 0.5]], dtype=np.float32)
    need = 2 * Q.nbytes(Q.Q4_K, GATE_ROWS * GATE_COLS) + Q.nbytes(Q.IQ4_XS, DOWN_ROWS * DOWN_COLS)
    dev = _experts(model, device_name, need * 2.5 / (1 << 30))
    try:
        first = dev.forward(0, x, ids, weights)
        second = dev.forward(0, x, ids, weights)
        np.testing.assert_array_equal(first, second)
        stats = dev.stats()
        assert stats["experts"] == 2 and stats["hits"] == 2 and stats["misses"] == 2
        assert stats["bytes"] == 2 * need
    finally:
        dev.close()


def test_an_expert_beyond_the_budget_is_released_after_use(tmp_path, device_name):
    model = _files(tmp_path, seed=7)
    x = np.random.default_rng(8).standard_normal((1, H)).astype(np.float32)
    ids = np.array([[0, 1]], dtype=np.int64)
    weights = np.array([[0.5, 0.5]], dtype=np.float32)
    dev = _experts(model, device_name, 0)
    try:
        dev.forward(0, x, ids, weights)
        assert dev.stats()["experts"] == 0 and dev.stats()["bytes"] == 0
        assert len(dev.q4.buffers) == 0 and len(dev.iq4xs.buffers) == 0
    finally:
        dev.close()


def test_the_lru_evicts_to_stay_inside_the_budget(tmp_path, device_name):
    model = _files(tmp_path, seed=9)
    x = np.random.default_rng(10).standard_normal((2, H)).astype(np.float32)
    ids = np.array([[0, 1], [2, 3]], dtype=np.int64)
    weights = np.full((2, 2), 0.5, dtype=np.float32)
    need = 2 * Q.nbytes(Q.Q4_K, GATE_ROWS * GATE_COLS) + Q.nbytes(Q.IQ4_XS, DOWN_ROWS * DOWN_COLS)
    dev = _experts(model, device_name, need * 2.5 / (1 << 30))
    try:
        got = dev.forward(0, x, ids, weights)
        want = _want(x, ids, weights, model)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-3)
        stats = dev.stats()
        assert stats["experts"] == 2 and stats["bytes"] <= dev.budget
        assert stats["evictions"] == 2
    finally:
        dev.close()


def test_an_unknown_expert_and_a_bad_shape_are_refused(tmp_path, device_name):
    model = _files(tmp_path, seed=11)
    dev = _experts(model, device_name, 0)
    try:
        x = np.zeros((1, H), dtype=np.float32)
        with pytest.raises(ValueError, match="outside"):
            dev.forward(0, x, np.array([[E, 0]]), np.array([[0.5, 0.5]], dtype=np.float32))
        with pytest.raises(ValueError, match="must be"):
            dev.forward(0, x, np.array([[0]]), np.array([[0.5, 0.5]], dtype=np.float32))
    finally:
        dev.close()


def test_expert_ids_are_validated_before_the_hot_set_is_touched():
    """Floats, strings, bools and out-of-range ids must not truncate or evict."""
    dev = arc.ArcExperts.__new__(arc.ArcExperts)
    dev._closed = False
    dev._experts = lambda layer, name: E
    sentinel = object()
    dev.cache = {(9, 9): sentinel}
    dev.bytes = 123
    dev.evictions = 0
    x = np.zeros((1, H), dtype=np.float32)
    weights = np.ones((1, 1), dtype=np.float32)
    for bad in (np.array([[1.5]]), np.array([["1"]]), np.array([[True]])):
        with pytest.raises(ValueError, match="integer array"):
            dev.forward(0, x, bad, weights)
    for bad in (np.array([[-1]]), np.array([[E]])):
        with pytest.raises(ValueError, match="outside 0"):
            dev.forward(0, x, bad, weights)
    with pytest.raises(ValueError, match="outside 0"):
        dev._ensure(0, E)
    assert dev.cache == {(9, 9): sentinel} and dev.bytes == 123 and dev.evictions == 0


def test_close_is_idempotent(tmp_path, device_name):
    dev = _experts(_files(tmp_path, seed=13), device_name, 0)
    dev.close()
    dev.close()
    with pytest.raises(RuntimeError, match="closed"):
        dev.forward(0, np.zeros((1, H), dtype=np.float32), np.array([[0]]),
                    np.array([[1.0]], dtype=np.float32))


def test_a_token_count_mismatch_is_a_value_error_before_indexing(tmp_path, device_name):
    model = _files(tmp_path, seed=17)
    dev = _experts(model, device_name, 0)
    try:
        with pytest.raises(ValueError, match="must be"):
            dev.forward(0, np.zeros((2, H), dtype=np.float32),
                        np.array([[0, 1]], dtype=np.int64),
                        np.array([[0.5, 0.5]], dtype=np.float32))
    finally:
        dev.close()


def test_an_expert_larger_than_the_budget_is_not_cached(tmp_path, device_name):
    model = _files(tmp_path, seed=19)
    x = np.random.default_rng(20).standard_normal((1, H)).astype(np.float32)
    ids = np.array([[0, 1]], dtype=np.int64)
    weights = np.array([[0.5, 0.5]], dtype=np.float32)
    need = 2 * Q.nbytes(Q.Q4_K, GATE_ROWS * GATE_COLS) + Q.nbytes(Q.IQ4_XS, DOWN_ROWS * DOWN_COLS)
    dev = _experts(model, device_name, need * 0.99 / (1 << 30))
    try:
        got = dev.forward(0, x, ids, weights)
        want = _want(x, ids, weights, model)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-3)
        assert dev.stats()["experts"] == 0 and dev.stats()["bytes"] == 0
    finally:
        dev.close()


def test_q6_k_is_a_runnable_expert_type():
    assert Q.Q6_K in arc.KERNELS


def _q6k_raw(rows, cols, seed=0, d=1e-6, experts=1):
    nb = rows * cols // 256 * experts
    rng = np.random.default_rng(seed)
    raw = np.empty((nb, 210), dtype=np.uint8)
    raw[:, 0:128] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
    raw[:, 128:192] = rng.integers(0, 256, size=(nb, 64), dtype=np.uint8)
    raw[:, 192:208] = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
    raw[:, 208:210] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
    return raw.tobytes()


def test_q6_k_experts_are_dispatched_to_the_q6_kernel(tmp_path, device_name):
    raw_gate = _q6k_raw(GATE_ROWS, GATE_COLS, seed=41, experts=E)
    raw_up = _q6k_raw(GATE_ROWS, GATE_COLS, seed=42, experts=E)
    raw_down = _q6k_raw(DOWN_ROWS, DOWN_COLS, seed=43, experts=E)
    t = {}
    for i, (name, cols, rows, raw) in enumerate((
            ("ffn_gate_exps.weight", GATE_COLS, GATE_ROWS, raw_gate),
            ("ffn_up_exps.weight", GATE_COLS, GATE_ROWS, raw_up),
            ("ffn_down_exps.weight", DOWN_COLS, DOWN_ROWS, raw_down))):
        path = tmp_path / ("q6-%d.bin" % i)
        path.write_bytes(raw)
        t["blk.0." + name] = (np.memmap(path, np.uint8, mode="r"), 0, [cols, rows, E], Q.Q6_K)
    model = _Model(t)
    x = np.random.default_rng(44).standard_normal((1, H)).astype(np.float32)
    ids = np.array([[0, 1]], dtype=np.int64)
    weights = np.array([[0.5, 0.5]], dtype=np.float32)
    dev = _experts(model, device_name, 1)
    try:
        got = dev.forward(0, x, ids, weights)
        want = _want(x, ids, weights, model)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-3)
    finally:
        dev.close()


def test_forward_one_accumulates_duplicate_slots_and_batches_mixed_families():
    """The decode fast path must add every slot's weight, not keep the last one, and batch each
    kernel family separately."""
    from kindi import qwen4exp_quant as Q

    batches = {"q4": [], "iq4xs": []}

    class FakeChild(object):
        def __init__(self, family):
            self.family = family
            self.calls = []

        def matmul_batch(self, items):
            keys = [k for k, _x in items]
            self.calls.append(keys)
            out = []
            for k, x in items:
                expert = int(k[1:])
                if k.startswith("g"):
                    value = np.float32(expert + 0.5)
                elif k.startswith("u"):
                    value = np.float32(1.0)
                else:
                    out.append((np.float32(expert + 1.0) * x).astype(np.float32))
                    continue
                out.append(np.full((1, x.shape[1]), value, dtype=np.float32))
            batches[self.family].extend(keys)
            return out

    dev = object.__new__(arc.ArcExperts)
    child_g, child_d = FakeChild("q4"), FakeChild("iq4xs")
    dev._kernels = {"q4": child_g, "iq4xs": child_d}
    dev.budget = 100
    dev.log = lambda *a: None
    dev._matrix = lambda layer, name: (2, 2, Q.IQ4_XS if "down" in name else Q.Q4_K, 1, None, 0)
    dev._ensure = lambda layer, expert: (
        ("ffn_gate_exps.weight", "g%d" % expert),
        ("ffn_up_exps.weight", "u%d" % expert),
        ("ffn_down_exps.weight", "d%d" % expert),
    )
    released = []
    dev._release_once = lambda layer, expert, made: released.append(expert)
    dev._forward_each = lambda *a, **k: pytest.fail("budget should fit these experts")

    x = np.array([[2.0, 3.0]], dtype=np.float32)
    ids_row = np.array([0, 0, 1], dtype=np.int64)
    weights = np.array([0.5, 1.25, 2.0], dtype=np.float32)
    got = dev._forward_one(0, x, ids_row, weights)
    silu_half = float(arc._silu(np.array([0.5], dtype=np.float32))[0])
    silu_one = float(arc._silu(np.array([1.5], dtype=np.float32))[0])
    want = silu_half * 1.0 * (0.5 + 1.25) * 1.0 + silu_one * 1.0 * 2.0 * 2.0
    np.testing.assert_allclose(got, np.full((1, 2), want, dtype=np.float32))
    assert batches["q4"] == ["g0", "u0", "g1", "u1"]
    assert batches["iq4xs"] == ["d0", "d1"]
    assert released == [0, 1]


def test_forward_one_falls_back_when_the_layer_does_not_fit_the_budget():
    dev = object.__new__(arc.ArcExperts)
    dev.budget = 1
    dev.log = lambda *a: None
    dev._matrix = lambda layer, name: (2, 2, 1, 1, None, 0)
    seen = []
    dev._forward_each = lambda layer, x, ids, weights: seen.append((layer, x.shape, ids.tolist())) or np.ones_like(x)
    dev._ensure = lambda *a: pytest.fail("must not upload when the layer does not fit")
    x = np.array([[2.0, 3.0]], dtype=np.float32)
    out = dev._forward_one(0, x, np.array([0, 1], dtype=np.int64), np.array([1.0, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(out, np.ones_like(x))
    assert seen == [(0, (1, 2), [[0, 1]])]
