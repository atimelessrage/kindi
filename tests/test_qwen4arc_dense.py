# SPDX-License-Identifier: AGPL-3.0-only
"""The dense Q8_0 products of Qwen4 on the Arc: the hook contract, the shared-expert layout and the
real-file agreement with the C host path.

The fake-model tests check each kind against ``kindi.intel_q8k.reference_gemv`` on the same bytes, so
a swapped q/k/v slice, a gate/up swap or a wrong shared down cannot pass.  The real-file test runs
the five-id benchmark prompt on both paths with an all-zero expert hook and compares the logits:
the two paths differ only in summation order, so they must agree to a small tolerance.
"""
import ctypes
import os

import numpy as np
import pytest

from kindi import intel_q8k as q8
from kindi import qwen4arc_dense as dense
from kindi import qwen4moe_c
from kindi.qwen4exp_quant import Q5_K, Q8_0

DEVICE = os.environ.get("KINDI_Q8K_DEVICE") or "Arc"
REAL = os.environ.get("KINDI_QWEN4_TEST_FILE")
PROMPT = [760, 6511, 314, 9338, 369]
WIDTH = 2048


def q8k_raw(rows, cols, seed=0):
    """Q8_0 bytes with the signed-value range a real file shows (|q| <= 32), so the dot products
    keep the magnitudes the tolerance is set for."""
    rng = np.random.default_rng(seed)
    nb = rows * cols // 32
    raw = np.empty((nb, 34), dtype=np.uint8)
    raw[:, 0:2] = np.frombuffer(np.float16(0.02).tobytes(), dtype=np.uint8)
    raw[:, 2:34] = (rng.integers(-32, 32, size=(nb, 32)) & 0xFF).astype(np.uint8)   # int8 -32..31
    return raw.tobytes()


class FakeWeights(object):
    def __init__(self, table):
        self.t = table


class FakeModel(object):
    def __init__(self, table, nl):
        self.w = FakeWeights(table)
        self.nl = nl


def fake_table(seed=0):
    """Three layers: layer 1 has attention, 0 and 2 have only the shared expert."""
    table, total = {}, 0
    tensors = []
    for layer, attn in ((0, False), (1, True), (2, False)):
        if attn:
            tensors += [(layer, "attn_q", 8192, WIDTH), (layer, "attn_k", 512, WIDTH),
                        (layer, "attn_v", 512, WIDTH), (layer, "attn_output", 2048, 4096)]
        tensors += [(layer, "ffn_gate_shexp", 512, WIDTH), (layer, "ffn_up_shexp", 512, WIDTH),
                    (layer, "ffn_down_shexp", 2048, 512)]
    for i, (layer, name, rows, cols) in enumerate(tensors):
        raw = q8k_raw(rows, cols, seed=seed + i)
        table["blk.%d.%s.weight" % (layer, name)] = (raw, 0, [cols, rows], Q8_0)
        total += len(raw)
    return table, total


def make(table, nl=3):
    try:
        return dense.ArcDense(FakeModel(table, nl), device_name=DEVICE, log=None)
    except RuntimeError as exc:
        pytest.skip("Intel OpenCL device %r unavailable: %s" % (DEVICE, exc))


def close(got, want, err=""):
    """Device against CPU for the same bytes: the only difference is summation order, so the
    tolerance is relative to the largest value in the row (a near-cancellation is not a defect)."""
    atol = 1e-4 * max(1.0, float(np.abs(want).max()))
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=atol, err_msg=err)


def buffers(*arrays):
    """ctypes float32 buffers filled with ``arrays`` (the hook's inputs and outputs), and their views."""
    holders = []
    for a in arrays:
        data = np.ascontiguousarray(a, dtype=np.float32).ravel()
        h = (ctypes.c_float * data.size)(*data)
        holders.append(h)
    return holders, [np.frombuffer(h, dtype=np.float32).reshape(a.shape)
                     for h, a in zip(holders, arrays, strict=True)]


def test_arc_dense_uploads_only_the_dense_q8_0_tensors():
    table, total = fake_table()
    a = make(table)
    try:
        assert a.attn_layers == [1]
        assert a.keys[(1, "attn_q")] == "1:attn_q"
        assert a.shapes[(1, "attn_q")] == (8192, WIDTH)
        assert a.shapes[(1, "ffn_gate_shexp")] == (1024, WIDTH)      # gate and up in one buffer
        assert a.shapes[(0, "ffn_down_shexp")] == (2048, 512)
        per_attn = 8192 * WIDTH + 2 * 512 * WIDTH + 2048 * 4096
        want = (per_attn + 3 * (2 * 512 * WIDTH + 2048 * 512)) // 32 * 34
        assert a.q8.bytes == want == total
    finally:
        a.close()


def test_arc_dense_rejects_a_tensor_of_another_type():
    table, _ = fake_table()
    table["blk.1.ffn_gate_shexp.weight"] = (b"", 0, [WIDTH, 512], Q5_K)
    try:
        dense.ArcDense(FakeModel(table, 3), device_name=DEVICE, log=None)
    except RuntimeError as exc:
        pytest.skip("Intel OpenCL device %r unavailable: %s" % (DEVICE, exc))
    except ValueError as exc:
        assert "is Q5_K, not Q8_0" in str(exc)
    else:
        raise AssertionError("a Q5_K shared expert must be refused, not silently mixed")


def test_arc_dense_kind0_matches_the_reference_for_q_k_and_v():
    table, _ = fake_table()
    a = make(table)
    try:
        x = np.random.default_rng(5).standard_normal((2, WIDTH)).astype(np.float32)
        hold, (vx, v0, v1, v2) = buffers(x, np.zeros((2, 8192), np.float32),
                                         np.zeros((2, 512), np.float32), np.zeros((2, 512), np.float32))
        assert a(1, 0, 2, ctypes.addressof(hold[0]), ctypes.addressof(hold[1]),
                 ctypes.addressof(hold[2]), ctypes.addressof(hold[3]))
        for name, view, rows in (("attn_q", v0, 8192), ("attn_k", v1, 512), ("attn_v", v2, 512)):
            raw = a._raw(1, name, rows, WIDTH)
            close(view, q8.reference_gemv(raw, rows, WIDTH, x), name)
    finally:
        a.close()


def test_arc_dense_kind1_and_kind2_match_the_reference():
    from kindi.qwen4arc_dense import silu

    table, _ = fake_table()
    a = make(table)
    try:
        rng = np.random.default_rng(6)
        xo = rng.standard_normal((1, 4096)).astype(np.float32)
        hold, (vx, vo) = buffers(xo, np.zeros((1, WIDTH), np.float32))
        assert a(1, 1, 1, ctypes.addressof(hold[0]), ctypes.addressof(hold[1]), None, None)
        close(vo, q8.reference_gemv(a._raw(1, "attn_output", 2048, 4096), 2048, 4096, xo), "attn_output")

        x = rng.standard_normal((1, WIDTH)).astype(np.float32)
        hold, (vx, vy) = buffers(x, np.zeros((1, WIDTH), np.float32))
        assert a(2, 2, 1, ctypes.addressof(hold[0]), ctypes.addressof(hold[1]), None, None)
        gate = q8.reference_gemv(a._raw(2, "ffn_gate_shexp", 512, WIDTH), 512, WIDTH, x)
        up = q8.reference_gemv(a._raw(2, "ffn_up_shexp", 512, WIDTH), 512, WIDTH, x)
        shd = silu(gate) * up
        close(vy, q8.reference_gemv(a._raw(2, "ffn_down_shexp", 2048, 512), 2048, 512, shd), "shexp down")
        assert a.calls == 2 and a.shd_tokens == 1
    finally:
        a.close()


def test_arc_dense_refuses_an_unknown_kind():
    table, _ = fake_table()
    a = make(table)
    try:
        with pytest.raises(ValueError, match="unknown dense kind"):
            a(1, 3, 1, 0, 0, 0, 0)
    finally:
        a.close()


@pytest.mark.skipif(not REAL, reason="set KINDI_QWEN4_TEST_FILE to a Qwen4 shard")
def test_the_real_file_logits_match_the_host_path():
    from kindi.cpu import _find_cc

    if not _find_cc():
        pytest.skip("no clang/cc to build the host library")
    m = qwen4moe_c.Model(REAL, ctx=64, log=lambda *a: None)
    m.set_experts_hook(lambda layer, x, ids, w: np.zeros_like(x))
    try:
        a = dense.ArcDense(m, device_name=DEVICE, log=None)
    except RuntimeError as exc:
        pytest.skip("Intel OpenCL device %r unavailable: %s" % (DEVICE, exc))
    try:
        m.reset()
        host = m.forward(PROMPT, all_rows=True)
        m.set_dense_hook(a, name="Arc dense")
        m.reset()
        got = m.forward(PROMPT, all_rows=True)
        assert a.attn_layers == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
        assert a.calls == 2 * len(a.attn_layers) + m.nl      # one call per layer for the whole prompt row
        assert a.tokens == len(PROMPT)
        delta = float(np.max(np.abs(got - host)))
        assert int(got[-1].argmax()) == int(host[-1].argmax())
        near = set(np.argsort(host[-1])[-8:].tolist()) & set(np.argsort(got[-1])[-8:].tolist())
        assert len(near) >= 7, "the two paths must rank the same tokens at the top (overlap %d of 8)" % len(near)
        # Not an error bound: fnmodel.c feeds these products int8 activations, while the card keeps
        # f32 activations and f32 accumulation, so the card is the closer of the two to the weights.
        assert delta < 1.0, "max |dlogit| %.4f between the host and card dense paths" % delta
    finally:
        m.set_dense_hook(None)       # detach before the buffers go away
        a.close()


def test_arc_dense_close_is_idempotent_and_closed_calls_return_false(monkeypatch):
    class FakeQ8(object):
        device_name, bytes = "fake Arc", 0

        def __init__(self, device_name=None, device=0):
            self.closed = 0

        def add(self, *a, **k):
            pass

        def close(self):
            self.closed += 1

    monkeypatch.setattr(dense, "Q8KMatVec", FakeQ8)
    table, _ = fake_table()
    with dense.ArcDense(FakeModel(table, 3), log=None) as a:
        q8 = a.q8
        assert not a._closed
    assert a._closed and q8.closed == 1
    a.close()
    assert q8.closed == 1
    assert a(0, 0, 1, 0, 0, 0, 0) is False


def test_a_failed_arc_dense_construction_closes_its_q8_device(monkeypatch):
    class FakeQ8(object):
        device_name, bytes = "fake Arc", 0

        def __init__(self, device_name=None, device=0):
            self.closed = 0

        def add(self, *a, **k):
            pass

        def close(self):
            self.closed += 1

    created = []
    real = FakeQ8

    def make(*a, **k):
        q = real(*a, **k)
        created.append(q)
        return q

    monkeypatch.setattr(dense, "Q8KMatVec", make)
    with pytest.raises(ValueError, match="not in this file"):
        dense.ArcDense(FakeModel({}, 3), log=None)
    assert len(created) == 1 and created[0].closed == 1
