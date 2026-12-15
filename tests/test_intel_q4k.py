# SPDX-License-Identifier: AGPL-3.0-only
"""Q4_K dequantizing GEMV: exact CPU reference and the Arc kernel against it.

The CPU tests run everywhere; the device tests skip when no Intel GPU is visible.  Every
device comparison decodes the same bytes with ``kindi.qwen4exp_quant.decode`` and does
``x @ w.T`` in NumPy, so a wrong nibble half, group scale or row offset cannot pass as a
rounding difference.
"""
import os

import numpy as np
import pytest

from kindi import intel_q4k as q4


def q4k_raw(rows, cols, seed=0, d=0.03125, dmin=0.015625, experts=1):
    """Valid Q4_K bytes: random scales and nibbles, one finite fp16 d/dmin per block."""
    nb = rows * cols // 256 * experts
    rng = np.random.default_rng(seed)
    raw = np.empty((nb, 144), dtype=np.uint8)
    raw[:, 0:2] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
    raw[:, 2:4] = np.frombuffer(np.float16(dmin).tobytes(), dtype=np.uint8)
    raw[:, 4:16] = rng.integers(0, 256, size=(nb, 12), dtype=np.uint8)
    raw[:, 16:144] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
    return raw.tobytes()


def test_reference_gemv_is_the_verified_decoder_then_a_matmul():
    rows, cols = 3, 512
    raw = q4k_raw(rows, cols, seed=4)
    x = np.arange(cols, dtype=np.float32).reshape(1, -1) / 32.0
    got = q4.reference_gemv(raw, rows, cols, x)
    from kindi.qwen4exp_quant import Q4_K, decode

    w = decode(Q4_K, raw, rows * cols).reshape(rows, cols)
    assert got.shape == (1, rows)
    assert np.array_equal(got, x @ w.T)


def test_reference_gemv_refuses_a_shape_its_blocks_cannot_fill():
    with pytest.raises(ValueError, match="multiple of 256"):
        q4.reference_gemv(b"", 1, 511, np.zeros((1, 511), dtype=np.float32))
    with pytest.raises(ValueError, match="expected 288"):
        q4.reference_gemv(b"\0" * 144, 1, 512, np.zeros((1, 512), dtype=np.float32))
    with pytest.raises(ValueError, match="x must be"):
        q4.reference_gemv(q4k_raw(1, 256), 1, 256, np.zeros((1, 255), dtype=np.float32))


@pytest.fixture(scope="module")
def q4_device():
    name = os.environ.get("KINDI_Q4K_DEVICE") or "Arc"
    try:
        dev = q4.Q4KMatVec(device_name=name)
    except RuntimeError as exc:
        pytest.skip("Intel OpenCL device %r unavailable: %s" % (name, exc))
    yield dev
    dev.close()


def test_device_gemv_matches_the_cpu_reference(q4_device):
    rng = np.random.default_rng(9)
    for index, (rows, cols, tokens) in enumerate(((7, 256, 1), (5, 512, 3), (3, 768, 2))):
        key = "test.q4k.%d" % index
        raw = q4k_raw(rows, cols, seed=10 + index)
        q4_device.add(key, raw, rows, cols)
        x = rng.standard_normal((tokens, cols)).astype(np.float32)
        got = q4_device.matmul(key, x)
        want = q4.reference_gemv(raw, rows, cols, x)
        assert got.shape == (tokens, rows)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-3)


def test_device_gemv_reads_every_value_of_every_block(q4_device):
    rows, cols = 4, 512
    raw = q4k_raw(rows, cols, seed=21)
    key = "test.q4k.rowsum"
    q4_device.add(key, raw, rows, cols)
    got = q4_device.matmul(key, np.ones((1, cols), dtype=np.float32))
    want = q4.reference_gemv(raw, rows, cols, np.ones((1, cols), dtype=np.float32))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=2e-3)


def test_device_refuses_a_tensor_the_kernel_cannot_index(q4_device):
    with pytest.raises(ValueError, match="multiple of 256"):
        q4_device.add("test.bad", b"\0" * 144, 1, 511)
    with pytest.raises(ValueError, match="expected 288"):
        q4_device.add("test.short", b"\0" * 144, 1, 512)
    with pytest.raises(KeyError, match="not uploaded"):
        q4_device.matmul("test.missing", np.zeros((1, 256), dtype=np.float32))


def test_remove_frees_the_tensor_and_its_bytes(q4_device):
    raw = q4k_raw(1, 256, seed=31)
    q4_device.add("test.remove", raw, 1, 256)
    assert q4_device.has("test.remove")
    before = q4_device.bytes
    assert q4_device.remove("test.remove")
    assert not q4_device.has("test.remove")
    assert q4_device.bytes == before - len(raw)
    assert q4_device.remove("test.remove") is False


@pytest.mark.parametrize("d", [5.6505203e-05, 5.9604645e-08, -0.03125])
def test_reference_gemv_keeps_the_scale_edge_values(d):
    rows, cols = 3, 512
    raw = q4k_raw(rows, cols, seed=32, d=d)
    x = np.arange(cols, dtype=np.float32).reshape(1, -1) / 32.0
    got = q4.reference_gemv(raw, rows, cols, x)
    from kindi.qwen4exp_quant import Q4_K, decode

    w = decode(Q4_K, raw, rows * cols).reshape(rows, cols)
    np.testing.assert_array_equal(got, x @ w.T)


def test_device_homogeneous_batches_cover_multi_and_the_17_group_fallback(q4_device):
    rows, cols, tokens = 2, 256, 2
    for n in (2, 4, 16, 17):
        calls, want = [], []
        for i in range(n):
            key = "test.q4k.homog.%d.%d" % (n, i)
            q4_device.add(key, q4k_raw(rows, cols, seed=40 + i), rows, cols)
            x = ((np.arange(tokens * cols, dtype=np.float32).reshape(tokens, cols) + i) % 9) / 16.0
            calls.append((key, x))
        for key, x in calls:
            want.append(q4_device.matmul(key, x))
        q4_device.report["returncodes"].clear()
        got = q4_device.matmul_batch(calls)
        for g, w in zip(got, want, strict=True):
            assert np.array_equal(g, w), "n=%d" % n
        if n <= 16:
            assert "clEnqueueNDRangeKernelM" in q4_device.report["returncodes"]
        else:
            assert "clEnqueueNDRangeKernelM" not in q4_device.report["returncodes"]
            assert "clEnqueueNDRangeKernelB" in q4_device.report["returncodes"]
