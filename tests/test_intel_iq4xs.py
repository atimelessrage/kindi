# SPDX-License-Identifier: AGPL-3.0-only
"""IQ4_XS dequantizing GEMV: exact CPU reference and the Arc kernel against it.

The CPU tests run everywhere; the device tests skip when no Intel GPU is visible.  Every
device comparison decodes the same bytes with ``kindi.qwen4exp_quant.decode`` and does
``x @ w.T`` in NumPy, so a wrong scale-high bit or nibble half cannot hide in rounding.
"""
import os

import numpy as np
import pytest

from kindi import intel_iq4xs as iq


def iq4xs_raw(rows, cols, seed=0, d=0.03125, experts=1):
    """Valid IQ4_XS bytes: random scale nibbles/highs and 4-bit levels, one finite fp16 d."""
    nb = rows * cols // 256 * experts
    rng = np.random.default_rng(seed)
    raw = np.empty((nb, 136), dtype=np.uint8)
    raw[:, 0:2] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
    raw[:, 2:4] = rng.integers(0, 256, size=(nb, 2), dtype=np.uint8)
    raw[:, 4:8] = rng.integers(0, 256, size=(nb, 4), dtype=np.uint8)
    raw[:, 8:136] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
    return raw.tobytes()


def test_reference_gemv_is_the_verified_decoder_then_a_matmul():
    rows, cols = 3, 512
    raw = iq4xs_raw(rows, cols, seed=4)
    x = np.arange(cols, dtype=np.float32).reshape(1, -1) / 32.0
    got = iq.reference_gemv(raw, rows, cols, x)
    from kindi.qwen4exp_quant import IQ4_XS, decode

    w = decode(IQ4_XS, raw, rows * cols).reshape(rows, cols)
    assert got.shape == (1, rows)
    assert np.array_equal(got, x @ w.T)


def test_reference_gemv_refuses_a_shape_its_blocks_cannot_fill():
    with pytest.raises(ValueError, match="multiple of 256"):
        iq.reference_gemv(b"", 1, 511, np.zeros((1, 511), dtype=np.float32))
    with pytest.raises(ValueError, match="expected 272"):
        iq.reference_gemv(b"\0" * 136, 1, 512, np.zeros((1, 512), dtype=np.float32))
    with pytest.raises(ValueError, match="x must be"):
        iq.reference_gemv(iq4xs_raw(1, 256), 1, 256, np.zeros((1, 255), dtype=np.float32))


@pytest.fixture(scope="module")
def iq_device():
    name = os.environ.get("KINDI_IQ4XS_DEVICE") or "Arc"
    try:
        dev = iq.IQ4XSMatVec(device_name=name)
    except RuntimeError as exc:
        pytest.skip("Intel OpenCL device %r unavailable: %s" % (name, exc))
    yield dev
    dev.close()


def test_device_gemv_matches_the_cpu_reference(iq_device):
    rng = np.random.default_rng(9)
    for index, (rows, cols, tokens) in enumerate(((7, 256, 1), (5, 512, 3), (3, 768, 2))):
        key = "test.iq4xs.%d" % index
        raw = iq4xs_raw(rows, cols, seed=10 + index)
        iq_device.add(key, raw, rows, cols)
        x = rng.standard_normal((tokens, cols)).astype(np.float32)
        got = iq_device.matmul(key, x)
        want = iq.reference_gemv(raw, rows, cols, x)
        assert got.shape == (tokens, rows)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-3)


def test_device_gemv_reads_every_value_of_every_block(iq_device):
    rows, cols = 4, 512
    raw = iq4xs_raw(rows, cols, seed=21)
    key = "test.iq4xs.rowsum"
    iq_device.add(key, raw, rows, cols)
    got = iq_device.matmul(key, np.ones((1, cols), dtype=np.float32))
    want = iq.reference_gemv(raw, rows, cols, np.ones((1, cols), dtype=np.float32))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=2e-3)


def test_device_refuses_a_tensor_the_kernel_cannot_index(iq_device):
    with pytest.raises(ValueError, match="multiple of 256"):
        iq_device.add("test.bad", b"\0" * 136, 1, 511)
    with pytest.raises(ValueError, match="expected 272"):
        iq_device.add("test.short", b"\0" * 136, 1, 512)
    with pytest.raises(KeyError, match="not uploaded"):
        iq_device.matmul("test.missing", np.zeros((1, 256), dtype=np.float32))


@pytest.mark.parametrize("d", [5.6505203e-05, 5.9604645e-08, -0.03125])
def test_reference_gemv_keeps_the_scale_edge_values(d):
    rows, cols = 3, 512
    raw = iq4xs_raw(rows, cols, seed=32, d=d)
    x = np.arange(cols, dtype=np.float32).reshape(1, -1) / 32.0
    got = iq.reference_gemv(raw, rows, cols, x)
    from kindi.qwen4exp_quant import IQ4_XS, decode

    w = decode(IQ4_XS, raw, rows * cols).reshape(rows, cols)
    np.testing.assert_array_equal(got, x @ w.T)


def test_device_homogeneous_batches_cover_multi_and_the_17_group_fallback(iq_device):
    rows, cols, tokens = 2, 256, 2
    for n in (2, 4, 16, 17):
        calls, want = [], []
        for i in range(n):
            key = "test.iq4xs.homog.%d.%d" % (n, i)
            iq_device.add(key, iq4xs_raw(rows, cols, seed=40 + i), rows, cols)
            x = ((np.arange(tokens * cols, dtype=np.float32).reshape(tokens, cols) + i) % 9) / 16.0
            calls.append((key, x))
        for key, x in calls:
            want.append(iq_device.matmul(key, x))
        iq_device.report["returncodes"].clear()
        got = iq_device.matmul_batch(calls)
        for g, w in zip(got, want, strict=True):
            assert np.array_equal(g, w), "n=%d" % n
        if n <= 16:
            assert "clEnqueueNDRangeKernelM" in iq_device.report["returncodes"]
        else:
            assert "clEnqueueNDRangeKernelM" not in iq_device.report["returncodes"]
            assert "clEnqueueNDRangeKernelB" in iq_device.report["returncodes"]
