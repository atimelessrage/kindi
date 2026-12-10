# SPDX-License-Identifier: AGPL-3.0-only
"""Q8_0 dequantizing GEMV: exact CPU reference and the Arc kernel against it.

Q8_0 is 34 bytes per 32 values (one fp16 scale then 32 signed bytes), so the tests also cover the
fp16 decode at normal and subnormal scales.  The CPU tests run everywhere; the device tests skip
when no Intel GPU is visible.
"""
import os

import numpy as np
import pytest

from kindi import intel_q8k as q8
from kindi.qwen4exp_quant import Q8_0, decode

Q8K_DEVICE = os.environ.get("KINDI_Q8K_DEVICE") or "Arc"


def q8k_raw(rows, cols, seed=0, d=0.03125):
    """Valid Q8_0 bytes: a finite fp16 scale and 32 signed values per block."""
    nb = rows * cols // 32
    rng = np.random.default_rng(seed)
    raw = np.empty((nb, 34), dtype=np.uint8)
    raw[:, 0:2] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
    raw[:, 2:34] = rng.integers(0, 256, size=(nb, 32), dtype=np.uint8)
    return raw.tobytes()


def test_reference_gemv_is_the_verified_decoder_then_a_matmul():
    rows, cols = 3, 512
    raw = q8k_raw(rows, cols, seed=4)
    x = np.arange(cols, dtype=np.float32).reshape(1, -1) / 32.0
    got = q8.reference_gemv(raw, rows, cols, x)
    w = decode(Q8_0, raw, rows * cols).reshape(rows, cols)
    assert got.shape == (1, rows)
    assert np.array_equal(got, x @ w.T)


def test_reference_gemv_refuses_bytes_or_a_shape_it_cannot_fill():
    with pytest.raises(ValueError, match="multiple of 256"):
        q8.reference_gemv(b"", 1, 512 - 32, np.zeros((1, 480), dtype=np.float32))
    with pytest.raises(ValueError, match="expected 544"):
        q8.reference_gemv(b"\0" * 34, 2, 256, np.zeros((1, 256), dtype=np.float32))
    with pytest.raises(ValueError, match="x must be"):
        q8.reference_gemv(q8k_raw(1, 256), 1, 256, np.zeros((1, 255), dtype=np.float32))


@pytest.fixture(scope="module")
def q8_device():
    try:
        dev = q8.Q8KMatVec(device_name=Q8K_DEVICE)
    except RuntimeError as exc:
        pytest.skip("Intel OpenCL device %r unavailable: %s" % (Q8K_DEVICE, exc))
    yield dev
    dev.close()


def test_device_gemv_matches_the_cpu_reference(q8_device):
    for index, (rows, cols, tokens) in enumerate(((7, 256, 1), (5, 512, 3), (3, 768, 2))):
        key = "test.q8k.%d" % index
        raw = q8k_raw(rows, cols, seed=10 + index)
        q8_device.add(key, raw, rows, cols)
        x = np.random.default_rng(20 + index).standard_normal((tokens, cols)).astype(np.float32)
        got = q8_device.matmul(key, x)
        want = q8.reference_gemv(raw, rows, cols, x)
        assert got.shape == (tokens, rows)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=2e-4, err_msg=key)


def test_device_gemv_reads_the_fp16_scale_exactly(q8_device):
    """The scale of each block reaches the kernel as fp16: normal, small and subnormal values."""
    rows, cols = 2, 256
    for index, d in enumerate((1.0, 0.03125, 2.0 ** -24)):
        key = "test.q8k.d%d" % index
        raw = q8k_raw(rows, cols, seed=30 + index, d=d)
        q8_device.add(key, raw, rows, cols)
        x = np.ones((1, cols), dtype=np.float32)
        got = q8_device.matmul(key, x)
        want = q8.reference_gemv(raw, rows, cols, x)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6, err_msg="d=%r" % d)


def test_add_refuses_a_foreign_layout_and_a_repeat(q8_device):
    raw = q8k_raw(1, 256)
    with pytest.raises(ValueError, match="expected 272"):
        q8_device.add("test.q8k.bad", raw[:-1], 1, 256)
    with pytest.raises(ValueError, match="multiple of 256"):
        q8_device.add("test.q8k.cols", raw, 1, 288)
    key = "test.q8k.repeat"
    q8_device.add(key, raw, 1, 256)
    with pytest.raises(ValueError, match="already uploaded"):
        q8_device.add(key, raw, 1, 256)
    assert q8_device.remove(key)
    assert not q8_device.remove(key)
