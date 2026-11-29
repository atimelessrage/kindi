# SPDX-License-Identifier: AGPL-3.0-only
"""Q5_K dequantizing GEMV: exact CPU reference and the Arc kernel against it.

The CPU test runs everywhere; the kernel tests skip when no Intel GPU is visible.  Every device
comparison decodes the same bytes with ``kindi.qwen4exp_quant.decode`` and does ``x @ w.T`` in NumPy,
so a wrong high-bit run, scale group or row offset cannot pass as a rounding difference.
"""
import numpy as np
import pytest

from kindi import intel_q5k as q5


def q5k_raw(rows, cols, seed=0):
    """Valid Q5_K bytes: every block has finite fp16 scales and random scale/min/code fields."""
    nb = rows * cols // 256
    rng = np.random.default_rng(seed)
    raw = np.empty((nb, 176), dtype=np.uint8)
    raw[:, 0:2] = np.frombuffer(np.float16(0.03125).tobytes(), dtype=np.uint8)
    raw[:, 2:4] = np.frombuffer(np.float16(0.015625).tobytes(), dtype=np.uint8)
    raw[:, 4:16] = rng.integers(0, 256, size=(nb, 12), dtype=np.uint8)
    raw[:, 16:48] = rng.integers(0, 256, size=(nb, 32), dtype=np.uint8)
    raw[:, 48:176] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
    return raw.tobytes()


def test_reference_gemv_is_the_verified_decoder_then_a_matmul():
    rows, cols = 3, 512
    raw = q5k_raw(rows, cols, seed=4)
    x = np.arange(cols, dtype=np.float32).reshape(1, -1) / 32.0
    got = q5.reference_gemv(raw, rows, cols, x)
    from kindi.qwen4exp_quant import Q5_K, decode

    w = decode(Q5_K, raw, rows * cols).reshape(rows, cols)
    assert got.shape == (1, rows)
    assert np.array_equal(got, x @ w.T)


def test_reference_gemv_refuses_a_shape_its_blocks_cannot_fill():
    with pytest.raises(ValueError, match="multiple of 256"):
        q5.reference_gemv(b"", 1, 512 - 1, np.zeros((1, 511), dtype=np.float32))
    with pytest.raises(ValueError, match="expected 352"):
        q5.reference_gemv(b"\0" * 176, 1, 512, np.zeros((1, 512), dtype=np.float32))
    with pytest.raises(ValueError, match="x must be"):
        q5.reference_gemv(q5k_raw(1, 256), 1, 256, np.zeros((1, 255), dtype=np.float32))


@pytest.fixture(scope="module")
def q5_device():
    try:
        dev = q5.Q5KMatVec(device_name="Arc")
    except RuntimeError as exc:
        pytest.skip("Intel Arc OpenCL unavailable: %s" % exc)
    yield dev
    dev.close()


def test_device_gemv_matches_the_cpu_reference(q5_device):
    rng = np.random.default_rng(9)
    for index, (rows, cols, tokens) in enumerate(((7, 256, 1), (5, 512, 3), (3, 768, 2))):
        key = "test.mixed.%d" % index
        raw = q5k_raw(rows, cols, seed=10 + index)
        q5_device.add(key, raw, rows, cols)
        x = rng.standard_normal((tokens, cols)).astype(np.float32)
        got = q5_device.matmul(key, x)
        want = q5.reference_gemv(raw, rows, cols, x)
        assert got.shape == (tokens, rows)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=1e-3)


def test_device_gemv_reads_every_value_of_every_block(q5_device):
    """x = 1 checks the whole row sum: a skipped lane, wrong high bit or wrong scale group moves it."""
    rows, cols = 4, 512
    raw = q5k_raw(rows, cols, seed=21)
    key = "test.rowsum"
    q5_device.add(key, raw, rows, cols)
    got = q5_device.matmul(key, np.ones((1, cols), dtype=np.float32))
    want = q5.reference_gemv(raw, rows, cols, np.ones((1, cols), dtype=np.float32))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-3)


def test_device_refuses_a_tensor_the_kernel_cannot_index(q5_device):
    with pytest.raises(ValueError, match="multiple of 256"):
        q5_device.add("test.bad", b"\0" * 176, 1, 512 - 1)
    with pytest.raises(ValueError, match="expected 352"):
        q5_device.add("test.short", b"\0" * 176, 1, 512)
    with pytest.raises(KeyError, match="not uploaded"):
        q5_device.matmul("test.missing", np.zeros((1, 256), dtype=np.float32))
