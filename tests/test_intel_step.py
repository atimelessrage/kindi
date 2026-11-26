# SPDX-License-Identifier: AGPL-3.0-only
"""The Intel step wiring: the float host model of the ternary GEMV, without a GPU.

The pack kernels accumulate the folded input in float32 (a real GEMV), and the host model in
`intel_ternary` is the bit-exact reference for them. These tests pin the two halves of that: the
model is float (with non-integer inputs it must NOT agree with the old int-truncated model, which
is the bug that made `pack_gemv4` return garbage on real activations), the split model is
consistent with the whole, and `_rms_rows` mirrors kcpu.c's rms_rows (mean square, not sum).
"""
import numpy as np

from kindi import intel_step, intel_ternary


def _int_model(bcodes, dpm, x, rows, cols):
    """The pre-fix host model: x truncated to int32 before the dot."""
    phases = cols // intel_ternary.PHASE
    codes = np.asarray(bcodes, dtype=np.uint8).reshape(phases, 32, rows)
    scales = np.asarray(dpm, dtype=np.float16).astype(np.float32)
    out = np.zeros(rows, dtype=np.float32)
    for ph in range(phases):
        b = codes[ph].astype(np.int32)
        xv = np.asarray(x, dtype=np.int32)[ph * intel_ternary.PHASE:(ph + 1) * intel_ternary.PHASE].reshape(32, 4)
        dot = ((b % 3 - 1) * xv[:, 0][:, None]
               + (b // 3 % 3 - 1) * xv[:, 1][:, None]
               + (b // 9 % 3 - 1) * xv[:, 2][:, None]
               + (b // 27 % 3 - 1) * xv[:, 3][:, None]).sum(axis=0)
        out = (out + dot.astype(np.float32) * scales[ph]).astype(np.float32)
    return out


def test_float_model_differs_from_int_model_on_real_activations():
    _trits, bcodes, dpm, x = intel_ternary.matrix(64, 512)
    f = intel_ternary.reference(bcodes, dpm, x, 64, 512)
    i = _int_model(bcodes, dpm, x, 64, 512)
    assert not np.allclose(f, i)
    # and the integer model is wrong by a large factor, not a rounding error
    assert np.abs(f - i).max() > 1.0


def test_float_model_still_matches_int_model_on_integer_activations():
    _trits, bcodes, dpm, _x = intel_ternary.matrix(64, 512)
    x = ((np.arange(512, dtype=np.int64) * 5 + 3) % 7 - 3).astype(np.float32)
    f = intel_ternary.reference(bcodes, dpm, x, 64, 512)
    i = _int_model(bcodes, dpm, x, 64, 512)
    assert np.array_equal(f, i)


def test_partials_sum_to_reference():
    for parts in (1, 2, 4):
        _trits, bcodes, dpm, x = intel_ternary.matrix(64, 512)
        split = intel_ternary.partials(bcodes, dpm, x, 64, 512, parts).sum(axis=0, dtype=np.float32)
        assert np.array_equal(split, intel_ternary.reference(bcodes, dpm, x, 64, 512))


def test_rms_rows_uses_mean_square():
    rng = np.random.RandomState(7)
    x = rng.randn(37).astype(np.float32)
    w = (1.0 + 0.1 * rng.randn(37)).astype(np.float32)
    got = intel_step._rms_rows(x, w, 37)
    acc = np.sum(x.astype(np.float64) * x.astype(np.float64))
    sc = np.float32(1.0) / np.float32(np.sqrt(np.float32(acc / np.float64(37)) + np.float32(1e-6)))
    want = ((x * sc) * w).astype(np.float32)
    assert np.array_equal(got, want)


def _tiny_pack(tmp_path):
    """A pack directory with just what a tokenizer needs: vocab.json and merges.txt."""
    import json
    vocab = ["!"] + ["a%d" % i for i in range(250)] + ["<|im_end|>", "<|endoftext|>"]
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    return str(tmp_path)


def test_load_tokenizer_and_stop_ids_read_the_pack(tmp_path):
    """`intel-run` decodes text with the pack's own vocab; the stop set is the two end tokens."""
    tok = intel_step.load_tokenizer(_tiny_pack(tmp_path))
    assert len(tok.vocab) == 253
    assert intel_step._stop_ids(tok) == {251, 252}


def test_run_generate_reports_the_platform_error_instead_of_raising(tmp_path, monkeypatch):
    """A run with no usable GPU must come back as a report with `ok: False`, like run_step does."""
    tok = intel_step.load_tokenizer(_tiny_pack(tmp_path))
    monkeypatch.setattr(intel_step, "ArcStep", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no device")))
    report = intel_step.run_generate(str(tmp_path), [1, 2], 4, tok=tok)
    assert report["ok"] is False
    assert "no device" in report["error"]
    assert "error" in intel_step.render_generate(report)
def test_gates_transcription_matches_vectorized_host_math():
    """The K5/K6 device kernels transcribe the host numpy lines op-for-op.

    GATES_SOURCE cannot run on CPU-only CI, so this pins its arithmetic: a float32 scalar
    transcription of ssm_gates/conv1d_silu (accumulation order included) is compared against
    the vectorized host path the kernels replaced. The gate dots reduce sequentially while
    numpy calls BLAS, so gb/gg agree to ~1e-7 (the softplus branch is exercised with a forced
    a > 20 entry); the conv mult/add chain has no reduction and no exp, so it is bit-exact.
    """
    rng = np.random.RandomState(11)
    D, NV, CC = 512, 9, 320
    xn = rng.randn(D).astype(np.float32)
    beta = rng.randn(NV, D).astype(np.float32)
    alpha = rng.randn(NV, D).astype(np.float32)
    dt = rng.randn(NV).astype(np.float32)
    dt[0] = np.float32(25.0)
    sa = (0.5 + rng.rand(NV)).astype(np.float32)
    gb_v = intel_step._sigm(beta @ xn)
    a = alpha @ xn + dt
    gg_v = np.where(a > 20.0, a, np.log1p(np.exp(np.minimum(a, 20.0)))).astype(np.float32) * sa
    gb_t = np.empty(NV, dtype=np.float32)
    gg_t = np.empty(NV, dtype=np.float32)
    for r in range(NV):
        sb = np.float32(0.0)
        sadd = np.float32(0.0)
        for i in range(D):
            sb = np.float32(sb + np.float32(beta[r, i] * xn[i]))
            sadd = np.float32(sadd + np.float32(alpha[r, i] * xn[i]))
        gb_t[r] = np.float32(1.0) / np.float32(np.float32(1.0) + np.exp(-sb).astype(np.float32))
        av = np.float32(sadd + dt[r])
        sp = av if av > np.float32(20.0) else np.log1p(np.exp(min(av, np.float32(20.0))))
        gg_t[r] = np.float32(sp * sa[r])
    assert a[0] > 20.0
    np.testing.assert_allclose(gb_t, gb_v, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(gg_t, gg_v, rtol=1e-6, atol=1e-7)
    w = rng.randn(CC, 4).astype(np.float32)
    cv = rng.randn(3 * CC).astype(np.float32)
    nwent = rng.randn(CC).astype(np.float32)
    o_v = cv[:CC] * w[:, 0] + cv[CC:2 * CC] * w[:, 1] + cv[2 * CC:] * w[:, 2] + nwent * w[:, 3]
    o_t = np.empty(CC, dtype=np.float32)
    for i in range(CC):
        s0, s1, s2 = cv[i], cv[CC + i], cv[2 * CC + i]
        y = np.float32(s0 * w[i, 0]) + np.float32(s1 * w[i, 1])
        y = np.float32(y + np.float32(s2 * w[i, 2]))
        y = np.float32(y + np.float32(nwent[i] * w[i, 3]))
        o_t[i] = y
    np.testing.assert_array_equal(o_t, o_v)
    np.testing.assert_array_equal(intel_step._silu(o_t), intel_step._silu(o_v))
