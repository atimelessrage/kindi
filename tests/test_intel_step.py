# SPDX-License-Identifier: AGPL-3.0-only
"""The Intel step wiring: the float host model of the ternary GEMV, without a GPU.

The pack kernels accumulate the folded input in float32 (a real GEMV), and the host model in
`intel_ternary` is the bit-exact reference for them. These tests pin the two halves of that: the
model is float (with non-integer inputs it must NOT agree with the old int-truncated model, which
is the bug that made `pack_gemv4` return garbage on real activations), the split model is
consistent with the whole, and `_rms_rows` mirrors kcpu.c's rms_rows (mean square, not sum).
"""
import ctypes
import inspect
import os
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from kindi import intel_cl, intel_step, intel_ternary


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


def test_run_generate_finishes_the_queue_profile_before_close(monkeypatch):
    """Queue-profile events are only valid while the device is open: total them first."""
    calls = []

    class FakeStep:
        def __init__(self, *a, **k):
            self.report = {"device": {"name": "fake"}, "profile_mode": "queue"}
            self.dev = type("Dev", (), {"enqueues": 0})()

        def step(self, tok, pos, head=True):
            self.dev.enqueues += 1
            return 1, None

        def profile_finish(self):
            calls.append("profile")

        def close(self):
            calls.append("close")

    monkeypatch.setattr(intel_step, "ArcStep", FakeStep)
    report = intel_step.run_generate("unused", [1, 2], 2)
    assert report["ok"] is True
    assert calls == ["profile", "close"]


def test_arc_step_selects_five_trit_gemv_and_embedding_layout(tmp_path):
    """A 5-trit manifest picks `pack_gemv5`, and `_embed_row` decodes its 26-byte phases."""
    import json

    from kindi.convert import phase_bytes5

    rng = np.random.RandomState(5)
    rows, cols = 4, 128
    trits = rng.randint(0, 3, size=(rows, cols)).astype(np.uint8)
    codes = np.ascontiguousarray(phase_bytes5(trits).T)
    scales = np.array([[0.5], [0.75], [1.0], [1.25]], dtype=np.float16)
    (tmp_path / "bcodes.bin").write_bytes(codes.tobytes())
    (tmp_path / "dpm.bin").write_bytes(scales.T.tobytes())
    (tmp_path / "f32.bin").write_bytes(b"")
    (tmp_path / "bcodes_index.json").write_text(json.dumps({
        "trit_pack": 5,
        "tensors": {"token_embd.weight": {"rows": rows, "ne0": cols, "bc_off": 0, "dpm_off": 0}},
    }), encoding="utf-8")
    (tmp_path / "kindi_pack.json").write_text(json.dumps({
        "trit_pack": 5, "bcodes_bytes": int(codes.nbytes), "dpm_bytes": int(scales.nbytes),
        "head": "token_embd.weight",
    }), encoding="utf-8")
    (tmp_path / "index.json").write_text(json.dumps({"tensors": {}}), encoding="utf-8")

    class _Dev(object):
        gemv4 = object()
        gemv5 = object()
        gemv4_wg = object()
        gemv5_wg = object()

    dev = _Dev()
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.pack_dir, step.report, step.dev = str(tmp_path), {}, dev
    step._load_pack()
    assert step.trit_pack == 5
    assert dev.gemv is _Dev.gemv5 and dev.gemv_wg is _Dev.gemv5_wg
    want = (trits[2].astype(np.float32) - 1) * np.float32(scales[2, 0])
    np.testing.assert_array_equal(step._embed_row(2), want)


def test_the_token_axis_prefill_refuses_unsupported_modes_and_bad_chunks():
    """The prefill entry points must refuse before touching a device or a wheel.

    These guards are the off-card half of the on-card exactness gate: a q8_0 cache, a
    host-state mode without both GDN paths, an oversized chunk, or a chunk past the
    context must raise a named error instead of uploading a short buffer.
    """
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.kv, step.use_gates, step.use_delta = "q8_0", True, True
    assert not step.prefill_supported()
    with pytest.raises(RuntimeError, match="f16 K/V"):
        step._attn_prefill(0, np.zeros((1, 1), dtype=np.float32), 0)
    with pytest.raises(RuntimeError, match="token-axis prefill needs"):
        step.prefill_batch([1], 0)

    step.kv, step.use_gates, step.use_delta = "f16", False, True
    assert not step.prefill_supported()
    with pytest.raises(RuntimeError, match="token-axis prefill needs"):
        step.prefill_batch([1], 0)

    step.use_gates, step.pf_T, step.ctx = True, 4, 8
    assert step.prefill_batch([], 0) is None
    with pytest.raises(ValueError, match="at most 4 tokens"):
        step.prefill_batch([1, 2, 3, 4, 5], 0)
    with pytest.raises(ValueError, match="outside the context"):
        step.prefill_batch([1, 2], 7)

    step.pf_T, step.pf_cols, step.pf_rows, step.pf_parts = 2, 4, 4, 1
    step.dev = SimpleNamespace(lib=object())
    step.pf_x = step.pf_y = step.pf_partial = object()
    with pytest.raises(ValueError, match="batch kernel holds 2"):
        step._batch_gemv(["w"], np.zeros((3, 4), dtype=np.float32))


def test_fold_rows_matches_the_single_row_reference():
    """The batched fold keeps each row's block order, signs and scale."""
    from kindi import intel_layer

    rng = np.random.RandomState(71)
    width, hb = 256, 64
    sg = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=width)
    rows = rng.randn(3, width).astype(np.float32)
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.HB, step.signs = hb, {width: sg}
    got = step._fold_rows(rows, width)
    want = np.stack([intel_layer.ref_fold(row, sg, hb) for row in rows])
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


def test_f32_rejects_spans_outside_the_pack_file():
    """A truncated f32.bin or a bad index entry must not become a short norm buffer."""
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.f32bin = np.arange(8, dtype=np.float32)
    step.f32_index = {"norm": {"f32_off": 8, "nfloats": 6}}
    np.testing.assert_array_equal(step._f32("norm"), step.f32bin[2:].copy())
    for off, n in ((2, 1), (-4, 1), (32, 1), (0, 9), (8, -1)):
        step.f32_index["norm"] = {"f32_off": off, "nfloats": n}
        with pytest.raises(ValueError, match="norm"):
            step._f32("norm")


def test_pack_array_spans_skip_tensors_without_f32_data():
    """A ternary tensor has no f32 row: its index entry has no `nfloats`, and the
    load-time span check must not reject the pack for that. The recent 27B pack does."""
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.f32_index = {"output.weight": {"rows": 248320, "ne0": 5120, "dpm_off": 0}}
    step.f32bin = np.zeros(0, dtype=np.float32)
    step.bc = {}
    step.dpm16 = np.zeros(0, dtype="<f2")
    step.signs = {}
    step._validate_pack_arrays()


def test_pack_array_spans_are_checked_for_f32_dpm_and_signs():
    """The load-time check covers every float/scale table, not only the norms read later."""
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.f32_index = {"norm": {"f32_off": 4, "nfloats": 2}}
    step.f32bin = np.arange(4, dtype=np.float32)
    step.bc = {"w": {"rows": 2, "ne0": 128, "dpm_off": 0}}
    step.dpm16 = np.zeros(2, dtype="<f2")
    step.signs = {4: np.ones(4, dtype=np.float32)}
    step._validate_pack_arrays()

    step.f32_index["norm"]["nfloats"] = 4       # start 1 + 4 = 5 > size 4
    with pytest.raises(ValueError, match="norm"):
        step._validate_pack_arrays()
    step.f32_index["norm"] = {"f32_off": 4, "nfloats": 2}

    step.bc["w"]["dpm_off"] = 1                 # fp16 offsets are two-byte aligned
    with pytest.raises(ValueError, match="w"):
        step._validate_pack_arrays()
    step.bc["w"]["dpm_off"] = 0
    step.bc["w"]["rows"] = 3                    # 3 scales, only 2 fp16 values loaded
    with pytest.raises(ValueError, match="w"):
        step._validate_pack_arrays()
    step.bc["w"]["rows"] = 2

    step.signs[4] = np.ones(3, dtype=np.float32)
    with pytest.raises(ValueError, match="signs_4"):
        step._validate_pack_arrays()


@pytest.mark.parametrize("where", ("load", "allocate", "reset"))
def test_arc_step_releases_the_device_when_setup_raises(tmp_path, monkeypatch, where):
    """No half-built ArcStep may leak the OpenCL device when a pack check or allocation fails."""
    import json

    (tmp_path / "kindi_pack.json").write_text(json.dumps({
        "dimensions": {"width": 8, "ffn": 8, "heads": 1, "kv_heads": 1, "head_dim": 8,
                       "groups": 1, "state_size": 8, "gdn_inner": 8, "layers": 1,
                       "rope_dim": 8, "rope_base": 10000.0},
        "vocab": 16,
    }), encoding="utf-8")
    released = []

    class _Dev(object):
        def __init__(self, *args, **kwargs):
            pass

        def release(self):
            released.append(True)

    monkeypatch.setattr(intel_step, "_Device", _Dev)

    host_refs = []

    def fail(self):
        host = np.zeros(4, dtype=np.float32)
        host_refs.append(weakref.ref(host))
        self.dpm16 = host
        raise ValueError("setup failed")

    if where == "load":
        monkeypatch.setattr(intel_step.ArcStep, "_load_pack", fail)
    elif where == "allocate":
        monkeypatch.setattr(intel_step.ArcStep, "_load_pack", lambda self: None)
        monkeypatch.setattr(intel_step.ArcStep, "_allocate", fail)
    else:
        monkeypatch.setattr(intel_step.ArcStep, "_load_pack", lambda self: None)
        monkeypatch.setattr(intel_step.ArcStep, "_allocate", lambda self: None)
        monkeypatch.setattr(intel_step.ArcStep, "reset", fail)

    with pytest.raises(ValueError, match="setup failed"):
        intel_step.ArcStep(str(tmp_path), ctx=16)
    assert released == [True]
    assert host_refs and host_refs[0]() is None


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
    gb_v, gg_v = intel_step._gdn_gates_numpy(xn, beta, alpha, dt, sa)
    a = alpha @ xn + dt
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
    cv_h = cv.copy()
    cs_v = intel_step._gdn_conv_step(cv_h, nwent, w)
    o_t = np.empty(CC, dtype=np.float32)
    for i in range(CC):
        s0, s1, s2 = cv[i], cv[CC + i], cv[2 * CC + i]
        y = np.float32(s0 * w[i, 0]) + np.float32(s1 * w[i, 1])
        y = np.float32(y + np.float32(s2 * w[i, 2]))
        y = np.float32(y + np.float32(nwent[i] * w[i, 3]))
        o_t[i] = y
    np.testing.assert_array_equal(intel_step._silu(o_t), cs_v)
    np.testing.assert_array_equal(cv_h[:CC], cv[CC:2 * CC])
    np.testing.assert_array_equal(cv_h[CC:2 * CC], cv[2 * CC:])
    np.testing.assert_array_equal(cv_h[2 * CC:], nwent)


def test_gdn_mix_helper_uses_the_layout_permutation_and_keeps_chunk_rows():
    """Pin the V/K head interleave independently, then the chunk/single-row equality."""
    NV, NK, HK = 4, 2, 1
    zv = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    outn = np.ones((NV, HK), dtype=np.float32)
    got = intel_step._gdn_mix_numpy(zv, outn, NV, NK, HK)
    # V heads are laid out k0-r0, k1-r0, k0-r1, k1-r1 -> source rows 0,2,1,3.
    want = intel_step._silu(zv[[0, 2, 1, 3]])
    np.testing.assert_array_equal(got, want)

    rng = np.random.RandomState(64)
    T = 3
    zv = rng.randn(T, NV * HK).astype(np.float32)
    outn = rng.randn(T, NV, HK).astype(np.float32)
    got = intel_step._gdn_mix_numpy(zv, outn, NV, NK, HK)
    want = np.stack([intel_step._gdn_mix_numpy(zv[t], outn[t], NV, NK, HK)
                     for t in range(T)])
    np.testing.assert_array_equal(got, want)
    assert got.shape == (T, NV * HK)


def test_qk_norm_rope_helper_matches_the_scalar_twin():
    rng = np.random.RandomState(65)
    NH, NKV, HD, rh = 3, 2, 8, 2
    qn = rng.randn(NH * 2 * HD).astype(np.float32)
    kr = rng.randn(NKV * HD).astype(np.float32)
    qnw = (0.5 + rng.rand(HD)).astype(np.float32)
    knw = (0.5 + rng.rand(HD)).astype(np.float32)
    cs = rng.randn(rh).astype(np.float32)
    sn = rng.randn(rh).astype(np.float32)
    qr, kro = intel_step._qk_norm_rope_heads(qn, kr, qnw, knw, cs, sn, NH, NKV, HD, rh)
    for r in range(NH):
        want = intel_step._qk_norm_rope_numpy(
            qn[r * 2 * HD:r * 2 * HD + HD], qnw, cs, sn, HD, rh)
        np.testing.assert_allclose(qr[r], want, rtol=1e-6, atol=1e-7)
    for r in range(NKV):
        want = intel_step._qk_norm_rope_numpy(
            kr[r * HD:(r + 1) * HD], knw, cs, sn, HD, rh)
        np.testing.assert_allclose(kro[r], want, rtol=1e-6, atol=1e-7)


def test_attn_head_helper_matches_the_scalar_twin():
    rng = np.random.RandomState(66)
    HD, n = 8, 5
    q = rng.randn(HD).astype(np.float32)
    K = rng.randn(n, HD).astype(np.float32)
    V = rng.randn(n, HD).astype(np.float32)
    gate = rng.randn(HD).astype(np.float32)
    want = intel_step._attn_decode_numpy(q, K, V, gate)
    got = intel_step._attn_head_numpy(q, K, V, gate)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)


def test_gdn_prefill_matches_the_single_token_fallback_over_a_chunk():
    rng = np.random.RandomState(67)
    D, NV, NK, HK, T = 5, 2, 1, 2, 3
    CC = 2 * NK * HK + NV * HK
    qkv = rng.randn(T, CC).astype(np.float32)
    zv = rng.randn(T, NV * HK).astype(np.float32)
    xn = rng.randn(T, D).astype(np.float32)
    y = rng.randn(T, NV * HK).astype(np.float32)
    weights = {
        "ssm_beta.weight": rng.randn(NV * D).astype(np.float32),
        "ssm_alpha.weight": rng.randn(NV * D).astype(np.float32),
        "ssm_dt.bias": rng.randn(NV).astype(np.float32),
        "ssm_a": rng.randn(NV).astype(np.float32),
        "ssm_conv1d.weight": rng.randn(CC * 4).astype(np.float32),
        "ssm_norm.weight": rng.rand(NV * HK).astype(np.float32),
    }
    conv0 = rng.randn(3 * CC).astype(np.float32)
    M0 = rng.randn(NV, HK, HK).astype(np.float32)

    def make():
        step = intel_step.ArcStep.__new__(intel_step.ArcStep)
        step.D, step.NV, step.NK, step.HK, step.CC = D, NV, NK, HK, CC
        step.use_gates, step.use_delta = False, False
        step.conv, step.M = {0: conv0.copy()}, {0: M0.copy()}
        step._norm_fold = lambda *a, **k: None
        step._f32 = lambda name: weights[name.split("blk.0.", 1)[1]]
        step._fold_only = lambda *a, **k: None
        step._fold_rows = lambda rows, width: rows
        step._batch_gemv = lambda names, xp: ([qkv, zv] if len(names) == 2 else [y])
        return step

    single, batch = make(), make()
    outs = []
    for t in range(T):
        single._xn_cache = xn[t]
        single._gemv_multi_xn = lambda names, t=t: (qkv[t], zv[t])
        single._gemv = lambda name, t=t: y[t]
        _, out = single._gdn(0, np.zeros(D, dtype=np.float32), t)
        outs.append(out)
    got_batch = batch._gdn_prefill(0, xn, np.zeros((T, D), dtype=np.float32))
    np.testing.assert_array_equal(np.stack(outs), got_batch)
    np.testing.assert_array_equal(single.conv[0], batch.conv[0])
    np.testing.assert_array_equal(single.M[0], batch.M[0])


def test_attn_prefill_matches_the_single_token_host_path_over_a_chunk():
    rng = np.random.RandomState(68)
    NH, NKV, HD, rh, T = 2, 1, 4, 2, 3
    qn = rng.randn(T, NH * 2 * HD).astype(np.float32)
    kr = rng.randn(T, NKV * HD).astype(np.float32)
    vv = rng.randn(T, NKV * HD).astype(np.float32)
    y = rng.randn(T, NH * HD).astype(np.float32)
    cos = rng.randn(T, rh).astype(np.float32)
    sin = rng.randn(T, rh).astype(np.float32)
    ones = {}

    def make():
        step = intel_step.ArcStep.__new__(intel_step.ArcStep)
        step.NH, step.NKV, step.HD, step.rh = NH, NKV, HD, rh
        step.kv = "f16"
        step.use_attn = False
        step.cos, step.sin = cos, sin
        step.Kc = {0: np.zeros((T, NKV, HD), dtype=np.float16)}
        step.Vc = {0: np.zeros((T, NKV, HD), dtype=np.float16)}
        step._norm_fold = lambda *a, **k: None
        step._f32 = lambda name: ones.setdefault(name, np.ones(HD, dtype=np.float32))
        step._fold_only = lambda *a, **k: None
        step._fold_rows = lambda rows, width: rows
        step._batch_gemv = lambda names, xp: ([qn, kr, vv] if len(names) == 3 else [y])
        return step

    single, batch = make(), make()
    outs = []
    for t in range(T):
        single._gemv_multi = lambda names, t=t: (qn[t], kr[t], vv[t])
        single._gemv = lambda name, t=t: y[t]
        _, out = single._attn(0, np.zeros(HD, dtype=np.float32), t)
        outs.append(out)
    got_batch = batch._attn_prefill(0, np.zeros((T, HD), dtype=np.float32), 0)
    np.testing.assert_array_equal(np.stack(outs), got_batch)
    np.testing.assert_array_equal(single.Kc[0], batch.Kc[0])
    np.testing.assert_array_equal(single.Vc[0], batch.Vc[0])


@pytest.mark.parametrize("mode", ["q8_0", "k8v4"])
def test_attn_host_path_stores_and_decodes_quantized_cache_modes(mode):
    """The single-token path must keep the q8_0/k8v4 branches wired to the cache."""
    rng = np.random.RandomState(69)
    NH, NKV, HD, rh = 1, 1, 32, 2
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.NH, step.NKV, step.HD, step.rh = NH, NKV, HD, rh
    step.kv, step.use_attn = mode, False
    step.cos = rng.randn(1, rh).astype(np.float32)
    step.sin = rng.randn(1, rh).astype(np.float32)
    step.Kc = {0: np.zeros((1, NKV, HD), dtype=np.int8)}
    step.Ks = {0: np.zeros((1, NKV, HD // intel_step.Q8_BLOCK), dtype=np.float16)}
    if mode == "k8v4":
        step.Vc = {0: np.zeros((1, NKV, HD // 2), dtype=np.uint8)}
    else:
        step.Vc = {0: np.zeros((1, NKV, HD), dtype=np.int8)}
    step.Vs = {0: np.zeros((1, NKV, HD // intel_step.Q8_BLOCK), dtype=np.float16)}
    qn = rng.randn(NH * 2 * HD).astype(np.float32)
    kr = rng.randn(NKV * HD).astype(np.float32)
    vv = rng.randn(NKV * HD).astype(np.float32)
    y = rng.randn(NH * HD).astype(np.float32)
    step._norm_fold = lambda *a, **k: None
    step._f32 = lambda name: np.ones(HD, dtype=np.float32)
    step._gemv_multi = lambda names: (qn, kr, vv)
    step._gemv = lambda name: y
    step._fold_only = lambda *a, **k: None
    _, got = step._attn(0, np.zeros(HD, dtype=np.float32), 0)
    assert got.shape == (NH * HD,)
    assert np.all(np.isfinite(got))
    K, V = step._attn_kv_numpy(0, 1, 0)
    assert K.shape == (1, HD) and V.shape == (1, HD)
    assert np.all(np.isfinite(K)) and np.all(np.isfinite(V))


def test_l2norm_helper_matches_scalar_kcpu_transcription():
    """The K7 L2 block is an L2 norm, not an RMS: no division by n, no weight, fmax floor.

    A float32 scalar transcription of kcpu.c's loop (sequential accumulation) is compared
    against the vectorized `_l2norm_rows` helper the device `l2norm_heads` kernel mirrors.
    The helper accumulates in float64 while the scalar loop is float32, so they agree to
    ~1e-7; the zero row exercises the 1e-6 floor (no NaN), and every nonzero row must come
    back at unit norm."""
    rng = np.random.RandomState(27)
    NK, HK = 3, 8
    cs = rng.randn(2 * NK * HK + 5 * HK).astype(np.float32)
    cs[HK:2 * HK] = np.float32(0.0)
    cs[2 * HK:3 * HK] *= np.float32(1e-9)
    got = intel_step._l2norm_rows(cs, NK, HK)
    assert got.shape == (2 * NK * HK,)
    want = np.empty(2 * NK * HK, dtype=np.float32)
    for r in range(2 * NK):
        xr = cs[r * HK:(r + 1) * HK]
        acc = np.float32(0.0)
        for e in range(HK):
            acc = np.float32(acc + np.float32(xr[e] * xr[e]))
        sc = np.float32(1.0) / max(np.float32(np.sqrt(acc)), np.float32(1e-6))
        want[r * HK:(r + 1) * HK] = (xr * sc).astype(np.float32)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)
    assert np.all(np.isfinite(got))
    norms = np.sqrt(np.sum(got.reshape(2 * NK, HK).astype(np.float64) ** 2, axis=1))
    np.testing.assert_allclose(norms[0], 1.0, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(got[HK:2 * HK], np.zeros(HK, dtype=np.float32))


def test_delta_helper_matches_scalar_kcpu_transcription():
    """The K7 delta helper transcribes kcpu.c's per-head loop op-for-op.

    A float32 scalar triple loop (i-outer, j-inner, the C order) is compared against the
    vectorized `_delta_rule_numpy` helper the device `gdn_delta` kernel mirrors, state
    update included. Reductions span only HK=4 here, so they agree tightly."""
    rng = np.random.RandomState(48)
    NV, NK, HK = 3, 2, 4
    qk = rng.randn(2 * NK, HK).astype(np.float32)
    v = rng.randn(NV, HK).astype(np.float32)
    gb = (0.5 + rng.rand(NV)).astype(np.float32)
    gg = rng.randn(NV).astype(np.float32)
    M0 = rng.randn(NV, HK, HK).astype(np.float32)
    norm_w = (0.5 + rng.rand(HK)).astype(np.float32)
    got_out, got_M = intel_step._delta_rule_numpy(qk, v, gb, gg, M0.copy(), norm_w)
    M, out = M0.copy(), np.empty((NV, HK), dtype=np.float32)
    scale = np.float32(1.0 / np.sqrt(HK))
    for hh in range(NV):
        kh = hh % NK
        ks, qs = qk[NK + kh], qk[kh]
        e = np.exp(gg[hh]).astype(np.float32)
        sk = np.zeros(HK, dtype=np.float32)
        for i in range(HK):
            ki = np.float32(ks[i])
            for j in range(HK):
                sk[j] = np.float32(sk[j] + np.float32(np.float32(M[hh, i, j] * e) * ki))
        dd = np.empty(HK, dtype=np.float32)
        for j in range(HK):
            dd[j] = np.float32(np.float32(v[hh, j] - sk[j]) * gb[hh])
        o = np.zeros(HK, dtype=np.float32)
        for i in range(HK):
            ki = np.float32(ks[i])
            qi = np.float32(qs[i])
            for j in range(HK):
                mm = np.float32(np.float32(M[hh, i, j] * e) + np.float32(ki * dd[j]))
                M[hh, i, j] = mm
                o[j] = np.float32(o[j] + np.float32(mm * qi))
        o = np.float32(o * scale)
        acc = np.float64(0.0)
        for j in range(HK):
            acc += np.float64(o[j]) * np.float64(o[j])
        sc = np.float32(1.0) / np.float32(np.sqrt(np.float32(acc / np.float64(HK))
                                                  + np.float32(1e-6)))
        out[hh] = ((o * sc) * norm_w).astype(np.float32)
    np.testing.assert_allclose(got_out, out, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(got_M, M, rtol=1e-6, atol=1e-7)


@pytest.mark.hardware
@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 2B pack")
def test_delta_live_matches_fallback(monkeypatch):
    """The K7 gate: device L2 + delta must reproduce the host path's tokens, live on the Arc.

    Runs the 2B teacher-forced oracle twice (KINDI_INTEL_DELTA=1 vs 0); both must verify
    against the CPU engine with identical tokens. Skipped without KINDI_INTEL_LIVE=1, so
    CPU-only CI never needs a GPU; the benchmark page records the measured runs."""
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2b")
    if not os.path.isdir(pack):
        pytest.skip("no 2B pack")
    monkeypatch.setenv("KINDI_INTEL_DELTA", "1")
    on = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_DELTA", "0")
    off = intel_step.run_step(pack, None, 2, device_name="Arc")
    assert on["ok"] and off["ok"]
    assert [s["tok"] for s in on["steps"]] == [s["tok"] for s in off["steps"]]


def test_argmax_helper_matches_numpy_with_ties():
    """The K11 spec twin transcribes the first-max-wins rule.

    `_argmax_numpy` (strict `>`, like the device `argmax_row` kernel and kcpu.c's head
    loop) is compared against `np.argmax` on random rows and on rows with tied maxima
    at several positions: ties must resolve to the first index, and the single-element
    row exercises the loop boundary."""
    rng = np.random.RandomState(63)
    for trial in range(25):
        row = rng.randn(int(rng.randint(1, 300))).astype(np.float32)
        if trial % 3 == 0 and len(row) > 2:
            row[rng.randint(0, len(row))] = row.max()
        assert intel_step._argmax_numpy(row) == int(np.argmax(row))
    tied = np.array([1.0, 5.0, 3.0, 5.0, 5.0], dtype=np.float32)
    assert intel_step._argmax_numpy(tied) == 1


@pytest.mark.hardware
@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 2B pack")
def test_argmax_live_matches_fallback(monkeypatch):
    """The K11 gate: device argmax must reproduce the host path's tokens, live on the Arc.

    Runs the 2B teacher-forced oracle twice (KINDI_INTEL_ARGMAX=1 vs 0); both must verify
    against the CPU engine with identical tokens. The device path returns no logits, so
    the oracle records null dlogits there and token identity is the gate. Skipped without
    KINDI_INTEL_LIVE=1, so CPU-only CI never needs a GPU."""
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2b")
    if not os.path.isdir(pack):
        pytest.skip("no 2B pack")
    monkeypatch.setenv("KINDI_INTEL_ARGMAX", "1")
    on = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_ARGMAX", "0")
    off = intel_step.run_step(pack, None, 2, device_name="Arc")
    assert on["ok"] and off["ok"]
    assert [s["tok"] for s in on["steps"]] == [s["tok"] for s in off["steps"]]
    assert all(s["got_tok"] == s["ref_tok"] for s in on["steps"])
    assert all(s["max_abs_diff"] is None for s in on["steps"])
    assert all(s["max_abs_diff"] is not None for s in off["steps"])


def test_qk_norm_rope_helper_matches_host_math():
    """The K9 spec twin transcribes the host RMS + partial RoPE row op-for-op.

    A float32 scalar transcription of the `_rms_rows` + RoPE lines the device
    `qk_norm_rope` kernel mirrors is compared against the `_qk_norm_rope_numpy` helper.
    The helper accumulates the mean square Kahan-style while `_rms_rows` uses float64,
    so they agree to ~1e-7; the zero row exercises the 1e-6 floor (no NaN), and rows
    past 2*rh must pass through untouched."""
    rng = np.random.RandomState(61)
    HD, rh = 16, 4
    src = rng.randn(HD).astype(np.float32)
    w = (0.5 + rng.rand(HD)).astype(np.float32)
    cs = rng.randn(rh).astype(np.float32)
    sn = rng.randn(rh).astype(np.float32)
    got = intel_step._qk_norm_rope_numpy(src, w, cs, sn, HD, rh)
    assert got.shape == (HD,)
    tmp = intel_step._rms_rows(src, w, HD)
    want = tmp.copy()
    a_, b_ = tmp[:rh], tmp[rh:2 * rh]
    want[:rh] = a_ * cs - b_ * sn
    want[rh:2 * rh] = a_ * sn + b_ * cs
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)
    zero = intel_step._qk_norm_rope_numpy(np.zeros(HD, dtype=np.float32), w, cs, sn,
                                          HD, rh)
    assert np.all(np.isfinite(zero))
    np.testing.assert_array_equal(zero, np.zeros(HD, dtype=np.float32))
    tiny = intel_step._qk_norm_rope_numpy((rng.randn(HD) * 1e-9).astype(np.float32),
                                          w, cs, sn, HD, rh)
    assert np.all(np.isfinite(tiny))


def test_attn_decode_helper_matches_host_math():
    """The K10 spec twin transcribes the host scores/softmax/weighted-V lines.

    A float32 scalar triple loop (t-outer, j-inner, the C order) is compared against the
    `_attn_decode_numpy` helper the device `attn_decode` kernel mirrors, gate included.
    Reductions span only HD=8 here, so they agree tightly."""
    rng = np.random.RandomState(62)
    n, HD = 5, 8
    q = rng.randn(HD).astype(np.float32)
    K = rng.randn(n, HD).astype(np.float32).astype(np.float16).astype(np.float32)
    V = rng.randn(n, HD).astype(np.float32).astype(np.float16).astype(np.float32)
    gate = rng.randn(HD).astype(np.float32)
    got = intel_step._attn_decode_numpy(q, K, V, gate)
    assert got.shape == (HD,)
    sc = np.sum(K * q[None, :], axis=1).astype(np.float32) * np.float32(0.0625)
    mx = np.max(sc)
    ex = np.exp(sc - mx)
    pr = (ex / np.sum(ex)).astype(np.float32)
    acc = np.sum(V * pr[:, None], axis=0).astype(np.float32)
    want = (acc * intel_step._sigm(gate)).astype(np.float32)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)
    assert np.all(np.isfinite(got))


def test_attn_split_env_is_opt_in(monkeypatch):
    """B1 is off by default; 2..32 keys per head or auto turn it on."""
    monkeypatch.delenv("KINDI_INTEL_ATTN_SPLIT", raising=False)
    assert intel_step._attn_split_k() == 0
    for raw in ("", "0", "1", "33", "x", "-4"):
        monkeypatch.setenv("KINDI_INTEL_ATTN_SPLIT", raw)
        assert intel_step._attn_split_k() == 0
    monkeypatch.setenv("KINDI_INTEL_ATTN_SPLIT", "auto")
    assert intel_step._attn_split_k() == -1
    for raw, want in (("2", 2), ("4", 4), ("16", 16), ("32", 32)):
        monkeypatch.setenv("KINDI_INTEL_ATTN_SPLIT", raw)
        assert intel_step._attn_split_k() == want


def test_gemv_pub_never_exceeds_the_device_workgroup_limit():
    class Dev:
        def __init__(self, limit):
            self.max_work_group = limit

    assert intel_step._gemv_pub(Dev(64), 200) == 1       # parts larger than max_work_group
    assert intel_step._gemv_pub(Dev(128), 64) == 2
    assert intel_step._gemv_pub(Dev(256), 32) == 8
    assert intel_step._gemv_pub(Dev(512), 0) == 1


def test_attn_split_auto_picks_the_measured_k_per_head_count():
    """Auto gives K=32 to 8 and 24 heads, K=16 to 16 heads and other >=17-head packs.

    The 27B attention was 34% of its step at 2,049 keys; K=16 measured 62.64 ms/token
    against 79.18 without a split (A770, 2026-12-14 page).
    """
    assert intel_step._attn_split_auto(8) == 32
    assert intel_step._attn_split_auto(16) == 16
    assert intel_step._attn_split_auto(1) == 16
    assert intel_step._attn_split_auto(17) == 16
    assert intel_step._attn_split_auto(24) == 32
    assert intel_step._attn_split_auto(64) == 16


def test_attn_split_refuses_paths_that_do_not_launch_it(monkeypatch, tmp_path):
    """A set env must not be silently ignored by non-resident or fused mode."""
    monkeypatch.setenv("KINDI_INTEL_ATTN_SPLIT", "4")
    with pytest.raises(ValueError, match="resident per-token"):
        intel_step.ArcStep(str(tmp_path), resident=False)
    monkeypatch.setenv("KINDI_INTEL_ATTN", "1")
    monkeypatch.setenv("KINDI_INTEL_ATTN_FUSED", "1")
    with pytest.raises(ValueError, match="does not apply"):
        intel_step.ArcStep(str(tmp_path), resident=True)


def _split_attention_numpy(q, K, V, gate, parts):
    """The B1 split/combine math on the host, in the device kernel's order."""
    HD, n = q.shape[0], K.shape[0]
    pmax = np.empty(parts, dtype=np.float32)
    psum = np.empty(parts, dtype=np.float32)
    pacc = np.empty((parts, HD), dtype=np.float32)
    for s in range(parts):
        lo, hi = (s * n) // parts, ((s + 1) * n) // parts
        sc = np.empty(hi - lo, dtype=np.float32)
        for i, t in enumerate(range(lo, hi)):
            a = np.float32(0.0)
            for j in range(HD):
                a = np.float32(a + np.float32(np.float32(K[t, j]) * np.float32(q[j])))
            sc[i] = np.float32(a * np.float32(0.0625))
        mx = np.float32(-1e30)
        for value in sc:
            mx = np.maximum(mx, value)
        ex = np.exp(sc - mx)
        tot = np.float32(0.0)
        for value in ex:
            tot = np.float32(tot + np.float32(value))
        acc = np.zeros(HD, dtype=np.float32)
        for i, t in enumerate(range(lo, hi)):
            for j in range(HD):
                acc[j] = np.float32(acc[j] + np.float32(np.float32(ex[i])
                                                           * np.float32(V[t, j])))
        pmax[s], psum[s], pacc[s] = mx, tot, acc
    mx = np.float32(-1e30)
    for value in pmax:
        mx = np.maximum(mx, value)
    tot = np.float32(0.0)
    acc = np.zeros(HD, dtype=np.float32)
    for s in range(parts):
        scale = np.float32(np.exp(np.float32(pmax[s] - mx)))
        tot = np.float32(tot + np.float32(psum[s] * scale))
        for j in range(HD):
            acc[j] = np.float32(acc[j] + np.float32(pacc[s, j] * scale))
    out = np.empty(HD, dtype=np.float32)
    for j in range(HD):
        out[j] = np.float32(np.float32(acc[j] / tot) * np.float32(intel_step._sigm(gate[j])))
    return out


@pytest.mark.parametrize("parts", (2, 4, 8))
def test_attn_split_math_matches_the_reference_softmax(parts):
    """Splitting the key range and combining the partials keeps the K10 result."""
    rng = np.random.RandomState(66)
    n, HD = 37, 8
    q = rng.randn(HD).astype(np.float32)
    K = rng.randn(n, HD).astype(np.float32).astype(np.float16).astype(np.float32)
    V = rng.randn(n, HD).astype(np.float32).astype(np.float16).astype(np.float32)
    gate = rng.randn(HD).astype(np.float32)
    want = intel_step._attn_decode_numpy(q, K, V, gate)
    got = _split_attention_numpy(q, K, V, gate, parts)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
    assert np.all(np.isfinite(got))


def test_q8_0_cache_round_trips_within_half_a_step():
    """The host q8_0 cache is int8 + one fp16 scale per 32 values, like the CUDA layout.

    Error is bounded by half a quantization step (plus the fp16 scale's own rounding); an
    all-zero block stores a zero scale and decodes exactly, so an untouched cache is not NaN.
    """
    rng = np.random.RandomState(63)
    x = rng.randn(6, 128).astype(np.float32) * np.linspace(0.5, 4.0, 6, dtype=np.float32)[:, None]
    q, d = intel_step.q8_0_encode(x)
    assert q.shape == x.shape and q.dtype == np.int8
    assert d.shape == (6, 4) and d.dtype == np.float16
    got = intel_step.q8_0_decode(q, d)
    step = np.repeat(d.astype(np.float32), 32, axis=-1)
    assert (np.abs(got - x) <= step / 2 + np.abs(x) * 1e-3).all()
    z = np.zeros((3, 32), dtype=np.float32)
    qz, dz = intel_step.q8_0_encode(z)
    assert not qz.any() and not dz.any()
    np.testing.assert_array_equal(intel_step.q8_0_decode(qz, dz), z)
    with pytest.raises(ValueError, match="multiple of 32"):
        intel_step.q8_0_encode(np.zeros(100, dtype=np.float32))
    with pytest.raises(ValueError, match="cannot come from"):
        intel_step.q8_0_decode(np.zeros(32, dtype=np.int8), np.zeros(2, dtype=np.float16))


def test_k8v4_v_cache_round_trips_within_half_a_step():
    """The k8v4 V codec is symmetric 4-bit, one fp16 scale per 32 values, like the CUDA layout.

    The scale is amax / 7 (the largest magnitude maps to +/-7), so error is bounded by half a
    step plus the fp16 scale's own rounding; the low nibble is the even index, and a zero block
    stores a zero scale and zero nibbles so it decodes exactly.
    """
    rng = np.random.RandomState(64)
    x = rng.randn(4, 128).astype(np.float32) * np.linspace(0.5, 4.0, 4, dtype=np.float32)[:, None]
    packed, d = intel_step.q4_encode(x)
    assert packed.shape == (4, 64) and packed.dtype == np.uint8
    assert d.shape == (4, 4) and d.dtype == np.float16
    got = intel_step.q4_decode(packed, d)
    step = np.repeat(d.astype(np.float32), 32, axis=-1)
    assert (np.abs(got - x) <= step / 2 + np.abs(x) * 1e-3).all()
    assert (np.abs(got - x) <= np.abs(x).max(axis=-1, keepdims=True) / 14 + 1e-5).all()
    z = np.zeros((2, 32), dtype=np.float32)
    pz, dz = intel_step.q4_encode(z)
    assert (pz == 0x88).all() and not dz.any()      # q = 0 stores as the neutral nibble 8
    np.testing.assert_array_equal(intel_step.q4_decode(pz, dz), z)
    with pytest.raises(ValueError, match="multiple of 32"):
        intel_step.q4_encode(np.zeros(100, dtype=np.float32))
    with pytest.raises(ValueError, match="cannot come from"):
        intel_step.q4_decode(np.zeros(16, dtype=np.uint8), np.zeros(2, dtype=np.float16))


def test_kv_bytes_counts_the_layout_it_stores():
    """The report's footprint follows the arrays: f16 4 B, q8_0 2 B + 1/8, k8v4 1.5 B + 1/8 a value."""
    cells = 32 * 10_000
    assert intel_step._kv_bytes("f16", cells) == 4 * cells
    assert intel_step._kv_bytes("q8_0", cells) == 2 * cells + 4 * (cells // 32)
    assert intel_step._kv_bytes("k8v4", cells) == cells + cells // 2 + 4 * (cells // 32)


def test_kv_mode_refuses_what_it_cannot_serve(monkeypatch):
    """The Arc step's cache mode: f16 by default, q8_0 and gated k8v4 only for host attention.

    The ARC-1 device kernels read f16 K/V, so either quantized mode with KINDI_INTEL_ATTN=1 is a
    configuration error rather than a silent fallback; the codecs' 32-value block also rules out
    a head dim that is not a multiple of it, and k8v4 keeps the CUDA cache's experimental gate.
    """
    assert intel_step._kv_mode("", False, 128) == "f16"
    assert intel_step._kv_mode(None, False, 256) == "f16"
    assert intel_step._kv_mode("Q8_0", False, 128) == "q8_0"
    with pytest.raises(SystemExit, match="host attention"):
        intel_step._kv_mode("q8_0", True, 128)
    with pytest.raises(SystemExit, match="multiple of 32"):
        intel_step._kv_mode("q8_0", False, 100)
    monkeypatch.delenv("KINDI_KV_EXPERIMENTAL", raising=False)
    with pytest.raises(SystemExit, match="KINDI_KV_EXPERIMENTAL=1"):
        intel_step._kv_mode("k8v4", False, 128)
    monkeypatch.setenv("KINDI_KV_EXPERIMENTAL", "1")
    assert intel_step._kv_mode("K8V4", False, 128) == "k8v4"
    with pytest.raises(SystemExit, match="host attention"):
        intel_step._kv_mode("k8v4", True, 128)
    with pytest.raises(SystemExit, match="multiple of 32"):
        intel_step._kv_mode("k8v4", False, 100)
    with pytest.raises(SystemExit, match="f16, q8_0 or k8v4"):
        intel_step._kv_mode("fp8", False, 128)


def test_attn_decode_online_matches_batch():
    """The online twin is the batch twin's math: same result up to rescale rounding.

    Pins the `attn_fused` decode contract (running max/sum with rescaling, single pass)
    against the batch spec twin at a tolerance the rescale multiplications fit in; the
    device kernel is then checked against the online twin by composition below."""
    rng = np.random.RandomState(63)
    n, HD = 9, 16
    q = rng.randn(HD).astype(np.float32)
    K = rng.randn(n, HD).astype(np.float32).astype(np.float16).astype(np.float32)
    V = rng.randn(n, HD).astype(np.float32).astype(np.float16).astype(np.float32)
    gate = rng.randn(HD).astype(np.float32)
    got = intel_step._attn_decode_online_numpy(q, K, V, gate)
    want = intel_step._attn_decode_numpy(q, K, V, gate)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    assert np.all(np.isfinite(got))


def test_attn_fused_order_matches_host_math():
    """The ARC-1f op order: norm+RoPE, f16 append, online-softmax scores/weighted-V, gate.

    Composes the two spec twins over one synthetic head through an f16 K/V cache and
    checks the result against the host `_attn` lines computed independently: the fused
    kernel must implement exactly this order, so the twin composition is its contract.
    The online rescale rounding widens the tolerance to 1e-6 (verified tight above)."""
    rng = np.random.RandomState(65)
    HD, rh = 16, 4
    qhalf = rng.randn(HD).astype(np.float32)
    ksrc = rng.randn(HD).astype(np.float32)
    vrow = rng.randn(HD).astype(np.float32)
    wq = (0.5 + rng.rand(HD)).astype(np.float32)
    wk = (0.5 + rng.rand(HD)).astype(np.float32)
    cs = rng.randn(rh).astype(np.float32)
    sn = rng.randn(rh).astype(np.float32)
    gate = rng.randn(HD).astype(np.float32)
    n = 3
    Kh = rng.randn(n, HD).astype(np.float32)
    Vh = rng.randn(n, HD).astype(np.float32)
    q = intel_step._qk_norm_rope_numpy(qhalf, wq, cs, sn, HD, rh)
    k = intel_step._qk_norm_rope_numpy(ksrc, wk, cs, sn, HD, rh)
    K = np.concatenate([Kh, k[None, :]], axis=0)
    V = np.concatenate([Vh, vrow[None, :]], axis=0)
    Kf = K.astype(np.float16).astype(np.float32)
    Vf = V.astype(np.float16).astype(np.float32)
    got = intel_step._attn_decode_online_numpy(q, Kf, Vf, gate)
    tmpq = intel_step._rms_rows(qhalf, wq, HD)
    want_q = tmpq.copy()
    a_, b_ = tmpq[:rh], tmpq[rh:2 * rh]
    want_q[:rh] = a_ * cs - b_ * sn
    want_q[rh:2 * rh] = a_ * sn + b_ * cs
    tmpk = intel_step._rms_rows(ksrc, wk, HD)
    want_k = tmpk.copy()
    c_, d_ = tmpk[:rh], tmpk[rh:2 * rh]
    want_k[:rh] = c_ * cs - d_ * sn
    want_k[rh:2 * rh] = c_ * sn + d_ * cs
    Kr = np.concatenate([Kh, want_k[None, :]], axis=0).astype(np.float16).astype(np.float32)
    Vr = np.concatenate([Vh, vrow[None, :]], axis=0).astype(np.float16).astype(np.float32)
    sc = np.sum(Kr * want_q[None, :], axis=1).astype(np.float32) * np.float32(0.0625)
    mx = np.max(sc)
    ex = np.exp(sc - mx)
    pr = (ex / np.sum(ex)).astype(np.float32)
    acc = np.sum(Vr * pr[:, None], axis=0).astype(np.float32)
    want = (acc * intel_step._sigm(gate)).astype(np.float32)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    assert np.all(np.isfinite(got))


@pytest.mark.hardware
@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 2B pack")
def test_attn_live_matches_fallback(monkeypatch):
    """The ARC-1 gate: device RMS/RoPE/scores/softmax must reproduce the host path's tokens.

    Runs the 2B teacher-forced oracle twice (KINDI_INTEL_ATTN=1 vs 0); both must verify
    against the CPU engine with identical tokens. Skipped without KINDI_INTEL_LIVE=1, so
    CPU-only CI never needs a GPU; the benchmark page records the measured runs."""
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2b")
    if not os.path.isdir(pack):
        pytest.skip("no 2B pack")
    monkeypatch.setenv("KINDI_INTEL_ATTN", "1")
    on = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_ATTN", "0")
    off = intel_step.run_step(pack, None, 2, device_name="Arc")
    assert on["ok"] and off["ok"]
    assert [s["tok"] for s in on["steps"]] == [s["tok"] for s in off["steps"]]


@pytest.mark.hardware
@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 2B pack")
def test_attn_fused_matches_fallback(monkeypatch):
    """The ARC-1f gate: the fused single pass must reproduce the host path's tokens.

    Runs the 2B teacher-forced oracle three ways (fused, split, host fallback); all
    three must verify against the CPU engine with identical tokens. Skipped without
    KINDI_INTEL_LIVE=1, so CPU-only CI never needs a GPU."""
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2b")
    if not os.path.isdir(pack):
        pytest.skip("no 2B pack")
    monkeypatch.setenv("KINDI_INTEL_ATTN", "1")
    monkeypatch.setenv("KINDI_INTEL_ATTN_FUSED", "1")
    fused = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_ATTN_FUSED", "0")
    split = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_ATTN", "0")
    off = intel_step.run_step(pack, None, 2, device_name="Arc")
    assert fused["ok"] and split["ok"] and off["ok"]
    assert [s["tok"] for s in fused["steps"]] == [s["tok"] for s in split["steps"]]
    assert [s["tok"] for s in fused["steps"]] == [s["tok"] for s in off["steps"]]


class _ClLib(object):
    """Records the release calls a device makes; every call answers CL_SUCCESS."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.calls.append(name)
            return 0
        return call


def test_raw_device_reads_and_writes_keep_their_byte_offset():
    """The K/V mirror reads a layer prefix at an offset, so the offset must reach OpenCL."""
    calls = []

    class _Lib(object):
        def clEnqueueReadBuffer(self, *args):
            calls.append(("read", args))
            return 0

        def clEnqueueWriteBuffer(self, *args):
            calls.append(("write", args))
            return 0

    dev = intel_step._Device.__new__(intel_step._Device)
    dev.lib, dev.queue = _Lib(), 1
    dev.report, dev.enqueues = {"returncodes": {}}, 0
    dev.read_bytes(2, 8, "r", offset=12)
    dev.write_bytes(2, np.arange(4, dtype=np.uint16), "w", offset=16)
    assert calls[0][1][3] == 12 and calls[0][1][4] == 8
    assert calls[1][1][3].value == 16 and calls[1][1][4].value == 8


def test_the_kv_mirror_moves_only_the_prefix_at_each_layer_offset():
    """One layer's positions are contiguous, so no whole-cache read or temporary is needed."""
    class _Dev(object):
        def __init__(self):
            self.reads, self.writes = [], []

        def read_bytes(self, buf, nbytes, key, offset=0):
            self.reads.append((buf, nbytes, offset))
            return np.arange(offset, offset + nbytes // 2, dtype=np.uint16).tobytes()

        def write_bytes(self, buf, data, key, blocking=False, offset=0):
            self.writes.append((buf, np.asarray(data, dtype=np.uint16).copy(), offset, blocking))

    ctx, nkv, hd, n = 8, 1, 2, 2
    step = SimpleNamespace(ctx=ctx, NKV=nkv, HD=hd, attn_layers=[1, 3],
                           Kdev="K", Vdev="V", dev=_Dev(),
                           Kc={1: np.zeros((ctx, nkv, hd), np.float16),
                               3: np.zeros((ctx, nkv, hd), np.float16)},
                           Vc={1: np.zeros((ctx, nkv, hd), np.float16),
                               3: np.zeros((ctx, nkv, hd), np.float16)})
    intel_step.ArcStep.read_kv_mirror(step, n)
    stride = ctx * nkv * hd * 2
    assert [(b, nb, off) for b, nb, off in step.dev.reads] == [
        ("K", 8, 0), ("K", 8, stride), ("V", 8, 0), ("V", 8, stride)]
    assert step.Kc[1][:n].view(np.uint16).reshape(-1).tolist() == [0, 1, 2, 3]
    assert step.Kc[3][:n].view(np.uint16).reshape(-1).tolist() == [stride, stride + 1, stride + 2, stride + 3]

    step.Kc[1][:n] = np.array([1, 2, 3, 4], dtype=np.float16).reshape(n, nkv, hd)
    step.Kc[3][:n] = np.array([5, 6, 7, 8], dtype=np.float16).reshape(n, nkv, hd)
    intel_step.ArcStep.write_kv_mirror(step, n)
    assert [(b, off, blocking) for b, _d, off, blocking in step.dev.writes] == [
        ("K", 0, True), ("K", stride, True), ("V", 0, True), ("V", stride, True)]
    assert step.dev.writes[0][1].view(np.float16).tolist() == [1, 2, 3, 4]
    assert step.dev.writes[1][1].view(np.float16).tolist() == [5, 6, 7, 8]


def test_device_flush_submits_without_waiting_and_checks_the_code():
    dev = intel_step._Device.__new__(intel_step._Device)
    dev.lib, dev.queue, dev.report = _ClLib(), 1, {"returncodes": {}}
    dev.flush()
    assert dev.lib.calls == ["clFlush"]

    class _Failing(object):
        def clFlush(self, queue):
            return -30

    dev.lib = _Failing()
    with pytest.raises(ValueError, match="clFlush"):
        dev.flush()

    dev.queue = None
    with pytest.raises(RuntimeError, match="released"):
        dev.flush()


def test_the_resident_step_flushes_after_every_layer():
    """The driver starts a step's kernels only when the queue is submitted.  Without a flush per
    layer the host built all 645 launches before the GPU ran any of them; the flush overlaps the
    two and does not change an op or an enqueue."""
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    events = []

    class _Dev(object):
        def write(self, buf, data, key):
            events.append("write")

        def flush(self):
            events.append("flush")

        def read(self, buf, n, key):
            return np.zeros(n, np.float32)

    step.dev, step.h, step.D = _Dev(), 1, 4
    step.NL, step.attn_layers, step._pending = 3, {1}, None
    step._embed = lambda tok: np.zeros(4, np.float32)
    step._attn_resident = lambda il, pos: events.append("attn%d" % il)
    step._gdn_resident = lambda il: events.append("gdn%d" % il)
    step._ffn_resident = lambda il: events.append("ffn%d" % il)

    out = intel_step.ArcStep._step_resident(step, 1, 0, head=False)
    assert out.shape == (4,)
    assert events == ["write", "gdn0", "ffn0", "flush", "attn1", "ffn1", "flush",
                      "gdn2", "ffn2", "flush"]


def test_a_device_release_frees_every_object_it_created_once():
    dev = intel_step._Device.__new__(intel_step._Device)
    dev.report = {"returncodes": {}}
    dev.lib = _ClLib()
    dev.queue, dev.context = 11, 12
    dev.buffers, dev.kernels, dev.programs = [21, 22], [31, 32], [41]
    dev.enqueues, dev._released = 0, False
    assert dev.release() == 5              # two kernels, one program, two buffers
    assert dev.lib.calls == ["clFinish", "clReleaseKernel", "clReleaseKernel", "clReleaseProgram",
                             "clReleaseMemObject", "clReleaseMemObject",
                             "clReleaseCommandQueue", "clReleaseContext"]
    assert (dev.buffers, dev.kernels, dev.programs) == ([], [], [])
    assert dev.queue is None and dev.context is None
    assert dev.release() == 0 and len(dev.lib.calls) == 8      # a second call is a no-op


def test_a_device_whose_setup_failed_halfway_still_releases():
    dev = intel_step._Device.__new__(intel_step._Device)
    dev.report = {"returncodes": {}}
    dev.lib = _ClLib()
    dev.queue = dev.context = None
    dev.buffers, dev.kernels, dev.programs = [], [7], []
    dev.enqueues, dev._released = 0, False
    assert dev.release() == 1
    assert dev.lib.calls == ["clReleaseKernel"]


def test_the_attn_build_option_follows_the_head_dim():
    """HD % 8 == 0 is the only head_dim the half8 K/V loads can index exactly, so every other one
    asks for the scalar path instead of being refused at pack load. That tail is a lane-alignment
    fallback on a driver that has fp16; without `cl_khr_fp16` neither path builds (`vstore_half`)."""
    wg = b"-DATTN_WG_MAX=%d" % intel_step.ATTN_WG_MAX
    assert intel_step._attn_build_options(128) == wg
    assert intel_step._attn_build_options(256) == wg
    assert intel_step._attn_build_options(100) == wg + b" -DKINDI_NO_HALF8=1"
    assert intel_step._attn_build_options(6) == wg + b" -DKINDI_NO_HALF8=1"


def test_attn_workgroup_capacity_is_a_build_option_not_a_second_literal():
    """The Python constant is passed with -D; the source has no 2048 to drift from."""
    assert "#define ATTN_WG_MAX" not in intel_step.GATES_SOURCE
    assert (b"-DATTN_WG_MAX=%d" % intel_step.ATTN_WG_MAX) in intel_step._attn_build_options(128)


def test_a_device_without_fp16_is_refused_before_a_program_is_built():
    """The f16 K/V cache needs cl_khr_fp16; a late OpenCL build error is not a useful diagnosis."""
    with pytest.raises(ValueError, match="cl_khr_fp16"):
        intel_step._require_fp16({"extensions": "cl_khr_fp64"})
    intel_step._require_fp16({"extensions": "cl_khr_fp16 cl_khr_fp64"})


def _half8_lane(base, j):
    """The K/V half `vload_half8((base + j) >> 3, Kdev)` reads for lane j (OpenCL: p[8o .. 8o+7])."""
    return ((base + j) >> 3) * 8


def _kv_dot(K, q, hd, base, vector):
    """The kernel's score loop (intel_step.py:530-545): vector blocks of 8, then the scalar tail."""
    a, j = 0.0, 0
    while vector and j + 8 <= hd:
        o = _half8_lane(base, j)
        # the kernel's `a += pr.s0; a += pr.s1; ...`: eight sequential adds, left to right, so an
        # exactly aligned load reproduces the scalar sum bit for bit (a np.dot here would round
        # differently and hide that the indices are what changed)
        for lane in range(8):
            a += float(K[o + lane]) * float(q[j + lane])
        j += 8
    while j < hd:
        a += float(K[base + j]) * float(q[j])
        j += 1
    return a


def test_half8_kv_lanes_read_the_wrong_block_when_head_dim_is_not_a_multiple_of_8():
    """Pins the arithmetic behind `-DKINDI_NO_HALF8` without the Arc.

    `attn_decode`/`attn_fused` compute `base = moff + (t * NKV + kv) * HD` and load K with
    `vload_half8((base + j) >> 3, Kdev)` (intel_step.py:530-537 and its four siblings).
    `vload_half8` returns p[8o .. 8o+7], so lane j comes from `8 * ((base + j) // 8)`, which is
    `base + j` only while that index is 8-aligned. The host computes `moff = ai * ctx * NKV * HD`
    (intel_step.py:1558), so every base is a multiple of HD: aligned for HD % 8 == 0, and for any
    other HD the `(t * NKV + kv)` term walks off the grid. The first `base % 8` lanes of each 8-block
    then read halves *before* the row (the tail of the block is still right, which is why the bug
    looks like a small numeric drift). `_attn_build_options` turns the vector path off for exactly
    those packs, and the scalar `vload_half(base + j)` is exact at every HD.
    """
    hd, nkv = 12, 2                       # a legal head_dim (HD > 256 is what the host refuses)
    rng = np.random.default_rng(11)
    K = rng.standard_normal(2048).astype(np.float16)   # the f16 K cache, one distinct half per index
    q = rng.standard_normal(hd).astype(np.float32)
    assert intel_step._attn_build_options(hd).endswith(b"-DKINDI_NO_HALF8=1")
    # the mirror is only useful while the kernel says the same two things
    assert "vload_half8((base + j) >> 3" in intel_step.GATES_SOURCE
    assert "vload_half(base + j, (const __global half *)Kdev)" in intel_step.GATES_SOURCE

    base = 0 + (1 * nkv + 1) * hd          # moff = 0 (an HD multiple), t = 1, kv = 1 -> 36
    assert base == 36 and base % 8 == 4
    # lane j reads the start of the 8-half block that holds it, so every lane whose own index is not
    # 8-aligned comes from earlier in the block (32 instead of 33, 40 instead of 41, ...); only the
    # one lane per block that lands on the boundary is right
    wrong = 0
    for j in range(0, 16):
        want = base + j
        got = _half8_lane(base, j)
        assert got == 8 * (want // 8)
        assert (got != want) == (want % 8 != 0)
        wrong += got != want
    assert wrong == 14                    # seven of each block's eight lanes; one boundary lane is exact

    scalar = _kv_dot(K, q, hd, base, vector=False)
    vector = _kv_dot(K, q, hd, base, vector=True)
    assert vector != scalar
    # not float noise: the disagreement is the four misread lanes, each a full half's worth of dot
    assert abs(vector - scalar) > 1e-3


def test_half8_kv_lanes_are_exact_when_head_dim_is_a_multiple_of_8():
    """The same loop at HD % 8 == 0: every base is 8-aligned, so vector and scalar agree exactly."""
    hd, nkv, ctx, n = 128, 2, 16, 4
    rng = np.random.default_rng(5)
    K = rng.standard_normal(hd * nkv * (ctx + n) * 3).astype(np.float16)
    q = rng.standard_normal(hd).astype(np.float32)
    assert b"KINDI_NO_HALF8" not in intel_step._attn_build_options(hd)
    for ai in range(3):
        moff = ai * ctx * nkv * hd          # the host's moff, intel_step.py:1558
        for t in range(n):
            for kv in range(nkv):
                base = moff + (t * nkv + kv) * hd
                assert base % 8 == 0
                for j in range(0, hd, 8):
                    assert _half8_lane(base, j) == base + j
                assert _kv_dot(K, q, hd, base, vector=True) == _kv_dot(K, q, hd, base, vector=False)


class _InfoLib(object):
    """clGetDeviceInfo for one fake device: strings for the info params, 8 for the scalars."""

    strings = {0x102B: b"Intel(R) Arc(TM) A770 Graphics", 0x102C: b"Intel", 0x102D: b"32.0.101.9175",
               0x102F: b"OpenCL 1.2 ", 0x1031: b"OpenCL C 1.2 ",
               0x1030: b"cl_khr_fp16 cl_khr_fp64 cl_khr_subgroups"}

    def clGetDeviceInfo(self, device, param, size, buf, written):
        text = self.strings.get(param)
        if buf is None:
            written._obj.value = (len(text) + 1) if text else 8
            return 0
        data = (text + b"\0") if text else ctypes.string_at(ctypes.byref(ctypes.c_uint64(8)), 8)
        n = min(len(data), int(size))
        ctypes.memmove(buf, data, n)
        written._obj.value = n
        return 0


def test_the_device_report_carries_the_extension_string():
    """`intel_step` reads `fp16` from this dict, and until 2026-11-29 the key was absent, so every
    device reported fp16=False and `HAVE_HALF8` stayed 0 in every build - the half8 K/V loads
    were dead on the A770 even though it advertises the extension."""
    info = intel_cl._device_report(_InfoLib(), 0)
    assert "cl_khr_fp16" in info["extensions"]
    assert info["name"].startswith("Intel")


def test_the_scalar_kv_loads_cast_the_ushort_cache_to_half():
    """``vload_half`` takes ``const __global half *``, and the cache is ``ushort`` storage: an
    uncast call is a type error on every driver (the half8 path already casts)."""
    src = intel_step.GATES_SOURCE
    assert src.count("vload_half(") == 14                 # + 2 scalar loads in attn_split_groupN
    assert src.count("(const __global half *)") == 24     # scalar + half8 loads (incl. groupN)
    assert "vload_half(base + j, Kdev)" not in src
    assert "vload_half(base + j, Vdev)" not in src


def test_the_kernel_can_force_the_scalar_kv_path():
    src = intel_step.GATES_SOURCE
    assert "#ifdef KINDI_NO_HALF8" in src
    # the override comes after the cl_khr_fp16 probe, so a device that has fp16 can still be told
    # to compile the scalar loads
    assert src.index("#ifdef cl_khr_fp16") < src.index("#ifdef KINDI_NO_HALF8")


class _BuildLib(object):
    """Enough of the OpenCL program API to record the build options a caller passes."""

    def __init__(self):
        self.builds = []

    def clCreateProgramWithSource(self, _ctx, _n, _strings, _lengths, _code):
        return 5

    def clBuildProgram(self, _program, _n, _handles, options, _cb, _user):
        self.builds.append(options)
        return 0


def test_build_hands_the_attn_option_to_clbuildprogram():
    dev = intel_step._Device.__new__(intel_step._Device)
    dev.lib, dev.context, dev.handles = _BuildLib(), 1, (1,)
    dev.report = {"returncodes": {}}
    dev.programs = []
    assert dev._build("source", "k", options=b"-DKINDI_NO_HALF8=1") == 5
    dev._build("source", "k")                       # the default still passes no options
    assert dev.lib.builds == [b"-DKINDI_NO_HALF8=1", None]
    assert dev.programs == [5, 5]                   # one registration per build, never a duplicate


class _FailedBuildLib(_ClLib):
    """A program object that is created but does not build; `_ClLib` records the release."""

    def clCreateProgramWithSource(self, _ctx, _n, _strings, _lengths, code):
        code._obj.value = 0
        return 7

    def clBuildProgram(self, _program, _n, _handles, _options, _cb, _user):
        return -11                                   # CL_BUILD_PROGRAM_FAILURE

    def clGetProgramBuildInfo(self, *_args):
        return -30                                   # no log to read; the message still names the build


def test_a_program_that_fails_to_build_is_registered_before_release():
    """HIF-9: `clCreateProgramWithSource` succeeds, then `clBuildProgram` fails.

    `_setup` raises out of `_Device.__init__`, which calls `release()` and re-raises because the
    caller never receives the device. The program must already be in `self.programs` at that point,
    or the failed build leaks its program object on the driver. Pinned on the host, no GPU needed.
    """
    dev = intel_step._Device.__new__(intel_step._Device)
    dev.report = {"returncodes": {}}
    dev.lib, dev.handles, dev.device_handle = _FailedBuildLib(), (1,), 1
    dev.queue = dev.context = None
    dev.kernels, dev.buffers, dev.programs = [], [], []
    dev.enqueues, dev._released = 0, False
    with pytest.raises(ValueError, match="did not build"):
        dev._build("source", "rms_sum")
    assert dev.programs == [7]                       # registered before the build, so release sees it
    assert dev.release() == 1
    assert dev.lib.calls == ["clReleaseProgram"]
    assert dev.programs == []


def test_a_build_failure_during_setup_is_released_by_the_constructor():
    """The production cleanup path, not just its two units.

    `_Device.__init__` catches a failed `_setup`, calls `release()` and re-raises, because the caller
    never receives the half-built device. A `_setup` that reaches a failing `_build` must therefore
    leave the program registered for `release()` and no OpenCL object behind.
    """
    lib = _FailedBuildLib()

    class _Probe(intel_step._Device):
        def _setup(self, _loader, _opener, _device, _device_name):
            self.lib, self.handles, self.device_handle = lib, (1,), 1
            self.queue = self.context = None
            self._build("source", "rms_sum")

    with pytest.raises(ValueError, match="did not build"):
        _Probe(None, None, 0, None, {"returncodes": {}})
    assert lib.calls == ["clReleaseProgram"]


def test_the_device_initialises_its_counters_before_setup():
    """`_Device.__init__` must set its counters before `_setup` runs.

    `_setup` writes the zeroed convolution state through `write()`, which increments
    `self.enqueues`; the 2026-11-28 live gate died on that first write with
    `AttributeError: '_Device' object has no attribute 'enqueues'` because the assignment had been
    folded into the end of the `attn_options` comment. `_setup` is the device boundary here.
    """
    seen = {}

    class _Probe(intel_step._Device):
        def _setup(self, loader, opener, device, device_name):
            seen["enqueues"] = self.enqueues
            seen["attn_options"] = self.attn_options
            raise RuntimeError("stop before OpenCL")

    with pytest.raises(RuntimeError, match="stop before OpenCL"):
        _Probe(None, None, 0, None, lambda *a: None, attn_options=b"-DKINDI_NO_HALF8=1")
    assert seen == {"enqueues": 0, "attn_options": b"-DKINDI_NO_HALF8=1"}

def test_every_gemv_takes_the_phase_split(monkeypatch):
    """A split GEMV reduces its phases in one work-group; a one-phase GEMV writes out directly.

    The 2026-11-26 wiring launched `pack_gemv4` with parts=1, one work-item per four rows that
    walked all 40 phases of a 4096 x 5120 row itself: 2.310 ms against 0.470 ms at one part per
    phase. The split then needed a second reduce launch per matrix, and on the 27B that reduce
    alone measured 22.3 ms/token (2026-12-07 profile) because every matrix wrote rows x parts
    partials. The work-group kernel keeps the phase split but sums the parts in local memory,
    so one launch produces the finished row and the reduce enqueue is gone. This pins that
    structure, not a number: the phase split and the ascending part order are what keep the
    arithmetic equal to the old two-launch path.
    """
    shapes = {"wide": (17408, 5120), "thin": (1024, 128)}
    seen = {"gemv": []}
    launched = []

    class _Dev(object):
        lib, queue = object(), 77
        gemv, gemv_wg = object(), object()
        enqueues = 0
        max_work_group = 1024

    def fake_set_gemv_args(_lib, _kernel, codes, scales, x, out, rows, cols, parts, coff, soff):
        seen["gemv"].append({"kernel": _kernel, "out": out, "rows": rows, "cols": cols,
                             "parts": parts, "coff": coff, "soff": soff})

    def fake_launch_2d(_lib, _queue, _kernel, dim0, dim1, _report, key):
        launched.append(("2d", key, dim0, dim1))

    def fake_launch_2d_local(_lib, _queue, _kernel, dim0, dim1, loc0, loc1, _report, key):
        launched.append(("2d-local", key, dim0, dim1, loc0, loc1))

    monkeypatch.setattr(intel_step, "_set_gemv_args", fake_set_gemv_args)
    monkeypatch.setattr(intel_step, "_launch_2d", fake_launch_2d)
    monkeypatch.setattr(intel_step, "_launch_2d_local", fake_launch_2d_local)

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.xp = 1000
    step.bc = {name: {"rows": rows, "ne0": cols} for name, (rows, cols) in shapes.items()}
    step.scales = {name: 3000 + i for i, name in enumerate(shapes)}
    step._codes_args = lambda name: (4000 + list(shapes).index(name), 16)
    dev = step.dev

    assert step._gemv_queue("wide", 5000) == 17408
    # 5120 columns is 40 phases; the shape rule picks 20 parts and 16 row blocks
    # in a 512-thread work-group.
    assert seen["gemv"][-1]["parts"] == 20 and seen["gemv"][-1]["out"] == 5000
    assert seen["gemv"][-1]["kernel"] is dev.gemv_wg
    assert launched == [("2d-local", "clEnqueueGemv", 4352, 20, 16, 20)]

    seen["gemv"].clear(), launched.clear()
    assert step._gemv_queue("thin", 6000) == 1024
    # 128 columns is one phase: the GEMV writes the output row directly, no split
    assert seen["gemv"][-1]["parts"] == 1 and seen["gemv"][-1]["out"] == 6000
    assert seen["gemv"][-1]["kernel"] is dev.gemv
    assert launched == [("2d", "clEnqueueGemv", (1024 + 3) // 4, 1)]
    assert dev.enqueues == 2


def test_gemv_group_concatenates_row_blocks_into_one_launch(monkeypatch):
    """q/k/v (or qkv+gate, gate+up) share one folded input, so their row blocks concatenate.

    The host must still pass each tensor's own codes/scales/output, keep the cumulative block
    bounds, and enqueue exactly one launch; the device group kernel maps block to item from
    those bounds. This pins the wiring, not a GPU number.
    """
    shapes = {"q": (6144, 5120), "k": (1024, 5120), "v": (1024, 5120)}
    launched, built = [], []

    class _Dev(object):
        lib, queue = object(), 77
        gemv_program = object()
        enqueues = 0
        max_work_group = 1024

        def cached_kernel(self, program, name, args):
            built.append((program, name, args))
            return object()

    def fake_launch_2d_local(_lib, _queue, _kernel, dim0, dim1, loc0, loc1, _report, key):
        launched.append((key, dim0, dim1, loc0, loc1))

    monkeypatch.setattr(intel_step, "_launch_2d_local", fake_launch_2d_local)
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.xp = 1000
    step.trit_pack = 4
    step.bc = {name: {"rows": rows, "ne0": cols} for name, (rows, cols) in shapes.items()}
    step.scales = {name: 3000 + i for i, name in enumerate(shapes)}
    step._codes_args = lambda name: (4000 + list(shapes).index(name), 16)

    bufs, rows = step._gemv_group(list(shapes), [1, 2, 3])
    assert bufs == (1, 2, 3) and rows == [6144, 1024, 1024]
    assert launched == [("clEnqueueGemv", 2048, 20, 16, 20)]
    assert step.dev.enqueues == 1 and len(built) == 1
    program, name, args = built[0]
    assert program is step.dev.gemv_program and name == "pack_gemv4_group"
    assert [args[i].value for i in (3, 9, 15, 21)] == [6144, 1024, 1024, 0]
    assert [args[i].value for i in (24, 25, 26, 27, 28, 29, 30, 31)] == [
        3, 5120, 20, 1536, 1792, 2048, 2048, 1000]


def test_a_pack_code_file_must_match_its_declared_trit_width():
    """A 4-trit blob behind a 5-trit manifest has plausible offsets but wrong phase strides."""
    bc = {"a.weight": {"rows": 8, "ne0": 128, "bc_off": 0}}
    intel_step._validate_codes(bc, 8 * 26, 5)
    intel_step._validate_codes(bc, 8 * 32, 4)
    with pytest.raises(ValueError, match="needs 208"):
        intel_step._validate_codes(bc, 8 * 32, 5)
    with pytest.raises(ValueError, match="expected 4 or 5"):
        intel_step._validate_codes(bc, 8 * 26, 6)


def test_a_pack_whose_columns_are_not_whole_phases_is_refused():
    """The GEMV walks `cols >> 7` phases, so a tail column or a sub-phase width would be dropped

    silently: 200 columns would compute 128 of them, and 64 would compute nothing and leave the
    output buffer unwritten. Both give plausible but wrong logits, so the pack is refused at load
    with the tensor named (2026-11-29 audit).
    """
    ok = {"blk.0.ffn_down.weight": {"rows": 5120, "ne0": 17408, "bc_off": 0},
          "token_embd.weight": {"rows": 248320, "ne0": 128, "bc_off": 4000}}
    intel_step._validate_codes(ok, 9000)
    with pytest.raises(ValueError, match="blk.0.ffn_down.weight has ne0=200"):
        intel_step._validate_codes({"blk.0.ffn_down.weight": {"rows": 5120, "ne0": 200, "bc_off": 0}})
    with pytest.raises(ValueError, match="blk.0.ffn_down.weight has ne0=64"):
        intel_step._validate_codes({"blk.0.ffn_down.weight": {"rows": 5120, "ne0": 64, "bc_off": 0}})
    with pytest.raises(ValueError, match="rows=0"):
        intel_step._validate_codes({"blk.0.ffn_down.weight": {"rows": 0, "ne0": 128, "bc_off": 0}})
    # a code index that is not strictly increasing would hand a tensor its neighbour's bytes
    with pytest.raises(ValueError, match="strictly increasing"):
        intel_step._validate_codes({"a.weight": {"rows": 8, "ne0": 128, "bc_off": 512},
                                    "b.weight": {"rows": 8, "ne0": 128, "bc_off": 512}})
    # a byte offset past the end of bcodes.bin is a truncated pack, not a short read to absorb
    with pytest.raises(ValueError, match="truncated pack"):
        intel_step._validate_codes({"a.weight": {"rows": 8, "ne0": 128, "bc_off": 4096}}, 4096)


def test_the_render_says_the_logit_comparison_was_skipped():
    """A None diff is the argmax path's normal mode, not a NaN in the logits.

    The line used to print `max|dlogit| nan (nan rel)` for every step of a healthy argmax run,
    which reads exactly like a numerical failure in the model (2026-11-29 audit).
    """
    report = {"pack": {"dir": "pack"}, "ok": True, "ms_per_step": 233.7, "enqueues_per_step": 1959.0,
              "steps": [{"pos": 3, "tok": 31823, "ref_tok": 9624, "got_tok": 9624, "match": True,
                         "max_abs_diff": None, "max_rel_diff": None, "ms": 220.4, "enqueues": 1959},
                        {"pos": 4, "tok": 9624, "ref_tok": 198, "got_tok": 198, "match": True,
                         "max_abs_diff": 2.63e-04, "max_rel_diff": 1.1e-05, "ms": 219.1,
                         "enqueues": 1959}]}
    text = intel_step.render(report)
    assert "skipped (argmax: no logits row)" in text
    assert "nan" not in text                      # a real NaN still prints as nan, a skip does not
    assert "max|dlogit| 0.000263" in text          # the step that did compare keeps its number
    assert "tokens/s" in text
    assert "ms/step" not in text


def test_render_generate_reports_tokens_per_second_and_ttft():
    """The canonical Arc generation summary uses the reporting units, not ms/step."""
    report = {"pack": {"dir": "pack"}, "ok": True, "tokens": [11, 12], "ntokens": 8,
              "prefix": [1, 2],
              "decode_tok_s": 16.25, "ttft_s": 0.359, "enqueues_per_step": 645.0,
              "enqueues": 645, "device": None, "text": ""}
    text = intel_step.render_generate(report)
    assert "16.25 tokens/s" in text
    assert "TTFT 0.359 s" in text
    assert "ms/step" not in text


def test_resident_fusions_are_one_launch_each(monkeypatch):
    """The three resident pair fusions replace six small launches with three.

    This pins the dispatch, not a GPU: `norm_fold` replaces rms_sum+fold_sign,
    `silu_fold` replaces silu_mul+fold_sign, and `gdn_mix_fold` replaces
    gdn_mix+fold_sign.  The local sizes are pinned too: the norm kernel needs the
    two reduction arrays plus one Hadamard block and a scalar, and each elementwise
    kernel needs one Hadamard block.
    """
    launched, locals_seen = [], []

    class _Dev(object):
        lib, queue = object(), 77
        norm_fold, silu_fold, gdn_mix_fold = object(), object(), object()
        enqueues = 0

    def fake_launch(_lib, _queue, _kernel, total, local, _report, key):
        launched.append((key, total, local))

    def fake_local(_lib, _kernel, _index, nbytes):
        locals_seen.append(nbytes)

    monkeypatch.setattr(intel_step, "_launch", fake_launch)
    monkeypatch.setattr(intel_step, "_local_arg", fake_local)
    monkeypatch.setattr(intel_step, "_set_arg", lambda *a: None)

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.use_fused = True
    step.D, step.HB, step.NFF = 5120, 1024, 17408
    step.NV, step.HK, step.NK = 48, 128, 16
    step.h, step.res, step.xn, step.xp = 1, 2, 3, 4
    step.ybuf, step.ybuf2, step.outn = 5, 6, 7
    step.norm_buf = {"w": 8}
    step.sign_buf = {5120: 9, 17408: 10, 6144: 11}

    step._norm_fold_resident("w", 100)
    step._silu_fold_resident(17408)
    step._gdn_mix_fold_resident(200, 6144)

    assert [x[0] for x in launched] == ["clEnqueueNormFold", "clEnqueueSiluFold",
                                       "clEnqueueGdnMixFold"]
    assert [x[1] for x in launched] == [1024, 17 * 512, 6 * 512]
    # norm_fold keeps every Hadamard block of the vector resident, so all blocks share one
    # stage barrier; the old kernel held one block and serialized the rest.  It runs 1024
    # lanes (the device work-group limit) so its reduction and stage walk divide four
    # times finer than 256.
    assert locals_seen == [4096, 4096, 5120 * 4, 4, 4096, 4096]
    assert step.dev.enqueues == 3

    # Every h element is written in the reduction phase and read after the
    # barrier in the block phase, so a block that is not a whole number of
    # reduction lanes would make a fold lane read another lane's write.
    step.D, step.HB = 2000, 1000
    with pytest.raises(ValueError, match="not a power of two"):
        step._norm_fold_fused("w")


def test_gdn_delta_batches_m_loads_without_changing_the_serial_sum():
    """Eight independent M loads per iteration, same i-ascending accumulation order.

    The delta loop is latency-bound: one lane owns one M column and every iteration
    waits on the previous global load to update `sk`.  Loading eight rows before the
    first add gives the compiler eight outstanding loads while `sk` still takes the
    rows in the exact order the host reference uses, so the result is unchanged.
    """
    src = intel_step.GATES_SOURCE
    body = src[src.index("inline void gdn_delta_cell"):src.index("__kernel void gdn_delta(")]
    assert "float m0 = M[mb]" in body
    assert "float m7 = M[mb + 7u * HK]" in body
    assert body.index("sk += m0 * e * ks[i];") < body.index("sk += m7 * e * ks[i + 7u];")
    assert "o += mm0 * qs[i];" in body and "o += mm7 * qs[i + 7u];" in body
    assert "(HK & 7u) == 0u" in body
    call = "gdn_delta_cell(M, moff, h, j, HK, e, ks, qs, dd, vv[j], gbh, go);"
    assert src.count(call) == 3          # gdn_delta, gdn_delta_l2 and the column split share one owner


def test_norm_fold_stage_walk_covers_every_pair_once():
    """The flat q walk must visit each butterfly pair exactly once per stage.

    This is a CPU transcription of the index the kernel uses; a wrong shift, mask or
    pair count would either skip a pair or update one twice, which the 8-token run
    might not catch.
    """
    for hb in (256, 512, 1024, 4096):
        pairs = hb // 2
        for sh, step in enumerate(1 << s for s in range(hb.bit_length() - 1)):
            got = [((q >> sh) << (sh + 1)) + (q & (step - 1)) for q in range(pairs)]
            want = [i for i in range(hb) if (i // step) % 2 == 0]
            assert sorted(got) == want
            assert len(set(got)) == pairs


def test_gdn_delta_eight_row_batch_is_the_same_float32_sum():
    """A CPU transcription of the batched and scalar delta loops: exact equality."""
    rng = np.random.RandomState(19)
    for hk in (12, 128):
        M = rng.randn(hk, hk).astype(np.float32)
        M0 = M.copy()
        ks = rng.randn(hk).astype(np.float32)
        qs = rng.randn(hk).astype(np.float32)
        v = rng.randn(hk).astype(np.float32)
        e, gb = np.float32(0.9), np.float32(0.7)
        col = 3
        scalar_sk = np.float32(0.0)
        for i in range(hk):
            scalar_sk = np.float32(scalar_sk + np.float32(np.float32(M[i, col] * e) * ks[i]))
        batch_sk = np.float32(0.0)
        for i in range(0, hk - hk % 8, 8):
            rows = [np.float32(M0[i + k, col]) for k in range(8)]
            for k in range(8):
                batch_sk = np.float32(batch_sk + np.float32(np.float32(rows[k] * e) * ks[i + k]))
        for i in range(hk - hk % 8, hk):
            batch_sk = np.float32(batch_sk + np.float32(np.float32(M0[i, col] * e) * ks[i]))
        assert scalar_sk == batch_sk
        dd = np.float32((v[col] - scalar_sk) * gb)
        scalar_o = np.float32(0.0)
        batch_o = np.float32(0.0)
        for i in range(hk):
            mm = np.float32(np.float32(M[i, col] * e) + np.float32(ks[i] * dd))
            M[i, col] = mm
            scalar_o = np.float32(scalar_o + np.float32(mm * qs[i]))
        for i in range(0, hk - hk % 8, 8):
            mm = [np.float32(np.float32(M0[i + k, col] * e) + np.float32(ks[i + k] * dd))
                  for k in range(8)]
            for k in range(8):
                batch_o = np.float32(batch_o + np.float32(mm[k] * qs[i + k]))
        for i in range(hk - hk % 8, hk):
            mm = np.float32(np.float32(M0[i, col] * e) + np.float32(ks[i] * dd))
            batch_o = np.float32(batch_o + np.float32(mm * qs[i]))
        assert scalar_o == batch_o


def test_norm_fold_butterflies_every_block_in_one_stage_pass():
    """One barrier per stage, not per block: the old loop paid blocks * 9 barriers.

    The blocks are independent, so holding all of them in local memory and walking
    the stage outside the block loop leaves each block's pair order and value
    unchanged while the work-group pays 9 barriers instead of blocks * 9.
    """
    src = intel_step.NORM_SOURCE
    body = src[src.index("__kernel void norm_fold"):]
    stage = body[body.index("for (uint step = 1; step < hb;"):]
    stage = stage[:stage.index("float sc = 1.0f / sqrt")]
    assert "uint total_pairs = blocks * pairs;" in body
    assert "for (uint q = t; q < total_pairs; q += nt)" in stage
    assert "o[j]" not in body
    assert "o[e] = sg[e] * x" in body
    assert "xp[e] = o[e] * sc" in body
    # add == 2 stores h in the reduction loop and phase two reads it from other
    # lanes, so the local-only fence would leave those global stores unordered.
    assert "barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);" in body


def test_fused_kernels_are_only_compiled_under_the_fused_define():
    """The default build must not compile the resident pair kernels.

    Their sources are always loaded as strings, but each fused kernel sits inside
    `#ifdef KINDI_FUSED`; only a resident fused device adds `-DKINDI_FUSED=1`.
    This keeps the host/server path and the `intel-norm` probe from compiling
    local-memory kernels they never launch.
    """
    for src, names in ((intel_step.NORM_SOURCE, ("norm_fold",)),
                       (intel_step.GATES_SOURCE, ("silu_fold", "gdn_mix_fold"))):
        start = src.index("#ifdef KINDI_FUSED")
        end = src.index("#endif", start)
        for name in names:
            at = src.index("__kernel void " + name)
            assert start < at < end


def test_fused_build_options_are_added_only_for_fused_devices():
    """The device passes the define only when it was constructed for fused kernels."""
    dev = intel_step._Device.__new__(intel_step._Device)
    dev.fused = False
    assert dev._fused_options() is None
    assert dev._fused_options(b"-DKINDI_NO_HALF8=1") == b"-DKINDI_NO_HALF8=1"
    dev.fused = True
    assert dev._fused_options() == b"-DKINDI_FUSED=1"
    assert dev._fused_options(b"-DKINDI_NO_HALF8=1") == \
        b"-DKINDI_FUSED=1 -DKINDI_NO_HALF8=1"


@pytest.mark.hardware
@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 2B pack")
def test_resident_live_matches_default(monkeypatch):
    """The opt-in resident path must produce the same tokens as the host-residual path.

    `KINDI_INTEL_RESIDENT=1` keeps h and the layer intermediates on the card, which removes
    the per-layer uploads and blocking reads.  It changes the arithmetic order in the GEMV
    reductions (the same phase split both paths use), so token identity against the default
    path is the gate; the measured speedup belongs on the benchmark page, not in this test.
    """
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2b")
    if not os.path.isdir(pack):
        pytest.skip("no 2B pack")
    monkeypatch.delenv("KINDI_INTEL_RESIDENT", raising=False)
    base = intel_step.run_step(pack, None, 1, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "1")
    resident = intel_step.run_step(pack, None, 1, device_name="Arc")
    assert base["ok"] and resident["ok"]
    assert resident.get("resident") is True
    assert resident.get("fused") is True
    assert [s["tok"] for s in base["steps"]] == [s["tok"] for s in resident["steps"]]
    assert [s["got_tok"] for s in base["steps"]] == [s["got_tok"] for s in resident["steps"]]


@pytest.mark.hardware
@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 2B pack")
def test_resident_fused_live_matches_split(monkeypatch):
    """The fused resident pairs must be token-identical to the split pair path, and
    must launch fewer kernels.  This is the A/B switch `KINDI_INTEL_FUSE=0`."""
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2b")
    if not os.path.isdir(pack):
        pytest.skip("no 2B pack")
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "1")
    monkeypatch.setenv("KINDI_INTEL_FUSE", "1")
    fused = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_FUSE", "0")
    split = intel_step.run_step(pack, None, 2, device_name="Arc")
    assert fused["ok"] and split["ok"]
    assert fused.get("fused") is True and split.get("fused") is False
    assert [s["tok"] for s in fused["steps"]] == [s["tok"] for s in split["steps"]]
    assert [s["got_tok"] for s in fused["steps"]] == [s["got_tok"] for s in split["steps"]]
    assert fused["enqueues_per_step"] < split["enqueues_per_step"]


@pytest.mark.parametrize("flag", ["KINDI_INTEL_GATES", "KINDI_INTEL_DELTA"])
def test_resident_refuses_a_host_gate_or_delta_fallback(monkeypatch, flag):
    """The resident loop always uses the device gates/delta, so a host A/B fallback is invalid."""
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "1")
    monkeypatch.setenv(flag, "0")
    with pytest.raises(ValueError, match="needs the device gates and delta rule"):
        intel_step.ArcStep("unused")


@pytest.mark.parametrize("value", ["0", "false", "off"])
def test_resident_refuses_explicit_host_attention(monkeypatch, value):
    """Resident decode has no host K/V; an explicit ATTN=0 must fail, not be ignored."""
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "1")
    monkeypatch.setenv("KINDI_INTEL_ATTN", value)
    with pytest.raises(ValueError, match="device attention path"):
        intel_step.ArcStep("unused")


@pytest.mark.hardware
@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 27B pack")
def test_resident_27b_live_matches_default(monkeypatch):
    """The 27B resident path must match the host path for two teacher-forced steps.

    `KINDI_INTEL_ARGMAX=0` keeps the logits row, so this pins the dlogit band the
    evidence page quotes, not only the token ids.  The fused path is the default
    resident mode; the two steps cover the second layer's pending residual add.
    """
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2.5-27b")
    if not os.path.isdir(pack):
        pytest.skip("no 27B pack")
    monkeypatch.setenv("KINDI_INTEL_ARGMAX", "0")
    monkeypatch.delenv("KINDI_INTEL_RESIDENT", raising=False)
    base = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "1")
    resident = intel_step.run_step(pack, None, 2, device_name="Arc")
    assert base["ok"] and resident["ok"]
    assert resident.get("fused") is True
    assert len(resident["steps"]) == 2
    assert [s["tok"] for s in base["steps"]] == [s["tok"] for s in resident["steps"]]
    assert [s["got_tok"] for s in base["steps"]] == [s["got_tok"] for s in resident["steps"]]
    assert all(s["max_abs_diff"] is not None and s["max_abs_diff"] < 1e-3
               for s in resident["steps"])


@pytest.mark.hardware
@pytest.mark.parametrize("name", ["bonsai-4b", "bonsai-9b"])
@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs an Intel GPU and the 4B/9B packs")
def test_resident_4b_9b_live_matches_split(monkeypatch, name):
    """The wider packs' fused/split rows are token-identical on hardware.

    The 9B path is the 4,096-wide Hadamard block, the largest local-memory shape;
    the tracked `results.json` rows record the same 64-token check.
    """
    pack = os.path.expanduser("~/.kindi/packs/" + name)
    if not os.path.isdir(pack):
        pytest.skip("no %s pack" % name)
    monkeypatch.setenv("KINDI_INTEL_RESIDENT", "1")
    monkeypatch.setenv("KINDI_INTEL_FUSE", "1")
    fused = intel_step.run_step(pack, None, 2, device_name="Arc")
    monkeypatch.setenv("KINDI_INTEL_FUSE", "0")
    split = intel_step.run_step(pack, None, 2, device_name="Arc")
    assert fused["ok"] and split["ok"]
    assert fused.get("fused") is True and split.get("fused") is False
    assert [s["tok"] for s in fused["steps"]] == [s["tok"] for s in split["steps"]]
    assert [s["got_tok"] for s in fused["steps"]] == [s["got_tok"] for s in split["steps"]]
    assert fused["enqueues_per_step"] < split["enqueues_per_step"]


@pytest.mark.parametrize(("value", "default", "want"), [
    ("", False, False),
    ("0", True, False),
    ("false", True, False),
    ("no", True, False),
    ("off", True, False),
    ("1", False, True),
    ("true", False, True),
    (None, False, False),
    (None, True, True),
])
def test_env_on_normalizes_boolean_switches(monkeypatch, value, default, want):
    if value is None:
        monkeypatch.delenv("KINDI_TEST_SWITCH", raising=False)
    else:
        monkeypatch.setenv("KINDI_TEST_SWITCH", value)
    assert intel_step._env_on("KINDI_TEST_SWITCH", default) is want


def test_fused_delta_falls_back_to_a_real_l2_pass(monkeypatch):
    """A failed `gdn_delta_l2` creation must not run plain `gdn_delta` on unnormalized q/k.

    The fused kernel normally owns the L2 normalization.  If the driver cannot create it, the
    old fallback launched the plain delta directly and silently dropped the L2 pass, changing
    the layer's arithmetic.  The fallback now launches `l2norm_heads` first and then the plain
    delta, so the dependency is preserved even without the fused kernel.
    """
    launched = []

    class _Dev(object):
        lib, queue = object(), 77
        delta, l2norm, delta_l2, gates_program = object(), object(), object(), object()
        enqueues = 0

        def cached_kernel(self, program, name, args):
            return None

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.cs, step.gb, step.gg, step.Mdev, step.outn = 10, 11, 12, 13, 14
    step.gate = {0: {"nw": 15}}
    step.NK, step.NV, step.HK = 2, 2, 128
    step._gdn_device = lambda il, p, CC, NV: ([1, 2], 3)

    monkeypatch.setattr(intel_step, "_set_arg", lambda *a: None)
    monkeypatch.setattr(intel_step, "_launch",
                        lambda lib, queue, kernel, total, local, report, key:
                        launched.append((key, kernel, total, local)))
    monkeypatch.setattr(intel_step, "_launch_2d_local",
                        lambda lib, queue, kernel, d0, d1, l0, l1, report, key:
                        launched.append((key, kernel, d0, d1, l0, l1)))

    bufs, rows = step._gdn_delta_launch(0, "blk.0.", 4, 2, 2, 128)
    assert bufs == [1, 2] and rows == 3
    assert [row[0] for row in launched] == ["clEnqueueL2Norm", "clEnqueueGdnDelta"]
    assert launched[0][1] is step.dev.l2norm and launched[1][1] is step.dev.delta
    assert step.dev.enqueues == 2


def test_fused_delta_is_one_launch_and_skips_the_l2_pass(monkeypatch):
    """The fused kernel owns the normalization, so the split L2 launch must be absent."""
    launched, built = [], []

    class _Dev(object):
        lib, queue = object(), 77
        delta, delta_l2, gates_program = object(), object(), object()
        enqueues = 0

        def cached_kernel(self, program, name, args):
            built.append(name)
            return self.delta_l2

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.cs, step.gb, step.gg, step.Mdev, step.outn = 10, 11, 12, 13, 14
    step.gate = {0: {"nw": 15}}
    step.NK, step.NV, step.HK = 2, 2, 128
    step._gdn_device = lambda il, p, CC, NV: ([1, 2], 3)
    monkeypatch.setattr(intel_step, "_set_arg", lambda *a: None)
    monkeypatch.setattr(intel_step, "_launch_2d_local",
                        lambda lib, queue, kernel, d0, d1, l0, l1, report, key:
                        launched.append((key, kernel, d0, d1, l0, l1)))

    step._gdn_delta_launch(0, "blk.0.", 4, 2, 2, 128)
    assert built == ["gdn_delta_l2"]
    assert launched == [("clEnqueueGdnDelta", step.dev.delta_l2, 2, 128, 1, 128)]
    assert step.dev.enqueues == 1


def test_step_env_snapshot_caches_parts_and_fold_lanes(monkeypatch):
    """The step snapshot fixes env values, clamps fold lanes, and resets after the step."""
    class _Dev(object):
        max_work_group = 512

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.HB = 4096
    monkeypatch.setenv("KINDI_INTEL_PARTS", "8")
    monkeypatch.setenv("KINDI_INTEL_FOLD_LANES", "2048")
    step._step_env = {"KINDI_INTEL_PARTS": "8", "KINDI_INTEL_FOLD_LANES": "2048"}
    step._step_parts = {}
    step._step_fold_lanes = None
    assert step._parts(4096, 5120) == 8
    assert step._fold_lanes() == 512
    monkeypatch.setenv("KINDI_INTEL_PARTS", "1")
    monkeypatch.setenv("KINDI_INTEL_FOLD_LANES", "1")
    assert step._parts(4096, 5120) == 8
    assert step._fold_lanes() == 512
    step._step_env = None
    step._step_parts = None
    step._step_fold_lanes = None
    assert step._parts(4096, 5120) == 1
    assert step._fold_lanes() == 1
    step._step_env = {"KINDI_INTEL_PARTS": "64", "KINDI_INTEL_FOLD_LANES": None}
    step._step_parts = {}
    assert step._parts(4096, 5120) == intel_step.GEMV_WG_PARTS


def test_resident_gdn_split_rows_launches_split_kernel_and_norm_mix(monkeypatch):
    """The fused resident GDN layer uses the row-split raw delta and norm mix kernels."""
    launched, built = [], []

    class _Dev(object):
        lib, queue = object(), 77
        gates_program = object()
        delta_l2, delta_l2_split, delta_l2_split_rows = object(), object(), object()
        gdn_mix_fold_norm = object()
        max_work_group = 1024
        enqueues = 0

        def cached_kernel(self, program, name, args):
            built.append(name)
            return object()

    def fake_launch(_lib, _queue, _kernel, total, local, _report, key):
        launched.append((key, total, local))

    def fake_2d(_lib, _queue, _kernel, dim0, dim1, loc0, loc1, _report, key):
        launched.append((key, dim0, dim1, loc0, loc1))

    monkeypatch.setattr(intel_step, "_launch", fake_launch)
    monkeypatch.setattr(intel_step, "_launch_2d_local", fake_2d)
    monkeypatch.setattr(intel_step, "_local_arg", lambda *a: None)
    monkeypatch.setattr(intel_step, "_set_arg", lambda *a: None)

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.use_fused = True
    step.NV, step.NK, step.HK, step.CC, step.HB = 16, 16, 128, 6144, 512
    step.outn, step.cs, step.gb, step.gg, step.Mdev = 1, 2, 3, 4, 5
    step._pending, step.ybuf = 0, 13
    step.gate = {0: {"nw": 6}}
    step.sign_buf = {2048: 7}
    step.xn, step.xp = 8, 9
    step._norm_fold_resident = lambda *a, **k: None
    step._gemv_queue = lambda *a, **k: None
    step._gdn_device = lambda *a, **k: ([10, 11], 12)

    step._gdn_resident(0)
    assert built == ["gdn_delta_l2_split_rows", "gdn_mix_fold_norm"]
    # 128 columns = 4 slices of 32 columns, 4 row chunks per column; the mix
    # fold has 4 Hadamard blocks of 256 lanes at HB=512.
    assert launched == [("clEnqueueGdnDelta", 2048, 4, 32, 4),
                        ("clEnqueueGdnMixFold", 1024, 256)]
    assert step.dev.enqueues == 2


def test_resident_gdn_split_falls_back_when_width_is_not_block_aligned(monkeypatch):
    """The fused norm mix needs whole Hadamard blocks; a misaligned pack keeps the old path."""
    class _Dev(object):
        lib, queue = object(), 77
        gates_program = object()
        delta_l2_split_rows = object()
        gdn_mix_fold_norm = object()
        enqueues = 0

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.use_fused = True
    step.NV, step.NK, step.HK, step.CC, step.HB = 15, 15, 128, 5760, 512
    step._pending, step.ybuf = 0, 13
    calls = []
    step._norm_fold_resident = lambda *a, **k: None
    step._gdn_delta_launch = lambda *a, **k: ([10, 11], 12)
    step._gdn_mix_fold_resident = lambda *a, **k: calls.append(a)
    step._gemv_queue = lambda *a, **k: None
    step._gdn_resident(0)
    assert len(calls) == 1 and calls[0][0] == 11


def test_attention_uses_the_short_context_work_group_and_falls_back(monkeypatch):
    """n <= ATTN_WG_MAX takes one work-group per head; longer n keeps the old kernel."""
    launched, built = [], []

    class _Dev(object):
        lib, queue = object(), 77
        gates_program = object()
        qkrope, qkrope_wg = object(), object()
        attndec, attndec_wg = object(), object()
        enqueues = 0

        def cached_kernel(self, program, name, args):
            built.append(name)
            return object()

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.Kdev, step.Vdev = 201, 202
    step.attn_layers, step.ctx = [3], 2048
    step.NKV, step.HD, step.NH = 2, 128, 4
    step.qnwk = {3: (101, 102)}
    step.qr, step.kro, step.cosall, step.sinall, step.res = 103, 104, 105, 106, 107
    monkeypatch.setattr(intel_step, "_set_arg", lambda *a: None)
    monkeypatch.setattr(intel_step, "_launch",
                        lambda lib, queue, kernel, total, local, report, key:
                        launched.append((key, total, local)))

    step._attn_device_resident(3, "blk.3.", 0, 4, 2, 128, 64, 2, (1, 2, 3))
    assert built == ["qk_norm_rope_wg", "attn_decode_wg"]
    assert launched == [("clEnqueueQkNormRope", (4 + 2) * 128, 128),
                        ("clEnqueueAttnDecode", 4 * 256, 256)]

    # The boundary is inclusive: the last covered position still takes the work-group kernel.
    # Both kernels are cached from the first call, so only the launch is observable.
    launched.clear(), built.clear()
    step._attn_device_resident(3, "blk.3.", intel_step.ATTN_WG_MAX - 1, 4, 2, 128, 64, 2,
                               (1, 2, 3))
    assert built == []
    assert launched == [("clEnqueueQkNormRope", (4 + 2) * 128, 128),
                        ("clEnqueueAttnDecode", 4 * 256, 256)]

    launched.clear(), built.clear()
    step._attn_device_resident(3, "blk.3.", intel_step.ATTN_WG_MAX, 4, 2, 128, 64, 2, (1, 2, 3))
    assert built == ["attn_decode"]
    assert launched == [("clEnqueueQkNormRope", (4 + 2) * 128, 128),
                        ("clEnqueueAttnDecode", 4, 1)]


def test_the_workgroup_attention_covers_an_8192_token_context():
    """8,192 keys must stay on the work-group kernel.  The one-work-item-per-head fallback
    measured 467 ms/token just after 2,048 keys against 14.5 ms before it on the A770, which
    is the prefill cliff; at 5,120 keys the 4,096 cap costs 1,126.18 s against 110.61 s on the
    8,192 cap, and the full 8,192-token case is 227.60 s.  The score and weight rows are
    2 x 4 bytes per key, so the 8K cap uses the whole 64 KiB Xe core local-memory budget."""
    assert intel_step.ATTN_WG_MAX >= 8192
    assert 2 * 4 * intel_step.ATTN_WG_MAX <= intel_step.LOCAL_MEM_BYTES
    assert intel_step.LOCAL_MEM_BYTES == 64 * 1024          # one Xe core, the kernel's budget
    assert (b"-DATTN_WG_MAX=%d" % intel_step.ATTN_WG_MAX) in intel_step._attn_build_options(256)


def test_the_attention_cap_follows_the_device_local_memory():
    """A smaller local-memory budget keeps a smaller cap instead of failing the eager build."""
    assert intel_step._attn_cap_for(64) == 8192
    assert intel_step._attn_cap_for(32) == 4096
    assert intel_step._attn_cap_for(16) == 2048
    assert intel_step._attn_cap_for(None) == intel_step.ATTN_WG_MAX


@pytest.mark.parametrize("limit,expected_local", [(1024, 4096), (768, 2048), (512, 2048), (256, 1024)])
def test_norm_fold_local_size_is_a_power_of_two_within_the_device_limit(limit, expected_local, monkeypatch):
    """A device limit that is not a power of two (e.g. 768) must round down, not launch 768 lanes."""
    locals_seen = []

    class _Dev(object):
        lib, queue = object(), 77
        norm_fold, norm_program = object(), None
        max_work_group = limit
        enqueues = 0

    def fake_launch(_lib, _queue, _kernel, total, local, _report, key):
        assert total == local

    def fake_local(_lib, _kernel, _index, nbytes):
        locals_seen.append(nbytes)

    monkeypatch.setattr(intel_step, "_launch", fake_launch)
    monkeypatch.setattr(intel_step, "_local_arg", fake_local)
    monkeypatch.setattr(intel_step, "_set_arg", lambda *a: None)

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.use_fused = True
    step.D, step.HB = 5120, 1024
    step.h, step.norm_buf, step.sign_buf = 1, {"w": 8}, {5120: 9}
    step.xn, step.xp = 3, 4
    step._norm_fold_resident("w", 100)
    assert locals_seen == [expected_local, expected_local, 5120 * 4, 4]


def test_norm_fold_rejects_a_device_below_the_reduction_lane_count(monkeypatch):
    class _Dev(object):
        lib, queue = object(), 77
        norm_fold, norm_program = object(), None
        max_work_group = 128
        enqueues = 0

    monkeypatch.setattr(intel_step, "_local_arg", lambda *a: None)
    monkeypatch.setattr(intel_step, "_set_arg", lambda *a: None)
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.use_fused = True
    step.D, step.HB = 5120, 1024
    step.h, step.norm_buf, step.sign_buf = 1, {"w": 8}, {5120: 9}
    step.xn, step.xp = 3, 4
    with pytest.raises(ValueError, match="work-group of at least"):
        step._norm_fold_resident("w", 100)


def test_groupn_and_multi_workgroup_argmax_sources_use_tie_safe_init():
    """The new Arc kernels are present and initialize from -inf, not a finite sentinel."""
    src = intel_step.GATES_SOURCE
    assert "__kernel void attn_split_groupN" in src
    assert "ARGMAX_MAX_WGS 64" in src
    part = src[src.index("__kernel void argmax_part"):src.index("__kernel void argmax_reduce")]
    reduce = src[src.index("__kernel void argmax_reduce"):src.index("__kernel void argmax_row")]
    assert "as_float(0xff800000u)" in part and "as_float(0xff800000u)" in reduce
    # ties keep the lower index in both kernels
    assert "v == gv && i < gi" in part and "v == gv && i < gi" in reduce


def test_fp16_gemv_scales_are_compiled_and_uploaded_raw():
    """The resident GEMV uses the fp16 scale path end to end."""
    assert "#ifdef KINDI_F16_SCALES" in intel_step.GEMV_SOURCE
    assert "typedef half scale_t;" in intel_step.GEMV_SOURCE
    assert "SCALE_AT(scales" in intel_step.GEMV_SOURCE
    assert "-DKINDI_F16_SCALES=1" in inspect.getsource(intel_step._Device._setup)
    alloc_src = inspect.getsource(intel_step.ArcStep._allocate)
    assert "dpm_view(self.dpm16, tensor).reshape(-1)" in alloc_src
    assert "dpm_view(self.dpm16, tensor).astype(np.float32)" not in alloc_src


def test_multi_workgroup_argmax_dispatches_and_falls_back(monkeypatch):
    """Up to 64 work-groups scan the logits row; missing kernels fall back to argmax_row."""
    launched, built = [], []

    class _Dev(object):
        lib, queue = object(), 77
        gates_program = object()
        argmax_part, argmax_reduce, argmax = object(), object(), object()
        enqueues = 0

        def cached_kernel(self, program, name, args):
            built.append(name)
            if name in getattr(self, "missing", ()):
                return None
            return object()

        def buffer(self, arr, flags, label):
            return 555

    monkeypatch.setattr(intel_step, "_launch",
                        lambda lib, queue, kernel, total, local, report, key:
                        launched.append((key, total, local)))
    monkeypatch.setattr(intel_step, "_read_back",
                        lambda lib, queue, buf, n, report, key:
                        np.array([7, 0], dtype=np.uint32).tobytes())

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.tokbuf = 42
    tok, logits = step._argmax_device(99, 248320)
    assert tok == 7 and logits is None
    assert built == ["argmax_part", "argmax_reduce"]
    assert launched == [("clEnqueueArgmax", 64 * 256, 256),
                       ("clEnqueueArgmaxReduce", 1, 1)]
    assert step.dev.enqueues == 3

    launched.clear(), built.clear()
    fallback = intel_step.ArcStep.__new__(intel_step.ArcStep)
    dev = _Dev()
    dev.missing = ("argmax_part", "argmax_reduce")
    fallback.dev = dev
    fallback.report = {"returncodes": {}}
    fallback.tokbuf = 43
    tok, _ = fallback._argmax_device(99, 4096)
    assert tok == 7
    assert built == ["argmax_part", "argmax_reduce", "argmax_row"]
    assert launched == [("clEnqueueArgmax", 256, 256)]
    assert dev.enqueues == 2


def test_split_attention_prefers_groupn_for_six_heads(monkeypatch):
    """The 6-head 27B group runs groupN by default, group by env off, and plain for 4 heads."""
    launched, built = [], []

    class _Dev(object):
        lib, queue = object(), 77
        gates_program = object()
        enqueues = 0

        def cached_kernel(self, program, name, args):
            built.append(name)
            return object()

    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    step.dev = _Dev()
    step.report = {"returncodes": {}}
    step.qr, step.res = 101, 102
    step._attn_split_buffers = lambda NH, K, HD: (10, 11, 12)
    monkeypatch.setattr(intel_step, "_set_arg", lambda *a: None)
    monkeypatch.setattr(intel_step, "_launch",
                        lambda lib, queue, kernel, total, local, report, key:
                        launched.append((key, total, local)))
    monkeypatch.delenv("KINDI_INTEL_ATTN_GROUPN", raising=False)

    assert step._attn_split_resident(0, 24, 4, 128, 6, 0, 20, 21, 22, 64, 4)
    assert built == ["attn_split_groupN", "attn_split_combine"]
    assert launched == [("clEnqueueAttnSplit", 4 * 4 * 256, 256),
                       ("clEnqueueAttnSplitCombine", 24 * 256, 256)]
    assert step.report["attn_split_modes"] == ["groupN"]

    launched.clear(), built.clear()
    monkeypatch.setenv("KINDI_INTEL_ATTN_GROUPN", "0")
    assert step._attn_split_resident(1, 24, 4, 128, 6, 0, 20, 21, 22, 64, 4)
    assert built == ["attn_split_group", "attn_split_combine"]
    assert launched == [("clEnqueueAttnSplit", 12 * 4 * 256, 256),
                       ("clEnqueueAttnSplitCombine", 24 * 256, 256)]
    assert step.report["attn_split_modes"] == ["groupN", "group"]

    launched.clear(), built.clear()
    monkeypatch.delenv("KINDI_INTEL_ATTN_GROUPN", raising=False)
    assert step._attn_split_resident(2, 8, 2, 128, 4, 0, 20, 21, 22, 64, 4)
    assert built == ["attn_split_group", "attn_split_combine"]
    assert launched == [("clEnqueueAttnSplit", 4 * 4 * 256, 256),
                       ("clEnqueueAttnSplitCombine", 8 * 256, 256)]
    assert step.report["attn_split_modes"] == ["groupN", "group"]


def test_gdn_split_env_knobs_use_defaults_and_cache_inside_a_step(monkeypatch):
    """GDN split/rows default to 4/4, accept the documented arms, and stay fixed per step."""
    monkeypatch.delenv("KINDI_INTEL_GDN_SPLIT", raising=False)
    monkeypatch.delenv("KINDI_INTEL_GDN_ROWS", raising=False)
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    assert step._gdn_slices() == 4 and step._gdn_rows() == 4
    monkeypatch.setenv("KINDI_INTEL_GDN_SPLIT", "2")
    monkeypatch.setenv("KINDI_INTEL_GDN_ROWS", "8")
    assert step._gdn_slices() == 2 and step._gdn_rows() == 8
    for raw in ("0", "1", "3", "x"):
        monkeypatch.setenv("KINDI_INTEL_GDN_SPLIT", raw)
        assert step._gdn_slices() == 0
    for raw in ("", "3", "x"):
        monkeypatch.setenv("KINDI_INTEL_GDN_ROWS", raw)
        assert step._gdn_rows() == 4
    step._step_env = {"KINDI_INTEL_GDN_SPLIT": "2", "KINDI_INTEL_GDN_ROWS": "1"}
    step._step_gdn_slices = None
    assert step._gdn_slices() == 2 and step._gdn_rows() == 1
    monkeypatch.setenv("KINDI_INTEL_GDN_SPLIT", "0")
    monkeypatch.setenv("KINDI_INTEL_GDN_ROWS", "8")
    assert step._gdn_slices() == 2 and step._gdn_rows() == 1
    step._step_env = None
    step._step_gdn_slices = None
    assert step._gdn_slices() == 0 and step._gdn_rows() == 8


def test_close_releases_host_pack_and_state_memory(tmp_path):
    """A retained ArcStep must drop its GB host mirrors when closed, even in a cycle."""
    step = intel_step.ArcStep.__new__(intel_step.ArcStep)
    calls = []
    step.finish = lambda: calls.append("finish")
    step.dev = SimpleNamespace(release=lambda: calls.append("release"))
    path = tmp_path / "bcodes.bin"
    path.write_bytes(b"0123")
    bcodes = np.memmap(path, dtype=np.uint8, mode="r")
    dpm = np.zeros(16, dtype=np.float16)
    state = np.zeros(4, dtype=np.float32)
    kv = np.zeros((2, 2), dtype=np.float16)
    refs = [weakref.ref(bcodes), weakref.ref(dpm), weakref.ref(state), weakref.ref(kv)]
    step.bcodes, step.dpm16 = bcodes, dpm
    step.M, step.Kc = {0: state}, {0: kv}
    step._conv_zeros, step._M_zeros = np.zeros(8, np.float32), np.zeros(8, np.float32)
    step._mtp_heads, step._attn_split_bufs = {"m": 1}, {"a": 2}
    step._step_env = {"KINDI_INTEL_PARTS": "20"}
    step.argmax_partial = object()
    del bcodes, dpm, state, kv
    step.close()
    assert calls == ["finish", "release"]
    assert all(getattr(step, name, None) is None
               for name in ("bcodes", "dpm16", "M", "Kc", "_conv_zeros", "_M_zeros",
                            "_mtp_heads", "_attn_split_bufs", "_step_env", "argmax_partial"))
    assert all(ref() is None for ref in refs)
    step.close()
    assert calls == ["finish", "release"]


def test_close_releases_host_memory_when_finish_or_release_raises(tmp_path):
    """Nested cleanup must drop the host arrays even when drain or device release fails."""
    for where in ("finish", "release"):
        step = intel_step.ArcStep.__new__(intel_step.ArcStep)
        calls = []

        def fail_finish(calls=calls, where=where):
            calls.append("finish")
            if where == "finish":
                raise RuntimeError("drain failed")

        def fail_release(calls=calls, where=where):
            calls.append("release")
            if where == "release":
                raise RuntimeError("release failed")

        step.finish, step.dev = fail_finish, SimpleNamespace(release=fail_release)
        host = np.zeros(4, dtype=np.float32)
        ref = weakref.ref(host)
        step.M, step._xn_cache = {0: host}, host
        step._mtp_heads = {"m": 1}
        del host
        with pytest.raises(RuntimeError, match="failed"):
            step.close()
        assert ref() is None
        assert not hasattr(step, "M") and not hasattr(step, "_xn_cache")
        assert not hasattr(step, "_mtp_heads")
        before = list(calls)
        step.close()
        assert calls == before
