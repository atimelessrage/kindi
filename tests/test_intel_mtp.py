# SPDX-License-Identifier: AGPL-3.0-only
"""The Arc MTP head (blk.64): extraction and the head forward, without a GPU.

The forward math is inherited from ``mtp_cpu.Head``, so these tests pin the wiring that a
subclass can still get wrong: the sidecar layout, the dequant, the embedding source, the
output projection plumbing and the draft chaining.  The live gate (needs the Arc, the 27B
packs and the ``-mtp`` GGUF) runs one real row on both heads and demands token identity.
"""
import json
import os

import numpy as np
import pytest

from kindi import intel_mtp, mtp_cpu

DIMS = {"D": 32, "NFF": 64, "NH": 4, "NHKV": 1, "HD": 8, "RD": 8,
        "base": 10000.0, "block": 64}
# (rows, cols) per MATS key at the synthetic dims (cols is a multiple of 32, Q4_0's group)
SHAPES = {"fc": (32, 64), "q": (64, 32), "k": (8, 32), "v": (8, 32),
          "o": (32, 32), "gate": (64, 32), "up": (64, 32), "down": (32, 64)}


def _q4_raw(rows, cols, seed):
    rng = np.random.RandomState(seed)
    nb = cols // 32
    d = rng.uniform(0.005, 0.02, size=(rows, nb)).astype(np.float16)
    qs = rng.randint(0, 256, size=(rows, nb, 16)).astype(np.uint8)
    raw = np.empty((rows, nb, 18), dtype=np.uint8)
    raw[:, :, 0:2] = np.frombuffer(d.tobytes(), dtype=np.uint8).reshape(rows, nb, 2)
    raw[:, :, 2:] = qs
    return raw


def _synthetic_sidecar(path, seed=11):
    rng = np.random.RandomState(seed)
    out = {}
    for i, (key, (rows, cols)) in enumerate(SHAPES.items()):
        out["q4_" + key] = _q4_raw(rows, cols, seed + i)
    for _i, (_key, _sfx) in enumerate(mtp_cpu.NORMS):
        wide = 8 if _key in ("q_norm", "k_norm") else 32
        out["n_" + _key] = (0.5 + rng.rand(wide)).astype(np.float32)
    out["out_norm_w"] = (0.5 + rng.rand(32)).astype(np.float32)
    out["dims_json"] = np.array(json.dumps(DIMS))
    out["meta_json"] = np.array(json.dumps({"source": "synthetic", "block": 64}))
    np.savez(path, **out)
    return out


class _StubEng(object):
    """The output projection both heads share here: the folded vector's first rows."""
    head_name, ylog_n, head_off = "output.weight", 4, 0

    def gemv_rows(self, name, rows, x):
        assert name == "output.weight"
        v = np.asarray(x, dtype=np.float32).reshape(-1)
        return v[:int(rows[1])].copy()


def _cpu_head(raw, norms, eng, embed, signs=None, hb=8):
    m = object.__new__(mtp_cpu.Head)
    m.dims = dict(DIMS)
    m.w = {key: (raw["q4_" + key], SHAPES[key][0], SHAPES[key][1]) for key in SHAPES}
    m.n = dict(norms)
    m.out_w = norms["out_norm_w"]
    m.eng = eng
    m._embed = embed
    m.order, m.hidden, m.emb_mode = "eh", "raw", "raw"
    m.rope_off, m.seed_enabled, m.seed_last, m.last_u = 0, False, False, None
    m.signs = signs
    m.hb = hb
    m.W = 8
    m.K = np.zeros((8, DIMS["NHKV"], DIMS["HD"]), np.float32)
    m.V = np.zeros((8, DIMS["NHKV"], DIMS["HD"]), np.float32)
    m.kp = np.full(8, -(1 << 30), np.int64)
    m.stats = {"rows": 0, "drafts": 0}
    m.reset()
    return m


def test_sidecar_row_matches_cpu_head_row_on_synthetic_dims(tmp_path):
    """Same weights, same stub projector, same inputs: token and output vector identical."""
    sidecar = str(tmp_path / "mtp_blk64.npz")
    saved = _synthetic_sidecar(sidecar)
    rng = np.random.RandomState(21)
    signs = np.where(rng.rand(DIMS["D"]) < 0.5, -1.0, 1.0).astype(np.float32)
    emb = (rng.randn(DIMS["D"]) * 0.2).astype(np.float32)
    hin = (rng.randn(DIMS["D"]) * 0.2).astype(np.float32)
    eng = _StubEng()
    norms = {key: saved["n_" + key] for key, _s in mtp_cpu.NORMS}
    norms["out_norm_w"] = saved["out_norm_w"]
    intel = intel_mtp.Head(sidecar, eng, lambda t: emb, signs, 8, k=3)
    cpu_head = _cpu_head(saved, norms, eng, lambda t: emb, signs=signs, hb=8)
    itok, iout = intel.row(emb, hin, 0)
    mtok, mout = cpu_head.row(emb, hin, 0)
    assert itok == mtok
    # the C q4_gemv and numpy W@x sum in a different order: same band the tree
    # already pins (test_q4_gemv_matches_the_dequantised_matrix, atol=1e-5)
    np.testing.assert_allclose(iout, mout, rtol=1e-6, atol=1e-5)
    # chained rows (the draft path) stay identical too
    idrafts = intel.draft([5, 6], hin, k=3)
    mdrafts = cpu_head.draft([5, 6], hin, k=3)
    assert idrafts == mdrafts
    assert intel.stats["rows"] == cpu_head.stats["rows"]


def test_extract_refuses_a_file_without_the_head(tmp_path):
    with pytest.raises((ValueError, OSError, SystemExit)):
        intel_mtp.extract_blk64(str(tmp_path / "nope.gguf"), str(tmp_path / "out.npz"),
                                log=lambda *a: None)


def _gguf():
    p = os.path.expanduser("~/.kindi/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")
    return p if os.path.isfile(p) else None


def test_extract_blk64_names_shapes_and_norms():
    """The sidecar holds exactly the manifest's 15 tensors at the documented shapes."""
    gguf = _gguf()
    if gguf is None:
        pytest.skip("no -mtp GGUF on this host")
    import tempfile
    from kindi.gguf import GGUF
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "mtp_blk64.npz")
        intel_mtp.extract_blk64(gguf, out, log=lambda *a: None)
        with np.load(out) as z:
            man = json.load(open(os.path.expanduser("~/.kindi/packs/bonsai-2.5-27b-mtp/kindi_pack.json"),
                                 encoding="utf-8"))
            assert sorted(man["mtp_head"]["tensors"]) == sorted(
                ["blk.64." + s for _k, s in mtp_cpu.MATS] + ["blk.64." + s for _k, s in mtp_cpu.NORMS])
            # documented shapes (docs/MTP.md): q 5120x12288, k/v 5120x1024, o 6144x5120,
            # gate/up 5120x17408, down 17408x5120, eh 10240x5120, norms as listed
            want_rc = {"fc": (5120, 10240), "q": (12288, 5120), "k": (1024, 5120), "v": (1024, 5120),
                       "o": (5120, 6144), "gate": (17408, 5120), "up": (17408, 5120),
                       "down": (5120, 17408)}
            for key, (rows, cols) in want_rc.items():
                raw = z["q4_" + key]
                assert raw.shape == (rows, cols // 32, 18), key
                assert raw.dtype == np.uint8
            norms = {key: np.asarray(z["n_" + key], dtype=np.float32) for key, _s in mtp_cpu.NORMS}
        g = GGUF(gguf)
        by = {t[0]: t for t in g.tensors}
        for key, sfx in mtp_cpu.NORMS:
            assert np.array_equal(norms[key], _gguf_f32(g, gguf, by["blk.64." + sfx])), key


def _gguf_f32(g, gguf_path, rec):
    ne, off = rec[1], rec[3]
    with open(gguf_path, "rb") as f:
        f.seek(int(g.data_start) + int(off))
        return np.frombuffer(f.read(4 * int(ne[0])), dtype=np.float32).copy()


@pytest.mark.skipif(os.environ.get("KINDI_INTEL_LIVE") != "1",
                    reason="needs the Arc, the 27B -mtp pack and its GGUF")
def test_head_row_is_token_identical_on_real_weights():
    """One real row on both heads: embedding, output vector and draft token identical.

    The trunk residual comes from the Arc itself (``ArcStep.step(head=False)`` on the
    -mtp pack); the CPU head projects through the host ternary reference while the Arc
    head projects through the device fold + head GEMV, so a shared token checks the
    whole chain including the two embedding decoders and the two projections.
    """
    from kindi import intel_step, intel_ternary
    gguf = _gguf()
    pack = os.path.expanduser("~/.kindi/packs/bonsai-2.5-27b-mtp")
    if gguf is None or not os.path.isdir(pack):
        pytest.skip("no -mtp GGUF/pack on this host")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        sidecar = os.path.join(tmp, "mtp_blk64.npz")
        intel_mtp.extract_blk64(gguf, sidecar, log=lambda *a: None)
        runner = intel_step.ArcStep(pack, device_name="Arc")
        try:
            t0, t1 = 220, 16
            h = runner.step(t0, 0, head=False)
            iemb = runner._mtp_embed(t1)
            from kindi import intel_layer
            idx = json.load(open(os.path.join(pack, "index.json"), encoding="utf-8"))
            bc = runner.bc["token_embd.weight"]
            assert np.array_equal(iemb, intel_layer._row(runner.bcodes, runner.dpm16, bc, t1))

            class Eng(object):
                head_name, ylog_n, head_off = runner.head, runner.vocab, 0

                def gemv_rows(self, name, rows, x):
                    lo, hi = int(rows[0]), int(rows[1])
                    e = runner.bc[name]
                    r, c = int(e["rows"]), int(e["ne0"])
                    codes = np.asarray(
                        runner.bcodes[int(e["bc_off"]):int(e["bc_off"]) + r * c // 4],
                        dtype=np.uint8)
                    begin = int(e["dpm_off"]) // 2
                    dpm = np.asarray(
                        runner.dpm16[begin:begin + r * (c // 128)]).reshape(c // 128, r)
                    return intel_ternary.reference(
                        codes, dpm, np.ascontiguousarray(x, dtype=np.float32),
                        r, c)[lo:hi].copy()

            eng = Eng()
            ihead = intel_mtp.Head(sidecar, runner._mtp_eng(), runner._mtp_embed,
                                   runner.signs[runner.D], runner.HB, k=1)
            # the CPU head's embedding must be the same raw row the Arc side decodes
            mhead = mtp_cpu.Head(gguf, _MtpEngShim(eng, pack), k=1)
            memb = mhead._embed(t1)
            np.testing.assert_allclose(iemb, memb, rtol=1e-6, atol=1e-6)
            itok, iout = ihead.row(iemb, h, 0)
            mtok, mout = mhead.row(memb, h, 0)
            np.testing.assert_allclose(iout, mout, rtol=1e-5, atol=1e-4)
            assert itok == mtok
            assert np.isfinite(iout).all()
        finally:
            runner.finish()


class _MtpEngShim(object):
    """mtp_cpu.Head only needs pack/HB/signs at init plus the projector at row time."""

    def __init__(self, eng, pack):
        self._eng, self.pack, self.HB = eng, pack, 1024
        self.head_name, self.ylog_n, self.head_off = eng.head_name, eng.ylog_n, eng.head_off

    def gemv_rows(self, name, rows, x):
        return self._eng.gemv_rows(name, rows, x)
