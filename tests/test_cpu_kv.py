# SPDX-License-Identifier: AGPL-3.0-only
"""The CPU engine's q8_0 K/V cache: layout, sizes, refusals and token identity.

The synthetic pack has four layers, so layer 3 is a full-attention layer (`full_attention_interval`
4) and actually exercises `attn()`.  The real-pack identity test is opt-in with `KINDI_CPU_PACK`,
like `test_cpu_layers.py`; the benchmark page records the 27B run separately.
"""
import ctypes
import json
import os
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from test_cpu_batch_synth import HD, NHKV, VOCAB, _write_pack

from kindi import cache, cpu


@pytest.fixture(scope="module")
def attn_pack(tmp_path_factory):
    """A four-layer synthetic pack: one attention layer, one GDN layer pair, no download."""
    try:
        cc = cpu._find_cc()
    except SystemExit as exc:
        pytest.skip("no C compiler to build the CPU engine with: %s" % exc)
    if not cc:
        pytest.skip("neither gcc nor clang is installed")
    path = _write_pack(str(tmp_path_factory.mktemp("q8_pack")), layers=4)
    try:
        engine = cpu.Engine(path, ctx=8, threads=2, log=None, kv="q8_0")
    except SystemExit as exc:            # the engine builds its C library on first use
        pytest.skip("the CPU library cannot be built here: %s" % exc)
    engine.close()
    return path


def _engine(pack, kv):
    return cpu.Engine(pack, ctx=64, threads=2, log=None, kv=kv)


def test_kv_mode_aliases_and_refusals(monkeypatch):
    monkeypatch.delenv("KINDI_KV", raising=False)
    assert cpu._kv_mode(None) == "f16"
    assert cpu._kv_mode("") == "f16"
    assert cpu._kv_mode("fp16") == "f16"
    assert cpu._kv_mode("q8") == "q8_0"
    assert cpu._kv_mode("q8_0") == "q8_0"
    with pytest.raises(SystemExit, match="k8v4"):
        cpu._kv_mode("k8v4")
    with pytest.raises(SystemExit, match="f16 or q8_0"):
        cpu._kv_mode("fp8")
    monkeypatch.setenv("KINDI_KV", "q8_0")
    assert cpu._kv_mode(None) == "q8_0"


def test_q8_kv_allocates_int8_rows_with_scales(attn_pack):
    e = _engine(attn_pack, "q8_0")
    f = _engine(attn_pack, "f16")
    try:
        row = HD + 2 * (HD // 32)
        assert e.kv == "q8_0" and e.m.kv_q8 == 1
        assert len(e.Kc) == 1                      # only layer 3 is attention
        assert e.Kc[0].dtype == np.uint8 and e.Kc[0].shape == (64, NHKV, row)
        assert f.Kc[0].dtype == np.uint16 and f.Kc[0].shape == (64, NHKV, HD)
        assert sum(int(a.nbytes) for a in e.Kc + e.Vc) == 2 * 64 * NHKV * row
        assert sum(int(a.nbytes) for a in f.Kc + f.Vc) == 2 * 64 * NHKV * HD * 2
    finally:
        e.close()
        f.close()


def test_q8_kv_decodes_and_matches_f16_tokens(attn_pack):
    f = _engine(attn_pack, "f16")
    e = _engine(attn_pack, "q8_0")
    try:
        ids = [1, 2, 3, 4, 5]
        want = f.generate(ids, 6)
        got = e.generate(ids, 6)
        assert got == want
        assert all(0 <= t < VOCAB for t in got)
        e.reset()
        for pos, tok in enumerate(ids):
            e.feed(tok, pos)
        tok = e.step(6, len(ids))
        assert 0 <= tok < VOCAB
        assert np.isfinite(e.logits[:VOCAB]).all()
    finally:
        e.close()
        f.close()


def test_q8_kv_batched_step_matches_single_token_decode(attn_pack):
    """The T-row q8 path must give the same tokens as feeding each row through attn()."""
    e = _engine(attn_pack, "q8_0")
    try:
        ids = [1, 2, 3, 4, 5]
        e.reset()
        got = e.step_batch(ids, 0)
        batch_logits = [e.batch_logits(i)[:VOCAB].copy() for i in range(len(ids))]
        e.reset()
        want, want_logits = [], []
        for i, t in enumerate(ids):
            want.append(e.step(t, i))
            want_logits.append(e.logits[:VOCAB].copy())
        assert got == want
        for i in range(len(ids)):
            np.testing.assert_array_equal(batch_logits[i], want_logits[i])
        buf = (ctypes.c_int * 3)(1, 2, 3)
        out = (ctypes.c_int * 3)()
        assert e.lib.kc_step_batch(ctypes.byref(e.m), buf, 3, 0, out) == 3
    finally:
        e.close()


def test_q8_batch_c_api_refuses_a_head_dim_not_multiple_of_32(attn_pack):
    """The exported batch entry point must keep the single-token q8 shape guard."""
    e = _engine(attn_pack, "f16")
    try:
        e.m.kv_q8 = 1
        e.m.HD = 48
        buf = (ctypes.c_int * 3)(1, 2, 3)
        out = (ctypes.c_int * 3)()
        assert e.lib.kc_step_batch(ctypes.byref(e.m), buf, 3, 0, out) == -1
    finally:
        e.close()


def test_q8_kv_needs_a_head_dim_multiple_of_32(attn_pack, tmp_path):
    bad = str(tmp_path / "bad_pack")
    shutil.copytree(attn_pack, bad)
    manifest = os.path.join(bad, "kindi_pack.json")
    with open(manifest, encoding="utf-8") as f:
        doc = json.load(f)
    doc["dimensions"]["head_dim"] = 48
    with open(manifest, "w", encoding="utf-8") as f:
        json.dump(doc, f)
    with pytest.raises(SystemExit, match="multiple of 32"):
        cpu.Engine(bad, ctx=8, threads=2, log=None, kv="q8_0")


def test_turns_round_trip_a_q8_cache(tmp_path):
    """The saved-turn path slices uint8 q8 rows by byte count, not by f16 element count."""
    row = HD + 2 * (HD // 32)
    shape = (64, NHKV, row)
    k = np.arange(64 * NHKV * row, dtype=np.uint8).reshape(shape)
    v = (255 - k).astype(np.uint8)
    eng = SimpleNamespace(ctx=64, kv="q8_0", Kc=[k.copy()], Vc=[v.copy()],
                          M=[np.zeros(4, np.float32)], conv=[np.zeros(4, np.float32)])
    turns = cache.Turns(eng, str(tmp_path / "turns"), keep=4, disk_mb=8, log=lambda *a, **k: None)
    assert turns.capture([1, 2, 3]) is True
    assert turns.wait(5.0) is True
    key = next(iter(turns.entries))
    eng.Kc[0].fill(9)
    eng.Vc[0].fill(9)
    p, _, _ = turns.load(key)
    assert p == 3
    assert np.array_equal(eng.Kc[0][:3], k[:3]) and np.array_equal(eng.Vc[0][:3], v[:3])


def _decode_q8(row):
    """A `(heads, HD)` f32 matrix from a q8_0 row: `[HD int8][HD/32 fp16 scales]`."""
    nb = HD // 32
    vals = np.ascontiguousarray(row[:, :HD]).view(np.int8).astype(np.float32)
    scales = np.ascontiguousarray(row[:, HD:]).view(np.uint16).view(np.float16).astype(np.float32)
    out = vals.copy()
    for b in range(nb):
        out[:, b * 32:(b + 1) * 32] *= scales[:, b:b + 1]
    return out


def test_q8_row_layout_decodes_to_the_f16_row(attn_pack):
    """The scales are at the tail of each row and decode to the f16 K/V within q8 error."""
    f = _engine(attn_pack, "f16")
    e = _engine(attn_pack, "q8_0")
    try:
        f.reset()
        e.reset()
        f.feed(1, 0)
        e.feed(1, 0)
        for name, ref, row in (("K", f.Kc[0][0], e.Kc[0][0]), ("V", f.Vc[0][0], e.Vc[0][0])):
            want = np.ascontiguousarray(ref).view(np.float16).astype(np.float32)
            got = _decode_q8(row)
            assert got.shape == want.shape
            err = np.max(np.abs(got - want))
            assert err <= 0.01 * np.max(np.abs(want)) + 1e-6, (name, err)
            assert np.any(row[:, HD:]), "the q8 scales must be stored at the row tail"
    finally:
        e.close()
        f.close()


def test_openings_round_trip_a_q8_cache(tmp_path):
    """The prompt-opening path, which a q8 CPU server uses, restores the uint8 rows too."""
    row = HD + 2 * (HD // 32)
    shape = (64, NHKV, row)
    k = np.arange(64 * NHKV * row, dtype=np.uint8).reshape(shape)
    v = (255 - k).astype(np.uint8)
    eng = SimpleNamespace(ctx=64, kv="q8_0", Kc=[k.copy()], Vc=[v.copy()],
                          M=[np.zeros(4, np.float32)], conv=[np.zeros(4, np.float32)])
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a, **k: None)
    tokens = [1, 2, 3]
    openings.save(tokens, [np.full(4, 7, np.float32)], [np.full(4, 8, np.float32)])
    eng.Kc[0].fill(9)
    eng.Vc[0].fill(9)
    p, ms, cs = openings.load(openings.key_of(tokens))
    assert p == 3 and float(ms[0][0]) == 7.0 and float(cs[0][0]) == 8.0
    assert np.array_equal(eng.Kc[0][:p], k[:p]) and np.array_equal(eng.Vc[0][:p], v[:p])


def test_q8_layer_entry_points_match_plain_decode(attn_pack):
    """`feed_layers`/`step_layers` use attn() too, so q8 must match the single-region step."""
    e = _engine(attn_pack, "q8_0")
    try:
        ids = [1, 2, 3, 4, 5]
        e.reset()
        plain = [e.step(t, i) for i, t in enumerate(ids)]
        e.reset()
        layered = [e.step_layers(t, i) for i, t in enumerate(ids)]
        assert layered == plain
    finally:
        e.close()


def test_kv_env_selects_q8(attn_pack, monkeypatch):
    monkeypatch.setenv("KINDI_KV", "q8_0")
    e = _engine(attn_pack, None)
    try:
        assert e.kv == "q8_0" and e.Kc[0].dtype == np.uint8
    finally:
        e.close()


@pytest.mark.needs_pack
@pytest.mark.skipif(not os.environ.get("KINDI_CPU_PACK"),
                    reason="set KINDI_CPU_PACK to a small Bonsai pack for the real identity check")
def test_q8_kv_matches_f16_on_a_real_pack():
    """A real 2B/4B/9B pack, not the seeded synthetic one: same greedy tokens for a prompt."""
    pack = os.environ["KINDI_CPU_PACK"]
    if os.path.getsize(os.path.join(pack, "bcodes.bin")) > 2 ** 31:
        pytest.skip("the real-pack test is for a small pack; the 27B run is the benchmark")
    from kindi import tokenizer
    f = cpu.Engine(pack, ctx=128, threads=4, log=None, kv="f16")
    e = cpu.Engine(pack, ctx=128, threads=4, log=None, kv="q8_0")
    try:
        tok = tokenizer.Tok(f.vocab, os.path.join(pack, "merges.txt"))
        ids = tok.encode("The capital of France is")
        assert e.generate(ids, 6) == f.generate(ids, 6)
    finally:
        e.close()
        f.close()
