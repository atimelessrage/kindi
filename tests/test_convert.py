# SPDX-License-Identifier: AGPL-3.0-only
"""Conformance for the PQ2_0 and Q2_0 import in `kindi/convert.py`.

PQ2_0 (ggml type 142) and Q2_0 (type 42) hold the same ternary weights as PTQ1_0, in a coarser
layout: a 2-bit slot per weight with one fp16 scale per group (128 weights for PQ2_0, 64 for Q2_0).
The slot code is the trit index itself (0 = -d, 1 = 0, 2 = +d, as in llama.cpp's
`quantize_row_q2_0_ref` / `quantize_row_pq2_0_ref`, which write `round(w/d) + 1`). The converter
re-codes the file into the pack's 4-trits-per-byte form, so the decoded trits and the scale bits
must be exactly those of the file.

The tests build blocks the way llama.cpp writes them (fp16 scale first, element j in byte j//4 at
bits 2*(j%4)) and check the decoder against that, plus the two refusal rules: a non-ternary code 3,
and a Q2_0 128-group whose two 64-weight halves disagree on the scale (the pack stores one scale per
128 weights).

No GPU or model file is needed. The real-file conformance - a converted pack bit-identical to the
PTQ1_0 one - is `bench-logs/convert_pq2_q2.py`.
"""
import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

import kindi.convert as convert_mod
from kindi.convert import PQ2_0, PTQ1_0, Q2_0, mtp_head_block, phase_bytes, q2_groups, trits_from_raw, trits_from_slots


def encode_slots(trits, group, d=None):
    """llama.cpp's Q2_0 / PQ2_0 block: one fp16 scale, then element j in byte j//4 at bits 2*(j%4)."""
    trits = np.asarray(trits, dtype=np.uint8)
    nb = trits.size // group
    qs = np.zeros((nb, group // 4), dtype=np.uint8)
    for j in range(group):
        qs[:, j // 4] |= (trits.reshape(nb, group)[:, j] << (2 * (j % 4))).astype(np.uint8)
    if d is None:
        d = np.arange(1, nb + 1, dtype=np.uint16) * 0x0400       # distinct fp16 bit patterns
    return np.concatenate([np.asarray(d, dtype=np.uint16).view(np.uint8).reshape(nb, 2), qs], axis=1)


def test_the_type_ids_are_the_published_ones():
    # the ids are written into the files; a renumbering would silently read the wrong layout
    assert (PTQ1_0, PQ2_0, Q2_0) == (143, 142, 42)


@pytest.mark.parametrize("group", [128, 64])
def test_the_slot_decoder_recovers_every_trit(group):
    rng = np.random.RandomState(11)
    trits = rng.randint(0, 3, size=(7 * group,)).astype(np.uint8)
    raw = encode_slots(trits, group)
    assert raw.shape == (7, 2 + group // 4)                  # 34 B per 128, 18 B per 64
    assert np.array_equal(trits_from_slots(raw, group), trits.reshape(7, group))


def test_the_ptq_decoder_matches_a_scalar_lane_for_every_byte():
    """The table is an optimization, not a second format definition: every byte value appears in
    every 16/8/2-byte lane, in a distinct position, so a lane-order swap cannot pass unnoticed."""
    raw = np.zeros((256, 28), dtype=np.uint8)
    raw[:, :26] = ((np.arange(26, dtype=np.int32)[None, :]
                    + np.arange(256, dtype=np.int32)[:, None]) % 256).astype(np.uint8)
    got = trits_from_raw(raw)

    def lane(b, n):
        return ((int(b) * (3 ** n)) & 0xFF) * 3 >> 8

    want = np.empty((256, 128), dtype=np.uint8)
    for b in range(256):
        for n in range(5):
            for j in range(16):
                want[b, n * 16 + j] = lane(raw[b, j], n)
            for j in range(8):
                want[b, 80 + n * 8 + j] = lane(raw[b, 16 + j], n)
        for n in range(4):
            for j in range(2):
                want[b, 120 + n * 2 + j] = lane(raw[b, 24 + j], n)
    assert np.array_equal(got, want)
    assert np.array_equal(trits_from_raw(raw.astype(np.uint16)), got)   # wider integer view


def test_the_slot_decoder_matches_a_scalar_lane_for_every_ternary_byte():
    """All 3**4 code bytes, in every slot position, decode in byte order (j = byte//...)."""
    combos = np.array([[(v // 3 ** k) % 3 for k in range(4)] for v in range(81)], dtype=np.uint8)
    raw = np.zeros((81, 34), dtype=np.uint8)
    raw[:, 2:] = (combos[:, 0] | combos[:, 1] << 2 | combos[:, 2] << 4 | combos[:, 3] << 6)[:, None]
    got = trits_from_slots(raw, 128)
    for v in range(81):
        for j in range(32):
            assert got[v, 4 * j:4 * j + 4].tolist() == combos[v].tolist()
    assert np.array_equal(trits_from_slots(raw.astype(np.uint16), 128), got)


def _pack_siblings(path):
    return sorted(p.name for p in path.iterdir() if not p.name.endswith(".kindi-lock"))


def test_an_atomic_convert_keeps_the_old_pack_when_building_fails(tmp_path, monkeypatch):
    out = tmp_path / "pack"
    out.mkdir()
    (out / "kindi_pack.json").write_text("old", encoding="utf-8")

    def fail(gguf, out_dir, log=print):
        os.makedirs(out_dir)
        with open(os.path.join(out_dir, "bcodes.bin"), "w", encoding="utf-8") as f:
            f.write("partial")
        raise RuntimeError("conversion died")

    monkeypatch.setattr(convert_mod, "convert", fail)
    with pytest.raises(RuntimeError, match="conversion died"):
        convert_mod.convert_atomic("model.gguf", str(out))
    assert (out / "kindi_pack.json").read_text(encoding="utf-8") == "old"
    assert _pack_siblings(tmp_path) == ["pack"]


def test_a_failed_swap_restores_the_old_pack(tmp_path, monkeypatch):
    out = tmp_path / "pack"
    out.mkdir()
    (out / "kindi_pack.json").write_text("old", encoding="utf-8")

    def fake(gguf, out_dir, log=print):
        os.makedirs(out_dir)
        with open(os.path.join(out_dir, "kindi_pack.json"), "w", encoding="utf-8") as f:
            f.write("new")
        return {"ok": True}

    real_replace = os.replace

    def fail_swap(src, dst):
        if dst == str(out) and ".tmp-" in os.path.basename(src):
            raise OSError("swap failed")
        return real_replace(src, dst)

    monkeypatch.setattr(convert_mod, "convert", fake)
    monkeypatch.setattr(convert_mod.os, "replace", fail_swap)
    with pytest.raises(OSError, match="swap failed"):
        convert_mod.convert_atomic("model.gguf", str(out))
    assert (out / "kindi_pack.json").read_text(encoding="utf-8") == "old"
    assert _pack_siblings(tmp_path) == ["pack"]


def test_a_crash_between_pack_swaps_is_recovered(tmp_path, monkeypatch):
    out = tmp_path / "pack"
    old = tmp_path / "pack.kindi-old"
    marker = tmp_path / "pack.kindi-swap"
    old.mkdir()
    (old / "kindi_pack.json").write_text("old", encoding="utf-8")
    marker.write_text(str(old), encoding="ascii")
    stale = tmp_path / "pack.tmp-dead"
    stale.mkdir()

    def fake(gguf, out_dir, log=print):
        assert (out / "kindi_pack.json").read_text(encoding="utf-8") == "old"
        os.makedirs(out_dir)
        with open(os.path.join(out_dir, "kindi_pack.json"), "w", encoding="utf-8") as f:
            f.write("new")
        return {"ok": True}

    monkeypatch.setattr(convert_mod, "convert", fake)
    assert convert_mod.convert_atomic("model.gguf", str(out)) == {"ok": True}
    assert (out / "kindi_pack.json").read_text(encoding="utf-8") == "new"
    assert _pack_siblings(tmp_path) == ["pack"]


def test_an_atomic_convert_handles_a_non_ascii_output_path(tmp_path, monkeypatch):
    out = tmp_path / "päck" / "pack"

    def fake(gguf, out_dir, log=print):
        os.makedirs(out_dir)
        with open(os.path.join(out_dir, "kindi_pack.json"), "w", encoding="utf-8") as f:
            f.write("ok")
        return {"ok": True}

    monkeypatch.setattr(convert_mod, "convert", fake)
    assert convert_mod.convert_atomic("model.gguf", str(out)) == {"ok": True}
    assert (out / "kindi_pack.json").read_text(encoding="utf-8") == "ok"


def test_recovery_keeps_its_marker_when_backup_cleanup_fails(tmp_path, monkeypatch):
    out = tmp_path / "pack"
    out.mkdir()
    (out / "kindi_pack.json").write_text("new", encoding="utf-8")
    old = tmp_path / "pack.kindi-old"
    old.mkdir()
    (old / "kindi_pack.json").write_text("old", encoding="utf-8")
    marker = tmp_path / "pack.kindi-swap"
    marker.write_text("swap\n", encoding="ascii")

    real_remove = convert_mod._remove_path

    def keep_old(path):
        if os.path.abspath(path) != os.path.abspath(str(old)):
            real_remove(path)

    monkeypatch.setattr(convert_mod, "_remove_path", keep_old)
    with pytest.raises(SystemExit, match="could not remove"):
        convert_mod._recover_pack(str(out))
    assert old.is_dir() and marker.is_file()

    monkeypatch.setattr(convert_mod, "_remove_path", real_remove)
    convert_mod._recover_pack(str(out))
    assert not old.exists() and not marker.exists()
    assert (out / "kindi_pack.json").read_text(encoding="utf-8") == "new"


def test_two_conversions_to_one_output_serialize(tmp_path):
    out = tmp_path / "pack"
    script = "\n".join([
        "import os, sys, time",
        "sys.path.insert(0, sys.argv[1])",
        "import kindi.convert as cv",
        "out, parent = sys.argv[2], sys.argv[3]",
        "def fake(gguf, out_dir, log=print):",
        "    with open(os.path.join(parent, 'start-%d' % os.getpid()), 'w') as f:",
        "        f.write('x')",
        "    os.makedirs(out_dir)",
        "    time.sleep(0.6)",
        "    with open(os.path.join(out_dir, 'kindi_pack.json'), 'w') as f:",
        "        f.write('ok')",
        "    return {}",
        "cv.convert = fake",
        "cv.convert_atomic('x', out)",
    ])
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    procs = [subprocess.Popen([sys.executable, "-c", script, root, str(out), str(tmp_path)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for _ in range(2)]
    for proc in procs:
        _, err = proc.communicate(timeout=20)
        assert proc.returncode == 0, err
    starts = sorted(p.stat().st_mtime for p in tmp_path.glob("start-*"))
    assert len(starts) == 2
    assert starts[1] - starts[0] >= 0.4          # the second build waited for the first
    assert (out / "kindi_pack.json").read_text(encoding="utf-8") == "ok"
    assert not any(p.name.startswith("pack.tmp-") or p.name.startswith("pack.kindi-old")
                   for p in tmp_path.iterdir())


def test_an_atomic_convert_swaps_a_complete_pack_in(tmp_path, monkeypatch):
    out = tmp_path / "pack"
    out.mkdir()
    (out / "kindi_pack.json").write_text("old", encoding="utf-8")

    def fake(gguf, out_dir, log=print):
        os.makedirs(out_dir)
        with open(os.path.join(out_dir, "kindi_pack.json"), "w", encoding="utf-8") as f:
            f.write("new")
        return {"ok": True}

    monkeypatch.setattr(convert_mod, "convert", fake)
    assert convert_mod.convert_atomic("model.gguf", str(out)) == {"ok": True}
    assert (out / "kindi_pack.json").read_text(encoding="utf-8") == "new"
    assert _pack_siblings(tmp_path) == ["pack"]


def test_the_element_order_is_slot_in_byte_not_strided():
    # element j = byte j//4, bits 2*(j%4): the first four trits are four slots of one byte
    trits = np.zeros(64, dtype=np.uint8)
    trits[:8] = [0, 1, 2, 0, 2, 1, 0, 1]
    raw = encode_slots(trits, 64)
    assert np.array_equal(trits_from_slots(raw, 64)[0, :8], trits[:8])
    assert raw[0, 2] == 0 + (1 << 2) + (2 << 4) + (0 << 6)


@pytest.mark.parametrize("group", [64, 128])
def test_a_non_ternary_code_is_refused(group):
    # code 3 means +2*scale; folding it into a trit would silently change the weight
    raw = encode_slots(np.zeros(group, dtype=np.uint8), group)
    raw[0, 2] = 3                                            # element 0 -> code 3
    with pytest.raises(SystemExit, match="code 3"):
        trits_from_slots(raw, group)


def test_a_ptq1_block_must_be_28_bytes():
    with pytest.raises(SystemExit, match="28 bytes"):
        trits_from_raw(np.zeros((2, 27), dtype=np.uint8))


@pytest.mark.parametrize("group", [64, 128])
def test_a_slot_block_must_match_its_group_width(group):
    raw = np.zeros((1, 1 + group // 4), dtype=np.uint8)      # one byte short of 2 + group/4
    with pytest.raises(SystemExit, match="blocks must be"):
        trits_from_slots(raw, group)


def test_a_slot_group_must_be_a_positive_multiple_of_four():
    with pytest.raises(SystemExit, match="multiple of 4"):
        trits_from_slots(np.zeros((1, 2), dtype=np.uint8), 33)


def test_q2_groups_fold_two_64_weight_halves_into_one_128_weight_group():
    rng = np.random.RandomState(3)
    trits = rng.randint(0, 3, size=(5 * 128,)).astype(np.uint8)
    d = np.repeat(np.arange(1, 6, dtype=np.uint16) * 0x0400, 2)      # the same scale in both halves
    raw = encode_slots(trits, 64, d)                                # 10 blocks of 64
    tr, ds = q2_groups(trits_from_slots(raw, 64), np.frombuffer(raw[:, 0:2].tobytes(), dtype=np.uint16), 5, 1)
    assert tr.shape == (5, 128) and np.array_equal(tr, trits.reshape(5, 128))
    assert np.array_equal(ds.reshape(-1), d[0::2])


def test_q2_groups_handle_several_128_groups_per_row():
    # ne0 384: three 128-weight groups, six 64-weight blocks, per row
    rng = np.random.RandomState(5)
    trits = rng.randint(0, 3, size=(2 * 384,)).astype(np.uint8)
    d = np.repeat(np.arange(1, 7, dtype=np.uint16) * 0x0400, 2)       # 12 blocks, the halves agree
    raw = encode_slots(trits, 64, d)
    tr, ds = q2_groups(trits_from_slots(raw, 64), np.frombuffer(raw[:, 0:2].tobytes(), dtype=np.uint16), 2, 3)
    assert tr.shape == (2, 384) and np.array_equal(tr, trits.reshape(2, 384))
    assert ds.shape == (2, 3) and np.array_equal(ds.reshape(-1), d[0::2])


def test_q2_groups_refuse_halves_with_different_scales():
    # the pack has one scale per 128 weights; a legacy group-128 Q2_0 file read as 64 lands here
    d = np.array([0x0400, 0x3C00], dtype=np.uint16)
    with pytest.raises(SystemExit, match="one scale per 128"):
        q2_groups(np.ones((2, 64), dtype=np.uint8), d, 1, 1)


def test_phase_bytes_packs_four_trits_per_byte():
    tr = np.array([[0, 1, 2, 1, 2, 0, 1, 0]], dtype=np.uint8)
    b = phase_bytes(tr)
    assert b.shape == (1, 2)                      # one byte per four trits, rows kept
    assert b[0, 0] == 0 + 3 * 1 + 9 * 2 + 27 * 1
    assert b[0, 1] == 2 + 3 * 0 + 9 * 1 + 27 * 0
    assert phase_bytes(np.full((1, 4), 2, dtype=np.uint8))[0, 0] == 80   # no uint8 wrap at the maximum
    empty = phase_bytes(np.empty((0, 128), dtype=np.uint8))
    assert empty.shape == (0, 32) and empty.dtype == np.uint8

MTP_27B = (65, 5120, 17408, 24, 4, 16)
MTP_NAMES = [
    "blk.%d.%s" % (64, n) for n in (
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "attn_q_norm.weight", "attn_k_norm.weight", "post_attention_norm.weight", "ffn_gate.weight",
        "ffn_up.weight", "ffn_down.weight", "nextn.eh_proj.weight", "nextn.enorm.weight",
        "nextn.hnorm.weight", "nextn.shared_head_norm.weight")
]

def test_a_bonsai_mtp_file_is_its_base_model_plus_one_head_block():
    # the published 2.5 27B -mtp file: block_count 65, one extra block holding the draft head
    assert mtp_head_block(MTP_27B, MTP_NAMES) == 64
    assert mtp_head_block(MTP_27B, MTP_NAMES + ["output.weight", "token_embd.weight"]) == 64

def test_a_plain_64_block_file_has_no_mtp_block():
    plain = (64, 5120, 17408, 24, 4, 16)
    assert mtp_head_block(plain, ["blk.63.attn_q.weight"]) is None

def test_a_65th_block_without_the_nextn_tensors_is_not_an_mtp_head():
    names = [n for n in MTP_NAMES if ".nextn." not in n]
    assert mtp_head_block(MTP_27B, names) is None

def test_an_unknown_base_geometry_is_not_an_mtp_head():
    assert mtp_head_block((41, 5120, 17408, 24, 4, 16), MTP_NAMES) is None

def test_a_stray_block_after_the_head_is_not_accepted():
    assert mtp_head_block(MTP_27B, MTP_NAMES + ["blk.65.attn_q.weight"]) is None
    assert mtp_head_block(None, MTP_NAMES) is None
def _bonsai25_gguf_paths():
    # the catalog-pinned release files; KINDI_BONSAI25_DIR overrides the models dir
    from kindi import catalog
    root = os.environ.get("KINDI_BONSAI25_DIR", os.path.expanduser("~/.kindi/models"))
    return tuple(os.path.join(root, catalog.MODELS[key]["file"])
                 for key in ("bonsai-2.5-27b", "bonsai-2.5-27b-mtp"))


def _gguf_profile(g):
    return (g.kv.get("qwen35.block_count"), g.kv.get("qwen35.embedding_length"),
            g.kv.get("qwen35.feed_forward_length"), g.kv.get("qwen35.attention.head_count"),
            g.kv.get("qwen35.attention.head_count_kv"), g.kv.get("qwen35.ssm.group_count"))


def _tensor_bytes(ne, ty):
    # exact data bytes for the trunk types the 2.5 27B files contain (F32 and PTQ1_0 only);
    # anything else fails loudly instead of hashing a wrong range
    rows = 1
    for x in ne[1:]:
        rows *= x
    if ty == PTQ1_0:
        assert ne[0] % 128 == 0
        return rows * (ne[0] // 128) * 28
    if ty == 0:
        return rows * ne[0] * 4
    raise AssertionError("unexpected 2.5 27B trunk tensor type %r" % (ty,))


def _sha256_range(f, start, size):
    digest = hashlib.sha256()
    f.seek(start)
    remaining = size
    while remaining:
        chunk = f.read(min(1 << 25, remaining))
        if not chunk:
            raise AssertionError("short read (%d of %d bytes left)" % (remaining, size))
        digest.update(chunk)
        remaining -= len(chunk)
    return digest.hexdigest()


def test_the_mtp_file_carries_the_base_files_trunk_tensors_byte_identical():
    # F1: the -mtp release is the base model plus blk.64, so every trunk tensor's bytes must match.
    # Runs wherever the catalog files are; skips cleanly where they are not.
    from kindi.gguf import GGUF
    base_path, mtp_path = _bonsai25_gguf_paths()
    missing = [p for p in (base_path, mtp_path) if not os.path.isfile(p)]
    if missing:
        pytest.skip("bonsai 2.5 27B GGUFs absent: %s" % ", ".join(missing))
    base, mtp = GGUF(base_path), GGUF(mtp_path)
    assert mtp_head_block(_gguf_profile(mtp), [t[0] for t in mtp.tensors]) == 64
    assert mtp_head_block(_gguf_profile(base), [t[0] for t in base.tensors]) is None
    base_names = [t[0] for t in base.tensors]
    mtp_names = [t[0] for t in mtp.tensors]
    assert len(set(base_names)) == len(base_names)
    assert len(set(mtp_names)) == len(mtp_names)
    extra = set(mtp_names) - set(base_names)
    assert len(extra) == 15
    assert all(n.startswith("blk.64.") or ".nextn." in n or n.startswith("nextn.") for n in extra)
    base_info = {t[0]: (i, t[1], t[2], t[3]) for i, t in enumerate(base.tensors)}
    mtp_info = {t[0]: (i, t[1], t[2], t[3]) for i, t in enumerate(mtp.tensors)}
    base_end = os.path.getsize(base_path) - base.data_start
    mtp_end = os.path.getsize(mtp_path) - mtp.data_start
    for g, _path, _end in ((base, base_path, base_end), (mtp, mtp_path, mtp_end)):
        offs = [t[3] for t in g.tensors]
        assert offs == sorted(offs)
    with open(base_path, "rb") as fb, open(mtp_path, "rb") as fm:
        for name, ne, ty, _off in base.tensors:
            size = _tensor_bytes(ne, ty)
            digests = []
            for g, f, info, end in ((base, fb, base_info, base_end),
                                    (mtp, fm, mtp_info, mtp_end)):
                i, me, mty, moff = info[name]
                assert me == ne and mty == ty
                nxt = g.tensors[i + 1][3] if i + 1 < len(g.tensors) else end
                assert moff + size <= nxt, name
                if moff + size < nxt:
                    f.seek(g.data_start + moff + size)
                    assert set(f.read(nxt - moff - size)) == {0}, "%s: nonzero padding" % name
                digests.append(_sha256_range(f, g.data_start + moff, size))
            assert digests[0] == digests[1], name
