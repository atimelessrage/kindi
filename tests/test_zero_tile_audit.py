"""Zero-tile density audit (roadmap ternary speed proposal #5).

The gate asks whether a metadata skip is worth prototyping. These tests pin the
measurement itself against hand-built packs: exact zero trits, full-tile-only
counts, alignment, coverage, candidates, chunking and the CLI boundary. The
property test compares the vectorized scan with a direct per-tile model.
"""
import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tools import zero_tile_audit as zta


def _encode(trits):
    """(rows, cols) ternary trits -> the pack's [slot][row] byte stream."""
    trits = np.asarray(trits, dtype=np.uint8)
    rows, cols = trits.shape
    groups = trits.reshape(rows, cols // 4, 4)
    packed = (groups[..., 0] + 3 * groups[..., 1]
              + 9 * groups[..., 2] + 27 * groups[..., 3]).astype(np.uint8)
    return packed.T.reshape(-1)


def _write_pack(tmp_path, tensors, model="synthetic", scales=None):
    root = tmp_path / "pack"
    root.mkdir()
    bcodes = bytearray()
    dpm = bytearray()
    index = {}
    for name, trits in tensors.items():
        trits = np.asarray(trits, dtype=np.uint8)
        rows, cols = trits.shape
        phases = cols // 128
        group_scales = np.ones((phases, rows), dtype=np.float16)
        if scales and name in scales:
            group_scales = np.asarray(scales[name], dtype=np.float16).reshape(phases, rows)
        index[name] = {"bc_off": len(bcodes), "dpm_off": len(dpm),
                       "rows": int(rows), "ne0": int(cols)}
        bcodes.extend(_encode(trits).tobytes())
        dpm.extend(group_scales.tobytes())
    (root / "bcodes.bin").write_bytes(bytes(bcodes))
    (root / "dpm.bin").write_bytes(bytes(dpm))
    (root / "bcodes_index.json").write_text(json.dumps({"tensors": index}), encoding="utf-8")
    (root / "kindi_pack.json").write_text(
        json.dumps({"model": model, "source_sha256": "a" * 64}), encoding="utf-8")
    return str(root)


def _known_pack(tmp_path):
    zero = np.ones((16, 128), dtype=np.uint8)
    mixed = np.ones((16, 128), dtype=np.uint8)
    mixed[0, 0] = 0
    wide = np.ones((2, 128), dtype=np.uint8)
    wide[1, :] = 0
    return _write_pack(tmp_path, {"zero": zero, "mixed": mixed, "wide": wide})


def test_reports_exact_zero_trits_and_full_tile_counts(tmp_path):
    report = zta.audit_pack(_known_pack(tmp_path))

    assert report["schema"] == 1
    assert report["tensors"] == 3
    assert report["weights"] == 4352
    assert report["zero_trits"] == 2048 + 2047 + 128
    assert report["zero_fraction"] == round(4223 / 4352, 12)

    eight = report["tiles"]["8x8"]
    assert (eight["tiles"], eight["all_zero"]) == (64, 63)
    assert eight["covered_weights"] == 4096
    assert eight["coverage"] == round(4096 / 4352, 12)
    assert eight["aligned_tensors"] == 2
    assert eight["unaligned_tensors"] == 1

    sixteen = report["tiles"]["16x16"]
    assert (sixteen["tiles"], sixteen["all_zero"]) == (16, 15)
    assert sixteen["covered_weights"] == 4096
    assert sixteen["coverage"] == round(4096 / 4352, 12)

    one_by_128 = report["tiles"]["1x128"]
    assert (one_by_128["tiles"], one_by_128["all_zero"]) == (34, 32)
    assert one_by_128["covered_weights"] == 4352
    assert one_by_128["coverage"] == 1


def test_a_tile_needs_every_weight_zero_not_just_one(tmp_path):
    report = zta.audit_pack(_known_pack(tmp_path))
    per_tensor = {row["name"]: row for row in report["per_tensor"]}

    assert per_tensor["zero"]["tiles"]["8x8"]["all_zero"] == 32
    assert per_tensor["mixed"]["tiles"]["8x8"]["all_zero"] == 31
    assert per_tensor["mixed"]["tiles"]["16x16"]["all_zero"] == 7
    assert per_tensor["wide"]["tiles"]["1x128"]["all_zero"] == 1
    assert per_tensor["wide"]["tiles"]["1x128"]["fraction"] == 0.5


def test_unaligned_tensors_are_excluded_rather_than_partially_counted(tmp_path):
    narrow = np.ones((5, 128), dtype=np.uint8)
    short = np.ones((8, 256), dtype=np.uint8)
    report = zta.audit_pack(_write_pack(tmp_path, {"narrow": narrow, "short": short}))

    assert report["tiles"]["8x8"]["unaligned_tensors"] == 1
    assert report["tiles"]["16x16"]["unaligned_tensors"] == 2
    assert report["tiles"]["1x128"]["unaligned_tensors"] == 0
    assert report["tiles"]["1x128"]["tiles"] == 21
    assert report["tiles"]["1x128"]["all_zero"] == 21


def test_candidates_use_the_fifteen_percent_bar(tmp_path):
    path = _known_pack(tmp_path)
    report = zta.audit_pack(path, threshold=0.80)
    eight = report["tiles"]["8x8"]["candidates"]
    assert [row["tensor"] for row in eight] == ["zero", "mixed"]
    assert [row["tensor"] for row in report["tiles"]["1x128"]["candidates"]] == ["zero", "mixed"]

    report = zta.audit_pack(path, threshold=0.15)
    assert [row["tensor"] for row in report["tiles"]["8x8"]["candidates"]] == ["zero", "mixed"]
    assert [row["tensor"] for row in report["tiles"]["1x128"]["candidates"]] == ["zero", "mixed", "wide"]


def test_slot_batching_does_not_change_the_measurement(tmp_path):
    rng = np.random.RandomState(4)
    trits = rng.randint(0, 3, size=(16, 256)).astype(np.uint8)
    trits[:8, :128] = 1
    path = _write_pack(tmp_path, {"t": trits})
    whole = zta.audit_pack(path, slot_batch=256)
    chunked = zta.audit_pack(path, slot_batch=32)
    assert chunked == whole


def test_a_truncated_pack_is_refused(tmp_path):
    path = _known_pack(tmp_path)
    with open(os.path.join(path, "bcodes.bin"), "r+b") as handle:
        handle.truncate(os.path.getsize(os.path.join(path, "bcodes.bin")) - 1)
    with pytest.raises(zta.PackError, match="truncated"):
        zta.audit_pack(path)


def test_a_byte_outside_the_ternary_alphabet_is_refused(tmp_path):
    path = _known_pack(tmp_path)
    with open(os.path.join(path, "bcodes.bin"), "r+b") as handle:
        handle.seek(0)
        handle.write(b"\x51")                       # 81: four ternary digits cannot produce it
    with pytest.raises(zta.PackError, match="81"):
        zta.audit_pack(path)


def test_a_non_object_manifest_is_refused(tmp_path, capsys):
    path = _known_pack(tmp_path)
    with open(os.path.join(path, "kindi_pack.json"), "w", encoding="utf-8") as handle:
        handle.write("[]")
    with pytest.raises(zta.PackError, match="object"):
        zta.audit_pack(path)
    assert zta.main([path]) == 2
    assert "zero-tile audit" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["bcodes.bin", "bcodes_index.json", "kindi_pack.json"])
def test_a_missing_pack_file_is_named(tmp_path, capsys, name):
    path = _known_pack(tmp_path)
    os.remove(os.path.join(path, name))
    with pytest.raises(zta.PackError, match=name):
        zta.audit_pack(path)
    assert zta.main([path]) == 2
    assert "zero-tile audit" in capsys.readouterr().err


@pytest.mark.parametrize("cols", [64, 192])
def test_a_tensor_without_whole_128_phases_is_refused(tmp_path, cols):
    path = _write_pack(tmp_path, {"partial": np.ones((8, cols), dtype=np.uint8)})
    with pytest.raises(zta.PackError, match="multiple of 128"):
        zta.audit_pack(path)


def test_a_pack_without_tensors_is_refused(tmp_path):
    path = _write_pack(tmp_path, {})
    with pytest.raises(zta.PackError, match="no ternary tensors"):
        zta.audit_pack(path)


def test_audit_tensor_validates_its_tile_shapes_directly():
    codes = _encode(np.ones((8, 8), dtype=np.uint8))
    spec = {"name": "direct", "rows": 8, "cols": 8, "bc_off": 0}
    with pytest.raises(ValueError):
        zta.audit_tensor(codes, spec, ((0, 8),))


def test_zero_scales_are_reported_separately_from_trit_tiles(tmp_path):
    trits = np.zeros((8, 128), dtype=np.uint8)       # no all-zero trit tile
    scales = np.ones((1, 8), dtype=np.float16)
    scales[0, 0] = 0
    path = _write_pack(tmp_path, {"t": trits}, scales={"t": scales})

    report = zta.audit_pack(path)
    tensor = report["per_tensor"][0]
    assert (report["zero_scales"], report["scale_groups"]) == (1, 8)
    assert (tensor["zero_scales"], tensor["scale_groups"]) == (1, 8)
    assert tensor["tiles"]["1x128"]["all_zero"] == 0


def test_audit_pack_validates_its_tile_geometry_and_threshold(tmp_path):
    path = _known_pack(tmp_path)
    for shapes in [(), ((0, 8),), ((8, 6),), ((8, 8), (8, 8)), (8,)]:
        with pytest.raises(ValueError):
            zta.audit_pack(path, shapes)
    with pytest.raises(ValueError, match="threshold"):
        zta.audit_pack(path, threshold=10 ** 400)


def test_custom_tile_shapes_are_not_limited_to_the_default_slot_batch(tmp_path):
    broad = np.ones((8, 384), dtype=np.uint8)
    tall = np.ones((4, 256), dtype=np.uint8)
    path = _write_pack(tmp_path, {"broad": broad, "tall": tall})

    report = zta.audit_pack(path, tile_shapes=((8, 12), (1, 256)))

    assert report["tiles"]["8x12"]["tiles"] == 32
    assert report["tiles"]["8x12"]["all_zero"] == 32
    assert report["tiles"]["1x256"]["tiles"] == 4
    assert report["tiles"]["1x256"]["all_zero"] == 4


def test_the_exact_fifteen_percent_bar_is_a_candidate(tmp_path):
    trits = np.zeros((40, 128), dtype=np.uint8)
    trits[:8, :96] = 1                              # twelve of the 80 8x8 tiles
    path = _write_pack(tmp_path, {"boundary": trits})

    report = zta.audit_pack(path, threshold=0.15)
    eight = report["tiles"]["8x8"]
    assert (eight["tiles"], eight["all_zero"]) == (80, 12)
    assert [row["tensor"] for row in eight["candidates"]] == ["boundary"]
    assert eight["candidates"][0]["fraction"] == 0.15
    assert zta.audit_pack(path, threshold=0.1500000001)["tiles"]["8x8"]["candidates"] == []


def test_cli_writes_json_and_csv_and_prints_a_summary(tmp_path, capsys):
    path = _known_pack(tmp_path)
    out = tmp_path / "audit.json"
    table = tmp_path / "tensors.csv"
    assert zta.main([path, "--json", str(out), "--csv", str(table), "--top", "2"]) == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["tiles"]["8x8"]["all_zero"] == 63
    with table.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert rows[0]["pack"] == "pack"
    assert rows[0]["zero_trits"] == str(written["per_tensor"][0]["zero_trits"])
    text = capsys.readouterr().out
    assert "pack: pack" in text
    assert "zero trits" in text and "zero scales" in text
    assert "8x8" in text and "16x16" in text and "1x128" in text


@pytest.mark.parametrize("extra", [
    ["--tiles", "8x0"],
    ["--tiles", "8x8,8x8"],
    ["--tiles", ""],
    ["--threshold", "nan"],
    ["--threshold", "1.5"],
    ["--top", "-1"],
])
def test_cli_refuses_invalid_measurement_arguments(tmp_path, capsys, extra):
    path = _known_pack(tmp_path)
    assert zta.main([path] + extra) == 2
    assert "zero-tile audit" in capsys.readouterr().err


def test_a_missing_dpm_file_is_named(tmp_path, capsys):
    path = _known_pack(tmp_path)
    os.remove(os.path.join(path, "dpm.bin"))
    with pytest.raises(zta.PackError, match="dpm.bin"):
        zta.audit_pack(path)
    assert zta.main([path]) == 2
    assert "zero-tile audit" in capsys.readouterr().err


def test_a_truncated_dpm_region_is_refused(tmp_path):
    path = _known_pack(tmp_path)
    dpm = os.path.join(path, "dpm.bin")
    with open(dpm, "r+b") as handle:
        handle.truncate(os.path.getsize(dpm) - 1)
    with pytest.raises(zta.PackError, match="dpm.bin"):
        zta.audit_pack(path)


def test_an_odd_dpm_offset_is_refused(tmp_path):
    path = _known_pack(tmp_path)
    index = os.path.join(path, "bcodes_index.json")
    with open(index, encoding="utf-8") as handle:
        tensors = json.load(handle)["tensors"]
    tensors["wide"]["dpm_off"] = 1
    with open(index, "w", encoding="utf-8") as handle:
        json.dump({"tensors": tensors}, handle)
    with pytest.raises(zta.PackError, match="invalid dpm_off"):
        zta.audit_pack(path)


def test_cli_csv_follows_a_custom_tile_set(tmp_path, capsys):
    path = _known_pack(tmp_path)
    table = tmp_path / "custom.csv"
    assert zta.main([path, "--tiles", "8x8", "--csv", str(table)]) == 0
    with table.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert "8x8_tiles" in rows[0]
    assert "16x16_tiles" not in rows[0]
    assert "1x128_tiles" not in rows[0]
    capsys.readouterr()


def test_cli_returns_two_for_an_unreadable_pack(tmp_path, capsys):
    assert zta.main([str(tmp_path / "missing")]) == 2
    assert "zero-tile audit" in capsys.readouterr().err


def test_committed_per_tensor_evidence_aggregates_to_the_summary():
    evidence = (Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
                / "2026-12-05-i7-8086k-cpu-zero-tile-audit")
    summary = json.loads((evidence / "results.json").read_text(encoding="utf-8"))
    with (evidence / "per-tensor.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == summary["per_tensor_rows"] == 956
    for pack in summary["packs"]:
        selected = [row for row in rows if row["pack"] == pack["pack"]]
        assert len(selected) == pack["tensors"]
        assert sum(int(row["weights"]) for row in selected) == pack["weights"]
        assert sum(int(row["zero_trits"]) for row in selected) == pack["zero_trits"]
        assert sum(int(row["zero_scales"]) for row in selected) == pack["zero_scales"]
        assert sum(int(row["scale_groups"]) for row in selected) == pack["scale_groups"]
        assert pack["zero_scale_fraction"] == round(
            pack["zero_scales"] / pack["scale_groups"], 12)
        for shape in ("8x8", "16x16", "1x128"):
            tile = pack["tiles"][shape]
            assert sum(int(row[shape + "_tiles"]) for row in selected) == tile["tiles"]
            assert (sum(int(row[shape + "_all_zero"]) for row in selected)
                    == tile["all_zero"])
            assert tile["all_zero_fraction"] == round(tile["all_zero"] / tile["tiles"], 12)
            assert tile["coverage"] == round(tile["covered_weights"] / pack["weights"], 12)

    nonzero = [(row["pack"], row["tensor"], shape) for row in rows
               for shape in ("8x8", "16x16", "1x128") if int(row[shape + "_all_zero"])]
    assert nonzero == [("bonsai-2b", "blk.0.attn_qkv.weight", "1x128")]


def test_cli_returns_two_when_the_json_path_is_not_a_file(tmp_path, capsys):
    path = _known_pack(tmp_path)
    directory = tmp_path / "report-dir"
    directory.mkdir()
    assert zta.main([path, "--json", str(directory)]) == 2
    assert "zero-tile audit" in capsys.readouterr().err


@settings(max_examples=30, deadline=None)
@given(st.lists(st.integers(min_value=0, max_value=2), min_size=256, max_size=256))
def test_tile_counts_match_a_direct_per_tile_model(trits):
    matrix = np.asarray(trits, dtype=np.uint8).reshape(16, 16)
    spec = {"name": "random", "rows": 16, "cols": 16, "bc_off": 0}
    report = zta.audit_tensor(_encode(matrix), spec, ((8, 8), (16, 16)))

    assert report["zero_trits"] == int((matrix == 1).sum())
    for tile_rows, tile_cols in ((8, 8), (16, 16)):
        expected = sum(
            bool((matrix[r:r + tile_rows, c:c + tile_cols] == 1).all())
            for r in range(0, 16, tile_rows)
            for c in range(0, 16, tile_cols)
        )
        assert report["tiles"]["%dx%d" % (tile_rows, tile_cols)]["all_zero"] == expected
