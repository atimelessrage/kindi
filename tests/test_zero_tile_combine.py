"""Committed zero-tile aggregate is rebuilt from its four per-pack reports.

The evidence directory keeps the full ``--json`` report for each measured pack.
These tests rebuild ``results.json`` with the same command a reader would run and
compare every field, so a hand edit to either side cannot drift silently.
"""
import json
from pathlib import Path

import pytest

from tools import zero_tile_combine as ztc

EVIDENCE = (Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
            / "2026-12-05-i7-8086k-cpu-zero-tile-audit")
REPORTS = [EVIDENCE / "reports" / (pack + ".json") for pack in
           ("bonsai-2b", "bonsai-4b", "bonsai-9b", "bonsai-2.5-27b")]
MEASURED = "2026-12-05"
HOST = "i7-8086K, Windows, CPU only"


def _report(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(tmp_path, name, report):
    path = tmp_path / name
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_committed_aggregate_rebuilds_from_the_four_per_pack_reports():
    summary = _report(EVIDENCE / "results.json")

    assert summary["measured"] == MEASURED
    assert summary["host"] == HOST
    assert len(REPORTS) == len(summary["packs"]) == 4
    assert all(path.is_file() for path in REPORTS)
    assert ztc.combine(REPORTS, measured=MEASURED, host=HOST) == summary


def test_the_combine_command_writes_the_committed_aggregate(tmp_path):
    out = tmp_path / "results.json"

    assert ztc.main([str(path) for path in REPORTS]
                    + ["--measured", MEASURED, "--host", HOST,
                       "--json", str(out)]) == 0
    assert (out.read_text(encoding="utf-8")
            == (EVIDENCE / "results.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", REPORTS, ids=lambda path: path.stem)
def test_each_tracked_report_matches_its_per_tensor_rows(path):
    report = _report(path)
    rows = report["per_tensor"]

    assert len(rows) == report["tensors"]
    for key in ("weights", "zero_trits", "zero_scales", "scale_groups"):
        assert sum(row[key] for row in rows) == report[key]
    assert report["zero_fraction"] == round(report["zero_trits"] / report["weights"], 12)
    assert report["zero_scale_fraction"] == round(
        report["zero_scales"] / report["scale_groups"], 12)
    for shape, tile in report["tiles"].items():
        assert sum(row["tiles"][shape]["tiles"] for row in rows) == tile["tiles"]
        assert sum(row["tiles"][shape]["all_zero"] for row in rows) == tile["all_zero"]
        assert tile["all_zero_fraction"] == round(tile["all_zero"] / tile["tiles"], 12)
        assert tile["coverage"] == round(tile["covered_weights"] / report["weights"], 12)


def test_pack_order_follows_the_argument_order():
    combined = ztc.combine([REPORTS[1], REPORTS[0]], measured=MEASURED, host=HOST)

    assert [pack["pack"] for pack in combined["packs"]] == ["bonsai-4b", "bonsai-2b"]


def test_a_changed_report_changes_the_aggregate(tmp_path):
    reports = [_report(path) for path in REPORTS]
    changed = reports[1]
    changed["pack"] = "bonsai-synthetic"
    changed["zero_trits"] += 1
    changed["tiles"]["8x8"]["candidates"] = [{"tensor": "synthetic", "fraction": 0.5}]
    paths = [REPORTS[0], _write(tmp_path, "changed.json", changed)] + REPORTS[2:]

    combined = ztc.combine(paths, measured="2026-12-05", host="host")

    assert combined["decision"] == "candidate"
    assert combined["per_tensor_rows"] == sum(report["tensors"] for report in reports)
    assert combined["packs"][1]["pack"] == "bonsai-synthetic"
    assert combined["packs"][1]["zero_trits"] == changed["zero_trits"]


def test_duplicate_or_mixed_threshold_reports_are_refused(tmp_path):
    first, second = _report(REPORTS[0]), _report(REPORTS[1])
    duplicate = dict(second, pack=first["pack"])
    with pytest.raises(ztc.CombineError, match="more than once"):
        ztc.combine([REPORTS[0], _write(tmp_path, "duplicate.json", duplicate)],
                    measured="2026-12-05", host="host")

    mixed = dict(second, threshold=0.2)
    with pytest.raises(ztc.CombineError, match="threshold"):
        ztc.combine([REPORTS[0], _write(tmp_path, "mixed.json", mixed)],
                    measured="2026-12-05", host="host")


def test_invalid_inputs_are_refused(tmp_path, capsys):
    assert ztc.main([str(tmp_path / "missing.json"), "--measured", MEASURED,
                     "--host", HOST]) == 2
    assert "zero-tile combine" in capsys.readouterr().err

    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")
    with pytest.raises(ztc.CombineError, match="schema"):
        ztc.combine([empty], measured=MEASURED, host=HOST)

    broken = _write(tmp_path, "broken.json", dict(_report(REPORTS[0]), tiles={}))
    with pytest.raises(ztc.CombineError, match="tile"):
        ztc.combine([broken], measured=MEASURED, host=HOST)


def test_the_output_cannot_overwrite_an_input_report(tmp_path, capsys):
    report = tmp_path / "report.json"
    report.write_text(json.dumps(_report(REPORTS[0])), encoding="utf-8")
    before = report.read_text(encoding="utf-8")

    assert ztc.main([str(report), "--measured", MEASURED, "--host", HOST,
                     "--json", str(report)]) == 2
    assert "overwrite" in capsys.readouterr().err
    assert report.read_text(encoding="utf-8") == before
