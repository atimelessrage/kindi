"""The deterministic Arc A770 harness: parsing, golden files, exit codes and a real 2B run.

The CPU tests never need a card. The last test runs the real harness on the 2B
pack when ``KINDI_ARC_2B_PACK`` or ``KINDI_ARC_PACK`` is set, which is also the
hardware gate for the harness itself; it asserts the 24-layer 2B identity.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "arc_regression.py"
_spec = importlib.util.spec_from_file_location("arc_regression_under_test", TOOL)
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)
SOURCE_2B = H.PACK_IDENTITY["2b"][2]
SOURCE_4B = H.PACK_IDENTITY["4b"][2]
SOURCE_9B = H.PACK_IDENTITY["9b"][2]
SOURCE_27B = H.PACK_IDENTITY["27b"][2]


def _write_pack(path, model, layers, source_sha256=None, trit_pack=None):
    path.mkdir()
    (path / "kindi_pack.json").write_text(json.dumps({
        "model": model, "source_sha256": source_sha256, "trit_pack": trit_pack,
        "dimensions": {"layers": layers},
    }), encoding="utf-8")
    return path


def test_parse_ids_accepts_commas_and_rejects_bad_values():
    assert H.parse_ids("128, 2562,2027") == [128, 2562, 2027]
    assert H.parse_ids("5") == [5]
    with pytest.raises(H.SetupError):
        H.parse_ids("")
    with pytest.raises(H.SetupError):
        H.parse_ids("1,two")
    with pytest.raises(H.SetupError):
        H.parse_ids("1,-2")


def test_extend_ids_repeats_to_an_exact_length():
    assert H.extend_ids([1, 2, 3]) == [1, 2, 3]
    assert H.extend_ids([1, 2, 3], 3) == [1, 2, 3]
    assert H.extend_ids([1, 2, 3], 7) == [1, 2, 3, 1, 2, 3, 1]
    with pytest.raises(H.SetupError):
        H.extend_ids([1, 2, 3], 2)
    with pytest.raises(H.SetupError):
        H.extend_ids([], 4)


def test_compare_ids_reports_the_first_difference():
    assert H.compare_ids([1, 2], [1, 2]) == {
        "ok": True, "first_diff": None, "expected_len": 2, "got_len": 2}
    assert H.compare_ids([1, 2], [1, 3])["first_diff"] == 1
    assert not H.compare_ids([1, 2], [1, 2, 3])["ok"]
    assert H.compare_ids([1, 2], [1, 2, 3])["first_diff"] == 2


def test_manifest_reads_identity_without_the_path(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "kindi_pack.json").write_text(json.dumps({
        "model": "Ternary-Bonsai-2-2B", "source_format": "ptq1_0",
        "source_sha256": "a" * 64, "trit_pack": 4,
        "dimensions": {"layers": 24, "width": 2048},
    }), encoding="utf-8")
    got = H.manifest(pack)
    assert got["pack"] == "pack"
    assert got["model"] == "Ternary-Bonsai-2-2B"
    assert got["layers"] == 24 and got["width"] == 2048
    assert str(tmp_path) not in json.dumps(got)
    (pack / "kindi_pack.json").unlink()
    with pytest.raises(H.SetupError):
        H.manifest(pack)


def test_pack_guard_rejects_the_other_bonsai_pack(tmp_path):
    p2 = _write_pack(tmp_path / "2b", "Ternary-Bonsai-2-2B", 24, SOURCE_2B)
    p4 = _write_pack(tmp_path / "4b", "Ternary-Bonsai-2-4B", 32, SOURCE_4B)
    p9 = _write_pack(tmp_path / "9b", "Ternary-Bonsai-2-9B", 32, SOURCE_9B)
    p27 = _write_pack(tmp_path / "27b", "Ternary-Bonsai-2.5-27B", 64, SOURCE_27B)
    variant = _write_pack(tmp_path / "variant", "Ternary-Bonsai-2-2B", 24, "a" * 64)
    trit5 = _write_pack(tmp_path / "trit5", "Ternary-Bonsai-2.5-27B", 64, SOURCE_27B, 5)
    H._require_pack("2b", H.manifest(p2))
    H._require_pack("4b", H.manifest(p4))
    H._require_pack("9b", H.manifest(p9))
    H._require_pack("27b", H.manifest(p27))
    with pytest.raises(H.SetupError, match="measured 24-layer 2B"):
        H._require_pack("2b", H.manifest(p27))
    with pytest.raises(H.SetupError, match="measured 64-layer 27B"):
        H._require_pack("27b", H.manifest(p2))
    with pytest.raises(H.SetupError, match="measured 32-layer 4B"):
        H._require_pack("4b", H.manifest(p9))
    with pytest.raises(H.SetupError, match="measured 32-layer 9B"):
        H._require_pack("9b", H.manifest(p4))
    with pytest.raises(H.SetupError, match="measured 24-layer 2B"):
        H._require_pack("2b", H.manifest(variant))
    with pytest.raises(H.SetupError, match="measured 4-trit"):
        H._require_pack("27b", H.manifest(trit5))


def test_golden_round_trip_and_case_guard(tmp_path):
    golden = tmp_path / "golden.json"
    H.save_golden(golden, "2b", [1, 2, 3], 2, [10, 11], 2048, "a" * 64)
    assert H.load_golden(golden, "2b", [1, 2, 3], 2, 2048, "a" * 64) == [10, 11]
    with pytest.raises(H.SetupError):
        H.load_golden(golden, "2b", [1, 2, 4], 2, 2048, "a" * 64)
    with pytest.raises(H.SetupError):
        H.load_golden(golden, "27b", [1, 2, 3], 2, 2048, "a" * 64)
    with pytest.raises(H.SetupError, match="ctx"):
        H.load_golden(golden, "2b", [1, 2, 3], 2, 4096, "a" * 64)
    with pytest.raises(H.SetupError, match="another pack source"):
        H.load_golden(golden, "2b", [1, 2, 3], 2, 2048, "b" * 64)


def test_attn_split_accepts_auto_and_explicit_values():
    parser = H.build_parser()
    assert parser.parse_args(["--attn-split", "auto"]).attn_split == "auto"
    assert parser.parse_args(["--attn-split", "4"]).attn_split == "4"
    assert parser.parse_args([]).attn_split == "0"


def test_split_zero_is_written_out_so_auto_cannot_take_over():
    assert H.split_setting("0") == "0"
    assert H.split_setting(None) == "0"
    assert H.split_setting("auto") == "auto"
    assert H.split_setting(" 4 ") == "4"


def test_env_clean_clears_attention_and_gdn_tuning(monkeypatch):
    names = ("KINDI_INTEL_ATTN_GROUPN", "KINDI_INTEL_ATTN_FUSED", "KINDI_INTEL_PARTS",
             "KINDI_INTEL_FOLD_LANES", "KINDI_INTEL_GDN_SPLIT", "KINDI_INTEL_GDN_ROWS",
             "KINDI_INTEL_PREFILL")
    for name in names:
        monkeypatch.setenv(name, "0")
    saved = H._env_saved()
    try:
        H._env_clean()
        assert all(name not in os.environ for name in names)
        assert os.environ["KINDI_INTEL_SERVER_RESIDENT"] == "1"
    finally:
        H._env_restore(saved)


def test_extract_json_ignores_leading_log_lines():
    assert H.extract_json('hot-set load\n{"tokens": [1, 2]}\n') == {"tokens": [1, 2]}
    with pytest.raises(H.SetupError):
        H.extract_json("no json here")


def test_qwen4_case_compares_the_recorded_ids(monkeypatch, tmp_path):
    model = tmp_path / "qwen4-00001-of-00002.gguf"
    model.write_bytes(b"GGUF")
    payload = {"tokens": [11751, 13], "prompt_ids": [760, 6511, 314, 9338, 369],
               "layers": 40, "text": " Paris.", "load_s": 1.0, "prompt_s": 2.0,
               "token_s": [0.1], "hot": {"hits": 1}}

    seen = []

    class Proc:
        returncode = 0
        stdout = json.dumps(payload)
        stderr = ""

    def fake_run(command, **kwargs):
        seen.append(command)
        return Proc()

    monkeypatch.setattr(H.subprocess, "run", fake_run)
    args = H.build_parser().parse_args(["--check", "qwen4", "--qwen4-model", str(model)])
    report = H._run_qwen4(args)
    assert "--hot-gb" not in seen[0]          # omitted, so the reference tool auto-sizes the hot set
    assert seen[0][seen[0].index("--device") + 1] == "Arc"
    assert seen[0][seen[0].index("--prompt") + 1] == H.QWEN4_PROMPT
    assert report["ok"] is True
    assert report["got_ids"] == [11751, 13]
    assert report["checks"] == {"generated_n": True, "ids_match": True}
    payload["tokens"] = [11751, 14]
    Proc.stdout = json.dumps(payload)
    report = H._run_qwen4(args)
    assert report["ok"] is False and report["first_diff"] == 1


def test_device_report_uses_the_engine_keys():
    class Engine:
        report = {"device": {"name": "Arc A770", "driver_version": "32.0.101.9175",
                             "global_mem_mib": 16256, "compute_units": 512}}
        kv = "f16"
        ylog_n = 248320

    got = H.device_report(Engine())
    assert got["name"] == "Arc A770"
    assert got["global_mem_mib"] == 16256
    assert got["compute_units"] == 512
    assert got["vocab"] == 248320


def test_summary_prints_a_case_error(capsys):
    report = {"schema": 1, "check": "all", "ok": False, "cases": [
        {"check": "qwen4", "ok": False, "got_ids": [],
         "error": "the qwen4 subprocess exited 2"}]}
    H._print_summary(report)
    captured = capsys.readouterr()
    assert "qwen4" in captured.err and "exited 2" in captured.err
    assert "OVERALL FAIL" in captured.out


def test_main_writes_a_passing_report_and_returns_zero(monkeypatch, tmp_path):
    out = tmp_path / "report.json"

    def fake(check, args):
        return {"schema": 1, "check": check, "ok": True, "got_ids": [1],
                "checks": {"ids_exact": True}}

    monkeypatch.setattr(H, "_run_case", fake)
    assert H.main(["--check", "2b", "--pack-2b", str(tmp_path), "--json-out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["ok"] is True


def test_main_returns_one_for_a_mismatch_and_two_for_setup(monkeypatch, tmp_path):
    out = tmp_path / "report.json"
    monkeypatch.setattr(H, "_run_case", lambda check, args: {
        "schema": 1, "check": check, "ok": False, "got_ids": [2],
        "expected_ids": [1], "checks": {"ids_exact": False}})
    assert H.main(["--check", "2b", "--json-out", str(out)]) == 1
    assert json.loads(out.read_text(encoding="utf-8"))["ok"] is False

    def broken(check, args):
        raise H.SetupError("no card")

    monkeypatch.setattr(H, "_run_case", broken)
    assert H.main(["--check", "2b", "--json-out", str(out)]) == 2
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["setup_error"] is True and "no card" in report["error"]


def test_aggregate_requires_every_case_to_pass():
    passed = {"schema": 1, "check": "2b", "ok": True}
    failed = {"schema": 1, "check": "qwen4", "ok": False}
    report = H.aggregate([passed, failed])
    assert report["ok"] is False
    assert report["checks"] == {"2b": True, "qwen4": False}
    assert H.aggregate([passed])["ok"] is True


def test_all_requires_every_path():
    args = H.build_parser().parse_args(["--check", "all", "--pack-2b", "one"])
    with pytest.raises(H.SetupError):
        H._run_all(args)


def test_all_preflights_pack_identity(tmp_path):
    p2 = _write_pack(tmp_path / "2b", "Ternary-Bonsai-2-2B", 24, SOURCE_2B)
    p27 = _write_pack(tmp_path / "27b", "Ternary-Bonsai-2.5-27B", 64, SOURCE_27B)
    qwen = tmp_path / "qwen4.gguf"
    qwen.write_bytes(b"GGUF")
    args = H.build_parser().parse_args([
        "--check", "all", "--pack-2b", str(p27), "--pack-27b", str(p2),
        "--qwen4-model", str(qwen)])
    with pytest.raises(H.SetupError, match="24-layer 2B"):
        H._run_all(args)


def test_all_records_a_child_timeout(monkeypatch, tmp_path):
    p2 = _write_pack(tmp_path / "2b", "Ternary-Bonsai-2-2B", 24, SOURCE_2B)
    p4 = _write_pack(tmp_path / "4b", "Ternary-Bonsai-2-4B", 32, SOURCE_4B)
    p9 = _write_pack(tmp_path / "9b", "Ternary-Bonsai-2-9B", 32, SOURCE_9B)
    p27 = _write_pack(tmp_path / "27b", "Ternary-Bonsai-2.5-27B", 64, SOURCE_27B)
    qwen = tmp_path / "qwen4.gguf"
    qwen.write_bytes(b"GGUF")

    def boom(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="child", timeout=1)

    monkeypatch.setattr(H.subprocess, "run", boom)
    args = H.build_parser().parse_args([
        "--check", "all", "--pack-2b", str(p2), "--pack-4b", str(p4),
        "--pack-9b", str(p9), "--pack-27b", str(p27),
        "--qwen4-model", str(qwen)])
    report = H._run_all(args)
    assert report["ok"] is False
    assert len(report["cases"]) == 5
    assert all(row.get("setup_error") for row in report["cases"])
    assert all("exceeded" in row["error"] for row in report["cases"])


def test_all_marks_a_child_without_a_report_as_setup(monkeypatch, tmp_path):
    p2 = _write_pack(tmp_path / "2b", "Ternary-Bonsai-2-2B", 24, SOURCE_2B)
    p4 = _write_pack(tmp_path / "4b", "Ternary-Bonsai-2-4B", 32, SOURCE_4B)
    p9 = _write_pack(tmp_path / "9b", "Ternary-Bonsai-2-9B", 32, SOURCE_9B)
    p27 = _write_pack(tmp_path / "27b", "Ternary-Bonsai-2.5-27B", 64, SOURCE_27B)
    qwen = tmp_path / "qwen4.gguf"
    qwen.write_bytes(b"GGUF")

    class Proc:
        returncode = 1
        stdout = ""
        stderr = "boom"

    monkeypatch.setattr(H.subprocess, "run", lambda *args, **kwargs: Proc())
    argv = ["--check", "all", "--pack-2b", str(p2), "--pack-4b", str(p4),
            "--pack-9b", str(p9), "--pack-27b", str(p27),
            "--qwen4-model", str(qwen)]
    report = H._run_all(H.build_parser().parse_args(argv))
    assert report["ok"] is False
    assert len(report["cases"]) == 5
    assert all(row.get("setup_error") for row in report["cases"])
    assert all("exited 1" in row["error"] for row in report["cases"])
    assert H.main(argv) == 2


def test_child_command_forwards_the_4b_and_9b_packs():
    args = H.build_parser().parse_args(["--check", "4b", "--pack-4b", "four"])
    command = H._child_command("4b", args, "out.json")
    assert command[command.index("--pack-4b") + 1] == "four"
    args = H.build_parser().parse_args(["--check", "9b", "--pack-9b", "nine"])
    command = H._child_command("9b", args, "out.json")
    assert command[command.index("--pack-9b") + 1] == "nine"


def test_the_4b_and_9b_packs_come_from_their_own_env(monkeypatch):
    monkeypatch.setenv("KINDI_ARC_4B_PACK", "four")
    monkeypatch.setenv("KINDI_ARC_9B_PACK", "nine")
    args = H.build_parser().parse_args([])
    assert args.pack_4b == "four" and args.pack_9b == "nine"


def test_child_command_forwards_an_explicit_qwen4_hot_set():
    args = H.build_parser().parse_args(["--check", "qwen4", "--qwen4-model", "m.gguf", "--hot-gb", "8.5"])
    command = H._qwen4_options(args)
    assert command[command.index("--hot-gb") + 1] == "8.5"
    args = H.build_parser().parse_args(["--check", "qwen4", "--qwen4-model", "m.gguf"])
    assert "--hot-gb" not in H._qwen4_options(args)


def test_child_command_forwards_the_qwen4_options():
    args = H.build_parser().parse_args([
        "--check", "qwen4", "--qwen4-model", "m.gguf", "--device", "GPU",
        "--prompt", "hello", "--hot-gb", "8.5", "--timeout", "99"])
    command = H._child_command("qwen4", args, "out.json")
    assert command[command.index("--qwen4-model") + 1] == "m.gguf"
    assert command[command.index("--device") + 1] == "GPU"
    assert command[command.index("--prompt") + 1] == "hello"
    assert command[command.index("--hot-gb") + 1] == "8.5"
    assert command[command.index("--timeout") + 1] == "99"


PACK = os.environ.get("KINDI_ARC_2B_PACK") or os.environ.get("KINDI_ARC_PACK")


@pytest.mark.needs_pack
@pytest.mark.skipif(not PACK, reason="set KINDI_ARC_2B_PACK (or KINDI_ARC_PACK) to the 2B pack")
def test_the_harness_runs_the_2b_case_on_the_a770(tmp_path):
    out = tmp_path / "2b.json"
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--check", "2b", "--pack-2b", PACK,
         "--json-out", str(out), "--quiet"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stderr[-4000:]
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["checks"]["ids_exact"] is True
    assert report["checks"]["logits_within_tolerance"] is True
    assert report["got_ids"] == report["expected_ids"]
    assert report["pack"]["layers"] == 24, report["pack"]
    assert "2b" in str(report["pack"]["model"]).lower(), report["pack"]
