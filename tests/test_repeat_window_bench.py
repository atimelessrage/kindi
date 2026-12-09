"""The QW-4 benchmark tool must compare the same window and write its measured report."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "repeat_window_bench_under_test", ROOT / "tools" / "repeat_window_bench.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


def test_the_two_arms_agree_on_every_step():
    prompt = list(range(40))
    gen = list(range(100, 130))
    for rlast in (1, 8, 64, -1):
        assert B.check_equivalent(prompt, gen, rlast)


def test_the_tool_writes_the_measured_report(tmp_path):
    out = tmp_path / "bench.json"
    code = B.main(["--prompt-len", "32", "--rlast", "8", "--reply-len", "8",
                   "--repeats", "1", "--inner", "1", "--no-sampler",
                   "--json-out", str(out)])
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == B.SCHEMA
    assert data["vocab"] == 248320
    case = data["cases"][0]
    assert case["prompt_len"] == 32 and case["rlast"] == 8
    assert case["window_speedup"] > 0
    assert data["inner"] == 1
    assert "sampler_ms_per_token" not in case


def test_the_sampler_branch_is_measured(tmp_path):
    out = tmp_path / "bench.json"
    code = B.main(["--prompt-len", "16", "--rlast", "4", "--reply-len", "4",
                   "--repeats", "1", "--inner", "1", "--vocab", "512",
                   "--json-out", str(out)])
    assert code == 0
    case = json.loads(out.read_text(encoding="utf-8"))["cases"][0]
    assert case["sampler_ms_per_token"] > 0
    assert case["estimated_end_to_end_ms_per_token"]["new"] > case["sampler_ms_per_token"]
    # The sign is not asserted: at a tiny prompt the new window's per-update overhead
    # can exceed the old slice, and the benchmark reports that crossover as measured.
    assert "estimated_end_to_end_change_percent" in case
