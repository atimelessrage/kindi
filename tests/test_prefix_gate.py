"""The stable-prefix agent-cache gate (REQ-0006 / ROADMAP row 1).

The validator is deliberately report-only: a 2B or 9B server run supplies the
per-turn `prompt_tokens`, `cached_tokens`, suffix length, timings and replies.
These tests pin the arithmetic and every refusal without loading a model.
"""
import copy
import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tools import prefix_gate


def _turn(n, mode, prompt, cached, suffix, seconds, reply):
    return {
        "turn": n,
        "mode": mode,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "new_suffix_tokens": suffix,
        "prompt_s": seconds,
        "reply_tokens": list(reply),
    }


def _report():
    """A passing four-turn report: 2,200-token stable prefix, restart after turn 2."""
    replies = [[11, 12, 13], [21, 22], [31], [41, 42, 43]]
    on = [
        _turn(0, "on", 2200, 0, 0, 1.00, replies[0]),
        _turn(1, "on", 2300, 2200, 100, 0.20, replies[1]),
        _turn(2, "on", 2450, 2300, 150, 0.20, replies[2]),
        _turn(3, "on", 2550, 2450, 100, 0.20, replies[3]),
    ]
    off = [
        _turn(0, "off", 2200, 0, 0, 1.00, replies[0]),
        _turn(1, "off", 2300, 0, 100, 0.40, replies[1]),
        _turn(2, "off", 2450, 0, 150, 0.40, replies[2]),
        _turn(3, "off", 2550, 0, 100, 0.40, replies[3]),
    ]
    return {
        "schema": 1,
        "model": "bonsai2-2b",
        "stable_prefix_tokens": 2200,
        "stable_prefix_sha256": "a" * 64,
        "restart_after_turn": 2,
        "restart_loader": "loaded a saved opening of 2,200 tokens",
        "turns": on + off,
    }


def test_a_complete_gate_report_passes():
    result = prefix_gate.validate(_report())
    assert result["ok"], result["failures"]
    assert result["summary"]["warm_turns"] == 3
    assert result["summary"]["restart_turn"] == 3
    assert result["summary"]["speedup"] == 2.0


def test_a_prefix_shorter_than_two_thousand_tokens_is_refused():
    report = _report()
    report["stable_prefix_tokens"] = 2047
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("at least 2,048" in f for f in result["failures"])


def test_the_cold_prompt_must_contain_the_stable_prefix():
    report = _report()
    report["turns"][0]["prompt_tokens"] = 2047
    report["turns"][4]["prompt_tokens"] = 2047
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("cold" in f and "prefix" in f for f in result["failures"])


def test_the_cold_turn_has_no_new_suffix():
    report = _report()
    report["turns"][0]["new_suffix_tokens"] = 10
    report["turns"][4]["new_suffix_tokens"] = 10
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("cold" in f and "suffix" in f for f in result["failures"])


def test_every_warm_turn_must_append_a_positive_suffix():
    report = _report()
    for row in report["turns"]:
        if row["turn"] > 0:
            row["new_suffix_tokens"] = 0
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("suffix" in f and "positive" in f for f in result["failures"])


def test_prompt_growth_must_cover_the_declared_new_suffix():
    report = _report()
    report["turns"][1]["new_suffix_tokens"] = 200
    report["turns"][5]["new_suffix_tokens"] = 200
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("growth" in f and "suffix" in f for f in result["failures"])


def test_the_gate_requires_exactly_four_turns():
    report = _report()
    report["turns"] = [row for row in report["turns"] if row["turn"] != 3]
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("exactly four" in f for f in result["failures"])


def test_duplicate_rows_are_refused():
    report = _report()
    report["turns"].append(copy.deepcopy(report["turns"][1]))
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("duplicate" in f for f in result["failures"])


def test_restart_must_leave_a_post_restart_turn():
    report = _report()
    report["restart_after_turn"] = 3
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("post-restart" in f for f in result["failures"])


def test_restart_before_turn_one_is_allowed():
    report = _report()
    report["restart_after_turn"] = 0
    assert prefix_gate.validate(report)["ok"]


def test_every_warm_turn_must_reuse_the_prefix():
    report = _report()
    report["turns"][1]["cached_tokens"] = 1800       # below S - 256
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("turn 1" in f and "cached" in f for f in result["failures"])


def test_the_new_suffix_may_reread_at_most_one_quantum():
    report = _report()
    report["turns"][1]["cached_tokens"] = 1900
    report["turns"][1]["new_suffix_tokens"] = 10
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("turn 1" in f and "re-read" in f for f in result["failures"])


def test_the_first_matching_turn_after_restart_is_checked_independently():
    report = _report()
    # Turn 2 is warm and valid; only the first turn after the restart (3) is cold.
    report["turns"][3]["cached_tokens"] = 0
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("turn 3 after restart" in f for f in result["failures"])


def test_cache_off_must_be_cold_and_decode_the_same_reply():
    report = _report()
    report["turns"][5]["cached_tokens"] = 2200      # off turn 1
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("cache-off" in f and "turn 1" in f for f in result["failures"])

    report = _report()
    report["turns"][1]["reply_tokens"] = [99]
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("identical" in f and "turn 1" in f for f in result["failures"])


def test_warm_p50_must_beat_the_uncached_read_by_ten_percent():
    report = _report()
    for row in report["turns"]:
        if row["mode"] == "off" and row["turn"] > 0:
            row["prompt_s"] = 0.21
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("1.10" in f and "p50" in f for f in result["failures"])


def test_a_restart_without_loader_evidence_is_refused():
    report = _report()
    report["restart_loader"] = ""
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("restart" in f and "loader" in f for f in result["failures"])


@pytest.mark.parametrize("min_speedup", [0, 0.5, 1.09, float("nan"), float("inf")])
def test_min_speedup_cannot_weaken_the_ten_percent_gate(min_speedup):
    result = prefix_gate.validate(_report(), min_speedup=min_speedup)
    assert not result["ok"]
    assert any("min_speedup" in f and "1.10" in f for f in result["failures"])


def test_min_speedup_at_the_floor_still_accepts_a_passing_report():
    assert prefix_gate.validate(_report(), min_speedup=1.10)["ok"]


def test_a_tiny_prompt_time_cannot_win_by_overflowing_the_ratio():
    report = _report()
    for row in report["turns"]:
        if row["mode"] == "on" and row["turn"] > 0:
            row["prompt_s"] = 1e-320
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("finite" in f and "speedup" in f for f in result["failures"])
    json.dumps(result, allow_nan=False)


def test_nan_timing_is_refused_and_json_stays_strict():
    report = _report()
    report["turns"][1]["prompt_s"] = float("nan")
    result = prefix_gate.validate(report)
    assert not result["ok"]
    json.dumps(result, allow_nan=False)


def test_an_enormous_timing_is_refused_without_raising():
    report = _report()
    report["turns"][1]["prompt_s"] = 10 ** 400
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert result["failures"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("schema", [True, False, 1.0])
def test_schema_must_be_the_integer_one(schema):
    report = _report()
    report["schema"] = schema
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("schema" in f for f in result["failures"])


@pytest.mark.parametrize("mode", [[], {}])
def test_a_nested_malformed_mode_is_refused_without_raising(mode):
    report = _report()
    report["turns"][0]["mode"] = mode
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert result["failures"]


@pytest.mark.parametrize("bad", [
    None, [], {}, {"schema": 2, "turns": []}, {"schema": 1},
])
def test_malformed_reports_are_refused_without_raising(bad):
    result = prefix_gate.validate(bad)
    assert not result["ok"]
    assert result["failures"]


@settings(max_examples=40, deadline=None)
@given(
    cached=st.integers(min_value=0, max_value=3000),
    suffix=st.integers(min_value=0, max_value=500),
)
def test_each_warm_turn_is_accepted_exactly_when_its_reuse_budget_fits(cached, suffix):
    report = _report()
    report["turns"][1]["prompt_tokens"] = 2200 + suffix
    report["turns"][1]["cached_tokens"] = cached
    report["turns"][1]["new_suffix_tokens"] = suffix
    report["turns"][2]["prompt_tokens"] = 2350 + suffix
    report["turns"][2]["cached_tokens"] = 2200 + suffix
    report["turns"][3]["prompt_tokens"] = 2450 + suffix
    report["turns"][3]["cached_tokens"] = 2350 + suffix
    for index in (5, 6, 7):
        report["turns"][index]["prompt_tokens"] = report["turns"][index - 4]["prompt_tokens"]
        report["turns"][index]["new_suffix_tokens"] = report["turns"][index - 4]["new_suffix_tokens"]
    result = prefix_gate.validate(report)
    fits = (suffix > 0 and cached <= 2200 + suffix and cached >= 2200 - 256
            and (2200 + suffix) - cached <= suffix + 256)
    assert result["ok"] == fits
    if not fits:
        assert any("turn 1" in f for f in result["failures"])


def test_cli_writes_json_and_returns_one_on_a_failed_gate(tmp_path, capsys):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_report()), encoding="utf-8")
    assert prefix_gate.main([str(good), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    bad_report = copy.deepcopy(_report())
    bad_report["stable_prefix_tokens"] = 1
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(bad_report), encoding="utf-8")
    assert prefix_gate.main([str(bad), "--json"]) == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["ok"] is False


def test_cli_json_rejects_non_finite_measurements(tmp_path, capsys):
    report = _report()
    report["turns"][1]["prompt_s"] = float("nan")
    path = tmp_path / "nan.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert prefix_gate.main([str(path), "--json"]) == 1
    printed = capsys.readouterr().out
    assert json.dumps(json.loads(printed), allow_nan=False)


def test_cli_returns_two_for_an_unreadable_report(tmp_path, capsys):
    assert prefix_gate.main([str(tmp_path / "missing.json"), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_cli_cannot_weaken_min_speedup(tmp_path, capsys):
    path = tmp_path / "good.json"
    path.write_text(json.dumps(_report()), encoding="utf-8")
    assert prefix_gate.main([str(path), "--json", "--min-speedup", "0"]) == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["ok"] is False
