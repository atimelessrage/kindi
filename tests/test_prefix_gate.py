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


def test_the_gate_requires_exactly_four_turns():
    report = _report()
    report["turns"] = [row for row in report["turns"] if row["turn"] != 3]
    result = prefix_gate.validate(report)
    assert not result["ok"]
    assert any("exactly four" in f for f in result["failures"])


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
    report["turns"][5]["prompt_tokens"] = 2200 + suffix
    report["turns"][5]["new_suffix_tokens"] = suffix
    result = prefix_gate.validate(report)
    fits = (cached <= 2200 + suffix and cached >= 2200 - 256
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
