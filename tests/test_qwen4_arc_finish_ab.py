# SPDX-License-Identifier: AGPL-3.0-only
"""Golden rows for the Qwen4 Arc A/B summarizer and its argument contract.

The harness writes one JSONL row per arm.  The claim summary must come from the
raw decode times, not from the separately printed median, and an accidental
zero-run or one-token benchmark must fail before a model is loaded.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from qwen4_arc_finish_ab import parse_args, summarize  # noqa: E402


def _row(run, legacy, times, median=999.0):
    return {"run": run, "legacy_finish": legacy, "token_s": times, "median": median}


def test_summary_uses_raw_token_times_not_a_stale_printed_median():
    rows = [
        _row(0, True, [9.0, 9.0]),                    # the legacy warm-up outlier
        _row(1, True, [0.9, 0.9], median=0.1),        # stale median must not win
        _row(0, False, [0.8, 0.8], median=0.1),
        _row(1, False, [0.7, 0.7], median=0.1),
    ]
    assert summarize(rows) == {
        "stable_legacy_s": 0.9,
        "stable_current_s": 0.75,
        "improvement_pct": 16.667,
    }


def test_summary_needs_a_stable_row_from_both_arms():
    with pytest.raises(ValueError, match="each arm"):
        summarize([_row(0, True, [1.0, 1.0]), _row(0, False, [0.8, 0.8])])
    with pytest.raises(ValueError, match="token_s"):
        summarize([_row(1, True, []), _row(0, False, [0.8, 0.8])])


@pytest.mark.parametrize("extra", [
    ["--runs", "0"],
    ["--warmup", "-1"],
    ["--n-new", "0"],
])
def test_invalid_benchmark_shapes_are_refused_before_the_model(extra):
    with pytest.raises(SystemExit) as exc:
        parse_args(["--model", "fake.gguf"] + extra)
    assert exc.value.code == 2


def test_the_hot_set_defaults_to_the_device_and_a_flag_still_wins():
    assert parse_args(["--model", "fake.gguf"]).hot_gb is None
    assert parse_args(["--model", "fake.gguf", "--hot-gb", "0"]).hot_gb == 0


def test_one_token_run_is_allowed_for_prompt_timing():
    args = parse_args(["--model", "fake.gguf", "--n-new", "1", "--runs", "1", "--warmup", "0"])
    assert args.n_new == 1


def test_main_emits_alternating_rows_and_restores_the_hooks(monkeypatch, capsys):
    """Exercise the real orchestration with fake model/expert objects, no device."""
    from qwen4_arc_finish_ab import main

    import kindi.intel_q5k as q5
    import kindi.qwen4exp_arc as arc
    import kindi.qwen4exp_ref as ref

    class FakeModel(object):
        L = 40

        def __init__(self, path):
            self.path = path
            self.calls = 0

        def generate(self, ids, n):
            self.calls += 1
            return [7, 8], 0.1, [0.2]

    closed = []

    class FakeExperts(object):
        def __init__(self, model, device_name=None, hot_gb=None, log=None):
            assert device_name == "Arc" and hot_gb == 0
            self.model = model

        def stats(self):
            return {"experts": 0}

        def close(self):
            closed.append(True)

    monkeypatch.setattr(ref, "Model", FakeModel)
    monkeypatch.setattr(arc, "ArcExperts", FakeExperts)
    original_read, original_finish = q5._read_back, q5._finish
    rc = main(["--model", "fake.gguf", "--device", "Arc", "--ids", "7",
               "--n-new", "2", "--hot-gb", "0", "--warmup", "1", "--runs", "1"])
    assert rc is None
    assert q5._read_back is original_read and q5._finish is original_finish
    assert closed == [True]
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert [row["legacy_finish"] for row in rows] == [True, False]
    assert all(row["run"] == 0 and row["tokens"] == [7, 8] for row in rows)
    assert all(row["token_s"] == [0.2] and row["median"] == 0.2 for row in rows)


def test_main_restores_the_hooks_when_generation_fails(monkeypatch):
    from qwen4_arc_finish_ab import main

    import kindi.intel_q5k as q5
    import kindi.qwen4exp_arc as arc
    import kindi.qwen4exp_ref as ref

    class FakeModel(object):
        L = 40

        def __init__(self, path):
            self.calls = 0

        def generate(self, ids, n):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("fake generation failure")
            return [7], 0.1, []

    closed = []

    class FakeExperts(object):
        def __init__(self, model, device_name=None, hot_gb=None, log=None):
            pass

        def stats(self):
            return {}

        def close(self):
            closed.append(True)

    monkeypatch.setattr(ref, "Model", FakeModel)
    monkeypatch.setattr(arc, "ArcExperts", FakeExperts)
    original_read, original_finish = q5._read_back, q5._finish
    with pytest.raises(RuntimeError, match="fake generation failure"):
        main(["--model", "fake.gguf", "--device", "Arc", "--ids", "7",
              "--n-new", "2", "--hot-gb", "0", "--warmup", "1", "--runs", "1"])
    assert q5._read_back is original_read and q5._finish is original_finish
    assert closed == [True]
