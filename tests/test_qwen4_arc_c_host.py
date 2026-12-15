# SPDX-License-Identifier: AGPL-3.0-only
"""The benchmark CLI's run loop and arm selection, driven with stub engines (no model, no device).

The single-arm modes route through the A/B ordering in ``main``; a wrong key there makes the default
``--dense off`` invocation raise ``KeyError`` after the model load, which no device test can see.  These
stubs also pin the teardown order: the C callback is detached before the device buffers are closed.
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from kindi import qwen4exp_arc, qwen4moe_c  # noqa: E402

TOOLS = os.path.join(HERE, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import qwen4_arc_c_host as tool  # noqa: E402

EVENTS = []


class StubModel(object):
    nl, bytes, has_mtp = 2, 1_000_000, True

    def __init__(self, *a, **k):
        pass

    def close(self):
        EVENTS.append(("model close", None))

    def set_experts_hook(self, fn, name=None):
        EVENTS.append(("experts", name))

    def set_dense_hook(self, fn, name=None):
        EVENTS.append(("dense", name))

    def set_head_hook(self, fn, name=None):
        EVENTS.append(("head", name))

    def generate(self, ids, n):
        return [7, 8][:n], 0.25, [0.4] * (n - 1)

    def forward(self, ids):
        logits = np.zeros(256, np.float32)
        logits[7] = 1.0
        return logits

    def generate_spec(self, ids, n, k=2):
        EVENTS.append(("spec", k))
        return [7, 8][:n], 0.25, [0.4] * (n - 1), {"passes": 1, "drafted": k, "accepted": 1,
                                                  "draft_s": 0.01, "verify_s": 0.3, "rollback_s": 0.001}

    def reset(self):
        pass

    def stats(self):
        return {"threads": 1}

    def prof(self):
        return {k: 0.0 for k in ("mixers", "gdn", "attention", "router+shared", "experts", "embed+head", "ple", "gdn_recur")}


class StubExperts(object):
    def __init__(self, model, device_name=None, hot_gb=None, log=None):
        self.q5 = type("Q5", (), {"device_name": "stub Arc"})()

    def forward(self, layer, x, ids, w):
        raise AssertionError("the stub never forwards")

    def stats(self):
        return {"device": "stub Arc", "hot_gb": 0.0, "hot_auto": False, "experts": 0,
                "bytes": 0, "hits": 0, "misses": 0, "uploads": 0, "evictions": 0,
                "oom_fallbacks": 0}

    def close(self):
        EVENTS.append(("experts close", None))


class StubDense(object):
    def __init__(self, model, device_name=None, device=0, log=None):
        self.calls, self.seconds, self.tokens = 0, 0.0, 0

    def stats(self):
        return {"device": "stub Arc", "bytes": 1, "calls": 0, "tokens": 0, "seconds": 0.0}

    def close(self):
        EVENTS.append(("dense close", None))


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    EVENTS.clear()
    monkeypatch.setattr(qwen4moe_c, "Model", StubModel)
    monkeypatch.setattr(qwen4exp_arc, "ArcExperts", StubExperts)
    from kindi import qwen4arc_dense
    monkeypatch.setattr(qwen4arc_dense, "ArcDense", StubDense)


def run(capsys, *args):
    code = tool.main(["--model", "stub.gguf", "--ids", "1,2,3", *args])
    assert code == 0
    return json.loads(capsys.readouterr().out)


def test_the_default_dense_off_run_does_not_route_through_the_ab_arm(capsys):
    result = run(capsys, "--n-new", "2", "--runs", "2", "--json")
    assert len(result["runs"]) == 2
    assert result["tokens"] == [7, 8]
    assert result["decode_tok_s"] == pytest.approx(2.5)
    assert "dense" not in result and "ab" not in result
    assert ("dense", None) in EVENTS                    # never attached


def test_the_default_text_summary_prints_the_hot_set(capsys):
    """The no---json path is the tool's default: it names the chosen budget from the result."""
    code = tool.main(["--model", "stub.gguf", "--ids", "1,2,3", "--n-new", "1", "--runs", "1"])
    assert code == 0
    out = capsys.readouterr().out
    assert "hot set 0.0 GiB" in out
    assert "decode - (median of 1 runs)" in out        # a one-token run has no decode interval


def test_dense_on_with_a_warm_up_measures_the_arc_arm_every_run(capsys):
    result = run(capsys, "--n-new", "2", "--warmup", "1", "--runs", "2", "--dense", "on", "--json")
    assert len(result["runs"]) == 2
    assert result["dense"]["device"] == "stub Arc"
    assert ("dense", "Arc dense") in EVENTS
    assert EVENTS.index(("dense", None)) < EVENTS.index(("dense close", None))
    assert EVENTS.index(("experts close", None)) < EVENTS.index(("model close", None))


def test_the_ab_mode_reports_both_arms_and_the_same_tokens(capsys):
    result = run(capsys, "--n-new", "2", "--warmup", "1", "--runs", "2", "--dense", "ab", "--json")
    assert result["ab_same_tokens"] is True
    assert result["ab"]["arc"]["decode_tok_s"] == pytest.approx(2.5)
    assert result["ab"]["host"]["decode_tok_s"] == pytest.approx(2.5)
    assert len(result["ab"]["arc"]["runs"]) == 2 and len(result["ab"]["host"]["runs"]) == 2
    assert len(result["runs"]) == 2                     # the primary arm is the card


def test_the_loop_ab_measures_both_step_loops(capsys):
    result = run(capsys, "--n-new", "2", "--warmup", "1", "--runs", "2", "--loop", "ab", "--json")
    assert set(result["ab"]) == {"c", "python"}
    assert result["loop"] == "ab"
    assert result["ab"]["c"]["tokens"] == [7, 8]                # the engine's C loop (stub)
    assert result["ab"]["python"]["tokens"] == [7, 7]           # forward + argmax per token
    assert result["ab_same_tokens"] is False
    assert len(result["ab"]["python"]["runs"][0]["token_s"]) == 1
    assert result["runs"] == result["ab"]["c"]["runs"]         # the primary arm is the C loop


def test_the_python_loop_can_be_selected_alone(capsys):
    result = run(capsys, "--n-new", "3", "--runs", "1", "--loop", "python", "--json")
    assert result["tokens"] == [7, 7, 7]
    assert "ab" not in result


def test_the_dense_ab_honours_a_python_loop_choice(capsys):
    result = run(capsys, "--n-new", "2", "--runs", "1", "--dense", "ab", "--loop", "python", "--json")
    assert result["loop"] == "python"
    assert result["ab"]["arc"]["tokens"] == [7, 7]      # forward + argmax, not the C loop
    assert result["ab"]["host"]["tokens"] == [7, 7]


def test_two_ab_axes_are_refused():
    with pytest.raises(SystemExit):
        tool.main(["--model", "stub.gguf", "--ids", "1", "--dense", "ab", "--loop", "ab", "--json"])


def test_spec_ab_measures_the_plain_loop_against_drafts(capsys):
    result = run(capsys, "--n-new", "2", "--warmup", "1", "--runs", "2", "--spec", "ab", "--json")
    assert set(result["ab"]) == {"plain", "spec"}
    assert result["ab_same_tokens"] is True
    assert result["ab"]["spec"]["decode_tok_s"] == pytest.approx(2.5)
    assert result["spec"]["k"] == 2 and result["spec"]["stats"]["drafted"] == 2
    assert ("spec", 2) in EVENTS


def test_spec_can_be_a_single_arm_with_another_k(capsys):
    result = run(capsys, "--n-new", "2", "--runs", "1", "--spec", "3", "--json")
    assert result["spec"]["k"] == 3 and ("spec", 3) in EVENTS
    assert result["tokens"] == [7, 8] and "ab" not in result


def test_head_ab_measures_the_card_head_and_cleans_it_up(capsys, monkeypatch):
    from kindi import qwen4arc_head

    class StubHead(object):
        def __init__(self, model, device_name=None, log=None):
            pass

        def __call__(self, nt, xp, logitsp):
            return True

        def stats(self):
            return {"device": "stub Arc", "calls": 0}

        def close(self):
            EVENTS.append(("head close", None))

    monkeypatch.setattr(qwen4arc_head, "ArcHead", StubHead)
    result = run(capsys, "--n-new", "2", "--warmup", "1", "--runs", "2", "--head", "ab", "--json")
    assert set(result["ab"]) == {"head", "hosthead"}
    assert result["ab_same_tokens"] is True
    assert ("head", "Arc head") in EVENTS and ("head", None) in EVENTS
    assert ("head close", None) in EVENTS
    assert result["head"] == "ab" and result["server_head"]["device"] == "stub Arc"


def test_head_is_refused_with_another_ab_axis():
    with pytest.raises(SystemExit):
        tool.main(["--model", "stub.gguf", "--ids", "1", "--head", "ab", "--batch", "ab", "--json"])


def test_spec_is_refused_with_another_ab_axis_or_without_the_head(monkeypatch):
    with pytest.raises(SystemExit):
        tool.main(["--model", "stub.gguf", "--ids", "1", "--spec", "ab", "--loop", "ab", "--json"])
    with pytest.raises(SystemExit):
        tool.main(["--model", "stub.gguf", "--ids", "1", "--spec", "1", "--dense", "ab", "--json"])
    monkeypatch.setattr(qwen4moe_c, "Model", type("NoHead", (StubModel,), {"has_mtp": False}))
    with pytest.raises(SystemExit):
        tool.main(["--model", "stub.gguf", "--ids", "1", "--spec", "2", "--json"])


def test_a_failed_dense_construction_still_closes_the_experts(capsys, monkeypatch):
    from kindi import qwen4arc_dense

    def boom(*a, **k):
        raise RuntimeError("no device")

    monkeypatch.setattr(qwen4arc_dense, "ArcDense", boom)
    with pytest.raises(RuntimeError, match="no device"):
        tool.main(["--model", "stub.gguf", "--ids", "1", "--n-new", "1", "--dense", "on", "--json"])
    assert ("experts close", None) in EVENTS


def test_a_failed_experts_construction_still_closes_the_model(capsys, monkeypatch):
    from kindi import qwen4exp_arc

    def boom(*a, **k):
        raise RuntimeError("no device")

    monkeypatch.setattr(qwen4exp_arc, "ArcExperts", boom)
    with pytest.raises(RuntimeError, match="no device"):
        tool.main(["--model", "stub.gguf", "--ids", "1", "--n-new", "1", "--json"])
    assert ("model close", None) in EVENTS
