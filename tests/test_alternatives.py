"""The 0.8.0 merge's alternatives stay selectable, and the two sides are measured against each other.

`kindi/alternatives.py` is the registry; `tools/alternatives_ab.py` is the harness. These tests pin
three things a "best of both" claim needs: the default never moves off the fork's implementation, the
other option is actually wired to a different implementation (and that implementation's kernel files
exist), and the admission policies agree on the decision even where their timing detail differs.
"""
import importlib.util
import os
from pathlib import Path

import pytest

from kindi import admission, alternatives, server, spec, tc, tc_turing, tc_turing_upstream

ROOT = Path(__file__).resolve().parents[1]


def _tool(name):
    path = ROOT / "tools" / ("%s.py" % name)
    spec_ = importlib.util.spec_from_file_location("tools_" + name, path)
    mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mod)
    return mod


def test_the_defaults_stay_on_the_fork(monkeypatch):
    for name, env in (("turing", "KINDI_TURING_BACKEND"), ("admission", "KINDI_ADMISSION")):
        monkeypatch.delenv(env, raising=False)
        assert alternatives.choose(name) == alternatives.DECISIONS[name]["default"]


def test_a_selector_accepts_every_option_and_refuses_anything_else(monkeypatch):
    for name, d in alternatives.DECISIONS.items():
        for option in d["options"]:
            monkeypatch.setenv(d["env"], option)
            assert alternatives.choose(name) == option
        monkeypatch.setenv(d["env"], "nope")
        with pytest.raises(SystemExit, match=d["env"]):
            alternatives.choose(name)


def test_the_turing_alternatives_are_different_implementations_with_real_kernel_files():
    here = Path(spec.__file__).parent
    assert tc_turing.TURING and not tc_turing.B2
    assert (tc_turing.TC_SOURCE, tc_turing.TCA_SOURCE) == ("tc_turing.cu", "tca_turing.cu")
    assert tc_turing_upstream.TURING and tc_turing_upstream.B2
    assert (tc_turing_upstream.TC_SOURCE, tc_turing_upstream.TCA_SOURCE) == ("tc.cu", "tca.cu")
    assert tc_turing_upstream.TC_PREFIX.startswith("#define KINDI_TURING")
    for mod in (tc, tc_turing, tc_turing_upstream):
        for name in (mod.TC_SOURCE, mod.TCA_SOURCE):
            assert (here / name).is_file(), name
    assert tc_turing_upstream.NAMES == tc.NAMES and tc_turing.NAMES == tc.NAMES


def test_spec_picks_the_backend_the_selector_names(monkeypatch):
    monkeypatch.setattr(spec._tc, "supported", lambda card=None: False)
    monkeypatch.setattr(tc_turing, "supported", lambda card=None: True)
    monkeypatch.setattr(tc_turing_upstream, "supported", lambda card=None: True)
    monkeypatch.delenv("KINDI_TURING_BACKEND", raising=False)
    assert spec._tc_backend(0) is tc_turing
    monkeypatch.setenv("KINDI_TURING_BACKEND", "upstream")
    assert spec._turing_module() is tc_turing_upstream
    assert spec._tc_backend(0) is tc_turing_upstream


def test_the_admission_alternatives_agree_on_the_decision():
    par = _tool("alternatives_ab").admission_parity()
    assert par["gate"] == par["admission"] == (3, 2)
    allowed_ours = [ours == 0 for _i, ours, _theirs in par["rate"]]
    allowed_theirs = [theirs == 0 for _i, _ours, theirs in par["rate"]]
    assert allowed_ours == allowed_theirs == [True, True, False, False]
    # the time they ask the client to wait differs (fixed wall window vs sliding window); the decision does not
    assert all(theirs > 0 for _i, _ours, theirs in par["rate"][2:])


def test_the_upstream_middleware_is_still_the_reference_implementation():
    """Not wired into create_app: the fork's Gate owns slots and the SSE relay, and two layers enforcing
    the same caps would count one request twice. The module stays importable and documented as such."""
    assert admission.Admission.__module__ == "kindi.admission"
    assert "not wired into create_app" in admission.__doc__
    assert not hasattr(server, "admission_middleware")
