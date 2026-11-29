"""A bad `KINDI_SPEC_K` must name itself instead of raising a bare int() ValueError.

Second review pass, `docs/development/AUDIT-TRIAGE-20261128.md`: `spec.py:1455` did
`int(os.environ.get("KINDI_SPEC_K", ...))`, so `KINDI_SPEC_K=abc` surfaced as
`invalid literal for int() with base 10: 'abc'` from inside a request - the variable's name
appeared only in the config docs. `_env_int` now names the variable and the value, in the
CLI's own words.
"""
import types

import pytest

from kindi import spec


def test_env_int_reads_the_default_and_the_value(monkeypatch):
    monkeypatch.delenv("KINDI_SPEC_K", raising=False)
    assert spec._env_int("KINDI_SPEC_K", 4) == 4
    monkeypatch.setenv("KINDI_SPEC_K", "")
    assert spec._env_int("KINDI_SPEC_K", 4) == 4          # an empty export is unset, not an error
    monkeypatch.setenv("KINDI_SPEC_K", "2")
    assert spec._env_int("KINDI_SPEC_K", 4) == 2


def test_env_int_names_a_bad_value(monkeypatch):
    monkeypatch.setenv("KINDI_SPEC_K", "abc")
    with pytest.raises(SystemExit) as e:
        spec._env_int("KINDI_SPEC_K", 4)
    assert "KINDI_SPEC_K must be an integer" in str(e.value)
    assert "'abc'" in str(e.value)


def test_spec_begin_refuses_a_bad_spec_k_by_name(monkeypatch):
    """The reachable path: everything before the k read is stubbed, the parse is not."""
    monkeypatch.setattr(spec, "resolve_mode", lambda eng, requested, greedy: ("mtp", None))
    monkeypatch.setenv("KINDI_SPEC", "mtp")
    monkeypatch.setenv("KINDI_SPEC_K", "four")
    eng = types.SimpleNamespace(W=1)
    with pytest.raises(SystemExit, match="KINDI_SPEC_K must be an integer"):
        spec.spec_begin(eng, greedy=True)


def test_spec_begin_keeps_the_mtp_default(monkeypatch):
    """k=1 for the MTP head is a measured default (docs/claims), so the typed parse keeps it."""
    monkeypatch.setattr(spec, "resolve_mode", lambda eng, requested, greedy: ("mtp", None))
    monkeypatch.delenv("KINDI_SPEC_K", raising=False)
    monkeypatch.setenv("KINDI_SPEC", "mtp")
    eng = types.SimpleNamespace(W=1)
    spec.spec_begin(eng, greedy=True)
    assert eng.spec_k == 1
