# SPDX-License-Identifier: AGPL-3.0-only
"""`config.env_seconds`: the servers' seconds knobs name themselves and refuse a value that is not a period.

The 2026-11-29 17:36 review flagged `KINDI_KEEPALIVE_S` as unbounded. Reproduced before the change:
`float(os.environ.get("KINDI_KEEPALIVE_S", "10"))` raised `could not convert string to float: 'abc'`
at import (no variable name) and accepted `0`, which `relay_sse` uses as its `asyncio.wait_for`
timeout - a zero timeout is a stream that emits keepalive comments in a loop instead of after 10 s.
Both servers carried their own copy of that line.
"""
import pytest

from kindi import config


def test_unset_and_empty_mean_the_default(monkeypatch):
    monkeypatch.delenv("KINDI_KEEPALIVE_S", raising=False)
    assert config.env_seconds("KINDI_KEEPALIVE_S", 10.0) == 10.0
    monkeypatch.setenv("KINDI_KEEPALIVE_S", "")
    assert config.env_seconds("KINDI_KEEPALIVE_S", 10.0) == 10.0
    monkeypatch.setenv("KINDI_KEEPALIVE_S", "   ")
    assert config.env_seconds("KINDI_KEEPALIVE_S", 10.0) == 10.0


def test_a_positive_number_is_taken_as_written(monkeypatch):
    monkeypatch.setenv("KINDI_KEEPALIVE_S", "0.25")
    assert config.env_seconds("KINDI_KEEPALIVE_S", 10.0) == 0.25


def test_a_bad_value_names_the_variable(monkeypatch):
    monkeypatch.setenv("KINDI_KEEPALIVE_S", "abc")
    with pytest.raises(ValueError, match="KINDI_KEEPALIVE_S must be a number of seconds"):
        config.env_seconds("KINDI_KEEPALIVE_S", 10.0)


@pytest.mark.parametrize("value", ["0", "-1", "-0.5"])
def test_a_non_positive_value_is_refused(monkeypatch, value):
    monkeypatch.setenv("KINDI_KEEPALIVE_S", value)
    with pytest.raises(ValueError, match="must be greater than 0 seconds"):
        config.env_seconds("KINDI_KEEPALIVE_S", 10.0)


def test_both_servers_read_through_the_helper():
    """One parser, not two copies: the 17:36 report found the same unchecked line in each server."""
    import inspect

    from kindi import dsv41_server, server

    for module in (server, dsv41_server):
        source = inspect.getsource(module)
        assert 'KINDI_KEEPALIVE_S", 10.0' in source
        assert 'float(os.environ.get("KINDI_KEEPALIVE_S"' not in source
    assert server.KEEPALIVE_S == dsv41_server.KEEPALIVE_S == 10.0
