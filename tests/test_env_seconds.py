# SPDX-License-Identifier: AGPL-3.0-only
"""`config.env_seconds`: the servers' seconds knobs name themselves and refuse a value that is not a period.

The 2026-11-29 17:36 review flagged `KINDI_KEEPALIVE_S` as unbounded. Reproduced before the change:
`float(os.environ.get("KINDI_KEEPALIVE_S", "10"))` raised `could not convert string to float: 'abc'`
at import (no variable name) and accepted `0`, which `relay_sse` uses as its `asyncio.wait_for`
timeout - a zero timeout is a stream that emits keepalive comments in a loop instead of after 10 s.
Both servers carried their own copy of that line; the maximum is now bounded through the same
helper.
"""
import os
import subprocess
import sys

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


def test_the_keepalive_ceiling_is_refused(monkeypatch):
    monkeypatch.setenv("KINDI_KEEPALIVE_S", str(config.KEEPALIVE_MAX_S + 1))
    with pytest.raises(ValueError, match="must be at most 3600 seconds"):
        config.env_seconds("KINDI_KEEPALIVE_S", 10.0, maximum=config.KEEPALIVE_MAX_S)
    monkeypatch.setenv("KINDI_KEEPALIVE_S", str(config.KEEPALIVE_MAX_S))
    assert config.env_seconds("KINDI_KEEPALIVE_S", 10.0,
                              maximum=config.KEEPALIVE_MAX_S) == config.KEEPALIVE_MAX_S


def test_the_default_is_bounded_too(monkeypatch):
    monkeypatch.delenv("KINDI_KEEPALIVE_S", raising=False)
    with pytest.raises(ValueError, match="must be at most 3600 seconds"):
        config.env_seconds("KINDI_KEEPALIVE_S", config.KEEPALIVE_MAX_S + 1,
                           maximum=config.KEEPALIVE_MAX_S)


def test_both_servers_share_the_default():
    from kindi import dsv41_server, server

    assert server.KEEPALIVE_S == dsv41_server.KEEPALIVE_S == 10.0
    assert server.config.KEEPALIVE_MAX_S == dsv41_server.config.KEEPALIVE_MAX_S == 3600.0


@pytest.mark.parametrize("module", ["kindi.server", "kindi.dsv41_server"])
def test_both_servers_import_at_the_ceiling(module):
    env = dict(os.environ, KINDI_KEEPALIVE_S="3600")
    proc = subprocess.run([sys.executable, "-c", "import %s as m; print(m.KEEPALIVE_S)" % module],
                          env=env, capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "3600.0"


@pytest.mark.parametrize("module", ["kindi.server", "kindi.dsv41_server"])
@pytest.mark.parametrize("value", ["3601", "abc"])
def test_a_bad_keepalive_exits_both_servers_cleanly(module, value):
    env = dict(os.environ, KINDI_KEEPALIVE_S=value)
    proc = subprocess.run([sys.executable, "-c", "import %s" % module],
                          env=env, capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr
    assert "KINDI_KEEPALIVE_S" in proc.stderr
    assert ("must be at most 3600" if value == "3601" else "must be a number") in proc.stderr
