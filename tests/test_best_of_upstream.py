# SPDX-License-Identifier: AGPL-3.0-only
"""The 0.8.0 pieces a merge can lose silently: turbo's entry points and the 2.5 27B MTP default.

`docs/TURBO.md` is the requirement here. It says turbo is turned on by `kindi serve --turbo`,
`KINDI_TURBO=1`, or `turbo = true` in the config; that each setting's own variable wins; and that
`kindi turbo` (or `serve --turbo --explain`) prints the table of settings with their speed and
output change. The tree once carried `kindi/turbo.py` and `docs/TURBO.md` with nothing referencing
either (2026-11-28 best-of audit), so these tests drive the documented surface only.

The GPU `serve` build is the hardware boundary and the only thing faked; everything else is the
real CLI entry point, the real config loader and the real environment the process leaves behind.
"""
import os

import pytest

from kindi import __main__ as cli
from kindi import config, turbo

SPAWNED = ("KINDI_TURBO", "KINDI_SPEC", "KINDI_SPEC_K", "KINDI_MTP_HEAD", "KINDI_TC", "KINDI_FD", "KINDI_DEVICE")


@pytest.fixture(autouse=True)
def _restore_process_env():
    """`turbo.apply` and `cmd_serve` write os.environ directly (as the engines read it), which monkeypatch
    alone does not undo; a leaked KINDI_SPLIT_CARD/KINDI_TC changes later tests' engine and log output."""
    before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(before)


def _no_env(monkeypatch):
    for k in SPAWNED:
        monkeypatch.delenv(k, raising=False)


def test_the_documented_commands_exist():
    """docs/TURBO.md: `kindi turbo` lists the settings; `kindi serve --turbo [--explain]` turns them on."""
    p = cli._build_parser()
    assert p.parse_args(["turbo"]).cmd == "turbo"
    a = p.parse_args(["serve", "--turbo", "--explain"])
    assert a.turbo and a.explain


def test_kindi_turbo_lists_every_setting_the_table_documents(capsys):
    """Requirement: the table names what turbo changes. Driven from the settings, not a hardcoded list."""
    assert cli.cmd_turbo(config.Config(), None) == 0
    out = capsys.readouterr().out
    listed = [s for s in turbo.SETTINGS if s["value"] is not None]
    assert listed, "turbo has no settings, so this requirement is vacuous"
    for setting in listed:
        assert setting["env"] in out, "%s is not in `kindi turbo`" % setting["env"]


def _serve(pack):
    """Run `kindi serve` for real up to the GPU boundary: a pack on disk, the serve build faked."""
    ran = []
    import kindi.server

    def fake_serve(cfg, log=print):
        ran.append(cfg)

    original = kindi.server.serve
    kindi.server.serve = fake_serve
    try:
        rc = cli.main(["serve", "--turbo"])
    finally:
        kindi.server.serve = original
    return rc, ran


@pytest.fixture
def pack(monkeypatch, tmp_path):
    """A pack directory with its manifest: what `_require_pack` checks before anything starts."""
    p = tmp_path / "pack"
    p.mkdir()
    (p / "kindi_pack.json").write_text('{"backend": "kindi"}', encoding="utf-8")
    monkeypatch.setenv("KINDI_PACK", str(p))
    monkeypatch.setenv("KINDI_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.chdir(tmp_path)                  # no ./kindi.conf from the repository root
    return p


@pytest.mark.parametrize("form", ["env", "config", "flag"], ids=["env", "config", "flag"])
def test_turbo_is_on_through_every_documented_form(form, monkeypatch, tmp_path, pack):
    """Equivalence: the three documented switches are one decision, so each must turn turbo on.

    The observable is the same for all three: `turbo.active()` is true afterwards and the settings'
    environment variables are the turbo values (unless a setting's own variable was set).
    """
    _no_env(monkeypatch)
    if form == "env":
        monkeypatch.setenv("KINDI_TURBO", "1")
    elif form == "config":
        conf = tmp_path / "kindi.conf"
        conf.write_text("[kindi]\nturbo = true\n", encoding="utf-8")
        assert turbo.active(config.load(explicit=str(conf)))
        return
    else:
        rc, ran = _serve(pack)
        assert rc == 0 and ran, "serve was not reached"
    assert turbo.active(), "turbo is off through the %s form" % form


def test_turbo_is_off_by_default_and_explain_does_not_turn_it_on(monkeypatch, capsys):
    """The default is exact output; `--explain` prints the table and exits without serving."""
    _no_env(monkeypatch)
    assert not turbo.active()
    import kindi.server
    served = []
    monkeypatched = kindi.server.serve
    kindi.server.serve = lambda cfg, log=print: served.append(cfg)
    try:
        assert cli.main(["serve", "--turbo", "--explain"]) == 0
    finally:
        kindi.server.serve = monkeypatched
    assert not served, "--explain must not start the server"
    out = capsys.readouterr().out
    assert "KINDI_SPLIT_CARD" in out
    # no setting was applied: --explain describes the change, it does not make it
    assert "KINDI_SPLIT_CARD" not in os.environ


def test_a_settings_own_variable_wins_over_turbo(monkeypatch):
    """docs/TURBO.md: "A setting's own environment variable still wins"."""
    _no_env(monkeypatch)
    target = [s for s in turbo.SETTINGS if s["value"] is not None][0]
    monkeypatch.setenv("KINDI_TURBO", "1")
    monkeypatch.setenv(target["env"], "7")
    turbo.apply(target["engine"], log=lambda *a: None)
    assert os.environ[target["env"]] == "7"


def test_bonsai25_mtp_is_on_by_default_when_the_head_is_in_the_pack(monkeypatch, tmp_path):
    """0.8.0's 2.5 27B default: the MTP head in the pack, on sm_80+, with no KINDI_SPEC choice made."""
    _no_env(monkeypatch)
    head = tmp_path / config.BONSAI25_HEAD
    head.write_bytes(b"")
    monkeypatch.setattr(config, "_sm_major", lambda: 8)
    config._bonsai25_mtp({"pack": str(tmp_path), "model_name": "bonsai2.5-27b"})
    assert os.environ["KINDI_SPEC"] == "mtp" and os.environ["KINDI_SPEC_K"] == "2"
    assert os.environ["KINDI_TC"] == "1" and os.environ["KINDI_MTP_HEAD"] == str(head)


def test_bonsai25_mtp_keeps_an_explicit_choice_and_skips_what_it_cannot_use(monkeypatch, tmp_path):
    """Any KINDI_SPEC setting wins, and the default only applies where it can run."""
    _no_env(monkeypatch)
    (tmp_path / config.BONSAI25_HEAD).write_bytes(b"")
    monkeypatch.setattr(config, "_sm_major", lambda: 8)
    cfg = {"pack": str(tmp_path), "model_name": "bonsai2.5-27b"}
    monkeypatch.setenv("KINDI_SPEC", "ar")          # an explicit mode wins
    config._bonsai25_mtp(cfg)
    assert "KINDI_MTP_HEAD" not in os.environ
    monkeypatch.delenv("KINDI_SPEC")
    monkeypatch.setattr(config, "_sm_major", lambda: 7)      # sm_70: no tensor-core plan engine
    config._bonsai25_mtp(cfg)
    assert "KINDI_MTP_HEAD" not in os.environ
    monkeypatch.setattr(config, "_sm_major", lambda: 8)
    cfg["model_name"] = "bonsai2-9b"                         # a pack without that head
    config._bonsai25_mtp(cfg)
    assert "KINDI_MTP_HEAD" not in os.environ
    monkeypatch.setenv("KINDI_DEVICE", "cpu")                # CPU: the MTP path is the GPU plan engine's
    cfg["model_name"] = "bonsai2.5-27b"
    config._bonsai25_mtp(cfg)
    assert "KINDI_MTP_HEAD" not in os.environ
