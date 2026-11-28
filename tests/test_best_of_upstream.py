"""0.8.0 pieces a fork merge can lose silently: turbo's CLI entry points and the 2.5 27B MTP default.

`kindi/turbo.py` and `docs/TURBO.md` were merged, but nothing referenced either one: `kindi turbo`,
`serve --turbo` and the `turbo` config key were all unreachable (2026-11-28 best-of audit).
"""
import os
from types import SimpleNamespace

from kindi import __main__ as cli
from kindi import config, turbo

SPAWNED = ("KINDI_TURBO", "KINDI_SPEC", "KINDI_SPEC_K", "KINDI_MTP_HEAD", "KINDI_TC", "KINDI_FD", "KINDI_DEVICE")


def _no_env(monkeypatch):
    for k in SPAWNED:
        monkeypatch.delenv(k, raising=False)


def test_turbo_has_a_command_and_serve_takes_the_flags():
    p = cli._build_parser()
    assert p.parse_args(["turbo"]).cmd == "turbo"
    a = p.parse_args(["serve", "--turbo", "--explain"])
    assert a.turbo and a.explain


def test_cmd_turbo_prints_the_table(capsys):
    assert cli.cmd_turbo(config.Config(), None) == 0
    out = capsys.readouterr().out
    assert "KINDI_SPLIT_CARD" in out and "96.0" in out       # the measured speed, not a promise


def test_serve_turbo_sets_the_environment_and_still_serves(monkeypatch):
    _no_env(monkeypatch)
    ran = []
    monkeypatch.setattr(cli, "_require_pack", lambda cfg: None)
    monkeypatch.setattr(cli, "_setup_gpu_env", lambda cfg: None)
    monkeypatch.setattr("kindi.server.serve", lambda cfg, log=print: ran.append(cfg))
    cfg = {"slots": "1", "turbo": "1"}
    assert cli.cmd_serve(cfg, SimpleNamespace(slots=None, turbo=True, explain=False)) == 0
    assert os.environ["KINDI_TURBO"] == "1"
    assert ran == [cfg]


def test_serve_explain_prints_and_exits_without_touching_the_environment(monkeypatch, capsys):
    _no_env(monkeypatch)
    monkeypatch.setattr(cli, "_require_pack", lambda cfg: None)
    monkeypatch.setattr(cli, "_setup_gpu_env", lambda cfg: None)
    assert cli.cmd_serve({"slots": "1", "turbo": "1"},
                         SimpleNamespace(slots=None, turbo=True, explain=True)) == 0
    assert "KINDI_SPLIT_CARD" in capsys.readouterr().out
    assert "KINDI_TURBO" not in os.environ


def test_turbo_is_a_config_key(monkeypatch, tmp_path):
    _no_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    p = tmp_path / "kindi.conf"
    p.write_text("[kindi]\nturbo = true\n", encoding="utf-8")
    cfg = config.load(explicit=str(p))
    assert str(cfg["turbo"]) == "true" and turbo.active(cfg)


def test_bonsai25_mtp_is_on_by_default_when_the_head_is_in_the_pack(monkeypatch, tmp_path):
    _no_env(monkeypatch)
    head = tmp_path / config.BONSAI25_HEAD
    head.write_bytes(b"")
    monkeypatch.setattr(config, "_sm_major", lambda: 8)
    config._bonsai25_mtp({"pack": str(tmp_path), "model_name": "bonsai2.5-27b"})
    assert os.environ["KINDI_SPEC"] == "mtp" and os.environ["KINDI_SPEC_K"] == "2"
    assert os.environ["KINDI_TC"] == "1" and os.environ["KINDI_MTP_HEAD"] == str(head)


def test_bonsai25_mtp_keeps_an_explicit_choice_and_skips_what_it_cannot_use(monkeypatch, tmp_path):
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
