"""`kindi plan --device intel`: capacity estimate against the Arc's probed memory.

The fake pack carries only the manifest and the two tensor indexes the planners
read, so any weight-file access would fail with a missing-file error instead of
passing. The caps probe is faked: no OpenCL loader or GPU is needed.
"""
import json
import types

import pytest

from kindi import plan as _plan
from kindi.intel_gate import SERVER_27B_SOURCE_SHA256

ARC_MIB = 15932


def make_pack(tmp_path, *, layers=4, width=None, model="fake"):
    pack = tmp_path / "pack"
    pack.mkdir()
    dims = {"layers": layers, "full_attention_interval": 2, "kv_heads": 2,
            "head_dim": 16, "state_size": 4, "gdn_inner": 8, "groups": 2}
    if width is not None:
        dims["width"] = width
    man = {"model": model, "backend": "kindi", "dimensions": dims,
           "source_sha256": (SERVER_27B_SOURCE_SHA256 if model == "Ternary-Bonsai-2.5-27B" else "x"),
           "f32_bytes": 0, "head": "token_embd.weight"}
    (pack / "kindi_pack.json").write_text(json.dumps(man))
    tensors = {}
    for il in range(layers):
        tensors["blk.%d.w" % il] = {"rows": 16, "ne0": 128}
    (pack / "bcodes_index.json").write_text(json.dumps({"tensors": tensors}))
    (pack / "index.json").write_text(json.dumps({"tensors": {"token_embd.weight":
                                                            {"nfloats": 128}}}))
    return pack


def _fake_caps(monkeypatch, mib=ARC_MIB, result="pass"):
    import kindi.intel_caps as caps

    def fake(**kwargs):
        return {"result": result,
                "device": {"name": "Intel(R) Arc(TM) A770 Graphics",
                           "global_mem_mib": mib}}

    monkeypatch.setattr(caps, "run_probe", fake)


def _namespace(**over):
    args = {"tandem_cpu_layers": None, "tandem": None, "tandem_gpu": None,
            "vram_budget_mib": None, "vram_reserve_mib": None, "portfolio": False,
            "io_report": None, "assume_vram_gib": None, "assume_ram_gib": 4,
            "assume_cores": 2, "device": "intel", "usage": None, "moe_cache_mib": None,
            "dcache": None, "moe_chunk": None, "moe_lane": None, "json": None}
    args.update(over)
    return types.SimpleNamespace(**args)


def test_describe_plans_against_the_arc_without_cuda(tmp_path, monkeypatch):
    pack = make_pack(tmp_path)
    _fake_caps(monkeypatch)
    monkeypatch.setattr(_plan, "_free_vram_gib", lambda: None)
    rep = _plan.describe(str(pack), 256, "auto", device="intel")
    assert rep["fit"] is True
    assert rep["cpu_layers"] == []
    assert "Intel" in dict(rep["lines"])["vram"]
    assert "intel-step" in rep["command"]
    assert rep["owner"] in ("plan", "plain")


def test_describe_emits_a_runnable_arc_server_command_for_the_checked_27b(tmp_path, monkeypatch):
    pack = make_pack(tmp_path, layers=64, width=5120, model="Ternary-Bonsai-2.5-27B")
    _fake_caps(monkeypatch)
    monkeypatch.setattr(_plan, "_free_vram_gib", lambda: None)
    rep = _plan.describe(str(pack), 2048, "auto", device="intel")
    assert "KINDI_DEVICE=intel" in rep["command"]
    assert " serve" in rep["command"] and "--pack" in rep["command"]
    assert rep["command"].rstrip().endswith(" serve")   # no option after the subcommand
    argv = rep["command"].split(" && ", 1)[-1]
    assert argv.index("--pack") < argv.index("serve")
    assert str(pack) in argv


def test_describe_does_not_give_a_same_shaped_bonsai_2_27b_a_server_command(tmp_path, monkeypatch):
    pack = make_pack(tmp_path, layers=64, width=5120, model="Ternary-Bonsai-2-27B")
    _fake_caps(monkeypatch)
    monkeypatch.setattr(_plan, "_free_vram_gib", lambda: None)
    command = _plan.describe(str(pack), 2048, "auto", device="intel")["command"]
    assert "intel-step" in command and " serve" not in command


def test_describe_reports_honestly_when_no_intel_gpu(tmp_path, monkeypatch):
    pack = make_pack(tmp_path)
    _fake_caps(monkeypatch, result="fail")
    monkeypatch.setattr(_plan, "_free_vram_gib", lambda: None)
    rep = _plan.describe(str(pack), 256, "auto", device="intel")
    assert rep["fit"] is None and rep["cpu_layers"] is None
    assert "no Intel GPU" in dict(rep["lines"])["vram"]


def test_describe_survives_a_missing_opencl_loader(tmp_path, monkeypatch):
    import kindi.intel_caps as caps

    def boom(**kwargs):
        raise OSError("no loader")

    pack = make_pack(tmp_path)
    monkeypatch.setattr(caps, "run_probe", boom)
    monkeypatch.setattr(_plan, "_free_vram_gib", lambda: None)
    rep = _plan.describe(str(pack), 256, "auto", device="intel")
    assert rep["fit"] is None


def test_describe_refuses_assume_with_intel(tmp_path, monkeypatch):
    pack = make_pack(tmp_path)
    _fake_caps(monkeypatch)
    with pytest.raises(SystemExit, match="drop --assume-vram-gib"):
        _plan.describe(str(pack), 256, "auto", device="intel", assume_vram_gib=8)


def test_describe_refuses_an_unknown_device(tmp_path):
    pack = make_pack(tmp_path)
    with pytest.raises(SystemExit, match="must be auto or intel"):
        _plan.describe(str(pack), 256, "auto", device="cuda")


def test_portfolio_refuses_intel(tmp_path, monkeypatch):
    pack = make_pack(tmp_path)
    _fake_caps(monkeypatch)
    with pytest.raises(SystemExit, match="drop it for"):
        _plan.portfolio(str(pack), 256, device="intel")


def test_the_real_cli_honors_a_global_ctx_for_plan(tmp_path, monkeypatch, capsys):
    """The plan subparser's own `--ctx` used to shadow the global one with None, so
    `kindi --pack P --ctx N plan` silently planned at the default context."""
    from kindi import __main__ as cli

    pack = make_pack(tmp_path)
    _fake_caps(monkeypatch)
    monkeypatch.setattr(_plan, "_free_vram_gib", lambda: None)
    conf = tmp_path / "kindi.conf"
    conf.write_text("[kindi]\n", encoding="utf-8")
    monkeypatch.setenv("KINDI_CONFIG", str(conf))
    assert cli.main(["--pack", pack.as_posix(), "--ctx", "8192",
                     "plan", "--device", "intel"]) == 0
    assert "8192 tokens requested" in capsys.readouterr().out


def test_the_real_cli_honors_a_plan_level_ctx(tmp_path, monkeypatch, capsys):
    from kindi import __main__ as cli

    pack = make_pack(tmp_path)
    _fake_caps(monkeypatch)
    monkeypatch.setattr(_plan, "_free_vram_gib", lambda: None)
    conf = tmp_path / "kindi.conf"
    conf.write_text("[kindi]\n", encoding="utf-8")
    monkeypatch.setenv("KINDI_CONFIG", str(conf))
    assert cli.main(["--pack", pack.as_posix(),
                     "plan", "--ctx", "4096", "--device", "intel"]) == 0
    assert "4096 tokens requested" in capsys.readouterr().out


def test_run_reports_an_arc_estimate_end_to_end(tmp_path, monkeypatch):
    pack = make_pack(tmp_path)
    _fake_caps(monkeypatch)
    monkeypatch.setattr(_plan, "_free_vram_gib", lambda: None)
    cfg = {"pack": str(pack), "ctx": 256}
    lines = []
    assert _plan.run(cfg, _namespace(), log=lines.append) == 0
    text = "\n".join(lines)
    assert "Intel" in text
    assert "n/a on Arc" in text
    assert "intel-step" in text
