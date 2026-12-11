# SPDX-License-Identifier: AGPL-3.0-only
"""The Qwen4 Arc reference CLI: JSON on stdout, the hot-set line on stderr."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

import kindi

ROOT = Path(__file__).resolve().parents[1]


def _cli():
    path = ROOT / "tools" / "qwen4_arc_reference.py"
    spec = importlib.util.spec_from_file_location("qwen4_arc_reference_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_json_mode_writes_only_json_to_stdout_and_the_log_to_stderr(monkeypatch, capsys):
    mod = _cli()

    class FakeModel(object):
        L = 40

        def __init__(self, path):
            self.path = path

        def generate(self, ids, n):
            assert ids == [7]
            return [2], 0.1, [0.2]

    class FakeExperts(object):
        def __init__(self, model, device_name=None, hot_gb=None, log=None):
            assert device_name == "Arc" and hot_gb is None   # ArcExperts sizes it from the device
            assert callable(log)
            log("Qwen4 Arc experts: fake, hot set 10.0 GiB")

        def stats(self):
            return {"experts": 0, "bytes": 0}

        def close(self):
            pass

    fake_ref = types.ModuleType("kindi.qwen4exp_ref")
    fake_ref.Model = FakeModel
    monkeypatch.setitem(sys.modules, "kindi.qwen4exp_ref", fake_ref)
    # The CLI uses ``from kindi import qwen4exp_ref``, which reads the package
    # attribute.  A previous test may have bound the real module there, so patch
    # both places and keep this test independent of collection order.
    monkeypatch.setattr(kindi, "qwen4exp_ref", fake_ref, raising=False)
    monkeypatch.setattr("kindi.qwen4exp_arc.ArcExperts", FakeExperts)
    rc = mod.main(["--model", "fake.gguf", "--ids", "7", "--n-new", "1", "--json"])
    out, err = capsys.readouterr()
    assert rc == 0
    data = json.loads(out)
    assert data["tokens"] == [2] and data["layers"] == 40
    assert "hot set" in err and out.lstrip().startswith("{")


@pytest.mark.parametrize("extra", [
    ["--ids", "7", "--prompt", "text"],
    ["--ids", "7", "--n-new", "0"],
])
def test_invalid_arguments_are_refused_before_the_model_load(extra):
    """The reference CLI validates its input shape before it opens a 30 GiB shard."""
    with pytest.raises(SystemExit) as exc:
        _cli().main(["--model", "fake.gguf"] + extra)
    assert exc.value.code == 2
