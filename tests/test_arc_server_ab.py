"""The Arc server harness must report the engine's own split choice."""

import types

from tools.arc_server_ab import _engine_split


def _app(report):
    if report is None:
        eng = types.SimpleNamespace()
    else:
        eng = types.SimpleNamespace(report=report)
    kindi = types.SimpleNamespace(eng=eng)
    return types.SimpleNamespace(state=types.SimpleNamespace(kindi=kindi))


def test_engine_split_reads_the_resolved_k_and_calls():
    app = _app({"attn_split": 4, "attn_split_auto": True, "attn_split_calls": 19192,
                "device": {"name": "Arc"}})
    assert _engine_split(app) == {
        "attn_split": 4, "attn_split_auto": True, "attn_split_calls": 19192}


def test_engine_split_is_none_off_the_arc_path():
    assert _engine_split(_app(None)) is None
    assert _engine_split(object()) is None
