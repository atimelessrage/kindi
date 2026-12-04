# SPDX-License-Identifier: AGPL-3.0-only
"""The `_kindi_check` contract: every served generator backend returns the prompt ids.

`Kindi._check_prompt` consumes the generator's StopIteration value. Lightning and
Inkling returned no value, and Flash-Next's wrapper discarded its parent's, so
`/v1/tokenize`, `/v1/messages/count_tokens` and dry_run reported 0 tokens on
non-empty prompts. These fakes exercise each real generate() up to its check
return, without a GPU, pack or tokenizer.
"""
from types import SimpleNamespace

from kindi import lightning_gen
from kindi.gen_common import ContextOverflow
from kindi.inkling2_gen import InklingBackend
from kindi.qwen4exp_gen import FlashNextBackend


class _Tok(object):
    def encode(self, _text):
        return [1, 2, 3]


class _Eng(object):
    def __init__(self, ctx=8):
        self.ctx = ctx
        self.draft_on = False
        self.dstats = {}

    def end_drafted(self):
        return None


def _returned(gen):
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("the generator yielded a token during a prompt check")


def _lightning(ctx=8, monkeypatch=None):
    backend = lightning_gen.LightningBackend.__new__(lightning_gen.LightningBackend)
    backend.path, backend.tok, backend.eng = "model", _Tok(), _Eng(ctx)
    if monkeypatch is not None:
        monkeypatch.setattr("kindi.lightning_chat.render", lambda *a, **k: "rendered")
    return backend


def test_lightning_check_returns_its_ids(monkeypatch):
    backend = _lightning(monkeypatch=monkeypatch)
    req = {"messages": [{"role": "user", "content": "hi"}]}
    assert _returned(backend.generate(SimpleNamespace(cfg={}), dict(req, _kindi_check=True))) == [1, 2, 3]


def test_lightning_check_uses_the_shared_context_overflow(monkeypatch):
    backend = _lightning(ctx=3, monkeypatch=monkeypatch)
    req = {"messages": [{"role": "user", "content": "hi"}], "_kindi_check": True}
    try:
        _returned(backend.generate(SimpleNamespace(cfg={}), req))
    except ContextOverflow as exc:
        assert (exc.n, exc.ctx) == (3, 3)
    else:
        raise AssertionError("a prompt that fills the context was accepted")


def test_inkling_check_returns_its_ids():
    backend = InklingBackend.__new__(InklingBackend)
    backend.path, backend.tok, backend.eng = "model", _Tok(), _Eng()
    backend._render = lambda req, tools: "rendered"
    req = {"messages": [{"role": "user", "content": "hi"}], "_kindi_check": True}
    assert _returned(backend.generate(SimpleNamespace(cfg={}), req)) == [1, 2, 3]


def test_flashnext_check_propagates_the_parent_value(monkeypatch):
    backend = FlashNextBackend.__new__(FlashNextBackend)
    backend.path, backend.tok, backend.eng = "model", _Tok(), _Eng()
    monkeypatch.setattr("kindi.lightning_chat.render", lambda *a, **k: "rendered")
    backend.lora = None
    backend.cached, backend.snap, backend._prompt = [], [], []
    backend._read = lambda *a, **k: (0, 0)
    backend._draft = None
    req = {"messages": [{"role": "user", "content": "hi"}], "_kindi_check": True}
    assert _returned(backend.generate(SimpleNamespace(cfg={"max_tokens": 4}), req)) == [1, 2, 3]
