# SPDX-License-Identifier: AGPL-3.0-only
"""`kindi chat` lifecycle: close the engine, keep post-reset turns, one system message."""
from types import SimpleNamespace

import pytest

from kindi import __main__ as cli
from kindi import server
from kindi.sessions import SessionStore


class _FakeKindi(object):
    def __init__(self, fail=False):
        self.fail = fail
        self.requests = []
        self.closed = 0

    def generate(self, req):
        self.requests.append([dict(m) for m in req["messages"]])
        if self.fail:
            raise RuntimeError("engine failed")
        yield "text", "answer"
        yield "done", {"timing": {"gen_tok_s": 1.0}}

    def close(self):
        self.closed += 1


def _args(**extra):
    values = {"resume": None, "system": "", "temperature": 0.7, "max_tokens": 16,
              "no_record": False}
    values.update(extra)
    return SimpleNamespace(**values)


def _run(monkeypatch, tmp_path, answers, fake=None, **extra):
    fake = fake or _FakeKindi()
    monkeypatch.setattr(server, "Kindi", lambda cfg, log=None: fake)
    monkeypatch.setattr(cli, "_require_pack", lambda cfg: None)
    monkeypatch.setattr(cli, "_setup_gpu_env", lambda cfg: None)
    incoming = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(incoming))
    cli.cmd_chat({"state_dir": str(tmp_path / "state")}, _args(**extra))
    return fake


def test_chat_closes_the_engine_after_a_normal_exit(monkeypatch, tmp_path):
    fake = _run(monkeypatch, tmp_path, ["hello", "/exit"], no_record=True)
    assert fake.closed == 1


def test_chat_closes_the_engine_when_generation_raises(monkeypatch, tmp_path):
    fake = _FakeKindi(fail=True)
    with pytest.raises(RuntimeError, match="engine failed"):
        _run(monkeypatch, tmp_path, ["hello"], fake=fake, no_record=True)
    assert fake.closed == 1


def test_reset_after_resume_keeps_the_turns_added_after_the_reset(monkeypatch, tmp_path):
    root = tmp_path / "state"
    store = SessionStore(str(root / "sessions"))
    rec = store.create(title="resume", messages=[("user", "old question"),
                                                   ("assistant", "old answer")])
    _run(monkeypatch, tmp_path, ["/reset", "new question", "/exit"], resume=rec["id"])

    contents = [(m["role"], m["content"]) for m in store.get(rec["id"])["messages"]]
    assert contents == [("user", "old question"), ("assistant", "old answer"),
                        ("user", "new question"), ("assistant", "answer")]


def test_resume_and_system_keep_one_system_message(monkeypatch, tmp_path):
    root = tmp_path / "state"
    store = SessionStore(str(root / "sessions"))
    rec = store.create(title="resume", messages=[("system", "old system"), ("user", "hello")])
    fake = _run(monkeypatch, tmp_path, ["/exit"], resume=rec["id"], system="new system",
                no_record=True)

    assert fake.requests == []
    # The prompt is built only for a user turn; inspect the seed through a turn instead.
    fake = _run(monkeypatch, tmp_path, ["hello", "/exit"], resume=rec["id"], system="new system",
                no_record=True)
    first = fake.requests[0]
    assert [m["role"] for m in first].count("system") == 1
    assert first[0] == {"role": "system", "content": "new system"}
