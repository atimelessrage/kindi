"""HTTP boundary tests for malformed requests, API-key enforcement, body limits and prompt-cache preservation.

These tests use a stub Kindi, so they need no GPU, model pack or tokenizer. The stub deliberately raises
TypeError for a malformed message list, which is what the old generic exception path turned into a 500 after
clearing the real Runner. The validator must stop the request before that path is reached.
"""
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import MethodType

import numpy as np
import pytest
from fastapi.testclient import TestClient
from gbnf_fixtures import CANONICAL_JSON

from kindi import sampling, server, token_classes


def test_presence_mask_marks_only_new_prompt_and_reply_tokens():
    mask = np.zeros(8, dtype=bool)
    prompt, reply = [1, 2, 3], []
    seen = server._mark_presence_seen(mask, prompt, reply, 0)
    assert seen == 3 and mask.tolist() == [False, True, True, True, False, False, False, False]
    assert server._mark_presence_seen(mask, prompt, reply, seen) == seen       # idempotent
    reply.append(4)
    seen = server._mark_presence_seen(mask, prompt, reply, seen)
    assert seen == 4 and mask[4] and not mask[5]
    reply.extend([5, 6])
    seen = server._mark_presence_seen(mask, prompt, reply, seen)
    assert seen == 6 and mask[[5, 6]].all() and not mask[7]


def test_kindi_close_releases_the_engine_once():
    class Engine(object):
        def __init__(self):
            self.closed = 0

        def close(self):
            self.closed += 1

    engine = Engine()
    kindi = server.Kindi.__new__(server.Kindi)
    kindi.eng = engine
    kindi.close()
    kindi.close()
    assert kindi.eng is None
    assert engine.closed == 1


def test_kindi_close_clears_a_backend_that_has_no_close():
    class Engine(object):
        def __init__(self):
            self.closed = 0

        def close(self):
            self.closed += 1

    class Backend:
        def __init__(self, engine):
            self.eng = engine

    engine = Engine()
    backend = Backend(engine)
    kindi = server.Kindi.__new__(server.Kindi)
    kindi.eng, kindi.nanbeige = engine, backend
    kindi.close()
    assert engine.closed == 1
    assert backend.eng is None
    assert kindi.eng is None and kindi.nanbeige is None


def test_kindi_close_owns_the_backend_engine_and_drops_host_caches():
    """The served families hold their engine behind the backend: close that once, not the
    same engine twice through K.eng, and drop the Gemma host cache with the engine."""
    class Engine(object):
        def __init__(self):
            self.closed = 0

        def close(self):
            self.closed += 1

    class Backend(object):
        def __init__(self, engine):
            self.eng, self.closed = engine, 0

        def close(self):
            self.closed += 1
            self.eng.close()

    class Sampler(object):
        def __init__(self, engine):
            self.eng = engine

    engine = Engine()
    backend = Backend(engine)
    kindi = server.Kindi.__new__(server.Kindi)
    kindi.eng, kindi.nanbeige = engine, backend
    kindi.g4cache, kindi.runner, kindi._grammar_texts = object(), object(), object()
    kindi.sample, kindi.tok = Sampler(engine), object()
    kindi.close()
    kindi.close()
    assert backend.closed == 1
    assert engine.closed == 1, "the backend's engine was closed twice"
    assert kindi.eng is None and kindi.nanbeige is None
    assert kindi.g4cache is None and kindi.runner is None and kindi._grammar_texts is None
    assert kindi.sample is None and kindi.tok is None, "the sampler retained the closed engine"


def test_the_structured_output_prewarm_runs_in_the_background(monkeypatch):
    class Tok(object):
        tokens = ["{", "}", "true", " ", '"a"']

        def decode_bytes(self, i):
            return self.tokens[i].encode("utf-8")

    messages = []
    kindi = server.Kindi.__new__(server.Kindi)
    kindi.variant = "qwen35"
    kindi.tok = Tok()
    kindi.log = messages.append
    kindi._grammar_texts = None
    kindi._grammar_texts_lock = threading.Lock()

    monkeypatch.delenv("KINDI_PREWARM_GRAMMAR", raising=False)
    thread = kindi.start_grammar_prewarm()
    assert thread is not None
    thread.join(5)
    assert not thread.is_alive()
    texts = kindi._grammar_texts
    assert token_classes._index_for(texts).root is not None
    assert any("ready" in message for message in messages)

    monkeypatch.setenv("KINDI_PREWARM_GRAMMAR", "0")
    assert kindi.start_grammar_prewarm() is None


def test_the_server_names_only_families_it_can_serve():
    for family in server.SERVED_BACKENDS:
        assert server.served_backend({"backend": family}) == family
    assert server.served_backend({}) is None
    assert server.served_backend({"backend": ""}) is None


def test_the_server_refuses_dsv41_with_the_standalone_server_command():
    with pytest.raises(SystemExit, match="kindi.dsv41_server"):
        server.served_backend({"backend": "kindi_dsv41"})


def test_the_server_refuses_cascade_and_external_backends_instead_of_building_dense():
    with pytest.raises(SystemExit, match="converter/validator only"):
        server.served_backend({"backend": "kindi_cascade"})
    with pytest.raises(SystemExit, match="KINDI_BACKEND_MODULES"):
        server.served_backend({"backend": "kindi_external"})


class _FakeEngine(object):
    ctx = 4096
    vocab = list(range(256))

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1


class _FakeRunner(object):
    def __init__(self):
        self.eng = _FakeEngine()
        self.tokens = [1, 2, 3]
        self.ckpt = {0: object()}


class _FakeKindi(object):
    cp = None
    supports_logprobs = False
    supports_saved_turns = True

    def __init__(self):
        self.cfg = {"model_name": "bonsai2-2b", "api_key": ""}
        self.pack_id = "fake"
        self.last_req = None
        self.eng = _FakeEngine()
        self.runner = _FakeRunner()
        self.lock = threading.Lock()
        self.busy = {"active": False, "phase": "", "prompt_tokens": 0, "cached": 0,
                     "read": 0, "generated": 0, "started": 0.0}
        self.stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
        self.calls = 0
        self.after_turns = []
        self.after_turn_saved = threading.Event()
        self.t0 = 0.0
        self.reply = "ok"
        self.tool_calls = []
        self.turns_begun = self.turns_ended = 0
        self.turns_done = threading.Event()

    def begin_turn(self):
        self.turns_begun += 1
        return True

    def turn_done(self):
        self.turns_ended += 1
        self.turns_done.set()

    def head_active(self):
        return "exact"

    def encode_text(self, text, special=True):
        return [ord(c) % 256 for c in str(text)] or [1]   # one id per character, like _StopTok

    def decode_ids(self, ids):
        return "x" * len(ids)

    def after_turn(self, locked=False):
        self.after_turns.append(locked)
        self.after_turn_saved.set()

    def drafting(self):
        return {"enabled": False, "method": None, "drafter": None, "last": None}

    def progress(self):
        return None

    def generate(self, req, cancel=None):
        # This is the old failure path: a malformed request reached the engine and raised a TypeError.
        if not isinstance(req.get("messages"), list):
            raise TypeError("messages must be a list")
        for m in req["messages"]:
            if not isinstance(m, dict) or "role" not in m:
                raise TypeError("missing role")
        cached = len(self.runner.tokens)
        self.calls += 1
        self.last_req = req
        yield "text", self.reply
        yield "done", {
            "content": self.reply, "tool_calls": self.tool_calls, "reasoning": "",
            "finish": "tool_calls" if self.tool_calls else "stop", "logprobs": None,
            "usage": {"prompt_tokens": cached, "completion_tokens": 1, "total_tokens": cached + 1,
                      "prompt_tokens_details": {"cached_tokens": cached}},
            "timing": {"prompt_s": 0.0, "gen_s": 0.0, "gen_tok_s": 0.0},
        }


@pytest.fixture
def app_client(monkeypatch, tmp_path):
    pack = tmp_path / "text-pack"
    pack.mkdir()
    (pack / "kindi_pack.json").write_text('{"model": "bonsai2-2b"}', encoding="utf-8")
    K = _FakeKindi()
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": "", "pack": str(pack)}, log=lambda *a: None)
    with TestClient(app) as client:
        yield client, K


@pytest.fixture
def auth_client(monkeypatch):
    K = _FakeKindi()
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": "secret-token"}, log=lambda *a: None)
    with TestClient(app) as client:
        yield client, K


MALFORMED = [
    {"messages": "not a list"},
    {"messages": [{"content": "no role"}]},
    {"messages": [{"role": "user", "content": "hello"}], "stop": 3},
    {"messages": [{"role": "user", "content": "hello"}], "top_k": "20"},
    {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 0},
    {"messages": [{"role": "user", "content": "hello"}], "stream": "yes"},
    {"messages": [{"role": "user", "content": "hello"}], "presence_penalty": 2.5},
    {"messages": [{"role": "user", "content": "hello"}], "presence_penalty": -2.5},
    {"messages": [{"role": "user", "content": "hello"}], "presence_penalty": "1"},
    {"messages": [{"role": "user", "content": "hello"}], "n": 2},
    {"messages": [{"role": "user", "content": "hello"}], "n": "2"},
    {"messages": [{"role": "user", "content": "hello"}], "n": 0},
    {"messages": [{"role": "user", "content": "hello"}], "response_format": {"type": "grammar"}},
    {"messages": [{"role": "user", "content": "hello"}], "response_format": {"type": "json_schema"}},
    {"messages": [{"role": "user", "content": "hello"}], "response_format": {"type": "json_schema", "json_schema": {"schema": "x"}}},
    {"messages": [{"role": "user", "content": "hello"}], "tools": [{"type": "function", "function": {"name": "f"}}], "response_format": {"type": "json_object"}},
    {"messages": [{"role": "user", "content": "hello"}], "response_format": "json_object"},
]


def test_unsupported_fields_name_their_param(app_client):
    client, _ = app_client
    base = {"messages": [{"role": "user", "content": "hello"}]}
    for payload, param in (
            (dict(base, n=2), "n"),
            (dict(base, response_format={"type": "grammar"}), "response_format"),
            (dict(base, response_format={"type": "json_schema"}), "response_format"),
            (dict(base, response_format={"type": "json_schema",
                                        "json_schema": {"schema": {"type": "frob"}}}),
             "response_format"),
            (dict(base, response_format={"type": "grammar",
                                        "grammar": 'root ::= "a"{1,100000}'}),
             "response_format"),                     # bounded compilation, not a memory request
            (dict(base, response_format={"type": "json_object"}, tools=[{"type": "function", "function": {"name": "f"}}]),
             "response_format")):
        r = client.post("/v1/chat/completions", json=payload)
        assert r.status_code == 400, r.text
        assert r.json()["error"]["param"] == param, r.text


class _StopTok(object):
    """A character codec for driving the real generate() loop without a model."""

    vocab = ["v%d" % i for i in range(256)]

    def encode(self, s):
        return [ord(c) % 256 for c in str(s)] or [1]

    def decode_bytes(self, t):
        return bytes([t % 256])


class _StopEngine(object):
    ctx = 4096
    hsl = None
    shortlist = 0
    vocab = list(range(256))


class _StopRunner(object):
    def __init__(self):
        self.idles = 0

    def prepare(self, *a, **k):
        return None, 0

    def step(self, tok):
        return None

    def idle(self):
        self.idles += 1


def _drive_stop(script, req_extra=None, think=False, sample=None, eng=None, class_pick=False,
                runner=None, seen=None):
    """Run the real `Kindi.generate` loop with scripted tokens (characters as ords).

    The loop's per-token work (stop detection, think routing, truncation) is the code under
    test; only token generation itself is scripted.  ``sample`` can wrap the sampler to
    capture arguments; it must return the next scripted token.
    """
    K = object.__new__(server.Kindi)
    K.cfg = {"model_name": "fake", "temperature": 0.0, "top_p": 1.0, "top_k": 0,
             "max_tokens": 512, "repeat_stop": False, "fast_clusters": 0}
    K.native = False
    K.nanbeige = None
    K.variant = None
    K.tok = _StopTok()
    K.eng = eng if eng is not None else _StopEngine()
    K.runner = runner if runner is not None else _StopRunner()
    K.busy = {"active": False, "phase": "", "prompt_tokens": 0, "cached": 0,
              "read": 0, "generated": 0, "started": 0.0}
    K.stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
               "gen_seconds": 0.0, "spec_passes": 0, "spec_drafted": 0, "spec_accepted": 0}
    K.log = lambda *a: None
    K.head_mode = lambda: "exact"
    K.sample = sample or (lambda *a, **k: script.pop(0))
    if not class_pick:
        K._pick = sample or (lambda *a, **k: script.pop(0))
    if seen is not None:
        seen["K"] = K
    req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 30,
           "temperature": 0.0, "top_p": 1.0, "top_k": 0}
    if req_extra:
        req.update(req_extra)
    if think:
        req["enable_thinking"] = True
    items = list(K.generate(req))
    done = next(v for kind, v in items if kind == "done")
    return done, items


def test_generate_reuses_and_grows_the_presence_mask():
    """The real generation loop reuses one mask and marks the previous reply token."""
    masks = []

    def sample(*args, **kwargs):
        presence = args[7]
        masks.append((id(presence[1]), presence[1].copy()))
        return script.pop(0)

    script = [ord("Q"), ord("R")]
    _drive_stop(script, req_extra={"max_tokens": 2, "presence_penalty": 1.5}, sample=sample)
    assert len(masks) == 2
    first_id, first = masks[0]
    second_id, second = masks[1]
    assert first_id == second_id                    # one mask, not a rebuild per token
    assert first.sum() > 0                          # the prompt is marked
    assert second.sum() >= first.sum()
    assert second[ord("Q") % 256] and not first[ord("Q") % 256]


def test_generate_passes_the_presence_mask_through_the_real_sampler():
    """End to end: the loop's mask reaches Sampler and the additive penalty changes the pick."""
    class _PresenceEngine(_StopEngine):
        def __init__(self):
            self.ylog = np.full(256, -100.0, dtype=np.float32)
            self.ylog[104] = 10.0                   # "h", in the prompt: penalised to 8.5
            self.ylog[1] = 9.0                      # not in the prompt: wins after the penalty
            self.ylog_n = self.ylog.size
            self.ylog_map = None

    engine = _PresenceEngine()
    sampler = sampling.Sampler(engine)
    got = []

    def record(*args, **kwargs):
        tok = sampler(*args, **kwargs)
        got.append(tok)
        return tok

    _drive_stop([], req_extra={"max_tokens": 1, "presence_penalty": 1.5}, sample=record,
                eng=engine, class_pick=True)
    assert got == [1]                                # greedy without presence would pick 104


def test_stop_spans_token_pieces_and_truncates():
    pieces = ["ab", "cdef", "STOP", "ghij"]
    script = [ord(c) for piece in pieces for c in piece]
    done, items = _drive_stop(script, req_extra={"stop": ["cdefSTOP"]})
    assert done["finish"] == "stop"
    assert done["content"] == "ab"


def test_stop_seen_while_thinking_still_stops_after_think_closes():
    # the stop check is skipped while thinking; a match inside the thinking text must
    # still be found by the first check after </think> closes (frozen stop_from)
    pieces = ["STOP"] + ["<"] + ["/"] + ["t", "h", "i", "n", "k", ">"] + ["abc", "def"]
    script = [ord(c) for piece in pieces for c in piece]
    done, items = _drive_stop(script, req_extra={"stop": ["STOP"]}, think=True)
    assert done["finish"] == "stop"


def test_forced_think_close_does_not_overshoot_max_tokens():
    """The closing tags count against max_tokens: stop at the cap, never emit one extra token."""
    script = [ord(c) for c in "thinking" + "</think>" + "answer"]
    done, _ = _drive_stop(script, req_extra={"max_tokens": 11, "thinking_budget_tokens": 5}, think=True)
    assert done["finish"] == "length"
    assert done["usage"]["completion_tokens"] == 11


def test_serve_cli_exposes_the_slots_option():
    from kindi.__main__ import _build_parser
    args = _build_parser().parse_args(["serve", "--slots", "4"])
    assert args.slots == 4


def test_max_tokens_inside_thinking_reports_a_truncated_thought():
    """A thinking block cut by max_tokens stays reasoning, never answer content.

    Failure mode: the model exhausts its token budget before emitting ``</think>``.  The
    unfinished thought must be exposed as ``reasoning_content`` with empty ``content`` and
    ``finish: length``; otherwise an agent receives its hidden chain of thought as the answer.
    """
    done, items = _drive_stop([ord(c) for c in "thinking"],
                              req_extra={"max_tokens": 5}, think=True)
    assert done["finish"] == "length"
    assert done["content"] == ""
    assert done["reasoning"] == "think"
    assert [kind for kind, _ in items if kind == "text"] == []


def test_eos_inside_thinking_also_keeps_the_thought_out_of_content():
    """EOS before the close has the same content/reasoning split as a token-budget cut."""
    done, _ = _drive_stop([ord(c) for c in "think"] + [server.EOS[0]], think=True)
    assert done["finish"] == "stop"
    assert done["content"] == ""
    assert done["reasoning"] == "think"


def test_eos_before_any_thought_close_stays_reasoning():
    """A short reply with no close is still the open reasoning channel, matching the stream."""
    done, _ = _drive_stop([ord(c) for c in "hello"] + [server.EOS[0]], think=True)
    assert done["finish"] == "stop"
    assert done["content"] == ""
    assert done["reasoning"] == "hello"


def test_json_schema_and_object_response_formats_are_accepted(app_client):
    client, _ = app_client
    for rf in ({"type": "json_object"},
               {"type": "json_schema", "json_schema": {"name": "x", "schema": {
                   "type": "object", "properties": {"a": {"type": "string"}},
                   "required": ["a"]}}},
               {"type": "grammar", "grammar": 'root ::= "ok" | "no"'}):
        r = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hello"}],
            "response_format": rf,
        })
        assert r.status_code == 200, r.text


RECURSIVE_GRAMMARS = [
    'root ::= "[" root "]" | "x"',        # the smallest self-recursive grammar
    CANONICAL_JSON,                        # llama.cpp's own json.gbnf, the one people send
]


def _grammar_request(grammar):
    return {"messages": [{"role": "user", "content": "hello"}],
            "response_format": {"type": "grammar", "grammar": grammar}}


def test_the_recursion_opt_in_is_a_400_by_default_and_a_200_when_enabled(app_client, monkeypatch):
    """The env switch end to end, through HTTP: the same recursive grammar is refused by the
    validator (400, `response_format`, no engine call) until KINDI_GBNF_MAX_DEPTH is set, and
    then the same request is accepted. The compiler tests prove the language; this proves the
    operator's switch reaches it."""
    client, K = app_client
    monkeypatch.delenv("KINDI_GBNF_MAX_DEPTH", raising=False)
    for grammar in RECURSIVE_GRAMMARS:
        r = client.post("/v1/chat/completions", json=_grammar_request(grammar))
        assert r.status_code == 400, r.text
        error = r.json()["error"]
        assert error["param"] == "response_format"
        assert "recursive" in error["message"]
    assert K.calls == 0                     # refused in validation, before the engine ran

    monkeypatch.setenv("KINDI_GBNF_MAX_DEPTH", "3")
    monkeypatch.setenv("KINDI_GBNF_MAX_STATES", "60000")   # depth 3 costs 21,252 states
    for grammar in RECURSIVE_GRAMMARS:
        r = client.post("/v1/chat/completions", json=_grammar_request(grammar))
        assert r.status_code == 200, r.text
    assert K.calls == len(RECURSIVE_GRAMMARS)


def test_the_opt_in_reply_is_constrained_through_http(app_client, monkeypatch):
    """The opt-in end to end: the same recursive grammar is an enveloped 400 by default, and
    with KINDI_GBNF_MAX_DEPTH set the request is accepted *and the reply stays in the unrolled
    language* - the script offers a byte the grammar forbids and it is never emitted."""
    client, K = app_client
    doc = '{"a": 1}'
    # the script offers \x01 in the middle of a valid document. That byte is in no part of
    # the canonical grammar (not ws, not a key, not a number), so it can never become legal
    # later the way a skipped `}` could; if the constraint works the reply is exactly `doc`.
    script = [ord(c) for c in doc[:6]] + [1] + [ord(c) for c in doc[6:]] + [248046]

    def post(grammar=None):
        K.generate = _constrained_kindi(list(script)).generate   # a fresh script per request
        body = _grammar_request(grammar) if grammar else {
            "messages": [{"role": "user", "content": "hello"}]}
        return client.post("/v1/chat/completions", json=body)

    monkeypatch.delenv("KINDI_GBNF_MAX_DEPTH", raising=False)
    r = post(CANONICAL_JSON)
    assert r.status_code == 400, r.text
    assert r.json()["error"]["param"] == "response_format"

    # the control: the same scripted tokens without a grammar do emit \x01, so the
    # equality below is the constraint's doing and not the script's
    content = post().json()["choices"][0]["message"]["content"]
    assert "\x01" in content, repr(content)

    monkeypatch.setenv("KINDI_GBNF_MAX_DEPTH", "3")
    monkeypatch.setenv("KINDI_GBNF_MAX_STATES", "60000")
    r = post(CANONICAL_JSON)
    assert r.status_code == 200, r.text
    content = r.json()["choices"][0]["message"]["content"]
    assert content == doc, content          # the forbidden byte never reached the reply

    from kindi.gbnf import Grammar
    g = Grammar.from_string(CANONICAL_JSON)
    assert g.done(g.advance(g.start(), content))     # and the reply is in the language


def _constrained_kindi(script):
    """A real `Kindi` whose tokens come from `script`: every pick must be inside the
    sampler's allowed set, so a token the constraint forbids is never emitted."""
    K = object.__new__(server.Kindi)
    K.cfg = {"model_name": "fake", "temperature": 0.0, "top_p": 1.0, "top_k": 0,
             "max_tokens": 512, "repeat_stop": False, "fast_clusters": 0}
    K.native = False
    K.nanbeige = None
    K.variant = None
    K.tok = _StopTok()
    K.eng = _StopEngine()
    K.runner = _StopRunner()
    K.busy = {"active": False, "phase": "", "prompt_tokens": 0, "cached": 0,
              "read": 0, "generated": 0, "started": 0.0}
    K.stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
               "gen_seconds": 0.0, "spec_passes": 0, "spec_drafted": 0, "spec_accepted": 0}
    K.log = lambda *a: None
    K.head_mode = lambda: "exact"

    def pick(*a, **k):
        allowed = set(k.get("allowed").tolist()) if k.get("allowed") is not None else None
        for i, t in enumerate(script):
            if allowed is None or t in allowed:
                script.pop(i)
                return t
        raise AssertionError("no scripted token fits the grammar")

    K.sample = pick
    K._pick = pick
    return K


def test_http_max_tokens_inside_thinking_is_reasoning(app_client):
    """The public response carries the truncated thought as reasoning, not as the answer."""
    client, K = app_client
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5,
            "enable_thinking": True}
    K.generate = _constrained_kindi([ord(c) for c in "thinking"]).generate
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    choice = r.json()["choices"][0]
    assert choice["message"]["content"] == ""
    assert choice["message"]["reasoning_content"] == "think"
    assert choice["finish_reason"] == "length"

    K.generate = _constrained_kindi([ord(c) for c in "thinking"]).generate
    with client.stream("POST", "/v1/chat/completions", json=dict(body, stream=True)) as response:
        raw = "".join(response.iter_text())
    events = [json.loads(line[6:]) for line in raw.splitlines()
              if line.startswith("data: ") and line[6:] != "[DONE]"]
    deltas = [event["choices"][0]["delta"] for event in events]
    assert [d.get("reasoning_content") for d in deltas if d.get("reasoning_content")] == ["think"]
    assert all(not d.get("content") for d in deltas)
    assert events[-1]["choices"][0]["finish_reason"] == "length"


def test_http_eos_inside_thinking_is_still_reasoning(app_client):
    """The public contract does not turn an EOS-ended thought into answer content either."""
    client, K = app_client
    K.generate = _constrained_kindi([ord(c) for c in "think"] + [server.EOS[0]]).generate
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 30,
        "enable_thinking": True})
    assert r.status_code == 200, r.text
    choice = r.json()["choices"][0]
    assert choice["message"]["content"] == ""
    assert choice["message"]["reasoning_content"] == "think"
    assert choice["finish_reason"] == "stop"

    K.generate = _constrained_kindi([ord(c) for c in "think"] + [server.EOS[0]]).generate
    with client.stream("POST", "/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 30,
            "enable_thinking": True, "stream": True}) as response:
        raw = "".join(response.iter_text())
    events = [json.loads(line[6:]) for line in raw.splitlines()
              if line.startswith("data: ") and line[6:] != "[DONE]"]
    deltas = [event["choices"][0]["delta"] for event in events]
    assert [d.get("reasoning_content") for d in deltas if d.get("reasoning_content")] == ["think"]
    assert all(not d.get("content") for d in deltas)
    assert events[-1]["choices"][0]["finish_reason"] == "stop"


def _drive_constrained(script, schema=None, response_format=None):
    """Drive the real `Kindi.generate` loop with a grammar: every scripted pick must be
    inside the pick's allowed set, so a stray token would raise here."""
    K = _constrained_kindi(script)
    req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 512,
           "temperature": 0.0, "top_p": 1.0, "top_k": 0,
           "response_format": response_format or {
               "type": "json_schema", "json_schema": {"schema": schema}}}
    items = list(K.generate(req))
    done = next(v for kind, v in items if kind == "done")
    return done


class _DraftGuardEngine(_StopEngine):
    def __init__(self):
        self.calls = []

    def spec_begin(self, *args):
        self.calls.append(args)


def _drive_required_tool(script, tools, engine=None):
    """Drive the real generate loop for a required tool call with a character tokenizer."""
    K = _constrained_kindi(list(script))
    if engine is not None:
        K.eng = engine
    K.grammar_texts = lambda: [chr(i) for i in range(256)]
    req = {"messages": [{"role": "user", "content": "weather?"}], "max_tokens": 128,
           "temperature": 0.0, "top_p": 1.0, "top_k": 0, "tools": tools,
           "tool_choice": "required"}
    items = list(K.generate(req))
    return next(v for kind, v in items if kind == "done"), K


def test_required_multi_tool_generation_only_emits_offered_names():
    """The open `<function=` prefix is constrained to the offered names, not model memory."""
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
             {"type": "function", "function": {"name": "get_time", "parameters": {
                 "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    call = ('get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>')
    done, _ = _drive_required_tool([ord(c) for c in call] + [server.EOS[0]], tools)
    assert done["finish"] == "tool_calls"
    assert done["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(done["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}

    with pytest.raises(AssertionError):       # "weather" is not an offered function name
        _drive_required_tool([ord(c) for c in "weather>"], tools)

    engine = _DraftGuardEngine()
    _done, _ = _drive_required_tool([ord(c) for c in call] + [server.EOS[0]], tools, engine)
    assert engine.calls == [(False,)]       # drafts must not bypass the name constraint


def test_constrained_generate_produces_schema_valid_json():
    schema = {"type": "object",
              "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
              "required": ["name", "age"]}
    doc = '{"name": "Ada", "age": 36}'
    script = [ord(c) for c in doc] + [248046]  # 248046 = <|im_end|>
    done = _drive_constrained(list(script), schema)
    assert done["finish"] == "stop"
    assert json.loads(done["content"]) == {"name": "Ada", "age": 36}


def test_grammar_response_format_generates_inside_the_language():
    """A GBNF response_format is decode-side constraint on the dense path too, not a
    post-hoc check: `no` is in the language, `nope` cannot be produced."""
    rf = {"type": "grammar", "grammar": 'root ::= "yes" | "no"'}
    done = _drive_constrained([ord(c) for c in "no"] + [248046], response_format=rf)
    assert done["finish"] == "stop"
    assert done["content"] == "no"

    # the out-of-language tail is never emitted: the script asks for 'p' next, the
    # allowed set does not contain it, so the loop falls through to EOS and stops
    done = _drive_constrained([ord(c) for c in "nope"] + [248046], response_format=rf)
    assert done["finish"] == "stop"
    assert done["content"] == "no"


def test_nesting_past_the_unrolled_depth_is_a_legal_shallower_reply(monkeypatch):
    """The audit predicted a 500 when the GBNF depth budget runs out. The budget is spent when
    the grammar is compiled (recursion is unrolled and the deeper copies are pruned), so at run
    time an over-deep token is simply not in the allowed set: the reply stays inside the
    language, comes out shallower, and finishes normally. `json_schema` remains the exact
    recursive path; this only pins that the bounded one degrades instead of erroring."""
    monkeypatch.setenv("KINDI_GBNF_MAX_DEPTH", "2")
    monkeypatch.setenv("KINDI_GBNF_MAX_STATES", "200000")
    rf = {"type": "grammar",
          "grammar": 'root ::= value\nvalue ::= "{" "\\"a\\"" ":" value "}" | "0"'}
    script = [ord(c) for c in '{"a":{"a":{"a":0}}}'] + [248046]
    done = _drive_constrained(script, response_format=rf)
    assert done["finish"] == "stop"
    doc, depth = json.loads(done["content"]), 0
    while isinstance(doc, dict):
        depth, doc = depth + 1, doc["a"]
    assert depth <= 2


def test_constrained_generate_rejects_a_grammar_escape():
    # without the constraint these would pass the sampler; under it, 'x' for a string
    # start can never be picked (the pick helper would find nothing fitting)
    schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
    script = [ord('{'), ord('x')]  # a value-start 'x' is not grammar-legal inside an object
    with pytest.raises(AssertionError):
        _drive_constrained(script, schema)


class _G4Tok(object):
    """A Gemma-style tokenizer stand-in: decoding is token text, stop set has one EOS."""

    def __init__(self, texts, eos):
        self.tokens = list(texts)
        self.stop_ids = {eos}
        self.ids = {}
        self.eos = eos

    def encode(self, s):
        return [1]

    def decode_bytes(self, i):
        return self.tokens[int(i)].encode("utf-8")


class _G4Engine(object):
    ctx = 4096
    shortlist = 0
    fast_centroids = None

    def __init__(self, script):
        self.script = list(script)

    def reset(self):
        pass

    def forward_batch(self, ids, pos):
        pass

    def forward(self, tok, pos, logits=False):
        return self.script.pop(0)


class _G4Cache(object):
    def prepare(self, ids):
        return 0

    def advanced(self, ids, checkpoint=False):
        pass

    def append(self, tok):
        pass


class _Np(object):
    """Small cupy stand-in: _generate_gemma only touches these numpy-backed calls."""

    asnumpy = staticmethod(np.asarray)
    float32 = np.float32

    def __getattr__(self, name):
        return getattr(np, name)


def _drive_gemma(monkeypatch, logits_script, texts, eos, req_extra=None):
    """Drive the real `_generate_gemma` loop without a GPU or a Gemma pack."""
    from kindi import gemma4_chat

    monkeypatch.setattr(gemma4_chat, "render", lambda *a, **k: "prompt")
    K = object.__new__(server.Kindi)
    K.cfg = {"model_name": "fake-gemma", "temperature": 0.0, "top_p": 1.0, "top_k": 0,
             "max_tokens": 64, "fast_clusters": 0, "head": "exact"}
    K.native = True
    K.variant = "gemma4"
    K.tok = _G4Tok(texts, eos)
    K.eng = _G4Engine(logits_script)
    K.g4cache = _G4Cache()
    K.busy = {"active": False, "phase": "", "prompt_tokens": 0, "cached": 0,
              "read": 0, "generated": 0, "started": 0.0}
    K.stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
               "gen_seconds": 0.0, "last_tok_s": 0.0}
    K.log = lambda *a: None
    K.cp = _Np()
    K.head_mode = lambda: "exact"
    K.model_path = ""
    req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64,
           "temperature": 0.0, "top_p": 1.0, "top_k": 0}
    if req_extra:
        req.update(req_extra)
    items = list(K._generate_gemma(req))
    done = next(v for kind, v in items if kind == "done")
    return done


def _logits(n, peak, second=None):
    z = np.full(n, -10.0)
    z[peak] = 100.0
    if second is not None:
        z[second] = 50.0
    return z


def test_gemma_json_schema_is_constrained(monkeypatch):
    # the top logit is always on '<' (never grammar-legal); the pick must skip it
    texts = ["{", '"ok"', ":", "true", "}", "<", "!", "<eos>"]
    script = [_logits(8, 5, 0), _logits(8, 5, 1), _logits(8, 5, 2),
              _logits(8, 5, 3), _logits(8, 5, 4), _logits(8, 7)]
    done = _drive_gemma(monkeypatch, script, texts, eos=7, req_extra={
        "response_format": {"type": "json_schema", "json_schema": {"schema": {
            "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}}},
    })
    assert done["finish"] == "stop"
    assert json.loads(done["content"]) == {"ok": True}


def test_gemma_without_response_format_is_unconstrained(monkeypatch):
    # the same logits with no response_format: the illegal top pick goes through verbatim
    texts = ["{", '"ok"', ":", "true", "}", "<", "!", "<eos>"]
    done = _drive_gemma(monkeypatch, [_logits(8, 5), _logits(8, 7)], texts, eos=7)
    assert done["content"] == "<"


def test_structured_output_rejected_on_unsupported_backend(app_client):
    client, K = app_client
    K.supports_json_grammar = False
    K.variant = "dsv41"
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hello"}],
        "response_format": {"type": "json_schema", "json_schema": {"schema": {
            "type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}}},
    })
    assert r.status_code == 400, r.text
    assert r.json()["error"]["param"] == "response_format"


def test_default_n_and_text_response_format_are_accepted(app_client):
    client, _ = app_client
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hello"}],
        "n": 1,
        "response_format": {"type": "text"},
    })
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("payload", MALFORMED)
def test_malformed_request_is_400_and_keeps_the_prompt_cache(app_client, payload):
    client, K = app_client
    bad = client.post("/v1/chat/completions", json=payload)
    assert bad.status_code == 400, bad.text
    assert K.runner.eng.resets == 0           # _after_engine_error was not called
    assert K.runner.tokens == [1, 2, 3]
    assert K.runner.ckpt

    good = client.post("/v1/chat/completions",
                       json={"messages": [{"role": "user", "content": "hello"}]})
    assert good.status_code == 200, good.text
    assert good.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 3
    assert K.runner.eng.resets == 0


def test_nan_sampling_value_is_400_and_keeps_the_prompt_cache(app_client):
    client, K = app_client
    raw = b'{"messages":[{"role":"user","content":"hello"}],"temperature":NaN}'
    bad = client.post("/v1/chat/completions", content=raw,
                      headers={"content-type": "application/json"})
    assert bad.status_code == 400, bad.text
    assert "finite" in bad.json()["error"]["message"]
    assert K.runner.eng.resets == 0
    assert K.runner.tokens == [1, 2, 3]

    good = client.post("/v1/chat/completions",
                       json={"messages": [{"role": "user", "content": "hello"}]})
    assert good.status_code == 200, good.text
    assert good.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 3


def test_invalid_streaming_request_is_400_before_sse(app_client):
    client, K = app_client
    bad = client.post("/v1/chat/completions", json={"messages": "not a list", "stream": True})
    assert bad.status_code == 400, bad.text
    assert K.runner.eng.resets == 0
    assert K.runner.tokens == [1, 2, 3]


def test_logprobs_are_rejected_on_a_backend_that_does_not_support_them(app_client):
    client, K = app_client
    r = client.post("/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "hello"}], "logprobs": True})
    assert r.status_code == 400, r.text
    assert "logprobs are not supported" in r.json()["error"]["message"]
    assert K.last_req is None


def test_non_loopback_without_api_key_refuses(monkeypatch):
    built = []
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: built.append(cfg) or _FakeKindi())
    monkeypatch.delenv("KINDI_ALLOW_NO_AUTH", raising=False)
    with pytest.raises(SystemExit, match="refusing to serve on 0.0.0.0"):
        server.create_app({"model_name": "bonsai2-2b", "api_key": "", "host": "0.0.0.0"},
                          log=lambda *a: None)
    assert built == [], "the engine was built before the bind policy was checked"


def test_non_loopback_without_api_key_needs_the_explicit_override(monkeypatch):
    logs = []
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: _FakeKindi())
    monkeypatch.setenv("KINDI_ALLOW_NO_AUTH", "1")
    server.create_app({"model_name": "bonsai2-2b", "api_key": "", "host": "0.0.0.0"},
                      log=logs.append)
    assert any("KINDI_ALLOW_NO_AUTH=1" in message and "0.0.0.0" in message for message in logs)


def _access_app(monkeypatch, tmp_path, **cfg):
    pack = tmp_path / "text-pack"
    pack.mkdir(exist_ok=True)
    (pack / "kindi_pack.json").write_text('{"model": "bonsai2-2b"}', encoding="utf-8")
    K = _FakeKindi()
    monkeypatch.setattr(server, "_make_engine", lambda c, log: K)
    lines = []
    app = server.create_app(dict({"model_name": "bonsai2-2b", "api_key": "", "pack": str(pack)}, **cfg),
                            log=lines.append)
    return app, K, lines


def _last_access_line(lines):
    parsed = [json.loads(line) for line in lines if line.startswith("{")]
    assert parsed, lines
    return parsed[-1]


def test_json_access_log_records_a_completion(monkeypatch, tmp_path):
    app, _K, lines = _access_app(monkeypatch, tmp_path, log_json=1)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "hello"}]},
                        headers={"X-Request-ID": "test-request-1"})
    assert r.status_code == 200, r.text
    assert r.headers["x-request-id"] == "test-request-1"
    line = _last_access_line(lines)
    assert line["request_id"] == "test-request-1"
    assert line["method"] == "POST" and line["path"] == "/v1/chat/completions"
    assert line["status"] == 200 and line["stream"] is False
    assert line["prompt_tokens"] == 3 and line["completion_tokens"] == 1
    assert line["cached_tokens"] == 3
    assert isinstance(line["duration_ms"], float) and isinstance(line["queue_wait_ms"], float)


def test_json_access_log_records_a_rejected_request(monkeypatch, tmp_path):
    app, K, lines = _access_app(monkeypatch, tmp_path, log_json=1)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json={"messages": "not a list"})
    assert r.status_code == 400, r.text
    line = _last_access_line(lines)
    assert line["status"] == 400
    assert "messages must be a non-empty list" in line["error"]
    assert K.last_req is None


def test_json_access_log_records_a_stream(monkeypatch, tmp_path):
    app, _K, lines = _access_app(monkeypatch, tmp_path, log_json=1)
    with TestClient(app) as client:
        with client.stream("POST", "/v1/chat/completions",
                           json={"messages": [{"role": "user", "content": "hello"}],
                                 "stream": True}) as r:
            assert r.status_code == 200, r.text
            body = "".join(r.iter_text())
    assert "[DONE]" in body
    line = _last_access_line(lines)
    assert line["stream"] is True and line["status"] == 200
    assert line["completion_tokens"] == 1


def test_json_access_log_is_off_by_default(monkeypatch, tmp_path):
    app, _K, lines = _access_app(monkeypatch, tmp_path)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "hello"}]})
    assert r.status_code == 200, r.text
    assert [line for line in lines if line.startswith("{")] == []


@pytest.mark.parametrize(("name", "value"), (
    ("KINDI_MAX_BODY_MB", "not-a-number"),
    ("KINDI_MAX_BODY_MB", "0"),
    ("KINDI_QUEUE_MAX", "-1"),
))
def test_invalid_server_limit_environment_is_a_clear_startup_error(name, value):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root), **{name: value})
    proc = subprocess.run([sys.executable, "-c", "import kindi.server"], env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    assert proc.returncode != 0
    assert name in proc.stderr.decode("utf-8", "replace")


def test_api_key_is_required_and_matches_exactly(auth_client):
    client, _ = auth_client
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer secret-token"}).status_code == 200


def test_health_hides_details_without_the_api_key(auth_client):
    client, _ = auth_client
    public = client.get("/health")
    assert public.status_code == 200, public.text
    assert public.json() == {"ok": True, "kindi": server.__version__, "commit": server.COMMIT,
                             "model": "bonsai2-2b", "ctx": 4096}
    full = client.get("/health", headers={"Authorization": "Bearer secret-token"})
    assert full.status_code == 200, full.text
    assert full.json()["queue"]["waiting"] == 0
    assert "gpu_free_mib" in full.json() and "stats" in full.json()


def test_health_without_a_key_keeps_the_detailed_view(app_client):
    client, _ = app_client
    body = client.get("/health").json()
    assert body["ok"] is True and body["model"] == "bonsai2-2b"
    assert body["queue"]["max"] == server.MAX_QUEUE
    assert "gpu_free_mib" in body and "uptime_s" in body
    # one resolver: the runtime block, the head and the drafting state cannot disagree
    rt = body["runtime"]
    assert rt["loaded"] is True and rt["engine"]
    assert rt["ctx_active"] == body["ctx"] and rt["ctx_requested"] == 4096
    assert rt["head"] == body["head"]
    assert rt["spec"] == body["drafting"]


class _SpecEngine(_FakeEngine):
    """The two states REQ-0024 is about: an MTP head that attached, and one the loader refused."""

    def __init__(self, loaded):
        super(_SpecEngine, self).__init__()
        self.spec_begin = lambda *a, **k: None
        self.drafter = None
        self.mtp = object() if loaded else None
        self._mtp_heads = {"mtp": ({"file": "kindi-mtp-2b-v1.npz", "state": "loaded", "registered": True,
                                   "sha256": "1b5c0c790a594af368c3646370c527c319cdb3bb0592dd3e523e752f721a5520",
                                   "bytes": 60960552} if loaded else {
                                       "file": "kindi-mtp-2b-v1.npz", "state": "refused",
                                       "reason": "the MTP head /heads/kindi-mtp-2b-v1.npz does not match "
                                                 "kindi/mtp_heads.json: expected sha256 1b5c0c790a59, "
                                                 "60960552 bytes; found sha256 000000000000, 12 bytes"})}


class _SpecKindi(_FakeKindi):
    """The real `Kindi.drafting` on a stub engine: /health must report what attached, not KINDI_SPEC."""
    drafting = server.Kindi.drafting
    _record_last_spec = server.Kindi._record_last_spec
    native = False
    nanbeige = None

    def __init__(self, loaded):
        super(_SpecKindi, self).__init__()
        self.eng = _SpecEngine(loaded)


def test_health_explains_mtp_needs_the_tensor_core_path(monkeypatch):
    """KINDI_SPEC=mtp without KINDI_TC=1 never installs spec_begin, so there is no effective
    state to resolve; /health must name the missing tensor-core path instead of a null reason."""
    monkeypatch.setenv("KINDI_SPEC", "mtp")
    K = _SpecKindi(False)
    K.eng = _FakeEngine()                 # the KINDI_TC=0 engine: no spec_begin patch
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": ""}, log=lambda *a: None)
    with TestClient(app) as client:
        d = client.get("/health").json()["drafting"]
    assert d["requested"] == "mtp"
    assert d["enabled"] is False and d["method"] is None
    assert "tensor-core" in d["reason"] and "KINDI_TC=1" in d["reason"]


@pytest.mark.parametrize("requested", ("mtp", "draft2b"))
def test_startup_warns_when_spec_needs_the_tensor_core_path(monkeypatch, requested):
    """A server with KINDI_SPEC set but no KINDI_TC=1 must say so while starting, not only when
    /health is queried. The warning and the health reason come from the same helper, so they match."""
    monkeypatch.setenv("KINDI_SPEC", requested)
    K = _SpecKindi(False)
    K.eng = _FakeEngine()                 # the KINDI_TC=0 engine: no spec_begin patch
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    logs = []
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": ""}, log=logs.append)
    reason = server._tensor_core_spec_reason(requested)
    assert "warning: speculation off: %s" % reason in logs
    with TestClient(app) as client:
        assert client.get("/health").json()["drafting"]["reason"] == reason


def test_startup_does_not_warn_when_the_engine_has_the_spec_path(monkeypatch):
    """The negative of the warning test: with KINDI_SPEC set and a tensor-core engine attached,
    startup stays quiet. Otherwise the warning would fire on the supported configuration too."""
    monkeypatch.setenv("KINDI_SPEC", "mtp")
    K = _SpecKindi(True)                  # _SpecEngine defines spec_begin, so the path is attached
    assert hasattr(K.eng, "spec_begin")
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    logs = []
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": ""}, log=logs.append)
    assert not [line for line in logs if line.startswith("warning: speculation off:")]
    with TestClient(app) as client:
        d = client.get("/health").json()["drafting"]
    assert d["enabled"] is True and d["method"] == "mtp" and d["reason"] is None


@pytest.mark.parametrize("loaded", [True, False], ids=["head-loaded", "head-refused"])
def test_health_reports_the_effective_speculation_state(monkeypatch, loaded):
    """REQ-0024 A1: KINDI_SPEC=mtp is the request; /health answers what is running. With the head
    attached it names the head and its digest, and with the head refused it says disabled and why,
    instead of echoing the requested mode as `enabled: true` for four releases."""
    monkeypatch.setenv("KINDI_SPEC", "mtp")
    K = _SpecKindi(loaded)
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": ""}, log=lambda *a: None)
    with TestClient(app) as client:
        d = client.get("/health").json()["drafting"]
    assert d["requested"] == "mtp"
    if loaded:
        assert d["enabled"] is True and d["method"] == "mtp" and d["reason"] is None
        assert d["head"] == "kindi-mtp-2b-v1.npz" and d["head_sha256"] == "1b5c0c790a59"
    else:
        assert d["enabled"] is False and d["method"] is None
        assert "does not match kindi/mtp_heads.json" in d["reason"]
        assert d["head"] is None and d["head_sha256"] is None


def test_health_last_drafts_name_the_mode_that_produced_them(monkeypatch):
    """The `last` block names its own effective mode, not the sibling `method`, which describes
    the current effective state and can change between requests (for example in auto mode)."""
    monkeypatch.setenv("KINDI_SPEC", "mtp")
    K = _SpecKindi(True)
    K.eng.spec_mode = "ngram"
    K._record_last_spec({"passes": 2, "drafted": 7, "accepted": 5})
    d = K.drafting()
    assert d["method"] == "mtp"
    assert d["last"]["method"] == "ngram"
    assert d["last"]["passes"] == 2
    assert d["last"]["drafted"] == 7 and d["last"]["accepted"] == 5


@pytest.mark.parametrize("loaded, requested, expected", [
    (True, "mtp", "mtp"),
    (False, "mtp", "none"),
    (False, "draft2b", "ngram"),
], ids=["head-loaded", "head-refused", "drafter-fallback"])
def test_metrics_report_the_effective_speculation_mode(monkeypatch, loaded, requested, expected):
    """REQ-0024 A2: the scrape names the mode `drafting()` resolved, not KINDI_SPEC. A refused
    head or an absent drafter must not leave an acceptance ratio attributed to the requested mode."""
    monkeypatch.setenv("KINDI_SPEC", requested)
    K = _SpecKindi(loaded)
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": ""}, log=lambda *a: None)
    with TestClient(app) as client:
        body = client.get("/metrics").text
    assert 'kindi_spec_mode_effective{mode="%s"} 1' % expected in body
    if expected != requested:
        assert 'kindi_spec_mode_effective{mode="%s"} 1' % requested not in body


@pytest.mark.parametrize("loaded", [True, False], ids=["head-loaded", "head-refused"])
def test_metrics_mode_gauge_matches_the_effective_method(monkeypatch, loaded):
    """REQ-0024 A2 regression: the gauge label is the method `/health` reports, and `none` when
    no method is active - not the requested mode and not a second, independently resolved answer."""
    monkeypatch.setenv("KINDI_SPEC", "mtp")
    K = _SpecKindi(loaded)
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": ""}, log=lambda *a: None)
    with TestClient(app) as client:
        method = client.get("/health").json()["drafting"]["method"]
        body = client.get("/metrics").text
    expected = 'kindi_spec_mode_effective{mode="%s"} 1' % (method or "none")
    gauges = [line for line in body.splitlines() if line.startswith("kindi_spec_mode_effective{")]
    assert gauges == [expected]
    if method is None:
        assert 'mode="mtp"' not in gauges[0]


def test_keyless_non_loopback_health_gets_only_liveness_fields(monkeypatch):
    K = _FakeKindi()
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    monkeypatch.setenv("KINDI_ALLOW_NO_AUTH", "1")
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": "", "host": "0.0.0.0"},
                            log=lambda *a: None)
    with TestClient(app, client=("192.0.2.1", 12345)) as client:
        body = client.get("/health")
    assert body.status_code == 200, body.text
    assert body.json() == {"ok": True, "kindi": server.__version__, "commit": server.COMMIT,
                           "model": "bonsai2-2b", "ctx": 4096}
    assert "queue" not in body.json() and "gpu_free_mib" not in body.json()


def test_config_limits_are_applied(monkeypatch):
    K = _FakeKindi()
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": "",
                             "max_body_mb": 1, "queue_max": 2, "rate_limit_per_min": 30},
                            log=lambda *a: None)
    assert app.state.max_body_bytes == 1024 * 1024
    assert K.gate.max_queue == 2


def test_rate_limiter_uses_a_fixed_window_per_client():
    now = [0.0]
    limiter = server.RateLimiter(2, clock=lambda: now[0])
    assert limiter.retry_after("a") == 0
    assert limiter.retry_after("a") == 0
    assert limiter.retry_after("a") == 60
    assert limiter.retry_after("b") == 0          # another source has its own budget
    assert limiter.rejected == 1
    now[0] = 60.0
    assert limiter.retry_after("a") == 0          # the next minute starts a fresh window


def test_rate_limited_generation_is_429_with_retry_after(monkeypatch):
    K = _FakeKindi()
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": "", "rate_limit_per_min": 2},
                            log=lambda *a: None)
    payload = {"messages": [{"role": "user", "content": "hi"}], "stream": False}
    with TestClient(app) as client:
        assert client.post("/v1/chat/completions", json=payload).status_code == 200
        assert client.post("/v1/chat/completions", json=payload).status_code == 200
        blocked = client.post("/v1/chat/completions", json=payload)
        assert blocked.status_code == 429, blocked.text
        assert blocked.json()["error"]["type"] == "rate_limit_exceeded"
        assert 1 <= int(blocked.headers["retry-after"]) <= 60
        assert client.get("/health").status_code == 200      # a monitor is never limited
        assert client.get("/v1/models").status_code == 200
        metrics = client.get("/metrics").text
        assert "kindi_rate_limit_per_min 2" in metrics
        assert "kindi_rate_limited_total 1" in metrics
    assert K.calls == 2                                   # the rejected request never reached the engine


def test_queue_gate_bounds_the_wait():
    gate = server.Gate(1)
    gate.enter()
    gate.enter()
    assert gate.waiting == 1
    with pytest.raises(server.QueueFull):
        gate.enter()
    assert gate.rejected == 1
    gate.release()
    gate.enter()                       # a freed slot is reusable
    assert gate.admitted == 2
    gate.release()
    gate.release()
    assert gate.admitted == 0          # release never underflows


def test_gate_pre_reject_reports_saturation_without_admitting():
    gate = server.Gate(1)
    assert gate.pre_reject() is None
    gate.enter()
    assert gate.pre_reject() is None   # one running, one queued: still room
    gate.enter()
    msg = gate.pre_reject()
    assert msg is not None and "KINDI_QUEUE_MAX=1" in msg
    assert gate.admitted == 2          # the hint holds no slot
    with pytest.raises(server.QueueFull) as exc:
        gate.enter()                   # the atomic check fires with the same message
    assert str(exc.value) == msg
    gate.release()
    gate.release()


def test_saturated_gate_rejects_before_reading_the_body(monkeypatch):
    K = _FakeKindi()
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": "", "queue_max": 0},
                            log=lambda *a: None)
    K.gate.enter()                     # saturate: the app and the test share K.gate
    try:
        with TestClient(app) as client:
            bad = client.post("/v1/chat/completions", content=b"{not json",
                              headers={"Content-Type": "application/json"})
            assert bad.status_code == 429, bad.text     # not the body's 400
    finally:
        K.gate.release()


def test_queue_gate_rejects_concurrent_admissions_without_overcommit():
    """Concurrent contenders cannot over-admit or lose the active slot."""
    gate = server.Gate(0)
    gate.enter()
    results = []
    lock = threading.Lock()

    def contender():
        try:
            gate.enter()
        except server.QueueFull:
            with lock:
                results.append("rejected")
        else:
            with lock:
                results.append("entered")
            gate.release()

    threads = [threading.Thread(target=contender) for _ in range(32)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results == ["rejected"] * 32
    assert gate.rejected == 32
    assert gate.admitted == 1
    gate.release()
    assert gate.admitted == 0
    assert gate.waiting == 0


def test_full_queue_is_429_with_retry_after(monkeypatch):
    class _FullGate(object):
        max_queue = 8
        rejected = 0
        waiting = 0

        def pre_reject(self):
            return "the server is busy: 8 request(s) queued (KINDI_QUEUE_MAX=8)"

        def enter(self):
            raise server.QueueFull("the server is busy: 8 request(s) queued (KINDI_QUEUE_MAX=8)")

        def release(self):
            pass

    monkeypatch.setattr(server, "Gate", lambda n: _FullGate())
    K = _FakeKindi()
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": ""}, log=lambda *a: None)
    with TestClient(app) as client:
        for path, payload in (("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
                              ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                       "stream": True}),
                              ("/api/generate", {"prompt": "hi"})):
            r = client.post(path, json=payload)
            assert r.status_code == 429, r.text
            assert r.headers["retry-after"] == "1"
            assert r.json()["error"]["type"] == "server_busy"
    assert K.last_req is None               # rejected before the engine ran


def test_metrics_endpoint_reports_the_model_and_queue(app_client):
    client, _ = app_client
    r = client.get("/metrics")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/plain")
    body = r.text
    assert "kindi_up 1" in body
    assert 'kindi_model_info{model="bonsai2-2b",ctx="4096",head="exact"} 1' in body
    assert "kindi_queue_max %d" % server.MAX_QUEUE in body
    assert "kindi_queue_depth 0" in body
    assert "kindi_requests_rejected_total 0" in body
    assert "kindi_rate_limit_per_min 0" in body
    assert "kindi_rate_limited_total 0" in body
    assert "kindi_cache_errors_total 0" in body
    assert "kindi_last_generation_ttft_seconds 0.000" in body


def test_last_generation_reports_ttft_in_seconds():
    """The health-side summary keeps TTFT as a duration, not a per-step rate."""
    server.LAST.clear()
    try:
        server._note_last({
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            "timing": {"prompt_s": 1.0, "ttft_s": 1.25, "gen_s": 2.0, "gen_tok_s": 0.5},
        }, 10.0, 11.25)
        assert server.LAST["ttft_s"] == 1.25
        assert server.LAST["prompt_s"] == 1.0
        assert server.LAST["write_tps"] == 0.5
    finally:
        server.LAST.clear()


def test_metrics_reports_the_tandem_probe_when_it_is_on(app_client):
    _, K = app_client
    K.eng.timing_summary = lambda: {"tokens": 128, "cpu_ms_per_token": 74.7, "gpu_ms_per_token": 8.1,
                                    "transfer_ms_per_token": 3.09, "head_ms_per_token": 17.6,
                                    "total_ms_per_token": 103.4, "transfers_per_token": 7.0}
    body = app_client[0].get("/metrics").text
    assert "kindi_tandem_tokens_total 128" in body
    assert "kindi_tandem_cpu_ms_per_token 74.700" in body
    assert "kindi_tandem_gpu_ms_per_token 8.100" in body
    assert "kindi_tandem_transfer_ms_per_token 3.090" in body
    assert "kindi_tandem_head_ms_per_token 17.600" in body
    assert "kindi_tandem_total_ms_per_token 103.400" in body
    assert "kindi_tandem_transfers_per_token 7.000" in body


def test_metrics_omits_the_tandem_probe_when_it_is_off(app_client):
    client, _ = app_client
    body = client.get("/metrics").text
    assert "kindi_tandem_tokens_total" not in body
    assert "kindi_tandem_total_ms_per_token" not in body


def test_metrics_reports_the_prompt_cache_telemetry(app_client):
    # the main prompt cache exposes the same telemetry shape as the Gemma 4 cache (D3)
    _, K = app_client
    K.runner.metrics = lambda: {"budget_bytes": 1000, "used_bytes": 400, "peak_bytes": 700,
                                "checkpoints": 2, "parked": 1, "evictions": 3,
                                "evicted_bytes": 300, "checkpoints_dropped": 2, "parked_dropped": 1}
    body = app_client[0].get("/metrics").text
    assert "kindi_cache_budget_bytes 1000" in body
    assert "kindi_cache_used_bytes 400" in body
    assert "kindi_cache_peak_bytes 700" in body
    assert "kindi_cache_checkpoints 2" in body
    assert "kindi_cache_parked 1" in body
    assert "kindi_cache_evictions_total 3" in body
    assert "kindi_cache_evicted_bytes_total 300" in body
    assert "kindi_cache_checkpoints_dropped_total 2" in body
    assert "kindi_cache_parked_dropped_total 1" in body


def test_metrics_and_ollama_endpoints_need_the_api_key(auth_client):
    client, _ = auth_client
    for path in ("/metrics", "/api/tags"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"Authorization": "Bearer secret-token"}).status_code == 200


def test_ollama_tags_lists_the_model(app_client):
    client, _ = app_client
    r = client.get("/api/tags")
    assert r.status_code == 200, r.text
    model = r.json()["models"][0]
    assert model["name"] == "bonsai2-2b" and model["model"] == "bonsai2-2b"
    assert model["details"]["format"] == "kindi"


def test_ollama_stream_pump_exception_is_reported(app_client):
    """`events` catches `Exception`; a BaseException from the worker propagates to the
    pump future. The relay must retrieve it, send an error line and end instead of
    leaving the client waiting for END."""
    client, K = app_client

    def broken(req, cancel=None):
        raise KeyboardInterrupt("pump died")
        yield  # pragma: no cover

    K.generate = broken
    r = client.post("/api/chat", json={"model": "bonsai2-2b",
                                       "messages": [{"role": "user", "content": "hi"}],
                                       "stream": True})
    assert r.status_code == 200, r.text
    assert "internal server error" in r.text
    assert K.gate.admitted == 0


def test_an_error_after_done_does_not_append_another_sse_event(app_client, monkeypatch):
    """[DONE] is terminal: a turn-save failure after it must not produce a second event."""
    client, K = app_client
    calls = []

    def fail_after_turn(locked=False):
        calls.append(1)
        raise RuntimeError("turn save failed")

    monkeypatch.setattr(K, "after_turn", fail_after_turn)
    r = client.post("/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "hi"}], "stream": True})
    assert r.status_code == 200, r.text
    assert r.text.rstrip().endswith("data: [DONE]"), r.text
    assert "internal server error" not in r.text
    assert calls == [1], "the failing save hook still has to run"


def test_ollama_stream_worker_failure_releases_the_gate(app_client):
    """The NDJSON pump owns the gate; an engine exception becomes an error line, and the
    slot returns to zero instead of leaking on the streaming path."""
    client, K = app_client

    def broken(req, cancel=None):
        raise RuntimeError("engine died")
        yield  # pragma: no cover - keeps this a generator

    K.generate = broken
    r = client.post("/api/chat", json={"model": "bonsai2-2b",
                                       "messages": [{"role": "user", "content": "hi"}],
                                       "stream": True})
    assert r.status_code == 200, r.text
    assert "internal server error" in r.text
    assert K.gate.admitted == 0


def test_ollama_chat_streams_ndjson(app_client):
    client, _ = app_client
    r = client.post("/api/chat", json={"model": "bonsai2-2b",
                                       "messages": [{"role": "user", "content": "hi"}],
                                       "stream": True})
    assert r.status_code == 200, r.text
    events = [json.loads(line) for line in r.text.splitlines() if line.strip()]
    assert events[0] == {"model": "bonsai2-2b", "created_at": events[0]["created_at"], "done": False,
                         "message": {"role": "assistant", "content": "ok"}}
    assert events[-1]["done"] is True and events[-1]["eval_count"] == 1
    assert events[-1]["message"]["content"] == ""


def test_a_streaming_response_releases_its_turn_registration(app_client):
    client, K = app_client
    r = client.post("/api/chat", json={"model": "bonsai2-2b",
                                       "messages": [{"role": "user", "content": "hi"}],
                                       "stream": True})
    assert r.status_code == 200, r.text
    assert K.turns_begun == 1
    assert K.turns_done.wait(2) and K.turns_ended == 1


def test_the_keepalive_response_releases_its_turn_registration(app_client):
    client, K = app_client
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}],
                                                      "kindi_keepalive": True})
    assert r.status_code == 200, r.text
    assert K.turns_begun == 1
    assert K.turns_done.wait(2) and K.turns_ended == 1


def test_ollama_generate_maps_prompt_and_options(app_client):
    client, K = app_client
    r = client.post("/api/generate", json={"prompt": "hello", "stream": False,
                                           "options": {"temperature": 0, "num_predict": 7}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["response"] == "ok" and body["done"] is True
    assert body["prompt_eval_count"] == 3 and body["eval_count"] == 1
    assert K.last_req["messages"] == [{"role": "user", "content": "hello"}]
    assert K.last_req["temperature"] == 0 and K.last_req["max_tokens"] == 7


def test_a_full_body_admission_is_a_429(app_client, monkeypatch):
    client, _ = app_client

    async def busy(request):
        raise server.QueueFull("the server is busy: too many request bodies are being read")

    monkeypatch.setattr(server, "_read_json_body", busy)
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 429, r.text
    assert "Retry-After" in r.headers


def test_the_real_body_semaphore_returns_429_when_full(app_client):
    client, _ = app_client
    slots = client.app.state.body_slots
    held = 0
    while slots.acquire(blocking=False):
        held += 1
    assert held >= 1
    try:
        r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    finally:
        for _ in range(held):
            slots.release()
    assert r.status_code == 429, r.text
    assert "Retry-After" in r.headers


def test_anthropic_body_admission_uses_the_anthropic_error_envelope(app_client, monkeypatch):
    client, _ = app_client

    async def busy(request):
        raise server.QueueFull("the server is busy: too many request bodies are being read")

    monkeypatch.setattr(server, "_read_json_body", busy)
    r = client.post("/v1/messages", json={"model": "x", "max_tokens": 1,
                                          "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 429, r.text
    assert r.json()["type"] == "error"
    assert r.json()["error"]["type"] == "overloaded_error"


def test_models_reports_whether_turns_can_be_saved(app_client):
    client, K = app_client
    assert client.get("/v1/models").json()["data"][0]["meta"]["saved_turns"] is True
    K.supports_saved_turns = False
    assert client.get("/v1/models").json()["data"][0]["meta"]["saved_turns"] is False


def test_health_reports_whether_turns_can_be_saved(app_client):
    client, K = app_client
    assert client.get("/health").json()["saved_turns"] is True
    K.supports_saved_turns = False
    K.turn_saves_unsupported = 2
    body = client.get("/health").json()
    assert body["saved_turns"] is False
    assert body["saved_turns_unsupported"] == 2


def test_prompt_preflight_refuses_when_its_bounded_workers_are_full():
    import asyncio

    sem = threading.BoundedSemaphore(1)
    assert sem.acquire(blocking=False)

    async def run():
        with pytest.raises(server.QueueFull, match="bounded tokenization workers"):
            await server._bounded_async(sem, lambda req: [1], {})

    asyncio.run(run())
    sem.release()


def test_prompt_preflight_counts_inside_and_releases_its_slot():
    import asyncio

    sem = threading.BoundedSemaphore(1)
    seen = []

    async def run():
        assert await server._bounded_async(sem, lambda req: seen.append(req) or [1, 2], {"x": 1}) == [1, 2]
        assert await server._bounded_async(sem, lambda req: [3], {"x": 2}) == [3]

    asyncio.run(run())
    assert seen == [{"x": 1}]


@pytest.mark.parametrize("stream", (False, True))
def test_ollama_saves_the_turn_after_a_successful_answer(app_client, stream):
    """Both Ollama success paths used to return without queueing the end-of-turn save."""
    client, K = app_client
    body = {"model": "bonsai2-2b", "messages": [{"role": "user", "content": "hi"}]}
    if stream:
        body["stream"] = True
    r = client.post("/api/chat", json=body)
    assert r.status_code == 200, r.text
    assert K.after_turn_saved.wait(2)            # the non-stream path schedules the save after the answer
    assert K.after_turns == [True]


@pytest.mark.parametrize("stream", (False, True))
def test_ollama_generate_saves_the_turn_after_a_successful_answer(app_client, stream):
    client, K = app_client
    body = {"prompt": "hello"}
    if stream:
        body["stream"] = True
    r = client.post("/api/generate", json=body)
    assert r.status_code == 200, r.text
    assert K.after_turn_saved.wait(2)
    assert K.after_turns == [True]


@pytest.mark.parametrize("stream", (False, True))
def test_ollama_cancelled_answer_does_not_save_the_turn(app_client, stream):
    """Both Ollama paths must skip the save when the client went away."""
    client, K = app_client
    original = K.generate

    def cancelled(req, cancel=None):
        cancel.set()                    # a client that disconnected during generation
        yield from original(req, cancel)

    K.generate = cancelled
    r = client.post("/api/chat", json={"model": "bonsai2-2b", "stream": stream,
                                       "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    assert not K.after_turn_saved.is_set()


def test_a_failed_spec_begin_still_clears_the_busy_state():
    class _SpecFail(_StopEngine):
        def __init__(self):
            self.ends = 0

        def spec_begin(self, *args):
            raise RuntimeError("spec begin failed")

        def spec_end(self):
            self.ends += 1

    seen = {}
    with pytest.raises(RuntimeError, match="spec begin"):
        _drive_stop([], eng=_SpecFail(), seen=seen)
    K = seen["K"]
    assert K.busy["active"] is False
    assert K.runner.idles == 1
    assert K.eng.ends == 1


def test_a_failed_first_sample_still_clears_the_busy_state():
    class _SampleFail(_StopEngine):
        def __init__(self):
            self.ends = 0

        def spec_begin(self, *args):
            return None

        def spec_end(self):
            self.ends += 1

    seen = {}

    def fail(*args, **kwargs):
        raise RuntimeError("sample failed")

    with pytest.raises(RuntimeError, match="sample"):
        _drive_stop([], sample=fail, eng=_SampleFail(), seen=seen)
    K = seen["K"]
    assert K.busy["active"] is False
    assert K.runner.idles == 1
    assert K.eng.ends == 1


def test_closing_a_required_tool_stream_clears_the_busy_state():
    """A required tool call yields its forced prefix before the decode loop's finally; closing there must clean up."""
    class _CloseEngine(_StopEngine):
        def __init__(self):
            self.ends = 0

        def spec_begin(self, *args):
            return None

        def spec_end(self):
            self.ends += 1

    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    K = _constrained_kindi([])
    K.eng = _CloseEngine()
    req = {"messages": [{"role": "user", "content": "weather?"}], "max_tokens": 128,
           "temperature": 0.0, "top_p": 1.0, "top_k": 0, "tools": tools,
           "tool_choice": "required"}
    stream = K.generate(req)
    kind, prefix = next(stream)
    assert kind == "text" and prefix
    stream.close()
    assert K.busy["active"] is False
    assert K.runner.idles == 1
    assert K.eng.ends == 1


def test_repeat_window_matches_the_old_prompt_plus_reply_slices():
    """The incremental window must equal the old prompt+reply slice, including a long prompt."""
    rng = np.random.RandomState(7)
    for prompt_len in (40, 2048):
        for rlast in (1, 2, 5, 64, -1):
            prompt = [int(x) for x in rng.randint(0, 8, size=prompt_len)]
            for n in (0, 1, 3, 70):
                gen = [int(x) for x in rng.randint(0, 8, size=n)]
                got = server._RepeatWindow(prompt, rlast, 1.5).update(gen)[1]
                want = set((prompt + gen)[-rlast:] if rlast > 0 else prompt + gen)
                assert got == want, (prompt_len, rlast, n)


def test_repeat_penalty_reuses_one_window_instead_of_rebuilding_it():
    seen, ids, picks = [], [], []

    def sample(*args, **kwargs):
        recent = args[6][1]
        seen.append(set(recent))
        ids.append(id(recent))
        tok = next(i for i in range(256) if i not in recent)
        picks.append(tok)
        return tok

    _drive_stop([], req_extra={"max_tokens": 2, "repeat_penalty": 1.5, "repeat_last_n": 1}, sample=sample)
    assert len(seen) == 2
    assert ids[0] == ids[1]                    # one set, not a rebuild per token
    assert seen[1] == {picks[0]}               # repeat_last_n=1: only the token just generated


def test_repeat_penalty_window_stays_bounded_on_a_long_prompt():
    seen = []

    def sample(*args, **kwargs):
        recent = args[6][1]
        seen.append((set(recent), id(recent)))
        return next(i for i in range(256) if i not in recent)

    long_prompt = "the quick brown fox " * 100
    _drive_stop([], req_extra={"max_tokens": 2, "repeat_penalty": 1.5, "repeat_last_n": 64,
                               "messages": [{"role": "user", "content": long_prompt}]}, sample=sample)
    assert 0 < len(seen[0][0]) <= 64 and 0 < len(seen[1][0]) <= 64
    assert seen[0][1] == seen[1][1]       # the same window set is updated, never rebuilt


def test_presence_penalty_is_accepted_and_forwarded(app_client):
    client, K = app_client
    good = client.post("/v1/chat/completions",
                       json={"messages": [{"role": "user", "content": "hello"}], "presence_penalty": 1.5})
    assert good.status_code == 200, good.text
    assert K.last_req["presence_penalty"] == 1.5
    low = client.post("/v1/chat/completions",
                      json={"messages": [{"role": "user", "content": "hello"}], "presence_penalty": -2})
    assert low.status_code == 200, low.text
    assert K.last_req["presence_penalty"] == -2


def test_ollama_presence_penalty_maps_to_the_request(app_client):
    client, K = app_client
    r = client.post("/api/generate", json={"prompt": "hello", "stream": False,
                                           "options": {"presence_penalty": 1.2}})
    assert r.status_code == 200, r.text
    assert K.last_req["presence_penalty"] == 1.2


def test_ollama_malformed_messages_is_400_before_the_engine(app_client):
    client, K = app_client
    r = client.post("/api/chat", json={"messages": "nope"})
    assert r.status_code == 400, r.text
    assert K.last_req is None


@pytest.mark.parametrize("stream", (False, True))
def test_image_part_is_400_without_vision_weights(app_client, stream):
    client, K = app_client
    payload = {
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Describe this image."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]}],
    }
    if stream:
        payload["stream"] = True
    bad = client.post("/v1/chat/completions", json=payload)
    assert bad.status_code == 400, bad.text
    assert "no vision weights" in bad.json()["error"]["message"]
    assert K.last_req is None
    assert K.runner.eng.resets == 0
    assert K.runner.tokens == [1, 2, 3]

    good = client.post("/v1/chat/completions",
                       json={"messages": [{"role": "user", "content": "hello"}]})
    assert good.status_code == 200, good.text
    assert good.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 3


def test_an_image_part_is_400_even_when_the_pack_declares_vision(monkeypatch, tmp_path):
    """A manifest flag must not unlock acceptance: no build has a projector to serve it."""
    pack = tmp_path / "vision-pack"
    pack.mkdir()
    (pack / "kindi_pack.json").write_text('{"model": "bonsai2-2b", "vision": true}',
                                           encoding="utf-8")
    K = _FakeKindi()
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": "", "pack": str(pack)},
                            log=lambda *a: None)
    with TestClient(app) as client:
        bad = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Describe this image."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ]}],
        })
    assert bad.status_code == 400, bad.text
    message = bad.json()["error"]["message"]
    assert "projector" in message, message
    assert "mmproj" in message, message
    assert K.last_req is None


def test_a_validated_grammar_is_reused_instead_of_compiled_twice(monkeypatch):
    """Validation compiles the automaton to answer a bad grammar early; generation reuses it."""
    from kindi import gbnf, jsongrammar

    compiled = []
    real_from_string = gbnf.Grammar.from_string.__func__

    def counting_from_string(cls, text):
        compiled.append(text)
        return real_from_string(cls, text)

    monkeypatch.setattr(gbnf.Grammar, "from_string", classmethod(counting_from_string))
    req = {"messages": [{"role": "user", "content": "hello"}],
           "response_format": {"type": "grammar", "grammar": 'root ::= "a"'}}
    server._validate_request(req)
    assert compiled == ['root ::= "a"']
    grammar = server._response_format_grammar(req["response_format"], req)
    assert compiled == ['root ::= "a"'], "the decode path compiled the same grammar again"
    assert grammar is req["_grammar"]

    schemas = []
    real_schema = jsongrammar.grammar_from_schema

    def counting_schema(schema):
        schemas.append(schema)
        return real_schema(schema)

    monkeypatch.setattr(jsongrammar, "grammar_from_schema", counting_schema)
    req = {"messages": [{"role": "user", "content": "hello"}],
           "response_format": {"type": "json_schema", "json_schema": {
               "schema": {"type": "object",
                          "properties": {"a": {"type": "integer"}},
                          "required": ["a"]}}}}
    server._validate_request(req)
    assert len(schemas) == 1
    schema_grammar = server._response_format_grammar(req["response_format"], req)
    assert len(schemas) == 1, "the decode path built the schema automaton again"
    assert schema_grammar is req["_grammar"]


def test_ollama_images_are_400_without_vision_weights(app_client):
    client, K = app_client
    cases = (
        ("/api/chat", {"messages": [{"role": "user", "content": "describe",
                                      "images": ["AAAA"]}], "stream": True}),
        ("/api/generate", {"prompt": "describe", "images": ["AAAA"], "stream": False}),
    )
    for path, payload in cases:
        r = client.post(path, json=payload)
        assert r.status_code == 400, (path, r.text)
        assert "no vision weights" in r.json()["error"]["message"]
        assert K.last_req is None
        assert K.runner.eng.resets == 0
        assert K.runner.tokens == [1, 2, 3]


def test_the_tokenize_routes_enforce_the_same_body_cap(app_client):
    """`_read_json_body` is the documented 16 MiB cap; the tokenize/detokenize routes used
    `await request.json()`, so a LAN client could make those two allocate an unbounded body."""
    client, K = app_client
    client.app.state.max_body_bytes = 512
    raw = b'{"content":"' + b"x" * 1024 + b'"}'
    for path in ("/v1/tokenize", "/detokenize"):
        bad = client.post(path, content=raw, headers={"content-type": "application/json"})
        assert bad.status_code == 413, (path, bad.text)
        assert bad.json()["error"]["type"] == "request_too_large"

    good = client.post("/v1/tokenize", json={"content": "hello"})
    assert good.status_code == 200, good.text          # the capped reader did not break the route
    assert good.json()["count"] == 5


def test_tokenize_bounds_text_and_validates_flags(app_client):
    """A huge string was tokenized synchronously on the event loop; the route now caps it first."""
    client, K = app_client
    seen = []
    K.encode_text = lambda text, special=True: seen.append((text, special)) or [1, 2]
    huge = client.post("/v1/tokenize", json={"content": "x" * (server.MAX_TOKENIZE_CHARS + 1)})
    assert huge.status_code == 400, huge.text
    assert huge.json()["error"]["param"] == "content"
    assert seen == [], "the oversized text reached encode_text"
    for key in ("return_tokens", "add_special_tokens"):
        bad = client.post("/v1/tokenize", json={"content": "hi", key: "yes"})
        assert bad.status_code == 400, (key, bad.text)
        assert bad.json()["error"]["param"] == key
    plain = client.post("/v1/tokenize", json={"content": "hi", "return_tokens": 0, "add_special_tokens": 0})
    assert plain.status_code == 200, plain.text
    assert "tokens" not in plain.json()
    assert seen == [("hi", False)]


def test_detokenize_rejects_bad_ids_and_caps_the_list(app_client):
    """`int()` coercion accepted floats, bools and arbitrary strings; decode ran on the event loop."""
    client, _ = app_client
    for payload in ({"tokens": [1.5]}, {"tokens": [True]}, {"tokens": "1 2"}, {"tokens": [999]},
                    {"tokens": [-1]}, {}):
        r = client.post("/v1/detokenize", json=payload)
        assert r.status_code == 400, (payload, r.text)
        assert r.json()["error"]["param"] == "tokens"
    too_many = client.post("/v1/detokenize", json={"tokens": [1] * (server.MAX_DETOKENIZE_IDS + 1)})
    assert too_many.status_code == 400, too_many.text
    good = client.post("/v1/detokenize", json={"tokens": [65, 66]})
    assert good.status_code == 200, good.text
    assert good.json()["content"] == "xx"


def test_tokenize_validates_messages_and_tools_before_counting(app_client):
    """A malformed chat prompt is a 400, not a TypeError from the counting path."""
    client, K = app_client
    counted = []
    K.check_prompt = lambda req: counted.append(req) or [7, 8]
    base = {"messages": [{"role": "user", "content": "hello"}]}
    cases = (
        {"messages": "not a list"},
        {"messages": []},
        {"messages": [{"content": "no role"}]},
        {"messages": [{"role": "user", "content": 3}]},
        {"messages": [{"role": "assistant", "content": None, "tool_calls": "not a list"}]},
        dict(base, tools="not a list"),
        dict(base, tools=[{"type": "function", "function": {}}]),
        dict(base, tools=[{"type": "function", "function": {"name": "f", "parameters": "not an object"}}]),
    )
    for payload in cases:
        r = client.post("/v1/tokenize", json=payload)
        assert r.status_code == 400, (payload, r.text)
        assert r.json()["error"]["type"] == "invalid_request_error"
    assert counted == [], "an invalid request reached K.check_prompt"

    valid = dict(base, tools=[{"type": "function", "function": {
        "name": "lookup", "parameters": {"type": "object"}}}])
    r = client.post("/v1/tokenize", json=valid)
    assert r.status_code == 200, r.text
    assert r.json()["count"] == 2
    assert len(counted) == 1 and counted[0]["stream"] is False


def test_a_dry_run_that_cannot_count_is_an_error_not_a_fit(app_client):
    """A preflight is acted on, so a counting failure must not answer `fits: true` with 0 tokens:
    the swallowed exception used to make every such run look like it fit."""
    client, K = app_client

    def boom(req):
        raise RuntimeError("cuda fault")

    K.check_prompt = boom
    r = client.post("/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "hello"}], "dry_run": True})
    assert r.status_code == 500, r.text
    assert "could not be counted" in r.json()["error"]["message"]
    assert "fits" not in r.json()


def _shared_prefix(a, b):
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def _message_tokens(req):
    return [ord(ch) for m in req.get("messages") or [] for ch in str(m.get("content") or "")]


class _PrefixKindi(_FakeKindi):
    """A stub whose reply is derived from the shared prefix, not the new suffix."""

    def __init__(self):
        super().__init__()
        self.runner.tokens = []
        self.last_cached = None

    def generate(self, req, cancel=None):
        ids = _message_tokens(req)
        cached = _shared_prefix(self.runner.tokens, ids)
        shared = ids[:cached] if cached else ids
        reply = "reply: " + "".join(chr(c) for c in shared)
        self.runner.tokens = ids
        self.last_req = req
        self.last_cached = cached
        self.stats["requests"] += 1
        self.stats["prompt_tokens"] += len(ids)
        self.stats["cached_tokens"] += cached
        self.stats["completion_tokens"] += 1
        yield "text", reply
        yield "done", {
            "content": reply, "tool_calls": [], "reasoning": "", "finish": "stop", "logprobs": None,
            "usage": {"prompt_tokens": len(ids), "completion_tokens": 1, "total_tokens": len(ids) + 1,
                      "prompt_tokens_details": {"cached_tokens": cached}},
            "timing": {"prompt_s": 0.0, "gen_s": 0.0, "gen_tok_s": 0.0},
        }


def test_shared_prefix_reports_cached_tokens_and_identical_reply(monkeypatch, tmp_path):
    pack = tmp_path / "text-pack"
    pack.mkdir()
    (pack / "kindi_pack.json").write_text('{"model": "bonsai2-2b"}', encoding="utf-8")
    K = _PrefixKindi()
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": "", "pack": str(pack)},
                            log=lambda *a: None)

    with TestClient(app) as client:
        first = client.post("/v1/chat/completions",
                            json={"messages": [{"role": "user", "content": "shared prefix"}]})
        second = client.post("/v1/chat/completions",
                             json={"messages": [{"role": "user", "content": "shared prefix plus suffix"}]})

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    first_body, second_body = first.json(), second.json()
    prefix = len("shared prefix")
    assert first_body["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert second_body["usage"]["prompt_tokens_details"]["cached_tokens"] == prefix
    assert K.last_cached == prefix
    assert K.stats["cached_tokens"] == prefix
    assert first_body["choices"][0]["message"]["content"] == second_body["choices"][0]["message"]["content"]
    assert first_body["choices"][0]["message"]["content"] == "reply: shared prefix"


def test_oversized_body_is_413_and_keeps_the_prompt_cache(app_client):
    client, K = app_client
    client.app.state.max_body_bytes = 512
    raw = b'{"messages":[{"role":"user","content":"' + b"x" * 1024 + b'"}]}'
    bad = client.post("/v1/chat/completions", content=raw,
                      headers={"content-type": "application/json"})
    assert bad.status_code == 413, bad.text
    assert bad.json()["error"]["type"] == "request_too_large"
    assert K.runner.eng.resets == 0
    assert K.runner.tokens == [1, 2, 3]

    good = client.post("/v1/chat/completions",
                       json={"messages": [{"role": "user", "content": "hello"}]})
    assert good.status_code == 200, good.text
    assert good.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 3


def test_unknown_reasoning_effort_is_a_400_naming_the_field():
    """Round-5 audit 5.1: the 2.5 vocabulary is checked in request validation, so the 400 names the field.

    The old path raised the renderer's plain ValueError out of check_prompt(), which the chat route already
    turned into a 400 - but a field-less one, and only after the engine had been asked to render.
    """
    messages = [{"role": "user", "content": "hi"}]
    with pytest.raises(server.RequestError) as caught:
        server._validate_request({"messages": messages, "reasoning_effort": "max"}, variant="bonsai27")
    assert caught.value.param == "reasoning_effort"
    assert "Unexpected reasoning effort" in str(caught.value)
    # the aliases are accepted, and a pack without the 2.5 template has no effort vocabulary to check
    server._validate_request({"messages": messages, "reasoning_effort": "high"}, variant="bonsai27")
    server._validate_request({"messages": messages, "chat_template_kwargs": {"reasoning_effort": "low"}},
                             variant="bonsai27")
    server._validate_request({"messages": messages, "reasoning_effort": "max"}, variant="qwen35")


class _FaultEngine(_FakeKindi):
    """`sampling.EngineFault` out of the generator body: the non-finite-logits case, from the server's side."""

    def generate(self, req, cancel=None):
        yield "text", "ok"
        raise sampling.EngineFault("sampling distribution: logits contain NaN or Inf")


def test_an_engine_fault_answers_500_server_error_not_400(monkeypatch, tmp_path):
    """A non-finite logit vector is the pack or the kernel, not the request: it must reach the existing
    `server_error` envelope on both generating routes, or a monitor keyed on 5xx never sees a corrupt
    pack while the client is told to fix its (valid) request. The envelope types are unchanged."""
    pack = tmp_path / "p"
    pack.mkdir()
    (pack / "kindi_pack.json").write_text('{"model": "bonsai2-2b"}', encoding="utf-8")
    K = _FaultEngine()
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": "", "pack": str(pack)},
                            log=lambda *a: None)
    body = {"model": "bonsai2-2b", "messages": [{"role": "user", "content": "hi"}]}
    with TestClient(app) as client:
        buffered = client.post("/v1/chat/completions", json=body)
        assert buffered.status_code == 500, buffered.text
        error = buffered.json()["error"]
        assert error["type"] == "server_error", error
        assert "NaN" in error["message"], error
        assert K.stats.get("errors") == 1               # _after_engine_error ran: the cache was dropped
        with client.stream("POST", "/v1/chat/completions", json=dict(body, stream=True)) as stream:
            text = "".join(stream.iter_text())
    assert "server_error" in text and "NaN" in text, text[-400:]
    assert K.stats.get("errors") == 2               # the SSE path drops the cache too
    # the Anthropic route has its own envelope (api_error, not server_error) and its own two paths
    anth = {"model": "claude-sonnet-4", "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]}
    buffered = client.post("/v1/messages", json=anth)
    assert buffered.status_code == 500, buffered.text
    assert buffered.json()["error"]["type"] == "api_error", buffered.json()
    assert K.stats.get("errors") == 3
    with client.stream("POST", "/v1/messages", json=dict(anth, stream=True)) as stream:
        text = "".join(stream.iter_text())
    assert "api_error" in text and "NaN" in text, text[-400:]
    assert K.stats.get("errors") == 4


def test_the_catch_all_500_logs_and_keeps_the_request_id(monkeypatch, tmp_path):
    """An exception outside the route-level handlers must still be logged and carry its request id."""
    app, _K, lines = _access_app(monkeypatch, tmp_path, log_json=1)

    @app.get("/__boom")
    def boom():
        raise RuntimeError("cannot open C:\\secret\\model.bin")

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/__boom", headers={"X-Request-ID": "req-test"})
    assert response.status_code == 500
    assert response.headers["x-request-id"] == "req-test"
    assert response.json()["error"]["message"] == "internal server error"
    assert "secret" not in response.text
    assert any("req-test" in line and "failed" in line for line in lines)
    assert any('"request_id": "req-test"' in line and '"status": 500' in line for line in lines)


def test_a_streaming_engine_error_logs_the_originating_request_id(monkeypatch, tmp_path):
    """The generator runs on the scheduler thread, where _CURRENT is empty; meta must be passed in."""
    app, K, lines = _access_app(monkeypatch, tmp_path, log_json=1)

    def boom(req, cancel=None):
        raise RuntimeError("cannot open C:\\secret\\model.bin")

    K.generate = boom
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions",
                        json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
                        headers={"X-Request-ID": "stream-request"})
    assert r.status_code == 200, r.text
    assert "internal server error" in r.text and "secret" not in r.text
    assert any("stream-request" in line and "failed" in line for line in lines), lines


def test_responses_returns_a_non_streaming_object(app_client):
    client, _ = app_client
    r = client.post("/v1/responses", json={"model": "bonsai2-2b", "input": "hello"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "response" and body["status"] == "completed"
    assert body["output"][0]["content"][0]["text"] == "ok"
    assert body["usage"]["input_tokens"] == 3


def test_responses_streams_the_translated_events(app_client):
    client, _ = app_client
    r = client.post("/v1/responses", json={"input": "hello", "stream": True})
    assert r.status_code == 200, r.text
    assert "event: response.output_text.delta" in r.text
    assert "event: response.completed" in r.text
    assert '"text": "ok"' in r.text


def test_responses_releases_the_chat_turn_registration(app_client):
    """The inner chat response's background task must run for both response shapes."""
    client, K = app_client
    K._closed, K._closing, K._turn_saves = False, False, 0
    K._turn_saves_cv = threading.Condition()
    K._active_cancels = set()
    K.begin_turn = MethodType(server.Kindi.begin_turn, K)
    K.turn_done = MethodType(server.Kindi.turn_done, K)
    for body in ({"input": "hello"}, {"input": "hello", "stream": True}):
        r = client.post("/v1/responses", json=body)
        assert r.status_code == 200, r.text
        assert K._turn_saves == 0, body
        assert K._active_cancels == set()


@pytest.mark.parametrize("stream", (False, True))
def test_a_closing_server_refuses_new_chat_work(app_client, stream):
    """A request that arrives during shutdown must not generate under a closing engine."""
    client, K = app_client
    K._closing = True
    K.begin_turn = lambda: False
    r = client.post("/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "hi"}], "stream": stream})
    assert r.status_code == 503, r.text
    assert "shutting down" in r.text
    assert K.calls == 0


def test_responses_releases_the_turn_when_the_client_disconnects(app_client):
    """The inner chat background must run when the outer Responses stream is closed early.

    `TestClient.stream` buffers the response, so this drives the ASGI app directly and sends the
    `http.disconnect` message once generation has started.
    """
    client, K = app_client
    K._closed, K._closing, K._turn_saves = False, False, 0
    K._turn_saves_cv = threading.Condition()
    K._active_cancels = set()
    K.begin_turn = MethodType(server.Kindi.begin_turn, K)
    K.turn_done = MethodType(server.Kindi.turn_done, K)
    started = threading.Event()

    def slow(req, cancel=None):
        started.set()
        for _ in range(100):
            if cancel is not None and cancel.is_set():
                return
            time.sleep(0.01)
            yield "text", "x"

    K.generate = slow
    raw = json.dumps({"input": "hi", "stream": True}).encode()

    async def scenario():
        gone = asyncio.Event()
        first = [True]

        async def receive():
            if first[0]:
                first[0] = False
                return {"type": "http.request", "body": raw, "more_body": False}
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": "/v1/responses",
                 "raw_path": b"/v1/responses", "query_string": b"", "root_path": "",
                 "headers": [(b"content-type", b"application/json"),
                             (b"content-length", str(len(raw)).encode())],
                 "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 8000)}
        task = asyncio.ensure_future(client.app(scope, receive, send))
        for _ in range(500):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set(), "generation never started"
        gone.set()
        await asyncio.wait_for(task, 10)

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(scenario())
    finally:
        loop.close()
    assert K._turn_saves == 0
    assert K._active_cancels == set()


def test_responses_non_stream_disconnect_returns_cancelled(app_client):
    """On disconnect the drain task must stop before events() is closed; the handler returns 400."""
    client, K = app_client
    K._closed, K._closing, K._turn_saves = False, False, 0
    K._turn_saves_cv = threading.Condition()
    K._active_cancels = set()
    K.begin_turn = MethodType(server.Kindi.begin_turn, K)
    K.turn_done = MethodType(server.Kindi.turn_done, K)
    started = threading.Event()

    def slow(req, cancel=None):
        started.set()
        for _ in range(1000):
            if cancel is not None and cancel.is_set():
                return
            time.sleep(0.01)
            yield "text", "x"

    K.generate = slow
    raw = json.dumps({"input": "hi", "stream": False}).encode()

    async def scenario():
        gone = asyncio.Event()
        first = [True]
        sent = []

        async def receive():
            if first[0]:
                first[0] = False
                return {"type": "http.request", "body": raw, "more_body": False}
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": "/v1/responses",
                 "raw_path": b"/v1/responses", "query_string": b"", "root_path": "",
                 "headers": [(b"content-type", b"application/json"),
                             (b"content-length", str(len(raw)).encode())],
                 "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 8000)}
        task = asyncio.ensure_future(client.app(scope, receive, send))
        for _ in range(500):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set(), "generation never started"
        gone.set()
        await asyncio.wait_for(task, 15)
        return sent

    loop = asyncio.new_event_loop()
    try:
        sent = loop.run_until_complete(scenario())
    finally:
        loop.close()
    start = next(m for m in sent if m["type"] == "http.response.start")
    assert start["status"] == 400
    assert K._turn_saves == 0
    assert K._active_cancels == set()


def test_responses_non_stream_inner_failure_returns_500(app_client, monkeypatch):
    """An exception in the inner event iterator must not leave a 200 partial response."""
    client, _ = app_client

    def fail(self, line):
        raise RuntimeError("translator failed")

    monkeypatch.setattr(server.responses_api.Stream, "line", fail)
    r = client.post("/v1/responses", json={"input": "hello"})
    assert r.status_code == 500, r.text
    assert r.json()["error"]["type"] == "server_error"
    assert "internal server error" in r.text and "translator failed" not in r.text


def test_responses_rejects_tool_choice_without_tools(app_client):
    client, _ = app_client
    r = client.post("/v1/responses", json={"input": "hello", "tool_choice": "required"})
    assert r.status_code == 400, r.text
    assert "tool_choice" in r.text


def test_responses_maps_a_chat_tool_call_to_a_function_call(app_client):
    client, K = app_client
    K.tool_calls = [{"id": "call_1", "type": "function", "function": {
        "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]
    r = client.post("/v1/responses", json={
        "input": "weather?", "tools": [{"type": "function", "name": "get_weather",
                                          "parameters": {"type": "object"}}]})
    assert r.status_code == 200, r.text
    calls = [item for item in r.json()["output"] if item["type"] == "function_call"]
    assert len(calls) == 1
    assert calls[0]["name"] == "get_weather"
    assert json.loads(calls[0]["arguments"]) == {"city": "Paris"}


def test_responses_echoes_the_flat_responses_request_shape(app_client):
    """The response object is wire-format Responses, not the chat body it was translated to."""
    client, K = app_client
    tools = [{"type": "function", "name": "get_weather",
              "description": "Get the current weather for a city",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
    choice = {"type": "function", "name": "get_weather"}
    K.tool_calls = [{"id": "call_1", "type": "function", "function": {
        "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]
    payload = {"input": "weather?", "tools": tools, "tool_choice": choice,
               "parallel_tool_calls": False, "metadata": {"trace": "abc"}}
    r = client.post("/v1/responses", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["tools"] == tools
    assert body["tool_choice"] == choice
    assert body["parallel_tool_calls"] is False
    assert body["metadata"] == {"trace": "abc"}

    r = client.post("/v1/responses", json=dict(payload, stream=True))
    assert r.status_code == 200, r.text
    first = next(line[6:] for line in r.text.splitlines()
                 if line.startswith("data: ") and '"type": "response.created"' in line)
    created = json.loads(first)["response"]
    assert created["tools"] == tools
    assert created["tool_choice"] == choice
    assert created["parallel_tool_calls"] is False
    assert created["metadata"] == {"trace": "abc"}


def test_an_unexpected_engine_error_is_generic_and_keeps_the_request_id(app_client):
    """A path or tensor name in an arbitrary exception is server-side only; the client gets the envelope."""
    client, K = app_client

    def boom(req, cancel=None):
        raise RuntimeError("cannot open C:\\secret\\model.bin")

    K.generate = boom
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 500, r.text
    assert r.json()["error"]["message"] == "internal server error"
    assert "secret" not in r.text and "model.bin" not in r.text
    assert r.headers.get("x-request-id"), "the request id must survive the error path"


def test_a_message_prompt_is_bounded_before_it_is_tokenized(app_client):
    """A body just under 16 MiB could carry a huge message; `/v1/tokenize` capped only plain text,
    so chat/count/tokenize rendered and tokenized it first. One shared bound now refuses it."""
    client, K = app_client
    seen = []
    K.check_prompt = lambda req: seen.append(req) or [1, 2]
    huge = "x" * (server.MAX_TOKENIZE_CHARS + 1)
    for path, payload in (
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": huge}]}),
        ("/v1/tokenize", {"messages": [{"role": "user", "content": huge}]}),
    ):
        r = client.post(path, json=payload)
        assert r.status_code == 400, (path, r.text)
        assert r.json()["error"]["param"] == "messages", (path, r.text)
    r = client.post("/v1/messages", json={"model": "stub", "max_tokens": 8,
                                          "messages": [{"role": "user", "content": huge}]})
    assert r.status_code == 400, r.text
    assert "messages content is too large" in r.text
    assert seen == [], "an oversized prompt reached the engine counter"


def test_prompt_size_walks_every_rendered_string_and_skips_images():
    """The old explicit list missed fields the templates render (`reasoning_content`, a tool
    function name); a recursive walk must count them while ignoring a base64 image payload."""
    from kindi import chat

    args = '{"x": 1}'
    req = {
        "messages": [
            {"role": "user", "content": "abc"},
            {"role": "user", "content": [{"type": "text", "text": "de"},
                                         {"type": "image_url", "image_url": {"url": "data:" + "x" * 100000}}]},
            {"role": "assistant", "content": "", "reasoning_content": "R" * 40,
             "tool_calls": [{"function": {"name": "N" * 30, "arguments": args}}]},
        ],
        "tools": [{"type": "function", "function": {"name": "f", "description": "d",
                                                     "parameters": {"type": "object", "properties": {
                                                         "image_url": {"type": "string"}}}}}],
    }
    from kindi.request_limits import prompt_chars
    size = prompt_chars(req)
    assert size >= 3 + 2 + 40 + 30 + len(args)
    assert size < 100000, "the image data URL was counted as prompt text"
    # a tool schema property named image_url is a schema, not an image part; its subtree counts
    schema_req = {"messages": [{"role": "user", "content": "hi"}],
                  "tools": [{"type": "function",
                             "function": {"name": "f",
                                          "parameters": {"type": "object",
                                                         "properties": {
                                                             "image_url": {
                                                                 "type": "string",
                                                                 "description": "D" * 5000}}}}}]}
    assert prompt_chars(schema_req) >= 5000
    rendered = chat.render(req["messages"], req["tools"], variant="qwen35")
    rendered = rendered[0] if isinstance(rendered, tuple) else rendered
    assert "R" * 40 in rendered and "N" * 30 in rendered


def test_rendered_non_content_fields_are_bounded_too(app_client):
    """A function name or reasoning body is not `content`, but a template renders it; the shared
    bound must reject it before the engine counter runs."""
    client, K = app_client
    seen = []
    K.check_prompt = lambda req: seen.append(req) or [1, 2]
    huge = "x" * (server.MAX_TOKENIZE_CHARS + 1)
    payloads = (
        {"messages": [{"role": "user", "content": "hi"},
                      {"role": "assistant", "content": "", "reasoning_content": huge}]},
        {"messages": [{"role": "user", "content": "hi"}],
         "tools": [{"type": "function", "function": {"name": huge,
                                                     "parameters": {"type": "object"}}}]},
    )
    payloads += (
        {"messages": [{"role": "user", "content": "hi"}],
         "tools": [{"type": "function", "function": {
             "name": "f", "parameters": {"type": "object", "properties": {
                 ("p" * (server.MAX_TOKENIZE_CHARS + 1)): {"type": "string"}}}}}]},
    )
    for payload in payloads:
        r = client.post("/v1/chat/completions", json=payload)
        assert r.status_code == 400, r.text
        assert r.json()["error"]["param"] == "messages", r.text
    assert seen == []


def test_the_engine_prompt_counter_refuses_an_oversized_message_prompt():
    """Count-only callers reach `Kindi.check_prompt` without `_validate_request`; the engine keeps
    the same bound, so no caller can tokenize an unbounded message prompt."""
    class Stub(object):
        nanbeige = None

    with pytest.raises(ValueError, match="too large to tokenize"):
        server.Kindi.check_prompt(Stub(), {
            "messages": [{"role": "user", "content": "x" * (server.MAX_TOKENIZE_CHARS + 1)}]})

def test_every_response_carries_the_security_headers(app_client):
    """The API is JSON/text only; nosniff and a deny-by-default CSP cost nothing and protect a
    browser that opens a route directly."""
    client, _ = app_client
    for path in ("/health", "/v1/models", "/not-a-route"):
        r = client.get(path)
        assert r.headers["x-content-type-options"] == "nosniff", (path, r.headers)
        assert r.headers["x-frame-options"] == "DENY", (path, r.headers)
        assert r.headers["referrer-policy"] == "no-referrer", (path, r.headers)
        assert "default-src 'none'" in r.headers["content-security-policy"], (path, r.headers)


def test_grammar_and_schema_sizes_are_bounded_before_compilation(app_client):
    """Grammar/schema compilation runs in the request path; a 16 MiB grammar must be a 400, not a
    long event-loop parse."""
    client, K = app_client
    huge_grammar = "root ::= " + '"a" | ' * (server.MAX_GRAMMAR_CHARS // 6) + '"b"'
    assert len(huge_grammar) > server.MAX_GRAMMAR_CHARS
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "grammar", "grammar": huge_grammar}})
    assert r.status_code == 400, r.text
    assert r.json()["error"]["param"] == "response_format", r.text
    huge_schema = {"type": "object", "properties": {
        "x": {"type": "string", "description": "D" * server.MAX_GRAMMAR_CHARS}}}
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": huge_schema}}})
    assert r.status_code == 400, r.text
    assert r.json()["error"]["param"] == "response_format", r.text
    assert K.last_req is None, "an oversized grammar reached the engine"

@pytest.mark.parametrize("image_type", ("image_url", "image", "input_image"))
def test_an_image_typed_tool_schema_is_still_prompt_text(app_client, image_type):
    """A JSON Schema property may set `type: image_url`; it is a schema node, not a content part.
    The bound must count its description, or a multi-megabyte tool schema reaches the renderer."""
    client, K = app_client
    huge = "A" * (server.MAX_TOKENIZE_CHARS + 1)
    payload = {"messages": [{"role": "user", "content": "hi"}],
               "tools": [{"type": "function", "function": {
                   "name": "f", "parameters": {"type": "object", "properties": {
                       "p": {"type": image_type, "description": huge}}}}}]}
    r = client.post("/v1/chat/completions", json=payload)
    assert r.status_code == 400, r.text
    assert r.json()["error"]["param"] == "messages", r.text
    assert K.last_req is None, "an oversized tool schema reached the engine"


def test_image_payloads_are_skipped_only_in_message_content():
    """The image exemption is a content-part concept: a sibling description and an image-typed
    tool schema still count, while the 100 KB data URL does not."""
    req = {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:" + "x" * 100000},
             "description": "D" * 5000},
            {"type": "text", "text": "ok"}]}],
        "tools": [{"type": "function", "function": {
            "name": "f", "parameters": {"type": "object", "properties": {
                "p": {"type": "image_url", "description": "T" * 7000}}}}}],
    }
    from kindi.request_limits import prompt_chars
    size = prompt_chars(req)
    assert size >= 12000, size
    assert size < 20000, "the image data URL was counted as prompt text"


def test_json_body_rejects_nonfinite_numbers_and_excessive_nesting(app_client):
    """Python's json.loads accepts NaN/Infinity and 1e9999 becomes inf; JSON does not. A deeply
    nested body must be a 400 before validation, not a RecursionError reported as a 500."""
    client, K = app_client
    base = b'{"messages": [{"role": "user", "content": "hi"}]'
    nested = b'{"x": ' + b'[' * (server.MAX_JSON_DEPTH + 1) + b'0' + b']' * (server.MAX_JSON_DEPTH + 1) + b'}'
    for raw in (base + b', "temperature": NaN}',
                base + b', "temperature": Infinity}',
                base + b', "temperature": -Infinity}',
                base + b', "temperature": 1e9999}',
                nested):
        r = client.post("/v1/chat/completions", content=raw, headers={"content-type": "application/json"})
        assert r.status_code == 400, (raw[:80], r.text)
        assert r.json()["error"]["type"] == "invalid_request_error"
    assert K.last_req is None, "a non-JSON-number body reached the engine"


def test_internal_request_keys_are_rejected_at_the_boundary(app_client):
    """`_kindi_check` is injected by check_prompt; a client copy used to survive into the real
    generation call and turn the response into a bare count with no done event."""
    client, K = app_client
    for key in ("_kindi_check", "_kindi_session", "_grammar"):
        r = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}], key: True})
        assert r.status_code == 400, (key, r.text)
        assert r.json()["error"]["param"] == key
    assert K.last_req is None


def test_streaming_responses_keep_the_security_headers(app_client):
    """The headers are added before the body streams; an SSE response must keep them."""
    client, _ = app_client
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "stream": True})
    assert r.status_code == 200, r.text
    assert r.headers["x-content-type-options"] == "nosniff", r.headers
    assert r.headers["x-frame-options"] == "DENY", r.headers
    assert r.headers["referrer-policy"] == "no-referrer", r.headers
    assert "default-src 'none'" in r.headers["content-security-policy"], r.headers
