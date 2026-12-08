"""Server-boundary contracts that the Python 3.10 runtime-pin lane runs.

The ordinary suite uses the modern Starlette TestClient API. This module uses
only the request/response surface shared with the pinned Starlette 0.19 client,
so the same product paths can be exercised on both dependency sets.
"""
import json
import threading

import pytest
from fastapi.testclient import TestClient

from kindi import sampling, server


class _Engine:
    ctx = 4096
    vocab = list(range(256))

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1


class _Runner:
    def __init__(self):
        self.eng = _Engine()
        self.tokens = [1, 2, 3]
        self.ckpt = {0: object()}


class _Kindi:
    cp = None
    supports_logprobs = False
    supports_saved_turns = True

    def __init__(self):
        self.cfg = {"model_name": "bonsai2-2b", "api_key": ""}
        self.pack_id = "fake"
        self.eng = _Engine()
        self.runner = _Runner()
        self.lock = threading.Lock()
        self.busy = {"active": False, "phase": "", "prompt_tokens": 0, "cached": 0,
                     "read": 0, "generated": 0, "started": 0.0}
        self.stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0,
                      "completion_tokens": 0, "gen_seconds": 0.0, "spec_passes": 0,
                      "spec_drafted": 0, "spec_accepted": 0}
        self.calls = 0
        self.reply = "ok"
        self.tool_calls = []
        self.t0 = 0.0

    def begin_turn(self):
        return True

    def turn_done(self):
        pass

    def head_active(self):
        return "exact"

    def encode_text(self, text, special=True):
        return [ord(c) % 256 for c in str(text)] or [1]

    def decode_ids(self, ids):
        return "x" * len(ids)

    def after_turn(self, locked=False):
        pass

    def drafting(self):
        return {"enabled": False, "method": None, "drafter": None, "last": None}

    def progress(self):
        return None

    def generate(self, req, cancel=None):
        if not isinstance(req.get("messages"), list):
            raise TypeError("messages must be a list")
        cached = len(self.runner.tokens)
        self.calls += 1
        yield "text", self.reply
        yield "done", {
            "content": self.reply, "tool_calls": self.tool_calls, "reasoning": "",
            "finish": "stop", "logprobs": None,
            "usage": {"prompt_tokens": cached, "completion_tokens": 1,
                      "total_tokens": cached + 1,
                      "prompt_tokens_details": {"cached_tokens": cached}},
            "timing": {"prompt_s": 0.0, "gen_s": 0.0, "gen_tok_s": 0.0},
        }


@pytest.fixture
def client(monkeypatch):
    kindi = _Kindi()
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: kindi)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": ""}, log=lambda *a: None)
    with TestClient(app) as test_client:
        yield test_client, kindi


def test_malformed_payload_is_400_and_a_valid_request_still_works(client):
    test_client, kindi = client
    bad = test_client.post("/v1/chat/completions", json={"messages": "not a list"})
    assert bad.status_code == 400, bad.text
    assert bad.json()["error"]["type"] == "invalid_request_error"
    assert kindi.runner.eng.resets == 0
    assert kindi.runner.tokens == [1, 2, 3]

    good = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert good.status_code == 200, good.text
    assert good.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 3
    assert kindi.runner.eng.resets == 0


def test_raw_nonfinite_json_is_400_before_the_engine(client):
    test_client, kindi = client
    raw = b'{"messages":[{"role":"user","content":"hello"}],"temperature":NaN}'
    bad = test_client.post(
        "/v1/chat/completions", data=raw,
        headers={"content-type": "application/json"},
    )
    assert bad.status_code == 400, bad.text
    assert "finite" in bad.json()["error"]["message"]
    assert kindi.runner.eng.resets == 0

    good = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert good.status_code == 200, good.text


def _stream_post(client, url, **kwargs):
    """Starlette 0.19 has `request(..., stream=True)`; the modern client has `.stream()`."""
    method = getattr(client, "stream", None)
    if callable(method):
        return method("POST", url, **kwargs)
    return client.request("POST", url, stream=True, **kwargs)


def _body_bytes(response):
    if hasattr(response, "iter_content"):
        return b"".join(response.iter_content())
    return response.read()


def test_streaming_response_is_sse_on_the_shared_client_api(client):
    test_client, kindi = client
    with _stream_post(
        test_client, "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], "stream": True},
    ) as response:
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        body = _body_bytes(response)
    lines = body.decode("utf-8").splitlines()
    events = [json.loads(line[len("data: "):]) for line in lines
              if line.startswith("data: ") and line != "data: [DONE]"]
    assert events
    assert "".join(choice["delta"].get("content", "")
                   for event in events for choice in event["choices"]) == "ok"
    assert events[-1]["choices"][0]["finish_reason"] == "stop"
    assert "data: [DONE]" in lines
    assert kindi.calls == 1


def test_oversized_body_is_413_and_then_a_valid_request_still_works(client):
    test_client, kindi = client
    test_client.app.state.max_body_bytes = 512
    raw = b'{"messages":[{"role":"user","content":"' + b"x" * 1024 + b'"}]}'
    bad = test_client.post(
        "/v1/chat/completions", data=raw,
        headers={"content-type": "application/json"},
    )
    assert bad.status_code == 413, bad.text
    assert bad.json()["error"]["type"] == "request_too_large"
    assert kindi.runner.eng.resets == 0

    good = test_client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )
    assert good.status_code == 200, good.text


class _FaultKindi(_Kindi):
    def generate(self, req, cancel=None):
        yield "text", "ok"
        raise sampling.EngineFault("logits contain NaN")


def test_an_engine_fault_is_500_server_error_on_the_shared_client_api(monkeypatch):
    kindi = _FaultKindi()
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: kindi)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": ""}, log=lambda *a: None)
    with TestClient(app) as test_client:
        response = test_client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hello"}]},
        )
        anthropic = test_client.post(
            "/v1/messages",
            json={"model": "claude-sonnet-4", "max_tokens": 8,
                  "messages": [{"role": "user", "content": "hello"}]},
        )
        with _stream_post(
            test_client, "/v1/messages",
            json={"model": "claude-sonnet-4", "max_tokens": 8,
                  "messages": [{"role": "user", "content": "hello"}], "stream": True},
        ) as streamed_anthropic:
            streamed_body = _body_bytes(streamed_anthropic)
    assert response.status_code == 500, response.text
    error = response.json()["error"]
    assert error["type"] == "server_error", error
    assert "NaN" in error["message"], error
    assert anthropic.status_code == 500, anthropic.text
    assert anthropic.json()["error"]["type"] == "api_error", anthropic.json()
    assert "NaN" in anthropic.json()["error"]["message"], anthropic.json()
    assert b"api_error" in streamed_body and b"NaN" in streamed_body, streamed_body[-400:]
    assert kindi.runner.eng.resets == 3, "every engine fault must invalidate the prompt cache"


def test_health_metrics_and_security_headers_on_the_shared_client_api(client):
    test_client, _ = client
    health = test_client.get("/health")
    metrics = test_client.get("/metrics")
    models = test_client.get("/v1/models")
    assert health.status_code == 200, health.text
    assert metrics.status_code == 200, metrics.text
    assert models.status_code == 200, models.text
    assert "default-src 'none'" in models.headers["content-security-policy"]
    assert models.headers["x-content-type-options"] == "nosniff"


def test_api_key_is_required_on_the_shared_client_api(monkeypatch):
    kindi = _Kindi()
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: kindi)
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": "secret"}, log=lambda *a: None)
    with TestClient(app) as test_client:
        assert test_client.get("/v1/models").status_code == 401
        assert test_client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert test_client.get(
            "/v1/models", headers={"Authorization": "Bearer secret"}
        ).status_code == 200
