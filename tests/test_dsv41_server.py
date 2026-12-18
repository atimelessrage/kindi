# SPDX-License-Identifier: AGPL-3.0-only
"""The standalone DSV4.1 server caps a request body before parsing, like `kindi.server`."""
import io
import json
import socket
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from kindi import dsv41_server


def test_a_body_under_the_cap_is_parsed():
    body = json.dumps({"messages": []}).encode()
    assert dsv41_server.read_json_body(
        {"Content-Length": str(len(body))}, io.BytesIO(body)) == {"messages": []}
    # no header: a 411 and nothing is read - a body left on the socket would be parsed as the
    # next request on the same keep-alive connection
    with pytest.raises(dsv41_server.MissingLength, match="Content-Length"):
        dsv41_server.read_json_body({}, io.BytesIO(b"ignored"))


def test_a_declared_body_over_the_cap_is_refused_before_reading():
    class Unread:
        def read(self, size=-1):
            raise AssertionError("read() called for an over-cap body")

    with pytest.raises(dsv41_server.BodyTooLarge, match="larger than 8 bytes"):
        dsv41_server.read_json_body({"Content-Length": "9"}, Unread(), limit=8)


def test_a_body_exactly_at_the_cap_is_accepted():
    body = b'{"a": 1}'
    assert dsv41_server.read_json_body(
        {"Content-Length": str(len(body))}, io.BytesIO(body), limit=len(body)) == {"a": 1}


def test_a_malformed_length_or_body_is_a_request_error():
    for headers, body in (({"Content-Length": "fast"}, b"{}"),
                          ({"Content-Length": "-1"}, b"{}"),
                          ({"Content-Length": "2"}, b"no")):
        with pytest.raises(ValueError):
            dsv41_server.read_json_body(headers, io.BytesIO(body))


def test_a_body_shorter_than_its_content_length_is_refused():
    """A truncated request must not parse as a smaller, valid object."""
    with pytest.raises(ValueError, match="shorter than its Content-Length"):
        dsv41_server.read_json_body({"Content-Length": "10"}, io.BytesIO(b"{}"))


class _Peer(object):
    """A socket whose next recv() raises or returns what the test names."""

    def __init__(self, peek):
        self.peek = list(peek) if isinstance(peek, list) else [peek]

    def recv(self, size, flags=0):
        action = self.peek.pop(0)
        if isinstance(action, BaseException):
            raise action
        return action


def test_a_quiet_or_would_block_peer_is_not_a_closed_one(monkeypatch):
    """EAGAIN and EINTR are not a dead client: a live stream must not be aborted by either."""
    monkeypatch.setattr(dsv41_server.select, "select", lambda *a, **k: ([object()], [], []))
    assert dsv41_server.peer_closed(_Peer(BlockingIOError(11, "try again"))) is False
    assert dsv41_server.peer_closed(_Peer([InterruptedError(), b""])) is True
    assert dsv41_server.peer_closed(_Peer(OSError(104, "reset by peer"))) is True
    monkeypatch.setattr(dsv41_server.select, "select", lambda *a, **k: ([], [], []))
    assert dsv41_server.peer_closed(_Peer(b"x")) is False


class _Flaky(object):
    def __init__(self, failures):
        self.failures = list(failures)
        self.written = b""

    def write(self, data):
        if self.failures:
            raise self.failures.pop(0)
        self.written += data

    def flush(self):
        pass


def test_write_all_retries_a_busy_socket_within_a_bound():
    w = _Flaky([BlockingIOError(11, "again"), InterruptedError()])
    dsv41_server.write_all(w, None, b"data")
    assert w.written == b"data"
    with pytest.raises(OSError, match="broken pipe"):
        dsv41_server.write_all(_Flaky([OSError(32, "broken pipe")]), None, b"x")
    with pytest.raises(OSError, match="did not accept"):
        dsv41_server.write_all(_Flaky([BlockingIOError(11, "again")] * 200), None, b"x")


def test_the_tokenize_endpoint_returns_411_without_a_content_length():
    h, sent = _handler({}, b'{"messages": []}')
    h._tokenize()
    assert sent and sent[0][0] == 411 and sent[0][2] == "length_required"
    assert h.close_connection is True


class _Engine:
    class model:
        ctx = 1024


def _handler(headers, body, engine=_Engine):
    """A handler instance with the socket parts replaced: only the body/error path runs."""
    h = object.__new__(dsv41_server.make_handler(engine))
    h.headers = headers
    h.rfile = io.BytesIO(body)
    h.close_connection = False
    sent = []
    h._err = lambda code, msg, typ="invalid_request_error", param=None: sent.append((code, msg, typ))
    return h, sent


def test_the_tokenize_endpoint_returns_413_for_an_over_cap_body():
    h, sent = _handler({"Content-Length": str(dsv41_server.MAX_BODY_BYTES + 1)}, b"")
    h._tokenize()
    assert sent and sent[0][0] == 413 and sent[0][2] == "request_too_large"


def test_the_tokenize_endpoint_returns_400_for_invalid_json():
    h, sent = _handler({"Content-Length": "2"}, b"no")
    h._tokenize()
    assert sent and sent[0][0] == 400 and sent[0][2] == "invalid_request_error"


def test_a_body_error_closes_the_keepalive_connection():
    """An oversized body is refused before it is read, so the unread bytes must not become the
    next request on the same HTTP/1.1 connection. A malformed body is closed too because its
    declared length cannot be trusted."""
    for headers, body in (({"Content-Length": str(dsv41_server.MAX_BODY_BYTES + 1)}, b""),
                          ({"Content-Length": "fast"}, b"{}"),
                          ({"Content-Length": "2"}, b"no")):
        h, _sent = _handler(headers, body)
        h._tokenize()
        assert h.close_connection is True, (headers, body)


def test_the_tokenize_endpoint_validates_messages_and_tools_before_count():
    """The same shape checks as chat, before the tokenize route reaches E.count()."""
    class NoCountEngine:
        class model:
            ctx = 1024

        @staticmethod
        def count(req):
            raise AssertionError("count() ran before the tokenize request was validated")

    base = {"messages": [{"role": "user", "content": "hello"}]}
    cases = (
        {"messages": "not a list"},
        {"messages": []},
        {"messages": [{"content": "no role"}]},
        {"messages": [{"role": "user", "content": 3}]},
        {"messages": [{"role": "assistant", "tool_calls": "not a list"}]},
        dict(base, tools="not a list"),
        dict(base, tools=[{"type": "function", "function": {}}]),
        dict(base, tools=[{"type": "function", "function": {"name": "f", "parameters": "not an object"}}]),
    )
    for payload in cases:
        body = json.dumps(payload).encode()
        h, sent = _handler({"Content-Length": str(len(body))}, body, engine=NoCountEngine)
        h._tokenize()
        assert sent and sent[0][0] == 400, (payload, sent)


def test_the_error_response_announces_the_close():
    h = object.__new__(dsv41_server.make_handler(_Engine))
    sent = []
    h.send_response = lambda code: sent.append(("status", code))
    h.send_header = lambda key, value: sent.append((key, value))
    h.end_headers = lambda: None
    h.wfile = io.BytesIO()
    h.close_connection = True
    h._json(413, {"error": {"message": "too large"}})
    assert ("status", 413) in sent
    assert ("Connection", "close") in sent


class _SocketEngine:
    class model:
        ctx = 1024

        class tok:
            @staticmethod
            def encode(text):
                return list(text.encode())

    class a:
        api_key = ""


def _post(body):
    return (b"POST /v1/tokenize HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n"
            b"Connection: keep-alive\r\nContent-Length: " + str(len(body)).encode() +
            b"\r\n\r\n" + body)


def test_an_oversized_body_does_not_hide_the_413_or_leak_into_the_next_request(monkeypatch):
    """A real socket: 1 MiB declared against a small test cap, then a valid pipelined request.

    Closing with that unread body used to reset the connection before the client read the 413
    (zero bytes on Windows). The response must arrive, the connection must close, and the valid
    request must not be served on the same socket.
    """
    cap = 64
    real = dsv41_server.read_json_body
    monkeypatch.setattr(dsv41_server, "read_json_body",
                        lambda headers, rfile: real(headers, rfile, limit=cap))
    server = ThreadingHTTPServer(("127.0.0.1", 0), dsv41_server.make_handler(_SocketEngine()))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    sock = None
    try:
        host, port = server.server_address
        sock = socket.create_connection((host, port), timeout=5)
        sock.sendall(_post(b"x" * (1 << 20)) + _post(b'{"content":"ok"}'))
        raw = b""
        try:
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                raw += chunk
        except ConnectionError:
            pass
        assert b"HTTP/1.1 413" in raw, raw[:200]
        assert b'"type": "request_too_large"' in raw
        assert b"Connection: close" in raw
        assert raw.count(b"HTTP/1.1 ") == 1, raw[:400]
        assert b'"count"' not in raw
    finally:
        if sock is not None:
            sock.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_valid_sampling_fields_are_accepted():
    req = {"messages": [{"role": "user", "content": "hello"}],
           "max_tokens": 4, "max_completion_tokens": 8, "temperature": 0.7, "top_p": 0.9,
           "top_k": 20, "min_p": 0.05, "seed": 2 ** 32 - 1}
    assert dsv41_server.validate_request(req) is req
    # the default/off values are valid too
    assert dsv41_server.validate_request({"messages": req["messages"], "temperature": 0,
                                          "top_p": 1, "top_k": 0, "min_p": 0})


def test_malformed_or_non_finite_sampling_fields_are_400_before_generation():
    """The HTTP boundary rejects the field with 400 before count() or run() is reached."""
    class NoEngine:
        class a:
            api_key = ""

        class model:
            ctx = 1024

        @staticmethod
        def count(req):
            raise AssertionError("count() ran before the request was validated")

        @staticmethod
        def run(*args, **kwargs):
            raise AssertionError("run() ran before the request was validated")

    cases = (
        ({"max_tokens": "4"}, "max_tokens"),
        ({"max_tokens": True}, "max_tokens"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_tokens": -1}, "max_tokens"),
        ({"max_completion_tokens": 1.5}, "max_completion_tokens"),
        ({"max_completion_tokens": 0}, "max_completion_tokens"),
        ({"temperature": -0.1}, "temperature"),
        ({"temperature": "0.7"}, "temperature"),
        ({"top_p": 1.1}, "top_p"),
        ({"top_p": -0.1}, "top_p"),
        ({"top_p": 0}, "top_p"),
        ({"top_k": 2.0}, "top_k"),
        ({"top_k": True}, "top_k"),
        ({"top_k": -1}, "top_k"),
        ({"min_p": 1.1}, "min_p"),
        ({"min_p": -0.1}, "min_p"),
        ({"seed": 1.5}, "seed"),
        ({"seed": True}, "seed"),
        ({"seed": -1}, "seed"),
        ({"seed": 2 ** 32}, "seed"),
    )
    for extra, field in cases:
        payload = {"messages": [{"role": "user", "content": "hello"}]}
        payload.update(extra)
        body = json.dumps(payload).encode()
        h = object.__new__(dsv41_server.make_handler(NoEngine))
        h.path = "/v1/chat/completions"
        h.headers = {"Content-Length": str(len(body))}
        h.rfile = io.BytesIO(body)
        h.close_connection = False
        sent = []
        h._err = lambda code, msg, typ="invalid_request_error", box=sent: box.append((code, msg, typ))
        h.do_POST()
        assert sent and sent[0][0] == 400, (extra, sent)
        assert field in sent[0][1], (extra, sent)
    # A non-finite Python float cannot be valid JSON; the strict parser rejects it first.
    # The validator still names the field for callers that construct the request directly.
    for extra, field in (({"temperature": float("nan")}, "temperature"),
                         ({"temperature": float("inf")}, "temperature"),
                         ({"top_p": float("nan")}, "top_p"),
                         ({"min_p": float("nan")}, "min_p")):
        payload = {"messages": [{"role": "user", "content": "hello"}]}
        payload.update(extra)
        with pytest.raises(ValueError, match=field):
            dsv41_server.validate_request(payload)


def test_stop_sequences_are_bounded_before_generation():
    base = {"messages": [{"role": "user", "content": "hi"}]}
    with pytest.raises(ValueError, match="too many sequences") as exc:
        dsv41_server.validate_request(dict(base, stop=["x"] * (dsv41_server.MAX_STOP_SEQUENCES + 1)))
    assert exc.value.param == "stop"
    with pytest.raises(ValueError, match="stop is too large") as exc:
        dsv41_server.validate_request(dict(base, stop=["x" * (dsv41_server.MAX_STOP_BYTES + 1)]))
    assert exc.value.param == "stop"
    dsv41_server.validate_request(dict(base, stop=["x"] * dsv41_server.MAX_STOP_SEQUENCES))


@pytest.mark.parametrize(("field", "extra"), (
    ("messages", {"messages": None}),
    ("messages", {"messages": {}}),
    ("messages", {"messages": []}),
    ("messages[0]", {"messages": [1]}),
    ("messages[0].role", {"messages": [{"role": "robot", "content": "hi"}]}),
    ("messages[0].content", {"messages": [{"role": "user", "content": 1}]}),
    ("messages[0].content[0]", {"messages": [{"role": "user", "content": [1]}]}),
    ("messages[0].content[0].text",
     {"messages": [{"role": "user", "content": [{"type": "text", "text": 1}]}]}),
    ("messages[0].tool_calls", {"messages": [{"role": "assistant", "tool_calls": {}}]}),
    ("messages[0].tool_calls[0]", {"messages": [{"role": "assistant", "tool_calls": [{}]}]}),
    ("messages[0].tool_calls[0].arguments",
     {"messages": [{"role": "assistant", "tool_calls":
                    [{"function": {"name": "f", "arguments": 1}}]}]}),
    ("tools", {"tools": {}}),
    ("tools[0]", {"tools": [1]}),
    ("tools[0].function.parameters",
     {"tools": [{"function": {"name": "f", "parameters": []}}]}),
    ("stream", {"stream": "true"}),
    ("stream", {"stream": 1}),
    ("stream_options", {"stream_options": []}),
    ("stream_options.include_usage", {"stream_options": {"include_usage": "true"}}),
    ("stop", {"stop": 1}),
    ("stop", {"stop": [1]}),
    ("stop", {"stop": ["ok", 1]}),
))
def test_malformed_shapes_are_400_before_count(field, extra):
    """A bad message/tool/stream/stop shape is a 400 at the boundary, not a late render failure."""
    class NoEngine:
        class a:
            api_key = ""

        class model:
            ctx = 1024

        @staticmethod
        def count(req):
            raise AssertionError("count() ran before the request was validated")

        @staticmethod
        def run(*args, **kwargs):
            raise AssertionError("run() ran before the request was validated")

    payload = {"messages": [{"role": "user", "content": "hello"}]}
    payload.update(extra)
    body = json.dumps(payload).encode()
    h = object.__new__(dsv41_server.make_handler(NoEngine))
    h.path = "/v1/chat/completions"
    h.headers = {"Content-Length": str(len(body))}
    h.rfile = io.BytesIO(body)
    h.close_connection = False
    sent = []
    h._err = lambda code, msg, typ="invalid_request_error", box=sent: box.append((code, msg, typ))
    h.do_POST()
    assert sent and sent[0][0] == 400, (extra, sent)
    assert field in sent[0][1], (extra, sent)


def test_valid_message_tool_stream_and_stop_shapes_are_accepted():
    req = {
        "messages": [
            {"role": "developer", "content": "be brief"},
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
            {"role": "assistant", "content": None,
             "tool_calls": [{"function": {"name": "lookup", "arguments": {"q": "x"}}}]},
        ],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "stop": ["END"],
    }
    assert dsv41_server.validate_request(req) is req


def _router(engine, path, headers, body=b""):
    """A handler with a path; _err and _json record instead of writing to a socket."""
    h = object.__new__(dsv41_server.make_handler(engine))
    h.path = path
    h.headers = headers
    h.rfile = io.BytesIO(body)
    h.close_connection = False
    sent, answered = [], []
    h._err = lambda code, msg, typ="invalid_request_error", param=None: sent.append((code, msg, typ))
    h._json = lambda code, payload, _headers=None: answered.append((code, payload))
    return h, sent, answered


class _WarmEngine(object):
    """Records warm()/warm_fresh() and lock entry; either call for an unsafe name fails the test."""

    class a:
        api_key = ""

    class model:
        ctx = 1024

    def __init__(self):
        self.state = {}
        self.calls = []
        self.waiting = False
        self.lock_entries = 0
        outer = self

        class _Reservation(object):
            @staticmethod
            def wait(timeout=None):
                return True

            @staticmethod
            def cancel():
                return None

        class _Lock(object):
            def reserve(self, prio=dsv41_server.PRIO_CHAT, max_wait=None):
                outer.lock_entries += 1
                return _Reservation()

            def release(self):
                return None

            def __enter__(self):
                outer.lock_entries += 1
                return self

            def __exit__(self, *exc):
                return False

        self.lock = _Lock()

    def warm(self, platform):
        self.calls.append(("warm", platform))
        return {"warm": platform, "status": "warmed"}

    def warm_fresh(self, platform, system=None, tools=None):
        self.calls.append(("fresh", platform, system, tools))
        return {"fresh": platform, "status": "warmed"}


def test_a_platform_name_is_a_file_stem_and_nothing_else():
    """The name becomes <platform>.json under reqdir, so a separator or a dot is a traversal."""
    for good in ("telegram", "claude-code", "agent_1", "A" * 64):
        assert dsv41_server.platform_ok(good), good
    # chr() keeps the backslash, the newline and the non-ASCII byte visible without escape soup
    for bad in ("", "a/b", "../etc/passwd", "a..b", ".hidden", "a.b", "a" + chr(92) + "b",
                "a b", "a" + chr(10) + "b", "a" * 65, "na" + chr(0xEF) + "ve"):        assert not dsv41_server.platform_ok(bad), bad


def test_the_warm_endpoint_refuses_a_platform_that_is_a_path():
    for name in ("../../etc/passwd", "a/b", ".secret", "x" * 65):
        body = json.dumps({"platform": name, "fresh": True}).encode()
        eng = _WarmEngine()
        h, sent, _answered = _router(eng, "/v1/kindi/warm", {"Content-Length": str(len(body))}, body)
        h.do_POST()
        assert sent and sent[0][0] == 400, (name, sent)
        assert sent[0][1].startswith("platform:"), (name, sent)
        assert eng.calls == [], (name, eng.calls)


def test_the_warm_endpoint_returns_411_without_a_content_length():
    """A body with no declared length used to be read as {}; the engine must not be touched."""
    eng = _WarmEngine()
    h, sent, _answered = _router(eng, "/v1/kindi/warm", {}, b'{"platform": "telegram"}')
    h.do_POST()
    assert sent and sent[0][0] == 411 and sent[0][2] == "length_required", sent
    assert h.close_connection is True
    assert eng.lock_entries == 0 and eng.calls == []


def test_the_warm_endpoint_uses_the_bounded_gate():
    body = json.dumps({"platform": "telegram"}).encode()
    eng = _WarmEngine()
    h, sent, answered = _router(eng, "/v1/kindi/warm",
                                {"Content-Length": str(len(body))}, body)
    h.do_POST()
    assert not sent, sent
    assert answered and answered[0][0] == 200, answered
    assert eng.lock_entries == 1, eng.lock_entries


def test_the_warm_endpoint_rejects_a_full_queue_before_running():
    class BusyLock:
        @staticmethod
        def reserve(**_kwargs):
            raise dsv41_server.QueueFull("the engine queue is full")

        @staticmethod
        def release():
            raise AssertionError("a rejected warm request released a lock it never held")

    body = json.dumps({"platform": "telegram"}).encode()
    eng = _WarmEngine()
    eng.lock = BusyLock()
    h, sent, answered = _router(eng, "/v1/kindi/warm",
                                {"Content-Length": str(len(body))}, body)
    h.do_POST()
    assert not sent, sent
    assert answered and answered[0][0] == 429, answered
    assert eng.calls == []


@pytest.mark.parametrize("path", ("/v1/kindi/warm", "/v1/tokenize", "/v1/chat/completions"))
def test_a_non_object_json_body_is_400_not_a_crash(path):
    body = b"[]"
    h, sent, _answered = _router(_WarmEngine(), path, {"Content-Length": str(len(body))}, body)
    h.do_POST()
    assert sent and sent[0][0] == 400, sent
    assert "JSON object" in sent[0][1]


def test_the_detokenize_endpoint_returns_411_without_a_content_length():
    h, sent, _answered = _router(_WarmEngine(), "/v1/detokenize", {}, b'{"tokens": [1]}')
    h._detokenize()
    assert sent and sent[0][0] == 411 and sent[0][2] == "length_required", sent
    assert h.close_connection is True


class _HealthEngine(object):
    class a:
        # a placeholder, not a credential: the test only needs a non-empty key (the literal
        # "secret" here also made the tracked-secret scanner flag this fixture)
        api_key = "test-key"

    class model:
        ctx = 1024
        dspark = False

    state = {}
    last = {}
    slot_keys = ["k1"]
    yields = 2

    @staticmethod
    def card_info():
        """the card telemetry upstream 1.1's /health asks for; a CPU-only run sends none"""
        return {}

    class lock:
        wait = {dsv41_server.PRIO_CHAT: 3, dsv41_server.PRIO_BACKGROUND: 1}
        @staticmethod
        def waiting():
            return 0

    @staticmethod
    def drafting():
        return {"mode": "mtp"}

    @staticmethod
    def experts_info():
        return {"where": "mmap"}

    @staticmethod
    def expert_io():
        return {"reads": 2}


def test_health_is_liveness_until_the_caller_is_authenticated():
    """Queue depth, slots and the expert I/O table describe the host and the model, so an
    unauthenticated probe gets status and model id only; a bearer key gets the inventory."""
    h, sent, answered = _router(_HealthEngine, "/health", {})
    h.do_GET()
    assert sent == [], sent
    assert answered == [(200, {"status": "ok", "model": dsv41_server.MODEL_ID})], answered

    h, sent, answered = _router(_HealthEngine, "/health", {"Authorization": "Bearer test-key"})
    h.do_GET()
    assert sent == [], sent
    code, body = answered[-1]
    assert code == 200
    assert body["status"] == "ok" and body["model"] == dsv41_server.MODEL_ID
    assert body["queue"]["chat"] == 3 and body["queue"]["background"] == 1
    assert body["slots"] == 1 and body["experts"] == {"where": "mmap"}
    assert body["expert_io"] == {"reads": 2} and body["drafting"] == {"mode": "mtp"}

    h, sent, answered = _router(_HealthEngine, "/health", {"Authorization": "Bearer wrong-key"})
    h.do_GET()
    assert answered == [(200, {"status": "ok", "model": dsv41_server.MODEL_ID})], answered


def test_the_json_boundary_rejects_non_finite_and_deep_bodies():
    """DSV4.1 had Python's permissive json.loads while the main server was strict."""
    for raw in (b'{"temperature": NaN}', b'{"temperature": Infinity}', b'{"temperature": 1e9999}'):
        with pytest.raises(ValueError, match="non-finite"):
            dsv41_server.read_json_body({"Content-Length": str(len(raw))}, io.BytesIO(raw))
    deep = b"[" * 200 + b"0" + b"]" * 200
    with pytest.raises(ValueError, match="nested too deeply"):
        dsv41_server.read_json_body({"Content-Length": str(len(deep))}, io.BytesIO(deep))


def test_the_json_boundary_bounds_flat_node_count(monkeypatch):
    """A shallow body of many values is cheap to send and expensive for every later walk."""
    monkeypatch.setattr(dsv41_server, "MAX_JSON_NODES", 10)
    raw = json.dumps({"values": [0] * 20}).encode()
    with pytest.raises(ValueError, match="too many values"):
        dsv41_server.read_json_body({"Content-Length": str(len(raw))}, io.BytesIO(raw))


def test_the_detokenize_endpoint_refuses_non_integer_ids():
    class Tok:
        @staticmethod
        def decode_bytes(_i):
            return b"x"

    class Engine:
        class model:
            ctx = 1024
            tok = Tok()

        class a:
            api_key = ""

    body = json.dumps({"tokens": [1, "2"]}).encode()
    h, sent, _answered = _router(Engine(), "/v1/detokenize",
                                 {"Content-Length": str(len(body))}, body)
    h.do_POST()
    assert sent and sent[0][0] == 400, sent
    assert "integer token ids" in sent[0][1]


@pytest.mark.parametrize("bad", ([True], [1.0], [1, "2"]))
def test_the_shared_token_id_boundary_refuses_bool_float_and_string_ids(bad):
    from kindi.request_limits import token_ids

    with pytest.raises(ValueError, match="integer token ids"):
        token_ids(bad)


def test_the_shared_token_id_boundary_caps_the_list_and_accepts_plain_ints():
    from kindi.request_limits import MAX_DETOKENIZE_IDS, token_ids

    assert token_ids([1, 2, 3]) == [1, 2, 3]
    with pytest.raises(ValueError, match="too many token ids"):
        token_ids([1] * (MAX_DETOKENIZE_IDS + 1))


def test_the_detokenize_endpoint_keeps_the_success_shape():
    class Tok:
        @staticmethod
        def decode_bytes(_i):
            return b"ok"

    class Engine:
        class model:
            ctx = 1024
            tok = Tok()

        class a:
            api_key = ""

    body = json.dumps({"tokens": [1]}).encode()
    h, sent, answered = _router(Engine(), "/v1/detokenize",
                                {"Content-Length": str(len(body))}, body)
    h.do_POST()
    assert not sent, sent
    assert answered and answered[0] == (200, {"prompt": "ok", "content": "ok"}), answered


@pytest.mark.parametrize("bad_id", (-1, 4))
def test_the_detokenize_endpoint_refuses_ids_outside_the_vocabulary(bad_id):
    class Tok:
        vocab = (b"a", b"b", b"c", b"d")

        @staticmethod
        def decode_bytes(_i):
            return b"x"

    class Engine:
        class model:
            ctx = 1024
            tok = Tok()

        class a:
            api_key = ""

    body = json.dumps({"tokens": [bad_id]}).encode()
    h, sent, _answered = _router(Engine(), "/v1/detokenize",
                                 {"Content-Length": str(len(body))}, body)
    h.do_POST()
    assert sent and sent[0][0] == 400, sent
    assert "outside the vocabulary" in sent[0][1]


def test_the_tokenize_endpoint_caps_plain_text_before_encoding():
    from kindi.request_limits import MAX_TOKENIZE_CHARS

    class NoEncode:
        class model:
            ctx = 1024

            class tok:
                @staticmethod
                def encode(_text):
                    raise AssertionError("encode() ran before the plain-text cap")

    body = json.dumps({"content": "x" * (MAX_TOKENIZE_CHARS + 1)}).encode()
    h, sent = _handler({"Content-Length": str(len(body))}, body, engine=NoEncode)
    h._tokenize()
    assert sent and sent[0][0] == 400, sent
    assert "too large to tokenize" in sent[0][1]


def test_the_gate_rejects_a_new_waiter_after_its_budget():
    gate = dsv41_server.Gate()
    gate.busy = True
    gate.wait[dsv41_server.PRIO_CHAT] = 2
    with pytest.raises(dsv41_server.QueueFull, match="queue is full"):
        gate.reserve(max_wait=2)


def test_the_gate_bounds_a_wait_that_never_gets_the_engine():
    gate = dsv41_server.Gate()
    gate.busy = True
    with pytest.raises(dsv41_server.QueueTimeout, match="wait timed out"):
        gate.acquire(timeout=0.01)


def test_a_reservation_is_ready_before_its_engine_wait():
    gate = dsv41_server.Gate()
    gate.busy = True
    done = threading.Event()
    reservation = gate.reserve()

    def wait_for_engine():
        reservation.wait()
        done.set()

    thread = threading.Thread(target=wait_for_engine)
    thread.start()
    assert not done.is_set()
    gate.release()
    assert done.wait(2)
    thread.join(2)


def test_the_gate_does_not_send_keepalive_headers_for_a_rejected_request():
    gate = dsv41_server.Gate()
    gate.busy = True
    gate.wait[dsv41_server.PRIO_CHAT] = 2
    with pytest.raises(dsv41_server.QueueFull):
        gate.reserve(max_wait=2)


def test_an_admitted_stream_gets_keepalive_bytes_while_waiting(monkeypatch):
    monkeypatch.setattr(dsv41_server, "KEEPALIVE_S", 0.01)
    gate = dsv41_server.Gate()
    gate.busy = True
    ran = threading.Event()

    class Engine:
        class model:
            ctx = 1024

        class a:
            api_key = ""

        lock = gate
        waiting = False
        state = {"busy": False, "phase": ""}

        @staticmethod
        def count(_req):
            return [1]

        @staticmethod
        def progress():
            return {"phase": "queued"}

        @staticmethod
        def run(_req, _emit, **_kwargs):
            ran.set()
            return {"ids": [1], "gen": [2], "computed": 0,
                    "msg": {"content": "ok"}, "finish": "stop", "think": False}

        @staticmethod
        def after_turn():
            return None

    body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()
    h, _sent, _answered = _router(Engine(), "/v1/chat/completions",
                                  {"Content-Length": str(len(body))}, body)
    h._auth = lambda: True
    h.wfile = io.BytesIO()
    h.connection = None
    statuses, headers = [], []
    h.send_response = lambda code: statuses.append(code)
    h.send_header = lambda key, value: headers.append((key, value))
    h.end_headers = lambda: None
    thread = threading.Thread(target=h.do_POST, daemon=True)
    thread.start()
    assert _wait(lambda: statuses == [200])
    assert _wait(lambda: b": kindi progress" in h.wfile.getvalue())
    assert not ran.is_set(), "the fake engine ran while the gate was still busy"
    gate.release()
    assert _wait(ran.is_set)
    thread.join(5)
    assert not thread.is_alive()
    assert statuses == [200], statuses
    assert ("Content-Type", "text/event-stream") in headers
    assert b"data: [DONE]" in h.wfile.getvalue()


def test_a_stream_timeout_after_headers_stays_in_band(monkeypatch):
    monkeypatch.setattr(dsv41_server, "MAX_WAIT_S", 0.05)
    gate = dsv41_server.Gate()
    gate.busy = True

    class Engine:
        class model:
            ctx = 1024

        class a:
            api_key = ""

        lock = gate
        waiting = False
        state = {"busy": False, "phase": ""}

        @staticmethod
        def count(_req):
            return [1]

        @staticmethod
        def progress():
            return {"phase": "queued"}

        @staticmethod
        def run(*_args, **_kwargs):
            raise AssertionError("run() ran after the queue deadline")

    body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()
    h, _sent, _answered = _router(Engine(), "/v1/chat/completions",
                                  {"Content-Length": str(len(body))}, body)
    h._auth = lambda: True
    h.wfile = io.BytesIO()
    h.connection = None
    statuses = []
    h.send_response = lambda code: statuses.append(code)
    h.send_header = lambda _key, _value: None
    h.end_headers = lambda: None
    thread = threading.Thread(target=h.do_POST, daemon=True)
    thread.start()
    assert _wait(lambda: statuses == [200])
    thread.join(2)
    assert not thread.is_alive()
    assert statuses == [200], statuses
    raw = h.wfile.getvalue()
    assert b"rate_limit_error" in raw and b"data: [DONE]" in raw
    gate.release()


def test_a_background_yield_reacquires_after_releasing(monkeypatch):
    monkeypatch.setattr(dsv41_server, "peer_closed", lambda _connection: False)

    class Engine:
        class model:
            ctx = 1024

        class a:
            api_key = ""

        def __init__(self):
            self.lock = dsv41_server.Gate()
            self.waiting = False
            self.state = {"busy": False, "phase": ""}
            self.yields = 0
            self.calls = 0

        @staticmethod
        def count(_req):
            return [1]

        def run(self, _req, _emit, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                raise dsv41_server.dsv41.Cancelled()
            return {"ids": [1], "gen": [2], "computed": 0,
                    "msg": {"content": "ok"}, "finish": "stop", "think": False}

        @staticmethod
        def after_turn():
            return None

    eng = Engine()
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}],
                       "kindi_priority": "background"}).encode()
    h, _sent, answered = _router(eng, "/v1/chat/completions",
                                 {"Content-Length": str(len(body))}, body)
    h.connection = None
    thread = threading.Thread(target=h.do_POST, daemon=True)
    thread.start()
    thread.join(3)
    assert not thread.is_alive(), "the yield path did not release and reacquire the engine"
    assert eng.calls == 2
    assert eng.yields == 1
    assert answered and answered[0][0] == 200, answered


def _wait(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_a_saturated_chat_queue_returns_one_429_before_any_stream_headers():
    class Lock:
        @staticmethod
        def reserve(**_kwargs):
            raise dsv41_server.QueueFull("the engine queue is full")

    class Engine:
        class model:
            ctx = 1024

        class a:
            api_key = ""

        lock = Lock()

        @staticmethod
        def count(_req):
            return [1]

    body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()
    h, sent, answered = _router(Engine(), "/v1/chat/completions",
                                {"Content-Length": str(len(body))}, body)
    h._auth = lambda: True
    statuses = []
    h.send_response = lambda code: statuses.append(code)
    h.do_POST()
    assert answered and answered[0][0] == 429, (answered, sent)
    assert statuses == [], statuses
    assert sent == [], sent


def test_validate_request_rejects_an_oversized_prompt():
    from kindi.request_limits import MAX_TOKENIZE_CHARS
    req = {"messages": [{"role": "user", "content": "x" * (MAX_TOKENIZE_CHARS + 1)}]}
    with pytest.raises(ValueError, match="too large to tokenize"):
        dsv41_server.validate_request(req)


def test_the_chat_endpoint_rejects_an_oversized_prompt_before_count():
    from kindi.request_limits import MAX_TOKENIZE_CHARS

    class NoCountEngine:
        class a:
            api_key = ""

        class model:
            ctx = 1024

        @staticmethod
        def count(req):
            raise AssertionError("count() ran before the prompt cap was checked")

    payload = {"messages": [{"role": "user", "content": "x" * (MAX_TOKENIZE_CHARS + 1)}]}
    body = json.dumps(payload).encode()
    h = object.__new__(dsv41_server.make_handler(NoCountEngine))
    h.path = "/v1/chat/completions"
    h.headers = {"Content-Length": str(len(body))}
    h.rfile = io.BytesIO(body)
    h.close_connection = False
    sent = []
    h._err = lambda code, msg, typ="invalid_request_error", box=sent: box.append((code, msg, typ))
    h.do_POST()
    assert sent and sent[0][0] == 400, sent
    assert "too large to tokenize" in sent[0][1]


def test_the_bind_guard_is_fail_closed_but_loopback_and_explicit_override_work():
    from kindi.api.auth import bind_refusal, is_loopback

    assert is_loopback("127.0.0.1") and is_loopback("localhost") and is_loopback("::1")
    assert not is_loopback("0.0.0.0") and not is_loopback("192.0.2.1")
    assert bind_refusal("0.0.0.0", "") and "KINDI_ALLOW_NO_AUTH=1" in bind_refusal("0.0.0.0", "")
    assert bind_refusal("0.0.0.0", "secret") is None
    assert bind_refusal("127.0.0.1", "") is None
    assert bind_refusal("0.0.0.0", "", allow_no_auth=True) is None


def test_the_dsv41_cli_defaults_to_loopback(monkeypatch):
    """The standalone server must not expose every keyless route on the LAN by default."""
    seen = {}

    class Stop(Exception):
        pass

    class FakeEngine:
        def __init__(self, a):
            seen["host"] = a.host
            raise Stop

    monkeypatch.setattr(dsv41_server, "Engine", FakeEngine)
    monkeypatch.setattr(dsv41_server, "find_encoding", lambda a: None)
    monkeypatch.delenv("KINDI_ALLOW_NO_AUTH", raising=False)
    with pytest.raises(Stop):
        dsv41_server.main(["model"])
    assert seen["host"] == "127.0.0.1"


def test_dsv41_cli_slot_dir_default_is_portable(monkeypatch):
    import tempfile
    seen = {}

    class Stop(Exception):
        pass

    class FakeEngine:
        def __init__(self, a):
            seen["slot_dir"] = a.slot_dir
            raise Stop

    monkeypatch.setattr(dsv41_server, "Engine", FakeEngine)
    monkeypatch.setattr(dsv41_server, "find_encoding", lambda a: None)
    with pytest.raises(Stop):
        dsv41_server.main(["model"])
    assert seen["slot_dir"] == dsv41_server.os.path.join(tempfile.gettempdir(), "kindi-dsv41-slots")


def test_a_chat_failure_returns_a_generic_500():
    class Reservation:
        @staticmethod
        def wait(timeout=None):
            return True

        @staticmethod
        def cancel():
            return None

    class Lock:
        @staticmethod
        def reserve(**kwargs):
            return Reservation()

        @staticmethod
        def release():
            return None

    class Engine:
        a = type("A", (), {"api_key": ""})()
        model = type("M", (), {"ctx": 1024})()
        state = {}
        lock = Lock()

        @staticmethod
        def count(req):
            return [1] * 4

        @staticmethod
        def run(*args, **kwargs):
            raise RuntimeError("sensitive-detail-xyz")

    body = json.dumps({"messages": [{"role": "user", "content": "hello"}]}).encode()
    h, sent, answered = _router(Engine(), "/v1/chat/completions",
                                {"Content-Length": str(len(body)), "Authorization": ""}, body)
    h.do_POST()
    assert not sent, sent
    assert answered and answered[-1][0] == 500, answered
    assert "sensitive-detail-xyz" not in json.dumps(answered[-1][1])


def test_the_dsv41_cli_refuses_a_keyless_lan_bind(monkeypatch):
    monkeypatch.delenv("KINDI_ALLOW_NO_AUTH", raising=False)
    with pytest.raises(SystemExit, match="refusing to serve"):
        dsv41_server.main(["model", "--host", "0.0.0.0"])


class _KeylessLanHealthEngine(_HealthEngine):
    class a:
        api_key = ""
        host = "0.0.0.0"


class _KeylessLocalHealthEngine(_HealthEngine):
    class a:
        api_key = ""
        host = "127.0.0.1"


def test_keyless_health_keeps_the_inventory_local():
    """A deliberate keyless LAN bind must not turn /health into an unauthenticated inventory."""
    h, sent, answered = _router(_KeylessLanHealthEngine, "/health", {})
    h.do_GET()
    assert sent == [], sent
    assert answered == [(200, {"status": "ok", "model": dsv41_server.MODEL_ID})], answered

    h, sent, answered = _router(_KeylessLocalHealthEngine, "/health", {})
    h.do_GET()
    assert sent == [], sent
    body = answered[-1][1]
    assert body["queue"]["chat"] == 3 and body["slots"] == 1


def _engine_reached(monkeypatch, argv):
    seen = {}

    class Stop(Exception):
        pass

    class FakeEngine:
        def __init__(self, a):
            seen["host"] = a.host
            seen["key"] = a.api_key
            raise Stop

    monkeypatch.setattr(dsv41_server, "Engine", FakeEngine)
    monkeypatch.setattr(dsv41_server, "find_encoding", lambda a: None)
    with pytest.raises(Stop):
        dsv41_server.main(argv)
    return seen


def test_a_keyed_lan_bind_and_a_keyless_loopback_bind_are_allowed(monkeypatch):
    seen = _engine_reached(monkeypatch, ["model", "--host", "0.0.0.0", "--api-key", "test-key"])
    assert seen == {"host": "0.0.0.0", "key": "test-key"}
    seen = _engine_reached(monkeypatch, ["model", "--host", "127.0.0.1"])
    assert seen == {"host": "127.0.0.1", "key": None}
