# SPDX-License-Identifier: AGPL-3.0-only
"""The llama.cpp proxy's incremental path (REQ-0019 T4.6's backend half).

llama-server speaks SSE on `POST /completion` and reports its slot context on
`GET /props`. No server runs here: a fake streamer replays the wire documents,
so chunk boundaries, cancellation, stop strings, finish mapping and timings are
pinned CPU-only. The live gate (a real llama-server) is still open; these tests
do not claim it.

Requirement matrix
------------------
R1 incremental: generation consumes one upstream event at a time and yields the
   first token before the reply has finished (the old non-streaming replay is
   gone); the request asks for `stream: true`.
R2 mapping: a final `stop_type` of `limit` is `length`; `eos`/`word` are `stop`;
   an absent `stop_type` falls back to `truncated`.
R3 stop strings: a stop split across upstream chunks is cut before it is
   emitted, and the upstream iterator is closed.
R4 cancellation: a cancel set while the stream is open stops the next event,
   reports `cancelled`, and closes the upstream iterator.
R5 failures: an upstream error payload, a non-JSON chunk, a non-SSE reply, a
   stream with no data and a stream that ends without a terminal event are named
   `BackendUnavailable` errors, not silent empty replies.
R6 context: `load()` probes `/props` and records `default_generation_settings.n_ctx`
   (top-level `n_ctx` fallback); a missing or unusable route is reported, never
   guessed, and an unreachable server is probed only once.
R7 timings: `prompt_s`, `gen_s`, `gen_tok_s` and the usage counts come from
   llama-server's `timings` (top-level `tokens_evaluated`/`tokens_predicted`/
   `tokens_cached` are fallbacks); `ttft_s` is wall-clock from the first content
   event, and without timings a local wall-clock fallback is used.
R8 chunking invariance (property): splitting the same SSE transcript at
   arbitrary boundaries yields the same payloads, text and finish reason.
R9 stop safety (property): no emitted text ever contains a configured stop
   string; the emitted text is exactly the prefix before its first occurrence.
"""
import json

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from kindi.backends import registry
from kindi.backends.base import CancelToken, SamplingParams
from kindi.backends.llamacpp import LlamaCppBackend, _sse_payloads

BASE = "http://127.0.0.1:8080"
TIMINGS = {
    "prompt_n": 5,
    "prompt_ms": 10.0,
    "prompt_per_second": 500.0,
    "predicted_n": 3,
    "predicted_ms": 30.0,
    "predicted_per_second": 100.0,
}


def _sse(event):
    return "data: " + json.dumps(event) + "\n\n"


def _token(content):
    return _sse({"content": content, "stop": False})


def _final(content="", timings=None, **fields):
    event = {
        "content": content,
        "stop": True,
        "stop_type": "eos",
        "truncated": False,
        "tokens_predicted": 3,
        "tokens_evaluated": 5,
        "tokens_cached": 0,
        "timings": dict(TIMINGS if timings is None else timings),
    }
    event.update(fields)
    return event


class _Stream(object):
    """A replayable upstream chunk iterator that records reads and close()."""

    def __init__(self, chunks, on_next=None):
        self.chunks = list(chunks)
        self.seen = 0
        self.closed = False
        self.on_next = on_next
        self.requests = []

    def __iter__(self):
        return self

    def __next__(self):
        if self.on_next is not None:
            self.on_next(self.seen)
        if self.seen >= len(self.chunks):
            raise StopIteration
        item = self.chunks[self.seen]
        self.seen += 1
        return item

    def close(self):
        self.closed = True


class _Opener(object):
    """The unary opener: /health and /props, recorded and replayed."""

    def __init__(self, replies=None):
        self.replies = dict(replies or {})
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        key = (request["method"], request["url"])
        reply = self.replies.get(key)
        if isinstance(reply, Exception):
            raise reply
        if reply is None:
            raise registry.BackendUnavailable("no canned reply for %s" % (key[1],))
        return reply


def _loaded(chunks=(), props=None, health=None, stream=None):
    replies = {
        ("GET", BASE + "/health"): {"status": "ok"} if health is None else health,
        ("GET", BASE + "/props"): ({"default_generation_settings": {"n_ctx": 4096}}
                                   if props is None else props),
    }
    opener = _Opener(replies)
    upstream = stream if stream is not None else _Stream(chunks)

    def streamer(request):
        upstream.requests.append(request)
        return upstream

    backend = LlamaCppBackend(opener=opener, streamer=streamer)
    backend.load({"base_url": BASE})
    return backend, opener, upstream


def _generate(backend, **params):
    return list(backend.generate(backend.tokenize("hi"),
                                 SamplingParams(max_tokens=16, **params)))


# R1 -----------------------------------------------------------------------
def test_generate_requests_an_event_stream_and_consumes_it_lazily():
    backend, opener, stream = _loaded([_token("He"), _token("llo"), _sse(_final("!"))])
    gen = backend.generate(backend.tokenize("hi"), SamplingParams(max_tokens=8))
    first = next(gen)
    assert (first.kind, first.text) == ("token", "H")
    assert stream.seen == 1, "the proxy read past the first upstream event before yielding"
    assert stream.closed is False
    body = stream.requests[0]["body"]
    assert body["prompt"] == "hi"
    assert body["stream"] is True
    assert body["n_predict"] == 8
    assert body["temperature"] == 0.0
    assert body["top_p"] == 1.0
    assert body["cache_prompt"] is True
    assert body["stop"] == []
    gen.close()
    assert stream.closed is True, "an abandoned generation must close the upstream iterator"


def test_the_request_body_carries_every_sampling_parameter():
    backend, _, stream = _loaded([_sse(_final())])
    backend.model = "proxy-model"
    params = SamplingParams(max_tokens=8, temperature=0.25, top_p=0.9, top_k=5,
                            seed=7, stop=("END",))
    list(backend.generate(backend.tokenize("hi"), params))
    body = stream.requests[0]["body"]
    assert body["n_predict"] == 8
    assert body["temperature"] == 0.25
    assert body["top_p"] == 0.9
    assert body["top_k"] == 5
    assert body["seed"] == 7
    assert body["stop"] == ["END"]
    assert body["model"] == "proxy-model"


def test_generate_streams_every_character_of_every_chunk_in_order():
    backend, _, _ = _loaded([_token("Hel"), _token("lo!"), _sse(_final())])
    events = _generate(backend)
    assert "".join(e.text for e in events if e.kind == "token") == "Hello!"
    assert events[-1].kind == "done"


def test_generate_before_load_and_a_cancel_before_the_request_do_not_open_a_stream():
    backend = LlamaCppBackend(opener=_Opener({}), streamer=lambda request: pytest.fail("opened"))
    with pytest.raises(registry.BackendUnavailable, match="not loaded"):
        list(backend.generate([1], SamplingParams(max_tokens=1)))

    backend, _, stream = _loaded([_token("x")])
    cancel = CancelToken()
    cancel.set()
    events = list(backend.generate(backend.tokenize("hi"), SamplingParams(max_tokens=1),
                                   cancel=cancel))
    assert events[-1].finish_reason == "cancelled"
    assert stream.seen == 0 and stream.closed is False
    assert not [e for e in events if e.kind == "token"]


# R2 -----------------------------------------------------------------------
@pytest.mark.parametrize("fields,expected", [
    ({"stop_type": "limit"}, "length"),
    ({"stop_type": "eos"}, "stop"),
    ({"stop_type": "word", "stopping_word": "END"}, "stop"),
    ({"stop_type": None, "truncated": True}, "length"),
    ({"stop_type": None, "truncated": False}, "stop"),
])
def test_stop_type_maps_to_the_finish_reason(fields, expected):
    backend, _, _ = _loaded([_sse(_final(**fields))])
    assert _generate(backend)[-1].finish_reason == expected


def test_a_final_event_without_the_stop_flag_is_still_terminal():
    backend, _, _ = _loaded([_token("ok"), _sse({"content": "", "stop_type": "eos"})])
    events = _generate(backend)
    assert "".join(e.text for e in events if e.kind == "token") == "ok"
    assert events[-1].finish_reason == "stop"


# R3 -----------------------------------------------------------------------
def test_a_stop_string_across_chunks_is_cut_before_it_is_emitted_and_closes_upstream():
    backend, _, stream = _loaded([_token("ans"), _token("wer END tail"), _sse(_final())])
    events = _generate(backend, stop=("END",))
    assert "".join(e.text for e in events if e.kind == "token") == "answer "
    assert events[-1].finish_reason == "stop"
    assert stream.closed is True
    assert stream.seen == 2, "the final event was read after the local stop already won"


def test_the_earliest_of_several_stop_strings_wins():
    backend, _, stream = _loaded([_token("keep ST"), _token("OP and XYZ"), _sse(_final())])
    events = _generate(backend, stop=("XYZ", "STOP"))
    assert "".join(e.text for e in events if e.kind == "token") == "keep "
    assert events[-1].finish_reason == "stop"
    assert stream.closed is True


def test_a_bare_string_stop_is_one_stop_not_its_characters():
    backend, _, stream = _loaded([_token("ans"), _token("wer END"), _sse(_final())])
    events = _generate(backend, stop="END")
    assert "".join(e.text for e in events if e.kind == "token") == "answer "
    assert stream.requests[0]["body"]["stop"] == ["END"]


def test_a_one_shot_stop_iterable_is_consumed_once():
    backend, _, stream = _loaded([_token("x END"), _sse(_final())])
    stop = (s for s in ("END",))
    params = SamplingParams(max_tokens=8, stop=stop)
    events = list(backend.generate(backend.tokenize("hi"), params))
    assert "".join(e.text for e in events if e.kind == "token") == "x "
    assert stream.requests[0]["body"]["stop"] == ["END"]


# R4 -----------------------------------------------------------------------
def test_cancel_mid_stream_stops_at_the_next_event_and_closes_upstream():
    cancel = CancelToken()

    def on_next(seen):
        if seen == 1:
            cancel.set()

    stream = _Stream([_token("A"), _token("B"), _sse(_final("C"))], on_next=on_next)
    backend, _, _ = _loaded(stream=stream)
    events = list(backend.generate(backend.tokenize("hi"), SamplingParams(max_tokens=8),
                                   cancel=cancel))
    assert "".join(e.text for e in events if e.kind == "token") == "A"
    assert events[-1].finish_reason == "cancelled"
    assert stream.closed is True


# R5 -----------------------------------------------------------------------
def test_an_upstream_error_payload_is_a_named_failure_and_closes_upstream():
    backend, _, stream = _loaded([_sse({"error": {"message": "boom", "code": 500}})])
    with pytest.raises(registry.BackendUnavailable, match="boom"):
        _generate(backend)
    assert stream.closed is True


def test_a_non_json_event_is_refused_not_skipped():
    backend, _, stream = _loaded(["data: {not json}\n\n"])
    with pytest.raises(registry.BackendUnavailable, match="not JSON"):
        _generate(backend)
    assert stream.closed is True


def test_a_stream_with_no_event_data_is_a_named_failure():
    backend, _, _ = _loaded(["event: ping\n\ndata:\n\n"])
    with pytest.raises(registry.BackendUnavailable, match="no event"):
        _generate(backend)


def test_an_eof_without_a_terminal_event_is_a_named_failure():
    backend, _, stream = _loaded([_token("partial ")])
    events = []
    with pytest.raises(registry.BackendUnavailable, match="ended before a final event"):
        for event in backend.generate(backend.tokenize("hi"), SamplingParams(max_tokens=8)):
            events.append(event)
    assert "".join(e.text for e in events if e.kind == "token") == "partial "
    assert not [e for e in events if e.kind == "done"]
    assert stream.closed is True


def test_a_done_sentinel_ends_the_stream():
    backend, _, _ = _loaded([_token("ok"), "data: [DONE]\n\n"])
    events = _generate(backend)
    assert "".join(e.text for e in events if e.kind == "token") == "ok"
    assert events[-1].kind == "done"
    assert events[-1].finish_reason == "stop"


def test_a_generating_event_is_not_terminal_so_an_eof_is_an_error():
    generating = _sse({"content": "partial", "stop": False, "stop_type": "none"})
    backend, _, _ = _loaded([generating])
    events = []
    with pytest.raises(registry.BackendUnavailable, match="ended before a final event"):
        for event in backend.generate(backend.tokenize("hi"), SamplingParams(max_tokens=8)):
            events.append(event)
    assert "".join(e.text for e in events if e.kind == "token") == "partial"
    assert not [e for e in events if e.kind == "done"]


def test_a_generating_event_before_a_real_final_is_normal():
    generating = _sse({"content": "partial", "stop": False, "stop_type": "none"})
    backend, _, _ = _loaded([generating, _sse(_final())])
    events = _generate(backend)
    assert "".join(e.text for e in events if e.kind == "token") == "partial"
    assert events[-1].kind == "done"
    assert events[-1].finish_reason == "stop"


def test_a_terminal_stop_type_stops_reading_before_late_content():
    final = _sse(_final("A", stop=False))
    backend, _, stream = _loaded([final, _token("LATE")])
    events = _generate(backend)
    assert "".join(e.text for e in events if e.kind == "token") == "A"
    assert events[-1].finish_reason == "stop"
    assert stream.seen == 1, "content after a terminal event was read"


def test_a_non_event_stream_reply_is_refused(monkeypatch):
    response = _FakeHTTP({"content": "ok"}, content_type="application/json")
    _install_urlopen(monkeypatch, response)
    backend = LlamaCppBackend()
    backend.load({"base_url": BASE})
    with pytest.raises(registry.BackendUnavailable, match="text/event-stream"):
        _generate(backend)


# R6 -----------------------------------------------------------------------
def test_props_probe_records_the_slot_context():
    backend, opener, _ = _loaded([])
    assert backend.context_length == 4096
    assert backend.capabilities.max_context == 4096
    assert LlamaCppBackend.capabilities.max_context == 0, "the class-wide capability leaked"
    info = backend.info()
    assert info["context_length"] == 4096
    assert info["props_error"] is None
    assert [r["url"] for r in opener.requests] == [BASE + "/health", BASE + "/props"]
    backend.close()
    assert backend.capabilities.max_context == 0
    assert backend.context_length is None


def test_props_probe_accepts_the_top_level_n_ctx_fallback():
    backend, _, _ = _loaded([], props={"n_ctx": 8192})
    assert backend.context_length == 8192


def test_a_missing_props_route_is_recorded_without_failing_load():
    backend, _, _ = _loaded(
        [], props=registry.BackendUnavailable(
            "llama-server at %s/props returned HTTP 404" % BASE))
    assert backend.reachable is True
    assert backend.context_length is None
    assert "404" in backend.info()["props_error"]


@pytest.mark.parametrize("props", [
    {},
    {"default_generation_settings": {}},
    {"default_generation_settings": {"n_ctx": 0}},
    {"default_generation_settings": {"n_ctx": -1}},
    {"default_generation_settings": {"n_ctx": True}},
    {"default_generation_settings": {"n_ctx": "4096"}},
    {"default_generation_settings": None, "n_ctx": 1.5},
    {"default_generation_settings": {"n_ctx": 10 ** 400}},
    "not a dict",
    [1, 2],
])
def test_an_unusable_props_context_is_reported_not_guessed(props):
    backend, _, _ = _loaded([], props=props)
    assert backend.context_length is None
    assert backend.info()["props_error"]


def test_an_unreachable_server_is_probed_once_and_keeps_unknown_context():
    backend, opener, _ = _loaded([], health=registry.BackendUnavailable("cannot reach"))
    assert backend.reachable is False
    assert [r["url"] for r in opener.requests] == [BASE + "/health"]
    assert backend.context_length is None


# R7 -----------------------------------------------------------------------
def test_final_timings_map_to_the_done_event():
    timings = dict(TIMINGS, predicted_n=6, cache_n=4)
    final = _final(timings=timings, tokens_predicted=6, tokens_evaluated=9, tokens_cached=4)
    backend, _, _ = _loaded([_token("Hel"), _token("lo!"), _sse(final)])
    done = _generate(backend)[-1]
    assert done.finish_reason == "stop"
    assert done.timing["prompt_s"] == 0.01
    assert done.timing["gen_s"] == 0.03
    assert done.timing["gen_tok_s"] == 100.0
    assert done.timing["prompt_tok_s"] == 500.0
    assert done.timing["prompt_tokens"] == 9
    assert done.timing["prompt_new_tokens"] == 5
    assert done.timing["cached_tokens"] == 4
    assert done.timing["completion_tokens"] == 6
    assert 0.0 <= done.timing["ttft_s"]


def test_a_top_level_tokens_cached_is_a_fallback_for_a_missing_cache_n():
    # prompt_n 5 + reused 4 = tokens_evaluated 9, the consistent wire triple.
    backend, _, _ = _loaded([_token("ok"), _sse(_final(tokens_cached=4, tokens_evaluated=9))])
    done = _generate(backend)[-1]
    assert done.timing["prompt_tokens"] == 9
    assert done.timing["prompt_new_tokens"] == 5
    assert done.timing["cached_tokens"] == 4


def test_a_stream_without_timings_reports_a_local_wall_clock_fallback():
    backend, _, _ = _loaded([_token("ok"), _sse({"content": "", "stop": True,
                                                 "stop_type": "eos"})])
    done = _generate(backend)[-1]
    assert done.timing["completion_tokens"] == 2
    assert done.timing["gen_s"] >= 0.0
    assert done.timing["gen_tok_s"] >= 0.0
    assert 0.0 <= done.timing["ttft_s"]


# R8/R9 --------------------------------------------------------------------
TRANSCRIPT_EVENTS = ("one ", "two ", "three")


def _transcript():
    return "".join(_token(piece) for piece in TRANSCRIPT_EVENTS) + _sse(_final())


def test_sse_payloads_accept_crlf_and_an_unterminated_final_line():
    transcript = 'data: {"content": "a"}\r\n\r\ndata: {"content": "b"}'
    assert list(_sse_payloads([transcript])) == ['{"content": "a"}', '{"content": "b"}']
    assert list(_sse_payloads([transcript[:15], transcript[15:]])) == [
        '{"content": "a"}', '{"content": "b"}']


@given(st.lists(st.integers(min_value=0, max_value=len(_transcript())), max_size=8))
@settings(max_examples=60, deadline=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
def test_sse_payloads_are_independent_of_chunk_boundaries(cuts):
    transcript = _transcript()
    points = sorted(set([0, len(transcript)] + list(cuts)))
    chunks = [transcript[points[i]:points[i + 1]] for i in range(len(points) - 1)]
    assert list(_sse_payloads(chunks)) == list(_sse_payloads([transcript]))


@given(st.lists(st.integers(min_value=0, max_value=len(_transcript())), max_size=8))
@settings(max_examples=40, deadline=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
def test_generate_text_and_finish_are_chunking_invariant(cuts):
    transcript = _transcript()
    points = sorted(set([0, len(transcript)] + list(cuts)))
    chunks = [transcript[points[i]:points[i + 1]] for i in range(len(points) - 1)]
    one_backend, _, _ = _loaded([transcript])
    many_backend, _, _ = _loaded(chunks)
    one_events = _generate(one_backend)
    many_events = _generate(many_backend)
    one_text = "".join(e.text for e in one_events if e.kind == "token")
    many_text = "".join(e.text for e in many_events if e.kind == "token")
    assert one_text == many_text == "one two three"
    assert one_events[-1].finish_reason == many_events[-1].finish_reason == "stop"
    for key in ("prompt_s", "gen_s", "gen_tok_s", "prompt_tokens", "completion_tokens"):
        assert one_events[-1].timing[key] == many_events[-1].timing[key]


@given(st.text(max_size=40), st.text(min_size=1, max_size=5))
@settings(max_examples=80, deadline=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
def test_the_local_stop_never_leaks_the_stop_string(text, stop):
    chunks = [_token(text[i:i + 3]) for i in range(0, len(text), 3)]
    chunks.append(_sse(_final()))
    backend, _, _ = _loaded(chunks)
    events = _generate(backend, stop=(stop,))
    emitted = "".join(e.text for e in events if e.kind == "token")
    cut = text.find(stop)
    assert stop not in emitted
    if cut >= 0:
        assert emitted == text[:cut]
        assert events[-1].finish_reason == "stop"
    else:
        assert emitted == text


# The default streaming opener --------------------------------------------
class _FakeHeaders(object):
    def __init__(self, content_type):
        self.content_type = content_type

    def get_content_type(self):
        return self.content_type


class _FakeHTTP(object):
    """Just enough of an http.client response for urlopen's two paths."""

    def __init__(self, payload=None, lines=(), content_type="application/json"):
        self._payload = json.dumps(payload).encode("utf-8") if payload is not None else b""
        self._lines = list(lines)
        self.headers = _FakeHeaders(content_type)
        self.closed = False

    def read(self):
        return self._payload

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False

    def close(self):
        self.closed = True


def _install_urlopen(monkeypatch, completion):
    import urllib.request

    seen = {}

    def fake_urlopen(req, timeout=None):
        if req.full_url.endswith("/health"):
            return _FakeHTTP({"status": "ok"})
        if req.full_url.endswith("/props"):
            return _FakeHTTP({"default_generation_settings": {"n_ctx": 2048}})
        seen["accept"] = req.get_header("Accept")
        seen["auth"] = req.get_header("Authorization")
        seen["body"] = json.loads(req.data.decode("utf-8"))
        return completion

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return seen


def test_the_default_streamer_consumes_sse_with_the_bearer_header(monkeypatch):
    completion = _FakeHTTP(
        lines=[b'data: {"content": "ok", "stop": false}\n', b"\n",
               b'data: {"content": "", "stop": true, "stop_type": "eos", '
               b'"timings": {"predicted_n": 1}}\n', b"\n"],
        content_type="text/event-stream")
    seen = _install_urlopen(monkeypatch, completion)
    backend = LlamaCppBackend()
    backend.load({"base_url": BASE, "api_key": "k"})
    events = _generate(backend)
    assert seen["accept"] == "text/event-stream"
    assert seen["auth"] == "Bearer k"
    assert seen["body"]["stream"] is True
    assert "".join(e.text for e in events if e.kind == "token") == "ok"
    assert events[-1].finish_reason == "stop"
    assert completion.closed is True
