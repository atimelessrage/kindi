# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for the llama.cpp proxy backend (REQ-0019 T4.4).

No llama-server is needed: the backend takes an injectable opener (the same
pattern as kindi.intel's runner) for `/health` and `/props`, and an injectable
streamer for `POST /completion`. The request shape, the streaming path and
every failure mode are pinned CPU-only in
``tests/backends/test_llamacpp_stream.py``; this file keeps the unary lifecycle
and the text primitives. The live proxy gate — a real llama-server behind
`kindi verify` — is recorded as open in REQ-0019.
"""
import pytest

from kindi.backends import registry
from kindi.backends.base import SamplingParams
from kindi.backends.llamacpp import LlamaCppBackend


class _Recorder(object):
    """An opener that records requests and replays canned responses."""

    def __init__(self, replies):
        self.replies = dict(replies)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        reply = self.replies.get((request["method"], request["url"]))
        if isinstance(reply, Exception):
            raise reply
        return reply


def _backend(replies, **kwargs):
    opener = _Recorder(replies)
    backend = LlamaCppBackend(opener=opener, **kwargs)
    return backend, opener


def _loaded(replies=None, **kwargs):
    replies = replies or {}
    backend, opener = _backend(replies, **kwargs)
    backend.load({"base_url": "http://127.0.0.1:8080"})
    return backend, opener


def test_load_resolves_base_url_from_config_env_and_default(monkeypatch):
    monkeypatch.delenv("KINDI_LLAMACPP_BASE_URL", raising=False)
    monkeypatch.delenv("KINDI_LLAMACPP_API_KEY", raising=False)
    backend, _ = _backend({})
    backend.load({})
    assert backend.base_url == "http://127.0.0.1:8080"
    assert backend.api_key == ""

    monkeypatch.setenv("KINDI_LLAMACPP_BASE_URL", "http://lan:9090/")
    monkeypatch.setenv("KINDI_LLAMACPP_API_KEY", "secret")
    backend, _ = _backend({})
    backend.load({})
    assert backend.base_url == "http://lan:9090"  # trailing slash stripped
    assert backend.api_key == "secret"

    backend, _ = _backend({})
    backend.load({"base_url": "http://other:1", "api_key": "k", "model": "m"})
    assert (backend.base_url, backend.api_key, backend.model) == ("http://other:1", "k", "m")


def test_load_records_an_unreachable_server_without_raising():
    """load() must not fail when llama-server is down — generate() is the gate,
    and the contract harness calls load({}) on every registered backend."""
    down = _Recorder({("GET", "http://127.0.0.1:8080/health"):
                      registry.BackendUnavailable("cannot reach llama-server at ...")})
    backend = LlamaCppBackend(opener=down)
    backend.load({})
    assert backend.loaded is True
    assert backend.reachable is False
    assert "cannot reach" in backend.health_error
    assert backend.info()["reachable"] is False
    # A failed health probe is not repeated against /props.
    assert [r["url"] for r in down.requests] == ["http://127.0.0.1:8080/health"]
    assert backend.context_length is None


def test_generate_refuses_a_token_filter_loudly():
    backend, _ = _loaded()
    with pytest.raises(registry.BackendUnavailable, match="token_filter"):
        list(backend.generate([1], SamplingParams(max_tokens=1,
                                                  token_filter=lambda state: {1})))


def test_generate_before_load_and_a_dead_server_are_named_errors():
    backend, _ = _backend({})
    with pytest.raises(registry.BackendUnavailable, match="not loaded"):
        list(backend.generate([1], SamplingParams(max_tokens=1)))

    def dead(request):
        raise registry.BackendUnavailable(
            "cannot reach llama-server at http://127.0.0.1:8080/completion (refused); "
            "start it with `llama-server -m <model.gguf>`")

    backend, _ = _loaded()
    backend._streamer = dead
    with pytest.raises(registry.BackendUnavailable, match="llama-server -m"):
        list(backend.generate([1], SamplingParams(max_tokens=1)))


def test_text_primitives_are_a_byte_round_trip_and_the_template_is_chatml():
    backend = LlamaCppBackend(opener=lambda request: {})
    prompt = backend.apply_chat_template([{"role": "user", "content": "hello"}])
    assert prompt == "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
    ids = backend.tokenize(prompt)
    assert backend.detokenize(ids) == prompt
    assert backend.tokenize("é", add_special_tokens=False) == [0xC3 + 1, 0xA9 + 1]


def test_the_proxy_is_the_wildcard_and_specific_backends_still_win():
    proxy = registry.resolve("some-arbitrary-gguf-model")
    assert isinstance(proxy, LlamaCppBackend)
    from kindi.backends.fake import FakeBackend
    assert isinstance(registry.resolve("fake"), FakeBackend)
    assert registry.resolve("bonsai2-2b").capabilities.name == "bonsai"
    assert "llamacpp" in [row["name"] for row in registry.list_backends()]


def test_capabilities_refuse_what_the_proxy_cannot_do():
    caps = LlamaCppBackend.capabilities
    assert caps.supports_json_grammar is False
    assert caps.supports_token_filter is False
    assert caps.supports_tools is False
    assert caps.cache_kind == "none"
    assert caps.model_ids == () and caps.architectures == ()
    assert caps.to_dict()["name"] == "llamacpp"
    assert LlamaCppBackend().verify_prompts() == []


def test_close_resets_the_probed_context():
    backend, _ = _loaded({("GET", "http://127.0.0.1:8080/health"): {"status": "ok"},
                          ("GET", "http://127.0.0.1:8080/props"):
                              {"default_generation_settings": {"n_ctx": 4096}}})
    assert backend.context_length == 4096
    backend.close()
    assert backend.context_length is None
    assert backend.info()["context_length"] is None
