# SPDX-License-Identifier: AGPL-3.0-only
"""llama.cpp proxy backend (REQ-0019 T4.4, the recommended generic fallback).

A wildcard backend: it declares no model ids and no architectures, so the
registry resolves it only for models nothing more specific serves (an
arbitrary GGUF). It does not run a model itself; it forwards requests to a
running ``llama-server`` (llama.cpp's OpenAI-compatible server) over HTTP and
consumes its event stream, so one Kindi server can front any GGUF llama.cpp can
load.

Configuration (all optional):

- ``base_url`` config key, or ``KINDI_LLAMACPP_BASE_URL``; default
  ``http://127.0.0.1:8080``. No trailing slash needed.
- ``api_key`` config key, or ``KINDI_LLAMACPP_API_KEY``; sent as a bearer
  token when set (llama-server's ``--api-key``).
- ``model`` config key: the model id sent in the request body when set.

Start the upstream server with, for example::

    llama-server -m model.gguf --host 127.0.0.1 --port 8080

Limitations, stated rather than hidden:

- The request goes to llama-server's ``/completion`` endpoint with a prompt
  *text*, rendered by :meth:`apply_chat_template` (ChatML). llama.cpp's own
  chat template for the model is therefore bypassed; a model whose template
  differs may answer worse, and a messages-aware path is future work.
- No constrained decoding: ``supports_json_grammar`` and
  ``supports_token_filter`` are False, and a ``token_filter`` in the
  sampling params raises instead of being silently ignored. Structured
  output must be rejected at the API layer on this backend's
  capabilities.
- The prompt cache is the upstream server's (``cache_prompt`` is sent);
  Kindi's own prefix cache does not apply, so ``cache_kind`` is ``"none"``.
- Token ids stay the byte-level transport this module has always used, not
  llama-server's vocabulary ids. Usage is reported in the done event's
  ``timing`` from llama-server's own ``timings`` (see ``_timing``); a gateway
  would copy those counts rather than re-tokenize.
- This is the backend half of REQ-0019 T4.6's reopen condition. Serving the
  proxy over HTTP is still undecided, and the live gate (a real
  ``llama-server``) has not run.

Python 3.6 compatible (the CUDA image), standard library only.
"""
import json
import math
import os
import time

from . import registry
from .base import Backend, BackendCapabilities, CancelToken, GenerationEvent

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
EOS = 0


def _open(request, accept=None):
    """Open one urllib request, naming the server in every connection failure.

    The unary opener and the event-stream reader share this so an HTTP or
    connection error reads the same on both paths; only the reader passes
    ``Accept: text/event-stream``.
    """
    import urllib.error
    import urllib.request

    data = None
    if request.get("body") is not None:
        data = json.dumps(request["body"]).encode("utf-8")
    req = urllib.request.Request(request["url"], data=data, method=request.get("method", "GET"))
    req.add_header("Content-Type", "application/json")
    if accept:
        req.add_header("Accept", accept)
    api_key = request.get("api_key")
    if api_key:
        req.add_header("Authorization", "Bearer " + api_key)
    try:
        return urllib.request.urlopen(req, timeout=request.get("timeout", 120))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:500]
        except Exception:
            pass
        raise registry.BackendUnavailable(
            "llama-server at %s returned HTTP %s%s" % (request["url"], exc.code,
                                                       (": " + detail) if detail else "")) from exc
    except urllib.error.URLError as exc:
        raise registry.BackendUnavailable(
            "cannot reach llama-server at %s (%s); start it with "
            "`llama-server -m <model.gguf>` and set KINDI_LLAMACPP_BASE_URL if it is elsewhere"
            % (request["url"], exc.reason)) from exc


def _urllib_opener(request):
    """The default opener: one JSON request over urllib, stdlib only."""
    with _open(request) as response:
        return json.loads(response.read().decode("utf-8"))


def _urllib_stream(request):
    """The default streamer: POST the body and yield decoded event-stream text.

    Iterating the response (rather than ``read(n)``) yields each SSE line as
    soon as llama-server writes it, which is what makes the first token arrive
    before the reply ends. The response is closed when the consumer closes this
    generator, including on cancellation.
    """
    response = _open(request, "text/event-stream")
    try:
        try:
            content_type = response.headers.get_content_type()
        except Exception:
            content_type = ""
        if content_type and content_type != "text/event-stream":
            raise registry.BackendUnavailable(
                "llama-server at %s answered %s, not text/event-stream; the proxy needs "
                "a llama-server that streams /completion" % (request["url"], content_type))
        for raw in response:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", "replace")
            yield raw
    finally:
        try:
            response.close()
        except Exception:
            pass


def _sse_payloads(chunks):
    """Yield the `data:` payloads of an SSE stream from arbitrary text chunks.

    llama-server writes one JSON document per `data:` line and terminates the
    event with a blank line; this decoder reassembles lines across chunk
    boundaries, ignores comments and non-data fields, and tolerates a final
    line without its newline. A payload is not parsed here, so the same
    function serves the default reader and unit tests.
    """
    buffer = ""
    for chunk in chunks:
        if not chunk:
            continue
        buffer += chunk
        while True:
            newline = buffer.find("\n")
            if newline < 0:
                break
            line = buffer[:newline]
            buffer = buffer[newline + 1:]
            if line.endswith("\r"):
                line = line[:-1]
            if not line or line.startswith(":"):
                continue
            field, _, value = line.partition(":")
            if field != "data":
                continue
            if value.startswith(" "):
                value = value[1:]
            yield value
    line = buffer
    if line.endswith("\r"):
        line = line[:-1]
    if line.startswith("data:"):
        value = line[5:]
        if value.startswith(" "):
            value = value[1:]
        yield value


def _number(value):
    """A finite float, or None. Booleans and numeric strings are not numbers here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


class LlamaCppBackend(Backend):
    """Forward generation to a running llama-server; see the module docstring."""

    capabilities = BackendCapabilities(
        name="llamacpp",
        model_ids=(),
        architectures=(),
        devices=(),
        max_context=0,
        supports_thinking=False,
        supports_tools=False,
        tool_format=None,
        supports_speculation=False,
        supports_token_filter=False,
        supports_json_grammar=False,
        cache_kind="none",
        max_concurrent_sequences=1,
        deterministic_greedy=False,
    )

    def __init__(self, opener=None, timeout=120, streamer=None):
        # A per-instance copy: load() records the upstream's slot context in
        # max_context, and mutating the class-wide capabilities would leak one
        # server's context into every proxy instance.
        self.capabilities = BackendCapabilities(**self.capabilities.to_dict())
        self._opener = opener if opener is not None else _urllib_opener
        self._streamer = streamer if streamer is not None else _urllib_stream
        self.timeout = timeout
        self.loaded = False
        self.base_url = ""
        self.api_key = ""
        self.model = ""
        self.reachable = None
        self.health_error = ""
        self.props_error = ""

    @property
    def context_length(self):
        """The slot context `/props` reported, or None while unknown."""
        return self.capabilities.max_context or None

    # lifecycle ------------------------------------------------------------
    def load(self, config):
        config = dict(config or {})
        base = (config.get("base_url") or os.environ.get("KINDI_LLAMACPP_BASE_URL")
                or DEFAULT_BASE_URL)
        self.base_url = str(base).rstrip("/")
        self.api_key = str(config.get("api_key") or os.environ.get("KINDI_LLAMACPP_API_KEY") or "")
        self.model = str(config.get("model") or "")
        self.props_error = ""
        self.capabilities.max_context = 0
        self.loaded = True
        # A reachability probe is recorded, not enforced: an unavailable server
        # must not make load() (and every contract test that calls it) fail.
        # generate() is where the missing server is raised, with the hint.
        try:
            self._opener({"method": "GET", "url": self.base_url + "/health",
                          "timeout": 2, "body": None, "api_key": self.api_key})
            self.reachable = True
            self.health_error = ""
        except Exception as exc:  # noqa: BLE001 - recorded, raised again in generate
            self.reachable = False
            self.health_error = str(exc)
            return self
        self._probe_props()
        return self

    def _probe_props(self):
        """Record llama-server's slot context; a missing route is metadata, not failure.

        Newer builds answer `GET /props` with
        ``default_generation_settings.n_ctx``; older or protected ones may 404.
        An absent value stays ``None`` and is named in ``props_error`` rather
        than advertised as a guessed context.
        """
        try:
            props = self._opener({"method": "GET", "url": self.base_url + "/props",
                                  "timeout": 2, "body": None, "api_key": self.api_key})
        except Exception as exc:  # noqa: BLE001 - the probe is optional
            self.props_error = str(exc) or exc.__class__.__name__
            return
        if not isinstance(props, dict):
            self.props_error = "unexpected /props reply (%s)" % type(props).__name__
            return
        settings = props.get("default_generation_settings")
        n_ctx = settings.get("n_ctx") if isinstance(settings, dict) else None
        if n_ctx is None:
            n_ctx = props.get("n_ctx")
        value = _number(n_ctx)
        if value is None or value <= 0 or value != int(value):
            self.props_error = "no usable n_ctx in /props"
            return
        self.capabilities.max_context = int(value)

    def close(self):
        self.loaded = False
        self.reachable = None
        self.health_error = ""
        self.props_error = ""
        self.capabilities.max_context = 0

    def info(self):
        return {
            "engine": self.capabilities.name,
            "loaded": self.loaded,
            "base_url": self.base_url,
            "model": self.model or None,
            "reachable": self.reachable,
            "health_error": self.health_error or None,
            "context_length": self.context_length,
            "props_error": self.props_error or None,
            "cache_kind": self.capabilities.cache_kind,
            "deterministic_greedy": False,
        }

    # text primitives (opaque byte ids; the proxy sends text, not ids) -----
    def tokenize(self, text, add_special_tokens=True):
        """Byte-level ids (id = byte + 1, 0 is EOS), the FakeBackend scheme.

        The ids are an in-process transport only: :meth:`generate` detokenizes
        them back to the prompt text it posts to llama-server, so these are
        not the upstream server's token ids.
        """
        data = (text or "").encode("utf-8")
        ids = [byte + 1 for byte in data]
        if add_special_tokens:
            ids = [EOS] + ids
        return ids

    def detokenize(self, token_ids):
        data = bytearray()
        for token_id in token_ids or []:
            token_id = int(token_id)
            if 1 <= token_id <= 256:
                data.append(token_id - 1)
        return bytes(data).decode("utf-8", "replace")

    def apply_chat_template(self, messages, tools=None, enable_thinking=False):
        """Render ChatML. llama-server's own template is bypassed (see docstring)."""
        lines = []
        for message in messages or []:
            role = message.get("role", "user") if isinstance(message, dict) else "user"
            content = message.get("content", "") if isinstance(message, dict) else str(message)
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content
                    if isinstance(part, dict) and "text" in part)
            lines.append("<|im_start|>%s\n%s<|im_end|>" % (role, content))
        lines.append("<|im_start|>assistant\n")
        return "\n".join(lines)

    # generation ------------------------------------------------------------
    def _timing(self, upstream, started, first_at, produced):
        """llama-server's timings in the contract's `timing` vocabulary.

        ``prompt_s``/``gen_s``/``gen_tok_s``/``ttft_s`` are the rate keys the
        Kindi server already reads; ``prompt_tokens``/``prompt_new_tokens``/
        ``cached_tokens``/``completion_tokens`` are the usage mapping a gateway
        would copy instead of re-tokenizing. Missing upstream values fall back
        to wall-clock/served counts so a done event is never empty.
        """
        now = time.time()
        if not isinstance(upstream, dict):
            upstream = {}
        timings = upstream.get("timings")
        if not isinstance(timings, dict):
            timings = {}
        out = {}
        prompt_ms = _number(timings.get("prompt_ms"))
        if prompt_ms is not None:
            out["prompt_s"] = round(prompt_ms / 1000.0, 4)
        gen_ms = _number(timings.get("predicted_ms"))
        if gen_ms is not None:
            out["gen_s"] = round(gen_ms / 1000.0, 4)
        prompt_rate = _number(timings.get("prompt_per_second"))
        if prompt_rate is not None:
            out["prompt_tok_s"] = round(prompt_rate, 2)
        gen_rate = _number(timings.get("predicted_per_second"))
        if gen_rate is not None:
            out["gen_tok_s"] = round(gen_rate, 2)
        prompt_n = _number(timings.get("prompt_n"))
        cache_n = _number(timings.get("cache_n"))
        if cache_n is None:
            # Both fields are prompt tokens reused from the slot's cache (the
            # llama-server README defines the top-level one that way); some
            # builds report reuse only in the top-level counters.
            cache_n = _number(upstream.get("tokens_cached"))
        predicted_n = _number(timings.get("predicted_n"))
        evaluated = _number(upstream.get("tokens_evaluated"))
        predicted = _number(upstream.get("tokens_predicted"))
        if evaluated is not None:
            out["prompt_tokens"] = int(evaluated)
        elif prompt_n is not None or cache_n is not None:
            out["prompt_tokens"] = int((prompt_n or 0) + (cache_n or 0))
        if prompt_n is not None:
            out["prompt_new_tokens"] = int(prompt_n)
        if cache_n is not None:
            out["cached_tokens"] = int(cache_n)
        completion = predicted_n if predicted_n is not None else predicted
        if completion is not None:
            out["completion_tokens"] = int(completion)
        elif produced:
            out["completion_tokens"] = int(produced)
        if first_at is not None:
            out["ttft_s"] = round(max(0.0, first_at - started), 4)
        local_gen = max(0.0, now - (first_at if first_at is not None else started))
        if "gen_s" not in out:
            out["gen_s"] = round(local_gen, 4)
        if "gen_tok_s" not in out:
            out["gen_tok_s"] = round(produced / local_gen, 2) if local_gen > 0 else 0.0
        if "completion_tokens" not in out:
            out["completion_tokens"] = int(produced)
        return out

    @staticmethod
    def _token_events(text):
        """The contract's byte-level token events for one decoded text piece."""
        for ch in text:
            yield GenerationEvent("token", token_id=ord(ch) + 1 if ord(ch) < 256 else 63,
                                  text=ch)

    @staticmethod
    def _finish_reason(upstream):
        stop_type = upstream.get("stop_type") if isinstance(upstream, dict) else None
        if stop_type == "limit":
            return "length"
        if stop_type in ("eos", "word"):
            return "stop"
        return "length" if isinstance(upstream, dict) and upstream.get("truncated") else "stop"

    def _request_body(self, prompt_ids, params):
        """The `/completion` body and the one normalized stop-string list.

        A string is one stop, not an iterable of characters, and a one-shot
        iterable is consumed once so the body and the local holdback agree.
        """
        raw_stop = params.stop if params is not None else ()
        if isinstance(raw_stop, str):
            raw_stop = (raw_stop,)
        stops = [s for s in (raw_stop or ()) if s]
        body = {
            "prompt": self.detokenize(prompt_ids),
            "n_predict": max(0, int(params.max_tokens)) if params is not None else 0,
            "temperature": float(params.temperature) if params is not None else 0.0,
            "top_p": float(params.top_p) if params is not None else 1.0,
            "stop": stops,
            "cache_prompt": True,
            "stream": True,
        }
        if params is not None and int(params.top_k or 0) > 0:
            body["top_k"] = int(params.top_k)
        if params is not None and int(params.seed or 0) != 0:
            body["seed"] = int(params.seed)
        if self.model:
            body["model"] = self.model
        return body, stops

    def generate(self, prompt_ids, params, session=None, cancel=None):
        if not self.loaded:
            raise registry.BackendUnavailable(
                "llamacpp backend is not loaded; call load() first")
        if params is not None and getattr(params, "token_filter", None) is not None:
            raise registry.BackendUnavailable(
                "the llama.cpp proxy cannot apply a token_filter (constrained "
                "decoding is not supported on this backend); reject structured "
                "output at the API layer instead")
        cancel_token = cancel if cancel is not None else CancelToken()
        if cancel_token.is_set():
            yield GenerationEvent("done", finish_reason="cancelled", timing={})
            return
        body, stops = self._request_body(prompt_ids, params)
        # Holding back the longest stop minus one character guarantees that a
        # stop completed by a new chunk lies wholly inside `pending`, so no
        # cross-chunk cursor is needed and no stop text can be emitted.
        keep = max([len(s) for s in stops] or [0]) - 1
        if keep < 0:
            keep = 0
        started = time.time()
        first_at = None
        pending = ""
        produced = 0
        upstream = {}
        saw_event = False
        terminal = False
        iterator = None
        try:
            try:
                iterator = iter(self._streamer(
                    {"method": "POST", "url": self.base_url + "/completion",
                     "timeout": self.timeout, "body": body, "api_key": self.api_key}))
            except registry.BackendUnavailable:
                raise
            except Exception as exc:
                raise registry.BackendUnavailable(
                    "cannot stream from llama-server at %s (%s)"
                    % (self.base_url, exc)) from exc
            for payload in _sse_payloads(iterator):
                if cancel_token.is_set():
                    yield GenerationEvent(
                        "done", finish_reason="cancelled",
                        timing=self._timing(upstream, started, first_at, produced))
                    return
                payload = payload.strip()
                if not payload:
                    continue
                if payload == "[DONE]":
                    terminal = True
                    break
                try:
                    event = json.loads(payload)
                except ValueError as exc:
                    raise registry.BackendUnavailable(
                        "llama-server at %s sent a stream chunk that is not JSON: %r"
                        % (self.base_url, payload[:120])) from exc
                if not isinstance(event, dict):
                    raise registry.BackendUnavailable(
                        "llama-server at %s sent a stream chunk that is not an object (%s)"
                        % (self.base_url, type(event).__name__))
                if event.get("error"):
                    detail = event.get("error")
                    if isinstance(detail, dict):
                        detail = detail.get("message") or detail.get("code") or json.dumps(detail)
                    raise registry.BackendUnavailable(
                        "llama-server at %s reported an error: %s" % (self.base_url, detail))
                saw_event = True
                upstream = event
                if (event.get("stop") is True
                        or event.get("stop_type") in ("eos", "limit", "word")):
                    terminal = True
                chunk = event.get("content") or ""
                if chunk:
                    if first_at is None:
                        first_at = time.time()
                    pending += chunk
                    cut = -1
                    if stops:
                        found = [pending.find(s) for s in stops]
                        found = [p for p in found if p >= 0]
                        cut = min(found) if found else -1
                    if cut >= 0:
                        produced += cut
                        for token_event in self._token_events(pending[:cut]):
                            yield token_event
                        yield GenerationEvent(
                            "done", finish_reason="stop",
                            timing=self._timing(upstream, started, first_at, produced))
                        return
                    safe = len(pending) - keep
                    if safe > 0:
                        produced += safe
                        for token_event in self._token_events(pending[:safe]):
                            yield token_event
                        pending = pending[safe:]
                if terminal:
                    break
        except registry.BackendUnavailable:
            raise
        except Exception as exc:
            if cancel_token.is_set():
                yield GenerationEvent(
                    "done", finish_reason="cancelled",
                    timing=self._timing(upstream, started, first_at, produced))
                return
            raise registry.BackendUnavailable(
                "the stream from llama-server at %s broke (%s)"
                % (self.base_url, exc)) from exc
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    pass
        if not saw_event:
            raise registry.BackendUnavailable(
                "llama-server at %s sent no event stream data; the proxy needs a "
                "llama-server that streams /completion" % self.base_url)
        if not terminal:
            raise registry.BackendUnavailable(
                "the stream from llama-server at %s ended before a final event "
                "(connection dropped?)" % self.base_url)
        produced += len(pending)
        for token_event in self._token_events(pending):
            yield token_event
        yield GenerationEvent(
            "done", finish_reason=self._finish_reason(upstream),
            timing=self._timing(upstream, started, first_at, produced))

    # cache and verification hooks -----------------------------------------
    def cache_stats(self):
        return {"cache_kind": "none", "base_url": self.base_url,
                "reachable": self.reachable}

    def verify_prompts(self):
        """No verify gate yet: the proxy gate is a live llama-server run."""
        return []


registry.register_backend(LlamaCppBackend)
