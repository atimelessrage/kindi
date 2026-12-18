"""Kindi OpenAI-compatible server.

  GET  /health                 status, live progress of the request being served, GPU memory, queue depth
  GET  /v1/models              the model and its real context (context_length, max_model_len, meta.n_ctx)
  POST /v1/chat/completions    messages (+ tools) -> answer; stream=true for SSE; tool calls as OpenAI tool_calls;
                               dry_run=true -> the exact prompt_tokens, no generation
  POST /v1/messages            the same engine path in Anthropic's shape (REQ-0028): content blocks, tool_use,
                               stop_reason/usage, and the Anthropic SSE event order; x-api-key or Bearer
  POST /v1/messages/count_tokens  the prompt's token count in Anthropic's shape, no generation
  POST /v1/responses            the OpenAI Responses API, stateless: input/tools -> the chat path's answer or events
  POST /v1/tokenize            {"content": text} or {"messages": [...], "tools": [...]} -> count, tokens
  POST /v1/detokenize          {"tokens": [...]} -> text
  POST /api/chat               the same, in Ollama's NDJSON form (stream defaults to true)
  POST /api/generate           a raw prompt, Ollama style
  GET  /api/tags               the served model, Ollama style
  GET  /metrics                Prometheus text: requests, tokens, speculative stats, queue, uptime
  GET  /sessions               chat sessions from state_dir/sessions (?status=&tag= filters); host-only, no engine
  GET  /sessions/<id>          one session with its messages; /sessions/<id>/export is the raw markdown (text/markdown)
  POST /sessions               create a session ({"title": ..., "messages": [...]} or an empty JSON object)
  POST /sessions/<id>/status   move a session through triage ({"status": "open"|"needs-review"|"resolved"})
  POST /sessions/<id>/tags     add a tag ({"tag": "..."})
  POST /sessions/<id>/read     clear the unread flag (no body fields needed)

A prompt that does not fit is an HTTP 400 (code context_length_exceeded, OpenAI's wording) before the request waits
for the engine. A stream gets an SSE comment ": kindi progress {...}" every KINDI_KEEPALIVE_S (10) seconds while
nothing else goes out; kindi_keepalive=true gives a non-streaming request spaces before its JSON. After each answer
the end-of-turn state is saved to disk in the background on the dense Runner path (turn_save, see cache.Turns).
A served backend can implement the optional `turn_end` hook; until it does, /health and /v1/models report
`saved_turns=false` and the answer is not saved (Nanbeige, Lightning, Flash-Next/Qwen, KQ, Inkling and native Gemma today).

One request at a time (one engine on one GPU); up to KINDI_QUEUE_MAX requests wait behind it, and the next one gets
HTTP 429 with Retry-After instead of waiting without a bound (the Ollama endpoints; /v1/chat/completions queues on
the priority scheduler). KINDI_RATE_LIMIT_PER_MIN can also cap generation requests per source address. Thinking is
off unless the request sets chat_template_kwargs.enable_thinking (or top-level enable_thinking); a stream then
carries the thinking as delta.reasoning_content. thinking_budget_tokens (or thinking_budget) caps it: at the budget
the server closes the thinking itself and the model goes on to answer. temperature 0 = greedy (token-exact with
llama.cpp in the exact head mode). Request bodies are capped at 16 MiB (KINDI_MAX_BODY_MB); when api_key is set, it
is compared in constant time."""
import asyncio
import codecs
import collections
import concurrent.futures
import contextvars
import json
import math
import os
import threading
import time
import traceback
import uuid
from typing import Any, NoReturn

import numpy as np
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from . import COMMIT, __version__, cachestats, chat, config, gputel, identity
from . import runtime as runtime_view
from .api import anthropic
from .api import errors as api_errors
from .api import responses as responses_api
from .api.auth import bearer_matches, bind_refusal, health_is_detailed, is_loopback
from .cache import Cancelled, Runner, pinned_fallbacks
from .constrained import STRUCTURED_TYPES, is_structured
from .engine import EOS

# Shared with the per-family generation loops: they import these instead of this module, which used to
# be a cycle that made a backend unit test import FastAPI. Re-exported for the code and tests here.
from .gen_common import THINK_CLOSE, ContextOverflow
from .gen_common import looping as _looping
from .gen_common import response_format_grammar as _response_format_grammar
from .gen_common import response_format_schema as _response_format_schema
from .grammar_prewarm import GrammarPrewarm
from .http_guard import RequestTooLarge
from .http_guard import read_json_body as _guarded_json_body
from .jsonbody import MAX_JSON_DEPTH, MAX_JSON_NODES, JSONBodyError
from .jsonbody import loads as load_json_body
from .jsonio import load_json
from .request_limits import (
    CONTENT_TOO_LARGE,
    IMAGE_PART_TYPES,
    MAX_TOKENIZE_CHARS,
    token_ids,
)
from .request_limits import MAX_DETOKENIZE_IDS as MAX_DETOKENIZE_IDS
from .request_limits import PROMPT_TOO_LARGE as _PROMPT_TOO_LARGE
from .request_limits import prompt_too_large as _prompt_too_large
from .sampling import EngineFault, Sampler

# while a long prompt is read nothing else is sent: an SSE comment this often keeps the stream alive and tells the
# client how far the read is (Node's fetch, which pi uses, drops a body that is silent for 300 s)
KEEPALIVE_S = config.env_seconds_or_exit("KINDI_KEEPALIVE_S", 10.0, maximum=config.KEEPALIVE_MAX_S)

class RequestError(ValueError):
    """A malformed client request. It is a 400 and must never touch the prompt cache."""

    def __init__(self, msg, param=None):
        super().__init__(msg)
        self.param = param          # the request field at fault, named in the error envelope

def _request_error(msg, param=None) -> NoReturn:
    raise RequestError(msg, param=param)

def _mark_presence_seen(mask, prompt, reply, seen_count):
    """Mark prompt and reply tokens not yet in ``mask``; return the new marked count.

    The presence mask covers every token already in the prompt or the reply.  Rebuilding it from
    ``prompt + reply`` on each generated token is O(n^2) in mask writes; this walks only the new
    suffix and is idempotent when called again without new tokens.
    """
    if seen_count < len(prompt):
        mask[np.asarray(prompt[seen_count:], dtype=np.int64)] = True
        seen_count = len(prompt)
    new = seen_count - len(prompt)
    if new < len(reply):
        mask[np.asarray(reply[new:], dtype=np.int64)] = True
        seen_count = len(prompt) + len(reply)
    return seen_count


def _finite_number(value):
    """JSON numbers only; bool is an int in Python, and NaN/Infinity are not valid JSON numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False

def _gbnf_literal(text):
    """A GBNF string literal for a tool name (quotes, backslashes and controls escaped)."""
    out = []
    for ch in text:
        if ch in ('"', "\\"):
            out.append("\\" + ch)
        elif ord(ch) < 32 or ord(ch) == 127:
            out.append("\\x%02x" % ord(ch))
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _tool_name_grammar(names):
    """GBNF for a forced call's function name: one of `names`, then '>', then any text.

    The 27B can write an unoffered name when a forced `<function=` opening leaves the name
    to it. This constrains only that name; once the '>' is emitted the server drops the
    constraint, so argument text is unrestricted.
    """
    from .gbnf import Grammar
    choices = " | ".join(_gbnf_literal(n) for n in names)
    return Grammar.from_string('root ::= (%s) ">" .*' % choices)


def _env_int(name, raw, minimum=0):
    """Parse a server limit at import time with an actionable startup error."""
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise SystemExit("kindi: %s must be an integer (got %r)" % (name, raw)) from None
    if value < minimum:
        raise SystemExit("kindi: %s must be at least %d (got %d)" % (name, minimum, value))
    return value

MAX_BODY_MB = _env_int("KINDI_MAX_BODY_MB", os.environ.get("KINDI_MAX_BODY_MB", "16"), 1)
MAX_BODY_BYTES = MAX_BODY_MB * 1024 * 1024
# JSON nesting is bounded separately from bytes: 16 MiB of "[" is still a cheap body to send
# and an expensive one to validate/compile. Real API objects and schemas are far shallower.
_RESERVED_REQUEST_KEYS = ("_kindi_check", "_kindi_session", "_grammar")

# One engine runs one request; this bounds how many clients may wait behind it (KINDI_QUEUE_MAX=0: no waiting).
MAX_QUEUE = _env_int("KINDI_QUEUE_MAX", os.environ.get("KINDI_QUEUE_MAX", "8"), 0)

# A GBNF grammar or JSON schema is compiled synchronously in the request path; the 16 MiB body cap
# alone still allows a parse that blocks the event loop. Real grammars are far smaller than this.
MAX_GRAMMAR_CHARS = 100_000

# A stop sequence is checked against every generated token. Cap the list and its bytes so a
# 16 MiB request cannot turn each token into a scan of ~190,000 strings while it holds the engine.
MAX_STOP_SEQUENCES = 16
MAX_STOP_BYTES = 4096

# A streaming relay allows this many chunks to wait. The producer blocks when that many are
# outstanding, so a slow client applies backpressure instead of growing memory for the whole
# generation. The queue itself is unbounded; the semaphore is the single bound.
RELAY_QUEUE_MAX = 64

# A graceful shutdown waits this long for a streaming turn to finish and save itself. A stream
# that is still active after the wait is cancelled instead of leaving a cleared runner behind it.
CLOSE_TURN_WAIT_S = 5.0

# The access-log record of the request on this task. The middleware sets it; the generator wrapper
# receives the same dict because the engine runs on the GPU thread, where a context variable does not
# follow.
_CURRENT: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("kindi_request", default=None)

class QueueFull(Exception):
    """The bounded wait behind the active request is full: an HTTP 429 with Retry-After."""


async def _bounded_async(semaphore, fn, req):
    """Run a tokenizer/count task under a non-blocking bounded slot, or refuse instead of queueing."""
    if not semaphore.acquire(blocking=False):
        raise QueueFull("the server is busy: both bounded tokenization workers are in use")
    try:
        return await asyncio.get_event_loop().run_in_executor(None, fn, req)
    finally:
        semaphore.release()


class Gate(object):
    """Admission for the single engine.

    K.lock serialises generation, but nothing bounded the number of clients waiting for it: the executor queue
    is unbounded, so on a loaded server every extra request waited (for minutes) instead of being told to retry.
    The count is the number admitted (one running + up to max_queue waiting); rejections are counted for /metrics.
    """

    def __init__(self, max_queue, active=1):
        self.max_queue = max(0, int(max_queue))
        self.active = max(1, int(active))       # decode slots: this many requests run at once
        self._lock = threading.Lock()
        self.admitted = 0
        self.rejected = 0

    def enter(self):
        with self._lock:
            if self.admitted >= self.max_queue + self.active:
                self.rejected += 1
                raise QueueFull(self._busy_message(self.admitted, self.max_queue, self.active))
            self.admitted += 1

    @staticmethod
    def _busy_message(admitted, max_queue, active=1):
        return ("the server is busy: %d request(s) queued (KINDI_QUEUE_MAX=%d)"
                % (max(0, admitted - active), max_queue))

    def pre_reject(self):
        """Saturation hint before the body is read: the QueueFull message, or None.

        Admission still happens in enter() - this check is racy by design, and a request that
        slips through gets the same 429 after its body read as before. What it removes is the
        common overload case: every rejected request buffering up to MAX_BODY_BYTES first.
        It holds no slot, so it cannot leak one; enter()/release() pairing is untouched.
        """
        with self._lock:
            if self.admitted >= self.max_queue + self.active:
                return self._busy_message(self.admitted, self.max_queue, self.active)
        return None

    def release(self):
        with self._lock:
            if self.admitted:
                self.admitted -= 1

    @property
    def waiting(self):
        with self._lock:
            return max(0, self.admitted - self.active)

class RateLimiter(object):
    """A fixed-window per-source limit for generation requests.

    The queue bounds how many requests wait for the engine, but it does not stop one client from refilling the
    queue forever. This limiter is deliberately in-process and per source address: it is a cheap overload guard,
    not a distributed quota. ``per_minute=0`` disables it. Health, metrics and model-listing requests are not
    counted, so a monitor cannot lock itself out.
    """

    def __init__(self, per_minute, clock=None):
        self.per_minute = max(0, int(per_minute))
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._clients = {}
        self.rejected = 0

    def retry_after(self, client):
        """Return 0 if allowed, else the whole seconds until the window resets."""
        if not self.per_minute:
            return 0
        now = self._clock()
        window = int(now // 60)
        key = client or "-"
        with self._lock:
            current = self._clients.get(key)
            if current is None or current[0] != window:
                if len(self._clients) >= 4096:
                    self._clients = {k: v for k, v in self._clients.items() if v[0] == window}
                    if len(self._clients) >= 4096:          # a burst of distinct sources: drop the oldest key
                        self._clients.pop(next(iter(self._clients)))
                self._clients[key] = [window, 1]
                return 0
            if current[1] < self.per_minute:
                current[1] += 1
                return 0
            self.rejected += 1
            return max(1, int(math.ceil(60.0 - (now % 60.0))))

def _parse_json_body(raw):
    """Decode and bound one JSON body; runs off the event loop.

    `json.loads` and the depth/node walk are synchronous CPU work. A legal 16 MiB body is an
    effective request to block `/health`, streaming status and every other connection unless
    this runs on a worker thread.
    """
    try:
        value = load_json_body(raw, MAX_JSON_DEPTH, MAX_JSON_NODES)
    except JSONBodyError as e:
        raise RequestError(str(e)) from None
    return value

async def _read_json_body(request):
    """Read and parse a JSON body with a hard size cap through the shared guard."""
    limit = getattr(request.app.state, "max_body_bytes", MAX_BODY_BYTES)
    return await _guarded_json_body(request, limit, _parse_json_body)

_IMAGE_UNSUPPORTED = "this pack has no vision weights; image input is not supported"
_IMAGE_NO_PROJECTOR = ("this pack declares vision weights (mmproj), but no Kindi build implements a "
                       "vision projector yet; image input is not supported")

def _image_error(pack):
    """The 400 text for an image request, which no Kindi build can serve.

    A manifest that declares vision weights does not unlock acceptance: there is no projector in
    any build, so accepting the request would hand a text-only engine an image request and answer
    about an image it never saw. The message says which of the two situations the caller is in.
    """
    return _IMAGE_NO_PROJECTOR if _pack_has_vision(pack) else _IMAGE_UNSUPPORTED

def _pack_has_vision(pack):
    """True only when the selected pack names vision weights in its manifest.

    The manifest reader is `mmproj.declared`, the same one `kindi plan` and `/health` use, so a pack
    cannot declare vision weights to one of them and not the other.
    """
    from . import mmproj

    return bool(mmproj.declared(pack))

def _projector_health(pack, cfg):
    """The projector's placement, from the same policy `kindi plan` reports (`mmproj.policy`)."""
    from . import mmproj

    return dict(mmproj.policy(pack, cfg))

def _is_image_part(part):
    """An OpenAI-compatible content part that carries an image."""
    return (part.get("type") in IMAGE_PART_TYPES
            or "image_url" in part or "image" in part)


def _validate_messages_and_tools(req, image_error=_IMAGE_UNSUPPORTED):
    """Check the messages/tools shape shared by chat and prompt counting.

    A raw Request can carry a typo or a wrong JSON type into chat.render(); both the chat route and
    `/v1/tokenize` need the same 400 before they touch the engine or the prompt cache.
    """
    if not isinstance(req, dict):
        _request_error("the body must be a JSON object")

    messages = req.get("messages")
    if not isinstance(messages, list) or not messages:
        _request_error("messages must be a non-empty list")
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            _request_error("messages[%d] must be an object" % i)
        role = m.get("role")
        if not isinstance(role, str) or role not in ("system", "user", "assistant", "tool"):
            _request_error("messages[%d].role must be system, user, assistant or tool" % i)
        content = m.get("content")
        if content is not None and not isinstance(content, (str, list)):
            _request_error("messages[%d].content must be a string or a list" % i)
        if m.get("images"):
            _request_error("%s (messages[%d].images)" % (image_error, i))
        if role != "assistant" and (content is None or (isinstance(content, str) and not content.strip())):
            _request_error("messages[%d].content must contain text" % i)
        if isinstance(content, list):
            text_seen = False
            if not content and role != "assistant":
                _request_error("messages[%d].content must not be empty" % i)
            for j, part in enumerate(content):
                if not isinstance(part, dict):
                    _request_error("messages[%d].content[%d] must be an object" % (i, j))
                if _is_image_part(part):
                    _request_error("%s (messages[%d].content[%d])" % (image_error, i, j))
                if part.get("type") != "text":
                    _request_error("messages[%d].content[%d].type must be text" % (i, j))
                text = part.get("text")
                if not isinstance(text, str):
                    _request_error("messages[%d].content[%d].text must be a string" % (i, j))
                text_seen = text_seen or bool(text.strip())
            if role != "assistant" and not text_seen:
                _request_error("messages[%d].content must contain text" % i)
        if role == "assistant":
            calls = m.get("tool_calls")
            if calls is not None:
                if not isinstance(calls, list):
                    _request_error("messages[%d].tool_calls must be a list" % i)
                for j, call in enumerate(calls):
                    fn = call.get("function", call) if isinstance(call, dict) else None
                    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                        _request_error("messages[%d].tool_calls[%d] needs a function name" % (i, j))
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        if args.strip():
                            try:
                                decoded = json.loads(args)
                            except (ValueError, RecursionError):
                                _request_error("messages[%d].tool_calls[%d].arguments must be valid JSON" % (i, j))
                            if not isinstance(decoded, dict):
                                _request_error("messages[%d].tool_calls[%d].arguments must be a JSON object" % (i, j))
                    elif args is not None and not isinstance(args, dict):
                        _request_error("messages[%d].tool_calls[%d].arguments must be a string or object" % (i, j))

    tools = req.get("tools")
    if tools is not None:
        if not isinstance(tools, list):
            _request_error("tools must be a list")
        for i, tool in enumerate(tools):
            fn = tool.get("function", tool) if isinstance(tool, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                _request_error("tools[%d] needs a function name" % i)
            if fn.get("parameters") is not None and not isinstance(fn["parameters"], dict):
                _request_error("tools[%d].function.parameters must be an object" % i)

    if _prompt_too_large(req):
        _request_error(_PROMPT_TOO_LARGE, param="messages")

def _validate_request(req, image_error=_IMAGE_UNSUPPORTED, variant=None):
    """Check the OpenAI request shape before it reaches the engine or the prompt cache.

    The server takes a raw Request, so this is the boundary that turns a typo or a wrong JSON type into a
    400 RequestError instead of a KeyError/TypeError from chat.render() that would be reported as an engine
    failure (and, before this check, would clear the prompt cache).
    """
    for key in _RESERVED_REQUEST_KEYS:
        if key in req:
            _request_error("%s is an internal request field" % key, param=key)
    _validate_messages_and_tools(req, image_error)

    if "tool_choice" in req and req["tool_choice"] is not None and not isinstance(req["tool_choice"], (str, dict)):
        _request_error("tool_choice must be a string or an object")
    n = req.get("n")
    if n is not None:
        if isinstance(n, bool) or not isinstance(n, int):
            _request_error("n must be an integer", param="n")
        if n < 1:
            _request_error("n must be at least 1", param="n")
        if n > 1:
            _request_error("multiple completions (n > 1) are not supported", param="n")
    response_format = req.get("response_format")
    if response_format is not None:
        if not isinstance(response_format, dict):
            _request_error("response_format must be an object", param="response_format")
        rtype = response_format.get("type")
        if not isinstance(rtype, str):
            _request_error("response_format.type must be a string", param="response_format")
        if rtype != "text" and rtype not in STRUCTURED_TYPES:
            _request_error(
                "structured output (response_format type %r) is not supported; use text, "
                "json_object, json_schema or grammar" % rtype, param="response_format")
        if rtype in STRUCTURED_TYPES:
            if req.get("tools"):
                _request_error("tools are not supported together with structured output",
                               param="response_format")
            if rtype == "grammar":
                grammar_text = response_format.get("grammar")
                if not isinstance(grammar_text, str) or not grammar_text.strip():
                    _request_error(
                        "a grammar response_format needs a non-empty \"grammar\" string (GBNF)",
                        param="response_format")
                if len(grammar_text) > MAX_GRAMMAR_CHARS:
                    _request_error("grammar is too large (max %d characters)" % MAX_GRAMMAR_CHARS,
                                   param="response_format")
                from .gbnf import Grammar

                try:
                    req["_grammar"] = Grammar.from_string(grammar_text)
                except ValueError as e:
                    _request_error("invalid grammar: %s" % e, param="response_format")
            if rtype == "json_schema":
                schema = _response_format_schema(response_format)
                if schema is None:
                    _request_error(
                        "json_schema must be an object with a \"schema\" object",
                        param="response_format")
                try:
                    schema_text = json.dumps(schema, ensure_ascii=False, allow_nan=False)
                except ValueError:
                    _request_error("json_schema contains a non-finite number", param="response_format")
                if len(schema_text) > MAX_GRAMMAR_CHARS:
                    _request_error("json_schema is too large (max %d characters)" % MAX_GRAMMAR_CHARS,
                                   param="response_format")
                from .jsongrammar import grammar_from_schema

                try:
                    req["_grammar"] = grammar_from_schema(schema)
                except ValueError as e:
                    _request_error("invalid JSON schema: %s" % e, param="response_format")
    if req.get("stream") is not None and not isinstance(req["stream"], bool):
        _request_error("stream must be true or false")
    if req.get("logprobs") is not None and not isinstance(req["logprobs"], bool):
        _request_error("logprobs must be true or false")
    if req.get("parallel_tool_calls") is not None and not isinstance(req["parallel_tool_calls"], bool):
        _request_error("parallel_tool_calls must be true or false")
    if req.get("enable_thinking") is not None and not isinstance(req["enable_thinking"], bool):
        _request_error("enable_thinking must be true or false")

    stop = req.get("stop")
    if stop is not None:
        if isinstance(stop, str):
            stops = [stop]
        elif isinstance(stop, list) and all(isinstance(s, str) for s in stop):
            stops = stop
        else:
            _request_error("stop must be a string or a list of strings")
        if len(stops) > MAX_STOP_SEQUENCES:
            _request_error("stop has too many sequences (max %d)" % MAX_STOP_SEQUENCES, param="stop")
        if sum(len(s.encode("utf-8")) for s in stops) > MAX_STOP_BYTES:
            _request_error("stop is too large (max %d bytes)" % MAX_STOP_BYTES, param="stop")

    so = req.get("stream_options")
    if so is not None:
        if not isinstance(so, dict):
            _request_error("stream_options must be an object")
        if so.get("include_usage") is not None and not isinstance(so["include_usage"], bool):
            _request_error("stream_options.include_usage must be true or false")
    kw = req.get("chat_template_kwargs")
    if kw is not None:
        if not isinstance(kw, dict):
            _request_error("chat_template_kwargs must be an object")
        if kw.get("enable_thinking") is not None and not isinstance(kw["enable_thinking"], bool):
            _request_error("chat_template_kwargs.enable_thinking must be true or false")
        if kw.get("preserve_thinking") is not None and not isinstance(kw["preserve_thinking"], bool):
            _request_error("chat_template_kwargs.preserve_thinking must be true or false")
        if kw.get("reasoning_effort") is not None and not isinstance(kw["reasoning_effort"], str):
            _request_error("chat_template_kwargs.reasoning_effort must be a string",
                           param="chat_template_kwargs.reasoning_effort")
    if req.get("reasoning_effort") is not None and not isinstance(req["reasoning_effort"], str):
        _request_error("reasoning_effort must be a string", param="reasoning_effort")
    # The 2.5 vocabulary is checked here, not only in chat._render27: an unknown name surfaced as a plain
    # ValueError from check_prompt(), which is already a 400 but named no field (round-5 audit 5.1).
    if variant == "bonsai27":
        effort = req.get("reasoning_effort")
        if effort is None:
            effort = (req.get("chat_template_kwargs") or {}).get("reasoning_effort")
        try:
            chat.check_effort(effort)
        except ValueError as exc:
            _request_error(str(exc), param="reasoning_effort")

    for key, lo in (("max_tokens", 1), ("max_completion_tokens", 1), ("top_k", 0),
                    ("top_logprobs", 0), ("repeat_last_n", -1), ("thinking_budget_tokens", 0),
                    ("thinking_budget", 0), ("seed", None)):
        value = req.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            _request_error("%s must be an integer" % key)
        if lo is not None and value < lo:
            _request_error("%s must be at least %d" % (key, lo))

    for key, lo, hi in (("temperature", 0.0, None), ("top_p", 0.0, 1.0), ("min_p", 0.0, 1.0),
                        ("repeat_penalty", 0.0, None), ("presence_penalty", -2.0, 2.0)):
        value = req.get(key)
        if value is None:
            continue
        if not _finite_number(value):
            _request_error("%s must be a finite number" % key)
        if lo is not None and value < lo:
            _request_error("%s must be at least %s" % (key, lo))
        if hi is not None and value > hi:
            _request_error("%s must be at most %s" % (key, hi))
    if req.get("top_p") == 0:
        _request_error("top_p must be greater than 0")
    if req.get("repeat_penalty") == 0:
        _request_error("repeat_penalty must be greater than 0")
    if req.get("top_logprobs") is not None and req["top_logprobs"] > 20:
        _request_error("top_logprobs must be at most 20")
    return req

def _two_cards():
    from .backends.gemma4 import two_cards
    return two_cards()

# Families with a server-specific generation path. Every one also has a registry adapter, so
# `kindi verify`/`kindi bench` resolve the same family. A manifest whose `backend` is outside this
# set is refused instead of falling through to the dense engine: `make_engine` would resolve an
# external adapter, and this HTTP loop does not know its engine contract.
SERVED_BACKENDS = ("kindi_nanbeige", "kindi_lightning", "kindi_gemma4",
                   "kindi_kq", "kindi_qwen4exp", "kindi_inkling2",
                   "kindi_arc", "kindi_arc_inkling")
UNSERVED_BACKENDS = {
    "kindi_cascade": "the Cascade backend is converter/validator only; GPU K-quant Nemotron-H "
                     "kernels are pending, so it cannot be served yet",
    "kindi_dsv41": "DeepSeek V4.1 runs under `python -m kindi.dsv41_server`; its release gate is "
                    "dsv41.verify and this server does not drive that engine",
}

def _tensor_core_spec_reason(requested):
    """The one wording `/health` and the startup warning use for a requested mode with no TC path."""
    return ("KINDI_SPEC=%s requires the tensor-core plan engine: set "
            "KINDI_TC=1 (and do not set KINDI_TP=0)" % requested)

def served_backend(man):
    """The manifest family this server can serve, or a clear refusal.

    `None`/``""`` is the dense Bonsai family. The built-in special families are listed here once;
    an external `KINDI_BACKEND_MODULES` family has a registry adapter but no server contract, so it
    is refused rather than built as a dense engine and failing later in tokenizer setup.
    """
    family = man.get("backend") if isinstance(man, dict) else None
    if family in (None, ""):
        return None
    if family in SERVED_BACKENDS:
        return family
    if family in UNSERVED_BACKENDS:
        raise SystemExit("kindi: %s" % UNSERVED_BACKENDS[family])
    raise SystemExit(
        "kindi: %r is not a family the HTTP server serves (built-ins: dense, %s). An external "
        "KINDI_BACKEND_MODULES adapter can be resolved by the engine gateway, but its generation "
        "contract is not wired into kindi serve." % (family, ", ".join(SERVED_BACKENDS)))

class _RepeatWindow(object):
    """The repeat-penalty window over prompt+reply, updated incrementally instead of rebuilt per token."""

    def __init__(self, prompt, rlast, rp):
        self.rp, self.rlast, self.seen = rp, rlast, 0
        if rlast > 0:
            self.window = collections.deque(prompt[-rlast:], maxlen=rlast)
            self.counts = collections.Counter(self.window)
            self.codes = set(self.counts)
        else:
            self.window = self.counts = None
            self.codes = set(prompt)

    def update(self, gen):
        window, counts = self.window, self.counts
        while self.seen < len(gen):
            tok = gen[self.seen]
            self.seen += 1
            if self.rlast > 0:
                assert window is not None and counts is not None
                if len(window) == self.rlast:
                    old = window[0]
                    n = counts[old] - 1
                    if n:
                        counts[old] = n
                    else:
                        del counts[old]
                        self.codes.discard(old)
                window.append(tok)
                counts[tok] = counts.get(tok, 0) + 1
                self.codes.add(tok)
            else:
                self.codes.add(tok)
        return self.rp, self.codes


def slots_ignored(variant, has_slots, env=None):
    """the start-up line when KINDI_SLOTS (or --slots) asks for more than one decode slot and the engine has none
    (#89: the setting did nothing, silently); None when nothing was asked or the engine has slots"""
    env = os.environ if env is None else env
    try:
        n = int(env.get("KINDI_SLOTS", "1") or 1)
    except ValueError:
        return None
    if n <= 1 or has_slots:
        return None
    return "KINDI_SLOTS=%d ignored: the %s engine has no decode slots (one request at a time)" % (n, variant)


def _text_match(owner, T, cache, tok):
    """the prompt with its cached prefix found by text (kindi/textmatch.py): cache (a Runner or a G4Cache) holds
    .tokens and .parked; T when off or nothing to find"""
    from . import textmatch
    cands = [getattr(cache, "tokens", None)] + [P.get("tokens") for P in getattr(cache, "parked", None) or []
                                                 if isinstance(P, dict)]
    return textmatch.apply(owner, T, [c for c in cands if c], tok, log=getattr(owner, "log", None))


class Kindi(GrammarPrewarm):
    """Engine + tokenizer + cache + sampler, shared by the HTTP layer and `kindi chat`."""

    # The engine is one of several backend classes (dense, Lightning, Gemma 4, ...), chosen at runtime; it is
    # non-None for the whole serving lifetime and is cleared only by close(), which the tests pin. The runner
    # and tokenizer are likewise runtime-selected, so keep them statically Any across close().
    eng: Any
    runner: Any
    tok: Any
    slot: int
    last_used: float
    _checked_out: bool
    gate: Any

    def __init__(self, cfg, log=print):
        try:
            import cupy as cp
        except ImportError:              # a CPU-only host (KINDI_DEVICE=cpu)
            cp = None
        from .engine import make_engine
        from .tokenizer import Tok
        self.cp, self.cfg, self.log = cp, cfg, log
        pack = cfg["pack"]
        if not os.path.exists(os.path.join(pack, "kindi_pack.json")):
            raise SystemExit("kindi: no model pack at %s - run: kindi convert <model.gguf>" % pack)
        man = load_json(os.path.join(pack, "kindi_pack.json"))
        family = served_backend(man)
        self.pack_id = (man.get("source_sha256") or "pack")[:12]
        self.native = family == "kindi_gemma4"
        if cfg.get("lora") and family not in (None, ""):
            raise SystemExit("kindi: LoRA adapters apply to dense Ternary-Bonsai packs; the %r backend "
                             "does not load one" % family)
        self.busy = {"active": False, "phase": "", "prompt_tokens": 0, "cached": 0, "read": 0, "generated": 0,
                     "started": 0.0}
        self.nanbeige = None
        self._closed = False
        self._closing = False
        self._turn_saves = 0
        self._turn_saves_cv = threading.Condition()
        self._active_cancels = set()
        # four unrelated tokenizers fill this slot (SPM, Tok, LightningTokenizer, Inkling2Tokenizer):
        # the code uses the duck-typed contract, so the union is Any rather than one class's API
        self.tok: Any
        if family == "kindi_nanbeige":        # llama-arch K/I-quant GGUF (Nanbeige 4.3 33B)
            from .nanbeige_gen import NanbeigeBackend
            self.variant = "nanbeige"
            self.nanbeige = NanbeigeBackend(man, cfg, log=log)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif family == "kindi_lightning":     # Nemotron-H MoE GGUF (Nemotron 3.5 Lightning 30B-A3B)
            from .lightning_gen import LightningBackend
            self.variant = "lightning"
            self.nanbeige = LightningBackend(man, cfg, log=log)   # (the same backend interface as Nanbeige's)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif family == "kindi_kq":             # BPE models on the Nanbeige kernels (MiniCPM5, LFM3)
            from .kq_gen import KQBackend
            self.variant = "kq"
            self.nanbeige = KQBackend(man, cfg, log=log)          # (the backend interface of Lightning's)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif family == "kindi_qwen4exp":       # Qwen3.6 A3B / Qwen3.8 dense (the qwen4exp card engine)
            from .qwen4exp_cli import check_shards
            check_shards(man)
            from .fingerprint import fast_path_gate
            fast_path_gate(man, log=log)      # a file without a reference that is not verified: the exact path
            from .qwen4exp_gen import FlashNextBackend
            self.variant = "flashnext"
            self.nanbeige = FlashNextBackend(man, cfg, log=log)   # (the backend interface of Lightning's)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif man.get("backend") == "kindi_arc":           # Qwen3.8-27B / Qwen3.6-35B-A3B / Ornith on the Arc engine
            from .arc.backend import ArcBackend
            self.variant = "arc"
            self.nanbeige = ArcBackend(man, cfg, log=log)         # (the backend interface of Lightning's)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif man.get("backend") == "kindi_arc_inkling":   # Inkling 2 Mini on the Intel Arc engine (kindi/arc/inkling.py)
            from .arc.inkserve import backend as arc_inkling
            self.variant = "inkling2"
            self.nanbeige = arc_inkling(man, cfg, log=log)        # (InklingBackend over the Arc engine)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif man.get("backend") == "kindi_inkling2":      # Inkling 2 Mini (looped MoE; kindi/inkling2.py)
            from .inkling2_gen import InklingBackend
            self.variant = "inkling2"
            self.nanbeige = InklingBackend(man, cfg, log=log)     # (the same backend interface as Lightning's)
            self.eng, self.tok, self.runner, self.sample = self.nanbeige.eng, self.nanbeige.tok, None, None
        elif self.native:
            from .gemma4 import Engine as NativeEngine
            from .gemma4_tokenizer import Tok as GemmaTok
            self.variant = "gemma4"
            self.model_path = man["model_path"]
            man["pack_path"] = pack
            self.tok = GemmaTok(self.model_path)
            if _two_cards():
                from .gemma4_tp import TPEngine as NativeEngine
            self.eng = NativeEngine(man, ctx=cfg["ctx"], log=log)
            from .gemma4_cache import G4Cache
            self.g4cache = G4Cache(self.eng, log=log)
            self.runner = None
            self.sample = None
        else:
            self.variant = chat.template_variant(pack)      # qwen35 (2B/4B/9B) or bonsai27 (the 27B template)
            tandem = str(cfg.get("tandem", "off") or "off").strip().lower().replace("_", "-")
            clusters = None
            if tandem == "off":
                cl_path = os.path.join(pack, "head_clusters.npz")
                if os.path.exists(cl_path):
                    clusters = dict(np.load(cl_path, allow_pickle=False))
            from . import lora as _lora
            lora = _lora.resolve(cfg.get("lora", ""), pack, log=log)
            self.eng = make_engine(pack, ctx=cfg["ctx"], clusters=clusters, log=log, tandem=tandem,
                                   cpu_layers=cfg.get("tandem_cpu_layers"),
                                   gpu=cfg.get("tandem_gpu"),
                                   lora=lora)
            self.tok = Tok(self.eng.vocab, os.path.join(pack, "merges.txt"))
            if tandem != "off":
                from .tandem import TandemRunner
                self.runner = TandemRunner(self.eng, cfg, self.pack_id, log=log, progress=self.busy)
            else:
                self.runner = Runner(self.eng, cfg, self.pack_id, log, progress=self.busy)
            self.sample = Sampler(self.eng)
            # CPU and Arc engines have no shared batched plan; when slots are requested, each
            # slot gets its own engine and state and the slot guard still serializes copies
            # with passes.
            if (tandem == "off" and getattr(self.eng, "slots", None) is None
                    and type(self.eng).__module__ in ("kindi.cpu", "kindi.intel_engine")):
                from . import slots as _slots
                n = _slots.wanted()
                if n > 1:
                    if n > 8:
                        getattr(self.eng, "close", lambda: None)()
                        raise SystemExit("kindi: at most 8 slots")
                    log("decode slots: %d CPU/Arc engines, one full model copy each (memory scales with slots)" % n)
                    extras = []
                    try:
                        for _ in range(n - 1):
                            extras.append(make_engine(pack, ctx=cfg["ctx"], clusters=clusters, log=log,
                                                      tandem=tandem, cpu_layers=cfg.get("tandem_cpu_layers"),
                                                      gpu=cfg.get("tandem_gpu"), lora=lora))
                        self.eng.slots = _slots.EngineSlots([self.eng] + extras, log=log)
                    except BaseException:
                        for e in extras:
                            getattr(e, "close", lambda: None)()
                        getattr(self.eng, "close", lambda: None)()
                        raise
        self.supports_logprobs = self.variant == "gemma4"
        self.supports_json_grammar = self.variant in ("qwen35", "bonsai27", "gemma4", "nanbeige", "lightning")   # these paths carry the JSON automaton
        # The dense Runner or a served backend that implements the optional turn_end hook owns saved turns.
        # Every other backend advertises unsupported instead of treating the documented save as a silent
        # no-op (HIF-6). Do not cache the owner: close() clears the engine side, and a retained owner would
        # keep the runner and its cache alive after shutdown.
        self.supports_saved_turns = self._turn_owner() is not None
        self.turn_saves_unsupported = 0
        if not self.supports_saved_turns:
            log("saved turns: this backend has no turn snapshot; /v1/models reports saved_turns=false")
        self.lock = threading.RLock()        # reentrant: a background request runs waiting chat requests inside its own turn
        self.stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
                      "spec_passes": 0, "spec_drafted": 0, "spec_accepted": 0,
                      "errors": 0, "gen_seconds": 0.0, "last_tok_s": 0.0, "last_ttft_s": 0.0}
        self.stats_lock = threading.Lock()    # one view per slot updates the shared counters
        self.t0 = time.time()
        self._grammar_texts = None
        self._grammar_texts_lock = threading.Lock()
        self.slot_views = None
        if getattr(self.eng, "slots", None) is not None:
            self._make_slots(cfg, log)
        else:
            note = slots_ignored(self.variant, False)
            if note:
                log(note)

    # ------------------------------------------------------------------ decode slots (F7, kindi/slots.py)
    def _make_slots(self, cfg, log):
        """one view of this server per slot: its own engine facade, prompt cache, progress and lock; the views share
        the stats. A request takes a free view (acquire) and runs generate on it."""
        import copy

        from .cache import _ram_bytes
        from .slots import Batcher, Slot
        ss = self.eng.slots
        self.batcher = Batcher(ss)
        c2 = dict(cfg)
        budget = int(cfg.get("checkpoint_budget_mb") or 0) or _ram_bytes() // 5 // 2 ** 20
        c2["checkpoint_budget_mb"] = max(64, budget // ss.n)
        base_runner = getattr(self, "runner", None)
        shared_openings = getattr(base_runner, "openings", None)
        shared_turns = getattr(base_runner, "turns", None)
        views = []
        for k in range(ss.n):
            v = copy.copy(self)
            v.slot = k
            v.slot_views = None
            v.eng = Slot(ss, self.batcher, k)
            v.busy = {"active": False, "phase": "", "prompt_tokens": 0, "cached": 0, "read": 0, "generated": 0,
                      "started": 0.0}
            kwargs = {}
            if shared_openings is not None:
                kwargs["openings"] = shared_openings
            if shared_turns is not None:
                kwargs["turns"] = shared_turns
            v.runner = Runner(v.eng, c2, self.pack_id, log, progress=v.busy, **kwargs)
            v.sample = Sampler(v.eng)
            v.lock = threading.RLock()
            v.last_used = 0.0
            v._checked_out = False
            views.append(v)
        self.slot_views, self.slot_free = views, list(views)
        self.slot_cv = threading.Condition()
        self.slot_sched = SlotScheduler(ss.n, log=log)
        log("decode slots: %d requests at a time; drafting (KINDI_SPEC, the MTP head, DSpine) is off with slots" % ss.n)

    def acquire_slot(self):
        """Wait for a free slot view. Raises RuntimeError during shutdown."""
        cv = getattr(self, "slot_cv", None)
        if cv is None:
            return self
        with cv:
            while True:
                if getattr(self, "_closed", False) or getattr(self, "_closing", False):
                    raise RuntimeError("server is shutting down")
                free = getattr(self, "slot_free", None)
                if free:
                    v = free.pop(0)
                    v._checked_out = True
                    v.last_used = time.time()
                    return v
                cv.wait(0.05)

    def checkout_slot(self, slot, cancel=None):
        """Wait for one named slot view (KV save/restore uses this).

        When `cancel` is an Event that becomes set while this waits, return None without
        checking the view out so a cancelled request cannot leak the slot.
        """
        views = list(getattr(self, "slot_views", None) or [])
        if not views:
            raise ValueError("this server has no decode slots")
        slot = int(slot)
        if not 0 <= slot < len(views):
            raise ValueError("no slot %s (this server has %d)" % (slot, len(views)))
        target = views[slot]
        with self.slot_cv:
            while True:
                if cancel is not None and cancel.is_set():
                    return None
                if getattr(self, "_closed", False) or getattr(self, "_closing", False):
                    raise RuntimeError("server is shutting down")
                if (not getattr(target, "_checked_out", False)
                        and target in self.slot_free):
                    self.slot_free.remove(target)
                    target._checked_out = True
                    target.last_used = time.time()
                    return target
                self.slot_cv.wait(0.05)

    def release_slot(self, view):
        """Return a checked-out slot view to the pool after its engine release."""
        if view is None or view is self or not getattr(view, "_checked_out", False):
            return
        try:
            rel = getattr(getattr(view, "eng", None), "release", None)
            if callable(rel):
                rel()
        except Exception as e:  # noqa: BLE001 - a broken release must not leak the pool entry
            getattr(self, "log", lambda *a: None)("decode slot release failed: %s" % e)
        finally:
            cv = getattr(self, "slot_cv", None)
            if cv is not None:
                with cv:
                    view._checked_out = False
                    if (not getattr(self, "_closed", False)
                            and view in (getattr(self, "slot_views", None) or ())
                            and view not in self.slot_free):
                        self.slot_free.append(view)
                    cv.notify_all()

    def close(self):
        """Release every engine-owned resource once, and be safe to call twice.

        The saved-turn writer is a daemon thread: without this wait a graceful stop (uvicorn's
        SIGINT path, `serve()`'s finally) killed it mid-write and the newest turn - the one a
        restart would resume - was lost. `Turns.wait` is bounded, so a stuck disk cannot hang exit.
        Streaming responses register with `begin_turn` and release from their response background
        task; non-stream handlers register before generation and schedule the save with `force`, so
        a close that starts while a request is in flight waits for that save instead of clearing
        `runner` underneath it.
        A served family owns its engine through `nanbeige`; closing that backend once also closes
        the engine, so `K.eng` is not closed a second time. The Gemma cache holds host copies only
        and is dropped with the engine reference.
        """
        if getattr(self, "_closed", False):
            return
        self._closed = True
        cv = getattr(self, "_turn_saves_cv", None)
        if cv is not None:
            with cv:
                self._closing = True          # no new turn saves may be registered from here on
        for view in getattr(self, "slot_views", None) or ():
            view._closing = True
        owner = Kindi._turn_owner(self, writer=True)   # a runner without the hook still owns its write queue
        turns = getattr(owner, "turns", None)
        if owner is not None:
            # A queued after_turn job is a scheduler job: let it capture before `runner` is cleared below.
            # A close already on the engine thread cannot wait for that thread's queue: run the jobs here
            # instead (a deadlock would lose the same turn).
            if threading.current_thread().name.startswith("kindi-gpu"):
                if hasattr(SCHED, "run_waiting"):
                    SCHED.run_waiting(PRIO_TURN)
            elif hasattr(SCHED, "drain"):
                if not SCHED.drain(PRIO_TURN, CLOSE_TURN_WAIT_S):
                    getattr(self, "log", lambda *a: None)(
                        "saved turns: queued end-of-turn jobs did not drain in 5 s; the newest turn may not be on disk")
            if cv is not None and not _wait_turn_saves(self, CLOSE_TURN_WAIT_S):
                getattr(self, "log", lambda *a: None)(
                    "saved turns: an in-flight turn did not finish in %g s; checking for streams to cancel"
                    % CLOSE_TURN_WAIT_S)
            if turns is not None:
                close_turns = getattr(turns, "close", None)
                wait_turns = getattr(turns, "wait", None)
                if callable(close_turns):
                    drained_turns = close_turns(CLOSE_TURN_WAIT_S)
                elif callable(wait_turns):
                    drained_turns = wait_turns(CLOSE_TURN_WAIT_S)
                else:
                    drained_turns = True
                if not drained_turns:
                    getattr(self, "log", lambda *a: None)(
                        "saved turns: the write queue did not drain in %g s; the newest turn may not be on disk"
                        % CLOSE_TURN_WAIT_S)
            openings = getattr(owner, "openings", None)
            close_openings = getattr(openings, "close", None)
            wait_openings = getattr(openings, "wait", None)
            if callable(close_openings):
                drained = close_openings(CLOSE_TURN_WAIT_S)
            elif callable(wait_openings):
                drained = wait_openings(CLOSE_TURN_WAIT_S)
            else:
                drained = True
            if not drained:
                getattr(self, "log", lambda *a: None)(
                    "saved openings: an in-flight opening did not finish in %g s; the newest opening may not be on disk"
                    % CLOSE_TURN_WAIT_S)
                copying = getattr(openings, "is_copying", None)
                if (callable(copying) and copying()) or getattr(openings, "_preparing", 0):
                    getattr(self, "log", lambda *a: None)(
                        "saved openings: a host snapshot is still copying engine state; engine and runner left open")
                    return
        kv = getattr(self, "kv_sessions", None)
        if kv is not None:
            close_kv = getattr(kv, "close", None)
            if close_kv is not None:
                close_kv()
            self.kv_sessions = None
        if cv is not None and getattr(self, "_turn_saves", 0):
            active = self.cancel_streams()
            getattr(self, "log", lambda *a: None)(
                "saved turns: %d in-flight turn(s) outlived the %g s shutdown wait; "
                "registered streams were cancelled, their partial turns are not saved"
                % (active, CLOSE_TURN_WAIT_S))
            _wait_turn_saves(self, CLOSE_TURN_WAIT_S)
            if self._turn_saves:
                # Releasing the engine now would free buffers under the stream that still uses
                # them. Leave both open and report the loss; the process is shutting down.
                getattr(self, "log", lambda *a: None)(
                    "saved turns: in-flight turn(s) still hold the engine after cancellation; "
                    "engine and runner left open")
                return
        backend = getattr(self, "nanbeige", None)
        eng = getattr(self, "eng", None)
        views = list(getattr(self, "slot_views", None) or ())
        sched = getattr(self, "slot_sched", None)
        if sched is not None:
            sched.close(CLOSE_TURN_WAIT_S)

        def release():
            batcher = getattr(self, "batcher", None)
            if batcher is not None:
                getattr(batcher, "close", lambda: None)()
            slots = getattr(eng, "slots", None) if eng is not None else None
            if slots is not None:
                getattr(slots, "close", lambda: None)()
            closed = False
            if backend is not None:
                close_backend = getattr(backend, "close", None)
                if close_backend is not None:
                    close_backend()
                    closed = True
            if not closed and eng is not None:
                getattr(eng, "close", lambda: None)()
            if backend is not None and getattr(backend, "eng", None) is eng:
                backend.eng = None                 # a backend without close() must not retain the engine

        _on_engine_thread(release)
        for view in views:
            view.eng, view.runner, view.sample, view.tok = None, None, None, None
        self.slot_views = None
        self.slot_free = []
        self.slot_sched = None
        self.batcher = None
        self.eng = None
        self.nanbeige = None
        self.g4cache = None
        self.runner = None
        self.sample = None
        self.tok = None
        self.supports_saved_turns = False
        self._grammar_texts = None

    def grammar_token_texts(self):
        """The vocabulary as text, in id order (the dense/Gemma tokenizer's API)."""
        tokens = getattr(self.tok, "tokens", None)
        n = len(tokens) if tokens is not None else len(self.tok.vocab)
        return [self.tok.decode_bytes(i).decode("utf-8", "replace") for i in range(n)]

    def start_grammar_prewarm(self):
        """Build the index off the request path, on this engine or on its wrapped backend.

        Lightning and Nanbeige own their tokenizer's text list and generation code, so their
        backend prewarms the same list their requests use; the dense/Gemma paths use this class's.
        """
        backend = getattr(self, "nanbeige", None)
        if backend is not None:
            return backend.start_grammar_prewarm()
        if self.variant not in ("qwen35", "bonsai27", "gemma4"):
            return None
        return super(Kindi, self).start_grammar_prewarm()

    def head_mode(self):
        """exact | fast: the state file (written by `kindi head`) wins over the config."""
        try:
            with open(os.path.join(self.cfg["state_dir"], "head_mode"), encoding="utf-8") as f:
                v = f.read().strip().lower()
            if v in ("exact", "fast"):
                return v
        except OSError:
            pass
        return self.cfg["head"]

    def head_active(self):
        """the head that runs: "fast" only when the engine has a fast head (the 27B, Nanbeige and the CPU engine have none)"""
        m = self.head_mode()
        if m == "fast" and getattr(self.eng, "hsl", None) is None and getattr(self.eng, "fast_centroids", None) is None:
            return "exact"
        return m

    def _pick(self, nxt, temperature, top_p, top_k, rng, min_p=0.0, penalty=None, presence=None,
              allowed=None):
        """the next token: already drawn by speculative sampling, or sampled now"""
        ps = getattr(self.eng, "spec_presampled", None)
        if ps is not None:
            self.eng.spec_presampled = None
            return ps
        return self.sample(nxt, temperature, top_p, top_k, rng, min_p, penalty, presence,
                           allowed=allowed)

    def _g4_text(self,token):
        return self.tok.decode_bytes(token).decode("utf-8","replace")

    def _g4_call_token(self,logits,grammar,gst,temperature,top_p,top_k,rng):
        """the next token inside a tool call: the best candidates that keep the call syntax valid. The search widens
        (64, 1,024, 8,192 candidates) until one fits; if none fits, the free choice stands and the parser decides."""
        for width in (64,1024,8192):
            width=min(width,logits.size)
            idx=self.cp.argpartition(logits,-width)[-width:]
            cand=self.cp.asnumpy(idx).astype(np.int64,copy=False); sc=self.cp.asnumpy(logits[idx]).astype(np.float64)
            order=np.argsort(-sc); cand,sc=cand[order],sc[order]
            keep=[i for i,c in enumerate(cand) if int(c) not in self.tok.stop_ids
                  and grammar.advance(gst,self._g4_text(int(c))) is not None]
            if keep:
                cand,sc=cand[keep],sc[keep]
                if temperature<=0: return int(cand[0])
                return Sampler._pick(cand,sc,temperature,top_p,top_k,rng)
        return int(self.cp.argmax(logits).item())

    def _g4_json_token(self,logits,grammar,gstate,temperature,top_p,top_k,rng):
        """the next token inside a structured-output reply: the best grammar-legal one, from the full vocabulary,
        so the finished reply parses against the schema by construction (same allowed-set rule as the dense path)."""
        allowed=grammar.vocab_allowed(gstate,self.grammar_texts())
        if grammar.done(gstate):
            allowed=np.concatenate([allowed,np.array(sorted(self.tok.stop_ids),dtype=np.int64)])
        if allowed.size==0:
            raise RuntimeError("structured-output grammar allowed no token")
        scores=self.cp.asnumpy(logits)[allowed]
        if temperature<=0: return int(allowed[int(np.argmax(scores))])
        return Sampler._pick(allowed,scores.astype(np.float64),temperature,top_p,top_k,rng)

    def _generate_gemma(self,req,cancel=None):
        from . import gemma4_tools
        from .gemma4_chat import render as render_gemma
        cfg=self.cfg; messages=gemma4_tools.prepare_messages(req.get("messages") or [])
        from . import oai
        tools,_=oai.check(req,can_force=False,structured=True)   # #38, but the schema is this path's own grammar
        kw=dict(req.get("chat_template_kwargs") or {})
        kw["enable_thinking"]=bool(kw.get("enable_thinking",req.get("enable_thinking",False)))
        kw["conversational_mode"]=bool(kw.get("conversational_mode",False))
        if is_structured(req.get("response_format") or {}):
            kw["enable_thinking"]=False       # a structured reply is the whole reply
        prompt=render_gemma(self.model_path,messages,tools,kw,True)
        jgrammar=jstate=None
        rf=req.get("response_format") or {}
        if is_structured(rf):
            jgrammar=_response_format_grammar(rf, req); jstate=jgrammar.start()
            thinking_open=False     # a structured reply is the whole reply: it never enters a thought channel
        else:
            thinking_open=prompt.endswith(gemma4_tools.THINK_OPEN+"thought\n")   # after a tool response, thinking on
        sorter=gemma4_tools.Stream(thinking_open)
        ids=self.tok.encode(prompt)
        if not ids: raise ValueError("Gemma 4 chat template produced an empty prompt")
        if len(ids)>=self.eng.ctx:
            raise ContextOverflow(len(ids),self.eng.ctx)
        if req.get("_kindi_check"): return ids            # check_prompt(): the prompt is valid, nothing to run
        ids=_text_match(self,ids,getattr(self,"g4cache",None),self.tok)
        self.eng.shortlist=cfg["fast_clusters"] if self.head_mode()=="fast" and self.eng.fast_centroids is not None else 0
        max_new=int(req.get("max_tokens") or req.get("max_completion_tokens") or cfg["max_tokens"])
        max_new=max(1,min(max_new,self.eng.ctx-len(ids)))
        temperature=float(req.get("temperature",cfg["temperature"]))
        top_p=float(req.get("top_p",cfg["top_p"])); top_k=int(req.get("top_k",cfg["top_k"]))
        # OpenAI logprobs: the model's own distribution (the logits at temperature 1), as llama.cpp reports it
        want_lp=bool(req.get("logprobs")); n_lp=max(0,min(20,int(req.get("top_logprobs") or 0)))
        lp_out=[] if want_lp else None
        seed=req.get("seed")
        rng=np.random.RandomState(seed if seed is not None else int(time.time()*1000)%2**31)
        stop=req.get("stop") or []
        if isinstance(stop,str): stop=[stop]
        stop_seq=[x for x in stop if x]; stop_win=max((len(x) for x in stop_seq), default=0); stop_from=0
        self.eng.reset()
        started=time.time()
        self.busy.update(active=True,phase="prompt",prompt_tokens=len(ids),cached=0,read=0,generated=0,started=started)
        self.stats["requests"]+=1
        self.log("Gemma 4 request: %d prompt tokens (max %d new)"%(len(ids),max_new))
        try:
            batch_size=max(1,min(512,int(os.environ.get("KINDI_G4_PREFILL_BATCH","512"))))   # the KV ring takes 512 at once
            end_prompt=len(ids)-1
            pos=self.g4cache.prepare(ids)                  # positions already on the card (the prompt cache)
            self.busy["cached"]=pos
            while pos<end_prompt:
                if cancel is not None and cancel.is_set():
                    self.busy["active"]=False; return
                end=min(end_prompt,pos+batch_size)
                if end-pos>1:
                    self.eng.forward_batch(ids[pos:end],pos)
                else:
                    self.eng.forward(ids[pos],pos,logits=False)
                self.g4cache.advanced(ids[:end],checkpoint=True)
                pos=end;self.busy["read"]=pos
            if cancel is not None and cancel.is_set():
                self.busy["active"]=False;return
            logits=self.eng.forward(ids[-1],len(ids)-1,logits=True)
            self.g4cache.advanced(ids,checkpoint=True)
            self.busy["read"]=len(ids)
            prompt_done=time.time()
            self.busy["phase"]="generating"
            decoder=codecs.getincrementaldecoder("utf-8")(errors="replace")
            content=[]; generated=[]; finish="length"; text=""; ttft=None
            # inside a tool call, only tokens that keep the call syntax valid are sampled (as llama.cpp's grammar does)
            grammar=gemma4_tools.CallGrammar([(t.get("function") or t).get("name") for t in tools]) if tools else None
            call_open=self.tok.ids.get(gemma4_tools.CALL_OPEN)
            parallel=bool(req.get("parallel_tool_calls",False))
            gst=None
            for n in range(max_new):
                if cancel is not None and cancel.is_set():
                    finish="stop"; break
                if jgrammar is not None:
                    token=self._g4_json_token(logits,jgrammar,jstate,temperature,top_p,top_k,rng)
                elif gst is not None:
                    token=self._g4_call_token(logits,grammar,gst,temperature,top_p,top_k,rng)
                elif temperature<=0:
                    token=int(self.cp.argmax(logits).item())
                else:
                    if top_k>0 and top_k<logits.size:
                        shortlist=self.cp.argpartition(logits,-top_k)[-top_k:]
                        scores=self.cp.asnumpy(logits[shortlist])
                        candidates=self.cp.asnumpy(shortlist).astype(np.int64,copy=False)
                    else:
                        scores=self.cp.asnumpy(logits)
                        candidates=np.arange(scores.size,dtype=np.int64)
                    token=Sampler._pick(candidates,scores,temperature,top_p,top_k,rng)
                if ttft is None:
                    ttft=time.time()-started
                if token in self.tok.stop_ids:
                    finish="stop"; break
                if want_lp:
                    lz=logits.astype(self.cp.float32); m=lz.max()
                    lse=float((m+self.cp.log(self.cp.exp(lz-m).sum())).item())
                    ent={"token":self._g4_text(token),"id":int(token),"logprob":float(lz[token].item())-lse}
                    if n_lp:
                        ti=self.cp.argpartition(-lz,n_lp)[:n_lp]; tv=self.cp.asnumpy(lz[ti]); ti=self.cp.asnumpy(ti)
                        ent["top_logprobs"]=[{"token":self._g4_text(int(ti[j])),"id":int(ti[j]),"logprob":float(tv[j])-lse}
                                             for j in np.argsort(-tv)]
                    lp_out.append(ent)
                generated.append(token); self.busy["generated"]=len(generated)
                if n+1<max_new:      # queue the next step first: the text work below runs while the GPU computes it
                    logits=self.eng.forward(token,len(ids)+n); self.g4cache.append(token)
                piece=decoder.decode(self.tok.decode_bytes(token))
                text+=piece
                if jgrammar is not None:
                    advanced=jgrammar.advance(jstate,self._g4_text(token))
                    if advanced is None:
                        raise RuntimeError("structured-output grammar rejected a token it had allowed")
                    jstate=advanced
                hit=None
                if stop_seq:
                    _base=max(0,stop_from-(stop_win-1)); _tail=text[_base:]
                    for x in stop_seq:
                        _i=_tail.find(x)
                        if _i>=0:
                            hit=x; hit_at=_base+_i; break
                    if hit is None:
                        stop_from=len(text)
                if hit:
                    text=text[:hit_at]; finish="stop"; break
                if piece:
                    content.append(piece)
                    for kind,part in sorter.feed(piece):
                        # with tools, the text goes out once, parsed, at the end: a client never sees call markup
                        if kind=="text" and tools: continue
                        yield kind,part
                if grammar is not None:
                    if gst is None:
                        if token==call_open: gst=grammar.start()
                    else:
                        gst=grammar.advance(gst,self._g4_text(token))
                        if grammar.done(gst):
                            gst=None
                            if not parallel:               # one call per reply, as llama.cpp without parallel_tool_calls
                                finish="stop"; break
            self.busy["active"]=False
        except BaseException:
            self.busy["active"]=False
            raise
        elapsed=max(0.001,time.time()-prompt_done)
        self.stats["gen_seconds"]+=elapsed
        self.stats["last_tok_s"]=round(len(generated)/elapsed,2)
        ttft=prompt_done-started if ttft is None else ttft
        self.stats["last_ttft_s"]=round(ttft,3)
        self.stats["prompt_tokens"]+=len(ids)
        self.stats["cached_tokens"]+=self.busy.get("cached",0)
        self.stats["completion_tokens"]+=len(generated)
        self.log("Gemma 4 done: %d tokens in %.1fs (%.1f tok/s, %s)"%
                 (len(generated),elapsed,len(generated)/elapsed,finish))
        raw=(gemma4_tools.THINK_OPEN+"thought\n" if thinking_open else "")+"".join(content)
        reply,reasoning,calls=gemma4_tools.split_reply(raw)
        if not tools and calls: reply,calls=raw.strip(),[]
        if tools and not calls and gemma4_tools.CALL_CLOSE in raw:
            self.log("Gemma 4: call markup but no call parsed; the reply starts %r"%raw[:160])
        if calls: finish="tool_calls"
        if tools and reply: yield "text",reply
        yield "done",{"content":reply,"tool_calls":calls,"reasoning":reasoning,"finish":finish,"logprobs":lp_out,
          "usage":{"prompt_tokens":len(ids),"completion_tokens":len(generated),"total_tokens":len(ids)+len(generated),
                   "prompt_tokens_details":{"cached_tokens":self.busy.get("cached",0)}},
          "timing":{"prompt_s":round(prompt_done-started,2),"ttft_s":round(ttft,3),
                    "prompt_new_tokens":len(ids),"gen_s":round(elapsed,2),
                    "gen_tok_s":round(len(generated)/elapsed,2)}}

    def check_adapter(self, req):
        """a request's LoRA adapter (Flash-Next / A3B backend): ValueError (HTTP 400) for an unknown one"""
        f = getattr(self.nanbeige, "adapter_for", None)
        if f is not None:
            f(req)
        elif req.get("adapter") not in (None, "base", "none"):
            raise ValueError("adapter %r: this model's engine has no per-request adapters" % req.get("adapter"))

    def adapters(self):
        bank = getattr(self.nanbeige, "lora", None)
        if bank is None:
            return None
        default = getattr(self.nanbeige, "lora_default", (None, None))[0]
        return {"loaded": bank.names(), "active": bank.active, "scale": bank.active_scale,
                "default": default}

    def check_prompt(self, req):
        """Renders and counts the prompt of a request without the GPU or the lock, and returns its token ids. Raises
        ContextOverflow (the prompt does not fit the context) or ValueError (the prompt is not valid), so that a
        request gets an HTTP 400 at once: before the first byte of a stream, and before it waits for the engine.
        A backend (Flash-Next, Lightning, Nanbeige, Inkling) keeps per-request state in its generate(), so its check
        waits for the engine lock: a second request (opencode's title request beside its main one) then waits
        for the first instead of breaking it."""
        if _prompt_too_large(req):
            # Count-only routes (`/v1/messages/count_tokens`) reach here without `_validate_request`;
            # keep the same bound at the engine so no caller can tokenize an unbounded message prompt.
            raise ValueError(_PROMPT_TOO_LARGE)
        if self.nanbeige is not None:
            with self.lock:
                return self._check_prompt(req)
        return self._check_prompt(req)

    def _check_prompt(self, req):
        g = self.generate(dict(req, _kindi_check=True))
        try:
            while True:
                next(g)
        except StopIteration as e:
            return list(e.value or [])

    def encode_text(self, text, special=True):
        """the token ids of plain text (no chat template)"""
        try:
            return list(self.tok.encode(text, add_bos=special))     # SentencePiece tokenizers (Nanbeige)
        except TypeError:
            return list(self.tok.encode(text))

    def decode_ids(self, ids):
        dec = getattr(self.tok, "decode", None)
        if dec is not None:
            return dec([int(i) for i in ids])
        return b"".join(self.tok.decode_bytes(int(i)) for i in ids).decode("utf-8", "replace")

    def _turn_owner(self, writer=False):
        """The object that owns saved turns: the dense Runner, or a served backend with the optional hook.

        ``writer`` also accepts a runner with only a turn queue (no hook): close() must drain that queue,
        while after_turn() must not call a missing turn_end. This is the one resolution used by both.
        """
        runner = getattr(self, "runner", None)
        if runner is not None and (callable(getattr(runner, "turn_end", None))
                                   or (writer and getattr(runner, "turns", None) is not None)):
            return runner
        backend = getattr(self, "nanbeige", None)
        if backend is not None and callable(getattr(backend, "turn_end", None)):
            return backend
        return None

    def after_turn(self, locked=False):
        """after a request has been answered, on the engine thread: queue the end-of-turn state for disk.
        locked: the caller holds self.lock already (the stream generator). A served backend may implement
        the optional turn_end hook; when no owner exists, return False and report the capability as false
        instead of pretending the turn was saved."""
        owner = Kindi._turn_owner(self)
        if owner is None or getattr(self, "slot_views", None):
            if owner is None:
                self.turn_saves_unsupported = getattr(self, "turn_saves_unsupported", 0) + 1
                if not getattr(self, "_turn_save_warned", False):
                    self._turn_save_warned = True
                    getattr(self, "log", lambda *a: None)(
                        "saved turns: this backend has no turn snapshot; the answer is not saved")
            return False                              # (decode slots: each slot saves its turn before it is freed)
        if locked:
            owner.turn_end()
        else:
            with self.lock:
                owner.turn_end()
        return True

    def begin_turn(self, cancel=None):
        """Register an in-flight turn (a streaming response) so close() waits for its save.

        ``cancel`` is the stream's engine-cancel event. close() can set it when the stream does
        not finish inside its grace period, so a shutdown never clears the runner under a live
        stream. The event is removed by turn_done() when the response background task runs.
        """
        with self._turn_saves_cv:
            if self._closing:
                return False
            self._turn_saves += 1
            if cancel is not None:
                cancels = getattr(self, "_active_cancels", None)
                if cancels is None:
                    cancels = self._active_cancels = set()
                cancels.add(cancel)
            return True

    def turn_done(self, cancel=None):
        """Release a registration made by begin_turn, from the response background task."""
        with self._turn_saves_cv:
            self._turn_saves = max(0, self._turn_saves - 1)
            if cancel is not None:
                getattr(self, "_active_cancels", set()).discard(cancel)
            self._turn_saves_cv.notify_all()

    def cancel_streams(self):
        """Set every registered stream's cancel event; return how many were still active."""
        cv = getattr(self, "_turn_saves_cv", None)
        if cv is None:
            return 0
        with cv:
            events = list(getattr(self, "_active_cancels", ()))
        for event in events:
            event.set()
        return len(events)

    def schedule_turn(self, force=False):
        """Register a turn save before scheduling it, so close() cannot clear the runner underneath it.

        force: this request already registered with begin_turn, so a close() that started while it was
        generating must wait for the save instead of losing the turn.
        """
        with self._turn_saves_cv:
            if self._closing and not force:
                return False
            self._turn_saves += 1
        SCHED.submit(self._run_turn_save, PRIO_TURN)
        return True

    def _run_turn_save(self):
        try:
            self.after_turn()
        finally:
            self.turn_done()

    def _record_last_spec(self, sp):
        """Remember the last request's stats with the effective mode that produced them."""
        if not sp:
            return
        last = dict(sp)
        last["method"] = getattr(self.eng, "spec_mode", None)
        self.last_spec = last

    def drafting(self):
        """speculative drafting, for /health (Kindi Bridge shows it): what is actually attached, not
        what KINDI_SPEC asked for - the effective mode, why it differs from the request, the loaded
        head and its digest - and the last request's drafts and how many were accepted (REQ-0024)."""
        last = getattr(self, "last_spec", None)
        requested = os.environ.get("KINDI_SPEC", "0") or "0"
        out = {"enabled": False, "method": None, "requested": requested, "reason": None,
               "head": None, "head_sha256": None, "drafter": None, "last": None}
        if self.nanbeige is not None:
            m = [n for n, on in (("lookup", int(self.cfg.get("lookup") or 0) > 0),
                                 ("mtp", bool(self.cfg.get("mtp_head")))) if on]
            out.update(enabled=bool(m), method="+".join(m) or None)
        elif not self.native and hasattr(self.eng, "spec_begin"):
            from . import spec as _sp
            st = _sp.effective_state(self.eng, requested)
            head = st["head"] or {}
            dr = getattr(self.eng, "drafter", None)
            out.update(enabled=st["mode"] is not None, method=st["mode"], reason=st["reason"],
                       head=head.get("file") if head.get("state") == "loaded" else None,
                       head_sha256=(head.get("sha256") or "")[:12] or None,
                       drafter=getattr(getattr(dr, "eng", None), "pack", None) or (type(dr).__name__ if dr else None))
        elif not self.native and requested not in ("", "0", "off"):
            # without KINDI_TC=1, spec.install() never patches spec_begin onto the engine, so there is
            # no effective state to resolve; name the missing path instead of returning a null reason.
            out["reason"] = _tensor_core_spec_reason(requested)
        if last and last.get("drafted"):
            out["last"] = {"method": last.get("method") or out["method"],
                           "passes": last.get("passes", 0), "drafted": last["drafted"],
                           "accepted": last.get("accepted", 0),
                           "acceptance": round(last.get("accepted", 0) / float(last["drafted"]), 3)}
        return out

    def progress(self):
        """the request being served: phase, tokens reused, read and to read, generated"""
        views = self.slot_views or []
        if views:
            act = [v for v in views if v.busy["active"]]
            if not act:
                return None
            p = act[0].progress()
            p["slots_busy"] = len(act)
            return p
        b = self.busy
        if not b["active"]:
            return None
        return {"phase": b["phase"], "elapsed_s": round(time.time() - b["started"]),
                "prompt_tokens": b["prompt_tokens"], "reused": b["cached"], "read": b["read"],
                "to_read": max(0, b["prompt_tokens"] - b["cached"]), "generated": b["generated"]}

    def _generation_cleanup(self):
        """End a generation attempt, including one that failed before its decode loop started."""
        sp = self.eng.spec_end() if hasattr(self.eng, "spec_end") else None
        self.busy["active"] = False
        if hasattr(self.runner, "idle"):
            self.runner.idle()                            # (KINDI_CKPT_VRAM: checkpoint host copies now)
        return sp

    def generate(self, req, cancel=None):
        """Yields ("text", piece) while generating, then ("done", info). cancel: a threading.Event set when the
        client disconnects (prompt reading and generation stop at the next token)."""
        if self.nanbeige is not None:
            return (yield from self.nanbeige.generate(self, req, cancel))
        if self.native:
            return (yield from self._generate_gemma(req, cancel))
        grammar = None
        rf = req.get("response_format")
        if is_structured(rf):
            grammar = _response_format_grammar(rf, req)
            gstate = grammar.start()
            self.grammar_texts()
        cfg = self.cfg
        messages = req.get("messages") or []
        from . import oai
        tools, force = oai.check(req, can_force=True, structured=True)   # #38; schemas compile below
        think = bool((req.get("chat_template_kwargs") or {}).get("enable_thinking", req.get("enable_thinking", False)))
        if force is not None:
            think = False                                # a forced call is the whole reply: no thinking block first
        if grammar is not None:
            # the grammar constrains the visible reply; a thinking block would sample the same
            # constrained vocabulary into reasoning and spend the answer's tokens on it
            think = False
        forced = oai.forced_call_prefix(force) if force is not None else ""
        name_grammar = name_state = None
        if force == "":                       # a forced call whose function name the model chooses
            names = oai.tool_names(tools)
            if len(names) > 1:
                try:
                    name_grammar = _tool_name_grammar(names)
                    name_state = name_grammar.start()
                except ValueError as e:           # a pathological name: leave the name open
                    self.log("tool-name constraint skipped: %s" % e)
        if grammar is not None:
            think = False                                # a structured reply is the whole reply
        budget = req.get("thinking_budget_tokens") or req.get("thinking_budget") or cfg.get("thinking_budget") or 0
        budget = int(budget) if think else 0
        from .profiles import sampling_defaults
        sd = sampling_defaults(cfg, think)          # the publisher profile and the explicit config values
        g = lambda k, d: d if req.get(k) is None else req.get(k)  # noqa: E731

        def dflt(k, fallback):
            v = sd.get(k)
            return fallback if v is None else v
        temperature = float(g("temperature", dflt("temperature", cfg["temperature"])))
        top_p = float(g("top_p", dflt("top_p", cfg["top_p"])))
        top_k = int(g("top_k", dflt("top_k", cfg["top_k"])))
        min_p = float(g("min_p", dflt("min_p", 0.0)))
        rp = float(g("repeat_penalty", dflt("repeat_penalty", 1.0)))
        rlast = int(g("repeat_last_n", dflt("repeat_last_n", 64)))
        pp = float(g("presence_penalty", dflt("presence_penalty", 0.0)))
        max_new = int(req.get("max_tokens") or req.get("max_completion_tokens")
                      or dflt("max_tokens", cfg["max_tokens"]))
        repeat_stop = bool(cfg.get("repeat_stop"))
        stops = req.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        stop_seq = [s for s in stops if s]
        stop_win = max((len(s) for s in stop_seq), default=0)
        stop_from = 0       # text[:stop_from] is known stop-free (the check runs every token unless thinking)
        seed = req.get("seed")
        rng = np.random.RandomState(seed if seed is not None else int(time.time() * 1000) % 2 ** 31)
        kw = req.get("chat_template_kwargs") or {}
        effort = req.get("reasoning_effort") or kw.get("reasoning_effort") or cfg.get("reasoning_effort") or None
        body, gp = chat.render(messages, tools, think, variant=self.variant, reasoning_effort=effort,
                               preserve_thinking=kw.get("preserve_thinking"))
        Tb = self.tok.encode(body)
        T = Tb + self.tok.encode(gp + forced)             # a forced call: the reply starts with the call's opening
        ctx = self.eng.ctx
        if len(T) + 1 >= ctx:
            raise ContextOverflow(len(T), ctx)
        if req.get("_kindi_check"):                       # check_prompt(): the prompt is valid, nothing to run
            return T
        nT = len(T)
        T = _text_match(self, T, self.runner, self.tok)
        Tb = T[:max(0, min(len(T), len(Tb) + len(T) - nT))]       # (only the matched prefix changes its split)
        fast = self.head_mode() == "fast"
        if fast and self.eng.hsl is None:
            fast = False
        self.eng.shortlist = cfg["fast_clusters"] if fast else 0
        max_new = max(1, min(max_new, ctx - len(T) - 1))
        t0 = time.time()
        self.busy.update(active=True, phase="matching cache", prompt_tokens=len(T), cached=0, read=0, generated=0,
                         started=t0)
        self.log("request: %d prompt tokens (max %d new)" % (len(T), max_new))
        try:
            im_end = 248046                                   # <|im_end|> closes the first message
            opening_end = T.index(im_end) + 1 if im_end in T else len(T)
            session = req.get("_kindi_session") or req.get("kindi_session") or req.get("user")
            nxt, cached = self.runner.prepare(T, len(Tb), opening_end, cancel, session=session)
        except Cancelled as e:
            self.busy["active"] = False
            self.log("stopped: %s" % e)
            return
        except BaseException:
            self.busy["active"] = False
            raise
        t1 = time.time()
        self.log("prompt: %d reused, %d read in %.1fs" % (cached, len(T) - cached, t1 - t0))
        self.busy["phase"] = "generating"
        pen = rp != 1.0 and rlast != 0
        try:
            if hasattr(self.eng, "spec_begin"):
                if (pen or pp or grammar is not None or name_grammar is not None
                        or (min_p > 0 and temperature > 0)):  # the speculative paths do not apply these: no drafts
                    self.eng.spec_begin(False)
                else:                                              # speculative decoding (KINDI_SPEC), min-p included
                    self.eng.spec_begin(temperature <= 0, temperature, top_p, top_k, rng, min_p)
        except BaseException:
            self._generation_cleanup()
            raise
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        text, gen, finish = forced, [], "length"
        if forced:
            try:
                yield "text", forced                      # so a stream holds the call back as it does for a written one
            except BaseException:
                # A consumer can close the generator at this yield (a cancelled required-tool
                # request). The decode loop has not started, so its finally cannot clean up.
                self._generation_cleanup()
                raise
        # while thinking, pieces go out as ("reasoning", ...) - the last 8 characters are held back in case they are
        # the start of "</think>"; after it, as ("text", ...)
        st = {"think": think, "sent": 0, "forced": False, "lead": think}

        def route(piece):
            if not st["think"]:
                if st["lead"]:                                # the newlines that follow </think>
                    piece = piece.lstrip("\n")
                    st["lead"] = not piece
                return [("text", piece)] if piece else []
            out = []
            if "</think>" in text:
                end = text.index("</think>")
                if end > st["sent"]:
                    out.append(("reasoning", text[st["sent"]:end]))
                after = text[end + len("</think>"):].lstrip("\n")
                st["think"] = False
                if after:
                    st["lead"] = False
                    out.append(("text", after))
            elif len(text) - 8 > st["sent"]:
                out.append(("reasoning", text[st["sent"]:len(text) - 8]))
                st["sent"] = len(text) - 8
            return out

        # repeat_penalty: over the last repeat_last_n tokens of the prompt and the reply (-1: all of them).
        # Keep the window incrementally: rebuilding `set((T + gen)[-rlast:])` on every token was O(n^2) on a
        # long prompt even though the window itself is fixed-size.
        repeat_window = _RepeatWindow(T, rlast, rp) if pen else None

        def recent():
            return None if repeat_window is None else repeat_window.update(gen)

        seen_mask = None
        seen_count = 0                         # tokens already marked in seen_mask

        def presence():
            """presence_penalty: once for every token already in the prompt or the reply (OpenAI's additive penalty).

            The mask is created once and each new prompt/forced/generated token is marked as it
            appears; rebuilding it from ``T + gen`` on every token made generation O(n^2) in mask
            writes for the publisher profile.
            """
            nonlocal seen_mask, seen_count
            if not pp:
                return None
            if seen_mask is None:
                seen_mask = np.zeros(len(self.eng.vocab), dtype=bool)
            seen_count = _mark_presence_seen(seen_mask, T, gen, seen_count)
            return pp, seen_mask

        try:
            allowed = None
            if name_grammar is not None:
                allowed = name_grammar.vocab_allowed(name_state, self.grammar_texts())
            if grammar is not None:
                allowed = grammar.vocab_allowed(gstate, self.grammar_texts())
                if grammar.done(gstate):
                    allowed = np.concatenate([allowed, np.array(EOS, dtype=np.int64)])
            tok = self.sample(nxt, temperature, top_p, top_k, rng, min_p, recent(), presence(), allowed=allowed)
        except BaseException:
            self._generation_cleanup()
            raise
        # Time to first token: prompt matching + prompt read + the first draw. It is a duration,
        # not a rate; benchmark ratings pair it with decode tokens per second.
        ttft = time.time() - t0
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    self.log("stopped: the client went away after %d tokens" % len(gen))
                    return
                if tok in EOS:
                    finish = "stop"
                    break
                gen.append(tok)
                self.busy["generated"] = len(gen)
                piece = dec.decode(self.tok.decode_bytes(tok))
                text += piece
                if name_grammar is not None:
                    name_state = name_grammar.advance(name_state, piece)
                    if name_state is None:
                        raise RuntimeError(
                            "tool-name grammar rejected token %r it had allowed" % piece)
                    if name_grammar.done(name_state):   # the name and '>' are complete: arguments are free
                        name_grammar = name_state = None
                if grammar is not None:
                    advanced = grammar.advance(gstate, piece)
                    if advanced is None:
                        raise RuntimeError(
                            "constrained grammar rejected token %r it had allowed" % piece)
                    gstate = advanced
                # the stop check scans only the not-yet-checked tail (a match verified earlier cannot
                # reappear), instead of the whole reply every token, which made generation O(n^2).
                hit = None
                if stop_seq and not st["think"]:
                    base = max(0, stop_from - (stop_win - 1))
                    tail = text[base:]
                    for s in stop_seq:
                        i = tail.find(s)
                        if i >= 0:
                            hit, hit_at = s, base + i
                            break
                    if hit is None:
                        stop_from = len(text)
                if hit is not None:
                    text = text[:hit_at]
                    finish = "stop"
                    break
                for item in route(piece):
                    yield item
                if len(gen) >= max_new:
                    break
                loop = repeat_stop and len(gen) % 16 == 0 and _looping(gen)
                if loop and not st["think"]:
                    self.log("stopped a repeating loop after %d tokens" % len(gen))
                    finish = "length"
                    break
                nxt = self.runner.step(tok)
                if loop and st["think"] and not st["forced"]:
                    budget = len(gen)                         # a loop in the thinking: close it now, then answer
                if st["think"] and budget and len(gen) >= budget and not st["forced"]:
                    # thinking budget spent: close the thinking for the model, then let it answer
                    if len(gen) >= max_new:
                        finish = "length"       # the close needs tokens too: never overshoot max_tokens
                        break
                    st["forced"] = True
                    self.log("thinking budget of %d tokens reached; closing the thinking" % budget)
                    for ft in self.tok.encode(THINK_CLOSE):
                        if len(gen) >= max_new:
                            break                    # the loop's own max_new check stops the reply
                        gen.append(ft)
                        piece = dec.decode(self.tok.decode_bytes(ft))
                        text += piece
                        for item in route(piece):
                            yield item
                        nxt = self.runner.step(ft)
                    if len(gen) >= max_new:
                        finish = "length"
                        break
                allowed = None
                if name_grammar is not None:
                    allowed = name_grammar.vocab_allowed(name_state, self.grammar_texts())
                if grammar is not None:
                    allowed = grammar.vocab_allowed(gstate, self.grammar_texts())
                    if grammar.done(gstate):
                        allowed = np.concatenate([allowed, np.array(EOS, dtype=np.int64)])
                tok = self._pick(nxt, temperature, top_p, top_k, rng, min_p, recent(), presence(),
                                 allowed=allowed)
        finally:
            sp = self._generation_cleanup()
        if sp:
            self._record_last_spec(sp)
        if sp and sp["passes"]:
            self.log("speculative: %d tokens in %d passes, %d of %d drafted tokens accepted" % (
                len(gen), sp["passes"], sp["accepted"], sp["drafted"]))
            with (getattr(self, "stats_lock", None) or threading.Lock()):
                self.stats["spec_passes"] += sp["passes"]
                self.stats["spec_drafted"] += sp["drafted"]
                self.stats["spec_accepted"] += sp["accepted"]
        if st["think"] and len(text) > st["sent"]:
            yield "reasoning", text[st["sent"]:]
        t2 = time.time()
        self.log("done: %d tokens in %.1fs (%s)" % (len(gen), t2 - t1, finish))
        with (getattr(self, "stats_lock", None) or threading.Lock()):
            self.stats["gen_seconds"] += t2 - t1
            self.stats["last_tok_s"] = round(len(gen) / (t2 - t1), 2) if t2 > t1 else 0.0
            self.stats["last_ttft_s"] = round(ttft, 3)
            for k, v in (("requests", 1), ("prompt_tokens", len(T)), ("cached_tokens", cached),
                         ("completion_tokens", len(gen))):
                self.stats[k] += v
        reasoning = ""
        if "</think>" in text:
            reasoning, text = text.split("</think>", 1)
            reasoning = reasoning.replace("<think>", "").strip()
            text = text.lstrip("\n")
        elif st["think"]:
            # The reply ended before its close marker (max_tokens or EOS).  It is an unfinished
            # thought, not an answer: an agent must not receive the hidden thought as content.
            reasoning = text.replace(" thinking", "").strip()
            text = ""
        content, calls = chat.parse_tool_calls(text, tools) if tools else (text.strip(), [])
        if calls:
            finish = "tool_calls"
        yield "done", {"content": content, "tool_calls": calls, "reasoning": reasoning, "finish": finish,
                       "usage": {"prompt_tokens": len(T), "completion_tokens": len(gen),
                                 "total_tokens": len(T) + len(gen), "prompt_tokens_details": {"cached_tokens": cached}},
                       "timing": {"prompt_s": round(t1 - t0, 2), "ttft_s": round(ttft, 3),
                                  "prompt_new_tokens": len(T) - cached,
                                  "gen_s": round(t2 - t1, 2),
                                  "gen_tok_s": round(len(gen) / (t2 - t1), 2) if t2 > t1 else 0.0}}

# Every engine call runs on this one thread. CuPy keeps a cuBLAS/hipBLAS handle per thread: on the default executor,
# each new worker thread made a new handle, and on a full card that fails (CUBLAS_STATUS_ALLOC_FAILED) once the K/V and
# the parked conversations hold the memory. One thread makes one handle, at its first use, as one request did before.
# (A handle made before the engine would load the cuBLAS code ahead of the context fit and cost small cards context.)
GPU_THREAD = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="kindi-gpu")


def _on_engine_thread(fn):
    """Run engine mutations on GPU_THREAD, or directly when the caller already owns it.

    A stream's error handler runs on the pump thread, while generation owns the engine thread:
    resetting the engine cache there raced a later call. The server never waits for itself.
    """
    if threading.current_thread().name.startswith("kindi-gpu"):
        return fn()
    return GPU_THREAD.submit(fn).result()

# priority classes (0.6.0): every request names a class with "kindi_priority" (or the header X-Kindi-Priority).
# chat (the default) goes before background (cron jobs, batch work, agents' side work). A background request that
# is reading its prompt stops between two chunks when a chat request arrives; the chat request runs, and the
# background request then goes on from the prompt cache (its tokens read so far stay in the cache, or parked).
PRIO_TURN, PRIO_CHAT, PRIO_BACKGROUND = -1, 0, 1
_PRIO_NAMES = {"chat": PRIO_CHAT, "interactive": PRIO_CHAT, "high": PRIO_CHAT,
               "background": PRIO_BACKGROUND, "cron": PRIO_BACKGROUND, "batch": PRIO_BACKGROUND, "low": PRIO_BACKGROUND}

def priority_of(req, headers=None):
    v = req.get("kindi_priority") or (headers.get("x-kindi-priority") if headers is not None else None) or "chat"
    return _PRIO_NAMES.get(str(v).strip().lower(), PRIO_CHAT)

class Scheduler(object):
    """The engine jobs in priority order on the one engine thread: each task on GPU_THREAD runs the best job waiting
    at that moment (the lowest priority number, then the oldest)."""

    def __init__(self):
        import heapq
        self.heapq, self.heap, self.lk, self.seq = heapq, [], threading.Lock(), 0

    def submit(self, fn, prio=PRIO_CHAT):
        f = concurrent.futures.Future()
        with self.lk:
            self.heapq.heappush(self.heap, (prio, self.seq, fn, f))
            self.seq += 1
        GPU_THREAD.submit(self._run_one)
        return f

    def _pop(self, max_prio=None):
        with self.lk:
            if not self.heap or (max_prio is not None and self.heap[0][0] > max_prio):
                return None
            return self.heapq.heappop(self.heap)

    def _run(self, job):
        _, _, fn, f = job
        if not f.set_running_or_notify_cancel():
            return
        try:
            f.set_result(fn())
        except BaseException as e:  # noqa: BLE001 - the waiting request reports it
            f.set_exception(e)

    def _run_one(self):
        job = self._pop()
        if job is not None:
            self._run(job)

    def waiting(self, max_prio=PRIO_CHAT):
        """jobs waiting with this priority or a better one"""
        with self.lk:
            return sum(1 for j in self.heap if j[0] <= max_prio)

    def counts(self):
        with self.lk:
            return {"chat": sum(1 for j in self.heap if j[0] == PRIO_CHAT),
                    "background": sum(1 for j in self.heap if j[0] == PRIO_BACKGROUND)}

    def drain(self, max_prio=PRIO_TURN, timeout=5.0):
        """Run queued jobs at this priority or better, in order, before returning.

        `Kindi.close` clears `runner` after this barrier, so a queued end-of-turn capture cannot
        wake up to a closed engine. A timeout is reported as False; shutdown then continues.
        """
        f = self.submit(lambda: None, max_prio)
        try:
            f.result(timeout)
            return True
        except concurrent.futures.TimeoutError:
            f.cancel()
            return False

    def run_waiting(self, max_prio=PRIO_CHAT):
        """run the waiting jobs of this priority or better now, on this thread (a background request yields)"""
        n = 0
        while True:
            job = self._pop(max_prio)
            if job is None:
                return n
            self._run(job)
            n += 1

SCHED = Scheduler()


class SlotScheduler(object):
    """Priority jobs on a fixed worker pool for decode slots.

    Batcher needs one live thread per writing slot, so slot requests cannot all run on
    GPU_THREAD. Each worker takes the best priority job from the same heap order as SCHED.
    """

    def __init__(self, workers, log=None):
        import heapq
        self.heapq, self.heap, self.lk = heapq, [], threading.Lock()
        self.cv, self.seq, self.closed, self.log = threading.Condition(), 0, False, log
        self.threads = []
        for i in range(max(1, int(workers))):
            t = threading.Thread(target=self._worker, name="kindi-slot-%d" % i, daemon=True)
            t.start()
            self.threads.append(t)

    def submit(self, fn, prio=PRIO_CHAT):
        f = concurrent.futures.Future()
        with self.cv:
            if self.closed:
                raise RuntimeError("slot scheduler is closed")
            self.heapq.heappush(self.heap, (prio, self.seq, fn, f))
            self.seq += 1
            self.cv.notify()
        return f

    @staticmethod
    def _run(fn, f):
        if not f.set_running_or_notify_cancel():
            return
        try:
            f.set_result(fn())
        except BaseException as e:  # noqa: BLE001 - the waiting request reports it
            f.set_exception(e)

    def _worker(self):
        while True:
            with self.cv:
                while not self.heap and not self.closed:
                    self.cv.wait()
                if not self.heap and self.closed:
                    return
                _, _, fn, f = self.heapq.heappop(self.heap)
            self._run(fn, f)

    def counts(self):
        with self.cv:
            return {"chat": sum(1 for j in self.heap if j[0] == PRIO_CHAT),
                    "background": sum(1 for j in self.heap if j[0] == PRIO_BACKGROUND)}

    def __len__(self):
        with self.cv:
            return len(self.heap)

    def close(self, timeout=5.0):
        """Stop the workers and fail jobs that never started (shutdown only)."""
        with self.cv:
            if self.closed:
                return
            self.closed = True
            pending, self.heap = self.heap, []
            self.cv.notify_all()
        for _, _, _, f in pending:
            if f.cancel():
                continue
            try:
                f.set_exception(RuntimeError("slot scheduler is closed"))
            except Exception:  # noqa: BLE001 - already running or finished
                pass
        for t in self.threads:
            if t is not threading.current_thread():
                t.join(max(0.0, float(timeout)))


def _schedule_turn(K, force: bool | None = False):
    """Schedule the end-of-turn save through the tracked path when the backend provides one."""
    schedule = getattr(K, "schedule_turn", None)
    if schedule is not None:
        return schedule(force=bool(force))
    return SCHED.submit(K.after_turn, PRIO_TURN)     # test doubles and older kinds


def _begin_turn(K, cancel=None):
    """Register a response with the backend's close() quiescence counter, if it has one.

    Returns True when registered, False when a closing backend refuses, and None when the backend
    has no counter (tests and older kinds). Only a refusal stops the request.
    """
    begin = getattr(K, "begin_turn", None)
    if begin is None:
        return None
    if cancel is None:
        return bool(begin())
    try:
        return bool(begin(cancel))
    except TypeError:                 # an older/served backend takes no cancel event
        return bool(begin())


def _end_turn(K, cancel=None):
    end = getattr(K, "turn_done", None)
    if end is None:
        return
    if cancel is None:
        end()
        return
    try:
        end(cancel)
    except TypeError:                 # an older/served backend takes no cancel event
        end()


def _wait_turn_saves(K, seconds):
    """Wait up to ``seconds`` for in-flight registrations to drain; True when none remain."""
    cv = getattr(K, "_turn_saves_cv", None)
    if cv is None:
        return True
    deadline = time.time() + seconds
    with cv:
        while K._turn_saves and time.time() < deadline:
            cv.wait(deadline - time.time())
    return not K._turn_saves

class _Yield(object):
    """the cancel event of a background request: also set while it reads its prompt and a chat request waits"""

    def __init__(self, cancel, K):
        self.cancel, self.K, self.fired = cancel, K, False

    def is_set(self):
        if self.cancel.is_set():
            return True
        if self.K.busy.get("phase") in ("matching cache", "reading prompt", "prompt") and SCHED.waiting(PRIO_CHAT):
            self.fired = True
            return True
        return False

    def set(self):
        self.cancel.set()

# the speeds of the last finished request, for /health (Kindi Monitor and Bridge read them)
LAST: dict = {}

def _note_last(info, t0, t_first):
    """the "done" info of a request -> LAST: prompt and write speeds. The engines that report "timing" give their
    own; the others are timed here (from the start of the request to its first piece, then to its end)."""
    now = time.time()
    u = info.get("usage") or {}
    tm = info.get("timing") or {}
    n = int(u.get("completion_tokens") or 0)
    new = int(tm.get("prompt_new_tokens", int(u.get("prompt_tokens") or 0) -
                     int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)))
    if tm:
        ps, gs, wt = float(tm.get("prompt_s") or 0), float(tm.get("gen_s") or 0), float(tm.get("gen_tok_s") or 0)
    else:
        tf = t_first or now
        ps, gs = max(0.0, tf - t0), max(0.0, now - tf)
        wt = (n - 1) / gs if n > 1 and gs > 0 else 0.0
    ttft = float(tm.get("ttft_s") or (max(0.0, (t_first or now) - t0)))
    LAST.clear()
    LAST.update(prompt_tokens=int(u.get("prompt_tokens") or 0), prompt_new=new, tokens=n,
                prompt_s=round(ps, 3), ttft_s=round(ttft, 3), write_s=round(gs, 3),
                prompt_tps=round(new / ps, 1) if ps > 0 and new > 0 else 0.0,
                write_tps=round(wt, 2), finished=round(now, 1))
    # the DeepSeek server's names for the same numbers (Kindi Monitor reads either)
    LAST.update(prefill_s=LAST["prompt_s"], prefill_tok_s=LAST["prompt_tps"], decode_tok_s=LAST["write_tps"])

def run_generate(K, req, cancel, prio):
    """K.generate with the priority classes: a background request that yields to chat requests runs them here, then
    starts again (from the prompt cache). Yields what K.generate yields."""
    while True:
        # (decode slots: requests do not wait for one another, so a background request does not yield)
        c = _Yield(cancel, K) if prio >= PRIO_BACKGROUND and getattr(K, "slot", None) is None else cancel
        done = False
        t0, t_first = time.time(), None
        for item in K.generate(req, c):
            if t_first is None and item[0] in ("text", "reasoning"):
                t_first = time.time()
            if item[0] == "done":
                done = True
                try:
                    _note_last(item[1], t0, t_first)
                    cachestats.note(K, item[1])
                except Exception:  # noqa: BLE001 - telemetry only
                    pass
            yield item
        if done or cancel.is_set() or not getattr(c, "fired", False):
            return
        K.yields = getattr(K, "yields", 0) + 1
        K.log("a background request yields to %d chat request(s) while it reads its prompt" % SCHED.waiting(PRIO_CHAT))
        SCHED.run_waiting(PRIO_CHAT)

def _engine_error_plan(K, e):
    """Log/count an engine error once and return the engine mutation that must run on GPU_THREAD."""
    stats = getattr(K, "stats", None)
    if isinstance(stats, dict):
        with (getattr(K, "stats_lock", None) or threading.Lock()):
            stats["errors"] = stats.get("errors", 0) + 1
    # every engine error reaches the journal (0.9.5: a CUDA out-of-memory went back to the client with no log line)
    import traceback
    oom = "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"
    print("[kindi] engine error%s: %s: %s" % (" (CUDA out of memory)" if oom else "", type(e).__name__, e), flush=True)
    print("".join(traceback.format_exception(type(e), e, e.__traceback__)[-6:]), flush=True)
    r = getattr(K, "runner", None)

    def cleanup():
        """Engine mutations happen on the engine thread, never on a stream pump thread."""
        if r is not None:
            try:
                r.eng.reset(); r.tokens = []; r.ckpt.clear()
            except Exception:  # noqa: BLE001 - reset is best-effort; the engine is being discarded anyway
                pass
        fb = getattr(K, "nanbeige", None)        # the Flash-Next / Qwen backend keeps its prompt state on the card
        if oom and fb is not None and hasattr(fb, "drop_state"):
            try:
                fb.drop_state()
            except Exception:
                pass
        if getattr(K, "cp", None) is None or os.environ.get("KINDI_DEVICE", "gpu").strip().lower() in ("cpu", "intel"):
            return                               # the CPU and Arc engines have no CUDA context to lose
        broken = "IllegalAddress" in str(e) or "illegal memory access" in str(e)
        try:
            K.cp.cuda.runtime.deviceSynchronize()
            K.cp.cuda.runtime.memGetInfo()
        except Exception:  # noqa: BLE001 - the probe itself failing proves the context is broken
            broken = True
        if broken:
            print("[kindi] the GPU context is broken (%s): exiting so that the server restarts" % e, flush=True)
            threading.Timer(1.0, os._exit, (70,)).start()

    return cleanup


def _after_engine_error(K, e):
    """The synchronous (pump-thread) form: run the engine mutation ahead of queued chat jobs, and wait."""
    cleanup = _engine_error_plan(K, e)
    if threading.current_thread().name.startswith("kindi-gpu"):
        cleanup()
        return
    SCHED.submit(cleanup, PRIO_TURN).result()


async def _after_engine_error_async(K, e):
    """The async-handler form: keep the event loop responsive while the engine thread cleans up.

    The cleanup is a PRIO_TURN scheduler job, not a raw GPU_THREAD task: a chat request already queued
    behind the failed one must not touch the engine before its half-updated state is dropped.
    """
    cleanup = _engine_error_plan(K, e)
    if threading.current_thread().name.startswith("kindi-gpu"):
        cleanup()
        return
    await asyncio.wrap_future(SCHED.submit(cleanup, PRIO_TURN))

def _make_engine(cfg, log):
    return Kindi(cfg, log)

def _pump_to_queue(loop, q, items, end, gate, cancel=None, space=None):
    """Pump a blocking iterator into an asyncio queue and release the gate exactly once.

    The END signal is attempted even when the producer fails, and the gate release is in an
    inner finally: a closed event loop can raise from `call_soon_threadsafe`, but it must not
    skip the release that lets the next request into the engine.

    ``space`` is the bounded queue's free-slot semaphore. Acquiring it before scheduling a put
    makes a slow client block this producer after ``RELAY_QUEUE_MAX`` chunks instead of growing
    memory for the whole generation. ``cancel`` wakes a producer that is waiting for space when
    the client disconnects or the server shuts down.
    """
    def put(item):
        if cancel is not None and cancel.is_set():
            return False
        if space is not None:
            while not space.acquire(timeout=0.1):
                if cancel is not None and cancel.is_set():
                    return False
        loop.call_soon_threadsafe(q.put_nowait, item)
        return True

    try:
        for item in items:
            if not put(item):
                break
    finally:
        close = getattr(items, "close", None)      # release a generator's engine/slot before the gate
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - the producer already ended or failed
                pass
        try:
            put(end)
        finally:
            gate.release()


async def _relay_next(q, fut, timeout, space=None) -> tuple[Any, bool]:
    """Wait for the next queued item or a finished worker, whichever happens first.

    A pump can fail before it enqueues END (a closed event loop raises from the END
    signal). Waiting only on the queue then hangs forever; the worker future is the
    other terminal condition. Returns ``(item, terminal)``: ``terminal`` is true when
    the worker finished and no END item is available.
    """
    getter = asyncio.ensure_future(q.get())
    try:
        done, _ = await asyncio.wait({getter, fut}, timeout=timeout,
                                     return_when=asyncio.FIRST_COMPLETED)
    except BaseException:
        getter.cancel()
        try:
            await asyncio.wait([getter])
        except asyncio.CancelledError:
            pass
        raise
    if getter in done:
        item = getter.result()
        if space is not None:
            space.release()
        return item, False
    # The worker ended or the keepalive expired. Cancel the queue waiter, but first give a
    # concurrently completed getter its item: cancelling it after it has a result would drop
    # a streamed chunk. Consuming the task here also leaves no pending Queue.get on a
    # client disconnect.
    getter.cancel()
    item = None
    try:
        item = await getter
    except asyncio.CancelledError:
        pass
    if item is not None:
        if space is not None:
            space.release()
        return item, False
    return None, fut.done()


async def relay_sse(produce, prio, progress_note, cancel, gate, keepalive_s=None, wait_s=30.0, sched=None):
    """Relay an SSE producer running on a scheduler thread to the client.

    Shared by the OpenAI and Anthropic streaming routes: a keepalive comment every ``keepalive_s``
    (``KINDI_KEEPALIVE_S``) while nothing else goes out (waiting in the queue, reading a long prompt),
    and a disconnect cancels the engine at its next token. The optional ``keepalive_s`` is a test
    override, intentionally uncapped; production callers omit it and get the capped module value.

    The engine slot belongs to the worker, not to the waiter. ``gate.release()`` runs in the pump's
    ``finally``, so it happens exactly once and only after ``produce()`` has stopped: releasing it in
    the async ``finally`` below skipped the release when the waiter was cancelled during the
    ``wait_s`` await (a client disconnect mid-pump), and released it while the pump was still using
    the engine when that await timed out. ``wait_s`` is the production 30 s; the tests lower it to
    simulate the timeout instead of waiting.
    """
    loop = asyncio.get_running_loop()
    q = asyncio.Queue()               # the semaphore is the single bound
    space = threading.BoundedSemaphore(RELAY_QUEUE_MAX)
    END = object()
    sched = SCHED if sched is None else sched
    keepalive_s = KEEPALIVE_S if keepalive_s is None else float(keepalive_s)
    started = threading.Event()

    def pump():
        started.set()
        try:
            produced = produce()
        except BaseException:
            gate.release()
            raise
        _pump_to_queue(loop, q, produced, END, gate, cancel=cancel, space=space)
    fut = None
    error = None
    done_sent = False
    try:
        fut = asyncio.wrap_future(sched.submit(pump, prio))
        while True:
            item, terminal = await _relay_next(q, fut, keepalive_s, space)
            if terminal:
                break
            if item is None:
                yield ": kindi progress " + json.dumps(progress_note()) + "\n\n"
                continue
            if item is END:
                break
            if isinstance(item, str) and item.strip() == "data: [DONE]":
                done_sent = True
            yield item
    finally:
        cancel.set()
        if fut is None:
            gate.release()             # sched.submit failed: the pump never ran, so it cannot release
        else:
            await asyncio.wait([fut], timeout=wait_s)
            if fut.done() and not fut.cancelled():
                error = fut.exception()
            if fut.done() and not started.is_set():
                gate.release()          # the queued pump was cancelled before it ran
    if error is not None:
        # The response already started; keep the failure observable instead of dropping it on an
        # unretrieved future. The producer normally reports its own error event, so this is the
        # fallback for a relay/worker failure before or after that point. A [DONE] marker is
        # terminal for SSE clients: never append a second event after it.
        print("[kindi] stream worker failed: %r" % error, flush=True)
        if not done_sent:
            yield "data: " + json.dumps({"error": {"message": "internal server error",
                                                    "type": "server_error"}}) + "\n\n"

def create_app(cfg, log=print):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse

    host = cfg.get("host", "127.0.0.1")
    allow_no_auth = os.environ.get("KINDI_ALLOW_NO_AUTH") == "1"
    refusal = bind_refusal(host, cfg.get("api_key"), allow_no_auth)
    if refusal:
        raise SystemExit(refusal)
    if not cfg.get("api_key") and not is_loopback(host):
        log("warning: serving on %s without api_key because KINDI_ALLOW_NO_AUTH=1; every session and "
            "completion route is open" % host)
    if not is_loopback(host) and not int(cfg.get("session_max") or 0) and not int(cfg.get("session_disk_mb") or 0):
        log("warning: session_max and session_disk_mb are unlimited; a client can fill the state disk "
            "(set both in kindi.conf for a shared server)")
    log("[kindi] building engine for %s ..." % cfg.get("model_name", "model"))
    try:
        K = GPU_THREAD.submit(_make_engine, cfg, log).result()
    except Exception:  # noqa: BLE001 - logged and re-raised; startup must fail, not serve
        log("[kindi] engine construction failed")
        raise
    log("[kindi] engine ready for %s" % cfg.get("model_name", "model"))
    # Prompt validation happens before admission (`Gate.pre_reject` holds no slot), so a burst of
    # requests could put an unbounded number of full prompts on the default executor. Keep the
    # fast 400/413 path, but bound the expensive counts to the queue budget's size.
    preflight = threading.BoundedSemaphore(2)
    slots_on = bool(getattr(K, "slot_views", None))

    def _view_of(error):
        return getattr(error, "_kindi_view", K)

    def _tag_error(error, **tags):
        try:
            vars(error).update(tags)
            return True
        except Exception:  # noqa: BLE001 - built-in errors may reject attributes
            return False

    def _run_on_slot(fn):
        """Run fn(view) on a slot worker with one checked-out slot view.

        A generic failure keeps the view checked out until _engine_error_async runs the
        cleanup, so no waiting request can take the half-updated slot first. Client errors
        (ValueError/OverflowError) have no engine cleanup and return the view immediately.
        """
        try:
            V = K.acquire_slot()
        except RuntimeError as e:
            _tag_error(e, _kindi_no_cleanup=True)
            raise
        held = False
        try:
            return fn(V)
        except BaseException as e:  # noqa: BLE001 - the route reports it and cleans the right view
            held = isinstance(e, Exception) and not isinstance(e, (ValueError, OverflowError))
            tags = {"_kindi_view": V}
            if held:
                tags["_kindi_slot_held"] = True
            if not _tag_error(e, **tags):
                held = False
            raise
        finally:
            if not held:
                K.release_slot(V)

    async def _engine_error_async(e):
        """Run an engine-error cleanup on the failed slot view, then release the held slot."""
        if getattr(e, "_kindi_no_cleanup", False):
            return
        V = _view_of(e)
        try:
            await _after_engine_error_async(V, e)
        finally:
            if slots_on and getattr(e, "_kindi_slot_held", False):
                K.release_slot(V)

    def _submit(fn, prio):
        """Run fn(view) on the slot pool, or fn(K) on the single engine thread."""
        if not slots_on:
            return SCHED.submit(lambda: fn(K), prio)
        sched = getattr(K, "slot_sched", None)
        if sched is None:
            raise RuntimeError("slot scheduler is closed")
        return sched.submit(lambda: _run_on_slot(fn), prio)

    async def preflight_async(req):
        """Count a prompt in the bounded worker set, or reject before an unbounded executor queue forms."""
        return await _bounded_async(preflight, K.check_prompt, req)

    if getattr(K, "variant", None) == "bonsai27":
        log("[kindi] reasoning_effort: low (unsupported by the 2.5 card) and high both render the xhigh "
            "instruction; this line is the only notice, the response does not echo it (DEC-0013)")
    log("[kindi] " + runtime_view.render(runtime_view.describe(cfg, getattr(K, "eng", None), K)))
    requested_spec = os.environ.get("KINDI_SPEC", "0") or "0"
    if (requested_spec not in ("", "0", "off")
            and getattr(K, "nanbeige", None) is None
            and not getattr(K, "native", False)
            and not hasattr(getattr(K, "eng", None), "spec_begin")):
        log("warning: speculation off: %s" % _tensor_core_spec_reason(requested_spec))
    model_id = cfg["model_name"]
    image_error = _image_error(cfg.get("pack"))
    app = FastAPI(title="Kindi", version=__version__)
    app.state.kindi = K                # so the serve() teardown can close the cold reader
    # A burst must not buffer an unbounded number of 16 MiB bodies before `Gate` sees it. This is a short,
    # body-read-only slot (not the generation queue): a rejected body gets the same 429 + Retry-After.
    body_slots = threading.BoundedSemaphore(max(2, min(4, int(cfg.get("queue_max", 8)) + 1)))
    app.state.body_slots = body_slots       # observability and a real admission test; not a public API

    async def _read_body(request):
        if not body_slots.acquire(blocking=False):
            raise QueueFull("the server is busy: too many request bodies are being read")
        try:
            return await _read_json_body(request)
        finally:
            body_slots.release()

    @app.exception_handler(QueueFull)
    async def _queue_full(request, exc):
        return _busy(exc)

    @app.exception_handler(Exception)
    async def _unhandled(request, exc):
        meta = getattr(request.state, "kindi_meta", None) or _CURRENT.get()
        _log_internal(exc, meta, "%s %s" % (request.method, request.url.path))
        _access(meta, 500, error=repr(exc))
        status, body, headers = api_errors.response(
            api_errors.OpenAIError("internal server error", status=500,
                                   error_type="server_error", code="server_error"))
        headers = dict(headers or {})
        if meta and meta.get("id"):
            headers.setdefault("X-Request-ID", meta["id"])
        return JSONResponse(body, status_code=status, headers=headers)

    @app.exception_handler(404)
    async def _not_found(request, exc):
        status, body, headers = api_errors.response(
            api_errors.OpenAIError("not found", status=404,
                                   error_type="not_found", code="not_found"))
        return JSONResponse(body, status_code=status, headers=headers)

    @app.exception_handler(405)
    async def _method_not_allowed(request, exc):
        status, body, headers = api_errors.response(
            api_errors.OpenAIError("method not allowed", status=405,
                                   error_type="method_not_allowed", code="method_not_allowed"))
        return JSONResponse(body, status_code=status, headers=headers)

    @app.exception_handler(422)
    async def _validation_failed(request, exc):
        detail = getattr(exc, "detail", None)
        param = None
        if isinstance(detail, list) and detail:
            loc = detail[0].get("loc") if isinstance(detail[0], dict) else None
            if isinstance(loc, list) and loc:
                param = str(loc[-1])
        status, body, headers = api_errors.response(
            api_errors.OpenAIError("request validation failed", status=422,
                                   error_type="invalid_request_error", code="invalid_request_error",
                                   param=param))
        return JSONResponse(body, status_code=status, headers=headers)

    max_body_mb = cfg.get("max_body_mb")
    app.state.max_body_bytes = (MAX_BODY_BYTES if max_body_mb is None
                                else _env_int("max_body_mb", max_body_mb, 1) * 1024 * 1024)
    if slots_on:
        gate = Gate(cfg.get("queue_max", MAX_QUEUE), active=len(K.slot_views or []))
    else:
        gate = Gate(cfg.get("queue_max", MAX_QUEUE))
    K.gate = gate
    limiter = RateLimiter(cfg.get("rate_limit_per_min", 0))
    access_log = bool(cfg.get("log_json"))

    def _access(meta, status=200, info=None, error=None):
        """One JSON line per inference request when log_json is on. Headers and the key are never logged."""
        if not access_log or not meta or not meta.get("id") or meta.get("logged"):
            return
        meta["logged"] = True
        line = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "level": "info" if status < 400 else "warning", "msg": "request",
                "request_id": meta["id"], "method": meta["method"], "path": meta["path"],
                "status": status,
                "duration_ms": round((time.time() - meta["t0"]) * 1000, 1),
                "queue_wait_ms": round(meta["wait"] * 1000, 1),
                "stream": bool(meta["stream"]), "model": model_id}
        if error:
            line["error"] = str(error)[:200]
        if info:
            usage, timing = info.get("usage") or {}, info.get("timing") or {}
            line.update(prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"),
                        cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                        gen_tok_s=timing.get("gen_tok_s"), ttft_s=timing.get("ttft_s"),
                        finish=info.get("finish"))
        log(json.dumps(line, ensure_ascii=False))

    def _logged(gen, meta, stream):
        """Relay the engine generator unchanged and write its access line when it finishes or fails."""
        meta["stream"] = stream
        info, status, error = None, 200, None
        try:
            for kind, val in gen:
                if kind == "done":
                    info = val
                yield kind, val
        except OverflowError as e:
            status, error = 400, str(e)
            raise
        except ValueError as e:
            status, error = 400, str(e)
            raise
        except Exception as e:  # noqa: BLE001 - the endpoint turns this into its own error response
            status, error = 500, str(e)
            raise
        finally:
            _access(meta, status, info, error)

    class _RequestMetaMiddleware(object):
        """Set request metadata and response headers as plain ASGI middleware.

        BaseHTTPMiddleware wraps receive in an anyio task group; on Starlette 1.10 a
        non-stream request.is_disconnected() behind it always returns False, so cancelled
        clients kept generating. Passing receive straight through keeps disconnect checks working.
        """

        def __init__(self, asgi_app):
            self.app = asgi_app

        async def __call__(self, scope, receive, send):
            if scope.get("type") != "http":
                await self.app(scope, receive, send)
                return
            raw_headers = dict(scope.get("headers") or [])
            rid = raw_headers.get(b"x-request-id", b"").decode("latin-1")
            if not (8 <= len(rid) <= 64 and all(c.isalnum() or c in "-._" for c in rid)):
                rid = "req-" + uuid.uuid4().hex[:16]
            meta = {"id": rid, "method": scope.get("method", ""), "path": scope.get("path", ""),
                    "t0": time.time(), "wait": 0.0, "stream": False, "logged": False}
            token = _CURRENT.set(meta)
            scope.setdefault("state", {})["kindi_meta"] = meta

            async def send_with_headers(message):
                if message["type"] == "http.response.start":
                    from starlette.datastructures import MutableHeaders
                    headers = MutableHeaders(scope=message)
                    headers["X-Request-ID"] = rid
                    # Every surface is JSON or text; these do not change the body or the streaming path.
                    if "X-Content-Type-Options" not in headers:
                        headers["X-Content-Type-Options"] = "nosniff"
                    if "X-Frame-Options" not in headers:
                        headers["X-Frame-Options"] = "DENY"
                    if "Referrer-Policy" not in headers:
                        headers["Referrer-Policy"] = "no-referrer"
                    content_type = headers.get("content-type", "")
                    if ("Content-Security-Policy" not in headers
                            and not content_type.startswith("text/html")):      # keep /docs usable
                        headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
                await send(message)

            try:
                await self.app(scope, receive, send_with_headers)
            finally:
                _CURRENT.reset(token)

    app.add_middleware(_RequestMetaMiddleware)

    def _err(code, msg, typ="invalid_request_error", headers=None, param=None, error_code=None):
        _access(_CURRENT.get(), code, error=msg)
        status, body, resp_headers = api_errors.response(
            api_errors.OpenAIError(msg, status=code, error_type=typ,
                                   code=error_code if error_code is not None else typ,
                                   param=param),
            status=code, headers=headers)
        return JSONResponse(body, status_code=status, headers=resp_headers)

    def _busy(e):
        return _err(429, str(e), "server_busy", {"Retry-After": "1"})

    def _bad(e):
        """a ValueError of a request as HTTP 400; an oai.RequestError also names the field (#38)"""
        p = getattr(e, "param", None)
        if p:
            code = "unsupported_" + p if p in ("tool_choice", "response_format") else None
            return JSONResponse(api_errors.error_body(str(e), code=code, param=p), status_code=400)
        return _err(400, str(e))

    def _log_internal(e, meta=None, where=""):
        """Log an unexpected engine/route failure with its request context; clients get a generic body.

        Streaming generators run on the scheduler thread, where _CURRENT is empty, so they pass the
        request's meta explicitly instead of relying on the context variable.
        """
        meta = meta if meta is not None else _CURRENT.get() or {}
        where = (" " + where) if where else ""
        log("[kindi] request %s%s failed: %r" % (meta.get("id"), where, e))
        traceback.print_exception(type(e), e, e.__traceback__)

    def _internal_message(e):
        """EngineFault is a deliberate, path-free diagnostic (NaN logits); everything else is opaque."""
        return str(e) if isinstance(e, EngineFault) else "internal server error"

    def _auth(request):
        return bearer_matches(request.headers.get("authorization", ""), cfg["api_key"])

    def _relay(produce, prio, progress_note, cancel):
        return relay_sse(produce, prio, progress_note, cancel, gate,
                         sched=K.slot_sched if slots_on else None)

    def _rate_limited(request):
        """A 429 response when this source address exhausted its generation budget, else None."""
        wait = limiter.retry_after(request.client.host if request.client else "-")
        if wait:
            return _err(429, "rate limit exceeded: retry in %d s (KINDI_RATE_LIMIT_PER_MIN=%d)"
                        % (wait, limiter.per_minute), "rate_limit_exceeded", {"Retry-After": str(wait)})
        return None

    OLLAMA_OPTIONS = (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"),
                      ("repeat_penalty", "repeat_penalty"), ("repeat_last_n", "repeat_last_n"),
                      ("presence_penalty", "presence_penalty"),
                      ("seed", "seed"), ("num_predict", "max_tokens"), ("stop", "stop"))

    def _ollama_req(body, prompt_mode, image_error):
        """Map an Ollama request to the internal one; validate it before it reaches the engine or the cache."""
        if not isinstance(body, dict):
            raise RequestError("the body must be a JSON object")
        stream = body.get("stream", True)
        if not isinstance(stream, bool):
            raise RequestError("stream must be true or false")
        opts = body.get("options") or {}
        if not isinstance(opts, dict):
            raise RequestError("options must be an object")
        if body.get("images"):
            raise RequestError(image_error)
        if prompt_mode:
            prompt = body.get("prompt")
            if not isinstance(prompt, str) or not prompt:
                raise RequestError("prompt must be a non-empty string")
            messages = []
            if body.get("system") is not None:
                if not isinstance(body["system"], str):
                    raise RequestError("system must be a string")
                messages.append({"role": "system", "content": body["system"]})
            messages.append({"role": "user", "content": prompt})
        else:
            messages = body.get("messages")
        req = {"messages": messages}
        for src, dst in OLLAMA_OPTIONS:
            if opts.get(src) is not None:
                req[dst] = opts[src]
        if req.get("max_tokens") in (-1, 0):
            req.pop("max_tokens")                # Ollama's -1 means "until the context is full"
        if body.get("tools") is not None:
            req["tools"] = body["tools"]
        _validate_request(req, image_error, getattr(K, "variant", None))
        return req, stream

    def _ollama_line(info, created, prompt_mode, final=False):
        """The final Ollama object of a request (done=true), from the internal done info."""
        t, u = info["timing"], info["usage"]
        line = {"model": model_id, "created_at": created, "done": True,
                "done_reason": info["finish"], "load_duration": 0,
                "prompt_eval_count": u["prompt_tokens"], "prompt_eval_duration": int(t["prompt_s"] * 1e9),
                "eval_count": u["completion_tokens"], "eval_duration": int(t["gen_s"] * 1e9),
                "total_duration": int((t["prompt_s"] + t["gen_s"]) * 1e9)}
        if prompt_mode:
            line["response"] = "" if final else info["content"]
        else:
            msg = {"role": "assistant", "content": "" if final else info["content"]}
            if info.get("reasoning"):
                msg["thinking"] = info["reasoning"]
            if info.get("tool_calls"):
                msg["tool_calls"] = info["tool_calls"]
            line["message"] = msg
        return line

    async def _relay_ndjson(gen, cancel, gate, prio, meta, sched=None):
        """Run a blocking generator on the priority scheduler and relay its lines.

        The pump owns the gate slot: it releases it exactly once after `gen` stops, and the relay
        releases it only when submission failed and the pump never ran. A worker exception is
        retrieved after END instead of being left on an unobserved future: the response already
        has its 200, so it becomes an error line in the NDJSON stream.
        """
        loop = asyncio.get_event_loop()
        q = asyncio.Queue()               # the semaphore is the single bound
        space = threading.BoundedSemaphore(RELAY_QUEUE_MAX)
        END = object()
        sched = SCHED if sched is None else sched
        started = threading.Event()

        def pump():
            started.set()
            _pump_to_queue(loop, q, gen, END, gate, cancel=cancel, space=space)

        fut = None
        error = None
        try:
            fut = asyncio.wrap_future(sched.submit(pump, prio))
            while True:
                item, terminal = await _relay_next(q, fut, None, space)
                if terminal or item is END:
                    break
                yield item
        finally:
            cancel.set()
            if fut is None:
                gate.release()             # submission failed: the pump never ran
            else:
                await asyncio.wait([fut], timeout=30)
                if fut.done() and not fut.cancelled():
                    error = fut.exception()
                if fut.done() and not started.is_set():
                    gate.release()         # the queued pump was cancelled before it ran
        if error is not None:
            _log_internal(error, meta)
            yield json.dumps({"error": _internal_message(error)}, ensure_ascii=False) + "\n"

    async def _ollama(request, prompt_mode):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        limited = _rate_limited(request)
        if limited is not None:
            return limited
        busy = gate.pre_reject()
        if busy is not None:
            return _busy(QueueFull(busy))
        try:
            body = await _read_body(request)
        except RequestTooLarge as e:
            return _err(413, str(e), "request_too_large")
        except RequestError as e:
            return _err(400, str(e), param=getattr(e, "param", None))
        try:
            req, stream = _ollama_req(body, prompt_mode, image_error)
        except RequestError as e:
            return _err(400, str(e), param=getattr(e, "param", None))
        try:
            gate.enter()
        except QueueFull as e:
            return _busy(e)
        created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        cancel = threading.Event()
        meta = _CURRENT.get() or {}
        meta["stream"] = bool(stream)
        prio = priority_of(req, request.headers)
        if stream:
            tracked = _begin_turn(K, cancel)
            if tracked is False and getattr(K, "_closing", False):
                gate.release()
                return _err(503, "server is shutting down", "server_error")

            def events():
                V = None
                try:
                    V = K.acquire_slot() if slots_on else K
                    t_wait = time.time()
                    with V.lock:
                        meta["wait"] = time.time() - t_wait
                        for kind, val in _logged(V.generate(req, cancel), meta, True):
                            if kind == "text":
                                line = {"model": model_id, "created_at": created, "done": False}
                                if prompt_mode:
                                    line["response"] = val
                                else:
                                    line["message"] = {"role": "assistant", "content": val}
                                yield json.dumps(line, ensure_ascii=False) + "\n"
                            elif kind == "reasoning" and not prompt_mode:
                                yield json.dumps({"model": model_id, "created_at": created, "done": False,
                                                  "message": {"role": "assistant", "content": "",
                                                              "thinking": val}}, ensure_ascii=False) + "\n"
                            else:
                                yield json.dumps(_ollama_line(val, created, prompt_mode, final=True),
                                                 ensure_ascii=False) + "\n"
                        if not cancel.is_set():
                            try:
                                V.after_turn(locked=True)     # the Ollama paths used to skip the end-of-turn save
                            except Exception as e:  # noqa: BLE001 - a failed save must not turn the answer into an error
                                _log_internal(e, meta)
                except (OverflowError, ValueError) as e:
                    yield json.dumps({"error": str(e)}, ensure_ascii=False) + "\n"
                except Exception as e:  # noqa: BLE001 - report it on the stream, as the SSE path does
                    _log_internal(e, meta)
                    yield json.dumps({"error": _internal_message(e)}, ensure_ascii=False) + "\n"
                    if V is not None:
                        _after_engine_error(V, e)
                finally:
                    if slots_on and V is not None:
                        K.release_slot(V)
            return StreamingResponse(_relay_ndjson(events(), cancel, gate, prio, meta,
                                                   sched=K.slot_sched if slots_on else None),
                                     media_type="application/x-ndjson",
                                     background=BackgroundTask(_end_turn, K, cancel) if tracked else None)

        tracked = _begin_turn(K, cancel)
        if tracked is False and getattr(K, "_closing", False):
            gate.release()
            return _err(503, "server is shutting down", "server_error")

        def run(V):
            t_wait = time.time()
            with V.lock:
                meta["wait"] = time.time() - t_wait
                info = None
                for kind, val in _logged(V.generate(req, cancel), meta, False):
                    if kind == "done":
                        info = val
                if slots_on and info is not None and not cancel.is_set():
                    try:
                        V.after_turn(locked=True)
                    except Exception as e:  # noqa: BLE001 - a failed save must not fail the answer
                        _log_internal(e, meta)
                return info
        try:
            fut = asyncio.wrap_future(_submit(run, prio))
            while not fut.done():
                done, _ = await asyncio.wait([fut], timeout=1.0)
                if not done and await request.is_disconnected():
                    cancel.set()
            info = fut.result()
            if info is None:
                return _err(499, "request cancelled", "cancelled")
            if not slots_on and not cancel.is_set():  # a client that went away does not get its turn saved
                _schedule_turn(K, force=tracked)      # after this answer, before the next request, as OpenAI does
            return _ollama_line(info, created, prompt_mode)
        except OverflowError as e:
            return _err(400, str(e), "context_length_exceeded")
        except ValueError as e:
            return _err(400, str(e))
        except Exception as e:  # noqa: BLE001 - an engine failure, not a bad request
            _log_internal(e, meta)
            await _engine_error_async(e)
            return _err(500, _internal_message(e), "server_error")
        finally:
            if tracked:
                _end_turn(K, cancel)
            gate.release()

    on_gpu = K.cp is not None and os.environ.get("KINDI_DEVICE", "gpu") != "cpu"
    card = {}
    if on_gpu:   # the card this server runs on, so a monitor can match it with NVML (CUDA_VISIBLE_DEVICES renumbers)
        assert K.cp is not None
        try:
            dev = K.cp.cuda.Device()
            card["gpu_pci"] = str(dev.pci_bus_id).lower()
            u = bytes(K.cp.cuda.runtime.getDeviceProperties(dev.id).get("uuid", b"") or b"")[:16]
            if len(u) == 16:
                h = u.hex()
                card["gpu_uuid"] = "GPU-%s-%s-%s-%s-%s" % (h[:8], h[8:12], h[12:16], h[16:20], h[20:])
        except Exception:  # noqa: BLE001 - telemetry only
            pass

    def _activity(b):
        """The /health view of the active request, or None when the engine is idle.

        Do not name this `_busy`: the 429 helper above has that name, and a second
        definition in create_app silently replaced it (all QueueFull rejections then
        raised TypeError and became 500s).
        """
        if not b["active"]:
            return None
        return {"phase": b["phase"], "elapsed_s": round(time.time() - b["started"]),
                "prompt_tokens": b["prompt_tokens"], "reused": b["cached"],
                "prompt_read": "%d/%d" % (b["read"], b["prompt_tokens"] - b["cached"]), "generated": b["generated"]}

    mem = [0.0, 0, 0]   # (time, free, total): memGetInfo at most once a second, however often /health is asked

    @app.get("/health")
    def health(request: Request):
        # A probe needs only liveness, version, model and context. The detailed view (GPU memory, queue, token
        # counters and live progress) is available without a key only on a loopback bind, but is protected when
        # api_key is set: /health is often exposed so a container or LAN monitor can poll it, and that probe must
        # not become an unauthenticated inventory/usage endpoint for a network bind.
        body = {"ok": True, "kindi": __version__, "commit": COMMIT, "model": model_id, "ctx": K.eng.ctx}
        if not health_is_detailed(cfg.get("host", "127.0.0.1"), cfg["api_key"],
                                  request.headers.get("Authorization", "")):
            return body
        free = total = 0
        if on_gpu:
            now = time.time()
            if now - mem[0] >= 1.0:
                try:
                    mem[1], mem[2] = K.cp.cuda.runtime.memGetInfo()
                except Exception:  # noqa: BLE001 - telemetry; an Arc/no-driver host has no CUDA
                    mem[1] = mem[2] = 0
                mem[0] = now
            free, total = mem[1], mem[2]
        views = getattr(K, "slot_views", None) or [K]
        each = [_activity(v.busy) for v in views]
        busy = next((e for e in each if e), None)
        bv = next((v.busy for v in views if v.busy.get("active")), None)
        # live progress with the DeepSeek server's names: the prompt's tokens, those read so far, those reused
        state = ({"phase": bv["phase"], "prompt": bv["prompt_tokens"], "computed": bv["read"], "cached": bv["cached"],
                  "generated": bv["generated"], "elapsed_s": round(time.time() - bv["started"], 1)}
                 if bv else {"phase": "idle"})
        rt = runtime_view.describe(cfg, K.eng, K)
        queue_sched = (getattr(K, "slot_sched", None) if slots_on else None) or SCHED
        out = dict({"ok": True, "kindi": __version__, "commit": COMMIT, "model": model_id, "ctx": K.eng.ctx,
                    "lora": getattr(K.eng, "lora_hash", None) or (K.adapters() if hasattr(K, "adapters") else None),
                    "state": state,
                    "head": K.head_active(), "uptime_s": round(time.time() - K.t0), "busy": busy, "stats": K.stats,
                    "drafting": K.drafting(),
                    "queue": {"waiting": gate.waiting, "max": gate.max_queue, "rejected": gate.rejected,
                              "scheduler": dict(queue_sched.counts(), yields=getattr(K, "yields", 0))},
                    "slots": {"n": len(views), "busy": sum(1 for e in each if e),
                              "each": [e or {"phase": "idle"} for e in each]},
                    "last": dict(LAST) or None, "prompt_cache": cachestats.health(),
                    "saved_turns": bool(getattr(K, "supports_saved_turns", False)),
                    "saved_turns_unsupported": int(getattr(K, "turn_saves_unsupported", 0)),
                    "runtime": rt, "projector": _projector_health(getattr(K, "pack", None), cfg),
                    "rate_limit_per_min": limiter.per_minute, "rate_limited": limiter.rejected,
                    "gpu_free_mib": round(free / 1048576.0), "gpu_total_mib": round(total / 1048576.0),
                    "device": "gpu" if on_gpu else "cpu"}, **card, **{k: v for k, v in _extra().items()
                                                                       if k not in card})
        out.update(identity.fields())   # one id per server process: a monitor groups its addresses by it
        if out.get("device") == "gpu":   # the card's name, use, memory, temperature and power (absent when unknown)
            out.update({k: v for k, v in gputel.for_card(out.get("gpu_pci"), out.get("gpu_uuid")).items() if k not in out})
        return out

    def _extra():
        """a backend's own /health fields (Flash-Next: its card fields, PyTorch not CuPy, and the expert numbers)"""
        f = getattr(getattr(K, "nanbeige", None), "health_extra", None)
        if f is None:
            return {}
        try:
            return dict(f())
        except Exception:  # noqa: BLE001 - telemetry only
            return {}

    def _overflow(e):
        return JSONResponse(api_errors.error_body(str(e), code="context_length_exceeded",
                                                  param="messages"),
                            status_code=400)

    @app.get("/v1/models")
    def models(request: Request):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        ctx = K.eng.ctx
        # the real window under every name that agent harnesses read (vLLM, llama.cpp, LM Studio, OpenRouter style)
        ad = getattr(K, "adapters", lambda: None)()   # test doubles and older backends have no adapters
        ids = [model_id] + (["%s+%s" % (model_id, n) for n in ad["loaded"]] + ["%s+base" % model_id] if ad else [])
        # the real window under every name that agent harnesses read (vLLM, llama.cpp, LM Studio, OpenRouter style);
        # with LoRA adapters, one alias per adapter (<model>+<adapter>, and <model>+base for none)
        return {"object": "list", "data": [{"id": i, "object": "model", "created": int(K.t0),
                                            "owned_by": "kindi", "context_length": ctx, "max_model_len": ctx,
                                            "max_context_length": ctx,
                                            "meta": {"n_ctx": ctx,
                                                     "saved_turns": bool(getattr(K, "supports_saved_turns", False))}}
                                    for i in ids]}

    async def _tokenize(request: Request):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        limited = _rate_limited(request)
        if limited is not None:
            return limited
        try:
            req = await _read_body(request)      # the same 16 MiB cap as the chat routes
        except RequestTooLarge as e:
            return _err(413, str(e), "request_too_large")
        except RequestError as e:
            return _err(400, str(e), param=getattr(e, "param", None))
        if not isinstance(req, dict):
            return _err(400, "send a JSON object")
        if req.get("messages") is not None:
            try:
                _validate_messages_and_tools(req, image_error)
            except RequestError as e:
                return _err(400, str(e), param=getattr(e, "param", None))
        ctx = K.eng.ctx
        return_tokens = req.get("return_tokens", True)
        if not isinstance(return_tokens, bool) and return_tokens not in (0, 1):
            return _err(400, "return_tokens must be a boolean", "invalid_request_error", param="return_tokens")
        try:
            if req.get("messages") is not None:   # a chat request: the whole prompt, as the chat endpoint builds it
                ids = await preflight_async(dict(req, stream=False))
            else:
                text = req.get("content", req.get("prompt"))
                if not isinstance(text, str):
                    return _err(400, "send content (text) or messages")
                if len(text) > MAX_TOKENIZE_CHARS:
                    return _err(400, CONTENT_TOO_LARGE, param="content")
                special = req.get("add_special_tokens", True)
                if not isinstance(special, bool) and special not in (0, 1):
                    return _err(400, "add_special_tokens must be a boolean", "invalid_request_error",
                                param="add_special_tokens")
                ids = await _bounded_async(preflight, lambda _req: K.encode_text(text, bool(special)), {})
        except QueueFull as e:
            return _err(429, str(e), "server_busy", {"Retry-After": "1"})
        except ContextOverflow as e:              # counting still works: report the count and that it does not fit
            return {"count": e.n, "max_model_len": ctx, "fits": False, "tokens": []}
        except ValueError as e:
            return _err(400, str(e))
        out = {"count": len(ids), "max_model_len": ctx, "fits": len(ids) + 1 < ctx}
        if bool(return_tokens):
            out["tokens"] = ids
        return out

    async def _detokenize(request: Request):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        limited = _rate_limited(request)
        if limited is not None:
            return limited
        try:
            req = await _read_body(request)      # the same 16 MiB cap as the chat routes
        except RequestTooLarge as e:
            return _err(413, str(e), "request_too_large")
        except RequestError as e:
            return _err(400, str(e), param=getattr(e, "param", None))
        if not isinstance(req, dict):
            return _err(400, "the body must be a JSON object")
        try:
            ids = token_ids(req.get("tokens"))
        except ValueError as e:
            return _err(400, str(e), param="tokens")
        vocab = getattr(getattr(K, "eng", None), "vocab", None)
        if vocab is None:
            vocab = getattr(getattr(K, "tok", None), "vocab", None)
        if vocab is not None:
            try:
                n = len(vocab)
            except TypeError:
                n = 0
            if n and any(i < 0 or i >= n for i in ids):
                return _err(400, "token id outside the vocabulary", param="tokens")
        try:
            text = await _bounded_async(preflight, lambda _req: K.decode_ids(ids), {})
        except (IndexError, KeyError, OverflowError, TypeError, ValueError):
            return _err(400, "send decodable token ids", param="tokens")
        return {"prompt": text, "content": text}

    app.add_api_route("/tokenize", _tokenize, methods=["POST"])
    app.add_api_route("/v1/tokenize", _tokenize, methods=["POST"])
    app.add_api_route("/detokenize", _detokenize, methods=["POST"])
    app.add_api_route("/v1/detokenize", _detokenize, methods=["POST"])


    @app.get("/metrics")
    def metrics(request: Request):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        s = K.stats
        # `/health` already resolves the mode the next request will take; reuse that answer here
        # instead of reading KINDI_SPEC back as if it were the mode that drafted (REQ-0024 A2).
        effective_mode = (K.drafting() or {}).get("method")

        def g(k):
            return s.get(k, 0)

        def label(v):
            return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

        lines = []

        def metric(name, typ, help_text, *samples):
            lines.extend(("# HELP %s %s" % (name, help_text), "# TYPE %s %s" % (name, typ)))
            lines.extend(samples)

        metric("kindi_up", "gauge", "1 while the server is up", "kindi_up 1")
        metric("kindi_uptime_seconds", "gauge", "seconds since the engine started",
               "kindi_uptime_seconds %.3f" % (time.time() - K.t0))
        metric("kindi_model_info", "gauge", "the served model",
               'kindi_model_info{model="%s",ctx="%d",head="%s"} 1'
               % (label(model_id), K.eng.ctx, label(K.head_active())))
        metric("kindi_queue_depth", "gauge", "requests admitted and waiting for the engine",
               "kindi_queue_depth %d" % gate.waiting)
        metric("kindi_queue_max", "gauge", "KINDI_QUEUE_MAX: requests that may wait behind the active one",
               "kindi_queue_max %d" % gate.max_queue)
        metric("kindi_requests_total", "counter", "generation requests completed",
               "kindi_requests_total %d" % g("requests"))
        metric("kindi_requests_rejected_total", "counter", "requests rejected because the queue was full",
               "kindi_requests_rejected_total %d" % gate.rejected)
        metric("kindi_rate_limit_per_min", "gauge", "KINDI_RATE_LIMIT_PER_MIN: per-client generation budget",
               "kindi_rate_limit_per_min %d" % limiter.per_minute)
        metric("kindi_rate_limited_total", "counter", "requests rejected by the per-client rate limit",
               "kindi_rate_limited_total %d" % limiter.rejected)
        metric("kindi_request_errors_total", "counter", "requests that failed after admission",
               "kindi_request_errors_total %d" % g("errors"))
        cache_errors = getattr(getattr(K, "runner", None), "cache_errors", 0)
        metric("kindi_cache_errors_total", "counter", "cache fallbacks after a damaged opening or failed unpark",
               "kindi_cache_errors_total %d" % cache_errors)
        opening_save_failures = getattr(getattr(getattr(K, "runner", None), "openings", None), "save_failures", 0)
        metric("kindi_opening_save_failures_total", "counter", "saved-opening writes that failed and were skipped",
               "kindi_opening_save_failures_total %d" % opening_save_failures)
        turn_save_failures = getattr(getattr(getattr(K, "runner", None), "turns", None), "save_failures", 0)
        metric("kindi_turn_save_failures_total", "counter", "saved-turn writes that failed and were skipped",
               "kindi_turn_save_failures_total %d" % turn_save_failures)
        metric("kindi_ckpt_pinned_fallback_total", "counter",
               "checkpoint copies that fell back to pageable host memory (pinned pool full or absent)",
               "kindi_ckpt_pinned_fallback_total %d" % pinned_fallbacks())
        run_metrics = getattr(getattr(K, "runner", None), "metrics", None)
        if callable(run_metrics):
            m = run_metrics()
            for name, typ, help_text, key in (
                    ("kindi_cache_budget_bytes", "gauge", "host prompt-cache byte budget", "budget_bytes"),
                    ("kindi_cache_used_bytes", "gauge", "host prompt-cache bytes held now", "used_bytes"),
                    ("kindi_cache_peak_bytes", "gauge", "host prompt-cache peak bytes held", "peak_bytes"),
                    ("kindi_cache_checkpoints", "gauge", "host prompt-cache checkpoints held", "checkpoints"),
                    ("kindi_cache_parked", "gauge", "host prompt-cache parked conversations held", "parked"),
                    ("kindi_cache_evictions_total", "counter", "host prompt-cache copies dropped to fit the budget", "evictions"),
                    ("kindi_cache_evicted_bytes_total", "counter", "host prompt-cache bytes evicted", "evicted_bytes"),
                    ("kindi_cache_checkpoints_dropped_total", "counter", "host prompt-cache checkpoints dropped", "checkpoints_dropped"),
                    ("kindi_cache_parked_dropped_total", "counter", "host prompt-cache parked conversations dropped", "parked_dropped")):
                metric(name, typ, help_text, "%s %d" % (name, m[key]))
        tandem_timing = getattr(K.eng, "timing_summary", None)
        if callable(tandem_timing):
            t = tandem_timing()
            if t is not None:
                metric("kindi_tandem_tokens_total", "counter", "tokens timed by the CPU/GPU split probe", "kindi_tandem_tokens_total %d" % t["tokens"])
                for name, help_text, key in (
                        ("kindi_tandem_cpu_ms_per_token", "tandem probe: milliseconds per token on the CPU layers", "cpu_ms_per_token"),
                        ("kindi_tandem_gpu_ms_per_token", "tandem probe: milliseconds per token on the GPU layers", "gpu_ms_per_token"),
                        ("kindi_tandem_transfer_ms_per_token", "tandem probe: milliseconds per token on layer handoffs", "transfer_ms_per_token"),
                        ("kindi_tandem_head_ms_per_token", "tandem probe: milliseconds per token on the output head", "head_ms_per_token"),
                        ("kindi_tandem_total_ms_per_token", "tandem probe: milliseconds per token summed over the split", "total_ms_per_token"),
                        ("kindi_tandem_transfers_per_token", "tandem probe: layer handoffs per token", "transfers_per_token")):
                    metric(name, "gauge", help_text, "%s %.3f" % (name, t[key]))
        g4 = getattr(K, "g4cache", None)
        if g4 is not None:
            m = g4.metrics()
            for name, typ, help_text, key in (
                    ("kindi_g4_cache_budget_bytes", "gauge", "Gemma 4 host prompt-cache byte budget", "budget_bytes"),
                    ("kindi_g4_cache_used_bytes", "gauge", "Gemma 4 host prompt-cache bytes held now", "used_bytes"),
                    ("kindi_g4_cache_peak_bytes", "gauge", "Gemma 4 host prompt-cache peak bytes held", "peak_bytes"),
                    ("kindi_g4_cache_checkpoints", "gauge", "Gemma 4 host ring checkpoints held", "checkpoints"),
                    ("kindi_g4_cache_parked", "gauge", "Gemma 4 parked conversations held in host memory", "parked"),
                    ("kindi_g4_cache_evictions_total", "counter", "Gemma 4 host snapshots and conversations evicted", "evictions"),
                    ("kindi_g4_cache_evicted_bytes_total", "counter", "Gemma 4 host bytes evicted", "evicted_bytes"),
                    ("kindi_g4_cache_checkpoints_dropped_total", "counter", "Gemma 4 checkpoints evicted", "checkpoints_dropped"),
                    ("kindi_g4_cache_parked_dropped_total", "counter", "Gemma 4 parked conversations evicted", "parked_dropped")):
                metric(name, typ, help_text, "%s %d" % (name, m[key]))
        metric("kindi_prompt_tokens_total", "counter", "prompt tokens processed",
               "kindi_prompt_tokens_total %d" % g("prompt_tokens"))
        metric("kindi_cached_prompt_tokens_total", "counter", "prompt tokens served from the cache",
               "kindi_cached_prompt_tokens_total %d" % g("cached_tokens"))
        metric("kindi_completion_tokens_total", "counter", "completion tokens generated",
               "kindi_completion_tokens_total %d" % g("completion_tokens"))
        metric("kindi_spec_mode_effective", "gauge",
               "the effective speculation mode, 1 for the mode now running (none when off)",
               'kindi_spec_mode_effective{mode="%s"} 1' % label(effective_mode or "none"))
        metric("kindi_spec_drafted_tokens_total", "counter",
               "tokens proposed by speculative drafting, over all modes (see kindi_spec_mode_effective)",
               "kindi_spec_drafted_tokens_total %d" % g("spec_drafted"))
        metric("kindi_spec_accepted_tokens_total", "counter",
               "drafted tokens accepted by the verify pass, over all modes (see kindi_spec_mode_effective)",
               "kindi_spec_accepted_tokens_total %d" % g("spec_accepted"))
        metric("kindi_generation_seconds_total", "counter", "seconds spent generating",
               "kindi_generation_seconds_total %.3f" % g("gen_seconds"))
        metric("kindi_last_generation_tokens_per_second", "gauge", "tokens/s of the last generation",
               "kindi_last_generation_tokens_per_second %.2f" % g("last_tok_s"))
        metric("kindi_last_generation_ttft_seconds", "gauge", "seconds to the first token of the last generation",
               "kindi_last_generation_ttft_seconds %.3f" % g("last_ttft_s"))
        return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    @app.get("/api/tags")
    def ollama_tags(request: Request):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        return {"models": [{"name": model_id, "model": model_id,
                            "modified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(K.t0)),
                            "size": 0, "digest": getattr(K, "pack_id", ""),
                            "details": {"format": "kindi", "family": "kindi", "families": ["kindi"],
                                        "parameter_size": "", "quantization_level": "ternary"}}]}

    @app.post("/api/chat")
    async def ollama_chat(request: Request):
        return await _ollama(request, False)

    @app.post("/api/generate")
    async def ollama_generate(request: Request):
        return await _ollama(request, True)

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        limited = _rate_limited(request)
        if limited is not None:
            return limited
        busy = gate.pre_reject()
        if busy is not None:
            return _busy(QueueFull(busy))
        try:
            req = await _read_body(request)
        except RequestTooLarge as e:
            return _err(413, str(e), "request_too_large")
        except RequestError as e:
            return _err(400, str(e), param=getattr(e, "param", None))
        try:
            _validate_request(req, image_error, getattr(K, "variant", None))
        except RequestError as e:
            return _err(400, str(e), param=getattr(e, "param", None))
        if req.get("logprobs") and not getattr(K, "supports_logprobs", False):
            return _err(400, "logprobs are not supported by this backend; remove logprobs or use a Gemma 4 pack",
                        "invalid_request_error", param="logprobs")
        rf = req.get("response_format") or {}
        if is_structured(rf) and not getattr(K, "supports_json_grammar", True):
            return _err(400, "structured output (response_format) is not supported by the %s backend" % getattr(K, "variant", ""),
                        "invalid_request_error", param="response_format")
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        # every request is counted before it waits for the engine: a prompt that does not fit gets its HTTP 400 at
        # once (a queued request used to wait for the request ahead of it, then fail), and a dry run ends here
        dry = bool(req.get("dry_run") or req.get("kindi_dry_run"))
        try:
            ids = await preflight_async(req)
        except QueueFull as e:
            return _busy(e)
        except ContextOverflow as e:
            if dry:
                return {"object": "kindi.prompt_count", "model": model_id, "fits": False, "max_model_len": K.eng.ctx,
                        "usage": {"prompt_tokens": e.n, "completion_tokens": 0, "total_tokens": e.n}}
            return _overflow(e)
        except ValueError as e:
            return _err(400, str(e))
        except Exception as e:  # noqa: BLE001 - the prompt could not be counted
            if dry:
                # A preflight whose count failed must not answer "fits": that is the one answer a
                # caller acts on, and a false positive is worse than an error (2026-11-16 audit, F2).
                return _err(500, "the prompt could not be counted (%s: %s), so dry_run cannot say "
                                 "whether it fits" % (type(e).__name__, e), "server_error")
            ids = None                # the request itself reports it on the generation path
        if dry:
            n = len(ids or [])
            return {"object": "kindi.prompt_count", "model": model_id, "fits": n + 1 < K.eng.ctx,
                    "max_model_len": K.eng.ctx, "usage": {"prompt_tokens": n, "completion_tokens": 0,
                                                          "total_tokens": n}}

        def chunk(delta, finish=None, usage=None):
            d = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage is not None:
                d["usage"] = usage
            return "data: " + json.dumps(d, ensure_ascii=False) + "\n\n"

        cancel = threading.Event()
        meta = _CURRENT.get() or {}
        meta["stream"] = bool(req.get("stream"))
        mine = {"started": False}             # this request holds the engine (else it waits behind another one)
        prio = priority_of(req, request.headers)
        if request.headers.get("x-kindi-session"):
            req["_kindi_session"] = request.headers["x-kindi-session"]      # the conversation this request belongs to

        def progress_note():
            if not mine["started"]:
                return {"phase": "queued"}
            return K.progress() or {"phase": "finishing"}

        if req.get("stream"):
            try:
                gate.enter()
            except QueueFull as e:
                return _busy(e)
            tracked = _begin_turn(K, cancel)
            if tracked is False and getattr(K, "_closing", False):
                gate.release()
                return _err(503, "server is shutting down", "server_error")

            def stream_chat():
                V = None
                try:
                    V = K.acquire_slot() if slots_on else K
                    for item in _chat_events(V):
                        yield item
                finally:
                    if slots_on and V is not None:
                        K.release_slot(V)

            def _chat_events(V):
                with V.lock:
                    mine["started"] = True
                    yield chunk({"role": "assistant", "content": ""})
                    held, in_call = "", False
                    streamed = set()                  # ids of tool calls already sent as deltas (B6)
                    try:
                        # a backend that can (Inkling) streams each tool call as OpenAI deltas while it is written
                        sreq = dict(req, _stream_tool_deltas=True) if req.get("tools") else req
                        for kind, val in _logged(run_generate(V, sreq, cancel, prio), meta, True):
                            if kind == "tool_call":
                                if held and not in_call and not streamed:
                                    yield chunk({"content": held})    # text held back before the first call
                                    held = ""
                                if val.get("id"):
                                    streamed.add(val["id"])
                                yield chunk({"tool_calls": [val]})
                                continue
                            if kind == "reasoning":
                                yield chunk({"reasoning_content": val})
                            elif kind == "text":
                                held += val
                                if in_call:
                                    end = held.find("</tool_call>")
                                    if end < 0:
                                        continue              # keep the call text until it parses (or not)
                                    # the call closed: the text after it is ordinary text again
                                    # (it used to be dropped for the rest of the reply)
                                    held = held[end + len("</tool_call>"):]
                                    in_call = False
                                    if not held:
                                        continue
                                if req.get("tools") and "<tool_call>" in held:
                                    pre = held[:held.index("<tool_call>")]
                                    if pre:
                                        yield chunk({"content": pre})
                                    held, in_call = held[held.index("<tool_call>"):], True
                                    continue
                                # hold back a possible start of '<tool_call>' / '<think>' / '</think>'
                                cut = max([held.rfind("<")] + [0]) if "<" in held[-12:] else len(held)
                                out, held = held[:cut], held[cut:]
                                if out:
                                    yield chunk({"content": out})
                            else:
                                info = val
                                if info["tool_calls"] and held and not in_call:
                                    yield chunk({"content": held})        # text held back before the calls
                                rest = [dict(tc, index=len(streamed) + j) for j, tc in
                                        enumerate(c for c in info["tool_calls"] if c.get("id") not in streamed)]
                                if rest:
                                    yield chunk({"tool_calls": rest})
                                elif held and not info["tool_calls"]:
                                    # also an unfinished call (cut off by max_tokens): send its raw text, do not drop it
                                    yield chunk({"content": held})
                                inc = (req.get("stream_options") or {}).get("include_usage")
                                yield chunk({}, info["finish"], info["usage"] if inc else None)
                    except OverflowError as e:
                        yield "data: " + json.dumps(api_errors.error_body(str(e), code="context_length_exceeded",
                                                                         param="messages")) + "\n\n"
                    except ValueError as e:
                        yield "data: " + json.dumps(api_errors.error_body(str(e))) + "\n\n"
                    except Exception as e:  # noqa: BLE001 - engine failure becomes an SSE error event, by design
                        _log_internal(e, meta)
                        yield "data: " + json.dumps(api_errors.error_body(_internal_message(e), "server_error")) + "\n\n"
                        _after_engine_error(V, e)
                    yield "data: [DONE]\n\n"
                    if not cancel.is_set():
                        V.after_turn(locked=True)     # the client has its answer; the next request waits for this
            # the generator runs in a worker thread; on a client disconnect the relay's finally sets
            # `cancel` and the engine stops at its next token
            return StreamingResponse(_relay(stream_chat, prio, progress_note, cancel),
                                     media_type="text/event-stream",
                                     background=BackgroundTask(_end_turn, K, cancel) if tracked else None)

        try:
            gate.enter()
        except QueueFull as e:
            return _busy(e)
        tracked = _begin_turn(K, cancel)
        if tracked is False and getattr(K, "_closing", False):
            gate.release()
            return _err(503, "server is shutting down", "server_error")

        def run(V):
            t_wait = time.time()
            with V.lock:
                meta["wait"] = time.time() - t_wait
                mine["started"] = True
                info = None
                for kind, val in _logged(run_generate(V, req, cancel, prio), meta, False):
                    if kind == "done":
                        info = val
                if slots_on and info is not None and not cancel.is_set():
                    try:
                        V.after_turn(locked=True)
                    except Exception as e:  # noqa: BLE001 - a failed save must not fail the answer
                        _log_internal(e, meta)
                return info

        def answer(info):
            msg = {"role": "assistant",
                   "content": info["content"] if (info["content"] or not info["tool_calls"]) else None}
            if info["tool_calls"]:
                msg["tool_calls"] = info["tool_calls"]
            if info["reasoning"]:
                msg["reasoning_content"] = info["reasoning"]
            choice = {"index": 0, "message": msg, "finish_reason": info["finish"]}
            if info.get("logprobs") is not None:
                choice["logprobs"] = {"content": info["logprobs"]}
            return {"id": cid, "object": "chat.completion", "created": created, "model": model_id,
                    "choices": [choice], "usage": info["usage"], "timing": info["timing"]}

        async def failed(e):
            """(status, body) of a request that raised"""
            if isinstance(e, OverflowError):
                return 400, api_errors.error_body(str(e), code="context_length_exceeded", param="messages")
            if isinstance(e, ValueError):
                return 400, api_errors.error_body(str(e))
            _log_internal(e, meta)
            await _engine_error_async(e)
            return 500, api_errors.error_body(_internal_message(e), "server_error")

        # kindi_keepalive (or the header X-Kindi-Keepalive: 1): a non-streaming client behind a proxy with an idle
        # timeout gets a space every KEEPALIVE_S until the JSON answer. JSON allows whitespace before the value, but
        # the status is then 200 before the answer is known: an error comes as an {"error": ...} body with status
        # 200. So it is off unless the client asks for it.
        if req.get("kindi_keepalive") or request.headers.get("x-kindi-keepalive", "") in ("1", "true"):
            async def body():
                fut = None
                handled = [False]

                async def drain_abandoned(target):
                    """A client that disconnects while waiting must not strand a failed slot view."""
                    try:
                        await target
                    except (ValueError, OverflowError):
                        return
                    except Exception as e:  # noqa: BLE001
                        _log_internal(e, meta)
                        await _engine_error_async(e)
                    except BaseException:  # noqa: BLE001 - cancelled waiter
                        return

                try:
                    fut = asyncio.wrap_future(_submit(run, prio))
                    while True:
                        done, _ = await asyncio.wait([fut], timeout=KEEPALIVE_S)
                        if done:
                            break
                        yield " "
                    handled[0] = True
                    try:
                        info = fut.result()
                        out = answer(info) if info is not None else api_errors.error_body("request cancelled",
                                                                                        "cancelled")
                    except Exception as e:  # noqa: BLE001
                        out = (await failed(e))[1]
                    yield json.dumps(out, ensure_ascii=False)
                    if not slots_on and not cancel.is_set():
                        _schedule_turn(K, force=tracked)
                finally:
                    cancel.set()
                    gate.release()
                    if fut is not None and not handled[0]:
                        try:
                            asyncio.get_running_loop().create_task(drain_abandoned(fut))
                        except RuntimeError:
                            pass
            return StreamingResponse(body(), media_type="application/json",
                                     background=BackgroundTask(_end_turn, K, cancel) if tracked else None)
        try:
            fut = asyncio.wrap_future(_submit(run, prio))
            while not fut.done():
                done, _ = await asyncio.wait([fut], timeout=1.0)
                if not done and await request.is_disconnected():
                    cancel.set()
            info = fut.result()
            if info is None:
                return _err(499, "request cancelled", "cancelled")
            # the save of the turn's end state runs on the engine thread after this answer is sent, before the next request
            if not slots_on:
                _schedule_turn(K, force=tracked)
        except Exception as e:  # noqa: BLE001
            code, out = await failed(e)
            return JSONResponse(out, status_code=code)
        finally:
            if tracked:
                _end_turn(K, cancel)
            gate.release()
        return answer(info)

    # --- Anthropic Messages (REQ-0028): the same engine path, Anthropic's dialect -------------------

    def _anthropic_auth(request):
        """Claude Code sends `x-api-key`; other Anthropic clients send a bearer token. Accept both."""
        if not cfg["api_key"]:
            return True
        key = request.headers.get("x-api-key")
        if key is not None:
            return bearer_matches("Bearer " + key, cfg["api_key"])
        return _auth(request)

    def _anthropic_error(code, msg, typ="invalid_request_error", headers=None):
        _access(_CURRENT.get(), code, error=msg)
        body = anthropic.error_payload(msg, typ)
        return JSONResponse(body, status_code=code, headers=headers)

    @app.post("/v1/messages/count_tokens")
    async def messages_count_tokens(request: Request):
        """Anthropic's token count for a Messages body: our own translation, then K.check_prompt, no generation.

        0.8.0 answers this route too (kindi/anthropic.py); the fork keeps its own /v1/messages translation
        (kindi/api/anthropic.py, selftested) and counts through the same prompt path the chat route uses, so
        a count and the message_start usage cannot disagree.
        """
        if not _anthropic_auth(request):
            return _anthropic_error(401, "invalid x-api-key", "authentication_error")
        limited = _rate_limited(request)
        if limited is not None:
            return limited
        try:
            body = await _read_body(request)
        except RequestTooLarge as e:
            return _anthropic_error(413, str(e), "request_too_large")
        except RequestError as e:
            return _anthropic_error(400, str(e))
        except QueueFull as e:
            return _anthropic_error(429, str(e), "overloaded_error", {"Retry-After": "1"})
        if isinstance(body, dict):
            body = dict(body, max_tokens=body.get("max_tokens") or 1)   # count needs no reply length
        try:
            req = anthropic.to_chat(body)
        except ValueError as e:
            return _anthropic_error(400, str(e))
        try:
            ids = await preflight_async(req)
        except QueueFull as e:
            return _anthropic_error(429, str(e), "overloaded_error", {"Retry-After": "1"})
        except Exception as e:  # noqa: BLE001 - a prompt the engine cannot tokenize is a request error
            return _anthropic_error(400, str(e))
        return {"input_tokens": len(ids or [])}

    @app.post("/v1/messages")
    async def messages(request: Request):
        if not _anthropic_auth(request):
            return _anthropic_error(401, "invalid x-api-key", "authentication_error")
        limited = _rate_limited(request)
        if limited is not None:
            return limited
        busy = gate.pre_reject()
        if busy is not None:
            return _anthropic_error(429, busy, "overloaded_error", {"Retry-After": "1"})
        try:
            body = await _read_body(request)
        except RequestTooLarge as e:
            return _anthropic_error(413, str(e), "request_too_large")
        except RequestError as e:
            return _anthropic_error(400, str(e))
        except QueueFull as e:
            return _anthropic_error(429, str(e), "overloaded_error", {"Retry-After": "1"})
        try:
            req = anthropic.to_chat(body)
        except ValueError as e:
            return _anthropic_error(400, str(e))
        try:
            _validate_request(req, image_error, getattr(K, "variant", None))   # the OpenAI checks; a bad field is a 400 either way
        except RequestError as e:
            return _anthropic_error(400, str(e))
        if req.get("tools") and not getattr(K, "supports_tools", True):
            return _anthropic_error(400, "tools are not supported by the %s backend" % getattr(K, "variant", ""))
        msg_id = "msg_" + uuid.uuid4().hex[:24]
        # Anthropic's message_start carries the input token count, so count before generating; a count that
        # fails (a stub engine, a prompt the engine cannot tokenize) reports 0 there and the real usage later.
        input_tokens = 0
        try:
            ids = await preflight_async(req)
            input_tokens = len(ids or [])
        except QueueFull as e:
            return _anthropic_error(429, str(e), "overloaded_error", {"Retry-After": "1"})
        except OverflowError as e:
            return _anthropic_error(400, str(e))
        except Exception:  # noqa: BLE001 - the answer itself reports a real failure
            input_tokens = 0
        cancel = threading.Event()
        meta = _CURRENT.get() or {}
        meta["stream"] = bool(req.get("stream"))
        prio = priority_of(req, request.headers)
        mine = {"started": False}

        def progress_note():
            if not mine["started"]:
                return {"phase": "queued"}
            return K.progress() or {"phase": "finishing"}

        if req.get("stream"):
            try:
                gate.enter()
            except QueueFull as e:
                return _anthropic_error(429, str(e), "overloaded_error", {"Retry-After": "1"})
            tracked = _begin_turn(K, cancel)
            if tracked is False and getattr(K, "_closing", False):
                gate.release()
                return _anthropic_error(503, "server is shutting down", "api_error")

            def stream_anthropic():
                V = None
                try:
                    V = K.acquire_slot() if slots_on else K
                    with V.lock:
                        mine["started"] = True
                        try:
                            for item in anthropic.stream(_logged(run_generate(V, req, cancel, prio), meta, True),
                                                         model_id, msg_id, input_tokens,
                                                         has_tools=bool(req.get("tools"))):
                                yield item
                        except OverflowError as e:
                            yield anthropic.error_event(str(e))
                        except ValueError as e:
                            yield anthropic.error_event(str(e))
                        except Exception as e:  # noqa: BLE001 - engine failure becomes an SSE error event
                            _log_internal(e, meta)
                            yield anthropic.error_event(_internal_message(e))
                            _after_engine_error(V, e)
                        if not cancel.is_set():
                            V.after_turn(locked=True)
                finally:
                    if slots_on and V is not None:
                        K.release_slot(V)
            return StreamingResponse(_relay(stream_anthropic, prio, progress_note, cancel),
                                     media_type="text/event-stream",
                                     background=BackgroundTask(_end_turn, K, cancel) if tracked else None)

        try:
            gate.enter()
        except QueueFull as e:
            return _anthropic_error(429, str(e), "overloaded_error", {"Retry-After": "1"})
        tracked = _begin_turn(K, cancel)
        if tracked is False and getattr(K, "_closing", False):
            gate.release()
            return _anthropic_error(503, "server is shutting down", "api_error")

        def run(V):
            with V.lock:
                mine["started"] = True
                info = None
                for kind, val in _logged(run_generate(V, req, cancel, prio), meta, False):
                    if kind == "done":
                        info = val
                if slots_on and info is not None and not cancel.is_set():
                    try:
                        V.after_turn(locked=True)
                    except Exception as e:  # noqa: BLE001 - a failed save must not fail the answer
                        _log_internal(e, meta)
                return info

        try:
            fut = asyncio.wrap_future(_submit(run, prio))
            while not fut.done():
                done, _ = await asyncio.wait([fut], timeout=1.0)
                if not done and await request.is_disconnected():
                    cancel.set()
            info = fut.result()
            if info is None:
                return _anthropic_error(400, "request cancelled")
            if not slots_on:
                _schedule_turn(K, force=tracked)
        except OverflowError as e:
            return _anthropic_error(400, str(e))
        except ValueError as e:
            return _anthropic_error(400, str(e))
        except Exception as e:  # noqa: BLE001
            _log_internal(e, meta)
            await _engine_error_async(e)
            return _anthropic_error(500, _internal_message(e), "api_error")
        finally:
            if tracked:
                _end_turn(K, cancel)
            gate.release()
        return anthropic.message(info, model_id, msg_id)

    # ------------------------------------------------------------------ the OpenAI Responses API (PR #62)
    # Stateless: the request is translated to a chat request and run by completions() above, streamed, so it shares
    # the slots, the queue, priorities, the prompt cache and tool calls; kindi/api/responses.py maps the chunks back.
    from starlette.requests import Request as _Request

    async def _a_chat(request, chat):
        """run a chat request through completions() as if it came over HTTP; the outer request's disconnect
        reaches it, so a client that goes away stops the engine as on the chat endpoint"""
        raw = json.dumps(chat).encode()
        hs = [(k, v) for k, v in request.scope["headers"] if k not in (b"content-length", b"authorization",
                                                                         b"x-api-key", b"content-type")]
        hs += [(b"content-length", str(len(raw)).encode()), (b"content-type", b"application/json")]
        if cfg["api_key"]:
            hs.append((b"authorization", ("Bearer " + cfg["api_key"]).encode()))
        sent = [False]

        async def receive():
            if not sent[0]:
                sent[0] = True
                return {"type": "http.request", "body": raw, "more_body": False}
            return await request.receive()
        return await completions(_Request(dict(request.scope, headers=hs, path="/v1/chat/completions"), receive))

    async def _drain(gen):
        async for _ in gen:
            pass

    @app.post("/v1/responses")
    async def responses(request: Request):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        try:
            body = await _read_body(request)
        except RequestTooLarge as e:
            return _err(413, str(e), "request_too_large")
        except RequestError as e:
            return _err(400, str(e), param=getattr(e, "param", None))
        try:
            chat_req = responses_api.to_chat(body)
        except ValueError as e:
            return _err(400, str(e))
        want_stream = bool(chat_req.pop("stream", False))
        r = await _a_chat(request, dict(chat_req, stream=True, stream_options={"include_usage": True}))
        if not isinstance(r, StreamingResponse):
            return r                                 # the chat endpoint's own error body (too long, busy, ...)
        # `r` is the chat route's StreamingResponse. Its background task releases the turn
        # registration made by _begin_turn. Consuming r.body_iterator here does not run that
        # task, so the outer response must carry it; otherwise every Responses request leaks
        # one registration and close() waits its full grace period.
        chat_background = getattr(r, "background", None)
        # The response echoes the Responses request, not the chat body it was translated to:
        # flat function tools and a flat tool_choice are part of the /v1/responses wire format.
        tr = responses_api.Stream(body.get("model") or model_id, body)

        async def events():
            it = r.body_iterator
            try:
                for e in tr.start():
                    yield e
                async for item in it:
                    text = item if isinstance(item, str) else bytes(item).decode()
                    for ln in text.split("\n"):
                        for e in tr.line(ln):
                            yield e
                for e in tr.end():
                    yield e
            finally:
                close = getattr(it, "aclose", None)
                if close is not None:
                    await close()                     # a client that went away: the chat relay stops the engine
        if want_stream:
            return StreamingResponse(events(), media_type="text/event-stream",
                                     background=chat_background)
        gen = events()
        task = asyncio.ensure_future(_drain(gen))
        try:
            while not task.done():
                done, _ = await asyncio.wait([task], timeout=1.0)
                if not done and await request.is_disconnected():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)   # the consumer must stop before aclose()
                    await gen.aclose()
                    return _err(400, "request cancelled")
            try:
                await task
            except asyncio.CancelledError:
                return _err(400, "request cancelled")
            except Exception as e:  # noqa: BLE001 - a broken inner chat stream is this request's failure
                _log_internal(e)
                return _err(500, _internal_message(e), "server_error")
            if tr.failed:
                return JSONResponse(tr.failed[1], status_code=tr.failed[0])
            return tr.object()
        finally:
            # The non-stream branch reads the chat body directly, so run the inner response's
            # background task here exactly once. Starlette does this for a sent response only.
            if chat_background is not None:
                await chat_background()

    # Saved sessions (1.0 R1, kindi/kvsave.py): /v1/kv/save, /v1/kv/restore, /v1/kv, DELETE /v1/kv/{key}
    from . import kvsave
    kvsave.add_routes(app, K, cfg, _auth, _err, lambda: GPU_THREAD, log=log, read_body=_read_body)

    # Chat sessions (REQ-0016): the host-only store `kindi chat` records and the `kindi sessions` CLI reads.
    # These routes never touch the engine, the GPU or the prompt cache.
    from .sessions import STATUSES as SESSION_STATUSES
    from .sessions import SessionQuotaExceeded, SessionStore
    from .sessions import slug as session_slug

    # Each request gets its own store, so the lock must live in the app: two concurrent
    # status/tag posts would otherwise race their read-modify-write.
    _SESSIONS_LOCK = threading.Lock()

    def _session_locked(fn):
        """Run a store operation under the app lock, in the caller's worker thread."""
        with _SESSIONS_LOCK:
            return fn()

    async def _session_call(fn):
        """Keep file locks/fsyncs off the event loop for the async session routes."""
        try:
            return await run_in_threadpool(_session_locked, fn)
        except SessionQuotaExceeded as e:
            return _err(e.status, str(e), e.error_type)

    def _session_store():
        return SessionStore.from_config(cfg)

    def _session_summary(rec):
        return {"id": rec.get("id"), "title": rec.get("title"), "status": rec.get("status"),
                "tags": rec.get("tags") or [], "created": rec.get("created"), "updated": rec.get("updated"),
                "unread": bool(rec.get("unread")), "protected": bool(rec.get("protected")),
                "message_count": len(rec.get("messages") or [])}

    def _valid_session_id(sid):
        return isinstance(sid, str) and len(sid) == 12 and all(c in "0123456789abcdef" for c in sid)

    def _session_or_none(sid):
        """The record for sid, or an error response. Only the store's 12-hex ids reach a file read."""
        if not _valid_session_id(sid):
            return None, _err(400, "invalid session id", "invalid_request_error", param="id")
        try:
            return _session_store().get(sid), None
        except KeyError:
            return None, _err(404, "no session %r" % sid, "not_found", param="id")
        except ValueError as e:
            log("[kindi] session %s is corrupt: %r" % (sid, e))
            return None, _err(500, "session record is corrupt", "server_error")

    @app.get("/sessions")
    def sessions_list(request: Request, status: str = None, tag: str = None):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        if status is not None and status not in SESSION_STATUSES:
            return _err(400, "status must be one of %s (got %r)" % (list(SESSION_STATUSES), status),
                        "invalid_request_error", param="status")
        with _SESSIONS_LOCK:
            rows = _session_store().list(status=status, tag=tag)
        return {"sessions": [_session_summary(r) for r in rows]}

    @app.post("/sessions", status_code=201)
    async def sessions_create(request: Request):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        try:
            body = await _read_body(request)
        except RequestTooLarge as e:
            return _err(413, str(e), "request_too_large")
        except RequestError as e:
            return _err(400, str(e), param=getattr(e, "param", None))
        if not isinstance(body, dict):
            return _err(400, "the body must be a JSON object")
        title = body.get("title", "")
        if not isinstance(title, str):
            return _err(400, "title must be a string", "invalid_request_error", param="title")
        tags = body.get("tags", [])
        if not isinstance(tags, list) or any(not isinstance(t, str) for t in tags):
            return _err(400, "tags must be a list of strings", "invalid_request_error", param="tags")
        status = body.get("status", "open")
        if status not in SESSION_STATUSES:
            return _err(400, "status must be one of %s (got %r)" % (list(SESSION_STATUSES), status),
                        "invalid_request_error", param="status")
        protected = body.get("protected", False)
        if not isinstance(protected, bool):
            return _err(400, "protected must be true or false", "invalid_request_error", param="protected")
        raw_messages = body.get("messages", [])
        if not isinstance(raw_messages, list):
            return _err(400, "messages must be a list", "invalid_request_error", param="messages")
        messages = []
        for i, message in enumerate(raw_messages):
            if not isinstance(message, dict):
                return _err(400, "messages[%d] must be an object" % i, "invalid_request_error", param="messages")
            role, content = message.get("role"), message.get("content")
            if role not in ("system", "user", "assistant", "tool"):
                return _err(400, "messages[%d].role must be system, user, assistant or tool" % i,
                            "invalid_request_error", param="messages")
            if not isinstance(content, str):
                return _err(400, "messages[%d].content must be a string" % i,
                            "invalid_request_error", param="messages")
            messages.append((role, content))
        rec = await _session_call(lambda: _session_store().create(
            title=title, messages=messages, tags=tags, status=status, protected=protected))
        return rec

    @app.get("/sessions/{sid}")
    def sessions_show(request: Request, sid: str):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        with _SESSIONS_LOCK:
            rec, err = _session_or_none(sid)
        if err is not None:
            return err
        return rec

    @app.get("/sessions/{sid}/export")
    def sessions_export(request: Request, sid: str):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        with _SESSIONS_LOCK:
            rec, err = _session_or_none(sid)
            if err is not None:
                return err
            text = _session_store().export_markdown(rec)
            name = "%s-%s.md" % (rec["created"][:10], session_slug(rec["title"]) or rec["id"])
        return Response(text, media_type="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="%s"' % name})

    async def _sessions_post(request: Request, sid: str, action):
        if not _auth(request):
            return _err(401, "invalid API key", "authentication_error")
        if action == "read":
            def read():
                rec, err = _session_or_none(sid)
                if err is not None:
                    return err
                return _session_summary(_session_store().mark_read(rec["id"]))
            return await _session_call(read)
        try:
            body = await _read_body(request)
        except RequestTooLarge as e:
            return _err(413, str(e), "request_too_large")
        except RequestError as e:
            return _err(400, str(e), param=getattr(e, "param", None))
        if not isinstance(body, dict):
            return _err(400, "the body must be a JSON object")
        if action == "status":
            status = body.get("status")
            if status not in SESSION_STATUSES:
                return _err(400, "status must be one of %s (got %r)" % (list(SESSION_STATUSES), status),
                            "invalid_request_error", param="status")
        else:
            tag = body.get("tag")
            if not isinstance(tag, str) or not tag.strip():
                return _err(400, "tag must be a non-empty string", "invalid_request_error", param="tag")
        def mutate():
            rec, err = _session_or_none(sid)
            if err is not None:
                return err
            store = _session_store()
            if action == "status":
                return _session_summary(store.set_status(rec["id"], body.get("status")))
            return _session_summary(store.add_tag(rec["id"], body.get("tag")))

        return await _session_call(mutate)

    async def _sessions_status(request: Request, sid: str):
        return await _sessions_post(request, sid, "status")

    async def _sessions_tags(request: Request, sid: str):
        return await _sessions_post(request, sid, "tags")

    async def _sessions_read(request: Request, sid: str):
        return await _sessions_post(request, sid, "read")

    app.add_api_route("/sessions/{sid}/status", _sessions_status, methods=["POST"])
    app.add_api_route("/sessions/{sid}/tags", _sessions_tags, methods=["POST"])
    app.add_api_route("/sessions/{sid}/read", _sessions_read, methods=["POST"])

    return app

def serve(cfg, log=print):
    import uvicorn
    app = create_app(cfg, log)
    engine = getattr(app.state, "kindi", None)
    if engine is not None and hasattr(engine, "start_grammar_prewarm"):
        engine.start_grammar_prewarm()
    log("serving on http://%s:%d/v1 (model %s)" % (cfg["host"], cfg["port"], cfg["model_name"]))
    log("pack %s, selected by %s" % (cfg["pack"], cfg.get("pack_source", "?")))
    try:
        uvicorn.run(app, host=cfg["host"], port=int(cfg["port"]), log_level="warning")
    finally:
        engine = getattr(app.state, "kindi", None)
        if engine is not None and hasattr(engine, "close"):
            engine.close()
