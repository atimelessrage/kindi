"""Kindi OpenAI-compatible server for DeepSeek-V4.1-Flash (kindi.dsv41).

  GET  /health                 status, the request being served, the counters of the last request
  GET  /v1/models              the model and its real context (context_length, max_model_len, meta.n_ctx)
  POST /v1/chat/completions    messages (+ tools) -> answer; stream=true for SSE; tool calls as OpenAI tool_calls;
                               dry_run=true -> the exact prompt_tokens, no generation
  POST /v1/tokenize            {"content": text} or {"messages": [...], "tools": [...]} -> count, tokens, max_model_len
  POST /v1/detokenize          {"tokens": [...]} -> text

A prompt that does not fit is an HTTP 400 (code context_length_exceeded, OpenAI's wording) before it waits for the
engine. A stream gets an SSE comment ": kindi progress {...}" every KINDI_KEEPALIVE_S (10) seconds while nothing else
goes out (queued, reading the prompt); kindi_keepalive=true gives a non-streaming request spaces before its JSON.
After each answer the state is saved to disk in the background (--turn-min, with --cache-dir); in thinking mode the
state just before "<think>" is saved while the prompt is read. --slots N keeps the states of other conversations in
RAM (--slot-dir, a tmpfs) instead of the disk. kindi_priority (or X-Kindi-Priority): chat (the default) goes before
background; a background request yields to a chat request between prompt chunks. A request's temperature, top_p,
top_k and min_p are used (--sampling auto): with DSpark when the engine has speculative sampling, else plain sampled
decoding. A malformed or non-finite max_tokens, temperature, top_p, top_k, min_p or seed is an HTTP 400 before
generation. --repeat-stop stops a reply caught in a loop. /health has drafting, queue and slots.

One request at a time (one engine); concurrent requests queue. The prompt is DeepSeek's own V4.1 encoding
(encoding.py from the model release, --encoding), tool calls are its DSML blocks, parsed back with the same file.
A reply that max_tokens (or the context) cuts inside its tool calls has finish_reason "length", the text before the
block as content and the cut call with the unclosed start of its arguments, like OpenAI; never the DSML markup.
A request with no max_tokens may use the remaining context (--max-tokens 0).
Decoding is greedy with DSpark drafts (the output equals plain greedy decoding); temperature and top_p are ignored.
Thinking is off unless the request sets chat_template_kwargs.enable_thinking (or thinking), or a reasoning_effort;
the thinking then comes back as reasoning_content.

Prompt cache: the tokens of the previous request stay in the caches and only the new part of a prompt is computed
(Model.prefill_cached); with --cache-dir, each prompt's state is also saved to disk (once it took at least
--ckpt-min new tokens), so a later prompt that extends an older one starts from that state. --cache-gb caps the
directory (oldest files go first). The shared prefix of agent requests (the system prompt and the tool schemas) gets
its own saved state: the tokens the prompt has in common with its system-only rendering, cut at a multiple of
--tmax (so the prompt chunks after it start where a full prefill's chunks start). A new conversation with the same
system prompt and tools then computes only its own messages. When the system prompt changes from one session to the
next only near its end (an agent's session id or date before the tool schemas), the part it shares with the last
sessions' prefixes (cache-dir/prefixes.json) gets a saved state too, so a new session starts from there.
--no-prompt-cache computes every prompt from the start (the reference for the cache check)."""
import argparse
import codecs
import importlib.util
import json
import math
import os
import re
import select
import signal
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from . import config, dsv41
from .api.auth import bearer_matches, bind_refusal, health_is_detailed, is_loopback
from .jsonbody import MAX_JSON_DEPTH, MAX_JSON_NODES, JSONBodyError
from .jsonbody import loads as load_json_body
from .jsonio import load_json
from .request_limits import CONTENT_TOO_LARGE, MAX_TOKENIZE_CHARS, PROMPT_TOO_LARGE, prompt_chars, token_ids
from .identity import fields as _identity
from .identity import fields as _identity
from .identity import fields as _identity
from .identity import fields as _identity

MODEL_ID = "deepseek-v4.1-flash"
# the per-session part an agent puts at the end of its system prompt (hermes: "Conversation started: <date>",
# Session ID, Model, Platform and its runtime-environment block). DeepSeek's encoding renders the tool schemas
# after the system text, so this part would sit in front of ~13K tokens of schemas and every new session (and
# every new day) would compute the schemas again. It is moved after the schemas (Engine._encode).
SYSTEM_TAIL = "\n\nConversation started: "
SYSTEM_TAIL_MAX = 4000                                  # only a short tail at the very end is moved

EFFORT = {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}
RESERVE = 8                                             # positions kept free after the prompt
# while nothing else is sent (waiting for the engine, reading a long prompt), a stream gets an SSE comment this often
KEEPALIVE_S = config.env_seconds_or_exit("KINDI_KEEPALIVE_S", 10.0, maximum=config.KEEPALIVE_MAX_S)

# the same body cap as kindi/server.py: this server can be bound to 0.0.0.0, so an
# unbounded `rfile.read(Content-Length)` is a memory-pressure bug, not just a slow request
MAX_BODY_MB = 16
_BODY_MB_RAW = os.environ.get("KINDI_MAX_BODY_MB", "16")
try:
    MAX_BODY_MB = int(_BODY_MB_RAW)
except (TypeError, ValueError):
    raise SystemExit("kindi.dsv41_server: KINDI_MAX_BODY_MB must be an integer (got %r)" % _BODY_MB_RAW)
if MAX_BODY_MB < 1:
    raise SystemExit("kindi.dsv41_server: KINDI_MAX_BODY_MB must be at least 1 (got %d)" % MAX_BODY_MB)
MAX_BODY_BYTES = MAX_BODY_MB << 20
# Each stop sequence is scanned per generated token; keep one request from making that scan
# unbounded while it holds the engine.
MAX_STOP_SEQUENCES = 16
MAX_STOP_BYTES = 4096


class _StopError(ValueError):
    """A `stop` field error; `param` names the field for the OpenAI error body."""
    param = "stop"
# A body error closes the connection. Drain only this much of the refused request (plus any
# pipelined bytes) before the final close: enough to keep the 413/400 from turning into a TCP
# reset, while a multi-gigabyte Content-Length cannot hold the handler open indefinitely.
CLOSE_DRAIN_BYTES = MAX_BODY_BYTES + (64 << 10)
# A platform name becomes "<platform>.json" under reqdir, so it must never carry a path separator
# or a dot: checked as a character set (no regex import, no locale dependence).
_PLATFORM_OK = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


def platform_ok(name):
    """True when ``name`` is a safe platform file stem: letters, digits, '_' and '-', nothing else."""
    return bool(name) and len(name) <= 64 and set(name) <= _PLATFORM_OK


class BodyTooLarge(ValueError):
    """The request body exceeds MAX_BODY_BYTES: an HTTP 413, not a request-shape error."""


class MissingLength(ValueError):
    """The request carries no Content-Length: an HTTP 411, not an empty body.

    Reading such a request as `{}` answers the client while its bytes stay in the socket, and
    HTTP/1.1 keep-alive then parses those bytes as the next request line.
    """


def read_json_body(headers, rfile, limit=MAX_BODY_BYTES):
    """Read and parse a JSON body with a hard size cap.

    A declared Content-Length over the cap is refused before the body is read, and a missing one
    is refused rather than read as an empty body (the bytes would otherwise desync keep-alive).
    The reader never asks for more than the cap, so a lying length cannot make this allocate
    beyond it either, and a body shorter than its declared length is an error: a truncated
    request must not parse as valid JSON.
    """
    declared = headers.get("Content-Length")
    if declared is None:
        raise MissingLength("the request needs a Content-Length header")
    try:
        length = int(declared)
    except (TypeError, ValueError):
        raise ValueError("invalid Content-Length")
    if length < 0:
        raise ValueError("invalid Content-Length")
    if length > limit:
        raise BodyTooLarge("the request body is larger than %d bytes" % limit)
    raw = rfile.read(length)
    if len(raw) != length:
        raise ValueError("the body is shorter than its Content-Length")
    try:
        value = load_json_body(raw or b"{}", MAX_JSON_DEPTH, MAX_JSON_NODES)
    except JSONBodyError as e:
        raise ValueError(str(e)) from None
    return value


def write_all(wfile, connection, data):
    """Write one piece of a response, retrying a would-block or an interrupted call.

    EAGAIN and EINTR are not a dead client: a busy or non-blocking socket must not end a stream
    that is still being read. The retries are bounded, so a client that never accepts the bytes
    still ends the stream (with an OSError the streamer treats as a dead peer) instead of wedging
    the request thread.
    """
    for _ in range(50):
        try:
            wfile.write(data)
            wfile.flush()
            return
        except InterruptedError:              # a signal: write again
            continue
        except BlockingIOError:               # the socket buffer is full: wait for room
            if connection is not None:
                try:
                    select.select([], [connection], [], 0.1)
                except (OSError, ValueError):
                    pass
            continue
    raise OSError("the client did not accept the response bytes")


def peer_closed(connection):
    """True when the peer has closed the connection; never true for a merely quiet one.

    An interrupted select/recv is retried, and EAGAIN means "no byte to peek yet" rather than
    "gone": a non-blocking socket with nothing to read would otherwise abort a stream whose client
    is perfectly alive.
    """
    for _ in range(3):
        try:
            ready, _, _ = select.select([connection], [], [], 0)
        except InterruptedError:
            continue
        except (OSError, ValueError):
            return True
        if not ready:
            return False
        try:
            return connection.recv(1, socket.MSG_PEEK) == b""
        except InterruptedError:
            continue
        except BlockingIOError:
            return False
        except (OSError, ValueError):
            return True
    return False


PRIO_CHAT, PRIO_BACKGROUND = 0, 1
_PRIO_NAMES = {"chat": PRIO_CHAT, "interactive": PRIO_CHAT, "high": PRIO_CHAT,
               "background": PRIO_BACKGROUND, "cron": PRIO_BACKGROUND, "batch": PRIO_BACKGROUND, "low": PRIO_BACKGROUND}


def priority_of(req, headers=None):
    """chat (the default) or background, from kindi_priority or the header X-Kindi-Priority"""
    v = req.get("kindi_priority") or (headers.get("X-Kindi-Priority") if headers is not None else None) or "chat"
    return _PRIO_NAMES.get(str(v).strip().lower(), PRIO_CHAT)


class Reservation(object):
    """An admitted engine queue slot, before the request waits for the engine."""

    __slots__ = ("gate", "prio", "active")

    def __init__(self, gate, prio):
        self.gate = gate
        self.prio = prio
        self.active = True

    def wait(self, timeout=None):
        return self.gate._wait_reserved(self, timeout)

    def cancel(self):
        self.gate._cancel_reservation(self)


class Gate(object):
    """The engine: one request at a time, chat requests before background ones (0.6.0 priority classes). A
    background request that is reading its prompt stops between two chunks while a chat request waits (run's
    preempt), and goes on after it from the saved state."""

    def __init__(self):
        self.cv = threading.Condition()
        self.busy = False
        self.wait = {PRIO_CHAT: 0, PRIO_BACKGROUND: 0}

    def acquire(self, blocking=True, prio=PRIO_CHAT, max_wait=None, timeout=None):
        if not blocking:
            with self.cv:
                if self.busy or self.wait[PRIO_CHAT] or self.wait[PRIO_BACKGROUND]:
                    return False
                self.busy = True
                return True
        reservation = self.reserve(prio=prio, max_wait=max_wait)
        return reservation.wait(timeout=timeout)

    def reserve(self, prio=PRIO_CHAT, max_wait=None):
        """Take a waiting slot without waiting for the engine.

        A full queue raises QueueFull here, before the HTTP layer can send a header. The
        returned reservation is then waited (or cancelled) outside the condition lock, so
        keepalive/header I/O can never stall `release()`.
        """
        with self.cv:
            if max_wait is not None and self.waiting() >= max_wait:
                raise QueueFull("the engine queue is full (max %d waiting)" % max_wait)
            self.wait[prio] += 1
            return Reservation(self, prio)

    def _wait_reserved(self, reservation, timeout=None):
        with self.cv:
            if not reservation.active or reservation.gate is not self:
                raise RuntimeError("the reservation is no longer active")
            deadline = None if timeout is None else time.monotonic() + timeout
            try:
                while self.busy or (reservation.prio > PRIO_CHAT and self.wait[PRIO_CHAT] > 0):
                    if deadline is None:
                        self.cv.wait()
                    else:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise QueueTimeout("the engine queue wait timed out")
                        self.cv.wait(remaining)
            finally:
                self.wait[reservation.prio] -= 1
                reservation.active = False
                self.cv.notify_all()
            self.busy = True
            return True

    def _cancel_reservation(self, reservation):
        with self.cv:
            if reservation.active and reservation.gate is self:
                self.wait[reservation.prio] -= 1
                reservation.active = False
                self.cv.notify_all()

    def release(self):
        with self.cv:
            self.busy = False
            self.cv.notify_all()

    def locked(self):
        return self.busy

    def chat_waiting(self):
        return self.wait[PRIO_CHAT] > 0

    def waiting(self):
        return self.wait[PRIO_CHAT] + self.wait[PRIO_BACKGROUND]

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


class QueueFull(RuntimeError):
    """The waiting-request budget is full: the HTTP layer answers 429 instead of adding a thread."""


class QueueTimeout(RuntimeError):
    """A waiting request exceeded its bounded wait: the HTTP layer answers 429."""


# A request waits for the one engine slot; this is the maximum number of waiters, not the
# number of running requests. Socket accept backlog is bounded separately on the HTTP server.
MAX_WAITING = 64
MAX_WAIT_S = 300.0


class RequestServer(ThreadingHTTPServer):
    """Bounded accept backlog so a burst cannot create unbounded handler threads."""

    request_queue_size = 128


def _looping(gen, min_span=240):
    """True when the last tokens are one block of 4..256 tokens repeated (at least 4 times and min_span tokens):
    a reply stuck in a loop"""
    n = len(gen)
    for P in range(4, 257):
        reps = max(4, -(-min_span // P))
        if P * reps > n:
            break
        tail = gen[n - P:]
        if all(gen[n - (k + 1) * P:n - k * P] == tail for k in range(1, reps)):
            return True
    return False


def _accepts(fn, name):
    """the engine function takes this keyword (an engine hook that may not exist yet)"""
    import inspect
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _finite_number(value):
    """JSON numbers only; bool is an int in Python, and NaN/Infinity are not valid JSON numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def validate_request(req):
    """Check the request shape and sampling fields at the HTTP boundary, before generation.

    Mirrors `kindi.server._validate_request` for the fields that used to fail after prompt counting:
    messages/tools structure, `stream`, `stream_options` and `stop`. The sampling checks are then
    the same as before: integer fields are JSON ints (a bool is not one), numeric fields must be
    finite, `max_tokens`/`max_completion_tokens` are at least 1, `top_k` is non-negative, the
    probabilities are in their sampler ranges and `seed` is a valid RandomState seed. Raises
    ValueError naming the field; the caller answers 400 before `count()` or generation.
    """
    if not isinstance(req, dict):
        raise ValueError("the body must be a JSON object")

    messages = req.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError("messages[%d] must be an object" % i)
        role = message.get("role")
        if not isinstance(role, str) or role not in ("system", "user", "assistant", "tool", "developer"):
            raise ValueError("messages[%d].role must be system, user, assistant, developer or tool" % i)
        content = message.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise ValueError("messages[%d].content must be a string or a list" % i)
        if isinstance(content, list):
            for j, part in enumerate(content):
                if not isinstance(part, dict):
                    raise ValueError("messages[%d].content[%d] must be an object" % (i, j))
                if "text" in part and not isinstance(part["text"], str):
                    raise ValueError("messages[%d].content[%d].text must be a string" % (i, j))
        if role == "assistant":
            calls = message.get("tool_calls")
            if calls is not None:
                if not isinstance(calls, list):
                    raise ValueError("messages[%d].tool_calls must be a list" % i)
                for j, call in enumerate(calls):
                    fn = call.get("function", call) if isinstance(call, dict) else None
                    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                        raise ValueError("messages[%d].tool_calls[%d] needs a function name" % (i, j))
                    args = fn.get("arguments")
                    if args is not None and not isinstance(args, (str, dict)):
                        raise ValueError("messages[%d].tool_calls[%d].arguments must be a string or object"
                                         % (i, j))

    tools = req.get("tools")
    if tools is not None:
        if not isinstance(tools, list):
            raise ValueError("tools must be a list")
        for i, tool in enumerate(tools):
            fn = tool.get("function", tool) if isinstance(tool, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                raise ValueError("tools[%d] needs a function name" % i)
            if fn.get("parameters") is not None and not isinstance(fn["parameters"], dict):
                raise ValueError("tools[%d].function.parameters must be an object" % i)

    if req.get("stream") is not None and not isinstance(req["stream"], bool):
        raise ValueError("stream must be true or false")
    stop = req.get("stop")
    if stop is not None:
        if isinstance(stop, str):
            stops = [stop]
        elif isinstance(stop, list) and all(isinstance(s, str) for s in stop):
            stops = stop
        else:
            raise ValueError("stop must be a string or a list of strings")
        if len(stops) > MAX_STOP_SEQUENCES:
            raise _StopError("stop has too many sequences (max %d)" % MAX_STOP_SEQUENCES)
        if sum(len(s.encode("utf-8")) for s in stops) > MAX_STOP_BYTES:
            raise _StopError("stop is too large (max %d bytes)" % MAX_STOP_BYTES)
    stream_options = req.get("stream_options")
    if stream_options is not None:
        if not isinstance(stream_options, dict):
            raise ValueError("stream_options must be an object")
        if (stream_options.get("include_usage") is not None
                and not isinstance(stream_options["include_usage"], bool)):
            raise ValueError("stream_options.include_usage must be true or false")

    for name in ("max_tokens", "max_completion_tokens", "top_k", "seed"):
        value = req.get(name)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("%s must be an integer" % name)
        if name in ("max_tokens", "max_completion_tokens") and value < 1:
            raise ValueError("%s must be at least 1" % name)
        if name == "top_k" and value < 0:
            raise ValueError("top_k must be at least 0")
        if name == "seed" and not 0 <= value <= 2 ** 32 - 1:
            raise ValueError("seed must be between 0 and 4294967295")
    for name, lo, hi in (("temperature", 0.0, None), ("top_p", 0.0, 1.0), ("min_p", 0.0, 1.0)):
        value = req.get(name)
        if value is None:
            continue
        if not _finite_number(value):
            raise ValueError("%s must be a finite number" % name)
        if value < lo:
            raise ValueError("%s must be at least %s" % (name, lo))
        if hi is not None and value > hi:
            raise ValueError("%s must be at most %s" % (name, hi))
    if req.get("top_p") == 0:
        raise ValueError("top_p must be greater than 0")
    if prompt_chars(req) > MAX_TOKENIZE_CHARS:
        raise ValueError(PROMPT_TOO_LARGE)
    return req


def _distribution(logits, temperature, top_p=1.0, top_k=0, min_p=0.0):
    """(candidate ids, probabilities): temperature first, then top-k, then top-p, then min-p (the order of the
    engine's kindi.dsv41.distribution, used when it exists, so plain and speculative sampling agree)"""
    import numpy as np
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    k = int(top_k or 0)
    idx = np.argpartition(-z, k - 1)[:k] if 0 < k < z.size else np.arange(z.size)
    idx = idx[np.argsort(-z[idx])]
    p = np.exp(z[idx] - z[idx[0]])
    p /= p.sum()
    if top_p and top_p < 1.0:
        keep = (np.cumsum(p) - p) < top_p
        idx, p = idx[keep], p[keep]
        p = p / p.sum()
    if min_p and min_p > 0.0:
        keep = p >= min_p * p[0]
        idx, p = idx[keep], p[keep]
        p = p / p.sum()
    return idx, p


class ContextOverflow(ValueError):
    """The prompt does not fit the context. OpenAI's wording, so that client libraries (litellm in the terminus-2
    and hermes harnesses, the OpenAI SDKs) see a context-window error and shorten the conversation instead of
    sending the same request again."""

    def __init__(self, n, ctx):
        self.n, self.ctx = int(n), int(ctx)
        ValueError.__init__(self, "This model's maximum context length is %d tokens. However, your messages resulted "
                            "in %d tokens (%d are needed for the reply to start). Please reduce the length of the "
                            "messages." % (self.ctx, self.n, self.n + RESERVE))


def _log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def _positive_int(text):
    """A single positive integer, rejected at argparse time."""
    try:
        value = int(str(text).strip())
    except (TypeError, ValueError):
        value = 0
    if value <= 0:
        raise argparse.ArgumentTypeError(
            "must be a positive integer (got %r)" % (text,))
    return value


def _non_negative_int(text):
    """A single non-negative integer, rejected at argparse time."""
    try:
        value = int(str(text).strip())
    except (TypeError, ValueError):
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError(
            "must be a non-negative integer (got %r)" % (text,))
    return value


def _non_negative_float(text):
    """A finite non-negative number, rejected at argparse time."""
    try:
        value = float(str(text).strip())
    except (TypeError, ValueError):
        value = float("nan")
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(
            "must be a finite non-negative number (got %r)" % (text,))
    return value


def _port(text):
    """A TCP port; 0 asks the OS for an ephemeral port."""
    try:
        value = int(str(text).strip())
    except (TypeError, ValueError):
        value = -1
    if not 0 <= value <= 65535:
        raise argparse.ArgumentTypeError(
            "must be an integer 0..65535 (got %r)" % (text,))
    return value


def _flag(text):
    """A 0/1 switch, rejected at argparse time."""
    try:
        value = int(str(text).strip())
    except (TypeError, ValueError):
        value = -1
    if value not in (0, 1):
        raise argparse.ArgumentTypeError(
            "must be 0 or 1 (got %r)" % (text,))
    return value


def find_encoding(a):
    """the encoding.py to use: --encoding, $KINDI_DSV_ENCODING, then encoding.py in the --dspark directory or next to
    the model (tools/install_dsv41.sh puts it in the dspark directory). Stops with a clear message when none exists."""
    c = [a.encoding, os.environ.get("KINDI_DSV_ENCODING")]
    if a.dspark:
        c.append(os.path.join(a.dspark, "encoding.py"))
    c.append(os.path.join(os.path.dirname(os.path.abspath(a.model)), "encoding.py"))
    for p in c:
        if p and os.path.isfile(os.path.expanduser(p)):
            return os.path.expanduser(p)
    raise SystemExit("DeepSeek-V4.1 encoding.py not found (tried: %s). Download encoding/encoding.py of "
                     "deepseek-ai/DeepSeek-V4.1-Flash-1017 into the --dspark directory, or give --encoding FILE."
                     % ", ".join(p for p in c if p))


def load_encoding(path):
    spec = importlib.util.spec_from_file_location("dsv41_encoding", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text(content):
    """OpenAI content (a string or a list of parts) as text; images are not supported by this engine"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    out = []
    for p in content:
        if isinstance(p, str):
            out.append(p)
        elif p.get("type") == "text":
            out.append(p.get("text", ""))
        else:
            out.append("[%s omitted]" % p.get("type", "part"))
    return "\n\n".join(out)


def to_encoding(messages, tools):
    """OpenAI messages + tools -> the message list of DeepSeek's encode_messages (tools on the first system message)"""
    out = []
    for m in messages:
        m = dict(m)
        role = m.get("role")
        if role == "developer":
            role = m["role"] = "system"
        if role in ("system", "assistant", "tool", "user"):
            m["content"] = _text(m.get("content"))
        if role == "assistant":
            if m.get("reasoning") and not m.get("reasoning_content"):
                m["reasoning_content"] = m["reasoning"]
            if not m.get("tool_calls"):
                m.pop("tool_calls", None)
        out.append(m)
    if tools:
        if not out or out[0].get("role") != "system":
            out.insert(0, {"role": "system", "content": ""})
        out[0]["tools"] = tools
    return out


class Stream(object):
    """Splits the completion text into reasoning, content and the DSML tool-call block as it grows; text that could
    be the start of a marker (</think>, the tool-call block, a stop string) is held back until it is decided."""

    def __init__(self, enc, thinking, stops):
        self.mark = "\n\n<" + enc.dsml_token + enc.tool_calls_block_name
        self.mode = "think" if thinking else "content"
        self.stops = [s for s in stops if s]
        self.text = ""
        self.i = 0                                      # emitted up to here
        self.stopped = False                            # a stop string was found

    @staticmethod
    def _hold(s, keys):
        """length of the longest tail of s that is a proper prefix of one of keys"""
        h = 0
        for k in keys:
            for n in range(min(len(k) - 1, len(s)), h, -1):
                if s.endswith(k[:n]):
                    h = n
                    break
        return h

    def feed(self, piece, final=False, cut=False):
        """add text; returns [(kind, text)] to emit, kind "reasoning" or "content". final: the reply is over, held
        text goes out; with cut (the output limit ended it) the start of the tool-call mark is still withheld."""
        self.text += piece
        out = []
        while True:
            rest = self.text[self.i:]
            if self.mode == "think":
                j = rest.find("</think>")
                if j >= 0:
                    if j:
                        out.append(("reasoning", rest[:j]))
                    self.i += j + len("</think>")
                    self.mode = "content"
                    continue
                n = len(rest) if final else len(rest) - self._hold(rest, ["</think>"])
                if n > 0:
                    out.append(("reasoning", rest[:n]))
                    self.i += n
                return out
            if self.mode == "content":
                hits = [(rest.find(k), k) for k in [self.mark] + self.stops]
                hits = [(j, k) for j, k in hits if j >= 0]
                if hits:
                    j, k = min(hits)
                    if j:
                        out.append(("content", rest[:j]))
                    self.i += j
                    if k == self.mark:
                        self.mode = "tools"
                    else:
                        self.stopped = True
                        self.mode = "done"
                    return out
                keys = ([self.mark] if cut else []) if final else [self.mark] + self.stops
                n = len(rest) - self._hold(rest, keys)
                if n > 0:
                    out.append(("content", rest[:n]))
                    self.i += n
            return out


_PARAM_HEAD = re.compile(r' name="(.*?)" string="(true|false)">', re.S)
_CALL_HEAD = re.compile(r'\s*name="(.*?)">\n', re.S)


def truncated_tool_calls(enc, block):
    """The tool calls of a DSML block that the output limit cut off (block: the text from the tool-call mark on).
    Like OpenAI's answer to a call cut by max_tokens: complete calls as usual, and the call being written with its
    name and the start of its arguments JSON (never closed, so it does not parse; a client must not run it). A call
    whose name is not complete yet is left out. No DSML markup ever reaches the result."""
    d = enc.dsml_token
    ctag = getattr(enc, "tool_call_tag_name", " invoke")
    ptag = getattr(enc, "tool_parameter_tag_name", " parameter")
    c_open, c_close = "<%s%s" % (d, ctag), "</%s%s>" % (d, ctag)
    p_open, p_close = "<%s%s" % (d, ptag), "</%s%s>" % (d, ptag)
    js = lambda v: json.dumps(v, ensure_ascii=False)  # noqa: E731  (encoding.py's to_json)
    calls, pos = [], 0
    while True:
        i = block.find(c_open, pos)
        if i < 0:
            break
        m = _CALL_HEAD.match(block, i + len(c_open))
        if not m:
            break                                       # the name is not complete: no call
        parts, tail, closed, pos = [], None, False, m.end()
        while True:
            j, k = block.find(p_open, pos), block.find(c_close, pos)
            if k >= 0 and (j < 0 or k < j):
                closed, pos = True, k + len(c_close)
                break
            h = _PARAM_HEAD.match(block, j + len(p_open)) if j >= 0 else None
            if not h:
                break                                   # cut between parameters or inside a parameter's header
            e = block.find(p_close, h.end())
            v = block[h.end():] if e < 0 else block[h.end():e]
            if e < 0:                                   # cut inside the value
                v = v[:len(v) - Stream._hold(v, [p_close])]
                tail = js(h.group(1)) + ": " + (js(v)[:-1] if h.group(2) == "true" else v)
                break
            parts.append(js(h.group(1)) + ": " + (js(v) if h.group(2) == "true" else v))
            pos = e + len(p_close)
        args = "{" + ", ".join(parts + ([tail] if tail is not None else [])) + ("}" if closed else "")
        name = m.group(1).partition("::")[2] or m.group(1)
        calls.append({"type": "function", "function": {"name": name, "arguments": args}})
        if not closed:
            break
    return calls


class Engine(object):
    def __init__(self, a):
        self.a = a
        self.enc = load_encoding(a.encoding)
        self.model = dsv41.Model(a.model, ctx=a.ctx, tmax=a.tmax)
        self.model.adaptive_prefill = a.adaptive_prefill
        if a.dspark:
            self.model.dspark_load(a.dspark)
        self.lock = Gate()                              # one request at a time, chat before background
        self.yields = 0                                 # background requests that yielded to a chat request
        self.slot_keys = []                             # RAM slots (--slots), the oldest first
        self.state = {"busy": False}
        self.last = {}
        self.cal = a.cal
        self._experts = None
        self.reqdir = os.path.join(a.cache_dir, "last-requests") if a.cache_dir else None
        self._turn_file = None                          # (tokens, path, key) of the last turn saved (after_turn)
        self._repeat_dspark = bool(a.dspark and os.environ.get("KINDI_DSV_REPEAT_DSPARK", "1") == "1")
        self._repeat_logits = (os.environ.get("KINDI_DSV_REPEAT_LOGITS", "1") == "1"
                               and not a.no_prompt_cache and (not a.dspark or self._repeat_dspark))
        self._prompt_logits = None

    def experts_info(self):
        """for /health: where the routed experts are (mmap: the page cache; stream: the RAM cache of KINDI_XS_GB),
        the expert cards and the auto-calibration's decision (dsv41_xcal). Made once: none of it changes later."""
        if getattr(self, "_experts", None) is None:
            M = self.model
            devs = os.environ.get("KINDI_DSV_GPU2_DEVS", "")
            x = getattr(M, "xcal", None)
            self._experts = {
                "mode": getattr(M, "expert_mode", os.environ.get("KINDI_DSV_EXPERTS", "mmap")),
                "cache_gb": float(os.environ["KINDI_XS_GB"]) if os.environ.get("KINDI_XS_GB") else None,
                "main_card": os.environ.get("KINDI_DSV_GPU") not in (None, "", "0"),
                "cards": [int(d) for d in devs.split(",") if d.strip().isdigit()],
                "calibration": None if not x else {
                    "max_pairs": x.get("maxp"), "adaptive": bool(x.get("adapt")), "source": x.get("source"),
                    "measured": x.get("measured"), "reasons": x.get("reasons")}}
        return self._experts

    def card_info(self):
        """for /health: the main card (CUDA device 0 of this process) and its telemetry, as the plain server sends
        them; {} for a CPU-only run or without a CUDA driver"""
        if getattr(self, "_card_pci", None) is None:
            self._card_pci = ""
            if os.environ.get("KINDI_DSV_GPU") not in (None, "", "0"):
                from . import gputel
                self._card_pci = gputel.cuda_pci(0) or ""
        if not self._card_pci:
            return {}
        from . import gputel
        return dict({"gpu_pci": self._card_pci}, **gputel.for_card(self._card_pci))

    def expert_io(self):
        """for /health, live: the expert store's counters (stream mode) and the expert cards' share of the pairs"""
        try:
            import ctypes

            from .dsv41 import lib
            L = lib()
            out = {}
            c = (ctypes.c_longlong * 2)()
            if hasattr(L, "dsv_xc_counts"):
                L.dsv_xc_counts(c)
                out["card_pairs_pct"] = round(100.0 * c[0] / c[1], 1) if c[1] else None
            n, d, e = (ctypes.c_longlong * 16)(), (ctypes.c_double * 2)(), (ctypes.c_double * 15)()
            if hasattr(L, "dsv_xs_stats") and L.dsv_xs_stats(n, d, e) == 0:
                out.update({"uses": n[0], "ram_hit_pct": round(100.0 * n[1] / n[0], 1) if n[0] else None,
                            "prefetch_started": n[6], "prefetch_used": n[2], "prefetch_unused": n[7],
                            "read_gb": round(e[14], 2), "drive_gbs_busy": round(e[11], 2), "iops_busy": round(e[12]),
                            "queue_depth": round(e[10], 1), "queue_depth_max": int(e[9]), "busy_s": round(e[13], 1),
                            "read_sizes": {k: int(v) for k, v in zip(("<64K", "<256K", "<1M", "<4M", "<16M", "<64M",
                                                                       "<256M", ">=256M"), e[:8], strict=False) if v},
                            "slots": n[13], "pinned": n[14], "resident": n[15]})
            return out
        except Exception as ex:          # telemetry must never break /health
            return {"error": repr(ex)}

    @property
    def waiting(self):
        """requests waiting for the engine (a warm-up and a turn save yield to them)"""
        return self.lock.waiting()

    def tokens(self, req, prepared=None):
        """the prompt ids of a request; also sets the shared-prefix marks that prefill() uses (engine lock held)"""
        ids, think, self.pre, self.stable, head = self._render(req, meta=True) if prepared is None else prepared
        if head is not None:
            self.head = head
        return ids, think

    def count(self, req):
        """the prompt ids of a request, with no side effects (no lock needed: the token count, the dry run and the
        context check before a request waits for the engine)"""
        return self._render(req, meta=False)[0]

    def _render(self, req, meta=True):
        tools = req.get("tools") or None
        ctk = req.get("chat_template_kwargs") or {}
        effort = req.get("reasoning_effort")
        think = ctk.get("enable_thinking", ctk.get("thinking", req.get("enable_thinking")))
        if isinstance(req.get("thinking"), dict):
            think = req["thinking"].get("type") == "enabled"
        if think is None:
            think = effort not in (None, "none")
        if isinstance(effort, str):
            effort = EFFORT.get(effort, "high")
        msgs = to_encoding(req.get("messages") or [], tools)
        mode = "thinking" if think else "chat"
        kw = dict(thinking_mode=mode, reasoning_effort=effort if think else None)
        kw["keep"] = bool(req.get("kindi_keep_system_tail"))
        prompt, cut = self._encode(msgs, **kw)
        ids = self.model.tok.encode(prompt)
        pre = 0                                         # the shared system + tools prefix (see prefill)
        stable = 0                                      # the same without the per-session tail
        head = None
        if meta and self.a.cache_dir and msgs and msgs[0].get("role") == "system" and len(msgs) > 1:
            head = self._common(self.model.tok.encode(self._encode(msgs[:1], **kw)[0]), ids, cut=False)
            u = (self.model.chunk_unit if os.environ.get("KINDI_DSV_RESUME_ALIGN", "0") == "1" else self.a.tmax)   # (a multiple of the full read's chunk span)
            pre = head - head % u
            if cut:
                stable = min(pre, self._common(self.model.tok.encode(prompt[:cut]), ids))
        return ids, bool(think), pre, stable, head

    def _common(self, head, ids, cut=True):
        c, n = 0, min(len(head), len(ids) - 1)
        while c < n and head[c] == ids[c]:
            c += 1
        u = (self.model.chunk_unit if os.environ.get("KINDI_DSV_RESUME_ALIGN", "0") == "1" else self.a.tmax)
        return c - c % u if cut else c

    def _encode(self, msgs, keep=False, **kw):
        """encode_messages, with the per-session tail of the system prompt (SYSTEM_TAIL) moved after the tool
        schemas, so the schemas stay in the prefix that sessions share. Returns (prompt, where the tail starts or 0)."""
        s0 = msgs[0] if msgs else {}
        c = s0.get("content") or ""
        k = c.rfind(SYSTEM_TAIL) if s0.get("role") == "system" and s0.get("tools") else -1
        if keep or self.a.keep_system_tail or k < 0 or len(c) - k > SYSTEM_TAIL_MAX:
            return self.enc.encode_messages(msgs, **kw), 0
        tail = c[k:]
        moved = [dict(s0, content=c[:k])] + list(msgs[1:])
        prompt = self.enc.encode_messages(moved, **kw)
        schemas = self.enc.render_tools(self.enc.tools_from_openai_format(s0["tools"]))
        j = prompt.find(schemas)
        if j < 0:
            return self.enc.encode_messages(msgs, **kw), 0
        j += len(schemas)
        return prompt[:j] + tail + prompt[j:], j

    def _think_cut(self, ids):
        """in thinking mode: the position just before the generation prompt's "<think>" (even). The next prompt
        renders this turn as "</think>answer", so the state there is the one that a later prompt starts with."""
        try:
            th = list(self.model.tok.encode(getattr(self.enc, "thinking_start_token", "<think>")))
        except Exception:  # noqa: BLE001
            return None
        if not th or list(ids[-len(th):]) != th:
            return None
        cut = len(ids) - len(th)
        return cut - cut % 2

    def _slot_save(self, cd):
        """save on evict into a RAM slot (--slots N in --slot-dir, a tmpfs): the state is written there, the disk
        cache gets a link to it (so the normal lookup finds it), and the oldest slot goes when there are more
        than N. A conversation that comes back loads from RAM, with no disk write for the switch."""
        M, sd = self.model, self.a.slot_dir
        n = M.checkpoint_save(sd)
        key = M._ckpt_key(M.hist[:n])
        link = os.path.join(cd, "%s.kds" % key)
        if not os.path.exists(link):
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(os.path.join(sd, "%s.kds" % key), link)
            with open(os.path.join(cd, "index.jsonl"), "a") as f:
                f.write(json.dumps({"n": n, "key": key}) + chr(10))
        if key in self.slot_keys:
            self.slot_keys.remove(key)
        self.slot_keys.append(key)
        while len(self.slot_keys) > self.a.slots:
            old = self.slot_keys.pop(0)
            for p in (os.path.join(sd, "%s.kds" % old), os.path.join(cd, "%s.kds" % old)):
                try:
                    os.remove(p)
                except OSError:
                    pass
        return n

    def prefill(self, ids, think=False):
        """For an exact repeat, reuse the live prompt's logits and rewind its intact KV rows."""
        if not self._repeat_logits:
            return self._read_prompt(ids, think)
        M, n = self.model, len(ids)
        saved = self._prompt_logits
        repeat_dspark = getattr(self, "_repeat_dspark", False)
        if saved is not None and saved[0] == ids and saved[1] == think and M.hist[:n] == ids:
            if repeat_dspark:
                M.restore_ring(n, saved[3])
                return saved[2].copy(), 0
            if M.can_rewind(n):
                M.rewind(n)
                return saved[2].copy(), 0
        self._prompt_logits = None
        logits, computed = self._read_prompt(ids, think)
        if n and n % 2 == 0:
            ring = M.capture_ring() if repeat_dspark else None
            if ring is not None or not repeat_dspark:
                self._prompt_logits = list(ids), think, logits.copy(), ring
        return logits, computed

    def _read_prompt(self, ids, think=False):
        """prompt cache + disk checkpoint; returns (logits of the last token, tokens computed)"""
        M, cd = self.model, self.a.cache_dir
        if self.a.no_prompt_cache:
            M.reset()
            return M.forward(ids), len(ids)
        if cd and M.pos >= self.a.ckpt_min:
            # save on evict: a request that cannot reuse the state in memory (another client, a branch, a
            # rewritten history) would overwrite it, so the state goes to disk (or a RAM slot) first and the
            # previous conversation resumes from there instead of computing its prompt again
            c, n = 0, min(len(ids), M.pos)
            while c < n and ids[c] == M.hist[c]:
                c += 1
            if c < M.pos - self.a.tmax:
                try:
                    if self.a.slots > 0:
                        self._slot_save(cd)
                    else:
                        M.checkpoint_save(cd)
                        self._trim(cd)
                except (OSError, RuntimeError) as e:
                    _log("save on evict failed: %s" % e)
        extra = 0
        pre = getattr(self, "pre", 0)
        if cd and pre >= self.a.ckpt_min:
            # saved states at the end of the part shared with earlier sessions' prefixes and at the end of this
            # prefix, computed in that order (each a multiple of tmax, so the chunks match a full prefill's)
            pts = sorted(set(p for p in (self._shared(ids, pre, cd), getattr(self, "stable", 0), pre)
                             if p >= self.a.ckpt_min))
            for p in pts:
                if M.checkpoint_lookup(ids[:p + 1], cd)[0] < p:
                    _, k = M.prefill_cached(ids[:p], cd)
                    extra += k
                    M.checkpoint_save(cd)
                    self._trim(cd)
            self._remember(ids[:pre], cd)
        # thinking mode (0.6.0): the state just before "<think>" is saved after any prompt of --turn-min new tokens
        # (the end of a thinking reply is never a start of the next prompt, so the save after the turn skips it)
        cut = self._think_cut(ids) if think and self.a.turn_min > 0 else None
        least = self.a.turn_min if cut else self.a.ckpt_min
        if not cd or len(ids) < least + 2:
            lg, n = M.prefill_cached(ids)
            return lg, n + extra
        m = cut if cut else len(ids) - 1
        m -= m % 2
        lg, n = M.prefill_cached(ids[:m], cd)
        if n >= least:
            M.checkpoint_save(cd)
            self._trim(cd)
        return M.forward(ids[m:]), extra + n + len(ids) - m

    def _shared(self, ids, pre, cd):
        """the longest common prefix of ids[:pre] with an earlier session's prefix, cut at a multiple of tmax"""
        best = 0
        for q in self._prefixes(cd):
            c, n = 0, min(pre, len(q))
            while c < n and q[c] == ids[c]:
                c += 1
            u = (self.model.chunk_unit if os.environ.get("KINDI_DSV_RESUME_ALIGN", "0") == "1" else self.a.tmax)
            best = max(best, c - c % u)
        return best

    def _prefixes(self, cd):
        try:
            return load_json(os.path.join(cd, "prefixes.json"))
        except (OSError, ValueError):
            return []

    def _remember(self, toks, cd, keep=8):
        ps = [q for q in self._prefixes(cd) if q != list(toks)][-(keep - 1):] + [list(toks)]
        with open(os.path.join(cd, "prefixes.json.tmp"), "w") as f:
            json.dump(ps, f)
        os.replace(os.path.join(cd, "prefixes.json.tmp"), os.path.join(cd, "prefixes.json"))

    def _trim(self, cd):
        # regular files only: a RAM slot is a link into --slot-dir (its own count limit applies, see _slot_save)
        fs = sorted((os.path.getmtime(os.path.join(cd, f)), os.path.join(cd, f)) for f in os.listdir(cd)
                    if f.endswith(".kds") and not os.path.islink(os.path.join(cd, f)))
        total = sum(os.path.getsize(f) for _, f in fs)
        cap = self.a.cache_gb * 2**30
        for _, f in fs[:-1]:
            if total <= cap:
                break
            total -= os.path.getsize(f)
            os.remove(f)

    def _store(self, req):
        """keep the last request body of each agent platform (the "Platform: x" line of the system prompt), so
        warm() can put that conversation back in memory after a restart"""
        ms = req.get("messages") or []
        if not self.reqdir or not ms or ms[0].get("role") not in ("system", "developer"):
            return
        m = re.search(r"\nPlatform: ([A-Za-z0-9_-]+)", _text(ms[0].get("content")))
        if not m:
            return
        try:
            os.makedirs(self.reqdir, exist_ok=True)
            f = os.path.join(self.reqdir, m.group(1) + ".json")
            with open(f + ".tmp", "w") as fh:
                json.dump(req, fh)
            os.replace(f + ".tmp", f)
        except OSError as e:
            _log("request store failed: %s" % e)

    def warm_fresh(self, platform, system=None, tools=None):
        """the prefix a NEW session of this platform starts with (system prompt + tool schemas + the per-session
        tail), computed and saved to disk, so a new session computes only its first message. system: the prompt
        as the agent would build it now (the agent side builds it with its own prompt builder); the session-context block that the
        agent's gateway appends after it, and the tools, come from the last stored request of the platform."""
        f = os.path.join(self.reqdir or "", "%s.json" % platform)
        s0, stools = None, None
        if self.reqdir and os.path.isfile(f):
            b = load_json(f)
            s0, stools = _text((b.get("messages") or [{}])[0].get("content")), b.get("tools")
        tools = stools or tools
        if system and s0:
            k = s0.find("\n\n## Current Session Context")
            if k >= 0 and "## Current Session Context" not in system:
                system += s0[k:]
        system = system or s0
        if not system or not tools:
            return {"fresh": platform, "status": "nothing to build from"}
        t0 = time.time()
        ids, _ = self.tokens({"messages": [{"role": "system", "content": system}, {"role": "user", "content": "."}],
                              "tools": tools})
        M, cd = self.model, self.a.cache_dir
        k = self.head - self.head % 2
        computed = 0
        status = "warmed"
        M.cancel = self._someone_waiting
        try:
            for p in sorted(set(x for x in (self.stable, k) if x >= self.a.ckpt_min)):
                if M.checkpoint_lookup(ids[:p + 1], cd)[0] < p:
                    _, n = M.prefill_cached(ids[:p], cd)
                    computed += n
                    M.checkpoint_save(cd)
        except dsv41.Cancelled:
            status = "yielded to a request"
            self._save_quiet()
        finally:
            M.cancel = None
        if status == "warmed" and not computed:
            status = "already saved"
        r = {"fresh": platform, "status": status, "prefix": k,
             "computed": computed, "seconds": round(time.time() - t0, 2), "built": bool(system is not s0)}
        _log(json.dumps(r))
        return r

    def _someone_waiting(self):
        return self.waiting > 0

    def _save_quiet(self):
        try:
            if self.a.cache_dir and self.model.pos >= self.a.ckpt_min:
                self.model.checkpoint_save(self.a.cache_dir)
        except (OSError, RuntimeError):
            pass

    def warm(self, platform):
        """compute the last stored request of a platform into the caches (no answer); a no-op when the state in
        memory already holds it. Returns the counters."""
        f = os.path.join(self.reqdir or "", "%s.json" % platform)
        if not self.reqdir or not os.path.isfile(f):
            return {"warm": platform, "status": "no stored request"}
        t0 = time.time()
        ids, _ = self.tokens(load_json(f))
        M = self.model
        n = len(ids) - 1
        if M.pos >= n and list(M.hist[:n]) == list(ids[:n]):
            computed, status = 0, "already in memory"
        else:
            M.cancel = self._someone_waiting
            try:
                _, computed = self.prefill(ids)
                status = "warmed"
            except dsv41.Cancelled:
                computed, status = M.pos, "yielded to a request"
                self._save_quiet()
            finally:
                M.cancel = None
        r = {"warm": platform, "status": status, "prompt": len(ids), "computed": computed,
             "seconds": round(time.time() - t0, 2), "stored": time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(f)))}
        _log(json.dumps(r))
        return r

    def run(self, req, emit, gone=None, preempt=None, prepared=None):
        """one completion; emit(kind, data) gets ("reasoning"|"content", text) while it runs and returns True when
        the client is gone; gone() says whether the client disconnected (checked between prompt chunks and decode
        steps: the work stops, the state is saved and the slot is free). preempt(): a background request stops
        between prompt chunks when it is true (a chat request waits); dsv41.Cancelled is raised, the state is
        saved. Returns the result dict."""
        if gone is not None and gone():
            raise dsv41.Cancelled("client gone before the start")
        if self.a.dump:                                 # the request bodies, for replay tests
            os.makedirs(self.a.dump, exist_ok=True)
            with open(os.path.join(self.a.dump, "%s-%s.json" % (time.strftime("%Y%m%d-%H%M%S"), uuid.uuid4().hex[:6])), "w") as f:
                json.dump(req, f)
        self._store(req)
        ids, think = self.tokens(req, prepared)
        self._last_think = think
        M, enc = self.model, self.enc
        room = M.ctx - len(ids) - RESERVE
        if room < 1:
            raise ContextOverflow(len(ids), M.ctx)
        maxn = int(req.get("max_completion_tokens") or req.get("max_tokens") or self.a.max_tokens or room)
        maxn = max(1, min(maxn, room))
        self.state.update(prompt=len(ids), computed=0, generated=0, phase="reading prompt", start_pos=None)
        stops = req.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        st = Stream(enc, think, stops)
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        gen = []
        t0 = time.time()
        if preempt is not None:
            M.cancel = lambda: bool((gone is not None and gone()) or preempt())
        else:
            M.cancel = gone
        try:
            lg, computed = self.prefill(ids, think)
        except dsv41.Cancelled:
            self._save_after_cancel(len(ids), t0)
            raise
        finally:
            M.cancel = None
        t1 = time.time()
        self.state.update(prompt=len(ids), computed=computed, prefill_s=round(t1 - t0, 2), generated=0,
                          phase="generating")
        client_gone = gone
        gone = [False]
        got = {"reasoning": [], "content": []}
        emit0 = emit

        def emit(kind, s):
            got[kind].append(s)
            return emit0(kind, s)

        looped = [False]

        def on_tokens(toks):
            n0 = len(gen)
            gen.extend(toks)
            self.state["generated"] = len(gen)
            piece = "".join(dec.decode(M.tok.decode_bytes(t)) for t in toks if t != M.eos)
            for kind, s in st.feed(piece):
                if emit(kind, s):
                    gone[0] = True
            if client_gone is not None and client_gone():
                gone[0] = True
            # the repeat guard: a reply caught in a loop stops (checked every 16 tokens)
            if self.a.repeat_stop and len(gen) // 16 > n0 // 16 and _looping(gen):
                looped[0] = True
                _log("stopped a repeating loop after %d tokens" % len(gen))
            return gone[0] or st.stopped or looped[0]
        stats = {}
        g = lambda k, d: d if req.get(k) is None else req.get(k)  # noqa: E731
        temp = float(g("temperature", self.a.temperature)) if self.a.sampling == "auto" else 0.0
        samp = dict(temperature=temp, top_p=float(g("top_p", 1.0)), top_k=int(g("top_k", 0)),
                    min_p=float(g("min_p", 0.0)))
        import numpy as np
        seed = req.get("seed")
        rng = np.random.RandomState(seed if seed is not None else int(time.time() * 1000) % 2 ** 31)
        spark = getattr(M, "dspark", False)
        if spark and temp > 0 and not _accepts(M.generate_dspark, "temperature"):
            spark = False                               # no DSpark rejection sampling in this engine: plain sampling
        if spark:
            kw = dict(samp, rng=rng) if temp > 0 else {}
            width = getattr(self.a, "dspark_verify_width", None)
            if width is not None:
                kw.update(kmax=width - 1, conf_min=float("-inf"))
            M.generate_dspark(None, maxn, lg=lg, on_tokens=on_tokens, auto=width is None, cal=self.cal, stats=stats, **kw)
        elif temp > 0:
            self._sampled(lg, maxn, on_tokens, rng, **samp)
        else:
            self._greedy(lg, maxn, on_tokens)
        stats["sampled"] = temp > 0
        stats["dspark"] = bool(spark)
        t2 = time.time()
        eos = bool(gen) and gen[-1] == M.eos
        cut = not eos and not st.stopped
        end = "" if cut else dec.decode(b"", final=True)    # cut inside a character: no U+FFFD
        for kind, s in st.feed(end, final=st.mode != "tools", cut=cut):
            emit(kind, s)
        msg = {"role": "assistant", "content": "".join(got["content"]), "reasoning_content": "".join(got["reasoning"]),
               "tool_calls": []}
        finish = "stop" if ((eos or st.stopped) and not looped[0]) else "length"
        if st.mode == "tools" and cut:                  # the output limit (or the repeat guard) cut the tool calls
            msg["tool_calls"] = truncated_tool_calls(enc, st.text[st.i:])
            for tc in msg["tool_calls"]:
                tc["id"] = "call_" + uuid.uuid4().hex[:24]
            _log("tool calls cut off after %d tokens: %d returned, finish length" % (len(gen), len(msg["tool_calls"])))
        elif st.mode == "tools":
            try:
                full = st.text + (enc.eos_token if eos else "")
                msg = enc.parse_message_from_completion_text(full, thinking_mode="thinking" if think else "chat")
                for tc in msg["tool_calls"]:
                    tc["id"] = "call_" + uuid.uuid4().hex[:24]
                finish = "tool_calls" if msg["tool_calls"] else finish
            except Exception as e:                       # malformed DSML: give the text back as content
                _log("tool-call parse failed:", repr(e)[:200])
                tail = st.text[st.i:]
                emit("content", tail)
                msg = {"role": "assistant", "content": "".join(got["content"]),
                       "reasoning_content": "".join(got["reasoning"]), "tool_calls": []}
        res = {"ids": ids, "gen": gen, "computed": computed, "finish": finish, "msg": msg, "think": think,
               "text": st.text, "prefill_s": t1 - t0, "decode_s": t2 - t1, "stats": stats}
        self.last = {"prompt": len(ids), "computed": computed, "prefill_s": round(t1 - t0, 2),
                     "prefill_tok_s": round(computed / max(t1 - t0, 1e-9), 1), "generated": len(gen),
                     "decode_tok_s": round(len(gen) / max(t2 - t1, 1e-9), 2), "finish": finish,
                     "accepted": stats.get("accepted"), "drafted": stats.get("drafted"), "steps": stats.get("steps"),
                     "dspark": stats["dspark"], "sampled": stats["sampled"], "loop_stopped": looped[0]}
        _log(json.dumps(self.last))
        return res

    def _sampled(self, lg, n, on_tokens, rng, temperature, top_p=1.0, top_k=0, min_p=0.0):
        """plain sampled decoding (no drafts): the same distribution as the engine's DSpark sampling"""
        dist = getattr(dsv41, "distribution", None) or _distribution
        for _ in range(n):
            d = dist(lg, temperature, top_p, top_k, min_p)
            idx, p = d if isinstance(d, tuple) else (np.arange(len(d)), d)   # engine: p over the vocabulary
            y = int(idx[rng.choice(len(idx), p=p)])
            if on_tokens([y]) or y == self.model.eos:
                break
            lg = self.model.forward([y])

    def drafting(self):
        """speculative drafting, for /health (Kindi Bridge shows it)"""
        M, last = self.model, self.last or {}
        on = bool(getattr(M, "dspark", False))
        out = {"enabled": on, "method": "dspark" if on else None, "drafter": "DSpark" if on else None,
               "sampling": _accepts(M.generate_dspark, "temperature") if on else None, "last": None}
        if last.get("drafted"):
            out["last"] = {"steps": last.get("steps"), "drafted": last["drafted"], "accepted": last.get("accepted", 0),
                           "acceptance": round((last.get("accepted") or 0) / float(last["drafted"]), 3)}
        return out

    def progress(self):
        """the request being served: phase, the prompt read so far (the model position), generated"""
        s = self.state
        if not s.get("busy"):
            return None
        out = {"phase": s.get("phase", "starting"), "prompt_tokens": s.get("prompt", 0),
               "generated": s.get("generated", 0)}
        if out["phase"] == "reading prompt":
            out["read"] = min(self.model.pos, s.get("prompt", 0))
        return out

    def after_turn(self):
        """after an answer has been sent: save the state at the end of the turn to disk, in the background. Earlier
        only a prompt that computed --ckpt-min or more new tokens was saved, so after a restart a short turn
        started again from an older state. The save yields: it does not start while a request waits for the
        engine (the state stays in memory for that request), and a request that comes during the save waits only
        for this one save."""
        if not self.a.cache_dir or self.a.no_prompt_cache or self.a.turn_min <= 0:
            return
        if getattr(self, "_last_think", False):
            # thinking mode: the next prompt renders this turn as "</think>answer" without the reasoning, so the
            # state at the end of the reply is never a start of it (the useful state, just before "<think>", is
            # gone once the reply is longer than the --tmax window). Chat mode renders the reply as generated.
            return
        threading.Thread(target=self._turn_save, daemon=True, name="dsv-turn-save").start()

    def _turn_save(self):
        time.sleep(0.05)                                # the next request of a fast client gets the engine first
        if self.waiting or not self.lock.acquire(blocking=False):
            return
        try:
            M, cd = self.model, self.a.cache_dir
            n = M.pos - M.pos % 2
            if n < self.a.turn_min or os.path.exists(os.path.join(cd, "%s.kds" % M._ckpt_key(M.hist[:n]))):
                return
            t0 = time.time()
            self.state.update(saving=True)
            if self.a.slots > 0:
                # RAM slots: the turn's state goes to RAM, not to the disk (a state is about 400 MB); the newest
                # --slots conversations stay there, and the state in memory goes to the disk on stop (SIGTERM)
                self._slot_save(cd)
                _log(json.dumps({"turn_saved": n, "slot": True, "seconds": round(time.time() - t0, 2)}))
                return
            M.checkpoint_save(cd)
            path = os.path.join(cd, "%s.kds" % M._ckpt_key(M.hist[:n]))
            # the previous turn of this conversation is a prefix of this one: its file is not needed any more
            prev = self._turn_file
            if prev and prev[0] < n and prev[2] == M._ckpt_key(M.hist[:prev[0]]) and prev[1] != path:
                try:
                    os.remove(prev[1])
                except OSError:
                    pass
            self._turn_file = (n, path, M._ckpt_key(M.hist[:n]))
            self._trim(cd)
            _log(json.dumps({"turn_saved": n, "seconds": round(time.time() - t0, 2)}))
        except Exception as e:  # noqa: BLE001 - saving is a convenience; serving goes on
            _log("turn save failed: %r" % e)
        finally:
            self.state.update(saving=False)
            self.lock.release()

    def _save_after_cancel(self, prompt, t0):
        M, cd = self.model, self.a.cache_dir
        saved = 0
        try:
            if cd and M.pos >= self.a.ckpt_min:
                saved = M.checkpoint_save(cd)
        except (OSError, RuntimeError) as e:
            _log("save after cancel failed: %s" % e)
        _log(json.dumps({"cancelled": "client gone", "prompt": prompt, "at": M.pos, "saved": saved,
                         "seconds": round(time.time() - t0, 2)}))

    def _greedy(self, lg, n, on_tokens):
        import numpy as np
        for _ in range(n):
            y = int(np.argmax(lg))
            if on_tokens([y]) or y == self.model.eos:
                break
            lg = self.model.forward([y])


class _Held(object):
    """releases an already acquired lock on exit"""
    def __init__(self, lock):
        self.lock = lock

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.lock.release()


def make_handler(E):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _json(self, code, obj, headers=None):
            b = json.dumps(obj).encode()
            if getattr(self, "_body_error", False):
                self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            # A body error can leave unread request bytes in rfile; tell the client not to reuse
            # the connection instead of letting the next request parse those bytes.
            if getattr(self, "close_connection", False):
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b)
            if getattr(self, "_body_error", False):
                self._close_body_error()

        def _err(self, code, msg, typ="invalid_request_error", param=None):
            error = {"message": msg, "type": typ, "code": typ}
            if param is not None:
                error["param"] = param
            self._json(code, {"error": error})

        def _busy(self):
            """One 429 for a queue rejection; never called after an early 200/SSE header."""
            return self._json(429, {"error": {"message": "server busy; retry shortly",
                                                "type": "rate_limit_error",
                                                "code": "rate_limit_error"}},
                              {"Retry-After": "1"})

        def _overflow(self, e):
            self._json(400, {"error": {"message": str(e), "type": "invalid_request_error", "param": "messages",
                                       "code": "context_length_exceeded"}})

        def _body(self):
            try:
                return read_json_body(self.headers, self.rfile)
            except Exception:
                self._body_error = True
                raise

        def _close_body_error(self):
            """Half-close after the error, then discard a bounded prefix before the socket closes.

            A plain close with the refused body still in the receive buffer can reset the
            connection before the client reads the 413/400. SHUT_WR delivers the response first;
            draining what the peer already sent (including a pipelined next request) makes the
            final close orderly without trusting a declared length that is over the cap.
            """
            try:
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_WR)
            except (AttributeError, OSError):
                return
            limit = CLOSE_DRAIN_BYTES
            try:
                self.connection.settimeout(0.1)
            except (AttributeError, OSError):
                return
            while limit > 0:
                try:
                    chunk = self.rfile.read1(min(65536, limit))
                except (AttributeError, OSError, ValueError):
                    break
                if not chunk:
                    break
                limit -= len(chunk)

        def _tokenize(self):
            try:
                req = self._body()
            except BodyTooLarge as e:
                self.close_connection = True
                return self._err(413, str(e), "request_too_large")
            except MissingLength as e:
                self.close_connection = True
                return self._err(411, str(e), "length_required")
            except Exception:
                self.close_connection = True
                return self._err(400, "invalid JSON")
            if not isinstance(req, dict):
                return self._err(400, "the body must be a JSON object")
            if req.get("messages") is not None:
                try:
                    validate_request(req)      # messages/tools shape and settings, before E.count()
                except ValueError as e:
                    return self._err(400, str(e), param=getattr(e, "param", None))
                try:   # #38: tool_choice and response_format are honoured or refused with a 400, never ignored
                    from .oai import RequestError, check
                    req["tools"], _ = check(req, can_force=False)
                except RequestError as e:
                    return self._err(400, str(e))
            ctx = E.model.ctx
            if req.get("messages") is not None:   # a chat request: the whole prompt, as the chat endpoint builds it
                ids = E.count(req)
            else:
                text = req.get("content", req.get("prompt"))
                if not isinstance(text, str):
                    return self._err(400, "send content (text) or messages")
                if len(text) > MAX_TOKENIZE_CHARS:
                    return self._err(400, CONTENT_TOO_LARGE)
                ids = list(E.model.tok.encode(text))
            out = {"count": len(ids), "max_model_len": ctx, "fits": len(ids) + RESERVE <= ctx}
            if req.get("return_tokens", True) is not False:
                out["tokens"] = [int(i) for i in ids]
            return self._json(200, out)

        def _detokenize(self):
            try:
                body = self._body()
            except BodyTooLarge as e:
                self.close_connection = True
                return self._err(413, str(e), "request_too_large")
            except MissingLength as e:
                self.close_connection = True
                return self._err(411, str(e), "length_required")
            except Exception:
                self.close_connection = True
                return self._err(400, "send tokens: a list of token ids")
            try:
                ids = token_ids(body.get("tokens") if isinstance(body, dict) else None)
            except ValueError as e:
                return self._err(400, str(e))
            vocab = getattr(getattr(E.model, "tok", None), "vocab", None)
            if vocab is not None:
                try:
                    n = len(vocab)
                except TypeError:
                    n = 0
                if n and any(i < 0 or i >= n for i in ids):
                    return self._err(400, "token id outside the vocabulary")
            try:
                text = b"".join(E.model.tok.decode_bytes(i) for i in ids).decode("utf-8", "replace")
            except (IndexError, KeyError, OverflowError, TypeError, ValueError):
                return self._err(400, "send decodable token ids")
            return self._json(200, {"prompt": text, "content": text})

        def _auth(self):
            if bearer_matches(self.headers.get("Authorization", ""), E.a.api_key):
                return True
            self._err(401, "invalid API key", "authentication_error")
            return False

        def do_GET(self):
            if self.path.rstrip("/") in ("/health", ""):
                # A probe needs liveness only. Queue depths, slot state and the expert I/O table are an
                # inventory of the host and the model, so a keyed server serves them only to an
                # authenticated caller; a keyless server keeps them local, as server.py does.
                if not health_is_detailed(getattr(E.a, "host", "127.0.0.1"), E.a.api_key,
                                          self.headers.get("Authorization", "")):
                    return self._json(200, {"status": "ok", "model": MODEL_ID})
                return self._json(200, {"status": "ok", "model": MODEL_ID, "state": E.state, "last": E.last,
                                        "ctx": E.model.ctx, "dspark": bool(getattr(E.model, "dspark", False)),
                                        "drafting": E.drafting(),
                                        "queue": {"chat": E.lock.wait[PRIO_CHAT],
                                                  "background": E.lock.wait[PRIO_BACKGROUND], "yields": E.yields},
                                        "slots": len(E.slot_keys), "experts": E.experts_info(),
                                        "expert_io": E.expert_io(), **E.card_info(), **_identity()})
            if not self._auth():
                return
            if self.path.rstrip("/") == "/v1/models":
                ctx = E.model.ctx
                return self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model",
                                        "created": 0, "owned_by": "kindi", "context_length": ctx,
                                        "max_model_len": ctx, "max_context_length": ctx, "meta": {"n_ctx": ctx}}]})
            self._err(404, "not found")

        def do_POST(self):
            if not self._auth():
                return
            if self.path.rstrip("/") == "/v1/kindi/warm":
                try:
                    body = self._body()
                except BodyTooLarge as e:
                    self.close_connection = True
                    return self._err(413, str(e), "request_too_large")
                except MissingLength as e:
                    self.close_connection = True
                    return self._err(411, str(e), "length_required")
                except Exception:
                    self.close_connection = True
                    return self._err(400, "invalid JSON")
                if not isinstance(body, dict):
                    return self._err(400, "the body must be a JSON object")
                pf = str(body.get("platform") or "telegram")
                if not platform_ok(pf):   # it names a file under reqdir: never a path
                    return self._err(400, "platform: letters, digits, '_' and '-' only",
                                     "invalid_request_error")
                try:
                    reservation = E.lock.reserve(prio=PRIO_CHAT, max_wait=MAX_WAITING)
                except QueueFull:
                    return self._busy()
                try:
                    reservation.wait(timeout=MAX_WAIT_S)
                except QueueTimeout:
                    return self._busy()
                try:
                    try:
                        E.state.update(busy=True, since=time.strftime("%H:%M:%S"))
                        try:
                            r = {}
                            if body.get("fresh"):
                                r["fresh"] = E.warm_fresh(pf, body.get("system"), body.get("tools"))
                            if body.get("session", True) and not E.waiting:
                                r.update(E.warm(pf))
                            elif body.get("session", True):
                                r.update({"warm": pf, "status": "skipped: a request is waiting"})
                        finally:
                            E.state.update(busy=False)
                    finally:
                        E.lock.release()
                    return self._json(200, r)
                except Exception as e:
                    _log("warm failed:", repr(e))   # the log keeps the detail; the client gets no repr()
                    return self._err(500, "warm failed: see the server log", "server_error")
            if self.path.rstrip("/") in ("/v1/tokenize", "/tokenize"):
                return self._tokenize()
            if self.path.rstrip("/") in ("/v1/detokenize", "/detokenize"):
                return self._detokenize()
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._err(404, "not found")
            try:
                req = self._body()
            except BodyTooLarge as e:
                self.close_connection = True
                return self._err(413, str(e), "request_too_large")
            except MissingLength as e:
                self.close_connection = True
                return self._err(411, str(e), "length_required")
            except Exception:
                self.close_connection = True
                return self._err(400, "invalid JSON")
            if not isinstance(req, dict):
                return self._err(400, "the body must be a JSON object")
            try:
                validate_request(req)
            except ValueError as e:
                return self._err(400, str(e))
            cid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            stream = bool(req.get("stream"))
            usage_in_stream = bool((req.get("stream_options") or {}).get("include_usage"))
            # every request is counted before it waits for the engine: a prompt that does not fit gets its HTTP 400
            # at once, and a dry run (dry_run: true) ends here with the exact prompt_tokens
            dry_run = req.get("dry_run") or req.get("kindi_dry_run")
            prepared = None
            try:
                # the real engine renders once for both the count and the run; a test double that
                # only implements count() still gets its prompt length
                if not dry_run and hasattr(E, "_render"):
                    prepared = E._render(req, meta=True)
                n = len(E.count(req) if prepared is None else prepared[0])
            except Exception as e:
                return self._err(400, "the request cannot be rendered: %s" % e)
            fits = n + RESERVE <= E.model.ctx
            if dry_run:
                return self._json(200, {"object": "kindi.prompt_count", "model": MODEL_ID, "fits": fits,
                                        "max_model_len": E.model.ctx,
                                        "usage": {"prompt_tokens": n, "completion_tokens": 0, "total_tokens": n}})
            if not fits:
                return self._overflow(ContextOverflow(n, E.model.ctx))
            keepalive = stream or bool(req.get("kindi_keepalive")) or \
                self.headers.get("X-Kindi-Keepalive", "") in ("1", "true")
            wlock = threading.Lock()                    # the ticker and the request thread both write
            mine = {"started": False, "done": False}

            def write(b):
                with wlock:
                    write_all(self.wfile, self.connection, b)

            def chunk(delta, finish=None, usage=None):
                c = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                     "choices": [] if usage is not None and delta is None else
                     [{"index": 0, "delta": delta, "finish_reason": finish}]}
                if usage is not None:
                    c["usage"] = usage
                write(b"data: " + json.dumps(c).encode() + b"\n\n")

            def ticker():
                """an SSE comment with the progress (a stream), or a space before the JSON (kindi_keepalive), every
                KEEPALIVE_S while nothing else goes out"""
                while not mine["done"]:
                    time.sleep(KEEPALIVE_S)
                    if mine["done"]:
                        return
                    note = (E.progress() or {"phase": "finishing"}) if mine["started"] else {"phase": "queued"}
                    try:
                        write((": kindi progress " + json.dumps(note) + "\n\n").encode() if stream else b" ")
                    except OSError:
                        return
            def client_gone():
                """the client closed the connection (hermes /stop, a new session, a timeout)"""
                return peer_closed(self.connection)

            def emit(kind, s):
                if not stream or not s:
                    return False
                try:
                    chunk({"reasoning_content" if kind == "reasoning" else "content": s})
                    return False
                except OSError:
                    return True
            def reply(code, obj):
                """a JSON answer: after an early 200 (kindi_keepalive) the body goes on the open response"""
                if keepalive and not stream:
                    write(json.dumps(obj).encode())
                else:
                    self._json(code, obj)

            answered = False
            prio = priority_of(req, self.headers)
            yielded = [False]

            def start_keepalive():
                if not keepalive:
                    return
                # Admission is already guaranteed; the status is sent before the engine
                # wait so a queued stream still gets progress and keepalive bytes.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                if stream:
                    chunk({"role": "assistant", "content": ""})
                threading.Thread(target=ticker, daemon=True, name="dsv-keepalive").start()

            # A full queue rejects here, before `start_keepalive` can send any header. The
            # reservation is made under the gate lock; header I/O happens outside it so a
            # slow client cannot stall release().
            try:
                reservation = E.lock.reserve(prio=prio, max_wait=MAX_WAITING)
            except QueueFull:
                return self._busy()
            try:
                start_keepalive()
            except Exception:
                reservation.cancel()
                self.close_connection = True
                return
            try:
                reservation.wait(timeout=MAX_WAIT_S)
            except QueueTimeout:
                if not keepalive:
                    return self._busy()
                # The early 200 is already on the wire; a second status would corrupt it.
                mine["done"] = True
                err = {"error": {"message": "server busy; retry shortly",
                                 "type": "rate_limit_error", "code": "rate_limit_error"}}
                try:
                    if stream:
                        write(b"data: " + json.dumps(err).encode() + b"\n\n")
                        write(b"data: [DONE]\n\n")
                    else:
                        write(json.dumps(err).encode())
                except OSError:
                    pass
                self.close_connection = True
                return
            while True:
                if yielded[0]:
                    # The previous attempt yielded after releasing the lock. Re-enter
                    # outside the reservation cap: a 429 after the early 200/SSE would
                    # corrupt the response.
                    E.lock.acquire(prio=prio)
                yielded[0] = False
                mine["started"] = True
                with _Held(E.lock):
                    E.state.update(busy=True, since=time.strftime("%H:%M:%S"), phase="starting")
                    try:
                        try:
                            r = E.run(req, emit, gone=client_gone,
                                      preempt=E.lock.chat_waiting if prio > PRIO_CHAT else None, prepared=prepared)
                        except dsv41.Cancelled:
                            if prio > PRIO_CHAT and not client_gone():
                                # a background request yields to a chat request while it reads its prompt: its state is
                                # saved, and it goes on after the chat request
                                E.yields += 1
                                yielded[0] = True
                                _log("a background request yields to a chat request")
                                continue
                            self.close_connection = True
                            return
                        except ValueError as e:
                            over = isinstance(e, ContextOverflow)
                            err = {"message": str(e), "type": "invalid_request_error",
                                   "code": "context_length_exceeded" if over else "invalid_request_error"}
                            if stream:
                                write(b"data: " + json.dumps({"error": err}).encode() + b"\n\n")
                                write(b"data: [DONE]\n\n")
                                return
                            return reply(400, {"error": err})
                        usage = {"prompt_tokens": len(r["ids"]), "completion_tokens": len(r["gen"]),
                                 "total_tokens": len(r["ids"]) + len(r["gen"]),
                                 "prompt_tokens_details": {"cached_tokens": len(r["ids"]) - r["computed"]}}
                        m = r["msg"]
                        if req.get("parallel_tool_calls") is False and len(m.get("tool_calls") or []) > 1:
                            m["tool_calls"] = m["tool_calls"][:1]      # the client allows one call per reply
                        tcs = [{"index": i, "id": tc["id"], "type": "function", "function": tc["function"]}
                               for i, tc in enumerate(m.get("tool_calls") or [])]
                        if stream:
                            try:
                                if tcs:
                                    chunk({"tool_calls": tcs})
                                chunk({}, r["finish"])
                                if usage_in_stream:
                                    chunk(None, usage=usage)
                                write(b"data: [DONE]\n\n")
                                answered = True
                            except OSError:
                                pass
                            self.close_connection = True
                            return
                        out = {"role": "assistant", "content": m.get("content") or (None if tcs else "")}
                        if r["think"]:
                            out["reasoning_content"] = m.get("reasoning_content", "")
                        if tcs:
                            out["tool_calls"] = [{k: v for k, v in tc.items() if k != "index"} for tc in tcs]
                        reply(200, {"id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                                    "choices": [{"index": 0, "message": out, "finish_reason": r["finish"]}],
                                    "usage": usage})
                        answered = True
                    except Exception as e:
                        _log("request failed:", repr(e))
                        if not stream:
                            try:
                                reply(500, {"error": {"message": repr(e), "type": "server_error", "code": "server_error"}})
                            except OSError:
                                pass
                    finally:
                        if not yielded[0]:
                            mine["done"] = True
                        E.state.update(busy=False, phase="")
                        if answered:
                            E.after_turn()                  # the client has its answer: save the turn in the background
                break
    return H


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kindi.dsv41_server")
    ap.add_argument("model")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=_port, default=8101)
    ap.add_argument("--ctx", type=dsv41._positive_int, default=32768,
                    help="context length in tokens (a positive integer; default: 32768)")
    ap.add_argument("--tmax", type=_positive_int, default=512,
                    help="prompt chunk size (a positive integer; default: 512)")
    ap.add_argument("--adaptive-prefill", action=argparse.BooleanOptionalAction, default=None,
                    help="with --tmax >= 1024, pipeline 1024-token chunks for 8192+ uncached tokens; "
                         "otherwise use --tmax")
    ap.add_argument("--turbo", action="store_true",
                    help="faster settings with slightly different output (python -m kindi turbo lists them)")
    ap.add_argument("--dspark", type=dsv41._dspark_dir, default=None,
                    help="DSpark drafter directory (converted by kindi.dsv41_dspark)")
    ap.add_argument("--dspark-verify-width", type=int, choices=range(1, 7), default=None,
                    help="fix DSpark verification positions per step (target token plus up to five "
                         "proposals); default: automatic")
    ap.add_argument("--cal", type=dsv41._cal_arg, default=(1.0, 0.0),
                    help="DSpark draft length calibration: two comma-separated finite numbers, a,b")
    ap.add_argument("--encoding", default=None,
                    help="DeepSeek-V4.1 encoding.py (encoding/encoding.py of the model release; default: "
                         "$KINDI_DSV_ENCODING, else encoding.py in the --dspark directory or next to the model)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--cache-gb", type=_non_negative_float, default=8.0)
    ap.add_argument("--ckpt-min", type=_non_negative_int, default=512,
                    help="save a prompt state once it took this many new tokens")
    ap.add_argument("--slots", type=_non_negative_int, default=0,
                    help="RAM slots for other conversations: save on evict writes to --slot-dir (a tmpfs) and keeps the "
                         "newest N (0: save on evict to --cache-dir)")
    ap.add_argument("--slot-dir", default="/dev/shm/kindi-dsv41-slots")
    ap.add_argument("--sampling", choices=("auto", "off"), default="auto",
                    help="auto: a request's temperature, top_p, top_k and min_p are used; off: always greedy")
    ap.add_argument("--temperature", type=_non_negative_float, default=0.0,
                    help="the temperature of a request that sets none")
    ap.add_argument("--repeat-stop", type=_flag, default=1, help="1: stop a reply caught in a repeating loop; 0: off")
    ap.add_argument("--turn-min", type=_non_negative_int, default=64,
                    help="after each answer, save the state of a conversation this long or longer, in the background "
                         "(0: off; needs --cache-dir)")
    ap.add_argument("--max-tokens", type=_non_negative_int, default=0,
                    help="max_tokens of a request that sets none (0: up to the remaining context)")
    ap.add_argument("--no-prompt-cache", action="store_true", help="compute every prompt from the start")
    ap.add_argument("--keep-system-tail", action="store_true",
                    help="keep an agent's per-session system-prompt tail in front of the tool schemas (see SYSTEM_TAIL)")
    ap.add_argument("--dump", default=None, help="write every request body to this directory (replay tests)")
    ap.add_argument("--api-key", default=os.environ.get("KINDI_API_KEY"))
    a = ap.parse_args(argv)
    allow_no_auth = os.environ.get("KINDI_ALLOW_NO_AUTH") == "1"
    refusal = bind_refusal(a.host, a.api_key, allow_no_auth)
    if refusal:
        raise SystemExit(refusal)
    if not a.api_key and not is_loopback(a.host):
        _log("warning: serving on %s without api_key because KINDI_ALLOW_NO_AUTH=1; every session and "
             "completion route is open" % a.host)
    a.encoding = find_encoding(a)
    from kindi import turbo
    if a.turbo:
        os.environ["KINDI_TURBO"] = "1"
    turbo.apply("deepseek", log=_log)
    turbo.dsv_prefill(a, log=_log)
    E = Engine(a)
    srv = RequestServer((a.host, a.port), make_handler(E))

    install_stop(srv, E, a)
    _log("serving %s on %s:%d (ctx %d, DSpark %s, cache %s)" % (MODEL_ID, a.host, a.port, a.ctx, bool(a.dspark),
                                                                   a.cache_dir))
    srv.serve_forever()
    _log("stopped")


def install_stop(srv, E, a, grace=30.0):
    """SIGTERM / SIGINT: wait for the request being served, save the state in memory (so the conversation resumes from
    disk after the restart; warm turns compute too little to be saved as they go), then end serve_forever() so that
    the process exits normally and the exit handlers run (the C engine's stop reports, Python's atexit). Before 0.7
    (B17) the handler ended with os._exit(0), which skipped them. If the normal exit hangs (a thread that does not
    end), the process exits anyway after `grace` seconds."""
    srv.daemon_threads = True
    stopping = threading.Event()

    def save_and_stop():
        with E.lock:
            try:
                if a.cache_dir and not a.no_prompt_cache and E.model.pos >= a.ckpt_min:
                    t0 = time.time()
                    M = E.model
                    link = os.path.join(a.cache_dir, "%s.kds" % M._ckpt_key(M.hist[:M.pos - M.pos % 2]))
                    if os.path.islink(link):            # a RAM slot (lost on reboot): write the real file
                        os.remove(link)
                    E.model.checkpoint_save(a.cache_dir)
                    _log("state saved on stop: %d tokens in %.1f s" % (E.model.pos, time.time() - t0))
            except Exception as e:
                _log("save on stop failed: %r" % e)

        def last_resort():
            time.sleep(grace)
            _log("the normal exit did not finish in %.0f s; exiting now" % grace)
            os._exit(0)
        threading.Thread(target=last_resort, daemon=True).start()
        srv.shutdown()                              # serve_forever() returns in the main thread

    def stop(sig, frame):
        if stopping.is_set():
            return
        stopping.set()
        threading.Thread(target=save_and_stop, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)


if __name__ == "__main__":
    main()
