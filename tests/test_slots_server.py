"""HIF-1 decode slots: pool ownership, view routing, turn release and shared caches.

CPU only. The fake views keep per-slot state and prove that every request path uses a
checked-out view, releases it once after the producer stops, and saves its turn on that
view before the slot returns to the pool.
"""
import asyncio
import concurrent.futures
import contextlib
import json
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from kindi import cache, kvsave, server, slots


class _SlotSS(object):
    n = 2


class _Batcher(object):
    instances = []

    def __init__(self, ss):
        self.ss, self.closed = ss, 0
        _Batcher.instances.append(self)

    def close(self):
        self.closed += 1


class _Slot(object):
    def __init__(self, ss, batcher, k):
        self.ss, self.batcher, self.slot = ss, batcher, k
        self.release_count = 0

    def release(self):
        self.release_count += 1


class _Runner(object):
    instances = []

    def __init__(self, eng, cfg, pack_id, log, progress=None, openings=None, turns=None):
        self.eng, self.cfg, self.progress = eng, cfg, progress
        self.openings, self.turns = openings, turns
        _Runner.instances.append(self)


class _Sampler(object):
    def __init__(self, eng):
        self.eng = eng


def _new_kindi_for_slots(tmp_path):
    K = object.__new__(server.Kindi)
    K._closed = K._closing = False
    K._turn_saves = 0
    K._turn_saves_cv = threading.Condition()
    K._active_cancels = set()
    K.eng = types.SimpleNamespace(slots=_SlotSS(), ctx=1024)
    K.pack_id = "pack"
    shared_o, shared_t = object(), object()
    K.runner = types.SimpleNamespace(
        openings=shared_o, turns=shared_t, turn_end=lambda: None,
        metrics=lambda: {k: 0 for k in ("budget_bytes", "used_bytes", "peak_bytes", "checkpoints",
                                        "parked", "evictions", "evicted_bytes", "checkpoints_dropped",
                                        "parked_dropped")})
    K.sample, K.tok = None, None
    K.stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
               "gen_seconds": 0.0, "spec_passes": 0, "spec_drafted": 0, "spec_accepted": 0}
    K.stats_lock = threading.Lock()
    K.log = lambda *a: None
    K.cfg = {"state_dir": str(tmp_path)}
    K.shared = (shared_o, shared_t)
    return K


def test_make_slots_shares_cache_stores_and_checks_out_views(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "Runner", _Runner)
    monkeypatch.setattr(server, "Sampler", _Sampler)
    monkeypatch.setattr(slots, "Batcher", _Batcher)
    monkeypatch.setattr(slots, "Slot", _Slot)
    _Batcher.instances.clear()
    _Runner.instances.clear()
    K = _new_kindi_for_slots(tmp_path)
    try:
        K._make_slots({"checkpoint_budget_mb": 128}, K.log)
        views = K.slot_views
        assert len(views) == 2
        assert len({v.slot for v in views}) == 2
        assert views[0].lock is not views[1].lock
        assert views[0].eng is not views[1].eng
        assert all(v.runner.openings is K.shared[0] and v.runner.turns is K.shared[1] for v in views)
        assert _Batcher.instances[-1].closed == 0

        a = K.acquire_slot()
        b = K.acquire_slot()
        assert {a.slot, b.slot} == {0, 1}
        arrived = []
        t = threading.Thread(target=lambda: arrived.append(K.acquire_slot()), daemon=True)
        t.start()
        time.sleep(0.05)
        assert t.is_alive()                      # both slots are busy
        K.release_slot(a)
        t.join(1.0)
        assert not t.is_alive() and arrived == [a]
        assert a.eng.release_count == 1
        K.release_slot(b)
        K.release_slot(b)                        # double release is a no-op
        assert b.eng.release_count == 1
        assert len(K.slot_free) == 1
        K.release_slot(arrived[0])
        assert len(K.slot_free) == 2

        target = K.checkout_slot(1)
        assert target.slot == 1 and target in K.slot_views and target not in K.slot_free
        K.release_slot(target)
        assert target in K.slot_free
    finally:
        K.slot_sched.close()


def test_close_stops_slots_and_closes_slot_set_once(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "Runner", _Runner)
    monkeypatch.setattr(server, "Sampler", _Sampler)
    monkeypatch.setattr(slots, "Batcher", _Batcher)
    monkeypatch.setattr(slots, "Slot", _Slot)
    _Batcher.instances.clear()
    K = _new_kindi_for_slots(tmp_path)
    closed = {"slot_set": 0, "engine": 0}
    K.eng.slots.close = lambda: closed.__setitem__("slot_set", closed["slot_set"] + 1)
    K.eng.close = lambda: closed.__setitem__("engine", closed["engine"] + 1)
    K.runner.turns = types.SimpleNamespace(wait=lambda timeout=5: True)
    K.runner.openings = types.SimpleNamespace(close=lambda timeout=5: True)
    K.kv_sessions = None
    K._make_slots({"checkpoint_budget_mb": 128}, K.log)
    batcher = K.batcher
    views = list(K.slot_views)
    K.close()
    K.close()                                   # idempotent
    assert batcher.closed == 1
    assert closed == {"slot_set": 1, "engine": 1}
    assert all(v.eng is None and v.runner is None for v in views)
    assert K.slot_views is None and K.slot_free == []


class _BaseEngine(object):
    ctx = 4096
    vocab = list(range(256))

    def __init__(self):
        self.closed = 0
        self.slots = None

    def reset(self):
        pass

    def close(self):
        self.closed += 1


class _SlotEngine(object):
    ctx = 4096

    def __init__(self, slot):
        self.slot, self.release_count, self.reset_calls = slot, 0, 0
        self.reset_entered = self.reset_gate = None
        self.M = [np.zeros((1, 1), dtype=np.float32)]
        self.conv = [np.zeros((1, 1), dtype=np.float32)]
        self.Kc = [np.zeros((self.ctx, 4), dtype=np.float32)]
        self.Vc = [np.zeros((self.ctx, 4), dtype=np.float32)]

    def reset(self):
        self.reset_calls += 1
        if self.reset_entered is not None:
            self.reset_entered.set()
        if self.reset_gate is not None:
            self.reset_gate.wait(2.0)

    def release(self):
        self.release_count += 1


class _ViewRunner(object):
    def __init__(self, eng, tokens):
        self.eng, self.tokens, self.ckpt, self._boundary = eng, list(tokens), {}, None

    def _park(self):
        pass

    def _set_state(self, Ms, Cs):
        for a, h in zip(self.eng.M, Ms, strict=False):
            np.copyto(a, h)
        for a, h in zip(self.eng.conv, Cs, strict=False):
            np.copyto(a, h)


class _FakeView(object):
    slot_views = None

    def __init__(self, K, k):
        self.K, self.slot = K, k
        self.eng = _SlotEngine(k)
        self.runner = _ViewRunner(self.eng, [k + 1, k + 2])
        self.lock = threading.RLock()
        self.busy = {"active": False, "phase": "", "prompt_tokens": 0, "cached": 0,
                     "read": 0, "generated": 0, "started": 0.0}
        self.block = False
        self.slow = False
        self.entered = threading.Event()
        self.gate = None
        self.fail = None
        self.after_turns = []

    def generate(self, req, cancel=None):
        self.busy.update(active=True, phase="generating", prompt_tokens=3, cached=0,
                         read=0, generated=0, started=time.time())
        try:
            if self.fail is not None:
                raise self.fail
            if self.slow:
                self.entered.set()
                for _ in range(1000):
                    if cancel is not None and cancel.is_set():
                        return
                    yield "text", "x"
                    time.sleep(0.005)
                return
            messages = req.get("messages") or []
            content = ""
            if messages and isinstance(messages[-1], dict):
                content = str(messages[-1].get("content", ""))
            if self.block:
                self.entered.set()
                while self.gate is not None and not self.gate.wait(0.02):
                    if cancel is not None and cancel.is_set():
                        return
            if cancel is not None and cancel.is_set():
                return
            text = "slot%d:%s" % (self.slot, content)
            yield "text", text
            yield "done", {
                "content": text, "tool_calls": [], "reasoning": "", "finish": "stop",
                "logprobs": None,
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4,
                          "prompt_tokens_details": {"cached_tokens": 0}},
                "timing": {"prompt_s": 0.0, "ttft_s": 0.0, "gen_s": 0.0, "gen_tok_s": 0.0,
                           "prompt_new_tokens": 3},
            }
        finally:
            self.busy["active"] = False

    def after_turn(self, locked=False):
        self.after_turns.append(locked)
        self.K.after_turns.append((self.slot, locked))
        return True

    def progress(self):
        b = self.busy
        if not b["active"]:
            return None
        return {"phase": b["phase"], "elapsed_s": 0, "prompt_tokens": b["prompt_tokens"],
                "reused": b["cached"], "read": b["read"], "to_read": 0, "generated": b["generated"]}


class _FakeSlotKindi(object):
    cp = None
    variant = "qwen35"
    native = False
    nanbeige = None
    supports_logprobs = False
    supports_json_grammar = True
    supports_saved_turns = True
    acquire_slot = server.Kindi.acquire_slot
    checkout_slot = server.Kindi.checkout_slot
    release_slot = server.Kindi.release_slot
    begin_turn = server.Kindi.begin_turn
    turn_done = server.Kindi.turn_done
    cancel_streams = server.Kindi.cancel_streams
    progress = server.Kindi.progress

    def __init__(self):
        self._closed = self._closing = False
        self._turn_saves = 0
        self._turn_saves_cv = threading.Condition()
        self._active_cancels = set()
        self.eng = _BaseEngine()
        self.runner = types.SimpleNamespace(
            tokens=[1, 2, 3], metrics=lambda: {k: 0 for k in (
                "budget_bytes", "used_bytes", "peak_bytes", "checkpoints", "parked",
                "evictions", "evicted_bytes", "checkpoints_dropped", "parked_dropped")})
        self.lock = threading.RLock()
        self.tok = None
        self.sample = None
        self.pack_id = "fake"
        self.t0 = time.time()
        self.cfg = {"model_name": "slots", "api_key": ""}
        self.busy = {"active": False, "phase": "", "prompt_tokens": 0, "cached": 0,
                     "read": 0, "generated": 0, "started": 0.0}
        self.stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0,
                      "completion_tokens": 0, "gen_seconds": 0.0, "spec_passes": 0,
                      "spec_drafted": 0, "spec_accepted": 0, "errors": 0}
        self.stats_lock = threading.Lock()
        self.log = lambda *a: None
        self._grammar_texts = None
        self._grammar_texts_lock = threading.Lock()
        self.after_turns = []
        self.slot_views = [_FakeView(self, 0), _FakeView(self, 1)]
        self.slot_free = list(self.slot_views)
        self.slot_cv = threading.Condition()
        self.slot_sched = server.SlotScheduler(len(self.slot_views), log=self.log)

    def check_prompt(self, req):
        return [1, 2, 3]

    def encode_text(self, text, special=True):
        return [ord(c) % 256 for c in str(text)] or [1]

    def decode_ids(self, ids):
        return "x" * len(ids)

    def head_active(self):
        return "exact"

    def drafting(self):
        return {"enabled": False, "method": None, "drafter": None, "last": None}

    def begin(self):
        return self._begin()

    def close(self):
        if self._closed:
            return
        self._closed = True
        with self._turn_saves_cv:
            self._closing = True
        for event in list(self._active_cancels):
            event.set()
        self.slot_sched.close(2.0)


@pytest.fixture
def slot_app(monkeypatch, tmp_path):
    K = _FakeSlotKindi()
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: K)
    app = server.create_app({"model_name": "slots", "api_key": "", "queue_max": 8,
                             "state_dir": str(tmp_path / "state")}, log=lambda *a: None)
    with TestClient(app) as client:
        yield client, K
    K.close()


def test_two_requests_use_two_slots_concurrently_and_release_once(slot_app):
    client, K = slot_app
    for view in K.slot_views:
        view.block, view.gate = True, threading.Event()
    assert K.gate.active == 2

    def call(content):
        return client.post("/v1/chat/completions",
                           json={"messages": [{"role": "user", "content": content}], "max_tokens": 1})

    with ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(call, "a")
        fb = pool.submit(call, "b")
        for view in K.slot_views:
            assert view.entered.wait(5.0), "both slots must start before either finishes"
        assert sum(1 for v in K.slot_views if v.busy["active"]) == 2
        for view in K.slot_views:
            view.gate.set()
        ra, rb = fa.result(timeout=5), fb.result(timeout=5)
    assert ra.status_code == rb.status_code == 200, (ra.text, rb.text)
    assert {ra.json()["choices"][0]["message"]["content"][:5],
            rb.json()["choices"][0]["message"]["content"][:5]} == {"slot0", "slot1"}
    assert all(v.eng.release_count == 1 for v in K.slot_views)
    assert len(K.slot_free) == 2
    assert sorted(K.after_turns) == [(0, True), (1, True)]


def test_streaming_and_nonstreaming_routes_save_on_the_checked_out_view(slot_app):
    client, K = slot_app

    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "plain"}],
                                                  "max_tokens": 1})
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"].startswith("slot")
    assert len(K.after_turns) == 1

    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "stream"}],
                                                  "max_tokens": 1, "stream": True})
    assert r.status_code == 200, r.text
    assert "data: [DONE]" in r.text and '"content"' in r.text
    assert len(K.after_turns) == 2

    r = client.post("/api/chat", json={"model": "slots",
                                       "messages": [{"role": "user", "content": "ollama"}],
                                       "stream": True})
    assert r.status_code == 200, r.text
    assert '"response"' in r.text or '"content"' in r.text
    assert len(K.after_turns) == 3

    r = client.post("/v1/messages", json={"model": "claude", "max_tokens": 4,
                                          "messages": [{"role": "user", "content": "anthropic"}],
                                          "stream": True})
    assert r.status_code == 200, r.text
    assert "event: message_stop" in r.text
    assert len(K.after_turns) == 4

    r = client.post("/v1/messages/count_tokens", json={"model": "claude",
                                                         "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200 and r.json()["input_tokens"] == 3, r.text

    before = len(K.after_turns)
    r = client.post("/api/chat", json={"model": "slots",
                                       "messages": [{"role": "user", "content": "ollama-plain"}],
                                       "stream": False})
    assert r.status_code == 200 and r.json()["message"]["content"].startswith("slot"), r.text
    r = client.post("/api/generate", json={"model": "slots", "prompt": "gen", "stream": False})
    assert r.status_code == 200 and r.json()["response"].startswith("slot"), r.text
    r = client.post("/v1/messages", json={"model": "claude", "max_tokens": 4,
                                          "messages": [{"role": "user", "content": "anthropic-plain"}]})
    assert r.status_code == 200 and r.json()["content"][0]["text"].startswith("slot"), r.text
    assert len(K.after_turns) == before + 3

    for body, marker in (
        ({"model": "slots", "input": "hello"}, "output"),
        ({"model": "slots", "input": "hello", "stream": True}, "event: response.completed"),
    ):
        before = len(K.after_turns)
        r = client.post("/v1/responses", json=body)
        assert r.status_code == 200, r.text
        assert marker in r.text
        assert len(K.after_turns) == before + 1
    assert all(v.eng.release_count == len(v.after_turns) for v in K.slot_views)
    assert len(K.slot_free) == 2
    deadline = time.time() + 2
    while K._turn_saves and time.time() < deadline:
        time.sleep(0.01)
    assert K._turn_saves == 0
    h = client.get("/health")
    assert h.status_code == 200 and h.json()["slots"]["n"] == 2, h.text


def test_a_worker_failure_releases_the_slot_once(slot_app):
    client, K = slot_app
    for view in K.slot_views:
        view.fail = RuntimeError("slot engine failed")
    r = client.post("/api/chat", json={"model": "slots",
                                       "messages": [{"role": "user", "content": "boom"}],
                                       "stream": True})
    assert r.status_code == 200, r.text
    assert "internal server error" in r.text
    assert sum(v.eng.release_count for v in K.slot_views) == 1
    assert sum(v.eng.reset_calls for v in K.slot_views) == 1
    assert all(not v.busy["active"] for v in K.slot_views)
    assert any(v.runner.tokens == [] for v in K.slot_views)
    assert len(K.slot_free) == 2


def test_streaming_disconnect_releases_the_slot_once(slot_app):
    client, K = slot_app
    for view in K.slot_views:
        view.slow = True
    raw = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()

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
                 "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
                 "raw_path": b"/v1/chat/completions", "query_string": b"", "root_path": "",
                 "headers": [(b"content-type", b"application/json"),
                             (b"content-length", str(len(raw)).encode())],
                 "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 8000)}
        task = asyncio.ensure_future(client.app(scope, receive, send))
        for _ in range(500):
            if any(v.entered.is_set() for v in K.slot_views):
                break
            await asyncio.sleep(0.01)
        assert any(v.entered.is_set() for v in K.slot_views), "generation never started"
        gone.set()
        await asyncio.wait_for(task, 10)

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(scenario())
    finally:
        loop.close()
    deadline = time.time() + 3.0
    while sum(v.eng.release_count for v in K.slot_views) < 1 and time.time() < deadline:
        time.sleep(0.01)
    assert sum(v.eng.release_count for v in K.slot_views) == 1, "the pump did not release the slot"
    assert len(K.slot_free) == 2
    assert K._turn_saves == 0 and K._active_cancels == set()
    assert all(not v.entered.is_set() or v.eng.release_count == 1 for v in K.slot_views)


def test_close_cancels_an_active_stream_and_releases_its_slot(slot_app, monkeypatch):
    client, K = slot_app
    views = list(K.slot_views)
    view_engines = [v.eng for v in views]
    base_eng = K.eng
    monkeypatch.setattr(server, "CLOSE_TURN_WAIT_S", 0.15)
    for view in views:
        view.slow = True
    raw = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()

    async def scenario():
        first = [True]
        never = asyncio.Event()

        async def receive():
            if first[0]:
                first[0] = False
                return {"type": "http.request", "body": raw, "more_body": False}
            await never.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
                 "raw_path": b"/v1/chat/completions", "query_string": b"", "root_path": "",
                 "headers": [(b"content-type", b"application/json"),
                             (b"content-length", str(len(raw)).encode())],
                 "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 8000)}
        task = asyncio.ensure_future(client.app(scope, receive, send))
        for _ in range(200):
            if any(v.entered.is_set() for v in views):
                break
            await asyncio.sleep(0.01)
        assert any(v.entered.is_set() for v in views), "stream never started"
        closing = asyncio.get_running_loop().run_in_executor(None, server.Kindi.close, K)
        await asyncio.wait_for(task, 5)
        await closing

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(scenario())
    finally:
        loop.close()
    assert K.slot_views is None and K._turn_saves == 0 and base_eng.closed == 1
    assert sum(e.release_count for e in view_engines) == 1


def test_failed_view_stays_checked_out_until_cleanup_resets_it(slot_app):
    client, K = slot_app
    for view in K.slot_views:
        view.fail = RuntimeError("boom")
        view.eng.reset_entered, view.eng.reset_gate = threading.Event(), threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(client.post, "/v1/chat/completions",
                          json={"messages": [{"role": "user", "content": "x"}], "max_tokens": 1})
        used = next((v for v in K.slot_views if v.eng.reset_entered.wait(5.0)), None)
        assert used is not None, "cleanup never started"
        assert used not in K.slot_free and used._checked_out
        assert used.eng.release_count == 0
        used.eng.reset_gate.set()
        r = fut.result(timeout=5)
    assert r.status_code == 500, r.text
    assert used.eng.release_count == 1 and used.runner.tokens == []
    assert len(K.slot_free) == 2


def test_gate_counts_active_slots_and_queue_waiters():
    gate = server.Gate(1, active=2)
    gate.enter()
    gate.enter()
    assert gate.waiting == 0
    gate.enter()
    assert gate.waiting == 1
    with pytest.raises(server.QueueFull, match="1 request\\(s\\) queued"):
        gate.enter()
    gate.release()
    gate.release()
    gate.release()
    assert gate.admitted == 0 and gate.waiting == 0


def test_openings_and_turns_load_into_the_target_slot_view(tmp_path):
    class _E(object):
        ctx = 16

        def __init__(self, fill=0.0):
            self.M = [np.full((2, 2), fill, dtype=np.float32)]
            self.conv = [np.full((2, 2), fill, dtype=np.float32)]
            self.Kc = [np.zeros((16, 4), dtype=np.float32)]
            self.Vc = [np.zeros((16, 4), dtype=np.float32)]
            self.restored = []
            self.kv_changed_calls = 0

        def state_restored(self, n=None):
            self.restored.append(n)

        def kv_changed(self):
            self.kv_changed_calls += 1

    e0, e1 = _E(1.0), _E(9.0)
    openings = cache.Openings(e0, str(tmp_path / "openings"), 2, lambda *a: None)
    Ms, Cs = [np.full((2, 2), 3.0, dtype=np.float32)], [np.full((2, 2), 4.0, dtype=np.float32)]
    e0.Kc[0][:3] = 5.0
    e0.Vc[0][:3] = 6.0
    openings.save([1, 2, 3], Ms, Cs, eng=e0)
    key = cache.Openings.key_of([1, 2, 3])
    p, got_m, got_c = openings.load(key, eng=e1)
    assert p == 3 and got_m[0][0, 0] == 3.0 and got_c[0][0, 0] == 4.0
    assert np.array_equal(e1.M[0], Ms[0]) and np.array_equal(e1.conv[0], Cs[0])
    assert e1.Kc[0][:3].tolist() == [[5.0] * 4] * 3
    assert e1.Vc[0][:3].tolist() == [[6.0] * 4] * 3
    assert e1.restored == [3]
    assert e0.M[0][0, 0] == 1.0                 # the source view is untouched

    e0.M[0][:] = 7.0
    e0.conv[0][:] = 8.0
    e0.Kc[0][:2] = 11.0
    e0.Vc[0][:2] = 12.0
    turns = cache.Turns(e0, str(tmp_path / "turns"), 2, 1, lambda *a: None)
    try:
        assert turns.capture([1, 2], eng=e0) is not False
        assert turns.wait(5.0)
        tkey = turns.key_of([1, 2])
        p, _, _ = turns.load(tkey, eng=e1)
        assert p == 2 and e1.M[0][0, 0] == 7.0 and e1.conv[0][0, 0] == 8.0
        assert e1.Kc[0][:2].tolist() == [[11.0] * 4] * 2
        assert e1.Vc[0][:2].tolist() == [[12.0] * 4] * 2
    finally:
        # Turns has a daemon writer and no close(); its job is idle after wait().
        pass


def test_kv_save_waits_for_the_named_slot_and_uses_that_views_state(slot_app):
    client, K = slot_app
    v0, v1 = K.slot_views
    v0.eng.M[0][:] = 42.0
    v1.eng.M[0][:] = 99.0
    v1.eng.Kc[0][:2] = 7.0
    v0.block, v0.gate = True, threading.Event()
    holder = ThreadPoolExecutor(max_workers=1)
    busy = holder.submit(client.post, "/v1/chat/completions",
                         json={"messages": [{"role": "user", "content": "hold"}], "max_tokens": 1})
    assert v0.entered.wait(5.0)
    save = ThreadPoolExecutor(max_workers=1)
    try:
        f0 = save.submit(client.post, "/v1/kv/save", json={"key": "view0", "slot": 0, "where": "ram"})
        time.sleep(0.1)
        assert not f0.done(), "slot 0 is busy, so the KV save must wait for checkout"
        r1 = client.post("/v1/kv/save", json={"key": "view1", "slot": 1, "where": "ram"})
        assert r1.status_code == 200, r1.text
        assert v1.eng.release_count == 1
        v0.gate.set()
        assert busy.result(timeout=5).status_code == 200
        r0 = f0.result(timeout=5)
        assert r0.status_code == 200 and r0.json()["tokens"] == 2, r0.text
        assert v0.eng.release_count == 2
        assert len(K.slot_free) == 2
        v1.runner.tokens = []
        v1.eng.Kc[0][:] = 0
        r = client.post("/v1/kv/restore", json={"key": "view1", "slot": 1})
        assert r.status_code == 200 and r.json()["tokens"] == 2, r.text
        assert v1.runner.tokens == [2, 3] and v1.eng.release_count == 2
        assert v1.eng.M[0][0, 0] == 99.0
        assert v1.eng.Kc[0][:2].tolist() == [[7.0] * 4] * 2
        r = client.post("/v1/kv/save", json={"key": "nope", "slot": 99, "where": "ram"})
        assert r.status_code == 400 and "no slot" in r.text
        assert len(K.slot_free) == 2
    finally:
        v0.gate.set()
        holder.shutdown(wait=True)
        save.shutdown(wait=True)


def test_kv_save_and_restore_hold_the_slot_state_guard(slot_app, monkeypatch):
    client, K = slot_app
    v0 = K.slot_views[0]
    state = {"depth": 0, "max": 0}

    @contextlib.contextmanager
    def guard():
        state["depth"] += 1
        state["max"] = max(state["max"], state["depth"])
        try:
            yield
        finally:
            state["depth"] -= 1

    v0.eng.state_guard = guard
    seen = []
    real_export = kvsave._Dense.state_export
    real_import = kvsave._Dense.state_import

    def observed_export(self):
        seen.append(("export", state["depth"]))
        return real_export(self)

    def observed_import(self, blob):
        seen.append(("import", state["depth"]))
        return real_import(self, blob)

    monkeypatch.setattr(kvsave._Dense, "state_export", observed_export)
    monkeypatch.setattr(kvsave._Dense, "state_import", observed_import)
    v0.eng.M[0][:] = 42.0
    r = client.post("/v1/kv/save", json={"key": "guarded", "slot": 0, "where": "ram"})
    assert r.status_code == 200, r.text
    r = client.post("/v1/kv/restore", json={"key": "guarded", "slot": 0})
    assert r.status_code == 200, r.text
    assert seen == [("export", 1), ("import", 1)]
    assert state == {"depth": 0, "max": 1}
    assert len(K.slot_free) == 2
    assert v0.eng.release_count == 2 and K.slot_views[1].eng.release_count == 0


def test_cancelled_kv_save_still_releases_its_slot(slot_app, monkeypatch):
    """A cancel during the engine release wait must not cancel the release job itself."""
    client, K = slot_app
    entered, release = threading.Event(), threading.Event()
    original = K.kv_sessions.export

    def slow_export(key, slot=0):
        entered.set()
        assert release.wait(5.0)
        return original(key, slot)

    monkeypatch.setattr(K.kv_sessions, "export", slow_export)
    blocker_done = threading.Event()
    blocker_started = threading.Event()
    raw = json.dumps({"key": "cancelled", "slot": 0, "where": "ram"}).encode()

    async def scenario():
        async def receive():
            return {"type": "http.request", "body": raw, "more_body": False}

        async def send(message):
            pass

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": "/v1/kv/save",
                 "raw_path": b"/v1/kv/save", "query_string": b"", "root_path": "",
                 "headers": [(b"content-type", b"application/json"),
                             (b"content-length", str(len(raw)).encode())],
                 "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 8000)}
        task = asyncio.ensure_future(client.app(scope, receive, send))
        for _ in range(500):
            if entered.is_set():
                break
            await asyncio.sleep(0.01)
        assert entered.is_set(), "KV save never reached the engine export"
        queued = server.GPU_THREAD.submit(lambda: (blocker_started.set(), blocker_done.wait(5.0)))
        task.cancel()
        await asyncio.sleep(0.05)
        release.set()
        assert blocker_started.wait(5.0)
        await asyncio.sleep(0.05)
        task.cancel()                      # second cancel: must not cancel a queued release
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        blocker_done.set()
        queued.result(timeout=5)

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(scenario())
    finally:
        loop.close()
    assert K.slot_views[0]._checked_out is False
    assert K.slot_views[0] in K.slot_free and len(K.slot_free) == 2
    assert K.slot_views[0].eng.release_count == 1
    assert K._turn_saves == 0


def test_cancelled_kv_save_during_checkout_releases_slot(slot_app):
    """A cancel while a busy slot is being checked out must not leak the slot view."""
    client, K = slot_app
    holder = K.checkout_slot(0)
    raw = json.dumps({"key": "cancelled-checkout", "slot": 0, "where": "ram"}).encode()

    async def scenario():
        async def receive():
            return {"type": "http.request", "body": raw, "more_body": False}

        async def send(message):
            pass

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": "/v1/kv/save",
                 "raw_path": b"/v1/kv/save", "query_string": b"", "root_path": "",
                 "headers": [(b"content-type", b"application/json"),
                             (b"content-length", str(len(raw)).encode())],
                 "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 8000)}
        task = asyncio.ensure_future(client.app(scope, receive, send))
        for _ in range(500):
            if K._turn_saves:
                break
            await asyncio.sleep(0.01)
        assert K._turn_saves == 1, "KV save never began"
        await asyncio.sleep(0.05)          # the request is waiting in checkout_slot
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        K.release_slot(holder)
        await asyncio.sleep(0.15)          # the checkout thread must observe cancellation

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(scenario())
    finally:
        loop.close()
    assert K.slot_views[0]._checked_out is False
    assert K.slot_views[0] in K.slot_free and len(K.slot_free) == 2
    assert K.slot_views[0].eng.release_count == 1
    assert K._turn_saves == 0


def test_cancelled_kv_restore_waits_for_apply_and_releases_slot(slot_app, monkeypatch):
    """A cancelled restore waits for apply_restore and still returns its checked-out slot."""
    client, K = slot_app
    assert K.kv_sessions.save("restore-cancel", where="ram", slot=0)["tokens"] >= 1
    before = K.slot_views[0].eng.release_count
    entered, release = threading.Event(), threading.Event()
    original = K.kv_sessions.apply_restore

    def slow_apply(*a):
        entered.set()
        assert release.wait(5.0)
        return original(*a)

    monkeypatch.setattr(K.kv_sessions, "apply_restore", slow_apply)
    raw = json.dumps({"key": "restore-cancel", "slot": 0}).encode()

    async def scenario():
        async def receive():
            return {"type": "http.request", "body": raw, "more_body": False}

        async def send(message):
            pass

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": "/v1/kv/restore",
                 "raw_path": b"/v1/kv/restore", "query_string": b"", "root_path": "",
                 "headers": [(b"content-type", b"application/json"),
                             (b"content-length", str(len(raw)).encode())],
                 "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 8000)}
        task = asyncio.ensure_future(client.app(scope, receive, send))
        for _ in range(500):
            if entered.is_set():
                break
            await asyncio.sleep(0.01)
        assert entered.is_set(), "KV restore never reached apply_restore"
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done(), "cancelled restore left apply_restore running without cleanup"
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(scenario())
    finally:
        loop.close()
        release.set()
    assert K.slot_views[0]._checked_out is False
    assert K.slot_views[0] in K.slot_free and len(K.slot_free) == 2
    assert K.slot_views[0].eng.release_count == before + 1
    assert K._turn_saves == 0


@settings(max_examples=25, deadline=None)
@given(st.lists(st.integers(0, 255), min_size=1, max_size=8),
       st.floats(min_value=-50.0, max_value=50.0, width=32, allow_nan=False, allow_infinity=False))
def test_slot_state_guard_round_trips_random_saved_state(tokens, seed):
    """For arbitrary token lists and state values, guarded export/import restores the slot exactly."""
    guard_state = {"depth": 0, "max": 0}

    class _Eng(object):
        ctx = 16

        def __init__(self):
            self.M = [np.zeros((2, 2), dtype=np.float32)]
            self.conv = [np.zeros((2, 2), dtype=np.float32)]
            self.Kc = [np.zeros((16, 4), dtype=np.float32)]
            self.Vc = [np.zeros((16, 4), dtype=np.float32)]

        @contextlib.contextmanager
        def state_guard(self):
            guard_state["depth"] += 1
            guard_state["max"] = max(guard_state["max"], guard_state["depth"])
            try:
                yield
            finally:
                guard_state["depth"] -= 1

    class _Run(object):
        def __init__(self, eng):
            self.eng, self.tokens = eng, list(tokens)
            self.ckpt, self._boundary, self._turn_saved = {}, None, None

        def _park(self):
            pass

        def _set_state(self, Ms, Cs):
            for dst, src in zip(self.eng.M, Ms, strict=True):
                np.copyto(dst, src)
            for dst, src in zip(self.eng.conv, Cs, strict=True):
                np.copyto(dst, src)

    eng = _Eng()
    eng.M[0][:] = np.arange(4, dtype=np.float32).reshape(2, 2) + seed
    eng.conv[0][:] = np.arange(4, dtype=np.float32).reshape(2, 2) * 0.5 + seed
    for i in range(len(tokens)):
        row = np.arange(4, dtype=np.float32) + seed + i
        eng.Kc[0][i] = row
        eng.Vc[0][i] = row + 100.0
    run = _Run(eng)
    view = types.SimpleNamespace(eng=eng, runner=run, lock=threading.RLock())
    fake_k = types.SimpleNamespace(nanbeige=None, runner=run, slot_views=[view])
    sessions = kvsave.Sessions.__new__(kvsave.Sessions)
    sessions.K, sessions.fp, sessions.log = fake_k, {"test": True}, lambda *a: None
    saved_m = eng.M[0].copy()
    saved_c = eng.conv[0].copy()
    saved_k = eng.Kc[0][:len(tokens)].copy()
    saved_v = eng.Vc[0][:len(tokens)].copy()

    key, blob, _ = sessions.export("random", 0)
    assert key == "random" and blob["tokens"] == tokens
    assert guard_state == {"depth": 0, "max": 1}
    eng.M[0][:] = -7.0
    eng.conv[0][:] = -8.0
    eng.Kc[0][:] = -9.0
    eng.Vc[0][:] = -10.0
    run.tokens = [999]

    backend = kvsave._backend(view)
    result = sessions.apply_restore(view, backend, key, blob, "ram", 0.0)
    assert result["tokens"] == len(tokens)
    assert run.tokens == tokens
    assert np.array_equal(eng.M[0], saved_m) and np.array_equal(eng.conv[0], saved_c)
    assert np.array_equal(eng.Kc[0][:len(tokens)], saved_k)
    assert np.array_equal(eng.Vc[0][:len(tokens)], saved_v)
    assert guard_state == {"depth": 0, "max": 1}


def test_real_batcher_steps_two_slot_threads_in_one_batch(monkeypatch):
    """Real Batcher + Slot: an overlapping second slot joins one pass and keeps its own row."""
    class _CP(object):
        float32 = np.float32
        int32 = np.int32
        cuda = types.SimpleNamespace(Device=lambda card: contextlib.nullcontext())

        @staticmethod
        def zeros(shape, dtype=np.float32):
            return np.zeros(shape, dtype=dtype)

    class _SS(object):
        n = 2

        def __init__(self):
            self.lock = threading.RLock()
            self.eng = types.SimpleNamespace(chunk_ok=False)
            self.views = [{"M": [], "conv": [], "Kc": [], "Vc": []},
                          {"M": [], "conv": [], "Kc": [], "Vc": []}]
            self.s = types.SimpleNamespace(chunk={"T": 2}, card=0, R_head=3)
            self.step_calls = []
            self.log = lambda *a: None

        def activate(self, k):
            self.active = k

        def step(self, rows, keep=None):
            self.step_calls.append(tuple(rows))
            out = {}
            for k, (tok, _pos) in rows.items():
                out[k] = int(tok) + 10 * k
                if keep is not None:
                    keep[0][k][0] = np.float32(out[k])
                    keep[1][k][0] = out[k]
            return out

    monkeypatch.setattr(slots, "cp", _CP)
    ss = _SS()
    batcher = slots.Batcher(ss, wait_ms=200)
    s0, s1 = slots.Slot(ss, batcher, 0), slots.Slot(ss, batcher, 1)
    assert s0.step(7, 0) == 7            # first pass runs alone; slot 0 stays in writing
    out = {}
    t = threading.Thread(target=lambda: out.setdefault(1, s1.step(8, 0)), daemon=True)
    t.start()
    deadline = time.time() + 1.0
    while not batcher.pending and time.time() < deadline:
        time.sleep(0.002)
    assert batcher.pending, "slot 1 should be waiting for a batch peer"
    assert s0.step(9, 1) == 9            # slot 0's next step releases the 2-row pass
    t.join(2.0)
    assert not t.is_alive() and out == {1: 18}
    assert any(set(call) == {0, 1} for call in ss.step_calls), ss.step_calls
    assert batcher.rows / max(1, batcher.passes) >= 1.5, (batcher.passes, batcher.rows)
    assert s0.ylog[0] == 9.0 and s1.aout[0] == 18
    s0.release()
    s1.release()
    batcher.close()
    assert batcher.closed
    with pytest.raises(RuntimeError, match="closed"):
        s0.step(1, 2)


def test_real_slot_set_close_keeps_slot_zero_bound_and_is_idempotent():
    s = types.SimpleNamespace()
    e = types.SimpleNamespace()
    state = [{k: [tag + k] for k in slots.STATE} for tag in ("a", "b")]
    plans = [{k: tag + k for k in slots.PLANS} for tag in ("p", "q")]
    views = [{"M": ["m0"], "conv": ["c0"], "Kc": ["k0"], "Vc": ["v0"]},
             {"M": ["m1"], "conv": ["c1"], "Kc": ["k1"], "Vc": ["v1"]}]
    ss = object.__new__(slots.SlotSet)
    ss.lock, ss._closed, ss.s, ss.eng = threading.RLock(), False, s, e
    ss.state, ss.plans, ss.views = state, plans, views
    ss.batch, ss.active, ss.n = {2: object()}, 1, 2
    ss.close()
    assert ss._closed and ss.active == 0 and s.M == state[0]["M"]
    assert e.M is views[0]["M"] and e.Kc is views[0]["Kc"]
    assert ss.views == [] and ss.state == [] and ss.plans == [] and ss.batch == {}
    ss.close()                       # idempotent
    assert ss.active == 0


def test_shared_turns_runner_captures_the_view_engine(tmp_path):
    base, view, target = _SlotEngine(0), _SlotEngine(1), _SlotEngine(2)
    for eng, val in ((view, 7.0), (target, 0.0)):
        eng.M[0][:] = val
        eng.conv[0][:] = val + 1
        eng.Kc[0][:3] = val + 2
        eng.Vc[0][:3] = val + 3
    turns = cache.Turns(base, str(tmp_path / "turns"), 2, 8, lambda *a: None)
    r = object.__new__(cache.Runner)
    r.eng, r.turns, r.log = view, turns, lambda *a: None
    r._shared_turns = r._shared_openings = True
    r.tokens, r.ckpt, r._turn_saved, r._boundary, r.turn_min = [1, 2, 3], {}, None, None, 1
    r.turn_end()
    assert r._turn_saved == [1, 2, 3] and turns.wait(5.0)
    p, _, _ = turns.load(turns.key_of([1, 2, 3]), eng=target)
    assert p == 3 and target.M[0][0, 0] == 7.0 and target.conv[0][0, 0] == 8.0
    assert target.Kc[0][0, 0] == 9.0 and target.Vc[0][0, 0] == 10.0


def test_close_waits_for_an_inflight_kv_slot_operation(slot_app):
    client, K = slot_app
    base_eng = K.eng
    entered, release = threading.Event(), threading.Event()
    original = K.kv_sessions.load_saved

    def slow_load(key):
        entered.set()
        assert release.wait(5.0)
        return original(key)

    K.kv_sessions.load_saved = slow_load
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        restore = pool.submit(client.post, "/v1/kv/restore", json={"key": "missing", "slot": 1})
        assert entered.wait(5.0)
        assert K._turn_saves == 1
        closing = pool.submit(server.Kindi.close, K)
        time.sleep(0.15)
        assert not closing.done(), "Kindi.close tore down a live KV slot operation"
        assert K.slot_views is not None
        release.set()
        r = restore.result(timeout=5)
        assert r.status_code == 404, r.text
        closing.result(timeout=5)
        assert K.slot_views is None and base_eng.closed == 1 and K._turn_saves == 0
    finally:
        release.set()
        pool.shutdown(wait=True)


def test_cancelled_queued_relay_releases_the_gate():
    gate = server.Gate(0)
    gate.enter()

    class _Sched(object):
        @staticmethod
        def submit(fn, prio):
            f = concurrent.futures.Future()
            f.cancel()                   # close() dropped this queued pump before it ran
            return f

    async def scenario():
        relay = server.relay_sse(lambda: iter(()), server.PRIO_CHAT, lambda: {}, threading.Event(),
                                 gate, keepalive_s=0.05, sched=_Sched())
        async for _ in relay:
            pass

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(scenario())
    finally:
        loop.close()
    assert gate.admitted == 0 and gate.waiting == 0


def test_slot_state_guard_serializes_with_other_slot_passes(monkeypatch):
    entered, exited = [], []

    class Device:
        def __init__(self, card):
            self.card = card

        def __enter__(self):
            entered.append(self.card)
            return self

        def __exit__(self, *a):
            exited.append(self.card)
            return False

    monkeypatch.setattr(slots, "cp", types.SimpleNamespace(
        cuda=types.SimpleNamespace(Device=Device)))
    calls = []
    import kindi.spec as spec
    monkeypatch.setattr(spec, "argmaxes", lambda eng, m: [0] * m)

    class SS:
        lock = threading.RLock()
        views = [{"M": None, "conv": None, "Kc": None, "Vc": None}] * 2
        s = types.SimpleNamespace(card=3, chunk={"T": 8})
        batch = {1: types.SimpleNamespace(
            plan=types.SimpleNamespace(rv=types.SimpleNamespace(set=lambda arr: None)),
            launch=lambda vals=None: None)}

        def activate(self, k):
            self.active = k
            calls.append(k)

    ss = SS()
    ss.active = 0
    ss.eng = types.SimpleNamespace(chunk_ok=False, ctx=32)
    slot = slots.Slot(ss, None, 1)
    acquired = threading.Event()
    result = []

    def contender():
        result.append(slots.SlotSet.step(ss, {0: (1, 0)}))
        acquired.set()

    with slot.state_guard():
        assert ss.active == 1
        t = threading.Thread(target=contender, daemon=True)
        t.start()
        time.sleep(0.05)
        assert not acquired.is_set(), "another slot pass ran during the state barrier"
        assert calls == [1]
    t.join(2.0)
    assert acquired.is_set() and result == [{0: 0}]
    assert calls == [1, 0] and ss.active == 0
    assert entered == [3, 3] and exited == [3, 3]


def test_slot_state_hooks_run_with_the_slot_active(monkeypatch):
    calls = []
    monkeypatch.setattr(slots, "cp", types.SimpleNamespace(
        cuda=types.SimpleNamespace(Device=lambda card: contextlib.nullcontext())))

    class _Base(object):
        chunk_ok = False

        def state_restored(self, n=None):
            calls.append(("state_restored", ss.active, n))

        def kv_changed(self):
            calls.append(("kv_changed", ss.active))

    class _SS(object):
        def __init__(self):
            self.lock = threading.RLock()
            self.active = -1
            self.views = [{"M": [], "conv": [], "Kc": [], "Vc": []},
                          {"M": [], "conv": [], "Kc": [], "Vc": []}]
            self.eng = _Base()
            self.s = types.SimpleNamespace(chunk={"T": 8}, card=0)

        def activate(self, k):
            self.active = k

    ss = _SS()
    batcher = types.SimpleNamespace(done=lambda k: None)
    slot = slots.Slot(ss, batcher, 1)
    slot.state_restored(5)
    slot.kv_changed()
    assert calls == [("state_restored", 1, 5), ("kv_changed", 1)]
