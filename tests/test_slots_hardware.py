"""Hardware validation of decode-slot KV barriers and cancellation on CPU and Arc engines.

Run with a real pack on each engine:

    KINDI_CPU_PACK=/path/to/bonsai-2b \
    KINDI_ARC_PACK=/path/to/bonsai-2b \
    python -m pytest -q tests/test_slots_hardware.py

The CPU and Arc engines have no shared batched plan; `slots.EngineSlots` gives each slot
its own engine and state and runs one pass per writing slot under the shared slot lock.
This suite boots the real server with KINDI_SLOTS=2 and checks concurrent token-exact
requests, KV save/restore while the other slot runs a blocked batched pass (state copies
must never overlap it), cancelled KV save/restore, and a streaming disconnect with no slot
leak.  It is skipped unless the matching pack environment variable points at a real pack.
"""
import asyncio
import concurrent.futures
import contextlib
import json
import os
import threading
import time

import pytest

fastapi = pytest.importorskip("fastapi")
TestClient = pytest.importorskip("fastapi.testclient").TestClient

from kindi import kvsave, server  # noqa: E402
from kindi.config import DEFAULTS  # noqa: E402

pytestmark = [pytest.mark.hardware]


def _pack(kind):
    if kind == "arc":
        pack = os.environ.get("KINDI_ARC_PACK")
    else:
        pack = os.environ.get("KINDI_CPU_PACK")
    if not pack or not os.path.isfile(os.path.join(pack, "kindi_pack.json")):
        return None
    return pack


class _Monitor(object):
    """Records locked batched passes and engine state copies and flags any overlap."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.active_pass = 0
            self.active_copy = 0
            self.overlaps = []
            self.passes = 0
            self.batch_rows = []
            self.copy_counts = {"export": 0, "import": 0}
            self.max_copies = 0

    def begin_pass(self, rows):
        with self.lock:
            if self.active_copy:
                self.overlaps.append(("pass_during_copy", rows))
            self.active_pass += 1
            self.passes += 1
            self.batch_rows.append(tuple(rows))

    def end_pass(self):
        with self.lock:
            self.active_pass -= 1

    def begin_copy(self, kind):
        with self.lock:
            if self.active_pass:
                self.overlaps.append(("copy_during_pass", kind))
            self.active_copy += 1
            self.max_copies = max(self.max_copies, self.active_copy)
            self.copy_counts[kind] += 1

    def end_copy(self):
        with self.lock:
            self.active_copy -= 1


def _instrument(K, monitor, monkeypatch):
    ss = K.eng.slots
    original_step = ss.step

    def traced_step(rows, keep=None):
        # RLock is reentrant on this thread: the monitor interval covers the whole
        # locked pass, including the inner EngineSlots.step lock acquisition.
        with ss.lock:
            monitor.begin_pass(tuple(sorted(rows)))
            try:
                return original_step(rows, keep)
            finally:
                monitor.end_pass()

    monkeypatch.setattr(ss, "step", traced_step)
    real_export = kvsave._Dense.state_export
    real_import = kvsave._Dense.state_import

    def traced_export(self):
        monitor.begin_copy("export")
        try:
            return real_export(self)
        finally:
            monitor.end_copy()

    def traced_import(self, blob):
        monitor.begin_copy("import")
        try:
            return real_import(self, blob)
        finally:
            monitor.end_copy()

    monkeypatch.setattr(kvsave._Dense, "state_export", traced_export)
    monkeypatch.setattr(kvsave._Dense, "state_import", traced_import)


@pytest.fixture(params=["cpu", "arc"])
def slots_hw(request, monkeypatch, tmp_path):
    kind = request.param
    pack = _pack(kind)
    if pack is None:
        pytest.skip("set KINDI_CPU_PACK / KINDI_ARC_PACK to run the %s slot hardware test" % kind)
    env_names = ["KINDI_DEVICE", "KINDI_SLOTS", "KINDI_SLOTS_WAIT_MS", "KINDI_SLOTS_DEBUG",
                 "KINDI_TC", "KINDI_TP", "KINDI_SPEC", "KINDI_MTP_HEAD", "KINDI_SPEC_PACK",
                 "KINDI_SPEC_DRAFT_HEAD", "KINDI_DSPINE", "KINDI_TANDEM", "KINDI_HEAD",
                 "KINDI_KV", "KINDI_INTEL_RESIDENT", "KINDI_INTEL_ATTN", "KINDI_INTEL_PREFILL"]
    saved = {name: os.environ.get(name) for name in env_names}
    os.environ["KINDI_DEVICE"] = "intel" if kind == "arc" else "cpu"
    os.environ["KINDI_SLOTS"] = "2"
    os.environ["KINDI_SLOTS_WAIT_MS"] = "100"
    for name in env_names:
        if name not in ("KINDI_DEVICE", "KINDI_SLOTS", "KINDI_SLOTS_WAIT_MS"):
            os.environ.pop(name, None)
    app = None
    K = None
    try:
        cfg = dict(DEFAULTS)
        cfg.update(pack=pack, model_name="%s-slots" % kind, ctx=1024, host="127.0.0.1", port=8095,
                   api_key="", state_dir=str(tmp_path / "state"), head="exact", max_tokens=8,
                   temperature=0.0, top_p=1.0, top_k=0)
        app = server.create_app(cfg, log=lambda *a: None)
        K = app.state.kindi
        assert len(getattr(K, "slot_views", None) or ()) == 2, "KINDI_SLOTS=2 did not create two views"
        assert len(K.eng.slots.engines) == 2
        monitor = _Monitor()
        _instrument(K, monitor, monkeypatch)
        with TestClient(app) as client:
            yield client, K, monitor, kind
    finally:
        if K is not None:
            try:
                K.close()
            except Exception:  # noqa: BLE001 - best-effort test teardown
                pass
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _chat(client, prompt, max_tokens=4, stream=False):
    return client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, "top_p": 1.0, "top_k": 0,
        "max_tokens": max_tokens, "stream": stream})


def _content(response):
    return response.json()["choices"][0]["message"]["content"]


def _wait_until(pred, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False


def _asgi_post(app, path, payload, *, on_body=None, task_cancel=None):
    raw = json.dumps(payload).encode()
    gone = asyncio.Event()

    async def scenario():
        async def receive():
            nonlocal first
            if first:
                first = False
                return {"type": "http.request", "body": raw, "more_body": False}
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if on_body is not None:
                on_body(message, gone)

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(),
                 "query_string": b"", "root_path": "",
                 "headers": [(b"content-type", b"application/json"),
                             (b"content-length", str(len(raw)).encode())],
                 "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 8000)}
        first = True
        task = asyncio.ensure_future(app(scope, receive, send))
        if task_cancel is not None:
            await task_cancel(task)
            return None
        return await asyncio.wait_for(task, 20.0)

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(scenario())
    finally:
        loop.close()


def _swap_method(obj, name, wrapper):
    had = name in vars(obj)
    old = vars(obj).get(name)

    def restore():
        if had:
            setattr(obj, name, old)
        else:
            try:
                delattr(obj, name)
            except AttributeError:
                pass

    setattr(obj, name, wrapper)
    return restore


@contextlib.contextmanager
def _blocked_slot0_request(K, client, prompt, max_tokens=2):
    """Hold slot 0 inside a real engine step while slot 1 stays free for KV work."""
    held1 = K.checkout_slot(1)
    eng0 = K.eng.slots.engines[0]
    entered, gate = threading.Event(), threading.Event()
    original_step = eng0.step

    def blocked_step(tok, pos):
        entered.set()
        assert gate.wait(20.0), "slot 0 step gate timed out"
        return original_step(tok, pos)

    restore_step = _swap_method(eng0, "step", blocked_step)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    request = None
    try:
        request = pool.submit(_chat, client, prompt, max_tokens)
        assert entered.wait(20.0), "slot 0 never reached its blocked batched pass"
        K.release_slot(held1)
        held1 = None
        yield gate, request
    finally:
        gate.set()
        try:
            if request is not None:
                request.result(timeout=60)
        finally:
            restore_step()
            pool.shutdown(wait=True)
            if held1 is not None:
                K.release_slot(held1)


def test_concurrent_slots_save_restore_cancellation_and_disconnect(slots_hw):
    client, K, monitor, kind = slots_hw
    views = K.slot_views
    prompt_a = "The capital of France is"
    prompt_b = "The capital of Spain is"

    # 1. Concurrent decode: two slots run at once, their outputs match the
    #    single-request baselines, and the batcher produces a two-row pass.
    baseline = {}
    for prompt in (prompt_a, prompt_b):
        r = _chat(client, prompt, max_tokens=10)
        assert r.status_code == 200, r.text
        baseline[prompt] = _content(r)
    monitor.reset()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(_chat, client, prompt_a, 10)
        fb = pool.submit(_chat, client, prompt_b, 10)
        ra, rb = fa.result(timeout=60), fb.result(timeout=60)
    assert ra.status_code == rb.status_code == 200, (ra.text, rb.text)
    assert _content(ra) == baseline[prompt_a]
    assert _content(rb) == baseline[prompt_b]
    assert any(len(rows) >= 2 for rows in monitor.batch_rows), monitor.batch_rows
    assert monitor.overlaps == []
    assert len(K.slot_free) == 2 and all(not v._checked_out for v in views)
    assert not K.batcher.writing and not K.batcher.pending and not K.batcher.results
    assert client.get("/health").json()["slots"]["n"] == 2

    # 2. Prepare a saved session on slot 1 while slot 0 is held so the request
    #    cannot land on slot 0, then overwrite slot 1 with another request.
    prompt_other = "Count from one to five:"
    held0 = K.checkout_slot(0)
    try:
        r1 = _chat(client, prompt_a, max_tokens=4)
        assert r1.status_code == 200, r1.text
        saved_reply = _content(r1)
    finally:
        K.release_slot(held0)
    r = client.post("/v1/kv/save", json={"key": "slot1-snap", "slot": 1, "where": "ram"})
    assert r.status_code == 200, r.text
    saved_tokens = r.json()["tokens"]
    assert saved_tokens >= 1

    held0 = K.checkout_slot(0)
    try:
        r2 = _chat(client, prompt_other, max_tokens=2)
        assert r2.status_code == 200, r2.text
    finally:
        K.release_slot(held0)

    # Block slot 0's real engine step while holding the slot lock; a KV save or
    # restore on slot 1 must wait for the pass, never copy concurrently with it.
    monitor.reset()
    with _blocked_slot0_request(K, client, "Describe a quiet sea.", 2) as (gate, req):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            save = pool.submit(client.post, "/v1/kv/save",
                               json={"key": "slot1-live-save", "slot": 1, "where": "ram"})
            try:
                assert _wait_until(lambda: views[1]._checked_out, 5.0), "save did not check out slot 1"
                time.sleep(0.2)
                assert not save.done(), "KV save copied state during an active batched pass"
                assert monitor.copy_counts["export"] == 0
            finally:
                gate.set()
            rs = save.result(timeout=30)
            assert rs.status_code == 200, rs.text
        rgen = req.result(timeout=30)
        assert rgen.status_code == 200, rgen.text
    assert monitor.overlaps == [], monitor.overlaps
    assert monitor.copy_counts["export"] >= 1 and monitor.max_copies == 1
    assert len(K.slot_free) == 2 and all(not v._checked_out for v in views)

    # KV restore waits for the active pass on slot 0 and restores slot 1's saved state.
    monitor.reset()
    with _blocked_slot0_request(K, client, "Describe a quiet forest.", 2) as (gate, req):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            restore = pool.submit(client.post, "/v1/kv/restore",
                                  json={"key": "slot1-snap", "slot": 1})
            try:
                assert _wait_until(lambda: views[1]._checked_out, 5.0), "restore did not check out slot 1"
                time.sleep(0.2)
                assert not restore.done(), "KV restore copied state during an active batched pass"
                assert monitor.copy_counts["import"] == 0
            finally:
                gate.set()
            rr = restore.result(timeout=30)
            assert rr.status_code == 200, rr.text
            assert rr.json()["tokens"] == saved_tokens
        rgen = req.result(timeout=30)
        assert rgen.status_code == 200, rgen.text
    assert monitor.overlaps == [], monitor.overlaps
    assert monitor.copy_counts["import"] >= 1 and monitor.max_copies == 1
    assert len(K.slot_free) == 2 and all(not v._checked_out for v in views)

    # The restored slot produces the original reply and resumes the cached prefix.
    held0 = K.checkout_slot(0)
    try:
        r3 = _chat(client, prompt_a, max_tokens=4)
        assert r3.status_code == 200, r3.text
        assert _content(r3) == saved_reply
        assert r3.json()["usage"]["prompt_tokens_details"]["cached_tokens"] >= 1
    finally:
        K.release_slot(held0)

    # 3. Cancelled KV save and restore still wait for the engine job and release the slot.
    for action, key, gate_name in (("save", "cancel-save", "state_export"),
                                   ("restore", "slot1-snap", "state_import")):
        entered, release = threading.Event(), threading.Event()
        current = getattr(kvsave._Dense, gate_name)

        if gate_name == "state_export":
            def blocked(self, _entry=entered, _release=release, _current=current):
                _entry.set()
                assert _release.wait(20.0), "cancelled KV gate timed out"
                return _current(self)
        else:
            def blocked(self, blob, _entry=entered, _release=release, _current=current):
                _entry.set()
                assert _release.wait(20.0), "cancelled KV gate timed out"
                return _current(self, blob)

        old = getattr(kvsave._Dense, gate_name)
        setattr(kvsave._Dense, gate_name, blocked)
        body = {"key": key, "slot": 1}
        if action == "save":
            body["where"] = "ram"

        async def cancel_job(task):
            for _ in range(1000):
                if entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert entered.is_set(), "%s job never reached the engine" % action
            task.cancel()
            await asyncio.sleep(0.05)
            assert not task.done(), "cancelled %s returned before its engine job finished" % action
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 20.0)

        try:
            _asgi_post(client.app, "/v1/kv/" + action, body, task_cancel=cancel_job)
        finally:
            release.set()
            setattr(kvsave._Dense, gate_name, old)
        assert _wait_until(lambda: len(K.slot_free) == 2 and not views[1]._checked_out, 5.0)
        assert K._turn_saves == 0
        assert views[1] in K.slot_free and not views[1]._checked_out
    assert monitor.overlaps == [], monitor.overlaps
    assert monitor.max_copies == 1

    # 4. A streaming client disconnect cancels generation and returns its slot.
    ended = []

    def on_body(message, gone):
        if message.get("type") == "http.response.body" and message.get("body"):
            ended.append(message["body"])
            gone.set()

    _asgi_post(client.app, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "Count from one to twenty:"}],
        "temperature": 0.0, "top_p": 1.0, "top_k": 0,
        "max_tokens": 32, "stream": True}, on_body=on_body)
    assert ended, "the streaming route sent no body"
    assert not any(b"data: [DONE]" in b for b in ended), "the stream finished normally instead of disconnecting"
    assert sum(b.count(b"data: ") for b in ended) < 32, "disconnect did not stop generation early"
    assert _wait_until(lambda: len(K.slot_free) == 2 and all(not v._checked_out for v in views), 5.0)
    assert K._turn_saves == 0 and K._active_cancels == set()
    assert not K.batcher.writing and not K.batcher.pending and not K.batcher.results
    r = _chat(client, prompt_a, max_tokens=2)
    assert r.status_code == 200, r.text
    assert _wait_until(lambda: len(K.slot_free) == 2 and all(not v._checked_out for v in views), 5.0)
    assert monitor.overlaps == [], monitor.overlaps
