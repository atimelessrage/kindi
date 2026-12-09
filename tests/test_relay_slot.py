"""The streaming relay's engine slot: released once, by the pump, only after the pump has stopped.

`kindi.server.relay_sse` runs an SSE producer on the scheduler thread and releases the `Gate` slot in
the pump's `finally`. The bug this pins: the release used to live in the relay's async `finally`,
which (a) never ran when the waiting coroutine was cancelled by a client disconnect during the 30 s
await, leaking the slot, and (b) ran while the pump was still using the engine when that await timed
out, letting the next request start on a busy engine.

CPU only: a fake gate counts releases, a one-thread executor stands in for the scheduler, and the
producer blocks on an Event so the pump is provably still running at each assertion. `wait_s` is a
parameter so the 30 s timeout is simulated at 50 ms instead of waited for.
"""
import asyncio
import concurrent.futures
import inspect
import threading

from kindi import server


class _Gate(object):
    """Counts releases; the relay calls nothing else on a gate."""

    def __init__(self):
        self.releases = 0
        self._lock = threading.Lock()

    def release(self):
        with self._lock:
            self.releases += 1


class _Sched(object):
    """The scheduler's contract as the relay uses it: submit(fn, prio) -> concurrent.futures.Future."""

    def __init__(self):
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    def submit(self, fn, prio=None):
        return self.pool.submit(fn)


class _RejectingSched(object):
    """A scheduler that is already shut down: submit raises before the pump exists."""

    def submit(self, fn, prio=None):
        raise RuntimeError("scheduler closed")


def _run(coro):
    """A private event loop: asyncio.run() clears the process's current loop, which breaks later tests."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


async def _wait_event(event, timeout=2.0):
    for _ in range(int(timeout / 0.01)):
        if event.is_set():
            return True
        await asyncio.sleep(0.01)
    return event.is_set()


async def _wait_release(gate, timeout=2.0):
    for _ in range(int(timeout / 0.01)):
        if gate.releases:
            return
        await asyncio.sleep(0.01)


def test_the_relay_queue_is_bounded_and_backpressures_the_producer():
    """With one free slot, the producer stops at the second chunk until the consumer takes it."""
    gate = _Gate()

    async def scenario():
        loop = asyncio.get_running_loop()
        q = asyncio.Queue(maxsize=1)
        space = threading.BoundedSemaphore(1)
        fut = loop.run_in_executor(None, server._pump_to_queue, loop, q,
                                   iter(["a", "b"]), object(), gate, None, space)
        await asyncio.sleep(0.05)
        assert not fut.done(), "the producer did not block on the full queue"
        assert await asyncio.wait_for(q.get(), 1.0) == "a"
        space.release()
        await asyncio.sleep(0.05)
        assert not fut.done(), "the producer did not block again after one slot was freed"
        assert await asyncio.wait_for(q.get(), 1.0) == "b"
        space.release()
        await asyncio.wait_for(q.get(), 1.0)          # END
        space.release()
        await asyncio.wait_for(fut, 1.0)
        assert gate.releases == 1

    _run(scenario())


def test_end_signal_failure_still_releases_the_gate_once():
    """A closed event loop can raise from the END signal; the gate release is in an inner
    finally so the next request is not blocked behind a dead stream."""
    gate = _Gate()

    class Loop(object):
        def __init__(self):
            self.calls = 0

        def call_soon_threadsafe(self, fn, *args):
            self.calls += 1
            if self.calls == 2:                 # the first item went out; END fails
                raise RuntimeError("event loop closed")
            fn(*args)

    class Queue(object):
        def __init__(self):
            self.items = []

        def put_nowait(self, item):
            self.items.append(item)

    q = Queue()
    try:
        server._pump_to_queue(Loop(), q, iter(["data: a\n\n"]), object(), gate)
    except RuntimeError as exc:
        assert "event loop closed" in str(exc)
    else:
        raise AssertionError("the END-signal failure was swallowed")
    assert q.items == ["data: a\n\n"]
    assert gate.releases == 1


def test_end_signal_failure_terminates_the_real_sse_stream():
    """The helper's gate release alone is not enough: the relay must also stop waiting
    for an END that can never arrive, report the worker failure, and close."""
    gate, sched = _Gate(), _Sched()

    def produce():
        yield "data: a\n\n"

    async def scenario():
        loop = asyncio.get_running_loop()
        real = loop.call_soon_threadsafe
        calls = []

        def fail_end(fn, *args):
            calls.append(1)
            if len(calls) == 2:             # the item went out; END signaling fails
                raise RuntimeError("event loop closed")
            return real(fn, *args)

        loop.call_soon_threadsafe = fail_end
        try:
            gen = server.relay_sse(produce, 0, lambda: {"n": 1}, threading.Event(), gate,
                                  keepalive_s=0.01, wait_s=0.5, sched=sched)
            assert await gen.__anext__() == "data: a\n\n"
            error = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
            assert "server_error" in error
            try:
                await asyncio.wait_for(gen.__anext__(), timeout=1.0)
            except StopAsyncIteration:
                pass
            else:
                raise AssertionError("the stream stayed open after the worker failed")
            assert gate.releases == 1
        finally:
            loop.call_soon_threadsafe = real

    _run(scenario())
    sched.pool.shutdown(wait=True)


def test_a_disconnect_does_not_leave_a_pending_queue_get():
    """`_relay_next` creates a Queue.get task. A client disconnect while it waits must
    cancel and consume that task, not leave it pending on the event loop."""
    gate, sched = _Gate(), _Sched()
    stop = threading.Event()

    def produce():
        yield "data: a\n\n"
        stop.wait(5)

    async def scenario():
        gen = server.relay_sse(produce, 0, lambda: {"n": 1}, threading.Event(), gate,
                              keepalive_s=1.0, wait_s=0.05, sched=sched)
        assert await gen.__anext__() == "data: a\n\n"
        await gen.aclose()
        stop.set()
        await _wait_release(gate)
        await asyncio.sleep(0.05)
        pending = [t for t in asyncio.all_tasks()
                   if t is not asyncio.current_task() and not t.done()
                   and "Queue.get" in repr(t.get_coro())]
        assert pending == []

    _run(scenario())
    sched.pool.shutdown(wait=True)


def test_the_production_await_is_thirty_seconds():
    assert inspect.signature(server.relay_sse).parameters["wait_s"].default == 30.0


def test_a_cancelled_stream_releases_the_slot_exactly_once_after_the_pump_stops():
    gate, sched = _Gate(), _Sched()
    cancel, inside, stop, stopped = threading.Event(), threading.Event(), threading.Event(), threading.Event()

    def produce():
        try:
            yield "data: a\n\n"
            inside.set()                  # the pump is inside produce() from here
            stop.wait(5)
        finally:
            stopped.set()

    async def scenario():
        gen = server.relay_sse(produce, 0, lambda: {"n": 1}, cancel, gate,
                              keepalive_s=0.01, wait_s=0.05, sched=sched)
        assert await gen.__anext__() == "data: a\n\n"
        assert await _wait_event(inside), "the pump never reached the producer"
        await gen.aclose()                # the client disconnects mid-pump
        assert cancel.is_set(), "a disconnect must cancel the engine at its next token"
        assert gate.releases == 0, "the slot was released while the pump still held the engine"
        stop.set()
        assert await _wait_event(stopped)
        await _wait_release(gate)
        assert gate.releases == 1
        await gen.aclose()                # closing an already closed generator must not release again
        assert gate.releases == 1

    _run(scenario())
    sched.pool.shutdown(wait=True)


def test_the_thirty_second_timeout_does_not_release_the_slot_while_the_pump_runs():
    """The simulated 30 s await: the waiter gives up, the pump keeps going, the slot stays held."""
    gate, sched = _Gate(), _Sched()
    cancel, inside, stop, stopped = threading.Event(), threading.Event(), threading.Event(), threading.Event()

    def produce():
        try:
            yield "data: a\n\n"
            inside.set()
            stop.wait(5)
        finally:
            stopped.set()

    async def scenario():
        gen = server.relay_sse(produce, 0, lambda: {"n": 1}, cancel, gate,
                              keepalive_s=0.01, wait_s=0.05, sched=sched)
        assert await gen.__anext__() == "data: a\n\n"
        assert await _wait_event(inside)
        await gen.aclose()
        await asyncio.sleep(0.15)         # three times wait_s: the await has timed out by now
        assert gate.releases == 0, "the slot was released while the pump was still running"
        stop.set()
        assert await _wait_event(stopped)
        await _wait_release(gate)
        assert gate.releases == 1, "the pump must release its own slot when it finally stops"

    _run(scenario())
    sched.pool.shutdown(wait=True)


def test_a_producer_error_is_reported_and_releases_the_slot_once():
    """The worker exception must not remain only on an unretrieved future: the stream
    already started, so the relay sends a fallback error event and then ends."""
    gate, sched = _Gate(), _Sched()

    def produce():
        yield "data: a\n\n"
        raise RuntimeError("engine died")

    async def scenario():
        gen = server.relay_sse(produce, 0, lambda: {"n": 1}, threading.Event(), gate,
                              keepalive_s=0.01, wait_s=0.05, sched=sched)
        assert await gen.__anext__() == "data: a\n\n"
        error = await gen.__anext__()
        assert error.startswith("data: ") and "server_error" in error
        try:
            await gen.__anext__()
        except StopAsyncIteration:
            pass
        else:
            raise AssertionError("the stream continued after its worker failed")
        assert gate.releases == 1

    _run(scenario())
    sched.pool.shutdown(wait=True)


def test_a_submit_failure_releases_the_slot_without_a_pump():
    """submit() used to run before the try, so a closed scheduler leaked the request's slot forever."""
    gate = _Gate()

    async def scenario():
        gen = server.relay_sse(lambda: iter(()), 0, lambda: {"n": 1}, threading.Event(), gate,
                              keepalive_s=0.01, wait_s=0.05, sched=_RejectingSched())
        try:
            await gen.__anext__()
        except RuntimeError as e:
            assert "scheduler closed" in str(e)
        else:
            raise AssertionError("the submit failure was swallowed")
        assert gate.releases == 1
        await gen.aclose()
        assert gate.releases == 1

    _run(scenario())


def test_a_finished_stream_releases_the_slot_once():
    gate, sched = _Gate(), _Sched()

    def produce():
        yield "data: a\n\n"
        yield "data: b\n\n"

    async def scenario():
        out = []
        async for chunk in server.relay_sse(produce, 0, lambda: {"n": 1}, threading.Event(), gate,
                                            keepalive_s=0.01, wait_s=0.05, sched=sched):
            out.append(chunk)
        assert out == ["data: a\n\n", "data: b\n\n"]
        assert gate.releases == 1

    _run(scenario())
    sched.pool.shutdown(wait=True)


def test_a_tiny_keepalive_emits_a_progress_comment():
    """The relay's waiting path, not just the parser: a 10 ms keepalive emits the SSE comment."""
    gate, sched = _Gate(), _Sched()
    stop = threading.Event()

    def produce():
        yield "data: a\n\n"
        stop.wait(5)

    async def scenario():
        gen = server.relay_sse(produce, 0, lambda: {"n": 1}, threading.Event(), gate,
                              keepalive_s=0.01, wait_s=0.05, sched=sched)
        assert await gen.__anext__() == "data: a\n\n"
        chunk = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
        assert chunk.startswith(": kindi progress ")
        await gen.aclose()
        stop.set()
        await _wait_release(gate)

    _run(scenario())
    sched.pool.shutdown(wait=True)
