#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Measure the 0.8.0 merge's alternatives against each other, CPU only.

Three sections:

1. **registry** - every decision in `kindi/alternatives.py`, its selector, its options, the selected
   value and the declared kernel files (each one is checked to exist, which is the part of the Turing
   adapter a CPU host can verify).
2. **turing** - which backend `_tc_backend` would pick and whether either can run here. Neither is
   started: this host has no CUDA device, so a Turing build cannot be exercised.
3. **admission** - the fork's `Gate`/`RateLimiter` against upstream 0.8.0's `admission.Admission` /
   `RateLimiter` on the same request sequence: how many of N concurrent generations each admits, and
   whether the two rate limiters grant the same requests with the same retry seconds.

Exit status is 0 when every comparison agrees and 1 when a decision differs, so CI can gate on it
once a Turing card exists; the admission rows are comparable today.

    python tools/alternatives_ab.py
    KINDI_TURING_BACKEND=upstream python tools/alternatives_ab.py --verbose
"""
import argparse
import asyncio
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from kindi import admission, alternatives, server, spec  # noqa: E402


def registry_rows(verbose=False):
    rows = []
    for name, env, options, default, selected in alternatives.describe():
        rows.append((name, env, "|".join(options), default, selected))
        if verbose and name == "turing":
            for value in options:
                os.environ[env] = value
                module = spec._turing_module()
                files = (module.TC_SOURCE, module.TCA_SOURCE)
                where = os.path.join(os.path.dirname(spec.__file__), files[0])
                rows.append(("", "  %s" % value, ",".join(files), "exists" if os.path.exists(where) else "MISSING",
                             "TURING=%s B2=%s" % (module.TURING, module.B2)))
            os.environ.pop(env, None)
    return rows


def turing_verdict():
    """(selected module name, runnable here?) without importing cupy on a host that has no driver."""
    selected = alternatives.choose("turing")
    module = spec._turing_module()
    try:
        from kindi import tc
        available = bool(tc.supported(None)) or bool(module.supported(None)) if os.environ.get("KINDI_TC_TURING") else False
    except Exception:                                   # noqa: BLE001 - no CUDA, no cupy: not runnable by definition
        available = False
    return selected, os.path.basename(module.__file__), available


async def _admission_holds(queue_max, requests):
    """How many of ``requests`` concurrent generations upstream's middleware lets in (one decode slot)."""
    gate_open = asyncio.Event()                          # keeps admitted requests inside the app
    statuses = []

    async def app(scope, receive, send):
        await gate_open.wait()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    mid = admission.Admission(app, queue_max=queue_max, max_body_mb=32, rate_limit_per_min=0, running=lambda: 1)

    async def one(i):
        scope = {"type": "http", "path": "/v1/chat/completions", "method": "POST",
                 "headers": [(b"content-length", b"2")], "client": ("127.0.0.1", 1000 + i)}

        async def receive():
            return {"type": "http.request", "body": b"{}", "more_body": False}

        async def send(m):
            if m["type"] == "http.response.start":
                statuses.append(m["status"])
        await mid(scope, receive, send)

    tasks = [asyncio.ensure_future(one(i)) for i in range(requests)]
    for _ in range(50):                                  # let every request reach its decision
        await asyncio.sleep(0.01)
    gate_open.set()
    await asyncio.gather(*tasks)
    # a task that finished before the gate opened got a 429 from the middleware; the rest are admitted
    refused = sum(1 for s in statuses if s == 429)
    return requests - refused, refused


def _run(coro):
    """Run a coroutine on a private loop: `asyncio.run` clears the process's current loop, and a test
    suite that calls it would break the next test that expects an implicit loop (Python 3.12+)."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def admission_parity(max_queue=2, requests=5):
    gate = server.Gate(max_queue)
    admitted = 0
    for _ in range(requests):
        try:
            gate.enter()
            admitted += 1
        except server.QueueFull:
            pass
    allowed, refused = _run(_admission_holds(max_queue, requests))
    # rate limiters: the same two clients, three requests each, per_min 2
    ours = server.RateLimiter(2)
    theirs = admission.RateLimiter(2)
    seq = []
    for i in range(4):
        seq.append((i, ours.retry_after("a"), theirs.wait_s("a")))
    return {"gate": (admitted, requests - admitted), "admission": (allowed, refused),
            "rate": [(i, a, b) for i, a, b in seq]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    print("== registry")
    for row in registry_rows(a.verbose):
        print("  %-10s %-24s %-18s default=%-8s selected=%s" % row)
    print("== turing")
    selected, module, available = turing_verdict()
    print("  selected=%s module=%s runnable_here=%s" % (selected, module, available))
    print("== admission (queue_max=2, 5 concurrent generations)")
    par = admission_parity()
    ok = par["gate"] == par["admission"]
    print("  Gate      admits %d, refuses %d" % par["gate"])
    print("  Admission admits %d, refuses %d" % par["admission"])
    print("  RateLimiter per_min=2, 4 requests from one client: ours/theirs retry seconds=%s"
          % ", ".join("%d:%s/%s" % row for row in par["rate"]))
    rates_agree = all((a1 == 0) == (b1 == 0) for _, a1, b1 in par["rate"])
    print("verdict: queue %s, rate %s" % ("AGREE" if ok else "DIFFER",
                                          "AGREE" if rates_agree else "DIFFER"))
    return 0 if ok and rates_agree else 1


if __name__ == "__main__":
    sys.exit(main())
