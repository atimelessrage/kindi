"""Hardware-gated end-to-end check of the Arc server path.

Run on a host with an Arc card, a measured Bonsai pack and the OpenCL loader:

    KINDI_ARC_PACK=/path/to/bonsai-2b python -m pytest -q tests/test_intel_server.py

It is skipped everywhere else.  One test is teacher-forced token identity against
the CPU engine (the oracle `kindi intel-step` uses); one is the server cache: a
saved opening is written, the engine is reset, and the restored state must produce
the CPU's next token.  One is `cache.Runner`: a branch that shares a prefix
restores the boundary checkpoint, including the device-side recurrent state, and
must agree with a fresh CPU read of the same branch.  A parked conversation is
resumed after an unrelated one and must agree with a fresh CPU read, full logits
included; that pins the K/V mirror upload in `_unpark`.  The HTTP test boots the real
app and checks that a streamed reply equals the non-stream reply and that
`/health` and `/metrics` count the requests; it covers the M4 2B path.
"""
import gc
import json
import os

import numpy as np
import pytest

PACK = os.environ.get("KINDI_ARC_PACK")
PACK_NAME = os.path.basename(os.path.normpath(PACK)) if PACK else "arc"
pytestmark = [pytest.mark.hardware,
              pytest.mark.skipif(not PACK, reason="set KINDI_ARC_PACK to a measured Bonsai pack on an Arc host")]


def _quiet(*args, **kwargs):
    pass


def _close_engine(eng):
    """Close an ArcEngine after dropping test method spies that would form a cycle."""
    step = getattr(eng, "step_impl", None)
    if step is not None:
        vars(step).pop("prefill_batch", None)
    eng.close()


@pytest.fixture(autouse=True)
def _collect_engine_memory():
    """Return cyclic garbage after each hardware test so host memory stays bounded."""
    yield
    gc.collect()



def _require_trit_pack(eng):
    """Let a hardware run prove which pack layout it exercised, not only its command line.

    The same test is useful on the 4-trit and 5-trit packs.  A run that has to prove a
    particular layout sets KINDI_ARC_EXPECT_TRIT_PACK; the unset default keeps the
    existing generic hardware invocation working.
    """
    expected = os.environ.get("KINDI_ARC_EXPECT_TRIT_PACK")
    if expected is None:
        return
    got = (getattr(eng, "man", None) or {}).get("trit_pack")
    got = 4 if got in (None, 0) else got
    assert str(got) == str(expected), "pack layout is %r, expected %r" % (got, expected)


@pytest.fixture
def arc_app(tmp_path):
    """The real HTTP app over the Arc engine, so M4's stream/metrics claims are pinned."""
    from fastapi.testclient import TestClient

    from kindi import server
    from kindi.config import DEFAULTS

    clear = ["KINDI_SPEC", "KINDI_MTP_HEAD", "KINDI_SPEC_PACK", "KINDI_SPEC_DRAFT_HEAD",
             "KINDI_DSPINE", "KINDI_TANDEM", "KINDI_INTEL_RESIDENT", "KINDI_INTEL_ATTN",
             "KINDI_INTEL_SERVER_RESIDENT", "KINDI_KV"]
    saved = {name: os.environ.get(name) for name in ["KINDI_DEVICE"] + clear}
    os.environ["KINDI_DEVICE"] = "intel"
    for name in clear:
        os.environ.pop(name, None)
    try:
        cfg = dict(DEFAULTS)
        cfg.update(pack=PACK, model_name=PACK_NAME, ctx=1024, host="127.0.0.1",
                   port=8094, api_key="", state_dir=str(tmp_path / "arc-state"),
                   head="exact", max_tokens=8, temperature=0.0, top_p=1.0, top_k=0)
        app = server.create_app(cfg, log=_quiet)
        try:
            with TestClient(app) as client:
                yield client
        finally:
            # TestClient does not run kindi.server.serve()'s teardown, so close the real
            # engine (its host pack mapping and device buffers) before the next test.
            kindi = getattr(getattr(app, "state", None), "kindi", None)
            if kindi is not None and hasattr(kindi, "close"):
                kindi.close()
            if getattr(app, "state", None) is not None:
                app.state.kindi = None
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def test_the_arc_http_route_streams_the_same_reply_and_counts_metrics(arc_app):
    body = {"messages": [{"role": "user", "content": "The capital of France is"}],
            "temperature": 0, "max_tokens": 8}
    non_stream = arc_app.post("/v1/chat/completions", json=body)
    assert non_stream.status_code == 200, non_stream.text
    content = non_stream.json()["choices"][0]["message"]["content"]
    usage = non_stream.json()["usage"]
    assert isinstance(content, str) and content

    streamed = []
    with arc_app.stream("POST", "/v1/chat/completions", json=dict(body, stream=True)) as response:
        assert response.status_code == 200, response.text
        for line in response.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            delta = json.loads(line[6:])["choices"][0]["delta"]
            streamed.append(delta.get("content") or "")
    assert "".join(streamed) == content

    health = arc_app.get("/health").json()
    assert health["runtime"]["engine"] == "ArcEngine"
    assert health["model"] == PACK_NAME
    assert health["stats"]["requests"] == 2
    assert health["stats"]["completion_tokens"] == usage["completion_tokens"] * 2
    assert health["stats"]["errors"] == 0
    metrics = arc_app.get("/metrics").text
    counters = {}
    for line in metrics.splitlines():
        if line and not line.startswith("#"):
            name, value = line.rsplit(" ", 1)
            counters[name] = float(value)
    assert counters["kindi_requests_total"] == 2
    assert counters["kindi_prompt_tokens_total"] == usage["prompt_tokens"] * 2
    assert counters["kindi_completion_tokens_total"] == usage["completion_tokens"] * 2


def test_the_arc_token_axis_prefill_is_token_exact():
    """The finding-4/8 gate: a chunked token-axis prefill must decode the CPU's token.

    The batch path is compared with the CPU oracle, not with the Arc per-token loop, so a
    shared mistake in the host math cannot hide.  `pf_T > 1` proves the prompt went through
    more than one row per launch; a prompt longer than `pf_T` exercises the split at the
    chunk boundary too.  A second pass decodes a prefix first, so the chunk syncs device
    state instead of starting from the reset arrays.
    """
    from kindi import cpu, intel_engine

    ctx = int(os.environ.get("KINDI_ARC_CTX", "2048"))
    prefix = [128, 2562, 2027, 31823, 500, 600, 700, 800, 900, 1000, 1100, 1200,
              1300, 1400, 1500, 1600, 1700]
    eng = intel_engine.ArcEngine(PACK, ctx=ctx, log=_quiet)
    ref = cpu.Engine(PACK, ctx=ctx, threads=2, log=None)
    try:
        _require_trit_pack(eng)
        assert eng.step_impl.pf_T > 1
        calls = []
        orig = eng.step_impl.prefill_batch

        def spy(toks, pos):
            calls.append(len(toks))
            return orig(toks, pos)

        eng.step_impl.prefill_batch = spy
        eng.feed_batch(prefix[:-1], 0)
        assert any(n > 1 for n in calls), calls
        got = eng.step(prefix[-1], len(prefix) - 1)
        for pos, tok in enumerate(prefix[:-1]):
            ref.feed(tok, pos)
        want = ref.step(prefix[-1], len(prefix) - 1)
        assert got == want, (got, want)
        np.testing.assert_allclose(eng.ylog, ref.logits, atol=2e-3, rtol=2e-3)

        # A chunk after a decoded prefix must sync the device state first, not reuse
        # the zero host arrays from reset.
        eng.reset()
        ref.reset()
        for pos, tok in enumerate(prefix[:4]):
            eng.feed(tok, pos)
            ref.feed(tok, pos)
        eng.feed_batch(prefix[4:-1], 4)
        for pos, tok in enumerate(prefix[4:-1], start=4):
            ref.feed(tok, pos)
        got = eng.step(prefix[-1], len(prefix) - 1)
        want = ref.step(prefix[-1], len(prefix) - 1)
        assert got == want, (got, want)
        np.testing.assert_allclose(eng.ylog, ref.logits, atol=2e-3, rtol=2e-3)
    finally:
        _close_engine(eng)
        ref.close()


def test_the_arc_5_trit_token_axis_prefill_is_token_exact():
    """The 5-trit split/reduce kernels on a 5-trit pack; skipped on a 4-trit run.

    The oracle here is the Arc per-token loop, not CPU: the 5-trit pack is a probe layout
    and the CPU 5-trit loader is not part of this gate.
    """
    from kindi import intel_engine

    ctx = int(os.environ.get("KINDI_ARC_CTX", "2048"))
    prefix = [128, 2562, 2027, 31823, 500, 600, 700]
    eng = intel_engine.ArcEngine(PACK, ctx=ctx, log=_quiet)
    try:
        if not eng.g5:
            pytest.skip("set KINDI_ARC_PACK to a 5-trit pack for this gate")
        calls = []
        orig = eng.step_impl.prefill_batch

        def spy(toks, pos):
            calls.append(len(toks))
            return orig(toks, pos)

        eng.step_impl.prefill_batch = spy
        eng.feed_batch(prefix[:-1], 0)
        assert any(n > 1 for n in calls), calls
        got = eng.step(prefix[-1], len(prefix) - 1)
        got_logits = eng.ylog.copy()
        eng.reset()
        for pos, tok in enumerate(prefix[:-1]):
            eng.feed(tok, pos)
        want = eng.step(prefix[-1], len(prefix) - 1)
        assert got == want, (got, want)
        np.testing.assert_allclose(got_logits, eng.ylog, atol=2e-3, rtol=2e-3)
    finally:
        _close_engine(eng)


def test_the_arc_feed_batch_restores_a_checkpoint_between_chunks(tmp_path):
    """Checkpoint safety: a restored batch chunk must continue the CPU's branch.

    `batch_max` is set to the kernel width so cache.Runner feeds the prompt through
    `feed_batch` and takes its checkpoint at a chunk boundary.
    """
    from kindi import cache, cpu, intel_engine

    ctx = int(os.environ.get("KINDI_ARC_CTX", "2048"))
    eng = intel_engine.ArcEngine(PACK, ctx=ctx, log=_quiet)
    eng.batch_max = eng.step_impl.pf_T
    ref = cpu.Engine(PACK, ctx=ctx, threads=2, log=None)
    cfg = {"checkpoint_every": 4, "park_max": 0, "prefix_max": 2, "prefix_min": 1,
           "checkpoint_budget_mb": 0, "state_dir": str(tmp_path / "state"),
           "turn_save": 0, "turn_keep": 0, "turn_disk_mb": 1, "turn_min": 64}
    first = [128, 2562, 2027, 31823, 500, 600, 700, 800, 900, 1000]
    boundary = len(first) - 1
    runner = None
    try:
        calls = []
        orig = eng.step_impl.prefill_batch

        def spy(toks, pos):
            calls.append(len(toks))
            return orig(toks, pos)

        eng.step_impl.prefill_batch = spy
        runner = cache.Runner(eng, cfg, "arc-batch", _quiet)
        runner.prepare(first, boundary, boundary)
        assert any(n > 1 for n in calls), calls
        branch = first[:-1] + [2028]
        nxt, cached = runner.prepare(branch, boundary, boundary)
        assert cached >= 4, cached
        for pos, tok in enumerate(branch[:-1]):
            ref.feed(tok, pos)
        want = ref.step(branch[-1], len(branch) - 1)
        assert nxt == want, (nxt, want)
        np.testing.assert_allclose(eng.ylog, ref.logits, atol=2e-3, rtol=2e-3)
    finally:
        if runner is not None:
            runner.openings.close()
        _close_engine(eng)
        ref.close()


def test_the_arc_server_path_is_token_exact_and_resumes_a_saved_opening(tmp_path):
    from kindi import cache, cpu, intel_engine

    ctx = int(os.environ.get("KINDI_ARC_CTX", "2048"))
    prefix = [128, 2562, 2027, 31823]
    eng = intel_engine.ArcEngine(PACK, ctx=ctx, log=_quiet)
    # The server now runs the resident layer loop with a host K/V mirror, so the
    # device cache is allocated and the host view is filled lazily at saves.
    assert eng.step_impl.use_resident is True
    assert eng.step_impl.use_attn is True
    assert eng.step_impl.Kdev is not None and eng.step_impl.Vdev is not None
    assert eng.report["kv"]["device_bytes"] > 0
    ref = cpu.Engine(PACK, ctx=ctx, threads=2, log=None)
    try:
        for pos, tok in enumerate(prefix[:-1]):
            eng.feed(tok, pos)
            ref.feed(tok, pos)
        toks = list(prefix)
        pos = len(prefix) - 1
        for _ in range(3):
            got = eng.step(toks[-1], pos)
            want = ref.step(toks[-1], pos)
            assert got == want, (pos, toks[-1], got, want)
            np.testing.assert_allclose(eng.ylog, ref.logits, atol=2e-3, rtol=2e-3)
            toks.append(want)
            pos += 1

        # A saved opening of every token but the last: reset, restore, then the
        # last token must decode exactly as the uninterrupted CPU state does.
        eng.reset()
        ref.reset()
        for p, tok in enumerate(prefix[:-1]):
            eng.feed(tok, p)
            ref.feed(tok, p)
        openings = cache.Openings(eng, str(tmp_path / "openings"), 2, _quiet)
        state = prefix[:-1]
        openings.save(state, [m.copy() for m in eng.M], [c.copy() for c in eng.conv])
        eng.reset()
        p, _Ms, _Cs = openings.load(openings.key_of(state))
        assert p == len(state)
        got = eng.step(prefix[-1], len(prefix) - 1)
        want = ref.step(prefix[-1], len(prefix) - 1)
        assert got == want
        np.testing.assert_allclose(eng.ylog, ref.logits, atol=2e-3, rtol=2e-3)
    finally:
        _close_engine(eng)
        ref.close()


def test_the_arc_server_branch_restores_the_boundary_checkpoint(tmp_path):
    from kindi import cache, cpu, intel_engine

    ctx = int(os.environ.get("KINDI_ARC_CTX", "2048"))
    eng = intel_engine.ArcEngine(PACK, ctx=ctx, log=_quiet)
    ref = cpu.Engine(PACK, ctx=ctx, threads=2, log=None)
    cfg = {"checkpoint_every": 16, "park_max": 0, "prefix_max": 2, "prefix_min": 1,
           "checkpoint_budget_mb": 0, "state_dir": str(tmp_path / "state"),
           "turn_save": 0, "turn_keep": 0, "turn_disk_mb": 1, "turn_min": 64}
    runner = None
    try:
        runner = cache.Runner(eng, cfg, PACK_NAME, _quiet)
        first = [128, 2562, 2027, 31823]
        boundary = len(first) - 1
        runner.prepare(first, boundary, boundary)
        branch = first[:-1] + [2028]
        nxt, cached = runner.prepare(branch, boundary, boundary)
        assert cached >= boundary, cached
        for pos, tok in enumerate(branch[:-1]):
            ref.feed(tok, pos)
        want = ref.step(branch[-1], len(branch) - 1)
        assert nxt == want, (nxt, want)
        np.testing.assert_allclose(eng.ylog, ref.logits, atol=2e-3, rtol=2e-3)
    finally:
        if runner is not None:
            runner.openings.close()
        _close_engine(eng)
        ref.close()


def test_the_arc_server_park_resume_reuploads_the_parked_kv(tmp_path):
    """A parked conversation resumed on the resident path must not use the next conversation's K/V."""
    from kindi import cache, cpu, intel_engine

    ctx = int(os.environ.get("KINDI_ARC_CTX", "2048"))
    eng = intel_engine.ArcEngine(PACK, ctx=ctx, log=_quiet)
    _require_trit_pack(eng)
    ref = cpu.Engine(PACK, ctx=ctx, threads=2, log=None)
    cfg = {"checkpoint_every": 16, "park_max": 2, "prefix_max": 2, "prefix_min": 1,
           "checkpoint_budget_mb": 0, "state_dir": str(tmp_path / "state"),
           "turn_save": 0, "turn_keep": 0, "turn_disk_mb": 1, "turn_min": 64}
    runner = None
    try:
        runner = cache.Runner(eng, cfg, PACK_NAME, _quiet)
        first = [128, 2562, 2027, 31823]
        boundary = len(first) - 1
        runner.prepare(first, boundary, boundary)
        other = [500, 600, 700, 800]
        runner.prepare(other, len(other) - 1, len(other) - 1)   # parks first
        branch = first[:-1] + [2028]
        nxt, cached = runner.prepare(branch, boundary, boundary)
        assert cached >= boundary, cached
        for pos, tok in enumerate(branch[:-1]):
            ref.feed(tok, pos)
        want = ref.step(branch[-1], len(branch) - 1)
        assert nxt == want, (nxt, want)
        np.testing.assert_allclose(eng.ylog, ref.logits, atol=2e-3, rtol=2e-3)
    finally:
        if runner is not None:
            runner.openings.close()
        _close_engine(eng)
        ref.close()
