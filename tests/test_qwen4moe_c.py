# SPDX-License-Identifier: AGPL-3.0-only
"""The C host path of Qwen4-35B-A3B (kindi/qwen4moe_c.py): the hook contract, the exports and the
recurrent state of the real file.

The real-file gate feeds the five-id benchmark prompt one token at a time with an all-zero expert
hook and checks `fm_state_probe`'s sums of the Gated DeltaNet state, the conv state, the n-gram
conv state and the hidden streams.  Those values are recorded from the one-thread run and are
identical at 1, 2, 3, 6 and 12 threads; the gate therefore fails if a thread-count change misses a
state write (the 2026-12-10 dynamic-row-block defect) or if the loader stops matching the prompt.
"""
import ctypes
import os
import time

import numpy as np
import pytest

from kindi import qwen4moe_c

REAL = os.environ.get("KINDI_QWEN4_TEST_FILE")
PROMPT = [760, 6511, 314, 9338, 369]
# (S0, convst0, pst1, h2) after PROMPT, one token a call, all-zero experts, ctx 64
STATE = (6.945828, 587.295513, 63.124999, 19472.897815)


def test_routed_expert_matches_the_three_routed_tensors():
    assert qwen4moe_c.routed_expert("blk.0.ffn_gate_exps.weight")
    assert qwen4moe_c.routed_expert("blk.39.ffn_up_exps.weight")
    assert qwen4moe_c.routed_expert("blk.12.ffn_down_exps.weight")
    assert not qwen4moe_c.routed_expert("blk.0.ffn_gate_shexp.weight")
    assert not qwen4moe_c.routed_expert("output.weight")
    assert not qwen4moe_c.routed_expert("per_layer_token_embd.weight")


def test_the_exports_carry_the_hook_the_dyn_switch_and_the_probes():
    for name in ("fm_new", "fm_free", "fm_set_experts_hook", "fm_set_dense_hook", "fm_set_gemm", "fm_state_probe",
                 "fm_barrier_test", "fm_generate", "fm_set_mtp", "fm_streams", "fm_mtp", "fm_ckpt",
                 "fm_rollback", "fm_set_head_hook", "fc_free"):
        assert name in qwen4moe_c.EXPORTS
        assert ("  %s\n" % name) in qwen4moe_c._def_text()


def test_the_mtp_head_is_found_beside_the_model_and_can_be_off(monkeypatch, tmp_path):
    monkeypatch.setenv("KINDI_MTP_FILE", "C:/x/mtp.gguf")
    assert qwen4moe_c._mtp_path("C:/m/a.gguf") == "C:/x/mtp.gguf"
    monkeypatch.setenv("KINDI_MTP_FILE", "0")
    assert qwen4moe_c._mtp_path("C:/m/a.gguf") is None
    monkeypatch.delenv("KINDI_MTP_FILE")
    monkeypatch.setenv("KINDI_MTP", "0")
    assert qwen4moe_c._mtp_path("C:/m/a.gguf") is None
    monkeypatch.delenv("KINDI_MTP")
    (tmp_path / "MTP").mkdir()
    (tmp_path / "MTP" / "mtp-x.gguf").write_bytes(b"")
    assert qwen4moe_c._mtp_path(str(tmp_path / "a.gguf")).endswith("mtp-x.gguf")


def test_dynamic_row_blocks_are_off_for_the_per_call_group():
    # bit 0: two-level barrier on; bit 1: private quantization off; bit 2: dynamic row blocks off
    assert qwen4moe_c.DYN_OFF_BARRIER & 4 == 0
    assert qwen4moe_c.PROMPT_CHUNK == 256


def test_the_host_library_builds_and_the_barrier_keeps_order():
    from kindi.cpu import _find_cc

    if not _find_cc():
        pytest.skip("no clang/cc to build the host library")
    L = qwen4moe_c.lib()
    assert L.fm_new is not None and L.fm_set_experts_hook is not None
    assert L.fm_barrier_test(200) == 0          # no thread ever sees a peer before the barrier releases it


@pytest.mark.skipif(not REAL, reason="set KINDI_QWEN4_TEST_FILE to a Qwen4 shard")
def test_the_reference_prompt_reaches_the_recorded_recurrent_state():
    L = qwen4moe_c.lib()
    m = qwen4moe_c.Model(REAL, ctx=64, log=lambda *a: None)
    m.set_experts_hook(lambda layer, x, ids, w: np.zeros_like(x))
    for t in PROMPT:
        logits = m.forward([t])
        assert np.isfinite(logits).all()
    assert m.stats()["threads"] >= 1
    probe = np.zeros(10, np.float64)
    L.fm_state_probe(m.m, probe.ctypes.data)
    assert (probe[0], probe[1]) == (PROMPT[-1], PROMPT[-2])         # the n-gram history
    for got, want, name in zip(probe[[2, 3, 7, 8]], STATE, ("S0", "convst0", "pst1", "h2"),
                                strict=True):
        assert got == pytest.approx(want, rel=1e-5, abs=1e-5), name


@pytest.mark.skipif(not REAL, reason="set KINDI_QWEN4_TEST_FILE to a Qwen4 shard")
def test_generate_runs_the_step_loop_in_c_and_matches_the_python_loop():
    """fm_generate must be the same arithmetic as the per-token forward loop, with the same token count,
    timings and position; the Python loop stays only as this test's reference."""
    m = qwen4moe_c.Model(REAL, ctx=64, log=lambda *a: None)
    m.set_experts_hook(lambda layer, x, ids, w: np.zeros_like(x))

    def python_loop(ids, n):
        m.reset()
        t0 = time.time()
        logits = m.forward(ids)
        t_prompt = time.time() - t0
        out, times = [int(logits.argmax())], []
        while len(out) < n:
            t1 = time.time()
            logits = m.forward([out[-1]])
            times.append(time.time() - t1)
            out.append(int(logits.argmax()))
        return out, t_prompt, times

    tokens, t_prompt, times = m.generate(PROMPT[:4], 4)
    assert len(tokens) == 4 and len(times) == 3 and t_prompt > 0 and all(t > 0 for t in times)
    assert m.pos == 4 + 3                       # the prompt row, then one row per fed token
    want = python_loop(PROMPT[:4], 4)
    assert tokens == want[0]
    assert m.pos == 4 + 3
    with pytest.raises(ValueError, match="no token ids"):
        m.generate([], 1)
    with pytest.raises(ValueError, match="at least 1"):
        m.generate(PROMPT, 0)
    with pytest.raises(OverflowError, match="context 64"):
        m.generate(PROMPT, 64)
    m.set_dense_hook(lambda layer, kind, nt, x, y0, y1, y2: False)
    with pytest.raises(RuntimeError, match="dense hook failed"):     # fm_generate carries -3 as -2 is carried
        m.generate(PROMPT[:2], 1)


@pytest.mark.skipif(not REAL, reason="set KINDI_QWEN4_TEST_FILE to a Qwen4 shard")
def test_the_head_hook_is_used_and_a_failure_falls_back_to_the_same_logits():
    """The head hook sees the row count and fills the logits buffer; a False return runs the engine's
    own head for that call.  Both at the default thread count: a shared flag written inside the
    fallback branch once made a late thread skip a barrier (the process hung)."""
    m = qwen4moe_c.Model(REAL, ctx=64, log=lambda *a: None)
    m.set_experts_hook(lambda layer, x, ids, w: np.zeros_like(x))
    m.reset()
    want = m.forward(PROMPT[:2])
    m.set_head_hook(lambda nt, xp, logitsp: ctypes.memset(logitsp, 0, int(nt) * m.V * 4) or True)
    m.reset()
    assert not m.forward(PROMPT[:2]).any()             # the C returned the hook's zeros
    m.reset()
    rows = m.forward(PROMPT[:2], all_rows=True)
    assert rows.shape == (2, m.V) and not rows.any()   # nt = 2 reaches the hook (FM_ALL_LOGITS)
    seen = []
    m.set_head_hook(lambda nt, xp, logitsp: seen.append(int(nt)) or False)
    m.reset()
    got = m.forward(PROMPT[:2])
    m.set_head_hook(None)
    assert seen == [1]                                 # one row, one call
    assert np.array_equal(got, want)                   # the fallback recomputed the whole row


def test_a_prefill_refuses_an_empty_token_list_before_it_touches_the_state():
    """An empty prompt left ``lg`` as None and the return subscript raised TypeError; the guard
    runs before the engine loads or resets, so a bare object proves it and no model is needed."""
    m = object.__new__(qwen4moe_c.Model)
    with pytest.raises(ValueError, match="at least one token"):
        m.prefill_mtp([])


@pytest.mark.skipif(not REAL, reason="set KINDI_QWEN4_TEST_FILE to a Qwen4 shard")
def test_generate_spec_drafts_and_matches_generate_exactly():
    """Speculative decode must return the plain greedy tokens: the head only proposes, and one checked forward
    decides every token.  The head's own layer (layer nl) and experts stay on the host, so the hooks must never
    see it (the assertion in the hook)."""
    m = qwen4moe_c.Model(REAL, ctx=64, log=lambda *a: None)
    if not m.has_mtp:
        pytest.skip("no MTP head beside the test file (MTP/mtp-*.gguf, KINDI_MTP_FILE)")

    def only_main(layer, x, ids, w):
        assert layer < m.nl, layer
        return np.zeros_like(x)

    m.set_experts_hook(only_main)
    plain, _, _ = m.generate(PROMPT, 5)
    tokens, t_prompt, times, stats = m.generate_spec(PROMPT, 5, k=2)
    assert tokens == plain
    assert len(times) == 4 and t_prompt > 0 and all(t > 0 for t in times)
    assert stats["passes"] >= 1 and 1 <= stats["drafted"] <= 2 * stats["passes"]   # the last pass is capped
    assert 0 <= stats["accepted"] <= stats["drafted"]
    assert stats["verify_s"] > 0 and stats["draft_s"] >= 0 and stats["rollback_s"] >= 0


@pytest.mark.skipif(not REAL, reason="set KINDI_QWEN4_TEST_FILE to a Qwen4 shard")
def test_generate_chunks_a_prompt_over_the_engine_row_limit():
    """A prompt above FM_TMAX (256) must go in two forwards, as Model.forward did, not fail."""
    m = qwen4moe_c.Model(REAL, ctx=384, log=lambda *a: None)
    m.set_experts_hook(lambda layer, x, ids, w: np.zeros_like(x))
    tokens, t_prompt, times = m.generate([760] * 300, 1)
    assert len(tokens) == 1 and times == [] and t_prompt > 0
    assert m.pos == 300


def test_native_tensors_and_models_have_a_free_path():
    from kindi.qwen4exp_quant import Q8_0

    L = qwen4moe_c.lib()
    t = qwen4moe_c.Tensor(Q8_0, bytes(34), 1, 32, 1)
    assert t.h and t.bytes > 0
    t.close()
    assert t.h is None
    t.close()                                    # idempotent
    m = L.fm_new(1, 32, 64, 1e-5, 10000.0)
    assert m
    L.fm_free(m)
    L.fm_free(None)


def test_model_close_frees_once_and_clears_its_kept_objects(monkeypatch):
    from kindi.qwen4moe_c import Model, Tensor

    freed = []

    class FakeLib(object):
        def fm_free(self, ptr):
            freed.append(ptr)

        def fc_free(self, ptr):
            freed.append(ptr)

    monkeypatch.setattr(qwen4moe_c, "lib", lambda: FakeLib())
    t = object.__new__(Tensor)
    t._closed = False
    t.h = 99
    model = object.__new__(Model)
    model._closed = False
    model.m = 1234
    model._keep = [t]
    model._hook = model._experts = model._dense = model._dense_hook = model._head = model._head_hook = None
    model.close()
    model.close()
    assert freed == [1234, 99]
    assert model.m is None and t.h is None and model._keep == []
    with pytest.raises(RuntimeError, match="closed"):
        model.reset()


def test_close_handles_a_partially_built_model(monkeypatch):
    """A failed construction path can call close() on a model that only has fm_new."""
    from kindi.qwen4moe_c import Model

    freed = []
    class FakeLib(object):
        def fm_free(self, ptr):
            freed.append(ptr)

    monkeypatch.setattr(qwen4moe_c, "lib", lambda: FakeLib())
    m = object.__new__(Model)
    m._closed = False
    m.m = 1234
    m._keep = []
    m.close()
    assert freed == [1234] and m.m is None
