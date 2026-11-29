# SPDX-License-Identifier: AGPL-3.0-only
"""The Dory K-quant reference forward: exact dequant wiring plus the nGPT math.

All synthetic here; the released file was read on 2026-11-29 (tensor map
matched, one 4-token forward ran), so the 4/4 k=1 gate against the pinned
binary stays open and is not claimed. These tests pin
the transcription of ``src/models/dory.cpp`` at ``1c3cdd2``
(``tools/dory_reference.py``) so the real-file run can only fail on a listed
provisional point (L2 eps placement, RoPE mode, GGUF tensor-name map), never
on an unpinned helper.
"""
import numpy as np
import pytest

from kindi import dory as dory_map
from tools import dory_reference as ref


def tiny_spec():
    # 1 input + 2 recurrent + 1 output physical blocks:
    # S (attn-swa), - (mlp), * (attn-full), - (mlp).
    return dory_map.DorySpec(
        arch="dory", name="Dory1.0-4B test",
        n_input=1, n_recurrent=2, n_output=1, loops=2, kv_mode="per_loop",
        pattern="S-*-", profile=[2, 0, 1, 0],
        theta_1=10000.0, theta_2=1000.0, window=8,
        embd=16, heads=2, heads_kv=1, key_len=4, value_len=4, ffn=32,
        context=64, init_std=0.02, alpha_init=0.05, gate_init=50.0,
    )


def f16_bytes(value):
    return np.asarray([value], dtype="<f2").tobytes()


def test_bf16_widens_exactly():
    assert ref.dequantize(b"\x80\x3f", ref.BF16, 1)[0] == pytest.approx(1.0)
    assert ref.dequantize(b"\x00\x00", ref.BF16, 1)[0] == pytest.approx(0.0)


def test_f32_copies():
    raw = np.asarray([1.5, -2.0], dtype="<f4").tobytes()
    assert np.allclose(ref.dequantize(raw, ref.F32, 2), [1.5, -2.0])


def test_q6_k_hand_block_is_minus_32():
    # d=1, every int8 scale 1, every 6-bit code 0 -> 1*1*(0-32).
    raw = b"\x00" * 128 + b"\x00" * 64 + b"\x01" * 16 + f16_bytes(1.0)
    assert len(raw) == 210
    out = ref.dequantize(raw, ref.Q6_K, 256)
    assert out.shape == (256,)
    assert np.allclose(out, -32.0)


def test_q5_k_hand_block_is_minus_1():
    # d=1, dmin=1, every scale/min group 1 (the cascade packing), codes 0.
    scales = bytearray(12)
    for k in range(4):
        scales[k] = 1
        scales[k + 4] = 1
    for k in range(4):
        scales[k + 8] = 0x11
    raw = f16_bytes(1.0) + f16_bytes(1.0) + bytes(scales) + b"\x00" * 32 + b"\x00" * 128
    assert len(raw) == 176
    out = ref.dequantize(raw, ref.Q5_K, 256)
    assert out.shape == (256,)
    assert np.allclose(out, -1.0)


def test_q5_k_and_q6_k_match_the_verified_k_quant_decoder():
    from kindi.qwen4exp_quant import decode as direct

    rng = np.random.RandomState(7)
    for ty, size in ((ref.Q5_K, 176), (ref.Q6_K, 210)):
        raw = rng.randint(0, 256, size=size).astype(np.uint8).tobytes()
        assert np.array_equal(ref.dequantize(raw, ty, 256), direct(ty, raw, 256))


def test_dequantize_refuses_unknown_types_and_short_reads():
    with pytest.raises(ValueError, match="unsupported GGUF type 42"):
        ref.dequantize(b"\x00" * 18, 42, 32)
    with pytest.raises(ValueError, match=""):
        ref.dequantize(b"\x00" * 10, ref.Q6_K, 256)


def test_l2_norm_is_unit_and_scale_invariant():
    rng = np.random.RandomState(3)
    x = rng.standard_normal((5, 16)).astype(np.float32)
    n = ref.l2_norm(x)
    assert np.allclose(np.sum(n * n, axis=-1), 1.0, atol=1e-6)
    assert np.allclose(ref.l2_norm(3.0 * x), n, atol=1e-6)
    assert np.all(np.isfinite(ref.l2_norm(np.zeros((2, 8), dtype=np.float32))))


def test_residual_blend_with_zero_alpha_returns_the_normalized_residual():
    rng = np.random.RandomState(5)
    resid = rng.standard_normal((4, 16)).astype(np.float32)
    out = rng.standard_normal((4, 16)).astype(np.float32)
    got = ref.residual_blend(resid, out, np.zeros(16, dtype=np.float32), 0.05, 0.02)
    assert np.allclose(got, ref.l2_norm(ref.l2_norm(resid)), atol=1e-6)
    neg = ref.residual_blend(resid, out, -np.ones(16, dtype=np.float32), 0.05, 0.02)
    pos = ref.residual_blend(resid, out, np.ones(16, dtype=np.float32), 0.05, 0.02)
    assert np.allclose(neg, pos)  # the reference takes abs(alpha)


def test_rope_at_position_zero_is_the_identity():
    rng = np.random.RandomState(11)
    x = rng.standard_normal((3, 2, 8)).astype(np.float32)
    assert np.allclose(ref.rope_apply(x, [0, 0, 0], 10000.0), x, atol=1e-6)


def test_rope_moves_with_position_and_base():
    rng = np.random.RandomState(13)
    x = rng.standard_normal((2, 2, 8)).astype(np.float32)
    one = ref.rope_apply(x, [0, 1], 10000.0)
    assert not np.allclose(one[1], x[1])
    assert np.allclose(one[0], x[0], atol=1e-6)
    other = ref.rope_apply(x, [0, 1], 1000.0)
    assert not np.allclose(one[1], other[1])


def test_forward_is_deterministic_and_loop_count_changes_the_function():
    spec = tiny_spec()
    weights = ref.synthetic_weights(np.random.RandomState(21), spec)
    ids = [1, 5, 9]
    once = ref.forward(ids, weights, spec, loops=1)
    twice = ref.forward(ids, weights, spec, loops=1)
    assert once.shape == (3, 32) and np.all(np.isfinite(once))
    assert np.array_equal(once, twice)
    other_k = ref.forward(ids, weights, spec, loops=2)
    assert other_k.shape == (3, 32)
    assert not np.allclose(once, other_k)


def test_forward_covers_the_virtual_plan_from_kindi_dory():
    spec = tiny_spec()
    weights = ref.synthetic_weights(np.random.RandomState(23), spec)
    for loops, virtual in ((1, 4), (2, 6)):
        assert len(dory_map.plan(spec, loops)) == virtual
        assert ref.forward([2, 3], weights, spec, loops=loops).shape == (2, 32)


def test_greedy_decode_returns_valid_ids_and_stops_at_eog():
    spec = tiny_spec()
    weights = ref.synthetic_weights(np.random.RandomState(29), spec)
    got = ref.greedy_decode([1, 2], 4, weights, spec, loops=1)
    assert len(got) == 4 and all(0 <= t < 32 for t in got)
    again = ref.greedy_decode([1, 2], 4, weights, spec, loops=1)
    assert got == again
    cut = ref.greedy_decode([1, 2], 4, weights, spec, loops=1, eog=[got[0]])
    assert cut == []


def test_find_tensor_fails_loudly_with_the_block_listing():
    tensors = [("blk.0.attn_q.weight", [64, 16], 13, 0)]
    with pytest.raises(ValueError, match="blk.0.attn_k"):
        ref._find_tensor(tensors, ref._block_candidates(0, "attn_k"))
    info = ref._find_tensor(tensors, ref._block_candidates(0, "attn_q"))
    assert info[0] == "blk.0.attn_q.weight"
