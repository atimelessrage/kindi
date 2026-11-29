#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Dory1.0-4B K-quant reference forward (the D1 engine step after intake).

Pure-NumPy transcription of the pinned reference - llama.cpp PR 30306,
``src/models/dory.cpp`` at ``1c3cdd2`` - for validation, not serving. It
dequantizes the released Q5_K_M file's own GGUF types (Q5_K and Q6_K weights,
BF16 scales/embeddings/head) exactly and runs the nGPT sublayer arithmetic,
the loop schedule and greedy decode the reference defines, so the future
engine's 4/4 k=1 exactness gate has a host-side target before GPU kernels exist.

Scope and provisional points (pinned by ``tests/test_dory_reference.py``;
all synthetic until 2026-11-29, when the released ``dory-q5_k_m.gguf``
(sha256 96080be4...) was read on this host: the tensor-name map below matched
with 0 misses and a 4-token ``forward`` returned finite ``(4, 131072)`` logits
(load 67.0 s, forward 253.1 s in NumPy). Exactness against the pinned binary
and the points listed below stay open):

- ``dequantize`` delegates to the exact decoders this repo already verifies
  (``kindi.qwen4exp_quant.decode`` for Q5_K/Q6_K, ``kindi.dtypes.bf16_to_f32``
  for BF16); the hand-computed block tests pin the wiring, not a second codec.
- ``l2_norm`` is ``x / sqrt(sum(x^2) + eps)`` with eps=1e-6. ggml's L2_NORM eps
  placement (inside vs outside the root) is the one formula detail the fetched
  ``dory.cpp`` does not show; the choice is recorded here, the unit-norm tests
  will catch a change, and the real-file gate must confirm it against the
  pinned binary.
- RoPE is the standard NeoX pair rotation at the layer's own base; ``dory.cpp``
  calls ``ggml_rope_ext`` with default mode, which the real-file gate must
  confirm.
- ``load_gguf_weights`` maps GGUF tensor names to logical weights by candidate
  lists; checked against the released file on 2026-11-29 (every global and
  per-block tensor found, shapes consistent), and a miss still fails loudly by
  naming the logical tensor and the block's actual names.
- ``greedy_decode`` re-runs the full prefix per token (no KV cache yet): exact
  but slow. A per-loop KV cache is D3 work in ``docs/DORY.md``.

References: ``docs/DORY.md`` (contract + phases),
``docs/benchmarks/dory-d0/README.md`` (goldens this must eventually
reproduce), ``kindi/dory.py`` (map parity - the plan comes from it).
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from kindi import dory as dory_map  # noqa: E402
from kindi.dtypes import bf16_to_f32  # noqa: E402
from kindi.qwen4exp_quant import decode as kquant_decode  # noqa: E402
from kindi.qwen4exp_quant import nbytes as kquant_nbytes  # noqa: E402

Q5_K, Q6_K, BF16, F32, F16 = 13, 14, 30, 0, 1
SUPPORTED_TYPES = (F32, F16, BF16, Q5_K, Q6_K)
L2_EPS = 1e-6


def dequantize(raw, gguf_type, n):
    """Exactly dequantize ``n`` values of one GGUF tensor to float32.

    ``raw`` is the tensor bytes exactly as stored in the GGUF. Q5_K/Q6_K use
    the repo's verified K-quant decoder, BF16 widens exactly, F32/F16 copy.
    """
    if gguf_type not in SUPPORTED_TYPES:
        raise ValueError("dory reference: unsupported GGUF type %d (need Q5_K/Q6_K/BF16/F32/F16)"
                         % int(gguf_type))
    if isinstance(raw, (bytes, bytearray, memoryview)):
        buf = bytes(raw)
    else:
        buf = np.asarray(raw, dtype=np.uint8).tobytes()
    if gguf_type == F32:
        out = np.frombuffer(buf, dtype=np.float32, count=int(n)).copy()
    elif gguf_type == F16:
        out = np.frombuffer(buf, dtype=np.float16, count=int(n)).astype(np.float32)
    elif gguf_type == BF16:
        out = bf16_to_f32(np.frombuffer(buf, dtype=np.uint16, count=int(n))).astype(np.float32)
    else:
        out = kquant_decode(gguf_type, buf, int(n)).astype(np.float32, copy=False)
    if out.size != int(n):
        raise ValueError("dory reference: dequantized %d values, expected %d" % (out.size, int(n)))
    return np.ascontiguousarray(out, dtype=np.float32)


def tensor_nbytes(gguf_type, n):
    """Stored byte size of ``n`` values of a supported type."""
    if gguf_type in (F32,):
        return int(n) * 4
    if gguf_type in (F16, BF16):
        return int(n) * 2
    return kquant_nbytes(gguf_type, int(n))


def l2_norm(x, eps=L2_EPS):
    """The nGPT ``justnorm``: ``x / sqrt(sum(x^2) + eps)`` over the last axis.

    PROVISIONAL: the eps placement against ggml's L2_NORM is the one detail
    the fetched ``dory.cpp`` does not show; see the module docstring.
    """
    a = np.asarray(x, dtype=np.float32)
    denom = np.sqrt(np.sum(a * a, axis=-1, keepdims=True).astype(np.float32)
                    + np.float32(eps))
    return (a / denom).astype(np.float32)


def silu(x):
    """SiLU activation in float32."""
    a = np.asarray(x, dtype=np.float32)
    return (a / (1.0 + np.exp(-a))).astype(np.float32)


def sigmoid(x):
    """Logistic sigmoid in float32 (overflow-safe on both tails)."""
    a = np.asarray(x, dtype=np.float32)
    pos = a >= 0
    out = np.empty_like(a)
    out[pos] = 1.0 / (1.0 + np.exp(-a[pos]))
    e = np.exp(a[~pos])
    out[~pos] = e / (1.0 + e)
    return out.astype(np.float32)


def softmax(x, axis=-1):
    """Numerically stable softmax in float32."""
    a = np.asarray(x, dtype=np.float32)
    a = a - np.max(a, axis=axis, keepdims=True)
    e = np.exp(a)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def rope_apply(x, positions, theta):
    """NeoX-style RoPE rotation of head vectors at one base frequency.

    ``x`` is ``(..., heads, head_dim)`` (any leading batch/sequence axes are
    kept), ``positions`` is ``(T,)``. PROVISIONAL: ``dory.cpp`` calls
    ``ggml_rope_ext`` with default mode; the real-file gate must confirm NeoX.
    """
    a = np.asarray(x, dtype=np.float32)
    pos = np.asarray(positions).reshape(-1).astype(np.float32)
    hd = a.shape[-1]
    if hd % 2:
        raise ValueError("dory reference: RoPE needs an even head_dim, got %d" % hd)
    half = hd // 2
    freqs = np.power(np.float32(theta), -np.arange(half, dtype=np.float32) / np.float32(hd))
    ang = pos[:, None] * freqs[None, :]  # (T, half)
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    while cos.ndim < a.ndim:
        cos = cos[:, None, :]
        sin = sin[:, None, :]
    x0, x1 = a[..., 0::2], a[..., 1::2]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    out = np.empty_like(a)
    out[..., 0::2], out[..., 1::2] = y0, y1
    return out


def residual_blend(resid, out, alpha_vec, alpha_init, init_std):
    """The per-channel nGPT residual: ``L2(a + (b - a) * |alpha_vec * alpha_init / init_std|)``."""
    a = l2_norm(resid)
    b = l2_norm(out)
    alpha = np.abs(np.asarray(alpha_vec, dtype=np.float32)
                   * (np.float32(alpha_init) / np.float32(init_std)))
    while alpha.ndim < a.ndim:
        alpha = alpha[None, :]
    return l2_norm(a + (b - a) * alpha)


def _mlp(h, weights, phys, spec):
    """One MLP sublayer (pattern ``-``) over ``(T, E)`` rows."""
    gate_w, up_w = weights["blk.%d.ffn_gate" % phys], weights["blk.%d.ffn_up" % phys]
    down_w = weights["blk.%d.ffn_down" % phys]
    suv_gate = weights["blk.%d.ffn_gate_scale" % phys].astype(np.float32)
    suv_up = weights["blk.%d.ffn_up_scale" % phys].astype(np.float32)
    root = np.sqrt(np.float32(spec.embd))
    g = h @ gate_w.T * (suv_gate * root)[None, :]
    u = h @ up_w.T * (suv_up * root)[None, :]
    return l2_norm(silu(g) * u) @ down_w.T


def _attn(h, weights, phys, spec, positions):
    """One attention sublayer (pattern ``S``/``*``) over ``(T, E)`` rows."""
    hd, nh, nkv = spec.key_len, spec.heads, spec.heads_kv
    nq = nh * hd
    t = h.shape[0]
    q = (h @ weights["blk.%d.attn_q" % phys].T).reshape(t, nh, hd)
    k = (h @ weights["blk.%d.attn_k" % phys].T).reshape(t, nkv, hd)
    v = (h @ weights["blk.%d.attn_v" % phys].T).reshape(t, nkv, hd)
    theta = spec.theta_2 if dory_map.rope_slot(spec, phys) == 2 else spec.theta_1
    q = rope_apply(q, positions, theta)
    k = rope_apply(k, positions, theta)
    sqk = weights["blk.%d.attn_qk_scale" % phys].astype(np.float32)
    sq = (sqk * (np.sqrt(np.float32(hd)) / np.float32(spec.init_std))) ** 2
    q = l2_norm(q) * sq.reshape(1, nh, hd)
    k = l2_norm(k)
    gate_w = weights["blk.%d.attn_gate" % phys]
    gate_scale = weights["blk.%d.attn_gate_scale" % phys].astype(np.float32)
    sg = gate_scale * (np.sqrt(np.float32(spec.gate_init)) / np.float32(spec.init_std))
    gate = sigmoid((h @ gate_w.T) * (sg ** 2)[None, :])
    groups = nh // nkv
    qh = np.swapaxes(q, 0, 1)  # (nh, T, hd): one score matrix per head
    kh = np.swapaxes(np.repeat(k, groups, axis=1), 0, 1)
    vh = np.swapaxes(np.repeat(v, groups, axis=1), 0, 1)
    scores = np.matmul(qh, np.swapaxes(kh, -1, -2)) / np.sqrt(np.float32(hd))
    causal = np.arange(t)[:, None] < np.arange(t)[None, :]
    scores = np.where(causal[None, :, :], np.float32("-inf"), scores)
    attn = softmax(scores, axis=-1)
    if not np.all(np.isfinite(attn)):
        raise ValueError("dory reference: non-finite attention weights at block %d" % phys)
    out = np.swapaxes(np.matmul(attn, vh), 0, 1).reshape(t, nq)
    cur = l2_norm(out * gate)
    return cur @ weights["blk.%d.attn_output" % phys].T


def forward(token_ids, weights, spec, loops=None):
    """Reference logits for one prompt: ``(T, vocab)`` float32.

    Runs the ``dory.cpp`` graph: embedding lookup, the
    ``32 + 40k`` virtual layer order from ``kindi/dory.py`` with its loop
    boundary/end normalizations, per-channel residual blends, and the scaled
    untied head. No KV cache: the whole prompt is re-run per call, which is
    exact and slow (D3 work in ``docs/DORY.md``).
    """
    ids = [int(t) for t in token_ids]
    if not ids:
        raise ValueError("dory reference: need at least one token")
    k = spec.loops if loops is None else int(loops)
    order = dory_map.physical_layers(spec, k)
    if len(order) != len(dory_map.plan(spec, k)):
        raise ValueError("dory reference: plan/physical order disagree")
    t = len(ids)
    h = np.ascontiguousarray(weights["token_embd"][np.asarray(ids)], dtype=np.float32)
    ni, nr = spec.n_input, spec.n_recurrent
    rec_end = ni + nr * k
    input_h = None
    positions = np.arange(t)
    for il, phys in enumerate(order):
        if il == ni:
            input_h = h.copy()
        if il >= ni and il < rec_end and (il - ni) % nr == 0:
            assert input_h is not None      # set above at il == ni, the first recurrent layer
            h = l2_norm(h + input_h)
        resid = h
        if dory_map.step_kind(spec, phys) == dory_map.MLP:
            h = _mlp(h, weights, phys, spec)
        else:
            h = _attn(h, weights, phys, spec, positions)
        h = residual_blend(resid, h, weights["blk.%d.residual_alpha" % phys],
                           spec.alpha_init, spec.init_std)
        if il >= ni and il < rec_end and (il + 1 - ni) % nr == 0:
            h = l2_norm(h)
    logits = h @ weights["output"].T
    scale = (weights["logit_scale"].astype(np.float32) / np.float32(spec.init_std))[None, :]
    return np.ascontiguousarray(logits * scale, dtype=np.float32)


def greedy_decode(prefix_ids, n_new, weights, spec, loops=None, eog=None):
    """Greedy continuation of a prompt: ``n_new`` token ids (exact, slow).

    Re-runs :func:`forward` over the growing prefix per token (no KV cache),
    sampling ``argmax`` of the last position, stopping early at ``eog`` ids.
    """
    ids = [int(t) for t in prefix_ids]
    stop = set(int(t) for t in (eog or ()))
    out = []
    for _ in range(int(n_new)):
        logits = forward(ids, weights, spec, loops)
        nxt = int(np.argmax(logits[-1]))
        if nxt in stop:
            break
        ids.append(nxt)
        out.append(nxt)
    return out


# --- GGUF loading (provisional name map; fails loudly until the file lands) ---

_LOGICAL_2D = ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output",
               "ffn_gate", "ffn_up", "ffn_down")
_LOGICAL_1D = ("residual_alpha", "attn_qk_scale", "attn_gate_scale",
               "ffn_gate_scale", "ffn_up_scale")

_CANDIDATES = {
    "token_embd": ["token_embd.weight"],
    "output": ["output.weight"],
    "logit_scale": ["output_scale.weight"],
}


def _block_candidates(phys, logical):
    """Candidate GGUF names for one per-block logical tensor (provisional)."""
    base = "blk.%d.%s" % (phys, logical)
    return [base + ".weight", base]


def _find_tensor(tensors, wanted):
    """The unique tensor info matching one of ``wanted`` names, else a loud error."""
    by_name = dict((n, (n, ne, ty, off)) for n, ne, ty, off in tensors)
    for name in wanted:
        if name in by_name:
            return by_name[name]
    raise ValueError("dory reference: no tensor named %s; block tensors on disk: %s"
                     % ("/".join(wanted),
                        ", ".join(sorted(n for n, _ne, _ty, _off in tensors)[:12])))


def _read_typed(gguf_path, g, info):
    """Read and dequantize one tensor to a float32 vector."""
    name, ne, ty, off = info
    n = int(np.prod(np.asarray(ne, dtype=np.int64)))
    with open(gguf_path, "rb") as f:
        f.seek(g.data_start + int(off))
        raw = f.read(tensor_nbytes(int(ty), n))
    if len(raw) != tensor_nbytes(int(ty), n):
        raise ValueError("dory reference: short read on %s" % name)
    return dequantize(raw, int(ty), n)


def _logical_shape(logical, p, spec, is_attn):
    """The ``(rows, cols)``/``(n,)`` logical shape of one per-block tensor."""
    e, nh, nkv, hd, ff = spec.embd, spec.heads, spec.heads_kv, spec.key_len, spec.ffn
    nq, nkv_w = nh * hd, nkv * hd
    shapes_2d = {
        "attn_q": (nq, e), "attn_k": (nkv_w, e), "attn_v": (nkv_w, e),
        "attn_gate": (nq, e), "attn_output": (e, nq),
        "ffn_gate": (ff, e), "ffn_up": (ff, e), "ffn_down": (e, ff),
    }
    shapes_1d = {
        "residual_alpha": (e,), "attn_qk_scale": (nq,), "attn_gate_scale": (nq,),
        "ffn_gate_scale": (ff,), "ffn_up_scale": (ff,),
    }
    _ = (p, is_attn)
    if logical in shapes_2d:
        return shapes_2d[logical]
    return shapes_1d[logical]


def load_gguf_weights(gguf_path, spec):
    """Dequantize the released GGUF into logical ``forward`` weights.

    PROVISIONAL tensor-name map (best guesses from ``dory.cpp``'s tensor
    slots): every miss raises ``ValueError`` naming the logical tensor, the
    candidates tried and the block's actual on-disk names, so the first run
    against the released file corrects the map instead of guessing silently.
    """
    from kindi.gguf import GGUF  # deferred: keeps module import light for tests

    g = GGUF(gguf_path)
    if (g.kv.get("general.architecture") or "") != "dory":
        raise ValueError("dory reference: %s declares architecture %r, not dory"
                         % (gguf_path, g.kv.get("general.architecture")))
    weights = {}
    for logical, wanted in _CANDIDATES.items():
        weights[logical] = _read_typed(gguf_path, g, _find_tensor(g.tensors, wanted))
    n_phys = spec.n_input + spec.n_recurrent + spec.n_output
    for p in range(n_phys):
        is_attn = dory_map.step_kind(spec, p) != dory_map.MLP
        names = ["residual_alpha"] + [
            logical for logical in list(_LOGICAL_2D) + list(_LOGICAL_1D)
            if logical != "residual_alpha" and logical.startswith("attn") == is_attn
        ]
        for logical in names:
            info = _find_tensor([t for t in g.tensors if t[0].startswith("blk.%d." % p)],
                                _block_candidates(p, logical))
            vec = _read_typed(gguf_path, g, info)
            shape = _logical_shape(logical, p, spec, is_attn)
            if vec.size != int(np.prod(shape)):
                raise ValueError("dory reference: %s has %d values, expected %s for %s"
                                 % (info[0], vec.size, shape, logical))
            weights["blk.%d.%s" % (p, logical)] = vec.reshape(shape)
    e = spec.embd
    weights["token_embd"] = weights["token_embd"].reshape(-1, e)
    weights["output"] = weights["output"].reshape(-1, e)
    if weights["token_embd"].shape[1] != e or weights["output"].shape[1] != e:
        raise ValueError("dory reference: embedding/head width does not match the spec")
    return weights


def synthetic_weights(rng, spec):
    """Tiny random logical weights with the right shapes (for tests only)."""
    # default_rng, not the C-level RandomState (invisible to Pylint): this default is only the
    # unseeded case, so the stream change costs nothing - callers that care pass `rng`.
    rnd = np.random.default_rng() if rng is None else rng
    e = spec.embd
    weights = {
        "token_embd": (0.1 * rnd.standard_normal((32, e))).astype(np.float32),
        "output": (0.1 * rnd.standard_normal((32, e))).astype(np.float32),
        "logit_scale": np.abs(0.5 + 0.1 * rnd.standard_normal((32),)).astype(np.float32),
    }
    n_phys = spec.n_input + spec.n_recurrent + spec.n_output
    for p in range(n_phys):
        is_attn = dory_map.step_kind(spec, p) != dory_map.MLP
        weights["blk.%d.residual_alpha" % p] = (
            0.5 + 0.1 * rnd.standard_normal((e,))).astype(np.float32)
        for logical in (_LOGICAL_2D + _LOGICAL_1D):
            if logical == "residual_alpha":
                continue
            wants_attn = logical.startswith("attn")
            if wants_attn != is_attn:
                continue
            shape = _logical_shape(logical, p, spec, is_attn)
            scale = 0.1 if "scale" not in logical else 1.0
            vec = rnd.standard_normal((int(np.prod(shape)),)).astype(np.float32)
            if "scale" in logical:
                vec = np.abs(0.5 + 0.1 * vec)
            weights["blk.%d.%s" % (p, logical)] = (scale * vec).reshape(shape)
    return weights


__all__ = [
    "Q5_K", "Q6_K", "BF16", "F32", "F16", "SUPPORTED_TYPES", "L2_EPS",
    "dequantize", "tensor_nbytes", "l2_norm", "silu", "sigmoid", "softmax",
    "rope_apply", "residual_blend", "forward", "greedy_decode",
    "load_gguf_weights", "synthetic_weights",
]
