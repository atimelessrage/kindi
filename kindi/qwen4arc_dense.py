# SPDX-License-Identifier: AGPL-3.0-only
"""Qwen4's dense attention and shared-expert products on an Intel GPU.

The C host path (``kindi.qwen4moe_c``, ``fnmodel.c`` FM_Q4) keeps every weight on the CPU except the
routed experts.  This module moves the two Q8_0 groups to the Arc card and leaves the small vector
steps (RoPE, the KV cache, the head split, softmax, the QSA indexer, the SiLU product and the output
gate) on the host:

* the attention projections ``attn_q``/``attn_k``/``attn_v`` and ``attn_output`` of the 10 QSA
  layers, and
* the shared expert ``ffn_gate_shexp``/``ffn_up_shexp``/``ffn_down_shexp`` of all 40 layers.

The C engine calls :meth:`__call__`` through ``fm_set_dense_hook``: kind 0 (Q/K/V), 1 (attention
output) and 2 (the whole shared FFN).  Only Q8_0 tensors are accepted: that is the type this file
stores for all of them, and a different type is refused instead of silently mixed.

The card keeps the activations in f32 (one GEMV per matrix), while ``fnmodel.c`` feeds these same
products int8 activations with f32 scales.  The two paths therefore agree to rounding, not bit for
bit, and a near-tie in the head can pick a different token.

The MTP block (``blk.40``) is not covered: it is Q5_K and only runs through ``fm_mtp``, which this
hook would make fail with -3 rather than mix two types.  The measured decode path is slower than the
host (see the 2026-12-10 benchmark page), so the tool keeps it opt-in.

    from kindi import qwen4moe_c, qwen4arc_dense
    m = qwen4moe_c.Model(path)
    dense = qwen4arc_dense.ArcDense(m, device_name="Arc")
    m.set_dense_hook(dense, name="Arc dense")
"""
import ctypes
import time

import numpy as np

from .intel_q8k import Q8KMatVec
from .qwen4exp_quant import NAMES, Q8_0

ATT = (("attn_q", 8192), ("attn_k", 512), ("attn_v", 512))   # (name, output rows); the input is width 2048
ATT_O = ("attn_output", 2048, 4096)                          # rows, cols


def _view(ptr, n):
    """A writable float32 NumPy view of a C float buffer."""
    buf = (ctypes.c_float * int(n)).from_address(int(ptr))
    return np.frombuffer(buf, dtype=np.float32)


def silu(v):
    with np.errstate(over="ignore"):          # as expf: a large negative input gives 0, not a warning
        return v / (1.0 + np.exp(-v))


class ArcDense(object):
    """The Q8_0 attention and shared-expert matrices of one Qwen4 C model, resident on one Intel GPU."""

    WIDTH = 2048

    def __init__(self, model, device_name=None, device=0, log=print):
        self.log = log or (lambda *a: None)
        self.w = model.w
        self.layers = int(model.nl)
        self._closed = False
        self.q8 = Q8KMatVec(device_name=device_name, device=device)
        self.keys = {}                  # (layer, name) -> device key
        self.shapes = {}                # (layer, name) -> (rows, cols)
        self.attn_layers = []
        self.calls = 0
        self.shd_tokens = 0            # rows summed over the shared-expert calls (layers per forward)
        self.seconds = 0.0
        try:
            for layer in range(self.layers):
                if "blk.%d.attn_q.weight" % layer in self.w.t:
                    self.attn_layers.append(layer)
                    for name, rows in ATT:
                        self._add(layer, name, rows, self.WIDTH)
                    self._add(layer, "attn_output", ATT_O[1], ATT_O[2])
                self._add_shared(layer)
        except Exception:
            self.close()
            raise
        if not self.attn_layers:
            self.close()
            raise ValueError("qwen4arc_dense: no attention layer in this model (Qwen4-35B-A3B expected)")
        self.log("Qwen4 Arc dense: %s, %d attention layers, %d shared experts, %.0f MB"
                 % (self.q8.device_name, len(self.attn_layers), self.layers, self.q8.bytes / 1e6))

    # ---- upload ----------------------------------------------------------
    def _raw(self, layer, name, rows, cols):
        tensor = "blk.%d.%s.weight" % (layer, name)
        try:
            mm, base, ne, ty = self.w.t[tensor]
        except KeyError:
            raise ValueError("qwen4arc_dense: %s is not in this file" % tensor) from None
        if ty != Q8_0:
            raise ValueError("qwen4arc_dense: %s is %s, not Q8_0 (this path owns only Q8_0)"
                             % (tensor, NAMES.get(ty, ty)))
        want_rows, want_cols = int(rows), int(cols)
        if (int(ne[0]), int(ne[1])) != (want_cols, want_rows):
            raise ValueError("qwen4arc_dense: %s is %s, expected [%d, %d]"
                             % (tensor, list(ne), want_cols, want_rows))
        n = want_rows * want_cols // 32 * 34
        return mm[base:base + n]

    def _add(self, layer, name, rows, cols):
        raw = self._raw(layer, name, rows, cols)
        key = "%d:%s" % (layer, name)
        self.q8.add(key, raw, rows, cols)
        self.keys[(layer, name)] = key
        self.shapes[(layer, name)] = (rows, cols)

    def _add_shared(self, layer):
        """gate and up as one 2*FF-row matrix: the file stores rows back to back, so concatenating the
        two tensors' bytes gives a valid Q8_0 matrix whose rows are gate first, then up (the layout
        ``fnmodel.c`` already uses for ``M->sh``)."""
        gate = self._raw(layer, "ffn_gate_shexp", 512, self.WIDTH)
        up = self._raw(layer, "ffn_up_shexp", 512, self.WIDTH)
        key = "%d:shexp_gu" % layer
        self.q8.add(key, np.concatenate([np.frombuffer(gate, np.uint8),
                                         np.frombuffer(up, np.uint8)]), 1024, self.WIDTH)
        self.keys[(layer, "ffn_gate_shexp")] = key
        self.shapes[(layer, "ffn_gate_shexp")] = (1024, self.WIDTH)
        self._add(layer, "ffn_down_shexp", 2048, 512)

    # ---- the hook --------------------------------------------------------
    def __call__(self, layer, kind, nt, xp, y0p, y1p, y2p):
        """One dense call from fnmodel.c.  Returns True on success, False after close."""
        if self._closed:
            return False
        t0 = time.perf_counter()
        try:
            nt = int(nt)
            layer = int(layer)
            if kind == 0:
                x = _view(xp, nt * self.WIDTH).reshape(nt, self.WIDTH)
                for (name, rows), out in zip(ATT, (y0p, y1p, y2p), strict=True):
                    dst = _view(out, nt * rows).reshape(nt, rows)
                    dst[:] = self.q8.matmul(self.keys[(layer, name)], x)
            elif kind == 1:
                x = _view(xp, nt * ATT_O[2]).reshape(nt, ATT_O[2])
                dst = _view(y0p, nt * self.WIDTH).reshape(nt, self.WIDTH)
                dst[:] = self.q8.matmul(self.keys[(layer, "attn_output")], x)
            elif kind == 2:
                x = _view(xp, nt * self.WIDTH).reshape(nt, self.WIDTH)
                gu = self.q8.matmul(self.keys[(layer, "ffn_gate_shexp")], x)   # (nt, 1024)
                shd = silu(gu[:, :512]) * gu[:, 512:]
                dst = _view(y0p, nt * self.WIDTH).reshape(nt, self.WIDTH)
                dst[:] = self.q8.matmul(self.keys[(layer, "ffn_down_shexp")], np.ascontiguousarray(shd))
                self.shd_tokens += nt
            else:
                raise ValueError("qwen4arc_dense: unknown dense kind %r" % (kind,))
            self.calls += 1
            return True
        finally:
            self.seconds += time.perf_counter() - t0

    @property
    def tokens(self):
        """Rows pushed through the whole stack (every layer sees the same rows)."""
        return self.shd_tokens // self.layers if self.layers else 0

    def stats(self):
        return {"device": self.q8.device_name, "attn_layers": len(self.attn_layers),
                "layers": self.layers, "bytes": int(self.q8.bytes), "calls": self.calls,
                "tokens": self.tokens, "seconds": round(self.seconds, 3),
                "ms_per_token": round(1000.0 * self.seconds / self.tokens, 3) if self.tokens else None}

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.q8.close()
        self.keys.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
