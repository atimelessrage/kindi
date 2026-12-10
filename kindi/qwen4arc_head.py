# SPDX-License-Identifier: AGPL-3.0-only
"""Qwen4's output head on an Intel GPU.

``output.weight`` is the largest matrix of the host path: 248,320 rows of 2,048 values (417 MB in
Q6_K).  ``fnmodel.c`` reads it once per token with int8 activations, 25 ms of a 234 ms token at
4.3 tok/s.  This module keeps the matrix on the card and calls it through ``fm_set_head_hook``:
one launch per forward (or per checked window, up to ``FC_TMAX`` rows) and one read of the logits.

The card multiplies in f32; the host path quantizes the activations to int8 with one scale per 32
values.  The two agree to rounding, not bit for bit, so a near-tie can pick a different token.  A
failed call returns False and the engine computes the head itself, so this path can never lose the
logits.

    from kindi import qwen4moe_c, qwen4arc_head
    m = qwen4moe_c.Model(path)
    head = qwen4arc_head.ArcHead(m, device_name="Arc")
    m.set_head_hook(head, name="Arc head")
"""
import ctypes
import time

import numpy as np

from . import qwen4exp_quant as Q
from .intel_q4k import Q4KMatVec
from .intel_q6k import Q6KMatVec
from .intel_q8k import Q8KMatVec
from .qwen4exp_quant import NAMES, Q4_K, Q6_K, Q8_0

KERNELS = {Q4_K: Q4KMatVec, Q6_K: Q6KMatVec, Q8_0: Q8KMatVec}


def _view(ptr, n):
    """A writable float32 NumPy view of a C float buffer."""
    buf = (ctypes.c_float * int(n)).from_address(int(ptr))
    return np.frombuffer(buf, dtype=np.float32)


class ArcHead(object):
    """The file's output head on one Intel GPU, as the C engine's head hook."""

    def __init__(self, model, device_name=None, device=0, log=print):
        self.log = log or (lambda *a: None)
        self.V = int(model.V)
        self.width = int(model.H)
        try:
            mm, base, ne, ty = model.w.t["output.weight"]
        except KeyError:
            raise ValueError("qwen4arc_head: the file has no output.weight") from None
        if (int(ne[0]), int(ne[1])) != (self.width, self.V):
            raise ValueError("qwen4arc_head: output.weight is %s, expected [%d, %d]"
                             % (list(ne), self.width, self.V))
        cls = KERNELS.get(ty)
        if cls is None:
            raise ValueError("qwen4arc_head: the head is %s, which has no Arc head kernel "
                             "(supported: Q4_K, Q6_K, Q8_0)" % NAMES.get(ty, ty))
        n = Q.nbytes(ty, self.width * self.V)
        self._closed = False
        self.calls = 0
        self.seconds = 0.0
        self.child = cls(device_name=device_name, device=device)
        try:
            self.child.add("head", mm[base:base + n], self.V, self.width)
        except Exception:
            self.child.close()
            raise
        self.name = NAMES.get(ty, ty)
        self.log("Qwen4 Arc head: %s, %d x %d %s, %.0f MB"
                 % (self.child.device_name, self.V, self.width, self.name, n / 1e6))

    def __call__(self, nt, xp, logitsp):
        """One head call from ``fnmodel.c``: ``x`` [nt, 2048] -> ``logits`` [nt, V]."""
        if self._closed:
            return False
        t0 = time.perf_counter()
        try:
            nt = int(nt)
            x = _view(xp, nt * self.width).reshape(nt, self.width)
            y = self.child.matmul("head", x)
            dst = _view(logitsp, nt * self.V).reshape(nt, self.V)
            dst[:] = y
            self.calls += 1
            return True
        finally:
            self.seconds += time.perf_counter() - t0

    def stats(self):
        return {"device": self.child.device_name, "rows": self.V, "width": self.width,
                "type": self.name, "bytes": int(self.child.bytes), "calls": self.calls,
                "seconds": round(self.seconds, 3),
                "ms_per_call": round(1000.0 * self.seconds / self.calls, 3) if self.calls else None}

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.child.close()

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


__all__ = ["ArcHead", "KERNELS"]
