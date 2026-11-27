# SPDX-License-Identifier: AGPL-3.0-only
"""The Bonsai 2.5 MTP head (blk.64) for the Arc path: extraction plus the head forward.

Prism ships the 27B draft head in the same file as the model: one Qwen3.5 decoder block
(``blk.64``: gated attention with q/k norms and a 17,408-wide FFN, stored Q4_0) plus the four
``nextn`` tensors that turn it into a multi-token-prediction head.  ``kindi convert`` leaves
the block out of the pack and records its names under ``mtp_head`` in ``kindi_pack.json``.

This module is the two missing pieces before any drafting on the Arc, and deliberately no
more:

- :func:`extract_blk64` copies the 15 tensors out of the ``-mtp`` GGUF into one sidecar file
  (``mtp_blk64.npz`` next to the pack): the eight Q4_0 matrices as raw blocks plus the seven
  f32 norms, the output norm and the dims.  The Arc has no Q4_0 kernel, so the sidecar keeps
  the bytes and the forward dequantizes once at load; nothing here converts the head into a
  model layer.
- :class:`Head` runs the head forward in host numpy.  It subclasses ``mtp_cpu.Head`` so the
  row math is the same code, not a transcription: the risk this pins is the wiring (shapes,
  the dequant, the embedding source, the output projection), which is what the twin test
  checks.  The trunk residual and the embedding row come from the Arc side (host vectors —
  the residual stream already lives on the host in ``intel_step``); the output projection is
  an injected ``eng``-shaped stub, so the same head runs against the device GEMV, the host
  ternary reference, or a test double.

What this is not: there is no T-token verify loop here (the Arc GEMV path measures verify
at ~= T single steps, so a loop would not pay), no drafting on any serving path, and no
speed claim.  The gate is greedy token identity against ``mtp_cpu.Head`` on the same inputs.
"""

import json
import os

import numpy as np

from . import mtp_cpu
from .gguf import GGUF

F32 = np.float32

SIDECAR = "mtp_blk64.npz"


def find_block(gguf_path):
    """The head block number of a ``-mtp`` GGUF (``64``), or None without the head."""
    g = GGUF(gguf_path)
    by = {t[0]: t for t in g.tensors}
    for name in by:
        if name.endswith(".nextn.eh_proj.weight"):
            return int(name.split(".")[1])
    return None


def extract_blk64(gguf_path, out_path, log=print):
    """Copy blk.64 out of the ``-mtp`` GGUF into an Arc-usable sidecar file.

    The eight Q4_0 matrices go in as raw blocks (dequantized once at load, since the Arc
    has no Q4_0 kernel); the seven f32 norms, the output norm and the dims go in as they
    are.  Returns the sidecar path.  Refuses a file without the head instead of writing a
    partial sidecar.
    """
    g = GGUF(gguf_path)
    by = {t[0]: t for t in g.tensors}
    block = find_block(gguf_path)
    if block is None:
        raise ValueError("kindi: %s carries no MTP head (no blk.N.nextn.eh_proj.weight)" % gguf_path)
    pre = "blk.%d." % block
    kv = g.kv
    dims = {"D": int(kv["qwen35.embedding_length"]), "NFF": int(kv["qwen35.feed_forward_length"]),
            "NH": int(kv["qwen35.attention.head_count"]),
            "NHKV": int(kv["qwen35.attention.head_count_kv"]),
            "HD": int(kv["qwen35.attention.key_length"]),
            "RD": int(kv["qwen35.rope.dimension_count"]),
            "base": float(kv["qwen35.rope.freq_base"]), "block": int(block)}
    data0 = int(g.data_start)
    out = {}
    with open(gguf_path, "rb") as f:
        for key, suffix in mtp_cpu.MATS:
            name = pre + suffix
            ne, ty, off = by[name][1], by[name][2], by[name][3]
            cols, rows = int(ne[0]), int(np.prod(ne[1:]))
            if ty != mtp_cpu.Q4_0:
                raise ValueError("kindi: %s is GGUF type %d, expected Q4_0" % (name, ty))
            if cols % 32:
                raise ValueError("kindi: %s has %d columns, not a multiple of 32" % (name, cols))
            f.seek(data0 + off)
            raw = np.frombuffer(f.read(rows * (cols // 32) * 18), dtype=np.uint8).copy()
            if raw.size != rows * (cols // 32) * 18:
                raise ValueError("kindi: %s is truncated" % name)
            out["q4_" + key] = raw.reshape(rows, cols // 32, 18)
        for key, suffix in mtp_cpu.NORMS:
            name = pre + suffix
            ne, ty, off = by[name][1], by[name][2], by[name][3]
            cols, rows = int(ne[0]), int(np.prod(ne[1:]))
            if ty != 0 or rows != 1:
                raise ValueError("kindi: %s is GGUF type %d, expected F32" % (name, ty))
            f.seek(data0 + off)
            v = np.frombuffer(f.read(4 * cols), dtype=F32).copy()
            if v.size != cols:
                raise ValueError("kindi: %s is truncated" % name)
            out["n_" + key] = v
        ne = by["output_norm.weight"]
        f.seek(data0 + int(ne[3]))
        out_w = np.frombuffer(f.read(4 * int(ne[1][0])), dtype=F32).copy()
        if out_w.size != int(ne[1][0]):
            raise ValueError("kindi: output_norm.weight is truncated")
        out["out_norm_w"] = out_w
    out["dims_json"] = np.array(json.dumps(dims))
    out["meta_json"] = np.array(json.dumps({"source": os.path.basename(gguf_path), "block": int(block)}))
    np.savez(out_path, **out)
    (log or (lambda *a: None))("MTP head sidecar: blk.%d, %d arrays -> %s" % (block, len(out), out_path))
    return out_path


class Head(mtp_cpu.Head):
    """The blk.64 head forward, sharing ``mtp_cpu.Head``'s row math.

    ``sidecar`` is an ``extract_blk64`` file; ``eng`` is the output-projection stub
    (``gemv_rows``/``head_name``/``ylog_n``/``head_off``, as ``mtp_cpu`` expects);
    ``embed`` maps a token id to its raw PTQ1_0 embedding row; ``signs``/``hb`` are the
    pack's fold signs and Hadamard block for the output projection.  Q4_0 matrices are
    dequantized once here with ``mtp_cpu.q4_dequant`` (the Arc has no Q4_0 kernel and
    this host has no C compiler for ``kc_q4gemv``); every row after that is float32
    numpy, and the gate is token identity against the CPU head on the same inputs.
    """

    def __init__(self, sidecar, eng, embed, signs, hb, k=4, window=64, log=print):
        self.path = str(sidecar)
        with np.load(str(sidecar)) as z:
            dims = json.loads(str(z["dims_json"]))
            raw = {key: np.array(z["q4_" + key]) for key, _sfx in mtp_cpu.MATS}
            norms = {key: np.array(z["n_" + key], dtype=F32) for key, _sfx in mtp_cpu.NORMS}
            out_w = np.array(z["out_norm_w"], dtype=F32)
        self.dims = d = dims
        self.w = {key: (np.ascontiguousarray(raw[key]),
                        int(raw[key].shape[0]),
                        int(raw[key].shape[1]) * 32)
                  for key in raw}
        # dequantize once: (rows, cols) float32 per matrix, the numpy GEMV input
        self.f32 = {key: mtp_cpu.q4_dequant(arr, rows, cols).astype(F32)
                    for key, (arr, rows, cols) in self.w.items()}
        self.n = norms
        self.out_w = out_w
        self.eng = eng
        self._embed_fn = embed
        self.signs = np.asarray(signs, dtype=F32)
        self.hb = int(hb)
        self.k, self.W = int(k), int(window)
        self.order = "eh"
        self.hidden = "raw"
        self.emb_mode = "raw"
        self.rope_off = 0
        self.seed_enabled = False
        self.seed_last = False
        self.last_u = None
        self.K = np.zeros((self.W, d["NHKV"], d["HD"]), dtype=F32)
        self.V = np.zeros((self.W, d["NHKV"], d["HD"]), dtype=F32)
        self.kp = np.full(self.W, -(1 << 30), dtype=np.int64)
        self.stats = {"rows": 0, "drafts": 0}
        self.reset()
        (log or (lambda *a: None))("Arc MTP head ready: blk.%d sidecar %s, %d heads x %d, window %d" % (
            d["block"], sidecar, d["NH"], d["HD"], self.W))

    def _gemv(self, key, x):
        return self.f32[key] @ np.asarray(x, dtype=F32)

    def _embed(self, tok):
        return self._embed_fn(int(tok))
