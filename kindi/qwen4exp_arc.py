# SPDX-License-Identifier: AGPL-3.0-only
"""Qwen4-35B-A3B routed experts on an Intel Arc GPU.

The Qwen4 reference forward (``kindi.qwen4exp_ref``) normally decodes each routed expert
to float32 and multiplies it on the host.  That is exact but keeps the whole 18.8 GB expert
set busy on the CPU and in host RAM.  This module keeps the file's own Q4_K / IQ4_XS / Q5_K /
Q6_K blocks on the A770 and runs gate, up and down there, with a bounded least-recently-used
hot set: a cold expert is uploaded before use and an old one is evicted to make room.  Routing,
the shared expert, attention and every dense matrix stay in the reference on the host.

It is a **reference path**, not a serving engine: there is no batched prefill, speculative
decode, prompt cache or OpenAI server here.  The gain it is built for is host work and
capacity, not a tok/s claim.  The kernels are the same dequantizing GEMVs as
``kindi.intel_q5k``/``intel_q6k`` and are checked against the repo's exact decoders.

    from kindi.qwen4exp_arc import ArcExperts
    model = qwen4exp_ref.Model(path)
    model.cpu_experts = ArcExperts(model, device_name="Arc")   # auto: 11.7 GiB on the A770
    tokens, t_prompt, times = model.generate(ids, 4)
"""
import os
from collections import OrderedDict

import numpy as np

from . import qwen4exp_quant as Q
from .intel_cl import CLAllocationError
from .intel_iq4xs import IQ4XSMatVec
from .intel_q4k import Q4KMatVec
from .intel_q5k import Q5KMatVec
from .intel_q6k import Q6KMatVec

# The routed-expert tensor names of one Qwen4 layer, in the order gate, up, down.
EXPERT_NAMES = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
# type id -> the kernel family that reads its blocks
KERNELS = {Q.Q4_K: "q4", Q.IQ4_XS: "iq4xs", Q.Q5_K: "q5", Q.Q6_K: "q6"}
DEFAULT_HOT_GB = 10.0
HOT_GB_MAX = 13.0
HOT_GB_RESERVE = 2.0
HOT_GB_RESERVE_MAX = 4.0
HOT_GB_RESERVE_SHARE = 0.25
HOT_GB_FREE_MARGIN = 0.5


def auto_hot_gb(global_mem_mib, free_mem_mib=None):
    """The expert budget a device can hold with room for the other buffers.

    A 16 GiB card used to keep 13 GiB, which leaves only 2 GiB for the display, another
    process or the driver; a first expert upload can fail when they use more.  The
    reserve is now a quarter of the device, between 2 and 4 GiB (3.9 GiB on the 15.6 GiB
    A770).  The 13 GiB cap is the measured A770 limit.

    OpenCL has no portable free-memory query and Intel's driver reports none, so a
    backend that does supply ``free_mem_mib`` gets a budget from it; otherwise the
    reserve is the estimate.  A report above the device total is clamped to it, and
    zero free memory means stream every expert.  ``None`` for an unknown total keeps
    the old 10 GiB default.
    """
    if not global_mem_mib:
        return DEFAULT_HOT_GB
    total = float(global_mem_mib) / 1024.0
    if free_mem_mib is not None:
        free = min(total, max(0.0, float(free_mem_mib) / 1024.0))
        if free <= HOT_GB_FREE_MARGIN:
            return 0.0
        return min(HOT_GB_MAX, free - HOT_GB_FREE_MARGIN)
    reserve = min(HOT_GB_RESERVE_MAX, max(HOT_GB_RESERVE, total * HOT_GB_RESERVE_SHARE))
    if total <= reserve:
        return 0.0                     # no room for a hot set; stream every expert
    return min(HOT_GB_MAX, total - reserve)


def _silu(x):
    # A branch on the sign keeps exp out of overflow for large routed activations;
    # 1 / (1 + exp(-x)) and exp(x) / (1 + exp(x)) are the same function.
    e = np.exp(-np.abs(x))
    return (x * np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))).astype(np.float32, copy=False)


def _allocation_failure(exc):
    """True for the typed OpenCL buffer-allocation failures a full device reports.

    Only ``intel_cl.create_buffer`` raises CLAllocationError, and only for clCreateBuffer
    statuses.  CL_MEM_OBJECT_ALLOCATION_FAILURE is -4, CL_OUT_OF_RESOURCES -5 and
    CL_OUT_OF_HOST_MEMORY -6.  A launch error or a malformed tensor carrying the same hex
    text in a plain ValueError is not a cache-budget signal and must not evict the hot set.
    """
    return isinstance(exc, CLAllocationError) and exc.code in (-4, -5, -6)


def _accumulate(out, tok, values):
    """Add each row of values into out at tok, including duplicate tok rows.

    ``out[tok] += values`` does not accumulate duplicate indices: with tok [0, 0] it
    keeps only the last row.  A router cannot normally select one expert twice in a
    token, but an external caller can.  np.add.at is the documented operation and is
    used only on this small (tokens, hidden) output.
    """
    np.add.at(out, tok, values)


def _validated_ids(ids, n_expert):
    """Expert ids as int64, before any cache lookup or eviction. No silent truncation."""
    raw = np.asarray(ids)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("Qwen4 Arc experts: ids must be an integer array, got %s" % raw.dtype)
    ids = raw.astype(np.int64, copy=False)
    if ids.size:
        low, high = int(ids.min()), int(ids.max())
        if low < 0 or high >= int(n_expert):
            bad = low if low < 0 else high
            raise ValueError("Qwen4 Arc experts: expert id %d is outside 0..%d"
                             % (bad, int(n_expert) - 1))
    return ids


class ArcExperts(object):
    """The routed-expert path of a Qwen4 reference model, on one Intel GPU.

    ``hot_gb`` is the device budget for expert weights.  When it is None, the budget is
    a quarter of the device's total memory below that (2-4 GiB), capped at 13 GiB (the
    A770 keeps 11.7 GiB); ``KINDI_QWEN4_HOT_GB`` overrides that.  The hot set is an LRU
    over whole experts (gate, up and down together); an expert larger than the budget is
    uploaded, used and released in the same call, so the cache never grows past the
    budget because of one entry.  Total memory is not free memory: if an allocation
    fails, forward() drops the hot set, halves the budget and retries; a second failure
    streams every expert, so another process on the card costs speed rather than a
    failed request.
    """

    def __init__(self, model, device_name=None, device=0, hot_gb=None, log=print):
        self.model = model
        self.W = model.w
        self.log = log or (lambda *a: None)
        self.q5 = Q5KMatVec(device_name=device_name, device=device)
        auto = False
        try:
            if hot_gb is None:
                raw = os.environ.get("KINDI_QWEN4_HOT_GB")
                if raw:
                    hot_gb = float(raw)
                else:
                    hot_gb = auto_hot_gb(self.q5.info.get("global_mem_mib"),
                                         self.q5.info.get("free_mem_mib"))
                    auto = True
            hot_gb = float(hot_gb)
        except (TypeError, ValueError):
            self.q5.close()
            raise ValueError("hot_gb must be a number of gigabytes, got %r" % (hot_gb,)) from None
        if hot_gb < 0:
            self.q5.close()
            raise ValueError("hot_gb must be non-negative, got %r" % hot_gb)
        self.budget = int(hot_gb * (1 << 30))       # GiB, like the VRAM figures
        self.hot_auto = auto
        self._closed = False
        # One device read per expert phase (gate + up, then down) instead of one per matrix: the
        # per-call blocking read was 273 us of a 283 us 2 KiB GEMV.  KINDI_QWEN4_EXPERT_BATCH=0
        # keeps the per-expert read path as the A/B control.
        self.batch = os.environ.get("KINDI_QWEN4_EXPERT_BATCH") != "0"
        try:
            self.q4 = Q4KMatVec(share=self.q5)
            self.iq4xs = IQ4XSMatVec(share=self.q5)
            self.q6 = Q6KMatVec(share=self.q5)
        except BaseException:
            # A child kernel can fail to build after the context exists.  The caller has
            # no object to close in that case, so close the owner here (it also releases
            # any child that did start).
            self.q5.close()
            raise
        self._kernels = {"q4": self.q4, "iq4xs": self.iq4xs, "q5": self.q5, "q6": self.q6}
        self.cache = OrderedDict()          # (layer, expert) -> (need, ((name, key), ...))
        self.bytes = 0
        self.hits = self.misses = self.uploads = self.evictions = 0
        self.oom_fallbacks = 0
        self._meta = {}                     # (layer, name) -> (rows, cols, type, nbytes, mm, base)
        detail = ""
        if auto:
            free = self.q5.info.get("free_mem_mib")
            detail = " (auto, device %.1f GiB%s)" % (
                self.q5.info.get("global_mem_mib", 0) / 1024.0,
                ", free %.1f GiB" % (free / 1024.0) if free is not None else "")
        self.log("Qwen4 Arc experts: %s, hot set %.1f GiB%s"
                 % (self.q5.device_name, hot_gb, detail))

    # ---- tensor metadata -------------------------------------------------
    def _matrix(self, layer, name):
        """(rows, cols, type, raw nbytes, memmap, base) of one expert matrix of a layer."""
        meta = self._meta.get((layer, name))
        if meta is not None:
            return meta
        tensor = "blk.%d.%s" % (layer, name)
        try:
            mm, base, ne, ty = self.W.t[tensor]
        except KeyError:
            raise ValueError("Qwen4 Arc experts: %s is not in this file" % tensor) from None
        if len(ne) != 3:
            raise ValueError("Qwen4 Arc experts: %s is not a 3-D expert tensor (%s)" % (tensor, ne))
        rows, cols = int(ne[1]), int(ne[0])
        if ty not in KERNELS:
            raise ValueError("Qwen4 Arc experts: %s is %s, which has no Arc expert kernel "
                             "(supported: Q4_K, IQ4_XS, Q5_K, Q6_K)"
                             % (tensor, Q.NAMES.get(ty, ty)))
        n = Q.nbytes(ty, rows * cols)
        meta = (rows, cols, ty, n, mm, base)
        self._meta[(layer, name)] = meta
        return meta

    def _read(self, layer, name, expert):
        rows, cols, ty, n, mm, base = self._matrix(layer, name)
        if not 0 <= int(expert) < self._experts(layer, name):
            raise ValueError("Qwen4 Arc experts: expert %d is outside blk.%d.%s"
                             % (expert, layer, name))
        off = base + int(expert) * n
        return mm[off:off + n], rows, cols, ty

    def _experts(self, layer, name):
        _rows, _cols, _ty, _n, _mm, _base = self._matrix(layer, name)
        return int(self.W.t["blk.%d.%s" % (layer, name)][2][2])

    # ---- the hot set -----------------------------------------------------
    def _drop(self, key):
        need, made = self.cache.pop(key)
        for name, skey in made:
            self._kernels[KERNELS[self._meta[(key[0], name)][2]]].remove(skey)
        self.bytes -= need
        self.evictions += 1

    def _evict_for(self, need):
        while self.cache and self.bytes + need > self.budget:
            self._drop(next(iter(self.cache)))

    def _upload(self, layer, expert):
        """Upload one expert's three matrices; the caller handles an allocation failure."""
        need = sum(self._matrix(layer, name)[3] for name in EXPERT_NAMES)
        # Evict before the upload: the card must already have room when the
        # first buffer is created.  An expert larger than the whole budget
        # clears the set (it is used once and released below).  If the upload
        # fails, the victims stay evicted (a later miss re-reads them) but the
        # partial upload is released below, so the cache remains consistent.
        self._evict_for(need)
        made = []
        try:
            for name in EXPERT_NAMES:
                raw, rows, cols, ty = self._read(layer, name, expert)
                child = self._kernels[KERNELS[ty]]
                skey = "%d:%d:%s" % (layer, expert, name)
                child.add(skey, raw, rows, cols)
                made.append((name, skey))
        except Exception:
            for name, skey in made:
                self._kernels[KERNELS[self._meta[(layer, name)][2]]].remove(skey)
            raise
        self.uploads += len(made)
        if need <= self.budget:
            self.cache[(int(layer), int(expert))] = (need, tuple(made))
            self.bytes += need
        return tuple(made)

    def _ensure(self, layer, expert):
        """The cache entry of one expert, uploading gate/up/down together on a miss."""
        n_expert = self._experts(layer, EXPERT_NAMES[0])
        if not 0 <= int(expert) < n_expert:
            raise ValueError("Qwen4 Arc experts: expert %d is outside 0..%d"
                             % (int(expert), n_expert - 1))
        key = (int(layer), int(expert))
        entry = self.cache.get(key)
        if entry is not None:
            self.cache.move_to_end(key)
            self.hits += 1
            return entry[1]
        self.misses += 1
        return self._upload(layer, expert)

    def _run(self, layer, made, x):
        name, skey = made
        _rows, _cols, ty, _n, _mm, _base = self._matrix(layer, name)
        return self._kernels[KERNELS[ty]].matmul(skey, x)

    def _release_once(self, layer, expert, made):
        if (int(layer), int(expert)) in self.cache:
            return
        for name, skey in made:
            self._kernels[KERNELS[self._meta[(layer, name)][2]]].remove(skey)

    def _batch(self, layer, calls):
        """``[((name, key), x), ...]`` -> ``[y, ...]``, one device read per kernel family."""
        groups, order = {}, []
        for i, ((name, skey), x) in enumerate(calls):
            child = self._kernels[KERNELS[self._matrix(layer, name)[2]]]
            group = groups.get(id(child))
            if group is None:
                group = groups[id(child)] = (child, [])
                order.append(id(child))
            group[1].append((i, skey, x))
        out = [None] * len(calls)
        for gid in order:
            child, items = groups[gid]
            ys = child.matmul_batch([(skey, x) for _i, skey, x in items])
            for (i, _skey, _x), y in zip(items, ys, strict=True):
                out[i] = y
        return out

    def _forward_each(self, layer, x, ids, weights):
        """The per-expert path: one blocking device read per gate, up and down matrix."""
        out = np.zeros_like(x)
        for expert in np.unique(ids).tolist():
            tok, slot = np.where(ids == expert)
            xe = np.ascontiguousarray(x[tok])
            made = self._ensure(layer, expert)
            try:
                # gate/up read the stream; down reads the 512-wide expert hidden state.
                gate = self._run(layer, made[0], xe)
                up = self._run(layer, made[1], xe)
                down = self._run(layer, made[2], _silu(gate) * up)
                _accumulate(out, tok, down * weights[tok, slot][:, None])
            finally:
                self._release_once(layer, expert, made)
        return out

    def _clear_cache(self):
        """Release every cached expert; the budget decides whether the set refills."""
        while self.cache:
            self._drop(next(iter(self.cache)))
        self.bytes = 0

    def _disable_hot_set(self):
        """Release the cache after an allocation failure and stream from now on."""
        self._clear_cache()
        self.budget = 0

    def _reduce_hot_set(self):
        """Free the cache and halve the budget after one allocation failure.

        Dropping the cache releases the experts that other VRAM use is competing with;
        the lower cap then leaves room for the allocation that just failed, so a busy
        card keeps a smaller hot set instead of losing every cached expert.
        """
        self._clear_cache()
        self.budget //= 2
        if self.budget < (1 << 20):
            self.budget = 0

    # ---- the reference hook ----------------------------------------------
    def forward(self, layer, x, ids, weights):
        """Routed-expert output for ``x`` (T, H), router ``ids`` (T, n_used) and ``weights``.

        This is the interface ``qwen4exp_ref.Model.cpu_experts`` expects.  Every selected
        expert is computed on the card; the weighted sum keeps the reference's per-token
        slot order.  With ``self.batch`` all experts of the layer share one input and one
        output buffer and one blocking read per phase (the same kernels and arithmetic);
        without it every matrix waits for its own read.
        """
        if self._closed:
            raise RuntimeError("Qwen4 Arc experts: the device is closed")
        x = np.ascontiguousarray(x, dtype=np.float32)
        ids = _validated_ids(ids, self._experts(layer, EXPERT_NAMES[0]))
        weights = np.asarray(weights, dtype=np.float32)
        if x.ndim != 2 or ids.ndim != 2 or ids.shape != weights.shape or x.shape[0] != ids.shape[0]:
            raise ValueError("Qwen4 Arc experts: x, ids and weights must be (T, H) and two (T, n_used)")
        try:
            return self._forward_validated(layer, x, ids, weights)
        except Exception as exc:
            if not self.budget or not _allocation_failure(exc):
                raise
            # Other allocations can fill the reserve before an expert.  Unwind has
            # released this call's buffers, so free the cache and retry smaller.
            self.oom_fallbacks += 1
            before = self.budget
            self._reduce_hot_set()
            self.log("Qwen4 Arc experts: device allocation failed; hot set %.1f -> %.1f GiB, retrying"
                     % (before / float(1 << 30), self.budget / float(1 << 30)))
            try:
                return self._forward_validated(layer, x, ids, weights)
            except Exception as retry:
                if not self.budget or not _allocation_failure(retry):
                    raise
                self.oom_fallbacks += 1
                self.log("Qwen4 Arc experts: allocation failed again; hot set disabled, streaming experts")
                self._disable_hot_set()
                return self._forward_validated(layer, x, ids, weights)

    def _forward_one(self, layer, x, ids_row, weights_row):
        """Decode fast path: one token, one shared input slice, stacked SiLU, exact order."""
        experts = np.unique(ids_row).tolist()
        one = sum(self._matrix(layer, name)[3] for name in EXPERT_NAMES)
        if len(experts) * one > self.budget:
            return self._forward_each(layer, x, ids_row[None, :], weights_row[None, :])
        entries = []
        try:
            for expert in experts:
                slots = np.nonzero(ids_row == expert)[0]
                entries.append((expert, slots, self._ensure(layer, expert)))
            calls = []
            for _expert, _slots, made in entries:
                # Every expert reads the same single token row: no per-expert gather copy.
                calls.append((made[0], x))
                calls.append((made[1], x))
            got = self._batch(layer, calls)
            mid = _silu(np.stack(got[0::2])) * np.stack(got[1::2])
            calls = [(made[2], mid[i]) for i, (_e, _s, made) in enumerate(entries)]
            downs = self._batch(layer, calls)
            out = np.zeros_like(x)
            row = out[0]
            for i, (_expert, slots, _made) in enumerate(entries):
                down = downs[i][0]
                for s in slots:
                    row += down * weights_row[s]
            return out
        finally:
            for expert, _slots, made in entries:
                self._release_once(layer, expert, made)

    def _forward_validated(self, layer, x, ids, weights):
        if not self.batch:
            return self._forward_each(layer, x, ids, weights)
        if x.shape[0] == 1:
            return self._forward_one(layer, x, ids[0], weights[0])
        experts = np.unique(ids).tolist()
        one = sum(self._matrix(layer, name)[3] for name in EXPERT_NAMES)
        if len(experts) * one > self.budget:
            return self._forward_each(layer, x, ids, weights)      # one layer does not fit: stream it
        entries = []
        try:
            for expert in experts:
                tok, slot = np.where(ids == expert)
                entries.append((expert, tok, slot, self._ensure(layer, expert)))
            calls = []
            for _expert, tok, _slot, made in entries:
                xe = np.ascontiguousarray(x[tok])
                calls.append((made[0], xe))
                calls.append((made[1], xe))
            got = self._batch(layer, calls)
            calls = [(made[2], _silu(got[2 * i]) * got[2 * i + 1]) for i, (_e, _t, _s, made) in enumerate(entries)]
            downs = self._batch(layer, calls)
            out = np.zeros_like(x)
            for i, (_expert, tok, slot, _made) in enumerate(entries):
                _accumulate(out, tok, downs[i] * weights[tok, slot][:, None])
            return out
        finally:
            for expert, _tok, _slot, made in entries:
                self._release_once(layer, expert, made)

    def stats(self):
        return {
            "device": self.q5.device_name,
            "hot_gb": round(self.budget / (1 << 30), 3),
            "hot_auto": self.hot_auto,
            "experts": len(self.cache),
            "bytes": self.bytes,
            "hits": self.hits,
            "misses": self.misses,
            "uploads": self.uploads,
            "evictions": self.evictions,
            "oom_fallbacks": self.oom_fallbacks,
        }

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.cache.clear()
        self.bytes = 0
        self.q5.close()                     # closes the shared children too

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


__all__ = ["ArcExperts", "EXPERT_NAMES", "KERNELS", "DEFAULT_HOT_GB", "auto_hot_gb"]
