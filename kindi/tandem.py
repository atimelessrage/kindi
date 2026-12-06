# SPDX-License-Identifier: AGPL-3.0-only
"""Static CPU+GPU layer tandem for the dense Bonsai packs.

Two placements are supported:

* ``cpu-first``: the CPU owns layers ``0..n-1``, the GPU owns ``n..NL-1`` and the output head;
* ``gpu-first``: the GPU owns ``0..NL-n-1`` and the embedding, the CPU owns the last ``n`` layers
  and the output head.

The hidden state is handed over once per token, between two complete residual streams.  Each
backend keeps its own GDN state and K/V cache, so no per-layer synchronisation is needed inside a
token.  The CPU engine is the existing AVX2/FMA/F16C backend (with AVX2/F16C no-FMA and AVX-only
fallbacks).  The GPU side is either the plain engine (``Engine(layers=..., kv="q8_0")``) or - the
default - the plan engine (``TPEngine(layers=...)``, q8_0 K/V): both load only the layers in their
range and allocate q8_0 K/V only for the attention layers they own, so an offloaded layer really frees
VRAM instead of being loaded and ignored.  ``--tandem-gpu auto|plan|plain`` picks the owner
(``KINDI_TANDEM_GPU`` sets a default); a plan owner is one card, which is the only case it cannot
serve.

This is deliberately not a MoE engine.  A dense model needs every weight on every token, so an
expert-cache policy has nothing to cache.  The MoE approach is a separate design in
``docs/TANDEM-RUNTIME.md`` and is not implemented here.
"""
import hashlib
import json
import os
import time
from typing import Any, cast

import numpy as np

from .cache import Runner
from .cpu import Engine as CPUEngine
from .engine import MOE_BACKENDS, VOCAB
from .engine import Engine as GPUEngine
from .jsonio import load_json
from .trit5 import require_four

MODES = ("cpu-first", "gpu-first")
PlanEngine = None          # kindi.tp.TPEngine, imported on first use (it needs CuPy at import time)


def plan_engine_class():
    """The plan engine class, imported lazily so the CPU-only tests and the plain path never need it."""
    global PlanEngine
    if PlanEngine is None:
        from .tp import TPEngine as _TP
        PlanEngine = _TP
    return PlanEngine


def _normalise_mode(mode):
    return str(mode or "off").strip().lower().replace("_", "-")


LAYER_SPEC_FORMS = ("a count, an ordered layer list (0,1,2 or 0-2,4-6), gdn:N, "
                    "auto[:MiB] or rate[:FLOOR]")


def _parse_layers(text):
    """-> an int count, a tuple of layer numbers, or a spec string (``gdn:N``/``auto``/``rate``).

    Unknown forms are rejected with the accepted forms in the message; the model-dependent
    range checks (0..NL-1, the GDN count) stay in ``TandemEngine``/``gdn_first`` and name their
    own valid range.  A bare count must be at least one; zero is only meaningful in a list.
    """
    text = str(text).strip()

    def bad(why=None):
        raise ValueError("layer spec %r is not %s%s" % (text, LAYER_SPEC_FORMS,
                                                       " (%s)" % why if why else ""))

    try:
        count = int(text)
    except (TypeError, ValueError):
        pass
    else:
        if count <= 0:
            bad("a bare count must be at least 1")
        return count
    low = text.lower()
    if low.startswith("gdn:"):
        arg = low.partition(":")[2]
        try:
            int(arg)
        except ValueError:
            bad("gdn: needs a layer count, e.g. gdn:8")
        return low
    if low == "auto" or low.startswith("auto:"):
        arg = low.partition(":")[2]
        if arg:
            try:
                int(arg)
            except ValueError:
                bad("auto: needs a target in MiB, e.g. auto:8192")
        return low
    if low == "rate" or low.startswith("rate:"):
        arg = low.partition(":")[2]
        if arg:
            try:
                float(arg)
            except ValueError:
                bad("rate: needs a floor fraction, e.g. rate:0.25")
        return low
    parts = [p.strip() for p in text.replace(";", ",").split(",") for p in p.split() if p.strip()]
    if not parts:
        bad()
    flat = []
    for part in parts:
        # a-b or a:b both mean the inclusive contiguous block
        if "-" in part[1:] or ":" in part:
            sep = "-" if "-" in part[1:] else ":"
            try:
                lo, hi = part.split(sep, 1)
                lo, hi = int(lo), int(hi)
            except ValueError:
                bad("malformed entry %r" % part)
            if hi < lo:
                bad("range %r must be ascending" % part)
            if lo < 0:
                bad("layer numbers must be non-negative")
            flat.extend(range(lo, hi + 1))
        else:
            try:
                n = int(part)
            except ValueError:
                bad("malformed entry %r" % part)
            if n < 0:
                bad("layer numbers must be non-negative")
            flat.append(n)
    return tuple(flat)


SCRATCH_MIB = 192          # measured plain-engine scratch at 24K (113 MiB on the 9B, 157 on the 27B) + slack
PLAN_SCRATCH_MIB = 160     # the plan engine's own fixed buffers (prompt chunk buffers are not reserved here)
Q8_0 = 1.0 + 2.0 / 32      # q8_0: one int8 per value plus one fp16 scale per 32 values, two arrays (K and V)
GPU_OWNERS = ("auto", "plan", "plain")
MIB = 2 ** 20


def vram_budget_bytes(free_bytes, reserve_mib=512, budget_mib=None):
    """The GPU owner's planning ceiling: free memory less a reserve, capped by an explicit budget.

    ``reserve_mib`` is the headroom left for the display, the driver and allocation noise;
    ``budget_mib`` is an optional hard ceiling for the card (a P106-100 limited to 6 GiB, or an
    8 GiB display card limited to 7 GiB). A live free-memory figure still wins when it is lower:
    the planner never promises memory that is not currently available. ``budget_mib`` of 0 or
    None means no explicit ceiling.
    """
    try:
        reserve = int(reserve_mib or 0)
        ceiling = int(budget_mib or 0)
    except (TypeError, ValueError):
        raise SystemExit("kindi: tandem VRAM reserve and budget must be integers in MiB") from None
    if reserve < 0 or ceiling < 0:
        raise SystemExit("kindi: tandem VRAM reserve and budget cannot be negative")
    available = max(0, int(free_bytes) - reserve * MIB)
    if ceiling:
        available = min(available, ceiling * MIB)
    return available


def _pick_owner(kind, log=None):
    """-> 'plan' or 'plain' for the GPU side of a split.

    ``auto`` takes the plan engine whenever it can run: it is the default engine for every model it
    supports (the 2B/4B/9B are 1.5-2.5x faster there, and the 27B's kernels only exist there), it loads
    only the tensors of the layers it owns, and it reads the f32 file per tensor instead of uploading
    it whole. ``plain`` stays available for an A/B comparison and for the one case the plan engine
    cannot serve: a split across two GPU cards (a tandem GPU owner is one card). Both owners keep
    q8_0 K/V (the plain owner is constructed with ``kv="q8_0"``), so an offloaded layer frees its
    weights and its K/V under either owner.
    """
    kind = str(kind or "auto").strip().lower()
    if kind not in GPU_OWNERS:
        raise SystemExit("kindi: the tandem GPU owner must be auto, plan or plain (got %r)" % kind)
    log = log or (lambda *a: None)
    if kind != "auto":
        return kind
    from .engine import cp
    if cp is None or os.environ.get("KINDI_TP", "") == "0":
        return "plain"
    try:
        cards = int(os.environ.get("KINDI_CARDS") or cp.cuda.runtime.getDeviceCount())
    except Exception:                                              # noqa: BLE001 - no usable card: plain owner
        return "plain"
    if cards > 1:
        log("tandem: %d cards visible, the GPU owner stays the plain engine (a plan owner is one card)" % cards)
        return "plain"
    return "plan"


def pack_bytes(pack, man=None):
    """-> {'layers': {il: bytes}, 'f32_layers': {il: bytes}, 'f32': bytes, 'f32_global': bytes,
    'embed', 'head'} for the device footprint.

    A ternary tensor costs ``rows * ne0 / 4`` bytes of bcodes plus one fp16 scale per 128-column group;
    an f32 tensor costs 4 bytes per value. The plain engine uploads exactly the selected tensors and the
    whole f32 file; the plan engine reads per tensor, so only the owned layers' norms reach the card. These
    are the engine's device bytes, not the pack's.
    """
    man = man if man is not None else load_json(os.path.join(pack, "kindi_pack.json"))
    bi = load_json(os.path.join(pack, "bcodes_index.json"))["tensors"]
    idx = load_json(os.path.join(pack, "index.json"))["tensors"]

    def nbytes(name):
        rec = bi.get(name)
        if rec is not None:
            return rec["rows"] * rec["ne0"] // 4 + rec["rows"] * (rec["ne0"] // 128) * 2
        return int(idx.get(name, {}).get("nfloats", 0)) * 4

    layers, f32_layers = {}, {}
    for name in bi:
        if name.startswith("blk."):
            il = int(name.split(".")[1])
            layers[il] = layers.get(il, 0) + nbytes(name)
    for name in idx:
        if name.startswith("blk."):
            il = int(name.split(".")[1])
            if name in bi:
                continue
            layers[il] = layers.get(il, 0) + nbytes(name)
            if "f32_off" in idx[name]:
                f32_layers[il] = f32_layers.get(il, 0) + nbytes(name)
    head_name = man.get("head", "token_embd.weight")
    f32 = int(man.get("f32_bytes", 0))
    return {"layers": layers, "f32_layers": f32_layers, "embed": nbytes("token_embd.weight"),
            "head": nbytes(head_name), "f32": f32,
            "f32_global": max(0, f32 - sum(f32_layers.values()))}


def state_bytes(dims):
    """Recurrent state of one gated-delta layer on the device: the fp32 delta matrix (NV x HK x HK)
    plus the three conv channels (3 x CONV_CH).

    This is a per-layer cost that does not depend on the context, and on the 27B it is ~3.2 MiB per
    layer - 133 MiB over the 43 GDN layers a `gdn:16` split leaves on the GPU, which used to be
    hidden inside a fixed scratch allowance (the reason the plain estimate ran ~100 MiB under its
    measured peak). Zero when the geometry is unknown, so an estimate built from partial dims still
    works.
    """
    try:
        hk = int(dims["state_size"])
        nv = int(dims["gdn_inner"]) // hk
        conv = 2 * int(dims["groups"]) * hk + nv * hk
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return 0
    return nv * hk * hk * 4 + 3 * conv * 4


def kv_bytes(dims, ctx, mode="f16"):
    """K and V bytes for one attention layer at this context: fp16 (plain) or q8_0 (plan)."""
    values = int(ctx) * int(dims["kv_heads"]) * int(dims["head_dim"]) * 2      # K and V
    if mode == "q8_0":
        return int(values * Q8_0)
    return values * 2                                                          # fp16


def gpu_estimate(dims, sizes, ctx, cpu_layers=(), owner="plain"):
    """Device bytes the GPU owner needs when it owns every layer except ``cpu_layers``.

    ``plain``: the whole f32 file (it is uploaded as one file), the output head, the embedding unless the
    CPU owns layer 0, each remaining layer's tensors and recurrent state, the q8_0 K/V of each remaining
    attention layer and the measured plain scratch.

    ``plan``: the same weights, but the f32 file only for the owned layers (the plan engine reads tensor by
    tensor), q8_0 K/V (half of fp16), no device copy of the embedding (it lives in pinned host memory) and
    the plan engine's own scratch. This is the reason to prefer the plan owner: an offloaded layer costs
    its weights, and the layers that stay cost half the K/V for the same context.
    """
    NL = int(dims["layers"])
    interval = max(1, int(dims["full_attention_interval"]))
    cpu = frozenset(int(x) for x in cpu_layers)
    gpu = [il for il in range(NL) if il not in cpu]
    f32l = sizes.get("f32_layers") or {}
    st = state_bytes(dims)          # recurrent state of one GDN layer, charged per owned GDN layer
    # the output head lives on the GPU only when the GPU owns the last layer (cpu-first; in
    # gpu-first the CPU owns it, so charging it here would over-count by the head's size)
    head_on_gpu = bool(gpu) and (NL - 1) in gpu
    if owner == "plan":
        total = int(sizes.get("f32_global", 0)) + PLAN_SCRATCH_MIB * 2 ** 20
        if head_on_gpu:
            total += sizes["head"]
        for il in gpu:
            total += sizes["layers"].get(il, 0) + int(f32l.get(il, 0))
            total += kv_bytes(dims, ctx, "q8_0") if (il + 1) % interval == 0 else st
        return total
    total = sizes["f32"] + SCRATCH_MIB * 2 ** 20
    if head_on_gpu:
        total += sizes["head"]
    if 0 not in cpu:                                     # the CPU embeds when it owns layer 0
        total += sizes["embed"]
    for il in gpu:
        total += sizes["layers"].get(il, 0)
        total += kv_bytes(dims, ctx, "q8_0") if (il + 1) % interval == 0 else st
    return total


def plan_cpu_layers(dims, sizes, ctx, free_bytes, reserve_mib=512, target_mib=None, log=None,
                    owner="plain", vram_budget_mib=None):
    """The smallest CPU layer set that makes the GPU side fit, or ``()`` when no split is needed.

    Gated-delta layers go first, ascending: they cost no device K/V and little per-token CPU time, so
    they free VRAM at the lowest rate price (see ``gdn_first``). Attention layers are the last resort,
    because a CPU attention layer's cost grows with the context. The estimate is the GPU owner's actual
    allocation (see ``gpu_estimate``) plus a measured scratch allowance; with the plain owner on the 27B
    at 24K it predicts 7,778 MiB against a measured 7,783 MiB peak.

    The fit budget is ``vram_budget_bytes(free_bytes, reserve_mib, vram_budget_mib)``. The explicit
    budget is what makes a split happen on a card with plenty of free memory but a lower usable
    ceiling, such as a display card that must leave room for the desktop.
    """
    log = log or (lambda *a: None)
    NL = int(dims["layers"])
    interval = max(1, int(dims["full_attention_interval"]))
    budget = vram_budget_bytes(free_bytes, reserve_mib, vram_budget_mib)
    free_target = None if target_mib is None else int(target_mib) * 2 ** 20
    full = gpu_estimate(dims, sizes, ctx, (), owner=owner)

    order = [il for il in range(NL) if (il + 1) % interval] + [il for il in range(NL)
                                                              if (il + 1) % interval == 0]
    cpu = []
    while True:
        est = gpu_estimate(dims, sizes, ctx, cpu, owner=owner)
        over = est > budget
        short = free_target is not None and (full - est) < free_target
        if not over and not short:
            break
        if len(cpu) + 1 >= NL:
            raise SystemExit("kindi: tandem auto cannot fit this model at %d tokens on the usable GPU "
                             "budget of %d MiB (needs about %d MiB more); reduce --ctx, the reserve "
                             "or the ceiling"
                             % (int(ctx), budget // 2 ** 20, max(est - budget, 0) // 2 ** 20))
        cpu.append(order[len(cpu)])
    if not cpu:
        return ()
    cpu = tuple(sorted(cpu))
    est = gpu_estimate(dims, sizes, ctx, cpu, owner=owner)
    ceiling = (" (budget %d MiB)" % int(vram_budget_mib) if vram_budget_mib else "")
    log("tandem auto: %d CPU layer%s (%s) takes the %s GPU side to ~%d MiB "
        "(%d MiB freed; %d MiB budget%s)"
        % (len(cpu), "" if len(cpu) == 1 else "s", ",".join(str(x) for x in cpu), owner,
           est // 2 ** 20, (full - est) // 2 ** 20, budget // 2 ** 20, ceiling))
    return cpu


def load_ratio(pack_sha=None, path=None, cache_dir=None):
    """The split-ratio calibration for this pack, or None.

    ``tools/measure_split_ratio.py`` writes ``~/.cache/kindi/tandem/kindi-split-ratio-*.json``
    (roadmap item 2's seed); the runtime picks the file matching this pack's source hash.
    ``KINDI_TANDEM_RATIO`` overrides with an explicit path (the tracked benchmark copy)."""
    candidates = []
    if path is not None:
        candidates.append(path)
    override = os.environ.get("KINDI_TANDEM_RATIO")
    if override:
        candidates.append(override)
    cache = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "kindi", "tandem")
    if pack_sha:
        candidates.extend(os.path.join(cache, name) for name in
                          sorted(os.listdir(cache)) if name.startswith("kindi-split-ratio-")
                          and name.endswith(".json")) if os.path.isdir(cache) else []
    valid = []
    for candidate in candidates:
        try:
            with open(candidate, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or data.get("kind") != "kindi-split-ratio/1":
            continue
        if pack_sha is not None and str((data.get("pack") or {}).get("source_sha256")) != str(pack_sha):
            continue
        if not isinstance(data.get("predicted_tok_s"), dict):
            continue
        if not data.get("gpu"):
            # a stale early-run file written with no card detected must not outrank a live one
            valid.append((1, str(data.get("measured_utc") or ""), candidate, data))
            continue
        valid.append((0, str(data.get("measured_utc") or ""), candidate, data))
    if not valid:
        return None
    valid.sort(key=lambda v: v[1], reverse=True)   # newest first
    valid.sort(key=lambda v: v[0])                  # ...then a live measurement over a stale no-card file
    return valid[0][3]


def _predicted_rate(ratio, n, ctx):
    """Predicted tokens/s for a gdn:N split (see ``tools/measure_split_ratio.py``).

    Interpolates the calibration's two recorded contexts; below 8K it stays at the 8K row.
    """
    table = (ratio or {}).get("predicted_tok_s") or {}
    low = table.get("8k") or {}
    high = table.get("24k") or {}
    if not low and not high:
        return None
    key = str(n)
    if low and high:
        if key in low and key in high:
            t = min(1.0, max(0.0, (int(ctx) - 8192) / (24576 - 8192)))
            return low[key] * (1 - t) + high[key] * t
        return None
    row = low if low else high
    return row.get(key)


def plan_cpu_layers_rate(dims, sizes, ctx, free_bytes, reserve_mib=512, rate_floor=None,
                         ratio=None, log=None, owner="plan", pack_sha=None, vram_budget_mib=None):
    """The CPU layer set a measured ratio would pick: `rate`, or `rate:<frac>` with a floor.

    Candidates are the gdn-first counts that fit the GPU side (`gpu_estimate` <= budget, the
    same gate the fit planner uses). With a calibration the predicted rate breaks the tie
    between counts instead of free memory being the only judge (roadmap prior-art item 1).
    Bare `rate` takes the fastest fitting pick (smallest count); `rate:0.25` takes the largest
    count the calibration still predicts at >= 25% of the full-GPU rate. Without a calibration
    it must not invent numbers, so it behaves as the fit-only planner and says so in the log.
    """
    log = log or (lambda *a: None)
    NL = int(dims["layers"])
    interval = max(1, int(dims.get("full_attention_interval", 4)))
    budget = vram_budget_bytes(free_bytes, reserve_mib, vram_budget_mib)
    if ratio is None:
        ratio = load_ratio(pack_sha=pack_sha)
    (ratio or {}).get("predicted_tok_s") or {}
    full_rate = _predicted_rate(ratio, 0, ctx) if ratio else None
    floor_rate = None if (rate_floor is None or full_rate is None) else rate_floor * full_rate

    def fits(count):
        layers = gdn_first(dims, count) if count else ()
        return gpu_estimate(dims, sizes, ctx, layers, owner=owner) <= budget

    gdn_total = NL - sum(1 for il in range(NL) if (il + 1) % interval == 0)
    viable = [count for count in range(min(NL, gdn_total)) if fits(count)]
    if not viable:
        raise SystemExit("kindi: tandem rate cannot fit this model at %d tokens on the usable GPU "
                         "budget of %d MiB; reduce --ctx, the reserve or the ceiling"
                         % (int(ctx), budget // 2 ** 20))
    if not ratio:
        log("tandem rate: no split-ratio calibration found for this pack, so it falls back to the "
            "fit-only pick (run tools/measure_split_ratio.py to calibrate this machine)")
    if floor_rate is not None:
        pick = None
        for count in sorted(viable, reverse=True):          # largest count keeping the floor
            rate = _predicted_rate(ratio, count, ctx)
            if rate is not None and rate >= floor_rate:
                pick = (count, rate)
                break
        if pick is None:
            raise SystemExit("kindi: tandem rate floor %.0f%% of the full-GPU rate cannot be kept "
                             "while fitting at %d tokens; lower the rate floor or the context"
                             % (100 * rate_floor, int(ctx)))
        count, rate = pick
    else:
        count = viable[0]
        rate = _predicted_rate(ratio, count, ctx) if ratio else None
    layers = gdn_first(dims, count)
    est = gpu_estimate(dims, sizes, ctx, layers, owner=owner)
    if floor_rate is not None:
        by = "the measured ratio at a rate floor of %.0f%% of full-GPU" % (100 * rate_floor)
    elif rate is not None:
        by = "the fastest fitting split (calibrated)"
    else:
        by = "the fastest fitting split (fit only: the calibration has no row for it)"
    predicted = (" (predicted ~%.1f tok/s at %d tokens%s)" % (rate, int(ctx),
                 " (full GPU predicted %.1f)" % full_rate if full_rate else "")
                 if rate is not None else " (no predicted rate for this count)")
    ceiling = (" (budget %d MiB)" % int(vram_budget_mib) if vram_budget_mib else "")
    log("tandem rate: %d CPU layer%s (%s) by %s takes the %s GPU side to ~%d MiB%s%s"
        % (len(layers), "" if len(layers) == 1 else "s",
           ",".join(str(x) for x in layers), by,
           owner, est // 2 ** 20, predicted, ceiling))
    return tuple(layers)


def gdn_first(dims, count):
    """The first ``count`` layers that are not full-attention, ascending.

    A full-attention layer on the CPU is the worst thing a split can do to decode rate: its
    cost grows with the context and its K/V would otherwise have lived in VRAM, which is the
    memory a split is trying to save. A gated-delta (GDN) layer is the opposite: its per-token
    CPU cost is context-independent and its device state is tiny, so it is the layer to move.
    Attention layers stay on the GPU; that keeps the split's rate flat with position.
    """
    layers = int(dims.get("layers", 24))
    interval = max(1, int(dims.get("full_attention_interval", 4)))
    gdn = [il for il in range(layers) if (il + 1) % interval]
    try:
        count = int(count)
    except (TypeError, ValueError):
        raise SystemExit("kindi: gdn: needs a layer count, e.g. gdn:8 (got %r)" % (count,))
    if not 1 <= count < len(gdn):
        raise SystemExit("kindi: gdn:%d needs between 1 and %d CPU layers (the model has %d GDN layers)"
                         % (count, len(gdn) - 1, len(gdn)))
    return tuple(gdn[:count])


class _TandemCacheView(object):
    """The two owners' state in the shape ``cache.Runner`` expects.

    A checkpoint must contain the CPU and GPU recurrent state as well as the K/V cache of every
    attention layer, whichever owner runs it.  The lists below are the backends' own arrays (NumPy
    on the CPU, CuPy on the GPU), so a restore writes them in place; the cache never needs to know
    which side owns a layer.
    """

    def __init__(self, eng):
        self.tandem = eng
        self.ctx = int(eng.ctx)
        interval = int(eng.cpu.dims["full_attention_interval"])
        cpu_layers = frozenset(eng.cpu_range)
        gpu_layers = frozenset(eng.gpu_range)
        self.M, self.conv, self.Kc, self.Vc = [], [], [], []
        cpu_m = cpu_att = 0
        for il in range(eng.NL):
            if (il + 1) % interval == 0:
                if il in cpu_layers:
                    k, v = eng.cpu.Kc[cpu_att], eng.cpu.Vc[cpu_att]
                elif il in gpu_layers:
                    ki = eng.gpu._kvi[il]
                    k, v = eng.gpu.Kc[ki], eng.gpu.Vc[ki]
                else:
                    raise RuntimeError("kindi: layer %d has no tandem K/V owner" % il)
                if k is None or v is None:
                    raise RuntimeError("kindi: layer %d has no tandem K/V state" % il)
                self.Kc.append(k)
                self.Vc.append(v)
                if il in cpu_layers:
                    cpu_att += 1
            else:
                if il in cpu_layers:
                    m, c = eng.cpu.M[cpu_m], eng.cpu.conv[cpu_m]
                elif il in gpu_layers:
                    m, c = eng.gpu.M[il], eng.gpu.conv[il]
                else:
                    raise RuntimeError("kindi: layer %d has no tandem recurrent owner" % il)
                if m is None or c is None:
                    raise RuntimeError("kindi: layer %d has no tandem recurrent state" % il)
                self.M.append(m)
                self.conv.append(c)
                if il in cpu_layers:
                    cpu_m += 1
        # cache.engine_fingerprint() reads these; a tandem split has no chunk path or VRAM slot.
        self.g5 = bool(getattr(eng.gpu, "g5", False))
        self.g5l = bool(getattr(eng.gpu, "g5l", False))
        self.kv = getattr(eng.gpu, "kv", None) or "f16"
        self.chunk = {}
        self.chunk_ok = False
        self.cards = None
        self.ckpt_slot = None
        self.batch_max = 1

    def cache_fingerprint(self):
        return self.tandem.cache_fingerprint()

    def reset(self):
        self.tandem.reset()

    def feed(self, tok, pos):
        self.tandem.feed(tok, pos)

    def step(self, tok, pos):
        return self.tandem.step(tok, pos)


class TandemEngine(object):
    """A dense layer split over the CPU engine and one GPU engine."""

    def __init__(self, pack, ctx=4096, cpu_layers=None, mode="cpu-first", log=print, gpu=None,
                 vram_budget_mib=None, reserve_mib=None):
        self.log = log or (lambda *a: None)
        manifest = os.path.join(pack, "kindi_pack.json")
        man = load_json(manifest)
        require_four(man, "tandem")
        # Before the GPU is inspected: an unsupported family is a manifest fact, and refusing here keeps
        # the error the user sees about their model instead of about a missing card.
        backend = man.get("backend")
        if backend and backend != "kindi_bonsai":
            hint = ""
            if backend in MOE_BACKENDS:
                hint = (": a mixture-of-experts pack routes each token to a few experts, so its CPU/GPU "
                        "split is the expert-tier path in its own engine (dense core on the card, routed "
                        "experts host-resident with device slots) - `kindi plan` prints that placement")
            raise SystemExit("kindi: tandem splits the layers of the dense Bonsai packs; %r is not one%s"
                             % (backend, hint))
        self.gpu_kind = _pick_owner(gpu if gpu is not None else os.environ.get("KINDI_TANDEM_GPU", "auto"),
                                    log=self.log)
        dims = dict(man.get("dimensions") or {})
        self.NL = int(dims.get("layers", 24))
        if self.NL < 2:
            raise SystemExit("kindi: tandem needs at least two layers")
        self.mode = _normalise_mode(mode)
        if self.mode not in MODES:
            raise SystemExit("kindi: tandem mode must be cpu-first or gpu-first, not %r" % mode)
        if cpu_layers is None:
            cpu_layers = max(1, self.NL // 4)
        auto_target = None
        if isinstance(cpu_layers, str):
            try:
                cpu_layers = _parse_layers(cpu_layers)
            except ValueError as exc:
                raise SystemExit("kindi: %s" % exc)
            if isinstance(cpu_layers, str):
                kind, _, arg = cpu_layers.partition(":")
                if kind == "gdn":
                    cpu_layers = gdn_first(dims, arg)
                elif kind == "auto":
                    cpu_layers = "auto"
                    auto_target = int(arg) if arg.strip() else None
                elif kind == "rate":
                    cpu_layers = "rate"
                    auto_target = float(arg) if arg.strip() else None
                else:
                    raise SystemExit("kindi: --tandem-cpu-layers %r is not a count, a layer set or gdn:N/auto/rate"
                                     % cpu_layers)
        if cpu_layers in ("auto", "rate"):
            from .engine import cp as _cp
            if _cp is None:
                raise SystemExit("kindi: tandem auto needs a CUDA/ROCm GPU to read the free memory")
            free = int(_cp.cuda.runtime.memGetInfo()[0])
            sizes = pack_bytes(pack, man)
            need = gpu_estimate(dims, sizes, ctx, owner=self.gpu_kind) // 2 ** 20
            try:
                if reserve_mib is None:
                    reserve_mib = os.environ.get("KINDI_TANDEM_RESERVE_MB", "512")
                if vram_budget_mib is None:
                    vram_budget_mib = os.environ.get("KINDI_TANDEM_VRAM_MB", "0") or 0
                reserve_mib = int(reserve_mib or 0)
                vram_budget_mib = int(vram_budget_mib or 0) or None
            except (TypeError, ValueError):
                raise SystemExit("kindi: tandem VRAM reserve and budget must be integers in MiB") from None
            budget = vram_budget_bytes(free, reserve_mib, vram_budget_mib)
            if auto_target is None and need <= budget // 2 ** 20:
                raise SystemExit("kindi: this model already fits at %d tokens (~%d MiB needed, %d MiB usable%s); "
                                 "a split would only make it slower - run without --tandem, ask for a "
                                 "target with --tandem-cpu-layers auto:<MiB>, or lower --vram-budget-mib"
                                 % (int(ctx), need, budget // 2 ** 20,
                                    " (%d MiB reserve)" % reserve_mib if reserve_mib else ""))
            if cpu_layers == "auto":
                cpu_layers = plan_cpu_layers(dims, sizes, ctx, free,
                                             reserve_mib=reserve_mib, target_mib=auto_target,
                                             log=self.log, owner=self.gpu_kind,
                                             vram_budget_mib=vram_budget_mib)
            else:
                cpu_layers = plan_cpu_layers_rate(
                    dims, sizes, ctx, free, reserve_mib=reserve_mib,
                    rate_floor=auto_target, log=self.log, owner=self.gpu_kind,
                    pack_sha=man.get("source_sha256"), vram_budget_mib=vram_budget_mib)
        cpu_first = self.mode == "cpu-first"
        if isinstance(cpu_layers, (list, tuple)):
            explicit = tuple(int(x) for x in cpu_layers)
            if (not explicit or len(set(explicit)) != len(explicit)
                    or explicit != tuple(sorted(explicit))
                    or explicit[0] < 0 or explicit[-1] >= self.NL
                    or len(explicit) >= self.NL):
                raise SystemExit("kindi: tandem cpu layers %r must be a non-empty sorted subset of "
                                 "0..%d with at least one GPU layer" % (cpu_layers, self.NL - 1))
            self.cpu_layers = list(explicit)
            self.cpu_range = explicit
            gpu = tuple(il for il in range(self.NL) if il not in frozenset(explicit))
            self.gpu_range = gpu
        else:
            cpu_layers = int(cpu_layers)
            if not 1 <= cpu_layers < self.NL:
                raise SystemExit("kindi: tandem cpu layers must be between 1 and %d (got %d)"
                                 % (self.NL - 1, cpu_layers))
            self.cpu_layers = cpu_layers
            if cpu_first:
                self.cpu_range = tuple(range(0, cpu_layers))
                self.gpu_range = tuple(range(cpu_layers, self.NL))
            else:
                self.gpu_range = tuple(range(0, self.NL - cpu_layers))
                self.cpu_range = tuple(range(self.NL - cpu_layers, self.NL))
        self.cpu_first = cpu_first
        self._gpu_head = self.NL - 1 in self.gpu_range
        self.ctx = int(ctx)
        self.head_split = None
        split_text = os.environ.get("KINDI_TANDEM_HEAD_SPLIT", "").strip().lower()
        if split_text not in ("", "0", "off"):
            # The exact head is split by vocabulary rows: the CPU owns the lower rows and the GPU the
            # upper rows. Both run the same output norm and a disjoint slice of the head; the full
            # argmax is merged on the host. The plan engine owns its head inside its own card layout,
            # so this experiment is deliberately limited to the plain engine.
            if self.gpu_kind != "plain":
                raise SystemExit("kindi: the exact head row split needs --tandem-gpu plain")
            if man.get("head", "token_embd.weight") == "token_embd.weight":
                raise SystemExit("kindi: the exact head row split needs a separate output.weight; "
                                 "this pack ties the head to token_embd.weight")
            try:
                percent = float(split_text)
            except ValueError:
                raise SystemExit("kindi: KINDI_TANDEM_HEAD_SPLIT must be a percentage, e.g. 50") from None
            if not 0.0 < percent < 100.0:
                raise SystemExit("kindi: KINDI_TANDEM_HEAD_SPLIT must be between 0 and 100")
            cut = int(round(VOCAB * percent / 100.0 / 16.0)) * 16
            if not 0 < cut < VOCAB:
                raise SystemExit("kindi: KINDI_TANDEM_HEAD_SPLIT is too small at this vocabulary")
            self.head_split = (0, cut)
            self.log("tandem: exact head split %.1f%% on the CPU (rows 0..%d), %d..%d on the GPU"
                     % (percent, cut - 1, cut, VOCAB - 1))

        # Load only the CPU-owned slice: converting a whole 27B pack on the CPU
        # cost ~365 s even when the CPU owned 16 of 64 layers.
        split_cpu_head = self.head_split is not None
        cpu_head_kw = {"head_rows": self.head_split} if split_cpu_head else {}
        self.cpu = CPUEngine(pack, ctx=ctx, log=log, layers=self.cpu_range,
                             embed=0 in self.cpu_range,
                             head=(self.NL - 1 in self.cpu_range) or split_cpu_head,
                             **cpu_head_kw)
        if self.gpu_kind == "plan":
            # the plan engine loads only the GPU-owned tensors and allocates q8_0 K/V for the owned
            # attention layers only: an offloaded layer frees its weights and its K/V, not just its time
            Plan = plan_engine_class()
            self.gpu = Plan(pack, ctx=ctx, log=log, layers=self.gpu_range,
                            embed=0 in self.gpu_range, head=self._gpu_head)
        else:
            if self.head_split is None:
                gpu_head_kw = {}
            else:
                gpu_head_kw = {"head_rows": (self.head_split[1], VOCAB)}
            self.gpu = GPUEngine(pack, ctx=ctx, log=log, layers=self.gpu_range,
                                 embed=0 in self.gpu_range, head=self._gpu_head or split_cpu_head,
                                 kv="q8_0", **gpu_head_kw)
        self.ctx = min(int(self.cpu.ctx), int(self.gpu.ctx))
        self.D = int(self.cpu.D)
        if int(self.gpu.D) != self.D:
            raise SystemExit("kindi: the CPU and GPU engines disagree on the hidden width")
        self.vocab = self.cpu.vocab
        self.hsl = None                    # the fast head is not used by a tandem split
        self.shortlist = 0
        # The overlap design's step-0 decomposition probe (env-gated; off = today's _run
        # unchanged): per token, milliseconds split into CPU runs, GPU runs, boundary
        # transfers and the output head, so the CPU-dispatch term is measured, not guessed.
        self._probe = os.environ.get("KINDI_TANDEM_DEBUG_TIMING", "0") not in ("0", "", "off")
        self.timing = {"cpu_s": 0.0, "gpu_s": 0.0, "transfer_s": 0.0, "head_s": 0.0,
                       "cpu_layers": 0, "gpu_layers": 0, "transfers": 0, "tokens": 0}
        if self._gpu_head and self.head_split is None:
            # Sampler uses the same GPU-kernel path as the normal engine: the logits and aout live on the card.
            gpu_any = cast(Any, self.gpu)
            self.k = gpu_any.k
            self.aout = gpu_any.aout
        # the per-layer owner table, resolved once: `_run` must not re-derive the owner of every
        # layer on every token (it built a frozenset and did a set lookup per layer per token)
        cpu_set = frozenset(self.cpu_range)
        self._owners = tuple(self.cpu if il in cpu_set else self.gpu for il in range(self.NL))
        self._sync_logits()

        def _rng(rng):
            full = rng == tuple(range(rng[0], rng[-1] + 1))
            return "%d..%d" % (rng[0], rng[-1]) if full else ",".join(str(x) for x in rng)
        self.log("tandem %s: CPU layers %s, %s engine on layers %s, %d-token context, %s head"
                 % (self.mode, _rng(self.cpu_range), self.gpu_kind, _rng(self.gpu_range),
                    self.ctx, "split CPU/GPU" if self.head_split is not None
                    else ("GPU" if self._gpu_head else "CPU")))

    def _sync_logits(self):
        if self.head_split is not None:
            self.ylog = np.zeros(VOCAB, dtype=np.float32)
            self.ylog_n, self.ylog_map = VOCAB, None
            return
        owner = self.gpu if self._gpu_head else self.cpu
        self.ylog, self.ylog_n, self.ylog_map = owner.ylog, owner.ylog_n, owner.ylog_map

    def _merge_head_logits(self):
        """Join the two disjoint exact-head slices into the full host logit vector."""
        full = np.empty(VOCAB, dtype=np.float32)
        c, g = self.cpu, cast(Any, self.gpu)
        full[c.head_off:c.head_off + c.head_count] = np.asarray(c.ylog[:c.head_count], dtype=np.float32)
        gy = g.ylog[:g.head_count]
        if hasattr(gy, "get"):
            gy = gy.get()
        full[g.head_off:g.head_off + g.head_count] = np.asarray(gy, dtype=np.float32)
        self.ylog, self.ylog_n, self.ylog_map = full, VOCAB, None

    def cache_view(self):
        """A single cache-facing engine spanning both ownership domains."""
        return _TandemCacheView(self)

    def cache_fingerprint(self):
        """The split and the CPU arithmetic environment, for the saved-opening fingerprint."""
        return {"mode": self.mode, "cpu_layers": self.cpu_layers,
                "cpu_range": list(self.cpu_range), "gpu_range": list(self.gpu_range),
                "gpu_owner": self.gpu_kind, "gpu_kv": getattr(self.gpu, "kv", None) or "f16",
                "cpu_isa": getattr(self.cpu, "isa", None),
                "cpu_threads": getattr(self.cpu, "threads", None),
                "cpu_ctx": int(self.cpu.ctx), "gpu_ctx": int(self.gpu.ctx),
                "code": hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:12]}

    def _check_pos(self, pos):
        pos = int(pos)
        if not 0 <= pos < self.ctx:
            raise OverflowError("position %d is past the context (%d)" % (pos, self.ctx))
        return pos

    def _run(self, tok, pos, head):
        """Run one token through both backends; return the head token when head is true."""
        pos = self._check_pos(pos)
        owners = self._owners
        cur = owners[0]
        cur.begin(tok)
        t = self.timing
        for il in range(self.NL):
            want = owners[il]
            if want is not cur:
                if self._probe:
                    t0 = time.perf_counter()
                    want.set_hidden(cur.get_hidden())
                    t["transfer_s"] += time.perf_counter() - t0
                    t["transfers"] += 1
                else:
                    want.set_hidden(cur.get_hidden())
                cur = want
            if self._probe:
                t0 = time.perf_counter()
                cur.layer(il, pos)
                dt = time.perf_counter() - t0
                if cur is self.cpu:
                    t["cpu_s"] += dt
                    t["cpu_layers"] += 1
                else:
                    t["gpu_s"] += dt
                    t["gpu_layers"] += 1
            else:
                cur.layer(il, pos)
        if not head:
            if cur is self.gpu:
                self.gpu.flush()
            if self._probe:
                t["tokens"] += 1
            return None
        t0 = time.perf_counter() if self._probe else None
        if self.head_split is not None:
            hidden = cur.get_hidden()
            if cur is not self.cpu:
                self.cpu.set_hidden(hidden)
            if cur is not self.gpu:
                self.gpu.set_hidden(hidden)
            self.cpu.head()
            self.gpu.finish()
            self._merge_head_logits()
            out = int(np.argmax(self.ylog))
        else:
            out = self.gpu.finish() if self._gpu_head else self.cpu.head()
        if self._probe:
            t["head_s"] += time.perf_counter() - t0
            t["tokens"] += 1
        if self.head_split is None:
            self._sync_logits()
        return int(out)

    def timing_summary(self):
        """The probe's accumulated per-token split, as a JSON-ready dict (or None when off)."""
        if not self._probe:
            return None
        t = self.timing
        n = max(1, t["tokens"])
        # the layer counts go out as counted below; the sum is not a normaliser here
        return {
            "tokens": t["tokens"],
            "cpu_ms_per_token": round(1000 * t["cpu_s"] / n, 3),
            "gpu_ms_per_token": round(1000 * t["gpu_s"] / n, 3),
            "transfer_ms_per_token": round(1000 * t["transfer_s"] / n, 3),
            "head_ms_per_token": round(1000 * t["head_s"] / n, 3),
            "cpu_ms_per_layer": round(1000 * t["cpu_s"] / max(1, t["cpu_layers"]), 3),
            "gpu_ms_per_layer": round(1000 * t["gpu_s"] / max(1, t["gpu_layers"]), 3),
            "transfers_per_token": t["transfers"] / n,
            "cpu_layers": t["cpu_layers"], "gpu_layers": t["gpu_layers"],
            "total_ms_per_token": round(1000 * (t["cpu_s"] + t["gpu_s"] + t["transfer_s"]
                                                + t["head_s"]) / n, 3),
        }

    def reset(self):
        self.cpu.reset()
        self.gpu.reset()

    def feed(self, tok, pos):
        """Process one prompt token without evaluating the output head."""
        self._run(tok, pos, False)

    def step(self, tok, pos):
        """Process one token and return the greedy next token; the logits stay on the head's backend."""
        return self._run(tok, pos, True)

    def generate(self, ids, n):
        self.reset()
        ids = list(ids)
        for pos, tok in enumerate(ids[:-1]):
            self.feed(tok, pos)
        pos = len(ids) - 1
        out = [self.step(ids[-1], pos)]
        pos += 1
        while len(out) < n:
            out.append(self.step(out[-1], pos))
            pos += 1
        return out


class TandemRunner(Runner):
    """The server's cache-aware runner for a tandem engine.

    ``Runner`` sees a virtual engine whose ``M``/``conv`` and ``Kc``/``Vc`` lists are the union of
    both owners' arrays.  Its checkpoints, parked conversations and saved openings therefore hold
    the complete split state, and prefix reuse works for both placements.
    """

    def __init__(self, eng, cfg, pack_id="tandem", log=print, progress=None):
        self.tandem = eng
        super().__init__(eng.cache_view(), cfg, pack_id, log, progress)
