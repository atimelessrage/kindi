"""Kindi engine for Ternary-Bonsai-2 Qwen3.5 hybrid models with ternary weights.

Per token: embedding row -> hybrid GDN/attention blocks with SwiGLU FFNs -> output norm -> tied head.
Every matrix product is a ternary GEMV (k_g4, lookup tables, see docs/HOW-IT-WORKS.md); the activations entering it
are Hadamard-folded (the transform Prism ML folded into the weights), fused into the preceding norm.
Arithmetic follows llama.cpp's reference for this model (fp64 norm sums, fp16 K/V cache), so greedy output matches
it token for token (kindi verify). The K/V cache can also be q8_0 (KINDI_KV=q8_0, or kv="q8_0", which the
tandem's plain GPU owner uses): the same kernels and arithmetic as the plan engine's q8_0 cache (k_store_q8,
k_q8row, k_attn_sq8t, k_attn_vq8w), half the memory, and a different - lossy - cache than the fp16 reference,"""
import os
import time
from typing import Any

import numpy as np

try:
    import cupy as cp
    _CP_ERR = None
except ImportError as _e:             # a CPU-only host (KINDI_DEVICE=cpu), or no GPU in the container
    cp, _CP_ERR = None, _e


def _cupy_arch_fix():
    """CuPy 9.6 picks the NVRTC target with min() on strings: min("120", "75") is "120", which NVRTC 10.2 rejects
    (NVRTC_ERROR_INVALID_OPTION for every kernel on Blackwell, sm_120). The same choice, compared as numbers."""
    try:
        from cupy.cuda import compiler, device
        if cp.cuda.runtime.is_hip or getattr(compiler, "_kindi_arch_fix", False):
            return
        mx = compiler._get_max_compute_capability()
    except Exception:  # noqa: BLE001 - best-effort NVRTC arch fix; the default stays if it fails
        return

    def _get_arch():
        a = device.Device().compute_capability
        if a in compiler._tegra_archs:
            return a
        return a if int(a) <= int(mx) else mx

    compiler._get_arch = _get_arch
    compiler._kindi_arch_fix = True


if cp is not None:
    _cupy_arch_fix()

from . import layout
from .jsonio import load_json
from .trit5 import require_four


def _kernel(kernels, name):
    """One kernel of the namespace the .cu file registers at load time.

    The names only exist after a build, so a static checker cannot see them; the calls that 0.8.0
    adds (k_gdn_pro, k_gdn_epi, k_att_pro) go through here and the rest stay plain attribute reads.
    """
    return getattr(kernels, name)


VOCAB = 248320
DEFAULT_DIMS = layout.DEFAULT_DIMS          # the legacy 2B fallback, shared with the CPU/plan engines
EOS = (248044, 248046)
FIRST_SPECIAL = 248044                 # Qwen3.5 vocabulary: ids 248044.. are the special / control tokens
CU = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kindi.cu")
KERNELS = ("k_g4", "k_g4l", "k_fold_fwht", "k_rmsfold", "k_smfold", "k_l2w", "k_rmsw", "k_gdn_gates",
           "k_gdn_conv", "k_gdn_delta", "k_rope", "k_deq_emb3", "k_attn_s4w", "k_softmax_rows", "k_attn_v4p",
           "k_attn_comb", "k_argmax", "k_sumparts", "k_padd", "k_fwht_hi", "k_expand", "k_mask_neg", "k_band", "k_topk",
           "k_attn_sg", "k_attn_vg", "k_xchg",
           "k_xchg2", "k_attn_vgn", "k_attn_combn", "k_store_h", "k_cpq", "k_xchg3",
           "k_xrms", "k_gdn_pre", "k_gdn_deltan", "k_rmsw_s", "k_rope2", "k_store_q8", "k_store_fp8",
           "k_attn_sf8t", "k_attn_vf8w", "k_q8row",
           "k_attn_sq8", "k_attn_vq8", "k_store_k8v4",
           "k_attn_sq8f", "k_attn_vq8f", "k_deq_emb4",
           "k_attn_sq8t", "k_attn_vq8u", "k_attn_vq8g", "k_xrmsN", "k_attn_vq8w", "k_attn_vq4w", "k_g5r4", "k_g5r8", "k_attn_sq8d", "k_g5r1", "k_g5r2", "k_g5n4",
           "k_g5r1s", "k_g5r2s", "k_g5r4s", "k_g5r8s",
           "k_g5a1", "k_g5a2", "k_g5a4", "k_g5a8",
           "k_g5a1s", "k_g5a2s", "k_g5a4s", "k_g5a8s", "k_lora", "k_lora2", "k_gdn_pro", "k_gdn_epi", "k_att_pro")



def _kv_mode(kv=None):
    """The plain engine's K/V cache format: fp16 by default, q8_0 on request. See Engine.__init__.

    Raises SystemExit like the constructor's other startup-config refusals: a bad value exits with the named
    message before a model is loaded, not mid-request.
    """
    if kv is not None:
        if kv not in ("f16", "q8_0"):
            raise SystemExit("kindi: kv must be f16 or q8_0 (got %r)" % (kv,))
        return kv
    env = os.environ.get("KINDI_KV", "").strip().lower()
    if env in ("q8", "q8_0"):
        return "q8_0"
    if env in ("k8v4", "k8_v4"):
        raise SystemExit("kindi: KINDI_KV=k8v4 is not supported by the plain engine; use the plan "
                         "engine (KINDI_TP=1) or KINDI_KV=q8_0")
    if env not in ("", "f16", "fp16"):
        raise SystemExit("kindi: KINDI_KV must be f16 or q8_0 for the plain engine (got %r)" % env)
    return "f16"


def _split_groups(raw):
    """Parse KINDI_SPLIT_GROUPS: an integer threshold, not an allocation size or divisor.

    <= 0 deliberately disables the column-split heuristic; a large value only widens it. A
    non-integer is a named startup refusal instead of the bare int() traceback this used to get.
    """
    try:
        return int(raw)
    except (TypeError, ValueError):
        raise SystemExit("kindi: KINDI_SPLIT_GROUPS must be an integer (got %r)" % (raw,)) from None


def _no_thp():
    """ROCm: no khugepaged collapses in this process (they evict the GPU queues mid-kernel; see AMD-NOTES.md)"""
    if cp is None or not getattr(cp.cuda.runtime, "is_hip", False) or os.environ.get("KINDI_THP", "0") == "1":
        return
    try:
        import ctypes
        ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0)       # PR_SET_THP_DISABLE, inherited by children
    except (OSError, AttributeError):
        pass


_no_thp()

def _upload(a):
    """host array -> card with a plain synchronous copy: cp.asarray stages it in a pinned host buffer of the same size,
    and a GB-sized cudaHostAlloc fails (cudaErrorInvalidValue) on a host that is short of free RAM"""
    g = cp.empty(a.shape, dtype=a.dtype)
    g.set(np.ascontiguousarray(a), stream=cp.cuda.Stream.null)
    return g


class Kernels(object):
    k_sumparts: Any                    # set from KERNELS in __init__; named here for the type checkers (tp.py's calibration)
    k_lora: Any                        # the LoRA adapter kernels (kindi.kindi.cu)
    k_lora2: Any
    def __init__(self, log=print):
        src = open(CU, encoding="utf-8").read()
        # the decode GEMV without a per-launch table build (1.0 R1, g4v.cu): sm_80 and later, KINDI_G4V=0: k_g4
        major = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["major"]
        g4v = major >= 8 and not cp.cuda.runtime.is_hip and os.environ.get("KINDI_G4V", "1") != "0"
        if g4v:
            src += "\n" + open(os.path.join(os.path.dirname(CU), "g4v.cu"), encoding="utf-8").read()
        # KINDI_G4Q (auto, 1, 2, 0): the decode GEMV on int8 dot products (g4q.cu, k_g4q: a table lookup per packed
        # byte and one dp4a per four weights; the input quantized to int8 per 32 columns), sm_61+. auto: the Bonsai
        # 4B and 9B (widths 2560 and 4096: Engine.gemv), where the gates passed; 1: every model; 2: k_g4t (k_g4v's
        # arithmetic with a digit table: the same bits, measured no faster); 0: off
        minor = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["minor"]
        g4mode = os.environ.get("KINDI_G4Q", "auto")
        g4q = major * 10 + minor >= 61 and not cp.cuda.runtime.is_hip and g4mode in ("auto", "1", "2")
        base = src
        if g4q:
            src += "\n#define G4Q_AB %d\n" % int(os.environ.get("KINDI_G4Q_AB", "32"))
            src += open(os.path.join(os.path.dirname(CU), "g4q.cu"), encoding="utf-8").read()
        try:
            mod = cp.RawModule(code=src)
            fns = {k: mod.get_function(k) for k in KERNELS}
            if g4q:
                mod.get_function("k_g4q" if g4mode in ("auto", "1") else "k_g4t")
        except Exception as e:  # noqa: BLE001
            # k_g4q's PTX does not load everywhere (GTX 1080, driver 470, NVRTC 10.2: CUDA_ERROR_INVALID_PTX at module
            # load): then the module without g4q.cu, the decode GEMV of 0.9
            if not g4q:
                raise
            log("KINDI_G4Q: the int8 decode kernels do not load on this card and driver (%s: %s); using the previous "
                "decode kernels" % (type(e).__name__, str(e).splitlines()[0][:120] if str(e) else ""))
            g4q, src = False, base
            mod = cp.RawModule(code=src)
            fns = {k: mod.get_function(k) for k in KERNELS}
        for k, f in fns.items():
            setattr(self, k, f)
        self.k_g4v = mod.get_function("k_g4v") if g4v else None
        self.g4mode = g4mode
        self.k_g4q = mod.get_function("k_g4q") if g4q and g4mode in ("auto", "1") else None
        self.k_g4t = mod.get_function("k_g4t") if g4q and g4mode == "2" else None



def file_to_card(path, dtype, chunk=1 << 28):
    """a binary file -> device array, read 256 MB at a time; each chunk's page cache is dropped after the copy"""
    dt = np.dtype(dtype)
    n = os.path.getsize(path) // dt.itemsize
    out = cp.empty(n, dtype=dt)
    step = max(1, chunk // dt.itemsize)
    with open(path, "rb") as f:
        o = 0
        while o < n:
            a = np.fromfile(f, dtype=dt, count=min(step, n - o))
            out[o:o + a.size].set(a)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), o * dt.itemsize, a.size * dt.itemsize, os.POSIX_FADV_DONTNEED)
            o += a.size
            del a
    return out

class Engine(object):
    """One sequence at a time. step(tok, pos) -> next token (greedy) with the logits left in self.ylog;
    feed(tok, pos) processes a prompt token without the output head."""

    lora: dict                         # adapted GEMV calls -> (rows, A, B) (kindi.lora)
    lora_by_name: dict
    lora_args: dict
    lora_hash: Any
    lora_kern: int
    lora_grid: int
    lora_tp: Any
    lora_bar: Any

    def __init__(self, pack, ctx=4096, clusters=None, log=print, layers=None, embed=True, head=True, kv=None,
                 head_rows=None, lora=None):
        if cp is None:
            raise SystemExit("kindi: the GPU engine needs CuPy; KINDI_DEVICE=cpu uses the CPU engine")
        t0 = time.time()
        self.log = log
        self.ctx = int(ctx)
        man = load_json(os.path.join(pack, "kindi_pack.json"))
        if man.get("pack_format") != 1:
            raise SystemExit("kindi: pack format %r is not supported - re-run kindi convert" % man.get("pack_format"))
        require_four(man, "the CUDA/ROCm engine")
        self.idx = load_json(os.path.join(pack, "index.json"))
        self.bi = load_json(os.path.join(pack, "bcodes_index.json"))["tensors"]
        self.dims = layout.resolve_dims(man, self.bi)
        self.HB = int(man.get("hadamard_block", 512))          # Hadamard block of the folded inputs (2B/4B 512, 9B 4096)
        self.head_name = man.get("head", "token_embd.weight")   # the tied embedding, or a separate output.weight
        self.D, self.NL, self.NFF = self.dims["width"], self.dims["layers"], self.dims["ffn"]
        self.NH, self.NHKV, self.HD = self.dims["heads"], self.dims["kv_heads"], self.dims["head_dim"]
        self.NK, self.HK = self.dims["groups"], self.dims["state_size"]
        self.NV = self.dims["gdn_inner"] // self.HK
        # the fused GDN and attention setup kernels (0.8): on by default (the same tokens and final logits as the separate
        # kernels; write +4-30% on the GTX 1080, K1200 and RTX 3080, +1-2% on the 780M); KINDI_DENSE_FUSE=0 runs the
        # separate kernels. The 27B runs on the plan engine (kindi.tp), which has no fused path.
        fuse = os.environ.get("KINDI_DENSE_FUSE", "1") != "0"
        self.fuse_gdn = fuse and self.HK == 128 and self.NV % 4 == 0 and self.HB >= 512
        self.fuse_attn = fuse and self.HD == 256 and self.dims["rope_dim"] == 64
        self.CONV_CH = 2 * self.NK * self.HK + self.NV * self.HK
        self.NATT = self.NL // self.dims["full_attention_interval"]
        # the K/V cache format: fp16 by default (the 2B/4B/9B references are fp16, so a q8 cache would not
        # reproduce them); KINDI_KV=q8_0 opts in, and the tandem's plain GPU owner passes kv="q8_0" so a
        # split frees the offloaded layers' K/V as well as their weights. k8v4 is not served here.
        kv = _kv_mode(kv)
        if kv == "q8_0" and self.HD != 256:
            raise SystemExit("kindi: the q8_0 K/V cache needs a head size of 256 (this pack has %d)" % self.HD)
        self.kv = kv
        if self.NV % self.NK:
            raise SystemExit("kindi: unsupported grouped head dimensions")
        self.G = self._gqa_groups(self.NH, self.NHKV, self.HD)
        # A tandem split loads only the layers it runs on this backend: the other layers' tensors never reach
        # the card, so the GPU side needs less VRAM. The full-path arrays (M, conv, Kc, Vc) stay indexed by the
        # original layer number and have None entries for the layers another backend owns.
        if layers is None:
            self.layers = tuple(range(self.NL))
            self._full_layers = True
        else:
            raw = tuple(int(x) for x in layers)
            if not raw or len(set(raw)) != len(raw) or raw != tuple(sorted(raw)):
                raise SystemExit("kindi: a layer range must be a non-empty, sorted list of distinct layer numbers")
            if raw[0] < 0 or raw[-1] >= self.NL:
                raise SystemExit("kindi: layer range %r is outside 0..%d" % (raw, self.NL - 1))
            self.layers = raw
            self._full_layers = raw == tuple(range(self.NL))
        if not self._full_layers and clusters is not None:
            raise SystemExit("kindi: a partial layer range cannot use the fast head")
        self._layer_set = frozenset(self.layers)
        self.need_embed, self.need_head = bool(embed), bool(head)
        self.head_rows = None if head_rows is None else (int(head_rows[0]), int(head_rows[1]))
        self._partial_head = self.head_rows is not None
        self.head_off, self.head_count = 0, VOCAB
        if self.head_rows is not None:
            r0, r1 = self.head_rows
            if not 0 <= r0 < r1 <= VOCAB:
                raise SystemExit("kindi: head rows must be a non-empty range inside 0..%d" % (VOCAB - 1))
            if r0 % 16 or r1 % 16:
                raise SystemExit("kindi: head row bounds must be multiples of 16")
            if clusters is not None:
                raise SystemExit("kindi: a partial head cannot use the fast-head cluster layout")
            if self.head_name == "token_embd.weight" and self.need_embed:
                raise SystemExit("kindi: a partial tied head cannot also be the embedding")
            self.head_off, self.head_count = r0, r1 - r0
        if self.need_embed and 0 not in self._layer_set:
            raise SystemExit("kindi: embedding needs layer 0 in the layer range")
        if self.need_head and not self._partial_head and self.NL - 1 not in self._layer_set:
            raise SystemExit("kindi: the output head needs the last layer in the layer range")
        self._kvi = {}
        kvi = 0
        for il in range(self.NL):
            if (il + 1) % self.dims["full_attention_interval"] == 0:
                self._kvi[il] = kvi
                kvi += 1
        self.inv_freq = np.float64(self.dims["rope_base"]) ** (-2.0 * np.arange(self.dims["rope_dim"] // 2) / self.dims["rope_dim"])
        self.k = Kernels(log=log)
        self._f32 = {}
        self.split_groups = _split_groups(os.environ.get("KINDI_SPLIT_GROUPS", "128"))   # column-split a single GEMV below this many 16-row groups per SM
        # one GEMV block per multiprocessor (K420: 1 SMX, K1200: 4 SMMs); a 16-row group stays in one warp, so the
        # sums and the output are the same for any count
        prop = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        self.nsm = int(os.environ.get("KINDI_GEMV_BLOCKS") or prop["multiProcessorCount"])
        unit = {3: "SMX", 5: "SMM"}.get(prop["major"], "SM")       # Kepler SMX, Maxwell SMM, later generations SM
        log("GPU: %s, sm_%d%d, %d %s%s, %d MiB" % (prop["name"].decode(), prop["major"], prop["minor"],
                                                   prop["multiProcessorCount"], unit,
                                                   "" if prop["multiProcessorCount"] == 1 else "s",
                                                   prop["totalGlobalMem"] // 2 ** 20))
        self._all_bi = self.bi
        if layers is not None:
            self.bi = self._select_layers(self.bi, self.layers, self.need_embed,
                                          self.need_head and not self._partial_head, self.head_name)
        self.hsl = None
        self.hs_force = None
        if clusters is not None:
            # the special tokens (end of text, chat markers, <tool_call>, </think>, ...) go in one extra cluster that the
            # fast head always scores: in k-means clusters they can stay out of the shortlist for good (the 9B never
            # closed its thinking with the fast head)
            assign = np.array(clusters["assign"], dtype=np.int64)
            cent = np.asarray(clusters["centroids"], dtype=np.float32)
            self.hs_force = cent.shape[0]
            assign[FIRST_SPECIAL:] = self.hs_force
            clusters = {"assign": assign, "centroids": np.vstack([cent, np.zeros((1, cent.shape[1]), np.float32)])}
            bc = np.fromfile(os.path.join(pack, "bcodes.bin"), dtype=np.uint8)
            dp = np.fromfile(os.path.join(pack, "dpm.bin"), dtype=np.uint16)
            bc, dp, self.hsl = layout.reorder_head(self.bi, bc, dp, clusters, self.head_name)
            dims = layout.repack(self.bi, bc, dp)
            self.bc, self.dp = _upload(bc), _upload(dp)
            del bc, dp
        else:
            # tensor by tensor from memory maps of the pack, repacked on the host and copied to the card: the host
            # holds one tensor, not the weights (a 2 GiB container runs the 9B)
            bcm = np.memmap(os.path.join(pack, "bcodes.bin"), dtype=np.uint8, mode="r")
            dpm = np.memmap(os.path.join(pack, "dpm.bin"), dtype=np.uint16, mode="r")
            dims = {}
            if self._full_layers:
                self.bc, self.dp = cp.zeros(bcm.size, dtype=cp.uint8), cp.zeros(dpm.size, dtype=cp.uint16)
                for name, rec in self.bi.items():
                    ns, P = rec["ne0"] // 4, rec["ne0"] // 128
                    o, d = rec["bc_off"], rec["dpm_off"] // 2
                    b, q = np.array(bcm[o:o + ns * rec["rows"]]), np.array(dpm[d:d + P * rec["rows"]])
                    dims.update(layout.repack({name: dict(rec, bc_off=0, dpm_off=0)}, b, q))
                    self.bc[o:o + b.size].set(b)
                    self.dp[d:d + q.size].set(q)
            else:
                # Compact arrays: only the selected tensors are uploaded, and the local offsets below are
                # what self.w indexes. This is the VRAM saving of a tandem split, not a view of the full pack.
                total_b = sum((rec["ne0"] // 4) * rec["rows"] for rec in self.bi.values())
                total_d = sum((rec["ne0"] // 128) * rec["rows"] for rec in self.bi.values())
                self.bc, self.dp = cp.zeros(total_b, dtype=cp.uint8), cp.zeros(total_d, dtype=cp.uint16)
                local, ob, od = {}, 0, 0
                for name, rec in self.bi.items():
                    ns, P = rec["ne0"] // 4, rec["ne0"] // 128
                    o, d = rec["bc_off"], rec["dpm_off"] // 2
                    b, q = np.array(bcm[o:o + ns * rec["rows"]]), np.array(dpm[d:d + P * rec["rows"]])
                    dims.update(layout.repack({name: dict(rec, bc_off=0, dpm_off=0)}, b, q))
                    self.bc[ob:ob + b.size].set(b)
                    self.dp[od:od + q.size].set(q)
                    local[name] = dict(rec, bc_off=ob, dpm_off=od * 2)
                    ob += b.size
                    od += q.size
                self.bi = local
            del bcm, dpm
        self.w = {n: (self.bc[self.bi[n]["bc_off"]:], self.dp[self.bi[n]["dpm_off"] // 2:], np.int32(R), np.int32(C))
                  for n, (R, C) in dims.items()}
        if self._partial_head:
            self._load_partial_head(pack)
        try:
            self.fl = file_to_card(os.path.join(pack, "f32.bin"), cp.float32)
            # Hadamard sign vectors, one per folded input width: D (norm outputs), NV*HK (GDN output), NH*HD (attention
            # output; 2048 = D on the 2B, 4096 != D on the 4B) and NFF (FFN down)
            sg = lambda w: cp.asarray(np.fromfile(os.path.join(pack, "signs_%d.f32" % w), dtype=np.float32))  # noqa: E731
            self.sD, self.sV, self.sA, self.sF = sg(self.D), sg(self.NV * self.HK), sg(self.NH * self.HD), sg(self.NFF)
            self.lora_hash, self.lora, self.lora_by_name, self.lora_args = None, {}, {}, {}
            if lora is not None and lora[0]:
                self.load_lora(*lora)
        except BaseException:
            # an init failure between the first upload and the free below must not leave the weight-staging
            # blocks in CuPy's pinned pool (the 9B leaves ~4 GB there); the pool is reusable, the OS is not
            cp.get_default_pinned_memory_pool().free_all_blocks()
            raise
        # cp.asarray stages each upload through pinned host memory and CuPy keeps those blocks: give them back (the
        # 9B weights left ~4 GB of host RAM pinned)
        cp.get_default_pinned_memory_pool().free_all_blocks()
        self.vocab = load_json(os.path.join(pack, "vocab.json"))
        z = lambda n, t=cp.float32: cp.zeros(n, dtype=t)  # noqa: E731
        Rh = VOCAB if self.hsl is None else self.hsl["Rp"]
        work = max(self.D, self.NFF, self.NV * self.HK)
        self.y, self.xp, self.h, self.xn, self.zv = z(max(Rh, self.D)), z(work), z(self.D), z(self.D), z(self.NV * self.HK)
        self.h2 = z(self.D)
        self.part = z(self.nsm * max(self.D, self.NFF, self.NV * self.HK))   # column-split GEMV partial sums
        self.qkv, self.cs = z(self.CONV_CH), z(self.CONV_CH)
        self.qkbuf, self.qkvbuf = z(2 * self.NK * self.HK), z(self.NHKV * self.HD)
        self.kn, self.qn, self.qr, self.kro = z(self.NHKV * self.HD), z(self.NH * 2 * self.HD), z(self.NH * self.HD), z(self.NHKV * self.HD)
        self.fo, self.fo6 = z(self.NH * self.HD), z(self.NFF)
        self.outgdn, self.att, self.ffg, self.ffu = z(self.NV * self.HK), z(self.NH * self.HD), z(self.NFF), z(self.NFF)
        self.gb, self.gg, self.gout = z(self.NV), z(self.NV), z(self.NV * self.HK)
        if self.kv == "q8_0":
            self.qq, self.qd = cp.zeros(self.NH * self.HD, dtype=cp.int8), z(self.NH * self.HD // 32)
        # fit the context into the memory that is left (a 9B on a 4 GB card, a 2B on a 1 GB card): bytes per position
        # = K/V cache (fp16) + attention scores + attention partials + RoPE tables
        from . import chunk1 as _chunk1
        if self._full_layers and self.kv != "q8_0":
            _chunk1.reserve(self)                  # the chunked prompt path's buffers, before the context fit
        elif self.kv == "q8_0":
            # the chunked prompt path (chunk1) writes an fp16 cache; with q8 the prompt is fed one token
            # per call through attn() (correct, at the decode rate), exactly as a tandem partial engine is
            self.chunk_ok, self.chunk, self.batch_max = False, {}, 1
        else:
            self.batch_max = 1                     # a tandem engine feeds one token per backend call
        # Only the attention layers this engine owns hold K/V here. A tandem's GPU owner loads a subset, so
        # charging it for every layer of the model reduced the context more than the memory actually allowed
        # (the 27B at 24,576 with 8 CPU layers was cut to 17,664 tokens that way).
        owned_attn = self.NATT if self._full_layers else sum(1 for il in self.layers if il in self._kvi)
        # q8_0: one int8 per value plus one fp16 scale per 32 values, for K and V (the plan engine's bytes)
        kv_per_pos = owned_attn * 2 * self.NHKV * (self.HD + self.HD // 32 * 2) if self.kv == "q8_0" \
            else owned_attn * 2 * self.NHKV * self.HD * 2
        per_pos = (kv_per_pos + self.NH * 4 + (self.NH * self.HD * 4) // 256
                   + self.dims["rope_dim"] * 4)
        free = cp.cuda.runtime.memGetInfo()[0] + cp.get_default_memory_pool().free_bytes()
        reserve = int(os.environ.get("KINDI_MEM_RESERVE_MB", "96"))
        budget = free - reserve * 2 ** 20
        fit = max(0, budget) // per_pos // 256 * 256
        if fit < self.ctx:
            if fit < 1024:
                raise SystemExit("kindi: not enough GPU memory for this model: %d MiB free after the weights"
                                 " and the %d MiB reserve" % (max(0, budget) // 2 ** 20, reserve))
            # the fit came out of `budget`, not out of `free`: the line names the reserve so the two
            # MiB numbers cannot be read as one available pool
            log("context reduced from %d to %d tokens: %d MiB available after a %d MiB reserve (%d MiB free)"
                % (self.ctx, fit, max(0, budget) // 2 ** 20, reserve, free // 2 ** 20))
            self.ctx = fit
        self.sbuf = z(self.NH * self.ctx)
        self.apart = z(((self.ctx + 255) // 256) * self.NH * self.HD)   # attention partials: NH x HD per 256-position chunk
        self.aout = cp.zeros(1, dtype=cp.int32)
        th = np.arange(self.ctx, dtype=np.float64)[:, None] * self.inv_freq[None, :]
        self.cos_t = cp.asarray(np.cos(th).astype(np.float32))
        self.sin_t = cp.asarray(np.sin(th).astype(np.float32))
        # recurrent (GDN) state for the 18 GDN layers; fp16 K/V cache for the 6 attention layers
        interval = self.dims["full_attention_interval"]
        self.M = [None] * self.NL
        self.conv = [None] * self.NL
        for il in self.layers:
            self.M[il] = cp.zeros((self.NV, self.HK, self.HK) if (il + 1) % interval else (1,), dtype=cp.float32)
            self.conv[il] = z(3 * self.CONV_CH)
        self.Kc = [None] * self.NATT
        self.Vc = [None] * self.NATT
        self.Kq = self.Kd = self.Vq = self.Vd = None
        if self.kv == "q8_0":
            from .tp import Dist
            self.Kq, self.Kd, self.Vq, self.Vd = [None] * self.NATT, [None] * self.NATT, [None] * self.NATT, [None] * self.NATT
            for il in self.layers:
                if il in self._kvi:
                    kvi = self._kvi[il]
                    self.Kq[kvi] = cp.zeros((self.ctx, self.NHKV, self.HD), dtype=cp.int8)
                    self.Kd[kvi] = cp.zeros((self.ctx, self.NHKV, self.HD // 32), dtype=cp.float16)
                    self.Vq[kvi] = cp.zeros((self.ctx, self.NHKV, self.HD), dtype=cp.int8)
                    self.Vd[kvi] = cp.zeros((self.ctx, self.NHKV, self.HD // 32), dtype=cp.float16)
                    # the cache copies K/V as one byte stream per layer (checkpoints, parked conversations):
                    # a Dist over the quantised row and its scales, as the plan engine exposes them
                    self.Kc[kvi] = Dist([(cp.cuda.Device().id, self.Kq[kvi]), (cp.cuda.Device().id, self.Kd[kvi])], rows=True)
                    self.Vc[kvi] = Dist([(cp.cuda.Device().id, self.Vq[kvi]), (cp.cuda.Device().id, self.Vd[kvi])], rows=True)
        else:
            for il in self.layers:
                if il in self._kvi:
                    self.Kc[self._kvi[il]] = cp.zeros((self.ctx, self.NHKV, self.HD), dtype=cp.float16)
                    self.Vc[self._kvi[il]] = cp.zeros((self.ctx, self.NHKV, self.HD), dtype=cp.float16)
        self.shortlist = 0                 # > 0: fast head over this many clusters
        self._down_split = None            # opt-in CPU/GPU row split of one FFN-down matrix
        if self.hsl is not None:
            m = self.hsl
            self.hs_cent = cp.asarray(m["cent"])
            self.hs_permtok, self.hs_permtok_h, self.hs_permpos = cp.asarray(m["permtok"]), m["permtok"], m["permpos"]
            self.hs_gstart, self.hs_gcount = cp.asarray(m["gstart"]), cp.asarray(m["gcount"])
            self.hs_glist = cp.zeros(m["Rp"] // 16, dtype=cp.int32)
            self.hs_yc = z(m["Rp"])
            self.hs_tokc = cp.zeros(m["Rp"], dtype=cp.int32)
        if self._partial_head:
            self.ylog, self.ylog_n = self.y, self.head_count
            self.ylog_map = cp.arange(self.head_off, self.head_off + self.head_count, dtype=cp.int32)
        else:
            self.ylog, self.ylog_n, self.ylog_map = self.y, VOCAB, None
        log("engine ready: ctx %d, head %s (%.1fs)" % (self.ctx, "reordered" if self.hsl else "plain", time.time() - t0))

    # ------------------------------------------------------------------------------------------- helpers
    def f32(self, name):
        v = self._f32.get(name)              # cached: a fresh view per call costs Python time on every launch
        if v is None:
            rec = self.idx["tensors"][name]
            off = rec["f32_off"] // 4
            v = self._f32[name] = self.fl[off:off + rec["rows"] * rec["ne0"]]
        return v

    def load_lora(self, key, tensors):
        """A LoRA adapter (kindi.lora.resolve): per GEMV call of adapted tensors, their folded A' rows and their B'
        rows concatenated (ranks padded to a common multiple of 8), for one k_lora launch after the GEMV. The chunked
        prompt path (kindi.chunk1) reads the same arrays per tensor (lora_by_name)."""
        if self.lora:
            # the merge below writes into the fp32 copy on the card, so a second load would merge twice;
            # there is no unload path, and the one caller loads once at init
            raise SystemExit("kindi: a LoRA adapter is already loaded; restart the engine to load another")
        calls = []
        for il in range(self.NL):
            p = "blk.%d." % il
            if (il + 1) % self.dims["full_attention_interval"] == 0:
                calls += [(p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"), (p + "attn_output.weight",)]
            else:
                calls += [(p + "attn_qkv.weight", p + "attn_gate.weight"), (p + "ssm_out.weight",)]
            calls += [(p + "ffn_gate.weight", p + "ffn_up.weight"), (p + "ffn_down.weight",)]
        tensors = dict(tensors)
        merged = [n for n, v in tensors.items() if isinstance(v[0], str) and v[0] == "merge"]
        for n in merged:                          # ssm_alpha / ssm_beta: W += s B A in the fp32 copy on the card
            f = self.f32(n)
            f += _upload(tensors.pop(n)[1].reshape(-1))
        left = set(tensors)
        self.lora, nbytes = {}, 0
        for names in calls:
            have = [i for i, n in enumerate(names) if n in tensors]
            if not have:
                continue
            left -= {names[i] for i in have}
            C = int(self.w[names[have[0]]][3])
            rc = -(-max(tensors[names[i]][0].shape[0] for i in have) // 8) * 8
            if rc * len(have) > 256:
                raise SystemExit("kindi: adapter on %s does not fit one k_lora launch (rank x tensors <= 256)"
                                 % names[have[0]])
            A = np.zeros((len(have) * rc, C), dtype=np.float16)
            Bs, Rs = [], []
            for k, i in enumerate(have):
                a, b = tensors[names[i]]
                A[k * rc:k * rc + a.shape[0]] = a
                bp = np.zeros((b.shape[0], rc), dtype=np.float16)
                bp[:, :b.shape[1]] = b
                Bs.append(bp)
                Rs.append(b.shape[0])
            B = np.concatenate(Bs)
            B = np.concatenate([B, np.zeros((-len(B) % 32, rc), dtype=np.float16)])    # 32-row tiles (k_lora)
            B = np.reshape(B, (-1, 32, rc // 8, 8)).transpose(0, 2, 1, 3)
            Ad, Bd = _upload(A), _upload(np.ascontiguousarray(B))
            nbytes += Ad.nbytes + Bd.nbytes
            lo = (have, Ad, np.int32(len(have) * rc), np.int32(rc), Bd, Rs)
            self.lora[tuple(names)] = lo
            r0 = 0
            for k, i in enumerate(have):
                self.lora_by_name[names[i]] = (lo, k, r0)
                r0 += Rs[k]
        if left:
            raise SystemExit("kindi: the adapter has tensors Kindi does not adapt: %s" % ", ".join(sorted(left)[:4]))
        self.lora_hash = key
        # k_lora2: the down products split over the grid, 2 blocks of 512 threads per multiprocessor (all resident:
        # its grid barrier needs that); k_lora: every block repeats them. One multiprocessor (K420) has nothing to
        # split: k_lora (4B r16 write 9.06 vs 8.67 tok/s); more (K1200: 35.9 vs 33.2): k_lora2. KINDI_LORA_KERNEL=1|2
        nmp = self.nsm
        self.lora_kern = int(os.environ.get("KINDI_LORA_KERNEL", "1" if nmp == 1 else "2"))
        self.lora_grid = min(int(os.environ.get("KINDI_LORA_BLOCKS", "0")) or 2 * nmp, 2 * nmp)
        self.lora_tp = _upload(np.zeros(256 * 64, dtype=np.float32))
        self.lora_bar = _upload(np.zeros(1, dtype=np.uint64))
        self.log("LoRA adapter %s: %d tensors in %d launches per token, %.1f MiB%s" % (
            key, len(tensors), len(self.lora), nbytes / 2 ** 20,
            ", %d merged into fp32 weights" % len(merged) if merged else ""))

    def lora_add(self, lo, x, outs):
        """k_lora for one adapted GEMV call. The argument tuple is kept per call site (the same input and output
        buffers every token), so the per-token Python cost is one dict lookup and the launch."""
        key = (id(lo), id(x)) + tuple(id(o) for o in outs)
        args = self.lora_args.get(key)
        if args is None:
            have, A, NR, rc, B, Rs = lo
            ys = [outs[i] for i in have] + [outs[have[0]]] * (3 - len(have))
            Rs = [np.int32(R) for R in Rs] + [np.int32(0)] * (3 - len(have))
            args = (x, np.int32(A.shape[1]), A, NR, rc, B, ys[0], Rs[0], ys[1], Rs[1], ys[2], Rs[2])
            if self.lora_kern == 2:
                nw = self.lora_grid * 16
                args += (self.lora_tp, self.lora_bar, np.int32(max(1, min(64, nw // int(NR)))))
            self.lora_args[key] = args
        if self.lora_kern == 2:
            self.k.k_lora2((self.lora_grid,), (512,), args)
        else:
            self.k.k_lora((self.nsm,), (1024,), args)

    def lora_rows(self, name):
        """(A' [r][C] fp32, B' [R][r] fp32) of one adapted tensor, or None (the chunked prompt path; made per call:
        a few hundred KB)"""
        e = self.lora_by_name.get(name)
        if e is None:
            return None
        (have, A, NR, rc, B, Rs), k, r0 = e
        rc = int(rc)
        Bu = B.transpose(0, 2, 1, 3).reshape(-1, rc)[r0:r0 + Rs[k]]
        return A[k * rc:(k + 1) * rc].astype(np.float32), Bu.astype(np.float32)

    def gemv(self, names, x, outs, parts_ok=False):
        """Up to three ternary tensors with the same input in one launch (+ their adapter, if any)."""
        lo = self.lora.get(tuple(names)) if self.lora else None
        a = [self.w[n] for n in names]
        args = []
        for i in range(3):
            if i < len(a):
                args += [a[i][0], a[i][1], outs[i], a[i][2]]
            else:
                args += [a[0][0], a[0][1], outs[0], np.int32(0)]
        R0, C = int(a[0][2]), int(a[0][3])
        if self.k.k_g4t is not None and C % 512 == 0 and all(int(t[2]) % 4 == 0 and int(t[2]) <= 65536 for t in a):
            rmax = max(int(t[2]) for t in a)
            self.k.k_g4t(((rmax // 4 + 7) // 8, len(a)), (256,), tuple(args) + (x, a[0][3]))
            if lo is not None:
                self.lora_add(lo, x, outs)
            return 1
        if self.k.k_g4q is not None and (self.k.g4mode == "1" or self.D in (2560, 4096)) and C % 512 == 0 and all(int(t[2]) % 4 == 0 and int(t[2]) <= 65536 for t in a):
            rmax = max(int(t[2]) for t in a)
            # warps per row quad: the fewest that give every SM at least 4 blocks (small matrices), at most one per
            # 512-column phase (KINDI_G4Q_NS fixes it)
            ns = int(os.environ.get("KINDI_G4Q_NS", "1"))    # (0: the auto split; it measured no faster on a 3080)
            if not ns:
                ns, quads = 1, rmax // 4
                while ns < 8 and ns * 2 <= C // 512 and (quads * ns + 7) // 8 * len(a) < 4 * self.nsm:
                    ns *= 2
            per = 8 // ns
            self.k.k_g4q(((rmax // 4 + per - 1) // per, len(a)), (256,), tuple(args) + (x, a[0][3], np.int32(ns)))
            if lo is not None:
                self.lora_add(lo, x, outs)
            return 1
        if self.k.k_g4v is not None and C % 512 == 0 and all(int(t[2]) % 4 == 0 and int(t[2]) <= 65536 for t in a):
            # (not the output head: there k_g4's persistent blocks read at 611 GB/s on a 3080, k_g4v at 270)
            rmax = max(int(t[2]) for t in a)
            self.k.k_g4v(((rmax // 4 + 7) // 8, len(a)), (256,), tuple(args) + (x, a[0][3]))
            if lo is not None:
                self.lora_add(lo, x, outs)
            return 1
        if len(a) == 1 and self.nsm > 1 and (R0 >> 4) < self.split_groups * self.nsm and (C >> 9) >= self.nsm:
            # few row groups for many columns (the 4B's 2560-row outputs): each block takes 1/nsm of the columns of
            # every row, so a phase has 4x the work for the same table build and barriers; then add the parts
            args[2] = self.part
            self.k.k_g4((1, self.nsm), (1024,), tuple(args) + (x, a[0][3]))
            if parts_ok and lo is None:           # the next rmsfold adds the parts (a block output in self.part)
                return self.nsm
            self.k.k_sumparts(((R0 + 255) // 256,), (256,), (self.part, outs[0], np.int32(R0), np.int32(self.nsm)))
            if lo is not None:
                self.lora_add(lo, x, outs)
            return 1
        self.k.k_g4((self.nsm,), (1024,), tuple(args) + (x, a[0][3]))
        if lo is not None:
            self.lora_add(lo, x, outs)
        return 1

    def fold_args(self, width):
        """Hadamard blocks above 512: the fold kernels do 512-point chunks on all SMs (HB = -512, unscaled) and
        k_fwht_hi finishes the block. Returns (grid, HB argument)."""
        if self.HB > 512:
            return (width // 512,), np.int32(-512)
        return (width // self.HB,), np.int32(self.HB)

    def fold_hi(self, buf, width):
        if self.HB > 512:
            self.k.k_fwht_hi(((width // 512 // (self.HB // 512) * 512 + 255) // 256,), (256,),
                             (buf, np.int32(self.HB), np.int32(width)))

    def rmsfold(self, x, wname):
        """RMS norm + Hadamard fold of the residual stream (self.h; x is ignored). If a block left its output in
        self.y, the kernel adds it first (that block's residual add, fused here) and writes the sum to the second
        buffer, which then becomes self.h."""
        grid, hb = self.fold_args(self.D)
        self.k.k_rmsfold(grid, (512,), (self.h, self.part if self.pending > 1 else self.y, self.h2,
                                        self.f32(wname), self.sD, self.xn,
                                        self.xp, np.int32(self.D), np.int32(self.pending), hb))
        self.fold_hi(self.xp, self.D)
        if self.pending:
            self.h, self.h2 = self.h2, self.h
        self.pending = 0
        return self.xn

    def rms_rows(self, x, wname, rows, n, out):
        self.k.k_rmsw(((rows + 7) // 8,), (256,), (x, self.f32(wname), out, np.int32(n), np.int32(rows)))
        return out

    @staticmethod
    def _gqa_groups(nh, nhkv, hd):
        """Query heads per K/V head. The fp16 decode kernels cover a whole group: 4:1 is the fast path of the
        2B/4B/9B, and the generic kernels cover G <= 8 at head size 256 (the 27B's 6:1 attention)."""
        if nhkv <= 0 or nh % nhkv:
            raise SystemExit("kindi: unsupported grouped head dimensions")
        g = nh // nhkv
        if not 1 <= g <= 8 or (g != 4 and hd != 256):
            raise SystemExit("kindi: unsupported grouped head dimensions")
        return g

    @staticmethod
    def _select_layers(bi, layers, embed, head, head_name):
        """The tensor records this backend needs, for a partial layer range."""
        prefixes = tuple("blk.%d." % il for il in layers)
        out = {name: rec for name, rec in bi.items() if name.startswith(prefixes)}
        if embed:
            out["token_embd.weight"] = bi["token_embd.weight"]
        if head:
            out[head_name] = bi[head_name]
        return out

    def _load_partial_head(self, pack):
        """Load only this engine's exact-head rows, from the same pack record the full head uses."""
        rec = self._all_bi[self.head_name]
        R, C = int(rec["rows"]), int(rec["ne0"])
        assert self.head_rows is not None
        r0, r1 = self.head_rows
        ns, P = C // 4, C // 128
        o, d = rec["bc_off"], rec["dpm_off"] // 2
        bcm = np.memmap(os.path.join(pack, "bcodes.bin"), dtype=np.uint8, mode="r")
        dpm = np.memmap(os.path.join(pack, "dpm.bin"), dtype=np.uint16, mode="r")
        b = np.ascontiguousarray(np.asarray(bcm[o:o + ns * R]).reshape(ns, R)[:, r0:r1]).reshape(-1)
        q = np.ascontiguousarray(np.asarray(dpm[d:d + P * R]).reshape(P, R)[:, r0:r1]).reshape(-1)
        layout.repack({self.head_name: dict(rec, rows=r1 - r0, bc_off=0, dpm_off=0)}, b, q)
        self._head_bc, self._head_dp = _upload(b), _upload(q)
        self.w[self.head_name] = (self._head_bc, self._head_dp, np.int32(r1 - r0), np.int32(C))

    def load_partial_tensor(self, pack, name, rows):
        """Replace one loaded tensor with an explicit row range, packed for the GEMV kernel."""
        rec = self._all_bi[name]
        R, C = int(rec["rows"]), int(rec["ne0"])
        r0, r1 = int(rows[0]), int(rows[1])
        if r0 < 0 or r1 > R or r0 >= r1 or r0 % 16 or r1 % 16:
            raise ValueError("kindi: row range %r is not a 16-row slice of %s" % (rows, name))
        ns, P = C // 4, C // 128
        o, d = rec["bc_off"], rec["dpm_off"] // 2
        bcm = np.memmap(os.path.join(pack, "bcodes.bin"), dtype=np.uint8, mode="r")
        dpm = np.memmap(os.path.join(pack, "dpm.bin"), dtype=np.uint16, mode="r")
        b = np.ascontiguousarray(np.asarray(bcm[o:o + ns * R]).reshape(ns, R)[:, r0:r1]).reshape(-1)
        q = np.ascontiguousarray(np.asarray(dpm[d:d + P * R]).reshape(P, R)[:, r0:r1]).reshape(-1)
        layout.repack({name: dict(rec, rows=r1 - r0, bc_off=0, dpm_off=0)}, b, q)
        bc, dp = _upload(b), _upload(q)
        self._partial_tensors = getattr(self, "_partial_tensors", {})
        self._partial_tensors[name] = (bc, dp)
        self.w[name] = (bc, dp, np.int32(r1 - r0), np.int32(C))
        return self.w[name]

    def set_down_split(self, cpu, rows):
        """Split one FFN-down matrix between this GPU engine (upper rows) and a CPU engine (lower rows).

        The range is checked here, while the engine is still being configured, not at the first
        token: a split with an empty side (start 0, or stop D) cannot be expressed as "GPU rows
        0..start, CPU rows start..stop", and `_ffn_down_split` would otherwise refuse it only after
        the weights were loaded.
        """
        try:
            r0, r1 = int(rows[0]), int(rows[1])
        except (IndexError, TypeError, ValueError):
            raise ValueError("kindi: an FFN-down row split is a (start, stop) pair, got %r"
                             % (rows,)) from None
        if not 0 < r0 < r1 < self.D:
            raise ValueError("kindi: an FFN-down row split needs 0 < start < stop < %d so both sides "
                             "keep rows, got %r" % (self.D, rows))
        if not callable(getattr(cpu, "gemv_rows", None)):
            raise TypeError("kindi: the CPU side of an FFN-down split needs gemv_rows (got %r)"
                            % (type(cpu).__name__,))
        self._down_split = (cpu, (r0, r1))

    def reset(self):
        state = self.M + self.conv
        if self.kv == "q8_0":
            state += self.Kq + self.Kd + self.Vq + self.Vd
        else:
            state += self.Kc + self.Vc
        for a in state:
            if a is not None:
                a.fill(0)

    def _require_full_layers(self, what):
        if not self._full_layers:
            raise RuntimeError("kindi: %s needs the full layer set; use begin/layer/finish" % what)

    def embed(self, tok):
        if not self.need_embed:
            raise RuntimeError("kindi: this engine does not own the embedding")
        a = self.w["token_embd.weight"]
        # the embedding rows are in cluster order only when the head is the tied embedding
        row = int(self.hs_permpos[tok]) if self.hsl is not None and self.head_name == "token_embd.weight" else int(tok)
        self.k.k_deq_emb3((1,), (1024,), (a[0], a[1], self.sD, self.h, np.int32(row), np.int32(self.D), np.int32(self.HB)))
        return self.h

    # ------------------------------------------------------------------------------------------- blocks
    def gdn(self, il, h):
        p = "blk.%d." % il
        xn = self.rmsfold(h, p + "attn_norm.weight")
        self.gemv([p + "attn_qkv.weight", p + "attn_gate.weight"], self.xp, [self.qkv, self.zv])
        if self.fuse_gdn:
            _kernel(self.k, "k_gdn_pro")((self.NK + self.NV,), (256,),
                             (self.qkv, self.conv[il], self.f32(p + "ssm_conv1d.weight"), self.cs, np.int32(self.CONV_CH),
                              self.qkbuf, np.int32(self.NK), xn, self.f32(p + "ssm_beta.weight"),
                              self.f32(p + "ssm_alpha.weight"), self.f32(p + "ssm_dt.bias"), self.f32(p + "ssm_a"),
                              self.gb, self.gg, np.int32(self.D)))
        else:
            self.k.k_gdn_gates((self.NV,), (256,), (xn, self.f32(p + "ssm_beta.weight"), self.f32(p + "ssm_alpha.weight"),
                                                 self.f32(p + "ssm_dt.bias"), self.f32(p + "ssm_a"), self.gb, self.gg,
                                                 np.int32(self.D)))
            self.k.k_gdn_conv(((self.CONV_CH + 255) // 256,), (256,),
                              (self.qkv, self.conv[il], self.f32(p + "ssm_conv1d.weight"), self.cs, np.int32(self.CONV_CH)))
            self.k.k_l2w((4,), (256,), (self.cs, self.qkbuf, np.int32(self.HK), np.int32(2 * self.NK)))
        self.k.k_gdn_delta((self.NV,), (self.HK,), (self.M[il], self.qkbuf[:self.NK * self.HK], self.qkbuf[self.NK * self.HK:], self.cs[2 * self.NK * self.HK:],
                                          self.gg, self.gb, self.gout, np.float32(1.0 / np.sqrt(self.HK)), np.int32(self.NK)))
        grid, hb = self.fold_args(self.NV * self.HK)
        if self.fuse_gdn:
            _kernel(self.k, "k_gdn_epi")(((self.NV * self.HK) // 512,), (512,),
                             (self.gout, self.f32(p + "ssm_norm.weight"), self.zv, self.sV, self.xp,
                              np.int32(self.NK), np.int32(self.NV // self.NK), hb))
        else:
            outn = self.rms_rows(self.gout, p + "ssm_norm.weight", self.NV, self.HK, self.outgdn)
            self.k.k_smfold(grid, (512,), (self.zv, outn, self.sV, self.xp, np.int32(self.HK), np.int32(self.NK), np.int32(self.NV // self.NK), hb))
        self.fold_hi(self.xp, self.NV * self.HK)
        npart = self.gemv([p + "ssm_out.weight"], self.xp, [self.y], parts_ok=True)
        self.pending = npart
        return h

    def attn(self, il, h, pos, kvi):
        p = "blk.%d." % il
        self.rmsfold(h, p + "attn_norm.weight")
        self.gemv([p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"], self.xp,
                  [self.qn, self.kro, self.qkvbuf])
        cs, sn = self.cos_t[pos], self.sin_t[pos]
        if self.fuse_attn:
            _kernel(self.k, "k_att_pro")((self.NH + self.NHKV,), (256,),
                             (self.qn, self.kro, self.qkvbuf, self.f32(p + "attn_q_norm.weight"),
                              self.f32(p + "attn_k_norm.weight"), cs, sn, self.qr, self.Kc[kvi][pos],
                              self.Vc[kvi][pos], np.int32(self.NH)))
        else:
            # 0.8.0's fused launch above does the two norms, the rope and the K/V store in one grid;
            # without it (KINDI_DENSE_FUSE=0, or a head shape it does not cover) the same work runs
            # through the fork's separate kernels, which is the path this branch has always had.
            Kn = self.rms_rows(self.kro, p + "attn_k_norm.weight", self.NHKV, self.HD, self.kn)
            qc = self.qn.reshape(self.NH, 2 * self.HD)[:, :self.HD].copy()
            q = self.rms_rows(qc, p + "attn_q_norm.weight", self.NH, self.HD, self.fo)
            self.k.k_rope((self.NH,), (256,), (q, cs, sn, self.qr, np.int32(self.HD)))
            self.k.k_rope((self.NHKV,), (256,), (Kn, cs, sn, self.kro, np.int32(self.HD)))
        n = pos + 1
        if self.kv == "q8_0":
            nblk = self.NHKV * self.HD // 32
            self.k.k_store_q8(((64 * nblk + 1023) // 1024,), (min(1024, 64 * nblk),),
                              (self.kro, self.qkvbuf, self.Kq[kvi][pos], self.Kd[kvi][pos],
                               self.Vq[kvi][pos], self.Vd[kvi][pos], np.int32(nblk)))
        else:
            self.Kc[kvi][pos] = self.kro.reshape(self.NHKV, self.HD)
            self.Vc[kvi][pos] = self.qkvbuf.reshape(self.NHKV, self.HD)
        self._attn_core(self.Kc[kvi][:n] if self.kv != "q8_0" else None,
                        self.Vc[kvi][:n] if self.kv != "q8_0" else None, n, (n + 255) // 256, kvi)
        grid, hb = self.fold_args(self.NH * self.HD)
        self.k.k_fold_fwht(grid, (512,), (self.att, self.sA, self.xp, hb))
        self.fold_hi(self.xp, self.NH * self.HD)
        npart = self.gemv([p + "attn_output.weight"], self.xp, [self.y], parts_ok=True)
        self.pending = npart
        return h

    def _attn_core(self, Kall, Vall, n, nch, kvi=None):
        """Scores, softmax, values and the gated output of one attention layer into self.att. The 4:1 models use the
        fast kernels; the generic GQA kernels run one warp per position (8 positions per block)."""
        if getattr(self, "kv", "f16") == "q8_0":
            # the plan engine's q8_0 decode attention (k_attn_sq8t + k_attn_vq8w + k_attn_combn), for every G
            self.k.k_q8row(((self.NH * self.HD + 1023) // 1024,), (1024,),
                           (self.qr, self.qq, self.qd, np.int32(self.NH * self.HD // 32)))
            self.k.k_attn_sq8t((self.NHKV, (self.ctx + 255) // 256), (256,),
                               (self.Kq[kvi], self.Kd[kvi], self.qq, self.qd, self.sbuf,
                                np.int32(n), np.int32(self.NHKV), np.int32(self.G)))
            self.k.k_softmax_rows((self.NH,), (256,), (self.sbuf, np.int32(n)))
            self.k.k_attn_vq8w((self.NHKV, 1, nch), (128,),
                               (self.sbuf, self.Vq[kvi], self.Vd[kvi], self.apart,
                                np.int32(n), np.int32(self.NH), np.int32(self.NHKV), np.int32(self.G)))
            self.k.k_attn_combn((self.NH,), (256,), (self.apart, self.qn, self.att, np.int32(n), np.int32(self.NH)))
            return
        if self.G == 4:
            self.k.k_attn_s4w((self.NHKV, min(32, (n + 31) // 32)), (256,),
                              (Kall, self.qr, self.sbuf, np.int32(n), np.int32(self.NHKV)))
            self.k.k_softmax_rows((self.NH,), (256,), (self.sbuf, np.int32(n)))
            self.k.k_attn_v4p((self.NHKV, 1, nch), (128,),
                              (self.sbuf, Vall, self.apart, np.int32(n), np.int32(self.NH), np.int32(self.NHKV)))
            self.k.k_attn_comb((self.NH,), (256,),
                               (self.apart, self.qn, self.att, np.int32(nch), np.int32(self.NH)))
            return
        self.k.k_attn_sg((self.NHKV, min(32, (n + 7) // 8)), (256,),
                         (Kall, self.qr, self.sbuf, np.int32(n), np.int32(self.NHKV), np.int32(self.G)))
        self.k.k_softmax_rows((self.NH,), (256,), (self.sbuf, np.int32(n)))
        self.k.k_attn_vgn((self.NHKV, 1, nch), (128,),
                          (self.sbuf, Vall, self.apart, np.int32(n), np.int32(self.NH), np.int32(self.NHKV),
                           np.int32(self.G)))
        self.k.k_attn_combn((self.NH,), (256,), (self.apart, self.qn, self.att, np.int32(n), np.int32(self.NH)))

    def ffn(self, il, h):
        p = "blk.%d." % il
        self.rmsfold(h, p + "post_attention_norm.weight")
        self.gemv([p + "ffn_gate.weight", p + "ffn_up.weight"], self.xp, [self.ffg, self.ffu])
        grid, hb = self.fold_args(self.NFF)
        self.k.k_smfold(grid, (512,), (self.ffg, self.ffu, self.sF, self.fo6, np.int32(0), np.int32(0), np.int32(0), hb))
        self.fold_hi(self.fo6, self.NFF)
        if self._down_split is None:
            npart = self.gemv([p + "ffn_down.weight"], self.fo6, [self.y], parts_ok=True)
        else:
            npart = self._ffn_down_split(p)
        self.pending = npart
        return h

    def _ffn_down_split(self, p):
        """GPU upper rows and CPU lower rows of one FFN-down GEMV, merged in the residual buffer."""
        if self._down_split is None:
            raise RuntimeError("kindi: no FFN-down row split is configured")
        cpu, rows = self._down_split
        r0, r1 = rows
        if not 0 < r0 < r1 < self.D:
            raise ValueError("kindi: a down split needs a proper row subset of 0..%d" % (self.D - 1))
        # The launch below writes D - r1 rows into y[r1:D], so the GPU copy must hold exactly those
        # rows: a split configured against a full matrix would write past the sub-buffer.
        name = p + "ffn_down.weight"
        w = self.w.get(name)
        gpu_rows = int(w[2]) if w is not None and len(w) > 2 else None
        if gpu_rows != self.D - r1:
            raise ValueError("kindi: the FFN-down split leaves rows %d..%d on the CPU, so the GPU "
                             "tensor must hold %d rows, but %s holds %s"
                             % (r0, r1, self.D - r1, name, gpu_rows))
        getter = "get"
        x = getattr(self.fo6, getter)().copy()      # the CPU needs the same folded FFN input
        self.gemv([name], self.fo6, [self.y[r1:self.D]])
        cpu_part = cpu.gemv_rows(p + "ffn_down.weight", (r0, r1), x)
        self.y[r0:r1].set(np.asarray(cpu_part, dtype=np.float32))
        return 1

    def body(self, tok, pos):
        self._require_full_layers("body")
        if pos >= self.ctx:
            raise OverflowError("position %d is past the context (%d)" % (pos, self.ctx))
        h = self.embed(tok)
        self.pending = 0
        kvi = 0
        for il in range(self.NL):
            if (il + 1) % self.dims["full_attention_interval"] == 0:
                h = self.attn(il, h, pos, kvi)
                kvi += 1
            else:
                h = self.gdn(il, h)
            h = self.ffn(il, h)
        return h

    def feed(self, tok, pos):
        """A prompt token whose logits are not needed."""
        self.body(tok, pos)

    def feed_batch(self, toks, pos):
        """Prompt tokens pos ..: whole chunks through kindi.chunk1 (KINDI_CHUNK=0: off), the rest one by one."""
        from . import chunk1 as _chunk1
        _chunk1.feed_batch(self, toks, pos)

    def step(self, tok, pos):
        h = self.body(tok, pos)
        self.rmsfold(h, "output_norm.weight")
        return self.head()

    # ------------------------------------------------------------------------------------------- tandem handoff
    def begin(self, tok):
        """Embed one token into self.h; the layer() calls that follow run a partial layer range."""
        if not self.need_embed:
            raise RuntimeError("kindi: this engine does not own the embedding")
        self.h = self.embed(tok)
        self.pending = 0

    def layer(self, il, pos):
        """Run one complete block on self.h, which holds the full residual entering the block."""
        il = int(il)
        if il not in self._layer_set:
            raise IndexError("layer %d is not owned by this engine" % il)
        if not 0 <= pos < self.ctx:
            raise OverflowError("position %d is past the context (%d)" % (pos, self.ctx))
        if il in self._kvi:
            self.attn(il, self.h, pos, self._kvi[il])
        else:
            self.gdn(il, self.h)
        self.ffn(il, self.h)

    def flush(self):
        """Materialize the residual add left in self.y by the last GDN/attention/FFN output."""
        if self.pending:
            if self.pending > 1:
                self.k.k_sumparts(((self.D + 255) // 256,), (256,), (self.part, self.y, np.int32(self.D),
                                                                         np.int32(self.pending)))
            self.h += self.y[:self.D]
            self.pending = 0

    def finish(self):
        """Apply the output norm and exact head to the residual after a partial layer range."""
        if not self.need_head:
            raise RuntimeError("kindi: this engine does not own the output head")
        self.flush()
        self.rmsfold(self.h, "output_norm.weight")
        return self.head()

    def get_hidden(self):
        """Copy the residual after the last layer to a NumPy array for the other backend."""
        self.flush()
        return cp.asnumpy(self.h).copy()

    def set_hidden(self, values):
        """Accept the other backend's residual into this backend's layer input."""
        x = np.asarray(values, dtype=np.float32)
        if x.shape != (self.D,):
            raise ValueError("hidden state has shape %r, expected (%d,)" % (x.shape, self.D))
        self.h[:] = cp.asarray(x)
        self.pending = 0

    # ------------------------------------------------------------------------------------------- output head
    def head(self):
        """-> greedy next token id. Leaves the logits in self.ylog[:self.ylog_n], their argmax slot in self.aout and
        (reordered head) each slot's token id in self.ylog_map."""
        if cp is None:
            raise RuntimeError("kindi: the GPU engine needs CuPy")
        if not self.need_head:
            raise RuntimeError("kindi: this engine does not own the output head")
        a = self.w[self.head_name]
        if self._partial_head:
            self.gemv([self.head_name], self.xp, [self.y])
            n = self.head_count
            argmax = "k_argmax"
            getattr(self.k, argmax)((1,), (1024,), (self.y, np.int32(n), self.aout))
            self.ylog, self.ylog_n = self.y, n
            self.ylog_map = cp.arange(self.head_off, self.head_off + n, dtype=cp.int32)
            return int(self.aout[0]) + self.head_off
        if self.hsl is None:
            self.gemv([self.head_name], self.xp, [self.y])
            self.k.k_argmax((1,), (1024,), (self.y, np.int32(VOCAB), self.aout))
            self.ylog, self.ylog_n, self.ylog_map = self.y, VOCAB, None
            return int(self.aout[0])
        Rp = self.hsl["Rp"]
        M = self.shortlist
        if M <= 0 or M >= self.hsl["K"]:
            self.gemv([self.head_name], self.xp, [self.y])
            self.k.k_mask_neg((64,), (256,), (self.y, self.hs_permtok, np.int32(Rp)))
            self.k.k_argmax((1,), (1024,), (self.y, np.int32(Rp), self.aout))
            self.ylog, self.ylog_n, self.ylog_map = self.y, Rp, self.hs_permtok
            return int(self.hs_permtok_h[int(self.aout[0])])
        cs = self.hs_cent @ self.xp[:self.D]
        cs[self.hs_force] = 3.0e38                      # the special-token cluster is always in the shortlist
        sel = cp.argsort(-cs)[:M].astype(cp.int32)
        cnt = self.hs_gcount[sel]
        off = (cp.cumsum(cnt) - cnt).astype(cp.int32)
        ng = int(cnt.sum())
        self.k.k_expand((M,), (128,), (sel, self.hs_gstart, self.hs_gcount, off, self.hs_glist))
        zr = np.int32(0)
        self.k.k_g4l((self.nsm,), (1024,), (a[0], a[1], self.hs_yc, a[2], a[0], a[1], self.hs_yc, zr, a[0], a[1], self.hs_yc,
                                     zr, self.xp, a[3], self.hs_glist, np.int32(ng), self.hs_permtok, self.hs_tokc))
        n = ng * 16
        self.k.k_mask_neg((16,), (256,), (self.hs_yc, self.hs_tokc, np.int32(n)))
        self.k.k_argmax((1,), (1024,), (self.hs_yc, np.int32(n), self.aout))
        self.ylog, self.ylog_n, self.ylog_map = self.hs_yc, n, self.hs_tokc
        return int(self.hs_tokc[int(self.aout[0])])

    def generate(self, ids, n):
        """Greedy: the n tokens after the prompt ids (fresh state). The prompt goes through feed_batch (the chunk path
        for long prompts, as the server reads it), so kindi verify's long row tests that path."""
        self.reset()
        self.feed_batch(list(ids[:-1]), 0)
        pos = len(ids)
        out = [self.step(ids[-1], pos - 1)]
        while len(out) < n:
            out.append(self.step(out[-1], pos))
            pos += 1
        return out


PLAN_SMALL_HIP = ("gfx1151", "gfx1030")   # the AMD GPUs where the 2B / 4B / 9B take the plan engine (measured)


def _is_turing(card):
    """True when this card takes the Turing tensor-core backend, whose kernels have no KINDI_TC_HP path."""
    try:
        from . import tc_turing
        return bool(tc_turing.supported(card))
    except Exception:  # noqa: BLE001 - no CUDA or no probe: keep the Ampere default
        return False


def tc_hp_for(man, card=None):
    """The activation precision the tensor-core path should use for this pack: "1", or None to leave
    the environment alone.

    A pack folded with Hadamard block 4096 (the 9B here) passes the tensor-core verify 4/4 only with the
    high-precision activations (about 14 bits instead of 8, same weight traffic); with the default ones one
    borderline prompt flips at token 36 (3/4), which is why `kindi/spec.py` refuses HB 4096 without them.
    Measured on the RTX 4060 Ti: 9B 4/4 at 122.6 tok/s against 74.6-80.0 on the plain engine. So for those
    packs the exact setting is the default rather than a flag every user has to find. An explicit
    `KINDI_TC_HP` always wins, including `0` (which then stops with the measured explanation).

    Only the tensor-core path reads it. With KINDI_TC off, the plan engine runs its 5-trit products and
    ignores `KINDI_TC_HP`, so this returns None and a default run does not claim high-precision activations
    it is not using. It is read once, when `kindi.spec` is imported, and caps the verify pass at T = 4, so a
    process that loads an HB-4096 pack first keeps that cap for any later pack.

    On a Turing card (``card`` names a device for which ``tc_turing.supported()`` is true) this
    returns None even for HB-4096: ``tc_turing.cu`` has no KINDI_TC_HP path, so the tensor-core
    plans would pass an HP argument their q8 kernel does not take.  The pack then hits the
    existing HB-4096 refusal and must use the plain engine (KINDI_TP=0).
    """
    if os.environ.get("KINDI_TC", "0") != "1":
        return None
    if "KINDI_TC_HP" in os.environ:
        return None
    if card is not None and _is_turing(card):
        return None
    try:
        hb = int(man.get("hadamard_block", 512))
    except (TypeError, ValueError):
        return None
    return "1" if hb == 4096 else None


# the `backend` values make_engine_legacy can build for. A dense Bonsai pack writes none: only the
# Gemma 4, Nanbeige, Lightning, Cascade and DeepSeek V4.1 converters/writers set the key, so an
# absent/empty value is the dense family.
DENSE_BACKENDS = (None, "")
# families that route expert work instead of running every weight on every token. The dense tandem
# layer split has no meaning for them: their CPU/GPU split is the expert tiering inside their engine.
MOE_BACKENDS = ("kindi_lightning", "kindi_dsv41")


def _contract_only_backend(family):
    """The registered capabilities of `family` when it is a contract-only backend, else None.

    A proxy backend (the llama.cpp wildcard) implements the registry contract but has no
    `engine` attribute: it forwards generation instead of running weights, so no pack can be
    turned into it. The gateway must say that rather than call it a family nobody ported.
    """
    try:
        from .backends import get_registration

        factory, caps = get_registration(family)
    except Exception:  # noqa: BLE001 - not registered (or an unreadable registry): not this case
        return None
    return None if hasattr(factory, "engine") else caps


def adapter_model_id(man):
    """The registry model id a backend adapter claims for this pack manifest, or None.

    A manifest two adapters claim is contradictory, so it is refused rather than resolved to
    whichever hook runs first (that would silently build the other family's engine). The silent
    version of that same failure is a placeholder `model` field: the pack's own adapter misses its
    pack and the gateway quietly falls back to the legacy builder (T4.2's "Hf" 27B bug).
    """
    from .modelids import adapter_model_id as _resolve

    return _resolve(man)


def make_engine(pack, ctx=4096, clusters=None, log=print, tandem="off", cpu_layers=None, gpu=None,
                kv_cache=None, lora=None):
    """Engine on one GPU (or the tandem engine): the T4.2 gateway.

    A pack whose manifest names a family resolves through that family's adapter in the backend
    registry (``bonsai``/``nanbeige``/``lightning``/``gemma4``/``dsv41``); ``KINDI_LEGACY_ENGINE_PATH=1``
    forces the dense engine builder for the dense family. Each Bonsai/Nanbeige/Lightning adapter
    builds the same engine object its family's legacy builder built, so serve/verify/bench numbers
    do not change; the Gemma 4 and DeepSeek V4.1 adapters are the only ``make_engine`` path for
    those families (their pre-port builders are inline in their servers).

    The legacy builder only builds the dense engines, so this refuses a pack that names another
    family it cannot build — the valve does not help there either — and it logs which path every
    pack took: a dense pack whose own adapter does not claim it (a placeholder `model`, the "Hf"
    27B case) is the one fallback that stays valid but must be visible.

    ``kv_cache`` is a config value the family adapters need, so a caller such as verify/bench
    builds the base engine `kindi serve` would build for the same pack. The server's draft
    sources (``lookup``, ``mtp_head``) are not gateway inputs: this path does not draft.
    """
    from .packcheck import PackError, check
    try:
        man = load_json(os.path.join(pack, "kindi_pack.json"))
    except (OSError, ValueError) as exc:
        raise SystemExit("kindi: %s has no readable kindi_pack.json: %s" % (pack, exc)) from None
    if not isinstance(man, dict):
        raise SystemExit("kindi: %s/kindi_pack.json is not a JSON object" % (pack,))
    try:
        check(pack, "size", man)        # B16: a pack file that changed size after `kindi convert` stops here
    except PackError as e:
        raise SystemExit("kindi: %s" % e) from None
    family = man.get("backend")
    if (os.environ.get("KINDI_DEVICE", "gpu").strip().lower() == "intel"
            and family not in (None, "") and family not in DENSE_BACKENDS):
        raise SystemExit(
            "kindi: KINDI_DEVICE=intel builds the Arc decode engine for dense Bonsai packs only; "
            "%s is a %r pack. Unset KINDI_DEVICE for its own backend." % (pack, family))
    if os.environ.get("KINDI_LEGACY_ENGINE_PATH") == "1":
        if family not in DENSE_BACKENDS:
            raise SystemExit(
                "kindi: %s is a %r pack and KINDI_LEGACY_ENGINE_PATH=1 asks for the dense engine "
                "builder, which cannot build that family (the pre-port path lives in its own "
                "server, not in make_engine_legacy). Unset the variable to use its adapter."
                % (pack, family))
        log("kindi: KINDI_LEGACY_ENGINE_PATH=1: the legacy dense engine builder, no backend adapter")
        return make_engine_legacy(
            pack, ctx=ctx, clusters=clusters, log=log, tandem=tandem,
            cpu_layers=cpu_layers, gpu=gpu, lora=lora,
        )
    if str(tandem or "off").strip().lower().replace("_", "-") != "off" and family in MOE_BACKENDS:
        # Not a no-op to hide: the flag asked for a split, and the family's split is its expert tiering.
        log("kindi: %s is a mixture-of-experts pack (%s): the tandem runtime splits complete dense "
            "layers, which does not apply. This family's CPU/GPU split is the expert-tier path inside "
            "its own engine (dense core and shared expert on the card, routed experts host-resident "
            "with last-used device slots). Tandem stays off; `kindi plan --pack %s` prints that "
            "placement (`--dcache` sizes its report; `kindi bench --dcache` or KINDI_LT_DCACHE sizes a run)."
            % (pack, family, pack))
        tandem = "off"
    model_id = adapter_model_id(man)
    if model_id:
        from .backends import resolve

        backend = resolve(
            model_id,
            config=dict(
                pack=pack, ctx=ctx, clusters=clusters, log=log, tandem=tandem,
                cpu_layers=cpu_layers, gpu=gpu, kv_cache=kv_cache, lora=lora,
            ),
        )
        log("kindi: %s -> the %s backend (%s)" % (pack, backend.capabilities.name, model_id))
        return backend.engine
    if family not in DENSE_BACKENDS:
        proxy = _contract_only_backend(family)
        if proxy is not None:
            hint = ""
            if proxy.name == "llamacpp":
                hint = (" It forwards generation to a running `llama-server`: talk to that server "
                        "directly (it already speaks the OpenAI API), or convert the model into "
                        "a Kindi pack.")
            raise SystemExit(
                "kindi: %s is a %r pack. That backend (`%s`) implements the backend contract but "
                "has no engine object, so `kindi serve` and `kindi verify` cannot build it. Being "
                "resolvable by the registry is not HTTP serving; see docs/BACKENDS.md, \"Serving "
                "boundary\".%s" % (pack, family, proxy.name, hint))
        raise SystemExit(
            "kindi: %s is a %r pack and no backend adapter serves that family, so the gateway "
            "would build the dense Bonsai engine for it (the wrong engine). `kindi serve` and "
            "`kindi verify` route by `backend`." % (pack, family))
    if "bcodes_bytes" not in man:
        raise SystemExit(
            "kindi: %s has no `backend` field and no dense Bonsai weight fields "
            "(bcodes_bytes): it is not a pack this version can build - re-run "
            "`kindi convert` or `kindi use`" % (pack,))
    log("kindi: %s declares no backend and no adapter claims it (model %r): the legacy dense "
        "builder, which has no registry identity - check the manifest's `model`/`source_file`"
        % (pack, man.get("model")))
    return make_engine_legacy(
        pack, ctx=ctx, clusters=clusters, log=log, tandem=tandem,
        cpu_layers=cpu_layers, gpu=gpu, lora=lora,
    )


def make_engine_legacy(pack, ctx=4096, clusters=None, log=print, tandem="off", cpu_layers=None, gpu=None,
                       lora=None):
    """The pre-T4.2 engine builder (the ``KINDI_LEGACY_ENGINE_PATH=1`` path, and what the
    backend adapters delegate to): an engine on one GPU, or the two-card tensor parallel
    engine (kindi.tp) when the weights do not fit one card and two GPUs are present.
    KINDI_TP=1 / 0 forces the choice. tandem="cpu-first" or "gpu-first" splits the dense
    model between the CPU engine and one GPU engine."""
    device = os.environ.get("KINDI_DEVICE", "gpu").strip().lower()
    mode = str(tandem or "off").strip().lower().replace("_", "-")
    if device == "intel":
        # The Arc decode step behind the server/cache contract (kindi/intel_engine.py).
        # It is one OpenCL device and host attention: the multi-card plan, tandem and
        # LoRA paths do not apply, and a silent CPU fallback is never acceptable.
        if mode != "off":
            raise SystemExit("kindi: KINDI_DEVICE=intel does not split layers with tandem; "
                             "unset KINDI_TANDEM")
        if lora is not None and lora[0]:
            raise SystemExit("kindi: LoRA adapters need the CUDA/ROCm engine (not the Arc engine yet)")
        if clusters is not None:
            log("the fast head is not available on the Arc: exact head")
        from .intel_engine import ArcEngine

        return ArcEngine(pack, ctx=ctx, log=log)
    if mode != "off":
        if os.environ.get("KINDI_DEVICE", "gpu") == "cpu" or cp is None:
            raise SystemExit("kindi: tandem needs a CUDA/ROCm GPU; KINDI_DEVICE=cpu is set or CuPy is missing")
        from .tandem import TandemEngine
        if lora is not None and lora[0]:
            raise SystemExit("kindi: LoRA adapters need the single-GPU engine (not the tandem engine yet)")
        if clusters is not None:
            log("the fast head is not available in tandem mode: exact head")
        return TandemEngine(pack, ctx=ctx, cpu_layers=cpu_layers, mode=mode, log=log, gpu=gpu)
    if os.environ.get("KINDI_DEVICE", "gpu") == "cpu" or cp is None:
        if os.environ.get("KINDI_DEVICE", "gpu") != "cpu":
            # B11: a container started without --gpus has no CUDA driver library, CuPy does not load, and the server
            # ran on the CPU without a word. Say so (KINDI_DEVICE=cpu, as the installer sets for the CPU, is quiet).
            why = str(_CP_ERR).splitlines()[0][:160] if _CP_ERR and str(_CP_ERR) else "CuPy is not installed"
            log("WARNING: no GPU is visible (%s). Kindi runs on the CPU engine, much slower. In Docker, start the "
                "container with --gpus all (NVIDIA) or the AMD devices, also when you publish the port to the "
                "network; set KINDI_DEVICE=cpu to use the CPU on purpose" % why)
        from .cpu import Engine as CPUEngine
        if clusters is not None:
            log("the fast head is not available on the CPU: exact head")
        if lora is not None and lora[0]:
            raise SystemExit("kindi: LoRA adapters need the GPU engine (not the CPU engine yet)")
        return CPUEngine(pack, ctx=ctx, log=log)
    from .sched import blocking_sync
    blocking_sync(log)                      # before the first CUDA call (KINDI_BLOCKING_SYNC=0: off)
    man = load_json(os.path.join(pack, "kindi_pack.json"))
    force = os.environ.get("KINDI_TP", "")
    weights = int(man.get("bcodes_bytes", 0)) + int(man.get("dpm_bytes", 0))
    two = cp.cuda.runtime.getDeviceCount() >= 2
    # the plan engine (kindi.tp) also runs on one card: it is the one that has the 27B's kernels (6 q heads per K/V
    # head, Hadamard blocks of 1024, q8_0 K/V). It is also the faster engine on the models that have it:
    # 2B tc read 471 vs 190 plain, 4B 214 vs 129, 9B 134 vs 90 tok/s (CROSS-MODE tc rows). So by default the
    # plan engine is used for every model it supports, not only the 27B; KINDI_TP=0 keeps the plain engine.
    plan_model = True
    # AMD GPUs with many CUs (Strix Halo, gfx1151): the 2B, 4B and 9B (512- and 4096-point folds) also run faster on
    # the plan engine's 5-trit products (2B write 173 -> 259, 9B 52 -> 89 tokens/s); the Radeon PRO W6800 (gfx1030,
    # 60 CUs): 2B write 209 -> 253, read 2,164 -> 4,463 tokens/s at 512
    if cp.cuda.runtime.is_hip and int(man.get("hadamard_block", 512)) in (512, 4096) and not two:
        arch = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id).get("gcnArchName", b"")
        arch = (arch.decode() if isinstance(arch, bytes) else str(arch)).split(":")[0]
        plan_model = plan_model or arch in PLAN_SMALL_HIP
    if force == "1" or (force != "0" and (plan_model or (two and weights > 0.9 * cp.cuda.runtime.memGetInfo()[1]))):
        hp = tc_hp_for(man, card=cp.cuda.Device().id)
        if hp is not None:
            os.environ["KINDI_TC_HP"] = hp         # before kindi.spec is imported: it reads this once
            # spec._load logs the setting once the tensor-core path actually builds; a 5-trit
            # default run never reaches either line, because tc_hp_for returns None when TC is off.
        from . import spec
        from .tp import TPEngine
        spec.install(log)                       # KINDI_TC=1: tensor-core plans (one sm_80+ card); no-op otherwise
        if clusters is not None:
            log("the fast head is not available with two cards: exact head")
        if lora is not None and lora[0]:
            raise SystemExit("kindi: LoRA adapters need the single-card engine (not the plan engine yet); "
                             "set KINDI_TP=0")
        return TPEngine(pack, ctx=ctx, log=log)
    # U3: a card another process holds stops here with the holders named, not as a CuPy traceback
    from . import vramguard
    vramguard.check((weights >> 20) + vramguard.MARGIN_MIB, "this model's weights", log=log)
    try:
        return Engine(pack, ctx=ctx, clusters=clusters, log=log, lora=lora)
    except cp.cuda.memory.OutOfMemoryError as e:
        free = cp.cuda.runtime.memGetInfo()
        vramguard.check(10 ** 9, "the weights and a %d-token context (%s)" % (ctx, str(e).split(".")[0]), log=log)
        raise SystemExit("kindi: out of GPU memory loading the model (%d MiB free): %s" % (free[0] >> 20, e)) from None
