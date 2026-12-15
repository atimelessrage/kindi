# SPDX-License-Identifier: AGPL-3.0-only
"""Qwen4-35B-A3B's host path in C: the n-gram (PLE) embeddings, the dense products, the mixers, Gated DeltaNet,
Qwen Sparse Attention, the router and the shared expert run in ``fnmodel.c`` (FM_Q4), and one hook call per layer
gives the routed experts to another implementation (``kindi.qwen4exp_arc.ArcExperts`` on the Arc card).

``fnmodel.c`` is the whole Flash-Next forward of the Linux CPU engine (``kindi.fn_cpu``).  This module builds it for
this host without ``moe_cpu.c``: ``fncpu_pool.c`` maps the four pool calls onto a plain thread group (no OpenMP: a
Python process already has the Intel OpenMP runtime through MKL), ``fncpu.c`` gained the Windows file I/O, clock
and thread-local guards, and ``fnmodel.c`` gained ``fm_set_experts_hook``.  The arithmetic and the thread slices are
the ones the Linux engine runs; only the pool differs.

The routed experts are **not** loaded here (17.00 GiB of the file): the caller owns them.

With an MTP head file beside the model (``MTP/mtp-*.gguf``, ``KINDI_MTP_FILE``) the model also loads it as layer
``nl``: a draft pass with it and one checked forward of k + 1 rows give ``generate_spec``, whose tokens are the
greedy ones of ``generate`` (the main model's argmax decides every token).

    from kindi import qwen4moe_c
    m = qwen4moe_c.Model(path, ctx=8192)
    m.set_experts_hook(lambda l, x, ids, w: arc.forward(l, x, ids, w))
    logits = m.forward(ids)                 # numpy [vocab]
"""
import ctypes
import glob
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
import traceback

import numpy as np

from . import qwen4exp_quant as Q
from .cpu import _find_cc, _llvm_root
from .fn_cpu import S_SLOTS, T_NAMES, V_NAMES, V_SLOTS, _checked_slice
from .gguf import GGUF
from .qwen4exp_meta import main_layer_count, shards

# fnmodel.c's dynamic row blocks learn each call's base from the previous call's pool threads; this build starts a
# fresh thread group per call, so fixed slices are the right mode (same arithmetic, same sums).  Model turns them off
# with fm_set_gemm right after fm_new (bit 2), before any forward runs.
DYN_OFF_BARRIER = 1             # fm_set_gemm's barrier bits: bit 0 two-level barrier on, bit 1 private off, bit 2 dyn off

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = ("fnmodel.c", "fncpu_pool.c")     # fnmodel.c includes fncpu.c
WIDTH = 2048
N_SEL = 8
EXPORTS = ("fm_new", "fm_set_t", "fm_set_v", "fm_set_embd", "fm_reset", "fm_forward", "fm_generate", "fm_pos", "fm_prof",
           "fm_set_experts_hook", "fm_set_dense_hook", "fm_set_head_hook", "fm_set_gemm", "fm_state_probe",
           "fm_barrier_test",
           "fm_set_mtp", "fm_streams", "fm_mtp", "fm_ckpt", "fm_rollback",
           "fc_repack", "fc_bytes", "fc_free", "fm_free")
PROMPT_CHUNK = 256                           # FM_TMAX of the C engine
PHASES = ("mixers", "gdn", "attention", "router+shared", "experts", "embed+head", "ple", "gdn_recur")
ROUTED = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")


def _mtp_path(path):
    """The MTP head file: KINDI_MTP_FILE (or KINDI_QWEN4_MTP), else the head beside the model (MTP/mtp-*.gguf,
    qwen4exp-mtp*.gguf, mtp-*.gguf).  KINDI_MTP=0 or KINDI_MTP_FILE=0 turns the head off."""
    env = os.environ.get("KINDI_MTP_FILE") or os.environ.get("KINDI_QWEN4_MTP") or ""
    if env == "0" or os.environ.get("KINDI_MTP") == "0":
        return None
    if env:
        return env
    d = os.path.dirname(os.path.abspath(path))
    for pat in ("MTP/mtp-*.gguf", "qwen4exp-mtp*.gguf", "mtp-*.gguf"):
        for hit in sorted(glob.glob(os.path.join(d, pat))):
            return hit
    return None


def routed_expert(name):
    """Whether this GGUF tensor is a routed expert matrix (the part that stays off the host)."""
    parts = name.split(".")
    return len(parts) >= 2 and parts[-2] in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")


def _def_text():
    return "EXPORTS\n" + "".join("  %s\n" % n for n in EXPORTS + ("moe_pool_init", "moe_pool_run",
                                                                 "moe_pool_barrier", "moe_pool_threads",
                                                                 "moe_pool_node_of"))


def _compile(cache, tag, srcs):
    """Compile and publish the host library; returns its path (the same content tag does not rebuild)."""
    ext = "dll" if os.name == "nt" else "so"
    final = os.path.join(cache, "qwen4host_%s.%s" % (tag, ext))
    if os.path.exists(final):
        return final
    cc = _find_cc()
    win = os.name == "nt"
    work = tempfile.mkdtemp(prefix="qwen4host-%s-" % tag, dir=cache)
    try:
        objs = []
        for name, text in srcs:
            path = os.path.join(work, name)
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text)
            obj = path + ".o"
            cmd = [cc, "-O3", "-march=native", "-ffp-contract=off", "-I", HERE, "-c", "-o", obj, path]
            if not win:
                cmd.insert(4, "-fPIC")
            subprocess.check_call(cmd)
            objs.append(obj)
        candidate = os.path.join(work, "qwen4host.%s" % ext)
        cmd = [cc, "-shared", "-o", candidate] + objs
        if win:
            defs = os.path.join(work, "exports.def")
            with open(defs, "w", encoding="utf-8") as f:
                f.write(_def_text())
            cmd += ["-Wl,/DEF:" + defs]
        else:
            cmd += ["-lm", "-pthread"]
        subprocess.check_call(cmd)
        try:
            os.replace(candidate, final)
        except OSError:
            if not os.path.isfile(final):
                raise
        return final
    finally:
        shutil.rmtree(work, ignore_errors=True)


_lib = None


def lib():
    """Build (once) and load the host library."""
    global _lib
    if _lib is not None:
        return _lib
    srcs = []
    for name in SOURCES:
        text = open(os.path.join(HERE, name), encoding="utf-8").read()
        if name == "fnmodel.c":
            text = "#define FM_Q4 1\n#define _CRT_SECURE_NO_WARNINGS 1\n" + text
        srcs.append((name, text))
    cache = os.environ.get("KINDI_CPU_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "kindi")
    os.makedirs(cache, exist_ok=True)
    # fnmodel.c includes fncpu.c and fncpu.c includes nbq_grids.h: their bytes are part of the build key
    inc = "".join(open(os.path.join(HERE, f), encoding="utf-8").read() for f in ("fncpu.c", "nbq_grids.h"))
    tag = hashlib.sha1(("q4host1" + "".join(n + t for n, t in srcs) + inc + "-".join(EXPORTS)).encode()).hexdigest()[:12]
    so = _compile(cache, tag, srcs)
    if os.name == "nt":
        root = _llvm_root(_find_cc())
        if root and os.path.isdir(os.path.join(root, "bin")):
            os.add_dll_directory(os.path.join(root, "bin"))       # libomp.dll
    L = ctypes.CDLL(so)
    V, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    L.fm_new.argtypes = [I, I, I, F, F]
    L.fm_new.restype = V
    L.fm_free.argtypes = [V]
    L.fm_free.restype = None
    L.fc_free.argtypes = [V]
    L.fc_free.restype = None
    L.fm_set_t.argtypes = [V, I, I, V]
    L.fm_set_v.argtypes = [V, I, I, V]
    L.fm_set_embd.argtypes = [V, V, I, ctypes.c_long, V, I, ctypes.c_long, V, V, V, I]
    L.fm_reset.argtypes = [V]
    L.fm_forward.argtypes = [V, I, V, I, V]
    L.fm_forward.restype = I
    L.fm_set_mtp.argtypes = [V, V, V, V, V, V, V, V, V, V, I]
    L.fm_set_mtp.restype = I
    L.fm_streams.argtypes = [V, I, I, V]
    L.fm_streams.restype = I
    L.fm_mtp.argtypes = [V, I, V, V, I, V]
    L.fm_mtp.restype = I
    L.fm_ckpt.argtypes = [V, I]
    L.fm_ckpt.restype = I
    L.fm_rollback.argtypes = [V, I, I]
    L.fm_rollback.restype = I
    L.fm_generate.argtypes = [V, V, I, I, V, ctypes.POINTER(ctypes.c_double), V]
    L.fm_generate.restype = I
    L.fm_pos.argtypes = [V]
    L.fm_pos.restype = I
    L.fm_prof.argtypes = [V, V]
    L.fm_set_experts_hook.argtypes = [V, V, V]
    L.fm_set_experts_hook.restype = None
    L.fm_set_dense_hook.argtypes = [V, V, V]
    L.fm_set_dense_hook.restype = None
    L.fm_set_head_hook.argtypes = [V, V, V]
    L.fm_set_head_hook.restype = None
    L.fm_set_gemm.argtypes = [I, I, I, I, I]
    L.fm_set_gemm.restype = None
    L.fm_state_probe.argtypes = [V, V]
    L.fm_state_probe.restype = None
    L.fm_barrier_test.argtypes = [I]
    L.fm_barrier_test.restype = I
    _lib = L
    return L


class Tensor(object):
    """A repacked matrix (or a layer's experts) in the C engine's own form (fncpu.c fc_repack)."""

    def __init__(self, ty, raw, R, C, E=1):
        L = lib()
        self._closed = False
        self.h = None
        self.ty, self.R, self.C, self.E = ty, R, C, E
        if isinstance(raw, np.ndarray):
            self._raw = raw
            ptr = raw.ctypes.data
        else:
            self._raw = np.frombuffer(bytes(raw), np.uint8)
            ptr = self._raw.ctypes.data
        L.fc_repack.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.fc_repack.restype = ctypes.c_void_p
        L.fc_bytes.argtypes = [ctypes.c_void_p]
        L.fc_bytes.restype = ctypes.c_size_t
        self.h = L.fc_repack(ty, ptr, R, C, E)
        self._raw = None
        if not self.h:
            raise ValueError("qwen4moe_c: cannot repack type %d (%d x %d)" % (ty, R, C))
        self.bytes = L.fc_bytes(self.h)

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        h = getattr(self, "h", None)
        self.h = None
        if h:
            lib().fc_free(h)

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


class Model(object):
    """The Qwen4-35B-A3B host path in C, with one hook call per layer for the routed experts."""

    H = WIDTH
    n_sel = N_SEL

    def __init__(self, path, ctx=8192, log=print, mtp=None):
        L = lib()
        self._closed = False
        self.m = None
        self._keep = []
        self._hook = self._experts = None
        self._dense = self._dense_hook = None
        self._head = self._head_hook = None
        try:
            t0 = time.time()
            sh = shards(path)
            kv0 = GGUF(sh[0]).kv
            a = kv0.get("general.architecture")
            if a != "qwen4exp":
                raise ValueError("qwen4moe_c: not a qwen4exp file: %s" % a)
            if int(kv0.get(a + ".expert_count", 0)) != 256 or int(kv0.get(a + ".embedding_length", 0)) != WIDTH:
                raise ValueError("qwen4moe_c: this engine is the Qwen4-35B-A3B shape (256 experts, width 2048), "
                                 "not %s experts and width %s" % (kv0.get(a + ".expert_count"),
                                                                  kv0.get(a + ".embedding_length")))
            from .qwen4exp_ref import fused_parts

            t, kv, self._keep = {}, {}, []
            for p in sh:
                g = GGUF(p)
                mm = np.memmap(p, np.uint8, mode="r")
                self._keep.append(mm)
                kv.update(g.kv)
                for name, ne, ty, off in g.tensors:
                    parts = fused_parts(name, ne, kv0)
                    if parts is None:
                        t[name] = (ty, list(ne), mm, g.data_start + off)
                        continue
                    for part, r0, n in parts:
                        t[part] = (ty, [ne[0], n], mm, g.data_start + off + Q.nbytes(ty, r0 * ne[0]))
            self.nl = main_layer_count(kv, a)
            self.V = t["output.weight"][1][1]
            self.m = L.fm_new(self.nl, int(ctx), self.V, float(kv[a + ".attention.layer_norm_rms_epsilon"]),
                              float(kv[a + ".rope.freq_base"]))
            if not self.m:
                raise RuntimeError("qwen4moe_c: the C engine could not allocate")
            L.fm_set_gemm(-1, -1, -1, -1, DYN_OFF_BARRIER)
            self.ctx, self.path = int(ctx), path
            # the metadata ArcExperts reads: name -> (mapping, offset, ne, type), not loaded here
            self.w = _Weights({k: (mm, off, ne, ty) for k, (ty, ne, mm, off) in t.items()})

            def raw(name):
                ty, ne, mm, off = t[name]
                return _checked_slice(mm, off, Q.nbytes(ty, int(np.prod(ne))), name)

            def vec(name):
                ty, ne, mm, off = t[name]
                v = np.ascontiguousarray(Q.decode(ty, raw(name).tobytes(), int(np.prod(ne))).astype(np.float32))
                self._keep.append(v)
                return v.ctypes.data

            nbytes = 0
            for name in sorted(t):
                if routed_expert(name):
                    continue
                ty, ne, mm, off = t[name]
                if name.startswith("blk."):
                    parts = name.split(".")
                    l = int(parts[1])
                    key = ".".join(parts[2:]).replace(".weight", "")
                else:
                    l, key = -1, name.replace(".weight", "")
                if l >= self.nl:
                    continue
                if key in T_NAMES and len(ne) >= 2:
                    C, R, E = ne[0], ne[1], (ne[2] if len(ne) > 2 else 1)
                    T = Tensor(ty, raw(name), R, C, E)
                    nbytes += T.bytes
                    self._keep.append(T)
                    L.fm_set_t(self.m, l, S_SLOTS.index(T_NAMES[key]), T.h)
                elif key in V_NAMES or key == "ffn_gate_inp_shexp":
                    L.fm_set_v(self.m, l, V_SLOTS.index(V_NAMES[key]), vec(name))
            for key, slot in (("output_hc_down", "out_down"), ("output_hc_up", "out_up"), ("output", "head")):
                ty, ne, mm, off = t[key + ".weight"]
                T = Tensor(ty, raw(key + ".weight"), ne[1], ne[0], 1)
                nbytes += T.bytes
                self._keep.append(T)
                L.fm_set_t(self.m, -1, S_SLOTS.index(slot), T.h)
            L.fm_set_v(self.m, -1, V_SLOTS.index("out_norm"), vec("output_hc_norm.weight"))
            ety, ene, emm, eoff = t["token_embd.weight"]
            pty, pne, pmm, poff = t["per_layer_token_embd.weight"]
            i64 = lambda k: np.ascontiguousarray(np.array(kv[a + ".ple." + k], dtype=np.int64))   # noqa: E731
            self._ple = [i64("layer_multipliers"), i64("head_offsets"), i64("head_vocab_sizes")]
            L.fm_set_embd(self.m, emm.ctypes.data + eoff, ety, Q.nbytes(ety, ene[0]), pmm.ctypes.data + poff, pty,
                          Q.nbytes(pty, pne[0]), self._ple[0].ctypes.data, self._ple[1].ctypes.data,
                          self._ple[2].ctypes.data, int(kv[a + ".ple.eos_token_id"]))
            self.HH = 4 * WIDTH
            self.has_mtp, self.mtp_path, self.mtp_bytes = False, None, 0
            mp = mtp if mtp is not None else _mtp_path(path)
            if mp:
                self.mtp_bytes = self._load_mtp(mp, t, kv, log)
                self.mtp_path = mp
            L.fm_reset(self.m)
            self.bytes = nbytes
            self._hook = None
            self._experts = None
            self._dense = None
            self._dense_hook = None
            self.dense_name = None
            self._head = None
            self._head_hook = None
            self.head_name = None
            self.dense_s = 0.0
            log("Qwen4 C host: %d layers, %.1f GB repacked, %s threads, %.0f s (routed experts: hook)"
                % (self.nl, nbytes / 1e9, L.moe_pool_threads(), time.time() - t0))

        except BaseException:
            self.close()
            raise

    def _require_open(self):
        if getattr(self, "_closed", False) or not getattr(self, "m", None):
            raise RuntimeError("qwen4moe_c: the model is closed")

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        m = getattr(self, "m", None)
        self.m = None
        if m:
            lib().fm_free(m)
        for obj in reversed(getattr(self, "_keep", [])):
            if isinstance(obj, Tensor):
                obj.close()
            else:
                mm = getattr(obj, "_mmap", None)
                if mm is not None:
                    try:
                        mm.close()
                    except Exception:
                        pass
        self._keep = []
        self._hook = self._experts = None
        self._dense = self._dense_hook = None
        self._head = self._head_hook = None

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

    # ---- the MTP head
    def _load_mtp(self, mtp, t, kv, log):
        """The MTP head file (``kindi/qwen4exp_mtp_import.py``, ``tools/qwen4exp_mtp_compact.py``): its decoder layer
        at layer ``nl`` under the model's names, its input glue (``nextn.enorm``/``hnorm`` and the two column halves
        of ``nextn.eh_proj`` as the head's embedding and hidden matrices), its output mixer
        (``nextn.hc_head_{down,up,norm}``) and the draft head: the draft vocabulary's rows of the model's own
        ``output.weight`` (``kindi/qwen4exp-draft-vocab.json``, as the card engine).  Returns its bytes."""
        import json

        from .qwen4exp_ref import fused_parts

        L = lib()
        nl = self.nl
        g = GGUF(mtp)
        mm = np.memmap(mtp, np.uint8, mode="r")
        self._keep.append(mm)
        ht = {}
        for name, ne, ty, off in g.tensors:
            parts = fused_parts(name, ne, kv)
            if parts is None:
                ht[name] = (ty, list(ne), mm, g.data_start + off)
                continue
            for part, r0, n in parts:
                ht[part] = (ty, [ne[0], n], mm, g.data_start + off + Q.nbytes(ty, r0 * ne[0]))

        def raw(name):
            ty, ne, mm_, off = ht[name]
            return _checked_slice(mm_, off, Q.nbytes(ty, int(np.prod(ne))), name)

        def vec(name):
            ty, ne, mm_, off = ht[name]
            v = np.ascontiguousarray(Q.decode(ty, raw(name).tobytes(), int(np.prod(ne))).astype(np.float32))
            self._keep.append(v)
            return v.ctypes.data

        def tens(name):
            ty, ne, mm_, off = ht[name]
            T = Tensor(ty, raw(name), ne[1], ne[0], ne[2] if len(ne) > 2 else 1)
            self._keep.append(T)
            return T

        nbytes, pre = 0, "blk.%d." % nl
        for name in sorted(ht):
            if not name.startswith(pre):
                continue
            key = name[len(pre):].replace(".weight", "")
            ty, ne, _, _ = ht[name]
            if key in T_NAMES and len(ne) >= 2:
                T = tens(name)
                nbytes += T.bytes
                L.fm_set_t(self.m, nl, S_SLOTS.index(T_NAMES[key]), T.h)
            elif key in V_NAMES or key == "ffn_gate_inp_shexp":
                L.fm_set_v(self.m, nl, V_SLOTS.index(V_NAMES[key]), vec(name))
        eh = "blk.%d.nextn.eh_proj.weight" % nl          # [embedding | hidden] columns -> the head's two matrices
        ty, ne, _, _ = ht[eh]
        full = Q.decode(ty, raw(eh).tobytes(), int(ne[0] * ne[1])).reshape(ne[1], ne[0])
        glue = []
        for cols in (full[:, :ne[0] // 2], full[:, ne[0] // 2:]):
            bf = (np.ascontiguousarray(cols).view(np.uint32) >> 16).astype(np.uint16)     # BF16, as the card's
            T = Tensor(30, bf, ne[1], ne[0] // 2, 1)
            nbytes += T.bytes
            self._keep.append(T)
            glue.append(T)
        odown = tens("blk.%d.nextn.hc_head_down.weight" % nl)
        oup = tens("blk.%d.nextn.hc_head_up.weight" % nl)
        nbytes += odown.bytes + oup.bytes
        vpath = os.environ.get("KINDI_MTP_VOCAB") or os.path.join(HERE, "qwen4exp-draft-vocab.json")
        with open(vpath, encoding="utf-8") as f:
            ids = np.ascontiguousarray(np.array(json.load(f)["ids"], dtype=np.int32))
        ty, ne, mm_, off = t["output.weight"]
        rb = Q.nbytes(ty, ne[0])
        rows = np.asarray(_checked_slice(mm_, off, rb * ne[1], "output.weight")).reshape(ne[1], rb)[ids]
        draft = Tensor(ty, np.ascontiguousarray(rows).reshape(-1), len(ids), ne[0], 1)
        self._keep.extend([draft, ids])
        nbytes += draft.bytes
        r = L.fm_set_mtp(self.m, glue[0].h, glue[1].h, odown.h, oup.h, draft.h,
                         vec("blk.%d.nextn.enorm.weight" % nl), vec("blk.%d.nextn.hnorm.weight" % nl),
                         vec("blk.%d.nextn.hc_head_norm.weight" % nl), ids.ctypes.data, len(ids))
        if r != 0:
            raise RuntimeError("qwen4moe_c: fm_set_mtp failed")
        self.has_mtp = True
        log("Qwen4 C host: MTP head %s, layer %d, draft vocabulary %d tokens (%.1f GB)"
            % (os.path.basename(mtp), nl, len(ids), nbytes / 1e9))
        return nbytes

    # ---- the routed experts
    def set_experts_hook(self, fn, name=None):
        """fn(layer, x [T, H] float32, ids [T, 8] int32, w [T, 8] float32) -> [T, H] float32, or None.

        The hook runs on the engine's first thread once per layer; it must return the routed expert sum for the
        rows. `name` is only a label for telemetry."""
        L = lib()
        self._require_open()
        self._experts = fn
        if fn is None:
            L.fm_set_experts_hook(self.m, None, None)
            self._hook = None
            return
        H, S = self.H, self.n_sel
        self.hook_s = 0.0

        def trampoline(ctx, layer, nt, xp, ip, wp, yp):
            t0 = time.perf_counter()
            try:
                x = np.ctypeslib.as_array((ctypes.c_float * (nt * H)).from_address(xp)).reshape(nt, H)
                ids = np.ctypeslib.as_array((ctypes.c_int * (nt * S)).from_address(ip)).reshape(nt, S)
                w = np.ctypeslib.as_array((ctypes.c_float * (nt * S)).from_address(wp)).reshape(nt, S)
                out = np.asarray(fn(int(layer), x, ids, w), dtype=np.float32)
                if out.shape != (nt, H):
                    raise ValueError("expert hook returned %s, expected (%d, %d)" % (out.shape, nt, H))
                y = np.ctypeslib.as_array((ctypes.c_float * (nt * H)).from_address(yp)).reshape(nt, H)
                y[...] = out
                return 0
            except BaseException:  # noqa: BLE001 - the C side turns a nonzero return into a forward error
                traceback.print_exc()
                return 1
            finally:
                self.hook_s += time.perf_counter() - t0

        HOOK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        self._hook = HOOK(trampoline)
        L.fm_set_experts_hook(self.m, ctypes.cast(self._hook, ctypes.c_void_p), None)
        self.experts_name = name or getattr(fn, "__qualname__", "experts")

    # ---- the dense products (attention projections, attention output, shared expert)
    def set_dense_hook(self, fn, name=None):
        """fn(layer, kind, nt, x, y0, y1, y2) -> bool, or None for the host products.

        kind 0: x [nt, 2048] -> y0 [nt, 8192] (q), y1/y2 [nt, 512] (k, v)
        kind 1: x [nt, 4096] -> y0 [nt, 2048] (the attention output projection)
        kind 2: x [nt, 2048] -> y0 [nt, 2048] (the shared expert)
        The buffers are float32 views; a False return makes the forward fail with -3."""
        L = lib()
        self._require_open()
        self._dense = fn
        self.dense_s = 0.0
        if fn is None:
            L.fm_set_dense_hook(self.m, None, None)
            self._dense_hook = None
            self.dense_name = None
            return

        def trampoline(ctx, layer, kind, nt, xp, y0p, y1p, y2p):
            t0 = time.perf_counter()
            try:
                return 0 if fn(layer, kind, nt, xp, y0p, y1p, y2p) else 1
            except BaseException:  # noqa: BLE001 - the C side turns a nonzero return into a forward error
                traceback.print_exc()
                return 1
            finally:
                self.dense_s += time.perf_counter() - t0

        DENSE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        self._dense_hook = DENSE(trampoline)
        L.fm_set_dense_hook(self.m, ctypes.cast(self._dense_hook, ctypes.c_void_p), None)
        self.dense_name = name or getattr(fn, "__qualname__", "dense")

    # ---- the output head
    def set_head_hook(self, fn, name=None):
        """fn(nt, x, logits) -> bool, or None for the engine's own int8 head.

        x is a float32 view [nt, 2048] of the mixed rows and logits a [nt, V] view to fill, as
        ``kindi.qwen4arc_head.ArcHead`` does.  A False return makes this call use the engine's head."""
        L = lib()
        self._require_open()
        self._head = fn
        if fn is None:
            L.fm_set_head_hook(self.m, None, None)
            self._head_hook = None
            self.head_name = None
            return

        def trampoline(ctx, nt, xp, logitsp):
            try:
                return 0 if fn(int(nt), xp, logitsp) else 1
            except BaseException:  # noqa: BLE001 - the C side falls back to its own head
                traceback.print_exc()
                return 1

        HEAD = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                ctypes.c_void_p)
        self._head_hook = HEAD(trampoline)
        L.fm_set_head_hook(self.m, ctypes.cast(self._head_hook, ctypes.c_void_p), None)
        self.head_name = name or getattr(fn, "__qualname__", "head")

    # ---- the state and the forward
    def reset(self):
        self._require_open()
        lib().fm_reset(self.m)

    @property
    def pos(self):
        return lib().fm_pos(self.m)

    def forward(self, ids, all_rows=False):
        """Logits of the last token (or of every row, up to 8) for ids at the current position."""
        self._require_open()
        if self._experts is None:
            raise RuntimeError("qwen4moe_c: no routed-expert hook is set (set_experts_hook)")
        ids = [int(v) for v in ids]
        if not ids:
            raise ValueError("qwen4moe_c: no token ids")
        if self.pos + len(ids) > self.ctx:
            raise OverflowError("qwen4moe_c: %d tokens with context %d" % (self.pos + len(ids), self.ctx))
        L = lib()
        outs = []
        for i in range(0, len(ids), PROMPT_CHUNK):
            c = np.ascontiguousarray(np.array(ids[i:i + PROMPT_CHUNK], dtype=np.int32))
            last = i + len(c) == len(ids)
            rows = len(c) if (all_rows and last) else 1
            lg = np.empty((rows, self.V), np.float32)
            output = 1 if (all_rows and last) else (0 if last else -1)
            r = L.fm_forward(self.m, len(c), c.ctypes.data, output, lg.ctypes.data if last else None)
            if r != 0:
                raise RuntimeError("qwen4moe_c: forward failed (%s)"
                                   % {-2: "expert hook failed", -3: "dense hook failed"}.get(r, r))
            if last:
                outs.append(lg)
        return np.concatenate(outs) if all_rows else outs[-1][-1]

    def generate(self, ids, n):
        """Greedy: the prompt ids, then n tokens one at a time; returns (tokens, prompt seconds, per-token seconds).

        The token loop, the argmax and the per-step times run in C (``fm_generate``): one Python call per
        request, not one per token, and no 1 MB logits copy per step.  The arithmetic is the same
        ``fm_forward`` the Python loop would call.  Each ``times`` entry is the C forward time of one decode
        step; the earlier Python loop also counted its argmax (29 us), so the two spans differ by that much."""
        if self._experts is None:
            raise RuntimeError("qwen4moe_c: no routed-expert hook is set (set_experts_hook)")
        ids = [int(v) for v in ids]
        n = int(n)
        if not ids:
            raise ValueError("qwen4moe_c: no token ids")
        if n < 1:
            raise ValueError("qwen4moe_c: n must be at least 1")
        self.reset()
        if len(ids) + n - 1 > self.ctx:
            raise OverflowError("qwen4moe_c: %d tokens with context %d" % (len(ids) + n - 1, self.ctx))
        arr = np.ascontiguousarray(np.array(ids, dtype=np.int32))
        out = np.empty(n, np.int32)
        times = np.empty(n - 1, np.float64)
        t_prompt = ctypes.c_double(0.0)
        r = lib().fm_generate(self.m, arr.ctypes.data, len(ids), n, out.ctypes.data, ctypes.byref(t_prompt),
                              times.ctypes.data if n > 1 else None)
        if r != 0:
            raise RuntimeError("qwen4moe_c: generate failed (%s)"
                               % {-1: "bad arguments or context", -2: "expert hook failed",
                                  -3: "dense hook failed"}.get(r, r))
        return out.tolist(), float(t_prompt.value), times.tolist()

    # ---- the MTP head's drafts and the checked window
    def streams(self, r0, nr):
        """Rows [r0, r0 + nr) of the streams after the last layer of the last forward [nr, 4 * 2048] (the MTP
        head's input)."""
        out = np.empty((nr, self.HH), np.float32)
        if lib().fm_streams(self.m, int(r0), int(nr), out.ctypes.data) != 0:
            raise RuntimeError("qwen4moe_c: no such stream rows")
        return out

    def ckpt(self, on):
        """Checked windows: each forward of 2 .. 4 tokens then keeps its early rows' recurrent state."""
        if lib().fm_ckpt(self.m, 1 if on else 0) != 0:
            raise RuntimeError("qwen4moe_c: checkpoint buffers could not be allocated")

    def mtp(self, hc, ids, pos):
        """The head on the rows hc (the main streams at positions pos ..; None: its own last streams, one row) with
        the tokens ids at pos + 1; returns its draft token id."""
        arr = np.ascontiguousarray(np.array(ids, dtype=np.int32))
        ptr = None
        if hc is not None:
            hc = np.ascontiguousarray(hc, np.float32)
            ptr = hc.ctypes.data
        d = lib().fm_mtp(self.m, len(arr), ptr, arr.ctypes.data, int(pos), None)
        if d < 0:
            raise RuntimeError("qwen4moe_c: MTP head call failed")
        return d

    def prefill_mtp(self, ids):
        """Read ids from a reset state, writing the head's rows for them as it goes; returns the last logits and
        the pending head input (the last position's streams)."""
        ids = [int(v) for v in ids]
        if not ids:
            raise ValueError("qwen4moe_c: prefill needs at least one token")
        L = lib()
        self.reset()
        pending, lg = None, None
        for i in range(0, len(ids), PROMPT_CHUNK):
            c = ids[i:i + PROMPT_CHUNK]
            if pending is not None:
                self.mtp(pending, [c[0]], i - 1)
            last = i + len(c) == len(ids)
            arr = np.ascontiguousarray(np.array(c, dtype=np.int32))
            lg = np.empty((1, self.V), np.float32)
            r = L.fm_forward(self.m, len(c), arr.ctypes.data, 0 if last else -1, lg.ctypes.data if last else None)
            if r != 0:
                raise RuntimeError("qwen4moe_c: forward failed (%s)"
                                   % {-2: "expert hook failed", -3: "dense hook failed"}.get(r, r))
            H = self.streams(0, len(c))
            if len(c) > 1:
                self.mtp(H[:-1], c[1:], i)
            pending = H[-1:].copy()
        assert lg is not None                  # the guard above refused an empty list
        return lg[-1], pending

    def generate_spec(self, ids, n, k=2):
        """Greedy with MTP drafts: the tokens equal ``generate``'s (the main model's argmax decides each one).

        Each pass drafts k tokens with the head, checks k + 1 tokens in one forward (``fm_forward`` with every
        row's logits) and keeps the accepted prefix (``fm_rollback``).  Returns
        (tokens, prompt seconds, per-token seconds, stats).  ``stats`` counts the passes, the drafts and the
        accepted ones, and splits the time into draft, verify and rollback seconds.  Each pass drafts only what
        the reply still needs, so the model's state is left after the last token, as ``generate`` leaves it."""
        if not self.has_mtp:
            raise RuntimeError("qwen4moe_c: no MTP head is loaded (pass mtp= or set KINDI_MTP_FILE)")
        if self._experts is None:
            raise RuntimeError("qwen4moe_c: no routed-expert hook is set (set_experts_hook)")
        ids = [int(v) for v in ids]
        n = int(n)
        if not ids or n < 1:
            raise ValueError("qwen4moe_c: no token ids or n < 1")
        if len(ids) + n - 1 + k > self.ctx:
            raise OverflowError("qwen4moe_c: %d tokens with context %d" % (len(ids) + n - 1 + k, self.ctx))
        L = lib()
        t0 = time.time()
        lg, Hrows = self.prefill_mtp(ids)
        first = int(lg.argmax())
        t_prompt = time.time() - t0
        out, times = [first], []
        stats = {"passes": 0, "drafted": 0, "accepted": 0, "draft_s": 0.0, "verify_s": 0.0, "rollback_s": 0.0}
        if n <= 1:
            return out, t_prompt, times, stats
        self.ckpt(True)
        try:
            q0, Hids, t, P = len(ids) - 1, [first], first, len(ids)
            while len(out) < n:
                t1 = time.time()
                kk = min(k, n - len(out) - 1)           # the check's first row already gives one token
                drafts = [self.mtp(Hrows, Hids, q0)] if kk else []
                for j in range(1, kk):
                    drafts.append(self.mtp(None, [drafts[-1]], P + j - 1))
                t2 = time.time()
                win = np.ascontiguousarray(np.array([t] + drafts, dtype=np.int32))
                lgw = np.empty((len(win), self.V), np.float32)
                r = L.fm_forward(self.m, len(win), win.ctypes.data, 1, lgw.ctypes.data)
                if r != 0:
                    raise RuntimeError("qwen4moe_c: verify failed (%s)"
                                       % {-2: "expert hook failed", -3: "dense hook failed"}.get(r, r))
                H = self.streams(0, len(win))
                a = 0
                while a < kk and int(lgw[a].argmax()) == drafts[a]:
                    a += 1
                new = drafts[:a] + [int(lgw[a].argmax())]
                t3 = time.time()
                if L.fm_rollback(self.m, len(win), 1 + a) != 0:
                    raise RuntimeError("qwen4moe_c: rollback failed")
                t4 = time.time()
                stats["passes"] += 1
                stats["drafted"] += kk
                stats["accepted"] += a
                stats["draft_s"] += t2 - t1
                stats["verify_s"] += t3 - t2
                stats["rollback_s"] += t4 - t3
                times.extend([(t4 - t1) / len(new)] * len(new))     # a pass's time split over its tokens
                out.extend(new)
                Hrows, Hids, q0, t, P = H[:a + 1].copy(), list(new), P, new[-1], P + a + 1
        finally:
            self.ckpt(False)
        return out, t_prompt, times, stats

    def prof(self):
        """Seconds per phase since the last call (mixers, gdn, attention, router+shared, experts, embed+head, ple)."""
        a = np.zeros(len(PHASES), np.float64)
        lib().fm_prof(self.m, a.ctypes.data)
        return dict(zip(PHASES, a.tolist(), strict=True))

    def stats(self):
        return {"path": "C host", "layers": self.nl, "bytes": self.bytes, "experts": self.experts_name
                if self._experts is not None else None, "dense": self.dense_name,
                "mtp": os.path.basename(self.mtp_path) if self.mtp_path else None, "mtp_bytes": self.mtp_bytes,
                "head": self.head_name,
                "threads": lib().moe_pool_threads()}


class _Weights(object):
    """The tensor table in the shape ArcExperts reads: name -> (mapping, offset, ne, type)."""

    def __init__(self, t):
        self.t = t
