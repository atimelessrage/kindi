"""Prompt cache for a recurrent-hybrid model.

Bonsai's Gated-DeltaNet layers carry a recurrent state that cannot be rewound, so prefix reuse works on checkpoints:
  * checkpoints: the GDN state is copied to host RAM every `checkpoint_every` tokens and at the end of each prompt;
    a request resumes from the last checkpoint at or before its first differing token (the attention K/V cache is
    position-indexed and stays valid for any prefix);
  * parked conversations: when a request is unrelated to the active conversation (shares < 50 % of it), the active
    one - tokens, checkpoints, end state and K/V - is moved to host RAM (`park_max` kept) and resumed when its next
    turn arrives (agents alternate between their main prompt and side prompts). The shared-prefix rows of parked
    conversations are parked as content-keyed blocks stored once and refcounted: sessions that share a long opening
    hold its K/V ~once, not once each;
  * saved openings: when two requests share >= `prefix_min` tokens and then differ, the full state at that checkpoint
    is written to disk (`prefix_max` kept, least recently used dropped), so the next session that starts the same way
    (same system prompt and tools) loads it in a fraction of a second, also after a restart;
  * saved turns (0.6.0): on the dense Runner path, after each request the state at the end of the turn is written to
    disk in the background (`turn_keep` conversations, `turn_disk_mb` of disk), so that after a restart a conversation
    resumes where its last turn ended. Served backends keep their own in-memory prompt state but do not have a turns
    snapshot yet. Writes go through a bounded queue (`Turns.MAX_QUEUED`), and `close()` drains queued captures and
    waits for the writer, so the newest turn is not the one a shutdown loses. K/V rows are stored in blocks shared by
    the turns of one conversation: a turn writes only its new rows.
All of it is exact: resuming gives the same tokens as reading the prompt from scratch."""
import collections
import contextlib
import functools
import hashlib
import json
import os
import shutil
import stat
import threading
import time
import uuid
from typing import Any

import numpy as np

from . import statefile
from .jsonio import load_json
from .slots import engine_guard

cp: Any = None
try:
    import cupy
    cp = cupy
except ImportError:               # the CPU engine (no VRAM checkpoint slot)
    pass


_CACHE_THREAD_LOCK = threading.RLock()


class CacheLockError(OSError):
    """The cache lock file could not be opened or locked (the cache data was not read)."""


@contextlib.contextmanager
def _cache_lock(root):
    """Serialize cache read-modify-write/write operations across threads and processes.

    The cache has no engine lock around its directory swaps: two `kindi serve`/`kindi chat`
    processes sharing a state_dir could remove each other's fixed-name `.tmp`/`.old` paths. The
    file lock is next to the cache root; the process RLock keeps two stores in one process from
    opening two descriptors for the same lock. It is intentionally best-effort at startup: a
    cache that cannot lock is disabled by the caller's existing save-failure path, not by the
    serving path.
    """
    with _CACHE_THREAD_LOCK:
        try:
            fd = os.open(os.fspath(root) + ".writer.lock", os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as e:
            raise CacheLockError("could not open the cache lock: %s" % e) from e
        try:
            try:
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\0")
                statefile.lock_fd(fd)
            except OSError as e:
                raise CacheLockError("could not lock the cache: %s" % e) from e
            yield
        finally:
            statefile.unlock_fd(fd)
            os.close(fd)


def _private_dir(path):
    """Create a cache directory that only this user can enter.

    Saved openings, saved turns and the saved-session disk tier hold prompt tokens and K/V
    state.  The session store already uses 0700 directories and 0600 files; the caches used the
    process umask, which is 0755 on a common POSIX host.  Windows ignores these mode bits; its
    profile ACL protects the default state directory instead.
    """
    os.makedirs(path, mode=0o700, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass
    return path


def _private_file(path):
    """Best-effort 0600 on a cache file; the 0700 parent is the real access boundary."""
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _cache_mutating(fn):
    @functools.wraps(fn)
    def locked(self, *args, **kwargs):
        with _cache_lock(self.root):
            return fn(self, *args, **kwargs)
    return locked


def _host(a):
    """a host (NumPy) copy of an engine array: CuPy on the GPU engines, NumPy on the CPU engine"""
    return a.get() if hasattr(a, "get") else np.array(a)


# pinned checkpoint copies: on by default under the Windows WDDM driver, in WSL2 (/dev/dxg) and native (os.name nt)
# - WDDM copies pageable memory slowly: first token 1.52 -> 0.98 s on a GTX 1070, issue #4; on Linux they gave no
# gain (RTX 3060, 19 MB: 6.2 vs 6.9 ms)
_WDDM = os.path.exists("/dev/dxg") or os.name == "nt"
PINNED = os.environ.get("KINDI_CKPT_PINNED", "1" if _WDDM else "0") == "1"
# Copies that asked for pinned memory and did not get it (pool full, pool absent). The fallback keeps
# serving, but silently: a host whose checkpoints are all pageable looks exactly like a fast one until
# the first token is timed. /metrics reads this.
PINNED_FALLBACKS = 0
_PINNED_LOCK = threading.Lock()


def pinned_fallbacks():
    """How many checkpoint copies fell back to pageable host memory."""
    return PINNED_FALLBACKS


def _note_pinned_fallback():
    """Count a pageable fallback atomically; slot threads can copy at the same time."""
    global PINNED_FALLBACKS
    with _PINNED_LOCK:
        PINNED_FALLBACKS += 1


def _host_ckpt(a):
    """a checkpoint's host copy of a GPU array, in pinned (page-locked) memory (KINDI_CKPT_PINNED=1), else a plain
    NumPy array"""
    if not PINNED or cp is None or not isinstance(a, cp.ndarray):
        return _host(a)
    try:
        mem = cp.cuda.alloc_pinned_memory(a.nbytes)
    except Exception:  # noqa: BLE001 - no pinned memory left: a plain copy
        _note_pinned_fallback()
        return _host(a)
    h = np.frombuffer(mem, dtype=a.dtype, count=a.size).reshape(a.shape)   # (h keeps mem alive)
    a.get(out=h)
    return h


# state copies on a side stream into pinned buffers (KINDI_CKPT_STREAM=1; default on with decode slots): the copy of
# one slot's checkpoint or turn no longer holds the stream of the other slots' passes. The host thread waits for its
# own copy; a non-blocking stream does not wait for the legacy default stream, so the copy is ordered after the work
# queued before it by an event.
_sv = os.environ.get("KINDI_CKPT_STREAM", "")
STREAM = _sv == "1" or (_sv == "" and (os.environ.get("KINDI_SLOTS", "1") or "1") not in ("0", "1"))
_SIDE: dict = {}


def _side(card):
    st = _SIDE.get(card)
    if st is None:
        with cp.cuda.Device(card):
            st = _SIDE[card] = cp.cuda.Stream(non_blocking=True)
    return st


def _pinned(nbytes):
    try:
        mem = cp.cuda.alloc_pinned_memory(max(int(nbytes), 1))
    except Exception:  # noqa: BLE001 - no pinned memory left
        _note_pinned_fallback()
        return None
    return np.frombuffer(mem, dtype=np.uint8, count=int(nbytes))   # (keeps mem alive)


def _parts(a, lo=0, hi=None):
    """[(card, cupy array to copy)] and the host shape of a, in _host's format, or None (not handled here)"""
    if isinstance(a, cp.ndarray):
        return [(a.device.id, a[lo:hi] if hi is not None else a)], None
    parts = getattr(a, "parts", None)
    if not parts:
        return None, None
    if not getattr(a, "rows", False):
        return [(c, x) for c, x in parts], "flat"
    if len(parts) != 1:                       # a multi-card K/V block: the rows interleave the cards (host copy)
        return None, None
    c, x = parts[0]
    hi = (x.shape[0] if a.p is None else a.p) if hi is None else hi
    return [(c, x[lo:hi])], "rows"


def _host_many(arrs, lo=0, hi=None):
    """host copies of arrs (CuPy arrays or tp.Dist views; with lo/hi: rows lo .. hi of K/V blocks), in the format of
    _host: the side-stream pinned copies when STREAM is on, else plain copies"""
    if cp is None or not STREAM:
        return [_host_rows(a, lo, hi) if hi is not None else _host(a) for a in arrs]
    plan: list = []
    out: list = [None] * len(arrs)
    for i, a in enumerate(arrs):
        ps, kind = _parts(a, lo, hi)
        if ps is None or not all(x.flags.c_contiguous for _, x in ps):
            out[i] = _host_rows(a, lo, hi) if hi is not None else _host(a)
            continue
        plan.append((i, ps, kind))
    if not plan:
        return out
    cards = sorted(set(c for _, ps, _ in plan for c, _ in ps))
    for c in cards:                           # the side stream starts after the work queued so far
        with cp.cuda.Device(c):
            ev = cp.cuda.Event(disable_timing=True)
            ev.record(cp.cuda.Stream.null)
            _side(c).wait_event(ev)
    bufs = []
    for i, ps, kind in plan:
        tot = sum(int(x.nbytes) for _, x in ps)
        buf = _pinned(tot)
        if buf is None:
            out[i] = _host_rows(arrs[i], lo, hi) if hi is not None else _host(arrs[i])
            continue
        o = 0
        for c, x in ps:
            with cp.cuda.Device(c):
                dst = buf[o:o + x.nbytes].view(x.dtype).reshape(x.shape)
                x.get(stream=_side(c), out=dst)
            o += int(x.nbytes)
        bufs.append((i, ps, kind, buf))
    for c in cards:
        _side(c).synchronize()
    for i, ps, kind, buf in bufs:
        if kind is None:                      # a CuPy array: its own shape and type
            x = ps[0][1]
            out[i] = buf.view(x.dtype).reshape(x.shape)
        elif kind == "flat":
            out[i] = buf
        else:
            x = ps[0][1]
            out[i] = buf.reshape(x.shape[0], -1)
    return out


def _host_state(Ms, Cs):
    h = _host_many(list(Ms) + list(Cs))
    return h[:len(Ms)], h[len(Ms):]


def _iter_state(st):
    """(Ms, Cs) of a checkpoint `Runner.ckpt` holds: a plain tuple, or the VRAM slot's `_State`.

    `_State` is not subscriptable on purpose (it holds one pinned buffer, not a list of arrays): iterating it
    finishes the slot's host copy first, so the arrays returned here are complete. A checkpoint the slot dropped
    raises KeyError, which the caller treats like any other unusable state.
    """
    return (st[0], st[1]) if isinstance(st, tuple) else tuple(st)


def _turn_state(st):
    """True when `st` is a state `Turns.capture` can take: a (Ms, Cs) tuple, or the VRAM slot's `_State`.

    A predicate only: `hasattr` looks `__iter__` up without calling it, so checking a `_State` here does not
    complete the slot's host copy. `_iter_state` is the action that does.

    The VRAM slot stores `_State` in `Runner.ckpt`, so a check for `tuple` alone silently discarded the one
    checkpoint a saved turn needs - the boundary checkpoint - and saved the reply's end instead.
    """
    return st is not None and hasattr(st, "__iter__")


def _to_dev(dst, pos, src):
    """dst[:pos] = src[:pos] (a parked K/V block back into the engine), in place. A plain CuPy assignment from a
    host array first makes a temporary device copy, and on a full card there is no room for it (GTX 1080, 27B at
    65,536 context: out of memory while a 41,873-token conversation was brought back).

    The whole prefix is the resume unit: the parked rows belong to this conversation and the rows already in
    the engine belong to whichever sequence ran last, so a suffix delta could mix two sequences."""
    s = np.ascontiguousarray(src[:pos])
    if hasattr(dst, "set") and not hasattr(dst, "parts") and not isinstance(dst, np.ndarray):
        dst[:pos].set(s)                     # CuPy
    else:
        dst[:pos] = s                        # NumPy (CPU engine) or tp.Dist (copies in place itself)


def _set_host(dst, h):
    """dst[...] = h in place: CuPy .set on the GPU engines, np.copyto on the CPU engine (whose arrays the C code
    holds by address, so they must not be replaced)"""
    if hasattr(dst, "set") and not isinstance(dst, np.ndarray):
        dst.set(h)
    else:
        np.copyto(dst, h)


def _state_restored(eng, n=None):
    """Tell an engine that its host state arrays were just replaced from a checkpoint/opening/turn.

    The Arc engine keeps its recurrent M/conv state on the device under the default gates/delta
    path, so copying the host arrays is not enough: its `state_restored` uploads them before the
    next token.  ``n`` is the restored prefix length, which lets it upload only that prefix and
    clamp its high-water mark; the hook takes that length as its only argument.  The CPU and CUDA
    engines have no such hook and are unchanged.
    """
    hook = getattr(eng, "state_restored", None)
    if hook is not None:
        hook(n) if n is not None else hook()


def _is_oom(exc):
    """True for an allocation failure, without importing CuPy or torch at this layer.

    Matching the exception name alone missed an allocation failure reported as ``MemoryError``
    (a plain Python allocation) or by a boundary that marks its own error.  A marker attribute
    lets such a boundary declare an OOM without teaching this module every library's class.
    """
    return (isinstance(exc, MemoryError) or bool(getattr(exc, "kindi_oom", False))
            or type(exc).__name__ in ("OutOfMemoryError", "OutOfMemory"))


def _restore_begin(eng):
    """Tell an engine that its host arrays are about to be replaced, so it can capture device state."""
    hook = getattr(eng, "begin_restore", None)
    if hook is not None:
        hook()


def _restore_failed(eng):
    """A restore copy was interrupted; the engine can refuse decode until it is reset."""
    hook = getattr(eng, "restore_failed", None)
    if hook is not None:
        hook()


def _dump_json(path, obj, durable=True):
    """Write ``obj`` as JSON through a temporary file and a rename.

    The startup scan treats an unreadable ``meta.json`` as a damaged entry and drops the whole
    opening, so a crash mid-write must not be able to leave a truncated one: the entry is either
    the old file or the complete new one, never half of each. Same volume, so the rename is atomic.

    `durable=False` is for the recency stamp a cache hit writes back: losing that stamp on a
    power cut is harmless, and fsyncing every cache hit made a read-only restore pay a disk
    flush. Initial entry writes keep the default durable path.
    """
    tmp = "%s.%s.tmp" % (path, uuid.uuid4().hex)
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(obj, handle)
            handle.flush()
            if durable:
                os.fsync(handle.fileno())
        _private_file(tmp)
        os.replace(tmp, path)
        _private_file(path)
    finally:
        if os.path.exists(tmp):                       # a write that died: the old file is still the entry
            os.remove(tmp)


def _fsync_file(path):
    """Flush a completed cache file before its directory swap is published."""
    # A read-only handle cannot be fsynced on Windows; the cache files are ours and writable.
    with open(path, "r+b") as handle:
        os.fsync(handle.fileno())


def _fsync_dir(path):
    """Best-effort directory fsync after a rename (POSIX; Windows has no portable equivalent)."""
    if os.name == "nt":
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _recover_dir_swaps(root):
    """Finish or roll back directory swaps left by a killed writer.

    The old directory is renamed to `<name>.old`, then the complete temporary directory takes
    its place. A crash between those renames leaves only `.old`: it is the last valid entry and
    goes back. A crash after the second rename leaves both: the new directory won and the old
    backup is stale.
    """
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        if not name.endswith(".old"):
            continue
        path = os.path.join(root, name)
        dest = path[:-4]
        try:
            if os.path.exists(dest):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.replace(path, dest)
        except OSError:
            continue


def _replace_dir(tmpd, dest):
    """Swap a complete directory into place without losing the previous one on failure."""
    tmpd, dest = os.fspath(tmpd), os.fspath(dest)
    backup = dest + ".old"
    if os.path.exists(backup):
        shutil.rmtree(backup, ignore_errors=True)
    moved = os.path.exists(dest)
    if moved:
        os.replace(dest, backup)
    try:
        os.replace(tmpd, dest)
    except BaseException:
        if moved and not os.path.exists(dest):
            os.replace(backup, dest)
        raise
    if moved:
        shutil.rmtree(backup, ignore_errors=True)
    _fsync_dir(os.path.dirname(dest))


def _free_device_pool():
    try:
        import cupy
        cupy.get_default_memory_pool().free_all_blocks()
    except Exception:  # noqa: BLE001 - best-effort pool release; no GPU/CuPy may be present
        pass


class _StallWatch(object):
    """K2: while a request is matched against the cache (nothing is read yet, the GPU is idle), every `every` seconds the
    log says what the engine thread is doing, so a stall names its call instead of showing "matching cache" only"""

    def __init__(self, log, what, every=None):
        import threading
        self.log, self.what, self.t0 = log, what, time.time()
        self.every = float(os.environ.get("KINDI_STALL_LOG_S", "30")) if every is None else every
        self.tid, self.done, self.timer = threading.get_ident(), False, None
        if self.every > 0:
            self._arm()

    def _arm(self):
        import threading
        self.timer = threading.Timer(self.every, self._fire)
        self.timer.daemon = True
        self.timer.start()

    def _fire(self):
        if self.done:
            return
        import sys
        import traceback
        fr = sys._current_frames().get(self.tid)
        where = " <- ".join("%s:%d %s" % (os.path.basename(f.filename), f.lineno, f.name)
                            for f in reversed(traceback.extract_stack(fr)[-5:])) if fr is not None else "?"
        self.log("still %s after %.0f s: %s" % (self.what, time.time() - self.t0, where))
        self._arm()

    def stop(self):
        self.done = True
        if self.timer is not None:
            self.timer.cancel()


class Cancelled(Exception):
    """The client disconnected; the engine state is consistent (every processed token is in Runner.tokens)."""


def _lcp(a, b):
    n = min(len(a), len(b))
    L = 0
    while L < n and a[L] == b[L]:
        L += 1
    return L


# Python files whose code decides the arithmetic of the state. Every *.cu/*.c in this package is added
# automatically by _arith_files(), so a new kernel cannot be left out of the fingerprint by accident.
_ARITH_PY = ("engine.py", "tp.py", "chunk.py", "chunk1.py", "tc.py", "tc_turing.py", "spec.py",
             "cpu.py", "layout.py")


def _arith_files(here):
    """Every compiled kernel in the package plus the explicit Python arithmetic files."""
    kernels = sorted(name for name in os.listdir(here) if name.endswith((".cu", ".c")))
    return tuple(kernels) + _ARITH_PY


def engine_fingerprint(eng, cfg):
    """(short hash, description) of everything that changes the engine state for the same tokens: the engine and its
    weight format, the K/V type, the prompt path (chunks, int8 products, tile, attention), the tensor-core and
    speculative settings, the head mode, the adapter and the code of the arithmetic. Saved openings are kept per
    fingerprint: a state made by another engine is never resumed."""
    here = os.path.dirname(os.path.abspath(__file__))
    env = os.environ
    cards = getattr(eng, "cards", None)
    c0 = cards[0] if cards else eng
    chunk = getattr(c0, "chunk", None) or {}
    d = {
        "engine": type(eng).__module__ + "." + type(eng).__name__,
        "cards": len(cards) if cards else 1,
        "weights": "5-trit lane" if getattr(c0, "g5l", False) else ("5-trit" if getattr(c0, "g5", False) else "2-bit"),
        "kv": getattr(eng, "kv", None) or ("q8_0" if cards else "f16"),
        "chunk": int(getattr(eng, "chunk_ok", False)) and int(chunk.get("T", 0)),
        "chunk_q8": bool(chunk.get("q8")),
        "chunk_tc": bool(chunk.get("tc")),
        "chunk_att": env.get("KINDI_CHUNK_ATT", "flash"),
        "chunk_tile": env.get("KINDI_CHUNK_TILE", ""),
        "batch": env.get("KINDI_BATCH", "4"),
        "tc": env.get("KINDI_TC", "0"),
        "tc_tmax": env.get("KINDI_TC_TMAX", ""),
        "fd": env.get("KINDI_FD", "0"),               # split flash-decode attention (tcf.cu)
        "d1": env.get("KINDI_D1", "0"),               # the one-pass RMS fold
        "fd_ch": env.get("KINDI_FD_CH", "512"),       # positions per flash-decode block
        "kexpf": env.get("KINDI_KEXPF", "1"),         # kindi.cu's kexpf in the tc kernels (0: NVRTC's expf)
        "att_tc": env.get("KINDI_ATT_TC", "0"),       # tensor-core prompt attention (tca.cu / tca_turing.cu)
        "tc_turing": env.get("KINDI_TC_TURING", "0"),  # tc.cu / tca.cu built for sm_75 (PR #75)
        "spec": env.get("KINDI_SPEC", "0"),
        "head": cfg.get("head", "exact"),
        "code": {},
    }
    if getattr(c0, "lora_hash", None):              # an adapter (kindi.lora); absent = the same key as before
        d["lora"] = c0.lora_hash
    if getattr(eng, "W", 1) > 1 and getattr(eng, "split_layout", None) is not None:
        d["tp_split"] = eng.split_layout
    if hasattr(eng, "cache_fingerprint"): d["tandem"] = eng.cache_fingerprint()
    for name in _arith_files(here):
        p = os.path.join(here, name)
        if os.path.exists(p):
            d["code"][name] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]
    h = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]
    return h, d


class Openings(object):
    """Saved prompt openings on disk: tokens[:p] and the engine state after them (GDN state + K/V below p)."""

    # Waiting snapshots behind the one write in flight. One slot keeps host RAM bounded while
    # the freshest opening survives a burst of saves; the oldest waiting snapshot is dropped.
    MAX_QUEUED = 1

    def __init__(self, eng, root, keep, log, fingerprint=None, disk_mb=0):
        self.eng, self.root, self.keep, self.log = eng, root, keep, log
        self.fp = fingerprint                     # (hash, description) of the engine; entries of another are ignored
        self.entries = {}
        self._index_lock = threading.RLock()      # views of one engine share this store
        self.limit = max(0, int(disk_mb)) * 2 ** 20   # 0: the count cap is the only cap
        self.save_failures = 0
        self._pending = set()                      # keys whose background write is queued/running
        self._pending_bytes = 0                    # estimated host bytes of those snapshots
        self._pending_lock = threading.Lock()
        self._queue = collections.deque()          # finished snapshots waiting for the writer
        self._busy = False                         # the single writer is writing one snapshot
        self._preparing = 0                        # host snapshots being copied from an engine
        self._cv = threading.Condition()
        self._writer_thread = None
        self._closed = False
        try:
            _private_dir(root)
            # The startup scan removes crash-left `.tmp` directories. A save from another
            # process can be doing the same swap; take the same lock as `save` so a live
            # temp directory cannot be mistaken for a dead one.
            with _cache_lock(root):
                _recover_dir_swaps(root)
                for key in os.listdir(root):
                    d = os.path.join(root, key)
                    if key.endswith(".tmp"):
                        shutil.rmtree(d, ignore_errors=True)   # a save that died mid-write, not an entry
                        continue
                    if key.endswith(".old"):
                        continue       # recovery failed: keep the last valid entry for the next start
                    try:
                        meta = load_json(os.path.join(d, "meta.json"))
                        if self.fp is not None and meta.get("engine") != self.fp[0]:
                            continue                  # made by another engine configuration
                        if meta["p"] < eng.ctx:
                            self.entries[key] = {"p": meta["p"], "used": meta.get("used", 0),
                                                 "tokens": np.load(os.path.join(d, "tokens.npy"), allow_pickle=False),
                                                 "bytes": _dir_bytes(d)}
                    except Exception:  # noqa: BLE001 - a damaged entry is skipped, not fatal
                        continue
                self._gc()
        except OSError as e:
            log("saved openings disabled: %s" % e)
        log("saved openings: %d in %s%s" % (len(self.entries), root,
                                              " (max %d MB)" % (self.limit // 2 ** 20) if self.limit else ""))

    @staticmethod
    def _expected_host_shape(a):
        """The host-copy shape for a destination: NumPy/CuPy arrays have ``shape``; a two-card ``Dist``
        has the concatenated host representation used by ``_host`` and ``save``."""
        shape = getattr(a, "shape", None)
        if shape is not None:
            return tuple(shape)
        parts = getattr(a, "parts", None)
        if parts:
            if getattr(a, "rows", False):
                rows = int(parts[0][1].shape[0]) if parts else 0
                cols = sum(int(np.prod(x.shape[1:])) * np.dtype(x.dtype).itemsize for _, x in parts)
                return (rows, int(cols))
            return (int(sum(x.size for _, x in parts)),)
        return tuple(np.shape(a))

    @staticmethod
    def key_of(tokens):
        return hashlib.sha1(np.asarray(tokens, dtype=np.int32).tobytes()).hexdigest()[:20]

    def has(self, tokens):
        key = self.key_of(tokens)
        with self._pending_lock:
            with self._index_lock:
                return key in self.entries or key in self._pending

    def best(self, T, lo, hi):
        """The longest saved opening with lo < p <= hi that T starts with: (key, p) or None."""
        with self._index_lock:
            items = list(self.entries.items())
        if not items:
            return None
        Ta = np.asarray(T[:hi], dtype=np.int32)
        best = None
        for key, e in items:
            p = e["p"]
            if lo < p <= hi and (best is None or p > best[1]) and np.array_equal(e["tokens"], Ta[:p]):
                best = (key, p)
        return best

    def drop(self, key):
        """Remove one entry and its files after a failed load (shared by all slot views)."""
        with self._index_lock:
            self.entries.pop(key, None)
        with self._pending_lock:
            self._pending.discard(key)
        try:
            with _cache_lock(self.root):
                shutil.rmtree(os.path.join(self.root, key), ignore_errors=True)
        except OSError as e:
            self.log("could not remove saved opening %s: %s" % (key, e))

    def save(self, tokens, Ms, Cs, background=False, eng=None):
        """Save an opening; ``background=True`` moves the disk write off the request thread.

        The host copy is still made before this call returns: the engine continues to
        change the K/V rows, so the snapshot must be taken while the engine is parked.
        The expensive part after that point (np.savez, fsync and the directory swap) runs
        on one long-lived writer thread; at most ``MAX_QUEUED`` snapshots wait behind the
        one in flight, and the oldest waiting snapshot is dropped when the queue is full.
        ``wait`` waits for the queue to drain at shutdown or in a test.
        """
        if background:
            self._save_async(tokens, Ms, Cs, eng)
            return
        try:
            with _cache_lock(self.root):
                self._save_locked(tokens, Ms, Cs, eng)
        except OSError as e:
            # A cache root that cannot be locked is a skipped save, not a request failure.
            self.save_failures += 1
            self.log("could not lock the opening cache: %s" % e)

    def wait(self, timeout=60.0):
        """Wait for queued or copying opening snapshots; True when none remain."""
        end = time.time() + max(0.0, float(timeout))
        with self._cv:
            while (self._queue or self._busy or self._preparing) and time.time() < end:
                self._cv.wait(min(0.05, max(0.0, end - time.time())))
        with self._pending_lock:
            return not self._pending

    def close(self, timeout=60.0):
        """Drain opening snapshots and stop the writer thread (idempotent).

        Closing starts before the wait so a later background save is refused, while a
        snapshot that already reserved its budget is still copied and queued for the
        writer. The writer is a daemon thread that holds this Openings object (and through
        it the engine); stopping it at shutdown releases that reference instead of keeping
        the engine alive for the process lifetime.
        """
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        drained = self.wait(timeout)
        with self._cv:
            thread = self._writer_thread
            self._cv.notify_all()
        if thread is not None and thread is not threading.current_thread():
            thread.join(max(0.0, float(timeout)))
        with self._cv:
            if self._writer_thread is thread and (thread is None or not thread.is_alive()):
                self._writer_thread = None
        return drained and (thread is None or not thread.is_alive())

    def is_copying(self):
        """True while a host snapshot is still copying engine state (shutdown guard)."""
        with self._cv:
            return self._preparing > 0

    def _gc(self):
        """Drop the oldest entries until both the count and byte budgets fit."""
        with self._index_lock:
            dead = []
            while self.entries and (len(self.entries) > self.keep
                                    or (self.limit and sum(e.get("bytes", 0)
                                                           for e in self.entries.values()) > self.limit)):
                old = min(self.entries, key=lambda k: self.entries[k]["used"])
                self.entries.pop(old, None)
                dead.append(old)
        for old in dead:
            shutil.rmtree(os.path.join(self.root, old), ignore_errors=True)

    def _snapshot_need(self, p, Ms, Cs, eng=None):
        """Estimated host bytes of a snapshot: K/V rows plus recurrent state."""
        e = self.eng if eng is None else eng
        try:
            per_row = sum(int(a.nbytes) for a in list(e.Kc) + list(e.Vc)) // max(1, int(e.ctx))
            state_bytes = sum(int(a.nbytes) for a in list(Ms) + list(Cs) if hasattr(a, "nbytes"))
        except (AttributeError, TypeError):
            per_row, state_bytes = 0, 0
        return p * per_row + state_bytes

    def _room_for(self, p, Ms, Cs, eng=None):
        """False when this snapshot plus queued ones would take more than half of free RAM."""
        need = self._snapshot_need(p, Ms, Cs, eng)
        with self._pending_lock:
            pending_bytes = self._pending_bytes
        from . import hostram
        free = hostram.available()
        if free is not None and need + pending_bytes > free // 2:
            self.save_failures += 1
            self.log("could not save an opening: its state and queued writes need %.1f GB of host RAM and %.1f GB is free"
                     % ((need + pending_bytes) / 2 ** 30, free / 2 ** 30))
            return False
        return True

    def _release_pending(self, key, need):
        with self._pending_lock:
            self._pending.discard(key)
            self._pending_bytes = max(0, self._pending_bytes - need)

    def _reserve(self, p, key, Ms, Cs, eng=None):
        """Reserve one pending key and its estimated host bytes, or return None when it cannot fit."""
        from . import hostram
        need = self._snapshot_need(p, Ms, Cs, eng)
        with self._pending_lock:
            with self._index_lock:
                duplicate = key in self.entries or key in self._pending
            if self.keep <= 0 or duplicate:
                return None
            free = hostram.available()
            if free is not None and need + self._pending_bytes > free // 2:
                self.save_failures += 1
                self.log("could not save an opening: its state and queued writes need %.1f GB of host RAM and %.1f GB is free"
                         % ((need + self._pending_bytes) / 2 ** 30, free / 2 ** 30))
                return None
            self._pending.add(key)
            self._pending_bytes += need
            return need

    def _host_arrays(self, p, Ms, Cs, eng=None):
        """Take the host snapshot while the engine is parked; K/V changes after this."""
        e = self.eng if eng is None else eng
        arrs = {}
        for i, m in enumerate(Ms):
            arrs["M%d" % i] = _host(m)
        for i, c in enumerate(Cs):
            arrs["C%d" % i] = _host(c)
        for i in range(len(e.Kc)):
            arrs["K%d" % i] = _host(e.Kc[i][:p])
            arrs["V%d" % i] = _host(e.Vc[i][:p])
        return arrs

    def _write_arrays(self, p, key, toks, arrs, t0):
        """Write one completed snapshot. The caller holds the cache lock."""
        d = os.path.join(self.root, key)
        tmpd = d + ".tmp"          # written aside, then renamed: a crash cannot leave a half-written entry
        try:
            shutil.rmtree(tmpd, ignore_errors=True)
            _private_dir(tmpd)
            state_path = os.path.join(tmpd, "state.npz")
            np.savez(state_path, **arrs)
            _private_file(state_path)
            _fsync_file(state_path)
            tokens_path = os.path.join(tmpd, "tokens.npy")
            np.save(tokens_path, toks)
            _private_file(tokens_path)
            _fsync_file(tokens_path)
            now = time.time()
            nbytes = _dir_bytes(tmpd)
            if self.limit and nbytes > self.limit:
                self.log("opening of %d tokens needs %d MB, over the %d MB opening budget"
                         % (p, nbytes // 2 ** 20, self.limit // 2 ** 20))
                shutil.rmtree(tmpd, ignore_errors=True)
                return
            meta = {"p": p, "used": now, "created": now, "bytes": nbytes}
            if self.fp is not None:
                meta["engine"], meta["engine_config"] = self.fp
            _dump_json(os.path.join(tmpd, "meta.json"), meta)
            _replace_dir(tmpd, d)
            with self._index_lock:
                self.entries[key] = {"p": p, "used": now, "tokens": toks, "bytes": nbytes}
            self._gc()
            self.log("saved an opening of %d tokens (%.1fs)" % (p, time.time() - t0))
        except Exception as e:  # noqa: BLE001 - a full disk must not break serving
            self.save_failures += 1
            self.log("could not save an opening: %s" % e)
            shutil.rmtree(tmpd, ignore_errors=True)

    def _save_locked(self, tokens, Ms, Cs, eng=None):
        p, key = len(tokens), self.key_of(tokens)
        with self._pending_lock:
            with self._index_lock:
                duplicate = key in self.entries or key in self._pending
        if duplicate or self.keep <= 0 or not self._room_for(p, Ms, Cs, eng):
            return
        t0 = time.time()
        self._write_arrays(p, key, np.asarray(tokens, dtype=np.int32),
                           self._host_arrays(p, Ms, Cs, eng), t0)

    def _save_async(self, tokens, Ms, Cs, eng=None):
        with self._cv:
            if self._closed:
                return
            self._preparing += 1
        try:
            p, key = len(tokens), self.key_of(tokens)
            need = self._reserve(p, key, Ms, Cs, eng)
            if need is None:
                return
            try:
                toks = np.asarray(tokens, dtype=np.int32)
                arrs = self._host_arrays(p, Ms, Cs, eng)
            except BaseException as e:
                self._release_pending(key, need)
                self.save_failures += 1
                self.log("could not save an opening: host snapshot failed: %s" % e)
                raise
            job = {"p": p, "key": key, "toks": toks, "arrs": arrs, "t0": time.time(), "need": need}
            dropped = None
            with self._cv:
                if len(self._queue) >= self.MAX_QUEUED:
                    dropped = self._queue.popleft()
                self._queue.append(job)
                if self._writer_thread is None or not self._writer_thread.is_alive():
                    self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True,
                                                           name="kindi-opening-writer")
                    self._writer_thread.start()
                self._cv.notify_all()
            if dropped is not None:
                self._release_pending(dropped["key"], dropped["need"])
                self.save_failures += 1
                self.log("opening writes fell behind; dropped the oldest queued opening of %d tokens" % dropped["p"])
        finally:
            with self._cv:
                self._preparing -= 1
                self._cv.notify_all()

    def _writer_loop(self):
        while True:
            with self._cv:
                # Stay alive while an admitted host snapshot is still copying: close() sets
                # `_closed` before that snapshot reaches `_queue`, and it must not be stranded.
                while not self._queue and (not self._closed or self._preparing):
                    self._cv.wait()
                if not self._queue and self._closed:
                    return
                job = self._queue.popleft()
                self._busy = True
            try:
                try:
                    with _cache_lock(self.root):
                        with self._index_lock:
                            duplicate = job["key"] in self.entries
                        if not duplicate:
                            self._write_arrays(job["p"], job["key"], job["toks"], job["arrs"], job["t0"])
                except OSError as e:
                    self.save_failures += 1
                    self.log("could not lock the opening cache: %s" % e)
            finally:
                with self._pending_lock:
                    self._pending.discard(job["key"])
                    self._pending_bytes = max(0, self._pending_bytes - job["need"])
                with self._cv:
                    self._busy = False
                    self._cv.notify_all()
                job = None                  # release the finished snapshot before waiting for the next one

    def load(self, key, eng=None):
        """Read one opening under the cache lock, then restore its engine state under the slot
        barrier.  Releasing the cache lock before waiting for a slot pass keeps disk cache
        reads, saves and GC moving while another slot is mid-pass."""
        t0 = time.time()
        eng = self.eng if eng is None else eng
        with _cache_lock(self.root):
            d, p, meta, Ms, Cs, Ks, Vs = self._read_locked(key, eng)
        with engine_guard(eng):
            _restore_begin(eng)
            try:
                for a, h in zip(eng.M, Ms, strict=False):
                    _set_host(a, h)
                for a, h in zip(eng.conv, Cs, strict=False):
                    _set_host(a, h)
                for i in range(len(eng.Kc)):
                    _to_dev(eng.Kc[i], p, Ks[i])
                    _to_dev(eng.Vc[i], p, Vs[i])
            except BaseException:
                _restore_failed(eng)
                raise
            _state_restored(eng, p)
            if hasattr(eng, "kv_changed"):
                eng.kv_changed()
        with self._index_lock:
            if key in self.entries:
                self.entries[key]["used"] = time.time()
        try:
            meta["used"] = time.time()
            with _cache_lock(self.root):
                _dump_json(os.path.join(d, "meta.json"), meta, durable=False)
        except OSError:  # the lock file cannot be opened: the entry is already usable
            pass
        except Exception:  # noqa: BLE001 - the stamp is best-effort; the entry is already usable
            pass
        self.log("loaded a saved opening of %d tokens (%.1fs)" % (p, time.time() - t0))
        return p, Ms, Cs

    def _read_locked(self, key, eng):
        d = os.path.join(self.root, key)
        p = self.entries[key]["p"]
        if not isinstance(p, int) or isinstance(p, bool) or not 0 <= p < eng.ctx:
            raise ValueError("saved opening %s has invalid prefix length %r" % (key, p))
        meta = load_json(os.path.join(d, "meta.json"))
        if not isinstance(meta, dict):
            raise ValueError("saved opening %s has invalid metadata" % key)
        if self.fp is not None and meta.get("engine") != self.fp[0]:
            raise ValueError("saved opening %s was made by another engine" % key)
        if meta.get("p") != p:
            raise ValueError("saved opening %s metadata prefix length does not match its entry" % key)
        with np.load(os.path.join(d, "state.npz"), allow_pickle=False) as z:
            expected_keys = set(["M%d" % i for i in range(len(eng.M))]
                                + ["C%d" % i for i in range(len(eng.conv))]
                                + ["K%d" % i for i in range(len(eng.Kc))]
                                + ["V%d" % i for i in range(len(eng.Vc))])
            if set(z.files) != expected_keys:
                raise ValueError("saved opening %s has state keys %s, expected %s"
                                 % (key, sorted(z.files), sorted(expected_keys)))
            Ms = [z["M%d" % i] for i in range(len(eng.M))]
            Cs = [z["C%d" % i] for i in range(len(eng.conv))]
            Ks = [z["K%d" % i] for i in range(len(eng.Kc))]
            Vs = [z["V%d" % i] for i in range(len(eng.Vc))]
        for label, dsts, srcs in (("M", eng.M, Ms), ("C", eng.conv, Cs)):
            for i, (a, h) in enumerate(zip(dsts, srcs, strict=False)):
                expected_shape = self._expected_host_shape(a)
                if tuple(h.shape) != expected_shape:
                    raise ValueError("saved opening %s %s%d shape %s does not match engine shape %s"
                                     % (key, label, i, tuple(h.shape), expected_shape))
                dst_dtype = getattr(a, "dtype", None)
                if dst_dtype is not None and not hasattr(a, "parts") and h.dtype != np.dtype(dst_dtype):
                    raise ValueError("saved opening %s %s%d dtype %s does not match engine dtype %s"
                                     % (key, label, i, h.dtype, np.dtype(dst_dtype)))
        for label, dsts, srcs in (("K", eng.Kc, Ks), ("V", eng.Vc, Vs)):
            for i, (a, h) in enumerate(zip(dsts, srcs, strict=False)):
                expected_shape = (p,) + self._expected_host_shape(a)[1:]
                if tuple(h.shape) != expected_shape:
                    raise ValueError("saved opening %s %s%d shape %s does not match engine prefix shape %s"
                                     % (key, label, i, tuple(h.shape), expected_shape))
        return d, p, meta, Ms, Cs, Ks, Vs


def _kv_block_keys(T, B=1024):
    """The key of every full K/V block of a conversation: the hash of all tokens up to the block's end.

    A K/V row depends on every earlier token, so two conversations whose tokens agree on a block
    hold identical rows there - the blocks are shareable, refcounted, and never copied twice.
    """
    T = np.asarray(T, dtype=np.int32)
    h, out = hashlib.sha1(), []
    for i in range(len(T) // B):
        h.update(T[i * B:(i + 1) * B].tobytes())
        out.append(h.copy().hexdigest()[:24])
    return out


def _host_rows(a, lo, hi):
    """host copy of rows [lo, hi) of a K/V cache array. A multi-card cache (tp.Dist) gives only [:hi]: copy that
    and cut it on the host."""
    if lo == 0 or isinstance(a, np.ndarray) or hasattr(a, "get"):
        return _host(a[lo:hi]) if lo else _host(a[:hi])
    return np.asarray(_host(a[:hi]))[lo:hi]


def _regular_size(path):
    """st_size of a regular file, or None: a symlink, directory or missing entry is not cached state."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return st.st_size if stat.S_ISREG(st.st_mode) else None


def _dir_bytes(d):
    """Regular files only: `os.path.getsize` follows a symlink, so a planted link or a subdirectory in a turn
    directory used to be counted as its state and could inflate the eviction accounting (N-9, 18:56 report)."""
    tot = 0
    for name in os.listdir(d):
        n = _regular_size(os.path.join(d, name))
        if n is not None:
            tot += n
    return tot


class Turns(object):
    """Saved conversation turns on disk (0.6.0): the state at the end of each turn (tokens, recurrent state, K/V), so
    that a restart resumes a conversation where its last turn ended, not at its saved opening.

    The copy from the engine is made on the engine thread right after the request (the state and the new K/V rows
    only); the disk writes run on one background thread through a bounded queue (`MAX_QUEUED`, oldest dropped
    first), so the next request does not wait for the disk and a second turn no longer replaces the first. K/V rows are
    stored in blocks of B tokens, keyed by the hash of every token up to the block's end (a K/V row depends on all
    the tokens before it): the turns of one conversation share their blocks, and a turn writes only the blocks that
    are new plus its tail. A new turn replaces the older turns of the same conversation. At most `keep` conversations
    and `disk_mb` of disk are kept; the least recently used goes first."""
    B = 1024
    # How many finished turns may wait for the writer. One slot used to be the whole queue, so a
    # capture that arrived while a write was in flight replaced the previous turn (and its entry):
    # under back-to-back requests - an agent loop - the turn a client most wants to resume was the
    # one dropped. A turn is one request's K/V + state, so the bound keeps host RAM finite.
    MAX_QUEUED = 4

    def __init__(self, eng, root, keep, disk_mb, log, fingerprint=None):
        self.eng, self.root, self.keep, self.log = eng, root, int(keep), log
        self.limit = int(disk_mb) * 2 ** 20
        self.fp = fingerprint
        self.on = self.keep > 0 and self.limit > 0
        self.entries = {}                  # key -> {"p", "used", "tokens", "blocks", "bytes"}
        self.blocks = {}                   # block key -> bytes on disk
        self.cv = threading.Condition()
        self.jobs, self.busy = collections.deque(), False    # oldest first; see _enqueue
        self.save_failures = 0               # a full disk skips the turn; /metrics must show how often
        self._closed = False
        self._writer_thread = None
        if not self.on:
            return
        try:
            _private_dir(root)
            _private_dir(os.path.join(root, "blocks"))
            _private_dir(os.path.join(root, "turns"))
            # A live writer's `.tmp` directory is not a crash leftover. The writer holds
            # this lock for each `_write`; taking it here also makes the initial index a
            # consistent snapshot of blocks and turns.
            with _cache_lock(root):
                _recover_dir_swaps(os.path.join(root, "turns"))
                for name in os.listdir(os.path.join(root, "blocks")):
                    if name.endswith(".npz"):
                        n = _regular_size(os.path.join(root, "blocks", name))
                        if n is not None:
                            self.blocks[name[:-4]] = n
                for key in os.listdir(os.path.join(root, "turns")):
                    d = os.path.join(root, "turns", key)
                    if key.endswith(".tmp"):        # a write that died (full disk, killed process): not a turn
                        shutil.rmtree(d, ignore_errors=True)
                        continue
                    if key.endswith(".old"):        # recovery failed: retry on the next start, do not load as a turn
                        continue
                    try:
                        meta = load_json(os.path.join(d, "meta.json"))
                        if self.fp is not None and meta.get("engine") != self.fp[0]:
                            continue
                        tokens = np.load(os.path.join(d, "tokens.npy"), allow_pickle=False)
                        blocks = meta.get("blocks", [])
                        self._validate_saved_turn(key, meta["p"], tokens, blocks)
                        if any(b not in self.blocks for b in blocks):
                            continue
                        self.entries[key] = {"p": meta["p"], "used": meta.get("used", 0), "blocks": blocks,
                                             "tokens": tokens, "bytes": _dir_bytes(d)}
                    except Exception:  # noqa: BLE001 - a damaged or half-written entry is skipped
                        continue
        except OSError as e:
            log("saved turns disabled: %s" % e)
            self.on = False
            return
        self._gc()
        self._writer_thread = threading.Thread(target=self._writer, daemon=True, name="kindi-turn-writer")
        self._writer_thread.start()
        log("saved turns: %d in %s (keep %d, %d MB of disk)" % (len(self.entries), root, self.keep,
                                                                  self.limit // 2 ** 20))

    @staticmethod
    def key_of(tokens):
        return hashlib.sha1(np.asarray(tokens, dtype=np.int32).tobytes()).hexdigest()[:20]

    def _block_keys(self, T):
        return _kv_block_keys(T, self.B)

    def _validate_saved_turn(self, key, p, tokens, blocks, eng=None):
        """A turn's block list must be the content keys of its own token prefix.

        ``meta['blocks']`` is untrusted on restart: a damaged or edited index could name a valid
        block from another turn, and the K/V restore would then silently use the wrong attention
        state.  The writer derives the list with `_kv_block_keys`, so a valid turn passes without
        a rewrite; a mismatch is dropped by `Runner` and the prompt is read from scratch.
        """
        e = self.eng if eng is None else eng
        if not isinstance(p, int) or isinstance(p, bool) or not 0 < p < int(e.ctx):
            raise ValueError("saved turn %s has invalid length %r" % (key, p))
        T = np.asarray(tokens)
        if T.ndim != 1 or T.shape[0] != p or not np.issubdtype(T.dtype, np.integer):
            raise ValueError("saved turn %s tokens must be %d integers, got shape %s dtype %s"
                             % (key, p, tuple(T.shape), T.dtype))
        if not isinstance(blocks, list) or any(not isinstance(b, str) for b in blocks):
            raise ValueError("saved turn %s blocks must be a list of strings" % key)
        if len(blocks) != len(set(blocks)):
            raise ValueError("saved turn %s has duplicate block keys" % key)
        expected = self._block_keys(T)
        if list(blocks) != expected:
            raise ValueError("saved turn %s blocks do not match its tokens" % key)

    # ---- the engine thread
    def capture(self, tokens, state=None, eng=None):
        """copy the engine state after `tokens` to host memory and queue the disk write (returns at once; True
        queued, False skipped because the copy would not fit in half the free host RAM).
        state: (Ms, Cs) host copies of the recurrent state after `tokens` (a checkpoint), else the engine's current
        state is taken (then `tokens` must be all the engine has read). The K/V rows below len(tokens) are read from
        the engine either way: they do not change when the engine reads more."""
        if not self.on or not tokens or self._closed:
            return
        eng = self.eng if eng is None else eng
        T = np.asarray(tokens, dtype=np.int32)
        p = len(T)
        keys = self._block_keys(T)
        with self.cv:
            have = set(self.blocks)
            for pending in self.jobs:
                have |= set(pending["new_blocks"])
        need = [i for i, k in enumerate(keys) if k not in have]
        # The copy is made at once, so it must fit in host RAM next to everything else: a 73K-token turn with no
        # shared prefix needed about 10 GB and a container with --memory 14g was ended by the kernel (#40). A turn
        # that does not fit in half of the free RAM (hostram.available: the container's room since PR #48) is not saved.
        rows = len(need) * self.B + max(0, p - len(keys) * self.B)
        try:   # every K/V array holds the context's rows (q8_0 too: its scales are part of nbytes)
            per_row = sum(int(a.nbytes) for a in list(eng.Kc) + list(eng.Vc)) // max(1, int(eng.ctx))
        except (AttributeError, TypeError):
            per_row = 0
        # The copy also holds the recurrent state, which was counted as zero: a short turn with a large
        # state could pass the guard and then OOM in `_host_state`/`_iter_state`.
        try:
            if state is None:
                state_bytes = sum(int(a.nbytes) for a in list(eng.M) + list(eng.conv))
            else:
                sizes = getattr(state, "sizes", None)
                if sizes is not None:
                    state_bytes = sum(int(n) for n in sizes)
                else:
                    ms, cs = _iter_state(state)
                    state_bytes = sum(int(a.nbytes) for a in list(ms) + list(cs))
        except (AttributeError, TypeError):
            state_bytes = 0
        need_bytes = rows * per_row + state_bytes
        from kindi import hostram
        free = hostram.available()
        if free is not None and need_bytes > free // 2:
            self.log("saved turns: this turn is not saved: its K/V and recurrent state need %.1f GB of host "
                     "RAM and %.1f GB is free%s"
                     % (need_bytes / 2 ** 30, free / 2 ** 30,
                        " in the container" if hostram._cgroup_limit() else ""))
            return False
        new_blocks = {}
        nk = len(eng.Kc)
        for i in need:
            lo, hi = i * self.B, (i + 1) * self.B
            kv = _host_many(list(eng.Kc) + list(eng.Vc), lo, hi)
            new_blocks[keys[i]] = (kv[:nk], kv[nk:])
        lo = len(keys) * self.B
        tail = None
        if p > lo:
            kv = _host_many(list(eng.Kc) + list(eng.Vc), lo, p)
            tail = (kv[:nk], kv[nk:])
        if state is None:
            state = _host_state(eng.M, eng.conv)
        else:
            ms, cs = _iter_state(state)
            state = ([np.array(m) for m in ms], [np.array(c) for c in cs])
        job = {"tokens": T, "blocks": keys, "new_blocks": new_blocks, "tail": tail, "state": state}
        self._enqueue(job)
        return True                        # False above: skipped for lack of host RAM

    def _enqueue(self, job):
        """Queue a finished turn for the writer; the newest turn is never the one dropped.

        A turn that is still queued keeps its new blocks for this one (they are content-keyed and
        shared, so the newer turn may need them), then the queue is trimmed to MAX_QUEUED by
        dropping the *oldest* turn - the writes fell behind and the freshest conversation is worth
        more than the stalest one."""
        with self.cv:
            if self._closed:
                return
            for older in self.jobs:
                for k, v in older["new_blocks"].items():
                    job["new_blocks"].setdefault(k, v)
            self.jobs.append(job)
            while len(self.jobs) > self.MAX_QUEUED:
                dropped = self.jobs.popleft()
                self.log("saved turns: the disk writes fell behind; the oldest queued turn (%d tokens) is dropped"
                         % len(dropped["tokens"]))
                for k, v in dropped["new_blocks"].items():
                    self.jobs[0]["new_blocks"].setdefault(k, v)
            self.cv.notify_all()

    def best(self, T, lo, hi):
        """the longest saved turn with lo < p <= hi that T starts with: (key, p) or None"""
        if not self.on:
            return None
        Ta = np.asarray(T[:hi], dtype=np.int32)
        best = None
        with self.cv:
            for key, e in self.entries.items():
                p = e["p"]
                if lo < p <= hi and (best is None or p > best[1]) and np.array_equal(e["tokens"], Ta[:p]):
                    best = (key, p)
        return best

    def load(self, key, eng=None):
        t0 = time.time()
        eng = self.eng if eng is None else eng
        used = time.time()             # a load counts as a use only once it has succeeded
        with self.cv:
            e = self.entries[key]
            blocks = list(e["blocks"])
            tokens = np.asarray(e["tokens"])
        d = os.path.join(self.root, "turns", key)
        p = e["p"]
        # A turn holds at least one token, so 0 is refused where Openings.load accepts it: with no
        # block and no tail the K/V row assembly below has no rows to restore (rows[0] would raise),
        # and `capture` already refuses an empty turn. Do not "align" this with Openings.
        if not isinstance(p, int) or isinstance(p, bool) or not 0 < p < eng.ctx:
            raise ValueError("saved turn %s has invalid length %r" % (key, p))
        with _cache_lock(self.root):
            meta = load_json(os.path.join(d, "meta.json"))
            if not isinstance(meta, dict):
                raise ValueError("saved turn %s has invalid metadata" % key)
            if self.fp is not None and meta.get("engine") != self.fp[0]:
                raise ValueError("saved turn %s was made by another engine" % key)
            if meta.get("p") != p:
                raise ValueError("saved turn %s metadata length does not match its entry" % key)
            meta_blocks = meta.get("blocks", [])
            if not isinstance(meta_blocks, list) or meta_blocks != blocks:
                raise ValueError("saved turn %s metadata blocks do not match its entry" % key)
            # Recompute the content keys before opening any block: a damaged index that names another
            # turn's valid block would otherwise restore the wrong K/V rows without an error.
            self._validate_saved_turn(key, p, tokens, blocks, eng)
            parts = []
            for b in blocks:
                with np.load(os.path.join(self.root, "blocks", b + ".npz"), allow_pickle=False) as f:
                    parts.append({name: f[name] for name in f.files})
            tail = None
            if p > len(blocks) * self.B:
                with np.load(os.path.join(d, "tail.npz"), allow_pickle=False) as f:
                    tail = {name: f[name] for name in f.files}
            with np.load(os.path.join(d, "state.npz"), allow_pickle=False) as f:
                z = {name: f[name] for name in f.files}
            self._check_turn(key, p, parts, tail, z, eng)
        with engine_guard(eng):
            _restore_begin(eng)
            try:
                Ms = [z["M%d" % i] for i in range(len(eng.M))]
                Cs = [z["C%d" % i] for i in range(len(eng.conv))]
                for name, dst in (("K", eng.Kc), ("V", eng.Vc)):
                    for i in range(len(dst)):
                        rows = [b["%s%d" % (name, i)] for b in parts] + ([tail["%s%d" % (name, i)]] if tail is not None else [])
                        _to_dev(dst[i], p, np.concatenate(rows) if len(rows) > 1 else rows[0])
                for a, h in zip(eng.M, Ms, strict=False):
                    _set_host(a, h)
                for a, h in zip(eng.conv, Cs, strict=False):
                    _set_host(a, h)
            except BaseException:
                _restore_failed(eng)
                raise
            _state_restored(eng, p)
        with self.cv:                  # stamped after the state is in place: a failed load keeps its old age
            e["used"] = used
        try:   # and on disk: without the stamp there, a restart evicts the turn it just resumed
            meta["used"] = used
            # Same metadata file as the writer: without the cache lock, a load stamp can
            # replace a newer turn's metadata (or race its temp file).
            with _cache_lock(self.root):
                _dump_json(os.path.join(d, "meta.json"), meta, durable=False)
        except OSError:  # the lock file cannot be opened: the turn is already usable
            pass
        except Exception:  # noqa: BLE001 - the stamp is best-effort; the entry is already usable
            pass
        self.log("loaded a saved turn of %d tokens (%.1fs)" % (p, time.time() - t0))
        return p, Ms, Cs

    def _check_turn(self, key, p, parts, tail, z, eng=None):
        """Refuse a saved turn whose parts do not fit this engine, before any of it reaches the device.

        `_to_dev` copies `src[:p]`, so metadata that claims more rows than the blocks hold used to
        leave the engine believing it had restored `p` tokens over stale K/V.  The checks mirror
        `Openings.load`: exact key sets, the engine's shapes and dtypes, and the row arithmetic that
        says where the tail starts.
        """
        eng = self.eng if eng is None else eng
        want = {"M%d" % i for i in range(len(eng.M))} | {"C%d" % i for i in range(len(eng.conv))}
        if set(z) != want:
            raise ValueError("saved turn %s has state keys %s, expected %s" % (key, sorted(z), sorted(want)))
        for label, dsts in (("M", eng.M), ("C", eng.conv)):
            for i, a in enumerate(dsts):
                h = z["%s%d" % (label, i)]
                shape = Openings._expected_host_shape(a)
                if tuple(h.shape) != shape:
                    raise ValueError("saved turn %s %s%d shape %s does not match engine shape %s"
                                     % (key, label, i, tuple(h.shape), shape))
                dst_dtype = getattr(a, "dtype", None)
                if dst_dtype is not None and not hasattr(a, "parts") and h.dtype != np.dtype(dst_dtype):
                    raise ValueError("saved turn %s %s%d dtype %s does not match engine dtype %s"
                                     % (key, label, i, h.dtype, np.dtype(dst_dtype)))
        want_part = {"%s%d" % (name, i) for name, dsts in (("K", eng.Kc), ("V", eng.Vc))
                     for i in range(len(dsts))}
        per_part_rows = []
        for where, part in [("block", b) for b in parts] + ([("tail", tail)] if tail is not None else []):
            if set(part) != want_part:
                raise ValueError("saved turn %s %s has keys %s, expected %s"
                                 % (key, where, sorted(part), sorted(want_part)))
            rows_here = None
            for name, dsts in (("K", eng.Kc), ("V", eng.Vc)):
                for i, a in enumerate(dsts):
                    h = part["%s%d" % (name, i)]
                    shape = Openings._expected_host_shape(a)
                    if tuple(h.shape[1:]) != tuple(shape[1:]):
                        raise ValueError("saved turn %s %s %s%d has rows of shape %s, engine rows are %s"
                                         % (key, where, name, i, tuple(h.shape), shape))
                    dst_dtype = getattr(a, "dtype", None)
                    if dst_dtype is not None and not hasattr(a, "parts") and h.dtype != np.dtype(dst_dtype):
                        raise ValueError("saved turn %s %s %s%d dtype %s does not match engine dtype %s"
                                         % (key, where, name, i, h.dtype, np.dtype(dst_dtype)))
                    if rows_here is None:
                        rows_here = h.shape[0]
                    elif h.shape[0] != rows_here:
                        raise ValueError("saved turn %s %s holds %d and %d rows"
                                         % (key, where, rows_here, h.shape[0]))
            if rows_here is None:
                raise ValueError("saved turn %s %s has no K/V rows" % (key, where))
            if where == "block" and not 0 < rows_here <= self.B:
                raise ValueError("saved turn %s block holds %d rows, not 1..%d" % (key, rows_here, self.B))
            per_part_rows.append(rows_here)
        if tail is not None:
            want_tail = p - len(parts) * self.B
            if not 0 < want_tail <= self.B or per_part_rows[-1] != want_tail:
                raise ValueError("saved turn %s is %d tokens, so its tail must hold %d rows, not %d"
                                 % (key, p, want_tail, per_part_rows[-1]))
        if sum(per_part_rows) < p:
            raise ValueError("saved turn %s holds %d K/V rows but claims %d tokens"
                             % (key, sum(per_part_rows), p))

    def drop(self, key):
        with self.cv:
            self.entries.pop(key, None)
        try:
            with _cache_lock(self.root):
                shutil.rmtree(os.path.join(self.root, "turns", key), ignore_errors=True)
                self._gc()
        except OSError as e:
            # A lock failure must not turn cache fallback into a request failure; the entry is
            # gone from memory and the files are retried by a later startup scan/GC.
            self.log("could not drop saved turn %s: %s" % (key, e))

    def wait(self, timeout=60.0):
        """until every queued write is on disk (tests, shutdown); True when the queue drained"""
        end = time.time() + timeout
        with self.cv:
            while (self.jobs or self.busy) and time.time() < end:
                self.cv.wait(0.05)
            return not self.jobs and not self.busy

    def close(self, timeout=60.0):
        """Drain the write queue and stop the daemon writer (idempotent)."""
        drained = self.wait(timeout)
        with self.cv:
            self._closed = True
            self.cv.notify_all()
        thread = self._writer_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(max(0.0, float(timeout)))
        return drained

    # ---- the writer thread
    def _writer(self):
        while True:
            with self.cv:
                while not self.jobs and not self._closed:
                    self.cv.wait()
                if not self.jobs and self._closed:
                    return
                job, self.busy = self.jobs.popleft(), True
            try:
                self._write(job)
            except Exception as e:  # noqa: BLE001 - a full disk must not break serving
                self.save_failures += 1
                self.log("could not save the turn: %s" % e)
                # The block files were already published; without this they stay outside the
                # entries/`_held` accounting until a later successful write happens to GC them.
                try:
                    with _cache_lock(self.root):
                        self._gc()
                except OSError as lock_err:
                    self.log("could not lock the turn cache for cleanup: %s" % lock_err)
            finally:
                with self.cv:
                    self.busy = False
                    self.cv.notify_all()

    @_cache_mutating
    def _write(self, job):
        t0 = time.time()
        T = job["tokens"]
        p, key = len(T), self.key_of(T)
        bdir = os.path.join(self.root, "blocks")
        for k, (Ks, Vs) in job["new_blocks"].items():
            tmp = os.path.join(bdir, k + ".tmp.npz")
            try:
                arrs = {"K%d" % i: a for i, a in enumerate(Ks)}
                arrs.update({"V%d" % i: a for i, a in enumerate(Vs)})
                np.savez(tmp, **arrs)
                _private_file(tmp)              # the mode survives the rename to `<k>.npz`
                _fsync_file(tmp)
                os.replace(tmp, os.path.join(bdir, k + ".npz"))
                _fsync_dir(bdir)
            finally:
                if os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
            with self.cv:
                n = _regular_size(os.path.join(bdir, k + ".npz"))
                if n is not None:
                    self.blocks[k] = n
        d = os.path.join(self.root, "turns", key)
        tmpd = d + ".tmp"
        shutil.rmtree(tmpd, ignore_errors=True)
        _private_dir(tmpd)
        try:
            Ms, Cs = job["state"]
            arrs = {"M%d" % i: m for i, m in enumerate(Ms)}
            arrs.update({"C%d" % i: c for i, c in enumerate(Cs)})
            state_path = os.path.join(tmpd, "state.npz")
            np.savez(state_path, **arrs)
            _private_file(state_path)
            _fsync_file(state_path)
            if job["tail"] is not None:
                Ks, Vs = job["tail"]
                arrs = {"K%d" % i: a for i, a in enumerate(Ks)}
                arrs.update({"V%d" % i: a for i, a in enumerate(Vs)})
                tail_path = os.path.join(tmpd, "tail.npz")
                np.savez(tail_path, **arrs)
                _private_file(tail_path)
                _fsync_file(tail_path)
            tokens_path = os.path.join(tmpd, "tokens.npy")
            np.save(tokens_path, T)
            _private_file(tokens_path)
            _fsync_file(tokens_path)
            now = time.time()
            meta = {"p": p, "used": now, "created": now, "blocks": job["blocks"]}
            if self.fp is not None:
                meta["engine"] = self.fp[0]
            _dump_json(os.path.join(tmpd, "meta.json"), meta)
            _replace_dir(tmpd, d)
        except BaseException:
            # A full disk (or a stopped process) must not leave its state copy behind: nothing counted or
            # removed these, so every failed save added a full state, past the disk space the cap promises.
            shutil.rmtree(tmpd, ignore_errors=True)
            raise
        with self.cv:
            # the older turns of this conversation: their tokens are a start of this turn's
            older = [k for k, e in self.entries.items() if k != key and e["p"] <= p
                     and np.array_equal(e["tokens"], T[:e["p"]])]
            for k in older:
                self.entries.pop(k, None)
            self.entries[key] = {"p": p, "used": now, "tokens": T, "blocks": job["blocks"], "bytes": _dir_bytes(d)}
        for k in older:
            shutil.rmtree(os.path.join(self.root, "turns", k), ignore_errors=True)
        dropped = self._gc()
        self.log("saved the turn: %d tokens, %d new K/V blocks (%.1fs)%s" % (
            p, len(job["new_blocks"]), time.time() - t0, ", %d old turns dropped" % dropped if dropped else ""))

    def _held(self):
        used = set(b for e in self.entries.values() for b in e["blocks"])
        return sum(e["bytes"] for e in self.entries.values()) + sum(self.blocks.get(b, 0) for b in used)

    def _gc(self):
        """keep at most `keep` turns and `limit` bytes (least recently used first), then delete unused blocks

        The entries leave `self.entries` under the condition lock, the files leave the disk after it: the engine
        thread holds that same lock to look a turn up (`best`, `capture`), and deleting a few hundred MB of state
        under it made the next request wait on the filesystem.
        """
        dropped, dead = 0, []
        with self.cv:
            while self.entries and (len(self.entries) > self.keep or self._held() > self.limit):
                old = min(self.entries, key=lambda k: self.entries[k]["used"])
                self.entries.pop(old)
                dead.append(old)
                dropped += 1
            used = set(b for e in self.entries.values() for b in e["blocks"])
            for pending in self.jobs:
                used |= set(pending["new_blocks"]) | set(pending["blocks"])
            gone = [b for b in self.blocks if b not in used]
            for b in gone:
                self.blocks.pop(b, None)
        for old in dead:
            shutil.rmtree(os.path.join(self.root, "turns", old), ignore_errors=True)
        for b in gone:
            try:
                os.remove(os.path.join(self.root, "blocks", b + ".npz"))
            except OSError:
                pass
        return dropped


class _Slot(object):
    """KINDI_CKPT_VRAM=1 (one card): checkpoints without the wait. A checkpoint is a device copy of the GDN state into
    a VRAM slot (~1 ms). Its host copy (into the checkpoint's own pinned buffer, ~0.6 s for 152 MB over the cluster's
    PCIe x1 risers) is made when the server is idle - after a request, in 1 MB pieces on a background thread that
    pauses as soon as the next request comes in - never during a request's decode, whose per-token readbacks share
    the link. A checkpoint that is needed on the host before then (parked, saved as an opening, or one that may not
    be dropped when a newer one needs the slot) is copied right away. The newest checkpoint stays in the slot, so
    resuming from it is a device copy. Costs one state copy of card memory (taken before the context fit)."""

    PIECE = 1 << 20

    def __init__(self, devs, nM):
        import threading
        self.devs, self.nM = list(devs), nM           # the engine's GDN state arrays: M (nM of them), then conv
        self.stage = [cp.empty_like(a) for a in self.devs]
        self.total = sum(a.nbytes for a in self.devs)
        self.dev_id = cp.cuda.Device().id
        self.owner = None                 # the checkpoint whose state is in the slot (its host copy may be partial)
        self.spare = []                   # pinned buffers of checkpoints that are gone (2 kept for reuse)
        self.lock = threading.Lock()      # held by whoever copies pieces
        self.go = threading.Event()       # set: the background copier may run
        threading.Thread(target=self._worker, daemon=True, name="kindi-ckpt-copy").start()

    def _pieces(self, st, stream, stop):
        """copy the slot into st.host from where it stopped; True when complete"""
        while st.off < self.total:
            if stop is not None and not stop.is_set():
                return False
            i, o = st.at()
            b, h = self.stage[i], st.host[i]
            src, dst = b.reshape(-1).view(cp.uint8), h.reshape(-1).view(np.uint8)
            n = min(self.PIECE, src.size - o)
            src[o:o + n].get(out=dst[o:o + n], stream=stream)
            stream.synchronize()
            st.off += n
        st.done = True
        return True

    def _worker(self):
        with cp.cuda.Device(self.dev_id):
            stream = cp.cuda.Stream(non_blocking=True)
            while True:
                self.go.wait()
                with self.lock:
                    st = self.owner
                    if st is not None and not st.done and not st.lost and self.go.is_set():
                        self._pieces(st, stream, self.go)
                    if st is None or st.done or st.lost:
                        self.go.clear()

    def idle(self):
        """the server has nothing to do: finish the newest checkpoint's host copy in the background"""
        if self.owner is not None and not self.owner.done:
            self.go.set()

    def pause(self):
        """a request starts: the background copy stops at the next piece"""
        self.go.clear()
        with self.lock:
            pass

    def complete(self, st):
        """st's host copy, now (on the caller's path)"""
        if st.done or st.lost:
            return
        self.pause()
        with self.lock:
            if st is self.owner:
                self._pieces(st, cp.cuda.Stream(non_blocking=True), None)

    def pending(self):
        return self.owner is not None and not self.owner.done and not self.owner.lost

    def save(self, drop_ok):
        """a new checkpoint into the slot. The one there now: copied to the host first, or (drop_ok) dropped."""
        self.pause()
        prev = self.owner
        if prev is not None and not prev.done and not prev.lost:
            if drop_ok:
                prev.lost = True
            else:
                self.complete(prev)
        for a, b in zip(self.devs, self.stage, strict=False):
            cp.copyto(b, a)
        mem = self.spare.pop() if self.spare else cp.cuda.alloc_pinned_memory(self.total)
        host, o = [], 0
        for a in self.devs:
            host.append(np.frombuffer(mem, dtype=a.dtype, count=a.size, offset=o).reshape(a.shape))
            o += a.nbytes
        cp.cuda.Device(self.dev_id).synchronize()        # (the slot is written before any piece is read)
        st = _State(self, host, mem)
        import weakref
        weakref.finalize(st, self._recycle, mem)       # (mem only: the finalizer must not keep st alive)
        self.owner = st
        return st

    def _recycle(self, mem):
        """a checkpoint is gone: its pinned buffer is reused (2 spares), or given back to the OS"""
        if len(self.spare) < 2:
            self.spare.append(mem)
        else:
            del mem
            cp.get_default_pinned_memory_pool().free_all_blocks()

    def restore(self, st):
        """the state of checkpoint st back in the engine: from the slot if it is still there"""
        if st is self.owner:
            for a, b in zip(self.devs, self.stage, strict=False):
                cp.copyto(a, b)
            return True
        return False


class _State(object):
    """a checkpoint made through the VRAM slot; iterates as (Ms, Cs) host arrays like the plain ones"""

    def __init__(self, slot, host, mem):
        self.slot, self.host, self.mem = slot, host, mem
        self.lost, self.done, self.off = False, False, 0
        self.sizes = [h.nbytes for h in host]

    def at(self):
        """(array index, byte offset in it) of the copy position"""
        o = self.off
        for i, n in enumerate(self.sizes):
            if o < n:
                return i, o
            o -= n
        return len(self.sizes) - 1, self.sizes[-1]

    def __iter__(self):
        if self.lost:
            raise KeyError("a dropped checkpoint")
        if not self.done:
            self.slot.complete(self)
        n = self.slot.nM
        return iter((self.host[:n], self.host[n:]))


def _ram_bytes():
    from kindi import hostram  # the real total on Linux, WSL2 and native Windows (issue #4)
    return hostram.total() or 8 * 2 ** 30


# branch parking (and resuming inside a parked conversation without taking it apart) is on by default on ROCm: the
# 780M shares system RAM, so parked conversations are cheap to keep and to restore
try:
    import cupy as _cp
    _PARK_DEFAULT = "1" if getattr(_cp.cuda.runtime, "is_hip", False) else "0"
except ImportError:
    _PARK_DEFAULT = "0"


class Runner(object):
    """The engine plus the cache. self.tokens = the tokens whose effect is in the engine state."""

    def __init__(self, eng, cfg, pack_id, log, progress=None, openings=None, turns=None):
        self.eng, self.log = eng, log
        self._shared_openings, self._shared_turns = openings is not None, turns is not None
        self.every = max(16, int(cfg["checkpoint_every"]))
        self.park_max = int(cfg["park_max"])
        # host-memory budget: a checkpoint is a copy of the recurrent state (19 MB on the 2B, 50 MB on the 9B), and a
        # parked conversation also keeps its K/V cache; space the checkpoints so that every conversation this cache
        # may hold fits (default: 20% of the host RAM)
        state = sum(m.nbytes for m in eng.M) + sum(c.nbytes for c in eng.conv)
        kv_full = sum(k.nbytes for k in eng.Kc) + sum(v.nbytes for v in eng.Vc)
        budget = int(cfg.get("checkpoint_budget_mb") or 0) * 2 ** 20 or _ram_bytes() // 5
        avail = budget - self.park_max * kv_full
        need = (self.park_max + 1) * state * eng.ctx
        every = -(-need // max(avail, 1) // 256) * 256 if avail > 0 else eng.ctx // 4
        if every > self.every:
            self.every = min(every, max(256, eng.ctx // 4))
        log("prompt cache: a checkpoint every %d tokens (%.0f MB each), %d parked conversations, budget %d MB"
            % (self.every, state / 2 ** 20, self.park_max, budget // 2 ** 20))
        # dense agent-opening checkpoints below dense_limit, every KINDI_DENSE_SPACING tokens (0: none). Each is a full
        # state copy (152 MB on the 27B); 256 was the old spacing (16 copies below 4096)
        self.dense, self.dense_limit = int(os.environ.get("KINDI_DENSE_SPACING", "256")), min(4096, eng.ctx // 2)
        # everything the cache keeps in host RAM - checkpoints (active and parked), parked end states and K/V - stays
        # under the budget: the oldest goes first (see _enforce)
        self.state_bytes, self.budget = state, budget
        self.kv_tok = kv_full // eng.ctx                    # K/V bytes per token
        self.keep_pos = []                                  # opening_end checkpoints (last 2), never dropped as extras
        self.prefix_min = int(cfg["prefix_min"])
        self.progress = progress or {}
        self.cache_errors = 0                         # observable fallbacks: a damaged opening or a failed unpark
        self.last_cache_error = ""
        self.peak_bytes = 0                           # eviction telemetry for /metrics (mirrors gemma4_cache)
        self.evictions = self.evicted_bytes = self.checkpoints_dropped = self.parked_dropped = 0
        self.tokens, self.ckpt, self.parked = [], {}, []
        # share parked K/V blocks between conversations (see `_park`): identical prefixes are stored once,
        # refcounted, so N sessions sharing a long opening hold its rows ~once, not N times.
        self._kv_blocks = {}
        self.fingerprint = engine_fingerprint(eng, cfg)
        log("engine fingerprint %s: %s" % (self.fingerprint[0], json.dumps({k: v for k, v in self.fingerprint[1].items()
                                                                           if k != "code"})))
        self.openings = openings if openings is not None else Openings(
            eng, os.path.join(cfg["state_dir"], "openings", pack_id + "-e" + self.fingerprint[0]),
            int(cfg["prefix_max"]), log, fingerprint=self.fingerprint,
            disk_mb=int(cfg.get("opening_disk_mb", 4096)))
        on = int(cfg.get("turn_save", 1)) == 1 and os.environ.get("KINDI_PROMPT_CACHE", "1") != "0"
        self.turns = turns if turns is not None else Turns(
            eng, os.path.join(cfg["state_dir"], "turns", pack_id + "-e" + self.fingerprint[0]),
            int(cfg.get("turn_keep", 4)) if on else 0, int(cfg.get("turn_disk_mb", 4096)), log,
            fingerprint=self.fingerprint)
        self.turn_min = int(cfg.get("turn_min", 64))
        self.session = None                                  # the active conversation's session (prepare)
        self._turn_saved = None                              # the tokens of the last turn written (or queued)
        self.slot = getattr(eng, "ckpt_slot", None)          # KINDI_CKPT_VRAM (made by the engine before its fit)

    # ---- state copies
    def _dense(self, p):
        """Agents start every session with the same long opening (system prompt + tools) that differs only near its
        end (the working folder, the date): checkpoints every dense tokens below dense_limit let a new session
        resume a few tokens before its first difference instead of at 0."""
        return self.dense > 0 and p < self.dense_limit and p % self.dense == 0

    def _save_ckpt(self, pos):
        t0 = time.time()
        self._save_ckpt1(pos)
        self._tsave = getattr(self, "_tsave", 0.0) + time.time() - t0
        if os.environ.get("KINDI_CACHE_TIMING") == "2":
            self.log("cache timing: checkpoint at %d, %.3fs (%.3f .. %.3f)" % (pos, time.time() - t0, t0, time.time()))

    def _save_ckpt1(self, pos):
        if pos not in self.ckpt:
            if self.slot is not None:
                sl = self.slot
                # the checkpoint in the slot whose host copy is not made yet: dropped if it is one of a request's own
                # (its end or generation-prompt boundary), copied first if it is an opening, dense or evenly spaced one
                key = next((q for q, v in self.ckpt.items() if v is sl.owner), None) if sl.pending() else None
                drop = key is not None and key not in self.keep_pos and not self._dense(key) and key % self.every
                if drop and key is not None:
                    del self.ckpt[key]
                self.ckpt[pos] = sl.save(drop or key is None)
            else:
                if STREAM:                     # (pinned, on the side stream)
                    self.ckpt[pos] = _host_state(self.eng.M, self.eng.conv)
                else:
                    self.ckpt[pos] = ([_host_ckpt(m) for m in self.eng.M], [_host_ckpt(c) for c in self.eng.conv])
            # besides the evenly spaced checkpoints, every request adds two (its generation prompt and its end): keep
            # only the two latest of those, or a long agent session collects one state copy per turn (a leak of
            # ~100 MB per turn on the 9B)
            extra = sorted(p for p in self.ckpt if p % self.every and not self._dense(p) and p not in self.keep_pos)
            for p in extra[:-2]:
                del self.ckpt[p]
            self._enforce()

    def _held(self):
        """host bytes held: distinct checkpoint copies (a parked conversation shares some with the active one), plus
        each parked conversation's end state and K/V"""
        seen, tot = set(), 0
        for d in [self.ckpt] + [P["ckpt"] for P in self.parked]:
            for v in d.values():
                if id(v) not in seen:
                    seen.add(id(v))
                    tot += self.state_bytes
        blocks = getattr(self, "_kv_blocks", None) or {}
        kv_tok = getattr(self, "kv_tok", None)
        if blocks and kv_tok is not None:
            tot += len(blocks) * Turns.B * kv_tok     # shared K/V blocks, once each
        for P in self.parked:
            tot += self.state_bytes
            if "block_keys" in P and kv_tok is not None:
                tot += max(0, len(P["tokens"]) - len(P["block_keys"]) * Turns.B) * kv_tok
            else:
                tot += P.get("kv_bytes", 0)          # pre-sharing entries (and bare test doubles)
        return tot

    def _enforce(self):
        """Drop copies until the cache fits the budget. Only a copy that no other conversation holds frees memory
        (a parked conversation shares checkpoint copies with the active one right after parking), so the order is:
        1. a parked conversation's own checkpoint copies, oldest conversation and oldest checkpoint first;
        2. the active conversation's oldest checkpoints (the two newest and opening_end are kept);
        3. whole parked conversations, oldest first, the newest last (issue #26: the conversation parked a moment ago
           was dropped while its copies were still the active conversation's, and returning to it read it all again)."""
        dropped = 0
        while self._held() > self.budget:
            self.peak_bytes = max(getattr(self, "peak_bytes", 0), self._held())
            refs = {}
            for d in [self.ckpt] + [P["ckpt"] for P in self.parked]:
                for v in d.values():
                    refs[id(v)] = refs.get(id(v), 0) + 1
            victim = None
            for P in reversed(self.parked):
                own = [q for q, v in P["ckpt"].items() if refs[id(v)] == 1]
                if own:
                    victim = (P["ckpt"], min(own))
                    break
            if victim is None:
                cand = [q for q in self.ckpt if q not in self.keep_pos][:-2]
                if cand:
                    victim = (self.ckpt, cand[0])
            if victim is not None:
                del victim[0][victim[1]]
                self.checkpoints_dropped = getattr(self, "checkpoints_dropped", 0) + 1
                self.evicted_bytes = getattr(self, "evicted_bytes", 0) + self.state_bytes
            elif self.parked:
                self._drop_parked()
            else:
                break
            dropped += 1
        if dropped:
            self.evictions = getattr(self, "evictions", 0) + dropped
            self.log("prompt cache: %d copies dropped to stay within %d MB (%d MB held)"
                     % (dropped, self.budget // 2 ** 20, self._held() // 2 ** 20))


    def _victim(self):
        """the index in self.parked of the conversation to drop: first one whose session has a newer parked
        conversation (that session keeps its newest state), else the oldest. (A FlashState-style GreedyDual-Size
        order was tried on 11-10: on 5,030 requests of three KindiBOOST lanes merged onto one server it read 17-25 %
        more prompt tokens again than this order at the same budget, so it was not kept. tools/replay_park.py.)

        The session value is a client hint, not an identity: clients that share one API key
        can name another conversation's session and change which parked entry is dropped.
        Resume still requires a token-prefix match, so this is a cache-policy choice, not
        an authorization boundary. A multi-tenant server needs a separate cache namespace."""
        newest = {}
        for i, P in enumerate(self.parked):          # newest first
            s = P.get("session")
            if s is not None and s in newest:
                return i
            newest.setdefault(s, i)
        return len(self.parked) - 1

    def _drop_parked(self):
        P = self.parked.pop(self._victim())
        self.parked_dropped = getattr(self, "parked_dropped", 0) + 1
        self._release_blocks(P)
        self.evicted_bytes = getattr(self, "evicted_bytes", 0) + self.state_bytes + P.get("kv_bytes", 0)

    def _release_blocks(self, P):
        """Drop one parked entry's references to the shared K/V block store."""
        blocks = getattr(self, "_kv_blocks", None)
        if blocks is None:
            return
        for k in P.get("block_keys", ()):
            blk = blocks.get(k)
            if blk is None:
                continue
            blk["refs"] -= 1
            if blk["refs"] <= 0:
                del blocks[k]

    def metrics(self):
        """eviction telemetry for /metrics and tests"""
        held = self._held()
        self.peak_bytes = max(getattr(self, "peak_bytes", 0), held)
        return {"budget_bytes": self.budget, "used_bytes": held,
                "peak_bytes": self.peak_bytes, "checkpoints": len(self.ckpt),
                "parked": len(self.parked), "evictions": self.evictions,
                "evicted_bytes": self.evicted_bytes, "checkpoints_dropped": self.checkpoints_dropped,
                "parked_dropped": self.parked_dropped}

    def _restore(self, st, notify=True, n=None):
        if self.slot is not None and self.slot.restore(st):
            return
        self._set_state(*st, notify=notify, n=n)

    def _set_state(self, Ms, Cs, notify=True, n=None):
        with engine_guard(self.eng):
            self._set_state_unlocked(Ms, Cs, notify=notify, n=n)

    def _set_state_unlocked(self, Ms, Cs, notify=True, n=None):
        _restore_begin(self.eng)
        try:
            for a, h in zip(self.eng.M, Ms, strict=False):
                _set_host(a, h)
            for a, h in zip(self.eng.conv, Cs, strict=False):
                _set_host(a, h)
        except BaseException:
            _restore_failed(self.eng)
            raise
        if notify:
            _state_restored(self.eng, n)

    def _park(self):
        n = len(self.tokens)
        if n < self.prefix_min or self.park_max <= 0:
            return
        # a parked conversation needs its end state and K/V in host RAM; one that cannot fit next to the active
        # conversation's minimum (3 checkpoints) is not parked (its next turn reads from the last shared checkpoint)
        kvb = n * self.kv_tok
        if kvb + self.state_bytes > self.budget - 3 * self.state_bytes:
            self.log("prompt cache: a %d-token conversation (%d MB of K/V) does not fit the budget - not parked"
                     % (n, kvb // 2 ** 20))
            return
        toks = list(self.tokens)
        if self.slot is not None and self.slot.pending():      # the parked copy keeps it: its host copy first
            self.slot.complete(self.slot.owner)
        kept = []
        for P in self.parked:
            if _lcp(P["tokens"], toks) < 0.9 * len(P["tokens"]):
                kept.append(P)
            else:
                self._release_blocks(P)              # the filtered entry's K/V blocks must not leak
        self.parked = kept
        while len(self.parked) > self.park_max - 1:         # make room first: never two parked K/V copies at once
            self._drop_parked()
        # the K/V rows of the shared prefix are not copied per conversation: every full block is
        # stored once in the shared block store (same keys as Turns' disk blocks) and refcounted;
        # only the sub-block tail and the end state are this conversation's own.
        B = Turns.B
        keys = _kv_block_keys(toks, B)
        for i, k in enumerate(keys):
            lo, hi = i * B, (i + 1) * B
            blk = self._kv_blocks.get(k)
            if blk is None:
                blk = {"K": [_host_rows(a, lo, hi) for a in self.eng.Kc],
                       "V": [_host_rows(v, lo, hi) for v in self.eng.Vc], "refs": 0}
                self._kv_blocks[k] = blk
            blk["refs"] += 1
        lo = len(keys) * B
        tail = ("K", [_host_rows(a, lo, n) for a in self.eng.Kc]), ("V", [_host_rows(v, lo, n) for v in self.eng.Vc])
        P = {"tokens": toks, "ckpt": dict(self.ckpt), "kv_bytes": kvb, "session": self.session,
             "end": ([_host(m) for m in self.eng.M], [_host(c) for c in self.eng.conv]),
             "block_keys": keys, "tail": tail}
        self.parked.insert(0, P)
        del self.parked[self.park_max:]
        # no _enforce() here: the active dict still holds the same checkpoint copies, so nothing could be freed and
        # the conversation just parked would go (issue #26). prepare() enforces after it trims the active dict.

    def _resume_in(self, P, T):
        L = _lcp(P["tokens"], T)
        if L == len(P["tokens"]) and L < len(T):
            return L
        c = [p for p in P["ckpt"] if p <= min(L, len(T) - 1)]
        return max(c) if c else 0

    def _unpark(self, i, pos):
        """resume parked conversation i at pos. Resuming at its end takes it out of the parked list; resuming
        inside it (another conversation that shares its first pos tokens: the same system prompt and tools, a
        common history) copies the state out and leaves it parked, so its own next turn still resumes at its end
        (KINDI_PARK_SHARE=1, with branch parking; the radix-tree behaviour for shared prefixes)"""
        share = (pos < len(self.parked[i]["tokens"]) and os.environ.get("KINDI_PARK_BRANCH", _PARK_DEFAULT) == "1"
                 and os.environ.get("KINDI_PARK_SHARE", "1") == "1")
        P = self.parked[i]
        # Rebuild the parked K/V before dropping its shared block references.  Keep
        # the entry (and its blocks) parked until the restore and upload succeed, so
        # a device failure does not lose a conversation that could be retried.
        Ks, Vs = self._parked_kv(P)
        st = P["end"] if pos == len(P["tokens"]) else P["ckpt"][pos]
        with engine_guard(self.eng):
            if self.slot is None or not self.slot.restore(st):
                self._set_state_unlocked(*st, notify=False)
            for l in range(len(self.eng.Kc)):
                _to_dev(self.eng.Kc[l], pos, Ks[l])
                _to_dev(self.eng.Vc[l], pos, Vs[l])
            # On the Arc resident path the rows above are the host mirror; the device
            # cache still holds the conversation that was active.  Upload the just
            # restored K/V (and the M/conv state) before the next token.
            _state_restored(self.eng, pos)
        if not share:
            self.parked.pop(i)
            self._release_blocks(P)
        self.tokens = P["tokens"][:pos]
        self.ckpt = {p: v for p, v in P["ckpt"].items() if p <= pos}

    def _parked_kv(self, P):
        """Rebuild a parked entry's host K/V rows from the shared block store plus its own tail."""
        keys = P.get("block_keys", ())
        blocks = getattr(self, "_kv_blocks", None) or {}
        tail = P.get("tail") or ((("K", []), ("V", [])))
        Ks, Vs = [], []
        for l in range(len(self.eng.Kc)):
            krows = [blocks[k]["K"][l] for k in keys]
            if tail[0][1]:
                krows.append(tail[0][1][l])
            Ks.append(np.concatenate(krows) if len(krows) > 1 else (krows[0].copy() if krows else np.empty((0,) + tuple(self.eng.Kc[l].shape[1:]), self.eng.Kc[l].dtype)))
            vrows = [blocks[k]["V"][l] for k in keys]
            if tail[1][1]:
                vrows.append(tail[1][1][l])
            Vs.append(np.concatenate(vrows) if len(vrows) > 1 else (vrows[0].copy() if vrows else np.empty((0,) + tuple(self.eng.Vc[l].shape[1:]), self.eng.Vc[l].dtype)))
        return Ks, Vs

    def _reset_cache_off(self):
        """KINDI_PROMPT_CACHE=0: release parked block references and clear the cache state."""
        for P in getattr(self, "parked", ()):
            self._release_blocks(P)
        blocks = getattr(self, "_kv_blocks", None)
        if blocks is not None:
            blocks.clear()
        self.eng.reset(); self.tokens = []; self.ckpt.clear(); self.parked = []

    # ---- the request path
    def prepare(self, T, boundary, opening_end=None, cancel=None, session=None):
        """Make the engine state = T processed. Returns (greedy next token, tokens reused).
        boundary: where the generation prompt starts (checkpointed too).
        opening_end: where T's first message (system prompt + tools) ends. An opening is saved only when the two
        requests part before that point (+ a few tokens): a new session, or an agent that edits its system prompt -
        not the next turn of the same conversation, which always parts near its own end."""
        tp0 = time.time()
        watch = _StallWatch(self.log, "matching the prompt cache")
        try:
            return self._prepare(T, boundary, opening_end, cancel, session, tp0, watch)
        finally:
            watch.stop()

    def _prepare(self, T, boundary, opening_end, cancel, session, tp0, watch):
        self._tsave = 0.0
        self._boundary = boundary if 0 < boundary < len(T) else None      # the end of the messages (turn_end)
        if self.slot is not None:
            self.slot.pause()
        if opening_end is None:
            opening_end = len(T)
        if 0 < opening_end < len(T) - 1 and opening_end not in self.keep_pos:
            self.keep_pos = (self.keep_pos + [opening_end])[-2:]      # checkpointed below; kept across turns
        off = os.environ.get("KINDI_PROMPT_CACHE", "1") == "0"     # read every prompt from the start (for comparisons)
        if off:
            self._reset_cache_off()
        S = self.tokens
        nS = len(S)
        L = _lcp(S, T)
        if L == nS and L < len(T):
            a_start = L
        else:
            c = [p for p in self.ckpt if p <= min(L, len(T) - 1)]
            a_start = max(c) if c else 0
        best_i, best_p = None, a_start
        for i, P in enumerate(self.parked):
            p = self._resume_in(P, T)
            if p > best_p:
                best_i, best_p = i, p
        branch = os.environ.get("KINDI_PARK_BRANCH", _PARK_DEFAULT) == "1" and nS - L >= self.prefix_min
        if L < nS and (L < 0.5 * nS or branch):                     # an unrelated prompt, or a branch: park it
            chosen = self.parked.pop(best_i) if best_i is not None else None   # out first: parking cannot drop it
            self._park()
            if chosen is not None:
                self.parked.insert(0, chosen)
                best_i = 0
        if best_i is not None:
            try:
                self._unpark(best_i, best_p)
            except Exception as e:  # noqa: BLE001 - only OOM is swallowed (checked below); others re-raise
                if not _is_oom(e):
                    raise
                self.cache_errors += 1
                self.last_cache_error = "parked conversation: %s" % e
                # the engine state is half restored: drop it and read this prompt from the start
                self.log("prompt cache: could not bring back a parked conversation (%s); reading the "
                         "prompt from the start" % e)
                self.eng.reset(); self.tokens = []; self.ckpt.clear()
                _free_device_pool()
            nS = len(self.tokens)
            L = _lcp(self.tokens, T)
        self.session = session                    # the active conversation's session (kept when it is parked)
        if L == len(self.tokens) and L < len(T):
            start = L
        else:
            c = [p for p in self.ckpt if p <= min(L, len(T) - 1)]
            if c:
                start = max(c)
                self._restore(self.ckpt[start], n=start)
                del self.tokens[start:]
                if (start >= self.prefix_min and L < nS and L <= opening_end + 16
                        and not self.openings.has(self.tokens[:start])):
                    if getattr(self, "_shared_openings", False):
                        self.openings.save(self.tokens[:start], *self.ckpt[start], background=True, eng=self.eng)
                    else:
                        self.openings.save(self.tokens[:start], *self.ckpt[start], background=True)
            else:
                self.eng.reset()
                self.tokens = []
                start = 0
        for p in [p for p in self.ckpt if p > start]:
            del self.ckpt[p]
        self._enforce()                           # after the trim (issue #26)
        hit = None if off else self.openings.best(T, start, len(T) - 1)
        turn = None if off else self.turns.best(T, max(start, hit[1] if hit else 0), len(T) - 1)
        if turn is not None:                      # a saved turn (after a restart) that goes further than any opening
            try:
                p, Ms, Cs = (self.turns.load(turn[0], eng=self.eng) if getattr(self, "_shared_turns", False)
                             else self.turns.load(turn[0]))
            except CacheLockError as e:
                self.cache_errors += 1
                self.last_cache_error = "saved turn lock: %s" % e
                self.log("saved turn %s could not be locked (%s): trying an opening or the prompt"
                         % (turn[0], e))
                self.eng.reset()                  # keep the saved entry: only the lock was unavailable
                self.tokens, self.ckpt, start = [], {}, 0
                hit = None if off else self.openings.best(T, 0, len(T) - 1)
            except Exception as e:  # noqa: BLE001 - a missing or damaged turn: try the opening, else read the prompt
                self.cache_errors += 1
                self.last_cache_error = "saved turn %s: %s" % (turn[0], e)
                self.log("saved turn %s is not usable (%s)" % (turn[0], e))
                self.turns.drop(turn[0])
                self.eng.reset()
                self.tokens, self.ckpt, start = [], {}, 0
                hit = None if off else self.openings.best(T, 0, len(T) - 1)
            else:
                self.tokens = list(T[:p])
                self.ckpt = {p: (Ms, Cs)}
                self._turn_saved = list(T[:p])
                start, hit = p, None
        if hit is not None:
            try:
                p, Ms, Cs = (self.openings.load(hit[0], eng=self.eng) if getattr(self, "_shared_openings", False)
                             else self.openings.load(hit[0]))
            except CacheLockError as e:
                self.cache_errors += 1
                self.last_cache_error = "saved opening lock: %s" % e
                self.log("saved opening %s could not be locked (%s): reading the prompt" % (hit[0], e))
                self.eng.reset()                  # keep the saved entry: only the lock was unavailable
                self.tokens, self.ckpt, start = [], {}, 0
            except Exception as e:  # noqa: BLE001 - a missing or damaged opening: read the prompt instead
                self.cache_errors += 1
                self.last_cache_error = "saved opening: %s" % e
                self.log("saved opening %s is not usable (%s): reading the prompt" % (hit[0], e))
                self.openings.drop(hit[0])
                self.eng.reset()                  # the load may have set part of the state
                self.tokens, self.ckpt, start = [], {}, 0
            else:
                self.tokens = list(T[:p])
                self.ckpt = {p: (Ms, Cs)}
                start = p
        known = getattr(self.eng, "spec_known", None)
        if known is not None and os.environ.get("KINDI_SPEC_KNOWN", "1") == "1":
            known(T[:start])                      # the drafters' history: the tokens of the state just restored
        tp1 = time.time()
        self.log("cache: %d prompt tokens, %d shared with the last request, resumed at %d" % (len(T), L, start))
        watch.stop()
        nxt = None
        self.progress.update(phase="reading prompt", cached=start, read=0)
        ck = lambda p: p > start and (p % self.every == 0 or p == boundary or p == opening_end  # noqa: E731
                                      or self._dense(p))
        batch = getattr(self.eng, "feed_batch", None)
        pos = start
        while pos < len(T):
            if cancel is not None and cancel.is_set():
                raise Cancelled("stopped after %d of %d prompt tokens (the client went away, or a background request yields)"
                                % (pos - start, len(T) - start))
            if ck(pos):
                self._save_ckpt(pos)
            if pos == len(T) - 1:
                nxt = self.eng.step(T[pos], pos)
                end = pos + 1
            elif batch is not None and getattr(self.eng, "batch_max", 16) > 1:
                # prompt tokens in batches (the engine shares work between them), never across a checkpoint
                end = pos + 1
                while end < len(T) - 1 and not ck(end) and end - pos < getattr(self.eng, "batch_max", 16):
                    end += 1
                batch(T[pos:end], pos)
            else:
                self.eng.feed(T[pos], pos)
                end = pos + 1
            self.tokens.extend(T[pos:end])
            pos = end
            self.progress["read"] = pos - start
        tp2 = time.time()
        self._save_ckpt(len(T))
        if os.environ.get("KINDI_CACHE_TIMING") == "1":
            self.log("cache timing: match/restore %.3fs, read+step %.3fs (checkpoints inside %.3fs), end checkpoint %.3fs"
                     % (tp1 - tp0, tp2 - tp1, self._tsave - (time.time() - tp2), time.time() - tp2))
        return nxt, start

    def idle(self):
        """the server finished a request (KINDI_CKPT_VRAM: the newest checkpoint goes to host RAM now)"""
        if self.slot is not None:
            self.slot.idle()

    def turn_end(self):
        """after a request has been answered: queue the state for disk (saved turns). Runs on the engine thread
        before the next request; the disk write itself runs in the background.

        The state saved is the one at the end of the messages (the `boundary` checkpoint, before the generation
        prompt), not at the end of the reply: the next request renders the reply again, and the chat template does
        not render it with the same tokens (the generation prompt's empty think block, for one), so the reply's
        end is never a start of the next prompt. The end of the messages always is. After a restart the next turn
        reads the rendered reply and its new message from there."""
        if not self.turns.on:
            return
        b = getattr(self, "_boundary", None)
        st = self.ckpt.get(b) if b else None
        if b is None or b > len(self.tokens) or not _turn_state(st):
            b, st = len(self.tokens), None             # no host checkpoint at the boundary: the engine's own state
        toks = self.tokens[:b]
        if b < self.turn_min or toks == self._turn_saved:
            return
        try:
            saved = (self.turns.capture(toks, st, eng=self.eng) if getattr(self, "_shared_turns", False)
                     else self.turns.capture(toks, st))
            if saved is not False:   # False: skipped (no room); the next turn_end tries again
                self._turn_saved = list(toks)
        except Exception as e:  # noqa: BLE001 - saving is a convenience; serving goes on
            self.log("could not copy the turn for saving: %s" % e)

    def step(self, tok):
        nxt = self.eng.step(tok, len(self.tokens))
        self.tokens.append(tok)
        return nxt
