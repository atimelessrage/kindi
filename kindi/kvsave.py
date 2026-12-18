"""Saved sessions (1.0 item R1): keep an engine's prompt state under a key, in RAM and on disk, and bring it back later.

The prompt cache keeps the last conversations by itself, but only while they stay in its budget and only for the life
of the process. A saved session is kept until it is dropped or evicted: an agent harness saves its session after a
turn ("save repo-agent"), and later, after other work or a restart, restores it; the next request that starts with the
saved tokens reads only its new part instead of the whole prompt again.

  POST   /v1/kv/save     {"key": k, "where": "both" | "ram" | "disk", "slot": 0}   the state of the last request
  POST   /v1/kv/restore  {"key": k, "slot": 0}                                      the engine goes on from it
  GET    /v1/kv                                                                     saved keys, sizes, tiers
  DELETE /v1/kv/{key}
  CLI:   kindi kv save|restore|list|rm KEY [--url http://127.0.0.1:8080] [--where both]

What is saved is what the engine's cache can go on from: the dense engines (Qwen 3.5 / Bonsai: K/V rows, the Gated
DeltaNet and conv states) and the Flash-Next / A3B CPU engine (fncpu: its caches, recurrent states and the MTP head's
rows; with drafting, the prompt snapshot at the last generation header). Other engines answer 501 (not yet).

A saved state is only valid for the same model file, engine build and settings (fingerprint below); a state from
another build is refused (409), never loaded. Settings: KINDI_KV_RAM_MB (default 2048) and KINDI_KV_DISK_MB (default
16384) cap the two tiers; the least recently used state goes first. The disk tier is state_dir/kv/<fingerprint>/."""
import collections
import contextlib
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import threading
import time
import uuid
from typing import Any

import numpy as np

from . import http_guard, statefile
from .cache import Openings, _private_dir, _private_file

KEY_RE = re.compile(r"^(?!\.{1,2}$)[A-Za-z0-9._-]{1,128}$")
_ARRAY_RE = re.compile(r"^[A-Za-z0-9_]+$")


def _valid_key(key):
    """Return a safe session key or raise ValueError; '.' and '..' are never valid."""
    key = str(key)
    if not KEY_RE.fullmatch(key):
        raise ValueError("key: 1-128 of A-Z a-z 0-9 . _ - (not . or ..)")
    return key


def _slot_param(value):
    """Parse an HTTP `slot` field as a non-negative integer, rejecting booleans, null and containers."""
    bad = ValueError("slot: a non-negative integer")
    if isinstance(value, bool) or value is None:
        raise bad
    if isinstance(value, str):
        try:
            value = int(value)
        except ValueError:
            raise bad from None
    elif not isinstance(value, int):
        raise bad
    if value < 0:
        raise bad
    return value


class NotSupported(Exception):
    pass


def _nbytes(blob):
    return sum(int(a.nbytes) for a in blob["arrays"].values()) + 4 * len(blob["tokens"])


def _recover_store_swaps(root):
    """Finish or roll back a KV directory swap left by a killed writer."""
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        path = os.path.join(root, name)
        if name.endswith("~old"):
            dest = path[:-4]
            try:
                if os.path.exists(dest):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.replace(path, dest)
            except OSError:
                continue
        elif "~tmp-" in name:
            shutil.rmtree(path, ignore_errors=True)


def _replace_store_dir(tmpd, dest):
    """Swap a complete KV entry directory into place and restore the old one on failure.

    The backup suffix uses `~`, which `KEY_RE` rejects, so a key whose name ends in `.old`
    cannot collide with a swap backup.
    """
    backup = dest + "~old"
    if os.path.exists(backup) and not os.path.exists(dest):
        os.replace(backup, dest)          # a crash left only the last valid backup: restore it first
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
    statefile.fsync_dir(os.path.dirname(dest))


class Store(object):
    """the two tiers: an LRU dict in RAM and a directory per key on disk (meta.json, tokens.npy, one .npy per array)"""

    def __init__(self, root, ram_mb, disk_mb, log=print):
        self.root, self.log = root, log
        self.ram_cap, self.disk_cap = int(ram_mb) * 2 ** 20, int(disk_mb) * 2 ** 20
        self.ram = collections.OrderedDict()       # key -> blob (most recent last)
        self.lock = threading.Lock()
        if self.disk_cap > 0:
            # The disk tier holds prompt tokens and K/V rows: only this user may enter it.
            _private_dir(root)
            try:
                with statefile.file_lock(os.path.join(root, ".lock")):
                    _recover_store_swaps(root)
            except OSError as e:
                self.log("saved sessions: could not recover the disk tier: %s" % e)

    # ---- RAM
    def _ram_put(self, key, blob):
        n = _nbytes(blob)
        if n > self.ram_cap:
            return False
        self.ram.pop(key, None)
        self.ram[key] = blob
        while sum(_nbytes(b) for b in self.ram.values()) > self.ram_cap:
            old, _ = self.ram.popitem(last=False)
            self.log("saved sessions: %s left RAM (the RAM tier is full)" % old)
        return True

    @contextlib.contextmanager
    def _guard(self):
        """Thread lock plus a cross-process lock for the disk tier."""
        with self.lock:
            if self.disk_cap <= 0:
                yield
                return
            with statefile.file_lock(os.path.join(self.root, ".lock")):
                yield

    # ---- disk
    def _dir(self, key):
        key = _valid_key(key)
        root = os.path.realpath(self.root)
        target = os.path.realpath(os.path.join(root, key))
        if os.path.commonpath([root, target]) != root or os.path.dirname(target) != root:
            raise ValueError("key escapes the session store: %r" % key)
        return target

    def _disk_put(self, key, blob):
        if self.disk_cap <= 0 or _nbytes(blob) > self.disk_cap:
            return False
        d, tmp = self._dir(key), "%s~tmp-%s" % (self._dir(key), uuid.uuid4().hex[:8])
        try:
            shutil.rmtree(tmp, ignore_errors=True)
            _private_dir(tmp)
            tokens_path = os.path.join(tmp, "tokens.npy")
            np.save(tokens_path, np.asarray(blob["tokens"], np.int32))
            _private_file(tokens_path)
            statefile.fsync_file(tokens_path)
            for name, a in blob["arrays"].items():
                path = os.path.join(tmp, "a_%s.npy" % name)
                np.save(path, np.ascontiguousarray(a))
                _private_file(path)
                statefile.fsync_file(path)
            meta = dict(blob["meta"], arrays=sorted(blob["arrays"]), saved=time.time(), used=time.time(),
                        bytes=_nbytes(blob))
            meta_path = os.path.join(tmp, "meta.json")
            with open(meta_path, "w") as f:
                json.dump(meta, f)
            _private_file(meta_path)
            statefile.fsync_file(meta_path)
            _replace_store_dir(tmp, d)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        self._disk_gc(keep=key)
        return True

    def _disk_meta(self, key):
        try:
            with open(os.path.join(self._dir(key), "meta.json")) as f:
                meta = json.load(f)
        except (OSError, ValueError):
            return None
        if not isinstance(meta, dict):
            return None
        for name in ("tokens", "bytes", "saved", "used"):
            if name in meta:
                value = meta[name]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    return None
        return meta

    def _disk_keys(self):
        if self.disk_cap <= 0 or not os.path.isdir(self.root):
            return []
        return [k for k in os.listdir(self.root) if KEY_RE.fullmatch(k) and ".tmp" not in k
                and "~tmp-" not in k and not k.endswith("~old")
                and os.path.isdir(os.path.join(self.root, k))
                and os.path.exists(os.path.join(self.root, k, "meta.json"))]

    def _disk_gc(self, keep=None):
        ents = [(k, self._disk_meta(k)) for k in self._disk_keys()]
        ents = sorted([(m.get("used", 0), k, m.get("bytes", 0)) for k, m in ents if m])
        total = sum(e[2] for e in ents)
        for _used, k, n in ents:
            if total <= self.disk_cap:
                break
            if k == keep:
                continue
            shutil.rmtree(self._dir(k), ignore_errors=True)
            total -= n
            self.log("saved sessions: %s removed from disk (the disk tier is full)" % k)

    def _disk_get(self, key):
        meta = self._disk_meta(key)
        if meta is None:
            return None
        names = meta.get("arrays", [])
        if not isinstance(names, list) or any(not isinstance(n, str) or not _ARRAY_RE.fullmatch(n) for n in names):
            raise ValueError("saved session %s has invalid array metadata" % key)
        d = self._dir(key)
        try:
            arrays = {n: np.load(os.path.join(d, "a_%s.npy" % n), allow_pickle=False) for n in names}
            tokens_arr = np.load(os.path.join(d, "tokens.npy"), allow_pickle=False)
        except (OSError, ValueError, EOFError) as e:
            raise ValueError("saved session %s is unreadable: %s" % (key, e)) from e
        if tokens_arr.ndim != 1 or not np.issubdtype(tokens_arr.dtype, np.integer):
            raise ValueError("saved session %s has invalid tokens" % key)
        tokens = tokens_arr.tolist()
        meta["used"] = time.time()
        try:
            meta_path = os.path.join(d, "meta.json")
            statefile.atomic_write_text(meta_path, json.dumps(meta))
            _private_file(meta_path)               # a store made before the private modes
        except OSError:
            pass
        m = {k: v for k, v in meta.items() if k not in ("arrays", "saved", "used", "bytes")}
        return {"tokens": tokens, "arrays": arrays, "meta": m}

    # ---- public
    def put(self, key, blob, where="both"):
        key = _valid_key(key)
        tiers = []
        with self._guard():
            if where in ("both", "ram") and self._ram_put(key, blob):
                tiers.append("ram")
            if where in ("both", "disk") and self._disk_put(key, blob):
                tiers.append("disk")
        return tiers

    def get(self, key):
        """(blob, tier) or (None, None); a disk hit is put in RAM too"""
        key = _valid_key(key)
        with self._guard():
            b = self.ram.get(key)
            if b is not None:
                self.ram.move_to_end(key)
                return b, "ram"
            b = self._disk_get(key)
            if b is not None:
                self._ram_put(key, b)
                return b, "disk"
        return None, None

    def drop(self, key):
        key = _valid_key(key)
        with self._guard():
            hit = self.ram.pop(key, None) is not None
            d = self._dir(key)
            if os.path.isdir(d):
                shutil.rmtree(d, ignore_errors=True)
                hit = True
        return hit

    def list(self):
        with self._guard():
            out = {}
            for k, b in self.ram.items():
                out[k] = {"tokens": len(b["tokens"]), "bytes": _nbytes(b), "tiers": ["ram"]}
            for k in self._disk_keys():
                m = self._disk_meta(k)
                if m is None:
                    continue
                e = out.setdefault(k, {"tokens": m.get("tokens", 0), "bytes": m.get("bytes", 0), "tiers": []})
                e["tiers"].append("disk")
                e["saved"] = round(m.get("saved", 0), 1)
            return out


# ------------------------------------------------------------------ the engines
@contextlib.contextmanager
def _state_guard(V):
    """Serialize a saved-session state copy with other slot engine passes when the view provides a guard."""
    guard = getattr(getattr(V, "eng", None), "state_guard", None)
    if callable(guard):
        cm: Any = guard()
        with cm:
            yield
    else:
        yield


def _backend(K):
    """the object with state_export / state_import for this server, or None"""
    nb = getattr(K, "nanbeige", None)
    if nb is not None:
        for o in (nb.eng, nb):
            if hasattr(o, "state_export"):
                return o
        return None
    if getattr(K, "runner", None) is not None:
        return _Dense(K.runner)
    return None


def fingerprint(K):
    """what a saved state depends on: the engine, the model file, the build and the settings that change the state"""
    from . import __version__
    eng = K.eng
    fp = {"variant": getattr(K, "variant", None), "pack": getattr(K, "pack_id", None), "kindi": __version__,
          "ctx": int(getattr(eng, "ctx", 0) or 0)}
    r = getattr(K, "runner", None)
    if r is not None and getattr(r, "fingerprint", None):
        fp["engine"] = r.fingerprint[0]
    nb = getattr(K, "nanbeige", None)
    if nb is not None:
        path = getattr(nb, "path", None)
        if path and os.path.exists(path):
            st = os.stat(path)
            fp["model"] = "%s:%d" % (os.path.basename(path), st.st_size)
        fp["device"] = "cpu" if getattr(nb, "cpu", False) else "gpu"
        fp["draft"] = bool(getattr(eng, "draft_on", False))
    return fp


def fp_id(fp):
    return hashlib.sha1(json.dumps(fp, sort_keys=True).encode()).hexdigest()[:12]


class _Dense(object):
    """the dense engines' Runner (kindi/cache.py): tokens, the recurrent state and the K/V rows of the active
    conversation"""

    def __init__(self, runner):
        self.r = runner

    def state_export(self):
        from .cache import _host_many, _host_state
        r, eng = self.r, self.r.eng
        # the state at the end of the last request's messages (its boundary checkpoint, before the generation
        # prompt): the next turn renders the reply again with other tokens, so it continues from there (see
        # Runner.turn_end); else the live state
        b = getattr(r, "_boundary", None)
        st = r.ckpt.get(b) if b else None
        if isinstance(b, int) and not isinstance(b, bool) and isinstance(st, tuple) and len(st) == 2 and b <= len(r.tokens):
            n, (Ms, Cs) = b, st
        else:
            n = len(r.tokens)
            if n == 0:
                return None
            Ms, Cs = _host_state(eng.M, eng.conv)
        arrays = {}
        for i, a in enumerate(Ms):
            arrays["M%d" % i] = np.array(a)
        for i, a in enumerate(Cs):
            arrays["C%d" % i] = np.array(a)
        kv = _host_many(list(eng.Kc) + list(eng.Vc), 0, n)       # (rows 0 .. n of every K/V block)
        for i in range(len(eng.Kc)):
            arrays["K%d" % i] = np.array(kv[i])
            arrays["V%d" % i] = np.array(kv[len(eng.Kc) + i])
        return {"tokens": list(r.tokens[:n]), "arrays": arrays,
                "meta": {"kind": "dense", "nM": len(Ms), "nC": len(Cs), "nK": len(eng.Kc)}}

    @staticmethod
    def _validate_blob(eng, blob):
        """Return (n, tokens, Ms, Cs, Ks, Vs) or raise ValueError without touching engine state."""
        if not isinstance(blob, dict):
            raise ValueError("saved state is not a mapping")
        m, a, tokens = blob.get("meta"), blob.get("arrays"), blob.get("tokens")
        if not isinstance(m, dict) or not isinstance(a, dict):
            raise ValueError("saved state is missing metadata or arrays")
        if (m.get("kind") != "dense" or m.get("nM") != len(eng.M) or m.get("nC") != len(eng.conv)
                or m.get("nK") != len(eng.Kc)):
            raise ValueError("not a state of this engine")
        if not isinstance(tokens, (list, tuple)):
            raise ValueError("saved state has invalid tokens")
        if any(isinstance(t, bool) or not isinstance(t, (int, np.integer)) or int(t) < 0 for t in tokens):
            raise ValueError("saved state has invalid tokens")
        n = len(tokens)
        if n >= eng.ctx:
            raise ValueError("the saved state (%d tokens) does not fit the context (%d)" % (n, eng.ctx))
        expected = {"%s%d" % (label, i) for label, dsts in (("M", eng.M), ("C", eng.conv))
                    for i in range(len(dsts))}
        expected |= {"%s%d" % (label, i) for label, dsts in (("K", eng.Kc), ("V", eng.Vc))
                     for i in range(len(dsts))}
        if set(a) != expected:
            raise ValueError("saved state arrays do not match this engine (missing %s, unexpected %s)"
                             % (sorted(expected - set(a)), sorted(set(a) - expected)))
        for label, dsts in (("M", eng.M), ("C", eng.conv)):
            for i, dst in enumerate(dsts):
                src = a["%s%d" % (label, i)]
                if not isinstance(src, np.ndarray):
                    raise ValueError("saved state %s%d is not an array" % (label, i))
                shape = Openings._expected_host_shape(dst)
                if tuple(src.shape) != tuple(shape):
                    raise ValueError("saved state %s%d shape %s does not match engine shape %s"
                                     % (label, i, tuple(src.shape), shape))
                dst_dtype = getattr(dst, "dtype", None)
                if dst_dtype is not None and not hasattr(dst, "parts") and src.dtype != np.dtype(dst_dtype):
                    raise ValueError("saved state %s%d dtype %s does not match engine dtype %s"
                                     % (label, i, src.dtype, np.dtype(dst_dtype)))
        for label, dsts in (("K", eng.Kc), ("V", eng.Vc)):
            for i, dst in enumerate(dsts):
                src = a["%s%d" % (label, i)]
                if not isinstance(src, np.ndarray):
                    raise ValueError("saved state %s%d is not an array" % (label, i))
                shape = (n,) + tuple(Openings._expected_host_shape(dst)[1:])
                if tuple(src.shape) != shape:
                    raise ValueError("saved state %s%d shape %s does not match engine shape %s"
                                     % (label, i, tuple(src.shape), shape))
                dst_dtype = getattr(dst, "dtype", None)
                if dst_dtype is not None and not hasattr(dst, "parts") and src.dtype != np.dtype(dst_dtype):
                    raise ValueError("saved state %s%d dtype %s does not match engine dtype %s"
                                     % (label, i, src.dtype, np.dtype(dst_dtype)))
        Ms = [a["M%d" % i] for i in range(len(eng.M))]
        Cs = [a["C%d" % i] for i in range(len(eng.conv))]
        Ks = [a["K%d" % i] for i in range(len(eng.Kc))]
        Vs = [a["V%d" % i] for i in range(len(eng.Vc))]
        return n, [int(t) for t in tokens], Ms, Cs, Ks, Vs

    def state_import(self, blob):
        from .cache import _to_dev
        r, eng = self.r, self.r.eng
        n, tokens, Ms, Cs, Ks, Vs = self._validate_blob(eng, blob)
        try:
            if r.tokens:
                r._park()                       # the active conversation is kept (parked), as for any other switch
            r._set_state(Ms, Cs)
            for i in range(len(eng.Kc)):
                _to_dev(eng.Kc[i], n, Ks[i])
                _to_dev(eng.Vc[i], n, Vs[i])
        except BaseException:
            reset = getattr(eng, "reset", None)
            if reset is not None:
                try:
                    reset()
                except Exception:  # noqa: BLE001 - rollback must not hide the original failure
                    pass
            r.tokens, r.ckpt = [], {}
            r._turn_saved = None
            r._boundary = None
            raise
        r.tokens = tokens
        r.ckpt = {n: (Ms, Cs)}


class Sessions(object):
    """the server's saved sessions: the store for this engine's fingerprint, and save/restore on the engine"""

    def __init__(self, K, cfg, log=print):
        self.K, self.log = K, log
        self.fp = fingerprint(K)
        root = os.path.join(os.path.expanduser(cfg.get("state_dir") or "~/.kindi/state"), "kv", fp_id(self.fp))
        self.store = Store(root, int(os.environ.get("KINDI_KV_RAM_MB", "2048")),
                           int(os.environ.get("KINDI_KV_DISK_MB", "16384")), log=log)
        self._io_pool: Any = None

    def _view(self, slot):
        views = getattr(self.K, "slot_views", None) or [self.K]
        if not 0 <= int(slot) < len(views):
            raise ValueError("no slot %s (this server has %d)" % (slot, len(views)))
        return views[int(slot)]

    def export(self, key, slot=0):
        """On the engine thread, with the engine lock: snapshot the state for saving."""
        key = _valid_key(key)
        V = self._view(slot)
        b = _backend(V)
        if b is None:
            raise NotSupported("saved sessions are not available on this engine (%s) yet" % getattr(V, "variant", "?"))
        t0 = time.time()
        with V.lock:
            with _state_guard(V):
                blob = b.state_export()
        if blob is None:
            raise ValueError("nothing to save: the engine holds no prompt yet")
        blob["meta"] = dict(blob["meta"], fp=self.fp, tokens=len(blob["tokens"]))
        return key, blob, time.time() - t0

    def store_export(self, key, blob, where, copy_s):
        """On the I/O executor: store a snapshot and return the save response shape."""
        t1 = time.time()
        tiers = self.store.put(key, blob, where)
        if not tiers:
            raise ValueError("the state (%.0f MB) does not fit the %s tier" % (_nbytes(blob) / 2 ** 20, where))
        store_s = time.time() - t1
        self.log("saved session %s: %d tokens, %.0f MB, %s (%.2fs copy, %.2fs store)" % (
            key, len(blob["tokens"]), _nbytes(blob) / 2 ** 20, "+".join(tiers), copy_s, store_s))
        return {"key": key, "tokens": len(blob["tokens"]), "bytes": _nbytes(blob), "tiers": tiers,
                "copy_s": round(copy_s, 3), "store_s": round(store_s, 3)}

    def save(self, key, where="both", slot=0):
        """Save on the caller thread (direct API compatibility; routes split engine and I/O)."""
        key, blob, copy_s = self.export(key, slot)
        return self.store_export(key, blob, where, copy_s)

    def prepare_restore(self, key, slot=0):
        """On the engine thread: validate the key, slot and backend before disk I/O."""
        key = _valid_key(key)
        V = self._view(slot)
        b = _backend(V)
        if b is None:
            raise NotSupported("saved sessions are not available on this engine (%s) yet" % getattr(V, "variant", "?"))
        return key, V, b

    @staticmethod
    def _validate_blob(blob):
        """Reject a malformed saved blob before any backend can mutate engine state."""
        if not isinstance(blob, dict) or not isinstance(blob.get("meta"), dict):
            raise ValueError("the saved state is malformed")
        tokens = blob.get("tokens")
        if not isinstance(tokens, (list, tuple)) or any(
                isinstance(t, bool) or not isinstance(t, (int, np.integer)) or int(t) < 0 for t in tokens):
            raise ValueError("the saved state has invalid tokens")
        arrays = blob.get("arrays")
        if not isinstance(arrays, dict) or any(
                not isinstance(k, str) or not isinstance(v, np.ndarray) for k, v in arrays.items()):
            raise ValueError("the saved state has invalid arrays")
        if "tokens" in blob["meta"]:
            mt = blob["meta"]["tokens"]
            if isinstance(mt, bool) or not isinstance(mt, (int, np.integer)) or int(mt) != len(tokens):
                raise ValueError("the saved state token count does not match its metadata")

    def load_saved(self, key):
        """On the I/O executor: read, validate and fingerprint-check one saved state."""
        t0 = time.time()
        blob, tier = self.store.get(key)
        if blob is None:
            raise KeyError(key)
        self._validate_blob(blob)
        if blob["meta"].get("fp") != self.fp:
            raise PermissionError("the saved state %s is from another model, build or setting: %s" % (
                key, json.dumps(blob["meta"].get("fp"))))
        return blob, tier, time.time() - t0

    def apply_restore(self, V, b, key, blob, tier, read_s):
        """On the engine thread: import a validated blob and return the restore response shape."""
        self._validate_blob(blob)
        t1 = time.time()
        with V.lock:
            with _state_guard(V):
                b.state_import(blob)
        load_s = time.time() - t1
        self.log("restored session %s: %d tokens from %s (%.2fs read, %.2fs load)" % (
            key, len(blob["tokens"]), tier, read_s, load_s))
        return {"key": key, "tokens": len(blob["tokens"]), "from": tier,
                "read_s": round(read_s, 3), "load_s": round(load_s, 3)}

    def restore(self, key, slot=0):
        """Restore on the caller thread (direct API compatibility; routes split engine and I/O)."""
        key, V, b = self.prepare_restore(key, slot)
        blob, tier, read_s = self.load_saved(key)
        return self.apply_restore(V, b, key, blob, tier, read_s)

    def close(self):
        """Stop the private KV I/O executor owned by add_routes (idempotent)."""
        pool = getattr(self, "_io_pool", None)
        if pool is not None:
            self._io_pool = None
            pool.shutdown(wait=True)


def add_routes(app, K, cfg, auth, err, engine_thread, log=print, read_body=None, io_thread=None):
    """the /v1/kv routes on the server's app (engine_thread: the executor every engine call runs on)

    Disk tier work runs on `io_thread` (a callable returning an executor), never on the
    engine thread or the event loop; without one a private single-worker executor is made.
    read_body is the server's bounded JSON-body reader.  Without one, the shared capped
    reader is used so this module never falls back to an unbounded request.json().
    """
    import asyncio

    from fastapi import Request

    owned_io_pool = None
    if io_thread is None:
        import concurrent.futures
        owned_io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="kindi-kv-io")

        def default_io_thread():
            return owned_io_pool
        io_thread = default_io_thread

    S = Sessions(K, cfg, log=log)
    S._io_pool = owned_io_pool
    if owned_io_pool is not None:
        router = getattr(app, "router", None)
        add_handler = getattr(router, "add_event_handler", None) or getattr(app, "add_event_handler", None)
        if add_handler is not None:
            add_handler("shutdown", S.close)
    K.kv_sessions = S

    async def _body(request):
        try:
            if read_body is not None:
                return await read_body(request)
            limit = getattr(request.app.state, "max_body_bytes", http_guard.MAX_BODY_BYTES)
            return await http_guard.read_json_body(request, limit, http_guard.parse_json)
        except http_guard.RequestTooLarge:
            raise
        except ValueError:                    # invalid JSON, depth/node limit or RequestError
            return None

    async def _call(pool, fn, *a):
        try:
            return await asyncio.get_event_loop().run_in_executor(pool(), fn, *a)
        except NotSupported as e:
            return err(501, str(e))
        except KeyError as e:
            return err(404, "no saved session %s" % e)
        except PermissionError as e:
            return err(409, str(e))
        except ValueError as e:
            return err(400, str(e))

    async def _engine(fn, *a):
        return await _call(engine_thread, fn, *a)

    async def _wait_cancelled(future):
        """Wait for a shielded future after cancellation, ignoring further cancellations."""
        while not future.done():
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError:
                continue
            except BaseException:  # noqa: BLE001 - the caller is cancelled; only completion matters
                break

    async def _engine_job(fn, *a):
        """Run an engine mutation and, if the request is cancelled, wait for it before returning.

        The executor future is shielded from the request task so a queued/running engine job keeps
        its slot checked out until the job finishes (the route's finally then releases the view).
        """
        future = asyncio.ensure_future(_engine(fn, *a))
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            await _wait_cancelled(future)
            raise

    async def _io(fn, *a):
        return await _call(io_thread, fn, *a)

    checkout = getattr(K, "checkout_slot", None) if getattr(K, "slot_views", None) else None

    async def _checkout(slot):
        """Hold a named slot view while a KV operation touches it (decode slots only).

        If the request is cancelled while the checkout thread waits for a busy slot, signal it to
        stop and wait for the thread. If it still acquired a view, release that view before
        propagating cancellation so the slot cannot leak.
        """
        if checkout is None:
            return None, None
        loop = asyncio.get_event_loop()
        cancel = threading.Event()
        try:
            params = list(inspect.signature(checkout).parameters.values())
        except (TypeError, ValueError):
            accepts_cancel = False
        else:
            accepts_cancel = (
                any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
                or sum(p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                  inspect.Parameter.POSITIONAL_OR_KEYWORD)
                       for p in params) >= 2
            )

        def acquire():
            if accepts_cancel:
                return checkout(slot, cancel)
            return checkout(slot)

        future = loop.run_in_executor(None, acquire)
        try:
            V = await asyncio.shield(future)
        except asyncio.CancelledError:
            cancel.set()
            await _wait_cancelled(future)
            if future.done() and not future.cancelled():
                try:
                    acquired = future.result()
                except BaseException:  # noqa: BLE001 - checkout failed; nothing to release
                    acquired = None
                if acquired is not None:
                    K.release_slot(acquired)
            raise
        except ValueError as e:
            return None, err(400, str(e))
        except RuntimeError as e:
            return None, err(503, str(e), "server_error")
        if V is None:
            return None, err(503, "request cancelled", "server_error")
        return V, None

    def _begin_kv():
        """Register a KV operation so Kindi.close waits for its engine/view work."""
        begin = getattr(K, "begin_turn", None)
        if not callable(begin):
            return None
        ok = begin()
        return ok

    def _end_kv(tracked):
        if tracked:
            done = getattr(K, "turn_done", None)
            if callable(done):
                done()

    async def kv_save(request: Request):
        if not auth(request):
            return err(401, "invalid API key", "authentication_error")
        try:
            b = await _body(request)
        except http_guard.RequestTooLarge as e:
            return err(413, str(e), "request_too_large")
        if not isinstance(b, dict) or "key" not in b:
            return err(400, "send {\"key\": ...}")
        where = b.get("where", "both")
        if where not in ("both", "ram", "disk"):
            return err(400, "where: both, ram or disk")
        try:
            slot = _slot_param(b.get("slot", 0))
        except ValueError as e:
            return err(400, str(e))
        tracked = _begin_kv()
        if tracked is False:
            return err(503, "server is shutting down", "server_error")
        try:
            V, error = await _checkout(slot)
            if error is not None:
                return error
            try:
                exported = await _engine_job(S.export, str(b["key"]), slot)
            finally:
                if V is not None:
                    # Direct: Slot.release only updates the batcher (no GPU work), and a second
                    # cancel must not kill a queued release job and leak this slot.
                    K.release_slot(V)
            if not (isinstance(exported, tuple) and len(exported) == 3):
                return exported              # an error response from the engine call
            key, blob, copy_s = exported
            return await _io(S.store_export, key, blob, where, copy_s)
        finally:
            _end_kv(tracked)

    async def kv_restore(request: Request):
        if not auth(request):
            return err(401, "invalid API key", "authentication_error")
        try:
            b = await _body(request)
        except http_guard.RequestTooLarge as e:
            return err(413, str(e), "request_too_large")
        if not isinstance(b, dict) or "key" not in b:
            return err(400, "send {\"key\": ...}")
        try:
            slot = _slot_param(b.get("slot", 0))
        except ValueError as e:
            return err(400, str(e))
        tracked = _begin_kv()
        if tracked is False:
            return err(503, "server is shutting down", "server_error")
        try:
            held, error = await _checkout(slot)
            if error is not None:
                return error
            try:
                prepared = await _engine_job(S.prepare_restore, str(b["key"]), slot)
                if not (isinstance(prepared, tuple) and len(prepared) == 3):
                    return prepared          # an error response from the engine call
                key, V, backend = prepared
                loaded = await _io(S.load_saved, key)
                if not (isinstance(loaded, tuple) and len(loaded) == 3):
                    return loaded
                blob, tier, read_s = loaded
                return await _engine_job(S.apply_restore, V, backend, key, blob, tier, read_s)
            finally:
                if held is not None:
                    K.release_slot(held)
        finally:
            _end_kv(tracked)

    async def kv_list(request: Request):
        if not auth(request):
            return err(401, "invalid API key", "authentication_error")
        def listing():
            return {"fingerprint": S.fp, "sessions": S.store.list(),
                    "ram_mb": S.store.ram_cap // 2 ** 20, "disk_mb": S.store.disk_cap // 2 ** 20}
        return await _io(listing)

    async def kv_drop(request: Request, key: str):
        if not auth(request):
            return err(401, "invalid API key", "authentication_error")
        try:
            key = _valid_key(key)
        except ValueError as e:
            return err(400, str(e))
        hit = await _io(S.store.drop, key)
        if not isinstance(hit, bool):
            return hit
        if not hit:
            return err(404, "no saved session %s" % key)
        return {"key": key, "dropped": True}

    app.add_api_route("/v1/kv/save", kv_save, methods=["POST"])
    app.add_api_route("/v1/kv/restore", kv_restore, methods=["POST"])
    app.add_api_route("/v1/kv", kv_list, methods=["GET"])
    app.add_api_route("/v1/kv/{key}", kv_drop, methods=["DELETE"])
    return S


# ------------------------------------------------------------------ the CLI: kindi kv ...
def cli(argv):
    import argparse
    import urllib.error
    import urllib.request
    ap = argparse.ArgumentParser(prog="kindi kv", description="save and restore a running server's sessions")
    ap.add_argument("action", choices=["save", "restore", "list", "rm"])
    ap.add_argument("key", nargs="?")
    ap.add_argument("--url", default=os.environ.get("KINDI_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--where", default="both", choices=["both", "ram", "disk"])
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--api-key", default=os.environ.get("KINDI_API_KEY", ""))
    a = ap.parse_args(argv)
    if a.action != "list" and not a.key:
        ap.error("%s needs a KEY" % a.action)
    base = a.url.rstrip("/")
    if a.action == "list":
        req = urllib.request.Request(base + "/v1/kv")
    elif a.action == "rm":
        req = urllib.request.Request(base + "/v1/kv/" + a.key, method="DELETE")
    else:
        body = {"key": a.key, "slot": a.slot}
        if a.action == "save":
            body["where"] = a.where
        req = urllib.request.Request(base + "/v1/kv/" + a.action, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    if a.api_key:
        req.add_header("Authorization", "Bearer " + a.api_key)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            print(json.dumps(json.loads(r.read()), indent=1))
            return 0
    except urllib.error.HTTPError as e:
        print(e.read().decode("utf-8", "replace"))
        return 1
