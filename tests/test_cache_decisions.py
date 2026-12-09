"""Prompt-cache decisions that need no engine: prefix matching, spacing, parking, eviction,
and the saved-opening K/V restore path."""
import contextlib
import json
import os
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from kindi import cache
from kindi.cache import Runner, _lcp


def bare_runner():
    """A Runner without __init__: only the attributes the decision under test reads."""
    return Runner.__new__(Runner)


def test_longest_common_prefix():
    assert _lcp([], []) == 0
    assert _lcp([1, 2, 3], [1, 2, 9]) == 2
    assert _lcp([1, 2], [1, 2, 3]) == 2
    assert _lcp([9], [1]) == 0


def test_dense_checkpoint_spacing():
    r = bare_runner()
    r.dense, r.dense_limit = 256, 1024
    assert r._dense(0)
    assert r._dense(256)
    assert not r._dense(300)
    assert not r._dense(1024)          # at the limit and above: only the evenly spaced checkpoints
    r.dense = 0
    assert not r._dense(256)


def test_short_conversations_are_not_parked():
    r = bare_runner()
    r.tokens, r.prefix_min, r.park_max = [0] * 511, 512, 3
    r._park()
    assert not hasattr(r, "parked")    # returned before touching any other cache state


def test_parking_disabled_keeps_the_active_conversation():
    r = bare_runner()
    r.tokens, r.prefix_min, r.park_max = [0] * 2048, 512, 0
    r._park()
    assert not hasattr(r, "parked")


def test_enforce_drops_the_oldest_checkpoints_first():
    r = bare_runner()
    r.ckpt = {100: object(), 200: object(), 300: object(), 400: object()}
    r.parked, r.keep_pos = [], []
    r.state_bytes, r.budget = 10, 25
    r.log = lambda *a, **k: None
    r._enforce()
    assert sorted(r.ckpt) == [300, 400]


def test_enforce_never_drops_an_opening_checkpoint():
    r = bare_runner()
    r.ckpt = {100: object(), 200: object(), 300: object(), 400: object()}
    r.parked, r.keep_pos = [], [100]
    r.state_bytes, r.budget = 10, 25
    r.log = lambda *a, **k: None
    r._enforce()
    assert 100 in r.ckpt
    assert len(r.ckpt) == 3            # the 3 newest are kept when nothing else can go


def test_arithmetic_fingerprint_includes_new_compiled_kernels(tmp_path):
    (tmp_path / "new_kernel.cu").write_text("// kernel\n", encoding="utf-8")
    (tmp_path / "new_kernel.c").write_text("/* kernel */\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("not arithmetic\n", encoding="utf-8")
    files = cache._arith_files(str(tmp_path))
    assert "new_kernel.cu" in files and "new_kernel.c" in files
    assert "notes.txt" not in files
    assert "engine.py" in files and "spec.py" in files


class _CupyLikeKv(object):
    """A CuPy-like K/V array: ``.set`` is the in-place path; plain assignment is not."""

    def __init__(self, shape, fill):
        self.data = np.full(shape, fill, dtype=np.float16)
        self.set_calls = 0

    @property
    def shape(self):
        return self.data.shape

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def nbytes(self):
        return self.data.nbytes

    def __getitem__(self, key):
        return _CupyLikeKvSlice(self, key)

    def __setitem__(self, key, value):
        raise AssertionError("Openings.load used a plain CuPy assignment; use _to_dev/.set")

    def set(self, value):
        self.data[...] = value


class _CupyLikeKvSlice(object):
    def __init__(self, parent, key):
        self.parent, self.key = parent, key

    def get(self):
        return self.parent.data[self.key].copy()

    def set(self, value):
        self.parent.data[self.key] = value
        self.parent.set_calls += 1


class _FakeOpeningEngine(object):
    def __init__(self, ctx=8):
        self.ctx = ctx
        self.M = [np.array([1], dtype=np.float32)]
        self.conv = [np.array([2], dtype=np.float32)]
        self.Kc = [_CupyLikeKv((ctx, 2, 2), 3)]
        self.Vc = [_CupyLikeKv((ctx, 2, 2), 4)]


def test_saved_opening_restores_kv_prefix_through_the_cupy_set_path(tmp_path):
    """The disk restore must use CuPy's in-place ``.set`` path for K/V, not ``dst[:p] = host``.

    A plain CuPy assignment from a NumPy array takes a different path and previously left the K/V
    wrong on the real GPU path.  The fake array rejects that assignment, so this test fails if
    ``Openings.load`` regresses while remaining GPU-free.
    """
    eng = _FakeOpeningEngine()
    log = []
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, log.append)
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])

    for a in eng.Kc + eng.Vc:
        a.data.fill(-1)
    p, Ms, Cs = openings.load(openings.key_of(tokens))

    assert p == 3
    assert Ms[0][0] == 7 and Cs[0][0] == 8
    np.testing.assert_array_equal(eng.Kc[0].data[:p], np.full((p, 2, 2), 3, dtype=np.float16))
    np.testing.assert_array_equal(eng.Vc[0].data[:p], np.full((p, 2, 2), 4, dtype=np.float16))
    assert np.all(eng.Kc[0].data[p:] == -1) and np.all(eng.Vc[0].data[p:] == -1)
    assert eng.Kc[0].set_calls == 1 and eng.Vc[0].set_calls == 1


def test_loading_a_saved_opening_does_not_fsync_its_recency_stamp(tmp_path, monkeypatch):
    """A cache hit must not add a disk flush just to update `used`."""
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])

    def no_fsync(fd):
        raise AssertionError("opening load fsynced a recency stamp")

    monkeypatch.setattr(cache.os, "fsync", no_fsync)
    assert openings.load(openings.key_of(tokens))[0] == 3


def test_saved_opening_save_refuses_a_copy_that_does_not_fit_host_ram(monkeypatch, tmp_path):
    """The opening path had no host-RAM guard; a long context could OOM the container."""
    from kindi import hostram

    eng = _FakeOpeningEngine(ctx=8)
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    monkeypatch.setattr(hostram, "available", lambda: 1)
    openings.save([1, 2, 3], [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    assert openings.save_failures == 1
    assert openings.entries == {}


def test_a_saved_opening_fsyncs_its_data_before_publishing(tmp_path, monkeypatch):
    """meta.json was durable; state/tokens could reach the rename without a flush (HIF-3)."""
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    calls = []
    real_fsync = cache.os.fsync

    def count(fd):
        calls.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(cache.os, "fsync", count)
    openings.save([1, 2, 3], [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    assert len(calls) >= 3          # state.npz, tokens.npy and meta.json
    assert openings.load(openings.key_of([1, 2, 3]))[0] == 3


def test_an_opening_save_that_cannot_lock_is_skipped(monkeypatch, tmp_path):
    """A lock timeout/read-only root is a cache miss, not an exception on the request path."""
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)

    @contextlib.contextmanager
    def fail(root):
        raise OSError("lock unavailable")
        yield

    monkeypatch.setattr(cache, "_cache_lock", fail)
    openings.save([1, 2, 3], [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    assert openings.save_failures == 1
    assert openings.entries == {}


def test_saved_opening_save_failure_is_counted(monkeypatch, tmp_path):
    def fail_savez(*args, **kwargs):
        raise RuntimeError("disk full")

    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    monkeypatch.setattr(cache.np, "savez", fail_savez)
    openings.save([1, 2], [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    assert openings.save_failures == 1
    assert openings.entries == {}


def test_saved_opening_save_leaves_no_temporary_directory(tmp_path):
    """An entry is built in `<key>.tmp` and renamed into place, so the startup scan never sees a
    directory that is still being written."""
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    key = openings.key_of(tokens)
    assert os.listdir(openings.root) == [key]
    with open(os.path.join(openings.root, key, "meta.json"), encoding="utf-8") as handle:
        assert json.load(handle)["p"] == 3


def test_a_json_write_keeps_the_old_file_when_the_new_one_cannot_finish(monkeypatch, tmp_path):
    """`meta.json` decides whether a saved opening exists: a write that dies half-way must leave the
    previous one readable, not a truncated file the startup scan drops (and not a stray .tmp)."""
    target = tmp_path / "meta.json"
    target.write_text('{"p": 3}', encoding="utf-8")

    def half_then_fail(obj, handle):
        handle.write('{"p": ')
        raise RuntimeError("disk full")

    monkeypatch.setattr(cache.json, "dump", half_then_fail)
    with pytest.raises(RuntimeError):
        cache._dump_json(str(target), {"p": 4})
    with open(target, encoding="utf-8") as handle:
        assert json.load(handle) == {"p": 3}
    assert os.listdir(tmp_path) == ["meta.json"]


def test_a_save_is_never_visible_under_its_final_name_until_complete(monkeypatch, tmp_path):
    """`save` used to write straight into the final directory, so a crash after `np.savez` left a
    `state.npz` with no `meta.json`: an entry the scan skips and nothing ever deletes. Writing
    into `<key>.tmp` and renaming it is what makes a partial entry unobservable from outside."""
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    keys, real_savez = [], cache.np.savez

    def check_then_save(path_real, **arrays):
        keys.append(os.path.basename(os.path.dirname(path_real)))
        assert keys[-1].endswith(".tmp"), keys      # still aside, under no final name
        assert not os.path.exists(os.path.join(openings.root, keys[-1][:-4])), keys
        return real_savez(path_real, **arrays)

    monkeypatch.setattr(cache.np, "savez", check_then_save)
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    assert keys and keys[0] == openings.key_of(tokens) + ".tmp"
    assert os.listdir(openings.root) == [openings.key_of(tokens)]


def test_a_save_that_dies_before_the_rename_leaves_nothing_behind(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise RuntimeError("disk full")

    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    monkeypatch.setattr(cache, "_dump_json", fail)
    openings.save([1, 2], [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    assert openings.save_failures == 1 and openings.entries == {}
    assert os.listdir(openings.root) == []


def test_an_opening_left_half_written_by_a_crash_is_removed_at_startup(tmp_path):
    root = tmp_path / "openings"
    half = root / "deadbeef.tmp"
    half.mkdir(parents=True)
    (half / "state.npz").write_bytes(b"PK\x03\x04 truncated")
    openings = cache.Openings(_FakeOpeningEngine(), str(root), 4, lambda *a: None)
    assert openings.entries == {}
    assert not half.exists()          # skipped as an entry, but also reclaimed: otherwise it is disk nobody frees


def test_startup_scan_waits_for_a_live_cache_writer(tmp_path):
    """The startup `.tmp` purge is not allowed to delete a save that is still being written."""
    root = tmp_path / "openings"
    root.mkdir()
    live = root / "live.tmp"
    live.mkdir()
    (live / "state.npz").write_bytes(b"still being written")
    started, finished, errors = threading.Event(), threading.Event(), []

    def construct():
        started.set()
        try:
            cache.Openings(_FakeOpeningEngine(), str(root), 4, lambda *a: None)
        except BaseException as e:       # noqa: BLE001 - the assertion below reports it
            errors.append(e)
        finally:
            finished.set()

    with cache._cache_lock(root):
        thread = threading.Thread(target=construct)
        thread.start()
        assert started.wait(2)
        assert not finished.wait(0.2), "startup scan did not wait for the cache writer lock"
        assert live.exists()
    assert finished.wait(5)
    thread.join(5)
    assert not errors, errors
    assert not live.exists()


def test_metadata_writes_use_distinct_temporary_paths(tmp_path, monkeypatch):
    """Two metadata writes must not share `meta.json.tmp` and remove each other's file."""
    target = tmp_path / "meta.json"
    first_started, release_first, seen = threading.Event(), threading.Event(), []
    real_dump = cache.json.dump

    def blocking_dump(obj, handle):
        seen.append(os.path.basename(handle.name))
        if len(seen) == 1:
            first_started.set()
            assert release_first.wait(5)
        return real_dump(obj, handle)

    monkeypatch.setattr(cache.json, "dump", blocking_dump)
    first = threading.Thread(target=cache._dump_json, args=(str(target), {"p": 1}))
    first.start()
    assert first_started.wait(2)
    cache._dump_json(str(target), {"p": 2})
    release_first.set()
    first.join(5)
    assert not first.is_alive()
    assert len(seen) == 2 and seen[0] != seen[1], seen
    assert all(name.endswith(".tmp") and name != "meta.json.tmp" for name in seen), seen
    assert json.loads(target.read_text(encoding="utf-8"))["p"] in (1, 2)
    assert [name for name in os.listdir(tmp_path) if name.endswith(".tmp")] == []


def _rewrite_opening_state(openings, key, mutate):
    path = os.path.join(openings.root, key, "state.npz")
    with np.load(path) as z:
        arrays = {name: z[name] for name in z.files}
    mutate(arrays)
    np.savez(path, **arrays)


def test_saved_opening_load_rejects_a_shape_mismatch_without_copying_state(tmp_path):
    eng = _FakeOpeningEngine()
    log = []
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, log.append)
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    key = openings.key_of(tokens)
    _rewrite_opening_state(openings, key,
                           lambda a: a.update(K0=np.zeros((2, 2, 2), dtype=np.float16)))

    with pytest.raises(ValueError, match="K0 shape"):
        openings.load(key)

    assert eng.M[0][0] == 1 and eng.conv[0][0] == 2
    assert eng.Kc[0].set_calls == 0 and eng.Vc[0].set_calls == 0


def test_saved_opening_load_rejects_missing_state_keys(tmp_path):
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None)
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    key = openings.key_of(tokens)
    _rewrite_opening_state(openings, key, lambda a: a.pop("V0"))

    with pytest.raises(ValueError, match="state keys"):
        openings.load(key)
    assert eng.Kc[0].set_calls == 0


def test_saved_opening_load_rejects_a_foreign_engine_fingerprint(tmp_path):
    eng = _FakeOpeningEngine()
    openings = cache.Openings(eng, str(tmp_path / "openings"), 4, lambda *a: None,
                              fingerprint=("engine-a", {"config": "a"}))
    tokens = [11, 12, 13]
    openings.save(tokens, [np.array([7], dtype=np.float32)], [np.array([8], dtype=np.float32)])
    key = openings.key_of(tokens)
    meta_path = os.path.join(openings.root, key, "meta.json")
    meta = json.loads(open(meta_path).read())
    meta["engine"] = "engine-b"
    json.dump(meta, open(meta_path, "w"))

    with pytest.raises(ValueError, match="another engine"):
        openings.load(key)
    assert eng.M[0][0] == 1


def test_engine_fingerprint_hashes_every_compiled_kernel():
    here = os.path.dirname(os.path.abspath(cache.__file__))
    _, description = cache.engine_fingerprint(SimpleNamespace(), {"head": "exact"})
    compiled = {name for name in os.listdir(here) if name.endswith((".cu", ".c"))}
    assert compiled <= set(description["code"])
    assert "engine.py" in description["code"]


def test_runner_metrics_report_budget_held_and_drops():
    r = bare_runner()
    r.budget, r.state_bytes = 10_000, 100
    r.ckpt = {0: object(), 64: object()}
    r.parked = [{"ckpt": {}, "kv_bytes": 50}]
    r.peak_bytes = r.evictions = r.evicted_bytes = r.checkpoints_dropped = r.parked_dropped = 0
    m = r.metrics()
    assert m["budget_bytes"] == 10_000
    assert m["used_bytes"] == 2 * 100 + 100 + 50   # checkpoints + parked end state + parked K/V
    assert m["peak_bytes"] == m["used_bytes"]
    assert m["checkpoints"] == 2 and m["parked"] == 1
    assert m["evictions"] == m["evicted_bytes"] == 0
    r.peak_bytes = 999                                # the peak never goes down
    assert r.metrics()["peak_bytes"] == 999


def test_runner_metrics_count_parked_drops():
    r = bare_runner()
    r.budget, r.state_bytes = 10_000, 100
    r.ckpt, r.parked = {}, [{"ckpt": {}, "kv_bytes": 30, "session": None}]
    r.peak_bytes = r.evictions = r.evicted_bytes = r.checkpoints_dropped = r.parked_dropped = 0
    r._drop_parked()
    m = r.metrics()
    assert m["parked"] == 0 and m["parked_dropped"] == 1
    assert m["evicted_bytes"] == 100 + 30


# ---------- shared parked K/V blocks ----------

def _share_runner(n_tok=2000, prefix=1536):
    """A Runner whose engine's K/V hold fixed row values, so parked rows are verifiable."""
    r = bare_runner()
    eng = SimpleNamespace(ctx=8192, M=[], conv=[])
    eng.Kc = [np.full((n_tok, 2, 2), 3, dtype=np.float16)]
    eng.Vc = [np.full((n_tok, 2, 2), 4, dtype=np.float16)]
    r.eng = eng
    r.tokens = list(range(prefix)) + list(range(100000, 100000 + n_tok - prefix))
    r.prefix_min, r.park_max, r.session = 1, 10, None
    r.slot = None
    r.state_bytes = 10
    r.budget = 1 << 62
    r.kv_tok = 16
    r.ckpt, r.parked, r.keep_pos = {}, [], []
    r._kv_blocks = {}
    r.log = lambda *a, **k: None
    return r


def test_parked_conversations_share_their_prefix_blocks():
    r1 = _share_runner()
    r1._park()
    one = len(r1._kv_blocks)
    assert one == 1                                     # 1536 tokens = one full 1024 block + a tail
    assert r1._kv_blocks[r1.parked[0]["block_keys"][0]]["refs"] == 1

    # a second conversation with the same 1536-token prefix parks: the shared blocks are
    # referenced again, not copied (one new block set for the tail not shared is impossible here:
    # only the tail differs, and the tail is per-entry, not in the block store).
    r2 = _share_runner()
    r2.tokens = list(range(1536)) + list(range(200000, 200000 + 2000 - 1536))
    r2._kv_blocks = r1._kv_blocks
    r2._park()
    # the second park adds exactly ONE reference per shared block, no new block
    assert len(r2._kv_blocks) == one
    for k in r2.parked[0]["block_keys"]:
        assert r2._kv_blocks[k]["refs"] == 2
    # the tail is relative to the block floor (1024), not the prefix: 2000 - 1024 = 976 rows per entry,
    # and it lives in the entry, not in the block store
    assert len(r2.parked[0]["tail"][0][1]) == 1 and r2.parked[0]["tail"][0][1][0].shape[0] == 976


def test_shared_blocks_restore_the_same_rows():
    r = _share_runner()
    r._park()
    P = r.parked[0]
    Ks, Vs = r._parked_kv(P)
    n = len(P["tokens"])
    assert np.array_equal(Ks[0], np.full((n, 2, 2), 3, dtype=np.float16))
    assert np.array_equal(Vs[0], np.full((n, 2, 2), 4, dtype=np.float16))
    # after a positional slice restore (what _unpark does) the prefix still matches
    pos = 1200
    assert np.array_equal(Ks[0][:pos], np.full((pos, 2, 2), 3, dtype=np.float16))


def test_unpark_restores_a_multi_block_conversation():
    """The parked K/V is rebuilt before its block references are released."""
    r = _share_runner(n_tok=2000, prefix=1536)
    r._park()
    r._unpark(0, 2000)
    assert len(r.tokens) == 2000
    assert np.array_equal(r.eng.Kc[0], np.full((2000, 2, 2), 3, dtype=np.float16))
    assert np.array_equal(r.eng.Vc[0], np.full((2000, 2, 2), 4, dtype=np.float16))


def test_failed_unpark_keeps_the_parked_entry_and_its_blocks():
    """A device failure during resume must leave the conversation retryable."""
    r = _share_runner(n_tok=2000, prefix=1536)
    r._park()
    blocks = dict(r._kv_blocks)

    def fail(n=None):
        raise RuntimeError("device upload failed")

    r.eng.state_restored = fail
    with pytest.raises(RuntimeError, match="device upload failed"):
        r._unpark(0, 2000)
    assert len(r.parked) == 1
    assert set(r._kv_blocks) == set(blocks)
    assert all(r._kv_blocks[k] is blocks[k] for k in blocks)


def test_drop_releases_the_shared_blocks():
    r = _share_runner()
    r._park()
    assert r._kv_blocks
    r._drop_parked()
    assert not r.parked and r._kv_blocks == {}      # refcount hit zero: blocks dropped with the entry


def test_three_parked_sessions_share_their_opening_blocks():
    """Prior-art #6 mechanism: parked sessions sharing a prefix store its K/V blocks once.

    (Not asserted: the original <=1.2x host-RAM gate. It is unsatisfiable in this architecture:
    the 90% dedupe rule only lets sibling sessions coexist if each has >=456 post-opening tokens,
    and the per-conversation end state is not shared; see docs/ROADMAP.md.)
    """
    r = _share_runner(n_tok=4596, prefix=4096)
    r.eng.Kc = [np.full((4596, 2, 2), 1, dtype=np.float16)]
    r.eng.Vc = [np.full((4596, 2, 2), 1, dtype=np.float16)]
    r.tokens = list(range(4096)) + list(range(50000, 50500))   # one shared 4K opening, 500-token tail
    r._park()
    for i, start in enumerate((100000, 200000)):
        r.tokens = list(range(4096)) + list(range(start, start + 500))
        r.eng.Kc = [np.full((4596, 2, 2), i + 2, dtype=np.float16)]
        r.eng.Vc = [np.full((4596, 2, 2), i + 2, dtype=np.float16)]
        r._park()
    assert len(r.parked) == 3
    assert len(r._kv_blocks) == 4                         # four 1024-blocks, referenced 3 times each
    assert all(b["refs"] == 3 for b in r._kv_blocks.values())
    # per-block K held the distinct host values of the conversation that stored it (i==0 => 1)
    assert np.all(r._kv_blocks[r.parked[0]["block_keys"][0]]["K"][0] == 1)
    # and the shared blocks cost exactly one session's worth of K/V (not three)
    assert len(r._kv_blocks) * 1024 * r.kv_tok == 4096 * r.kv_tok
