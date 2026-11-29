# SPDX-License-Identifier: AGPL-3.0-only
"""The CP1 batch arena is one process-global allocation, so its reuse key is a safety property.

The 2026-11-26 audit's HIGH finding: `batch_prepare` in `kindi/kcpu.c` reused the arena whenever
the row count, width and context matched, but it sizes `B.soff`/`B.SNAP` (and a dozen scratch rows)
from the *whole* geometry - layer count, head counts, the per-layer GDN state width, the vocabulary.
`kc_step_batch` then copies each GDN layer's state at the offsets of whoever allocated the arena:

    memcpy(B.SNAP + B.soff[il], L->M, mb); memcpy(... + mb, L->conv, cb);

A second Model with the same width and context and a larger layer count or per-layer state takes
those offsets past the end of `B.SNAP` - a silent out-of-bounds write, not an error. Two same-width
engines in one process is the reachable case: a verifier beside a second engine, or a server holding
two packs. (A recycled heap address for a freed Model makes the pointer alone insufficient too.)

These tests pin the reuse contract with two synthetic Models and no pack load; the arena probes
(`kc_batch_prepare`, `kc_batch_reuse_ok`, `kc_batch_release`) exist for exactly this.
"""
import ctypes
import os
import shutil
from pathlib import Path

import pytest

from kindi import cpu

SRC = Path(__file__).resolve().parents[1] / "kindi" / "kcpu.c"


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    """The CPU library built from this source, with the arena probes bound."""
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("arena")
    cc = cpu._find_cc()
    if not os.path.isabs(cc) and not shutil.which(cc):
        pytest.skip("no compiler to build the CPU library")
    if os.name == "nt":
        mp.setenv("KINDI_CC", cc)
    mp.setenv("KINDI_CPU_CACHE", str(tmp))
    isa = "avx2-fma-f16c" if cpu.cpu_tier() in ("avx2-fma-f16c", "unknown") else "avx2-f16c-no-fma"
    mp.setenv("KINDI_CPU_ISA", isa)
    cpu._build(str(SRC), str(cpu._so_path(str(tmp), isa)), isa=isa)
    library = cpu._lib()
    try:
        library.kc_batch_prepare.argtypes = [ctypes.POINTER(cpu.Model), ctypes.c_int]
        library.kc_batch_prepare.restype = ctypes.c_int
        library.kc_batch_reuse_ok.argtypes = [ctypes.POINTER(cpu.Model), ctypes.c_int]
        library.kc_batch_reuse_ok.restype = ctypes.c_int
        library.kc_batch_release.argtypes = []
        library.kc_batch_release.restype = ctypes.c_int
        library.kc_state_len.argtypes = [ctypes.POINTER(cpu.Model)]
        library.kc_state_len.restype = ctypes.c_int
    except AttributeError:
        mp.undo()
        pytest.skip("this CPU library predates the arena probes")
    yield library
    mp.undo()


@pytest.fixture(autouse=True)
def _fresh_arena(lib):
    """One arena per test: the module-scoped library keeps it alive across tests, and a leftover
    arena from a test with the same geometry would make a mutation look safe."""
    lib.kc_batch_release()
    yield
    lib.kc_batch_release()


def _model(nl, d=64, nff=64, nh=2, nhkv=2, nv=8, hk=4, cc=32, ctx=8, vocab=16, attn_every=4,
           alloc=None):
    """A tiny synthetic Model: no matrices, just the geometry the arena sizes itself from.

    Keeps its own Layer array alive through the returned tuple; `batch_prepare` reads only `is_attn`
    and `gate.R` per layer, plus `head.R` for the vocabulary. `alloc` sizes the Layer array larger
    than `NL`, so a test that raises `NL` later reads layers it really allocated.
    """
    layers = (cpu.Layer * (alloc or nl))()
    for i in range(nl):
        layers[i].is_attn = 1 if attn_every and (i + 1) % attn_every == 0 else 0
        layers[i].gate.R = 4
    m = cpu.Model()
    for name, value in (("D", d), ("NL", nl), ("NFF", nff), ("NH", nh), ("NHKV", nhkv),
                        ("HD", d // 8), ("NK", 2), ("HK", hk), ("NV", nv), ("CONV_CH", cc),
                        ("HB", 1), ("ctx", ctx), ("vocab", vocab)):
        setattr(m, name, value)
    m.L = ctypes.cast(layers, ctypes.POINTER(cpu.Layer))
    m.head.R = vocab
    return m, layers


def test_two_live_engines_never_share_the_arena(lib):
    """Two Models of the same width and context are two addresses, so the pointer already separates
    them; that is what makes the arena usable at all for a draft/verify pair."""
    a, keep_a = _model(2)
    b, keep_b = _model(3)                    # same D/ctx, one more GDN layer
    assert ctypes.addressof(a) != ctypes.addressof(b)
    assert lib.kc_batch_prepare(ctypes.byref(a), 5) == 1
    assert lib.kc_batch_reuse_ok(ctypes.byref(a), 5) == 1, "the arena it was built for must reuse"
    assert lib.kc_batch_reuse_ok(ctypes.byref(b), 5) == 0


def test_a_recycled_address_with_a_different_layer_count_does_not_reuse(lib):
    """The HIGH finding. A freed Engine hands its Model address back to the allocator, so the next
    Engine can be a *different* model at the *same* address - exactly what the arena sees here:
    one address, geometry changed under it. Layer count is part of the key today; keep it."""
    m, keep = _model(2, alloc=3)             # room for the third layer the mutation claims
    assert lib.kc_batch_prepare(ctypes.byref(m), 5) == 1
    before = lib.kc_state_len(ctypes.byref(m))
    m.NL = 3                                 # the arena's SNAP/soff sized 2 layers, not 3
    assert lib.kc_state_len(ctypes.byref(m)) > before
    assert lib.kc_batch_reuse_ok(ctypes.byref(m), 5) == 0, (
        "a batch would memcpy the third GDN layer's state at offsets from a 2-layer table, past "
        "the end of B.SNAP")


def test_a_recycled_address_with_a_wider_state_does_not_reuse(lib):
    """Same address, same layer count, wider SSM: every SNAP block grows, and the old rule (rows,
    width, context) accepted it - the arena then holds too few floats per layer."""
    m, keep = _model(3, nv=8)
    assert lib.kc_batch_prepare(ctypes.byref(m), 5) == 1
    before = lib.kc_state_len(ctypes.byref(m))
    m.NV = 16
    assert lib.kc_state_len(ctypes.byref(m)) > before
    assert lib.kc_batch_reuse_ok(ctypes.byref(m), 5) == 0


def test_a_recycled_address_with_another_geometry_does_not_reuse(lib):
    """Every field batch_prepare() sizes from: head width (MM/QN/ATT rows), the vocabulary (LOG),
    the FFN width, the conv/GDN widths."""
    for change, value in (("head.R", 64), ("NH", 4), ("NFF", 128), ("CONV_CH", 64), ("HK", 8),
                          ("HD", 16), ("NK", 8), ("NHKV", 4), ("HB", 2)):
        m, keep = _model(3)
        assert lib.kc_batch_prepare(ctypes.byref(m), 5) == 1
        target, _, field = change.partition(".")
        if field:
            setattr(getattr(m, target), field, value)     # the head rows size B.LOG/B.vocab
        else:
            setattr(m, change, value)
        assert lib.kc_batch_reuse_ok(ctypes.byref(m), 5) == 0, (
            "%s changed under the arena; a batch would index scratch sized for the old value" % change)


def test_more_rows_than_allocated_is_never_reused(lib):
    """`B.nt >= nt` is the one part of the old key that was right; keep it."""
    m, keep = _model(3)
    assert lib.kc_batch_prepare(ctypes.byref(m), 2) == 1
    assert lib.kc_batch_reuse_ok(ctypes.byref(m), 2) == 1
    assert lib.kc_batch_reuse_ok(ctypes.byref(m), 8) == 0


def test_release_owned_leaves_another_models_arena_alone(lib):
    """Engine.close()/__del__ used to drop the global arena whoever owned it, so one Engine's
    teardown could free B (and its SNAP) out from under another live Engine that was batching."""
    if not hasattr(lib, "kc_batch_release_owned"):
        pytest.skip("this CPU library predates the owner-checked release")
    lib.kc_batch_release_owned.argtypes = [ctypes.POINTER(cpu.Model)]
    lib.kc_batch_release_owned.restype = ctypes.c_int
    a, keep_a = _model(2)
    b, keep_b = _model(3)
    assert lib.kc_batch_prepare(ctypes.byref(a), 5) == 1
    assert lib.kc_batch_release_owned(ctypes.byref(b)) == 0
    assert lib.kc_batch_reuse_ok(ctypes.byref(a), 5) == 1, "b's close must not free a's arena"
    assert lib.kc_batch_release_owned(ctypes.byref(a)) == 0
    assert lib.kc_batch_reuse_ok(ctypes.byref(a), 5) == 0, "a's own close does free it"


def test_a_wide_head_or_gate_input_is_accepted(lib):
    """The pair-table row stride was sized from max(D, NFF)/2, but attn_b (NH*HD) and gdn_b
    (NV*HK) can both be wider, and pair_tables() then filled past the row. Here NH*HD (128) is
    twice D and NFF, the geometry that used to overflow; the arena must still prepare."""
    m, keep = _model(3, d=64, nff=64, nh=16, nhkv=2)
    assert m.NH * (m.D // 8) > max(m.D, m.NFF)
    assert lib.kc_batch_prepare(ctypes.byref(m), 5) == 1
    assert lib.kc_batch_reuse_ok(ctypes.byref(m), 5) == 1


def test_release_frees_the_arena_and_the_next_prepare_rebuilds_it(lib):
    """Engine teardown calls kc_batch_release; the arena must come back for whoever batches next."""
    a, keep_a = _model(2)
    b, keep_b = _model(3)
    assert lib.kc_batch_prepare(ctypes.byref(a), 5) == 1
    assert lib.kc_batch_release() == 0
    assert lib.kc_batch_reuse_ok(ctypes.byref(a), 5) == 0, "a released arena fits nobody"
    assert lib.kc_batch_release() == 0, "release is idempotent"
    assert lib.kc_batch_prepare(ctypes.byref(b), 5) == 1
    assert lib.kc_batch_reuse_ok(ctypes.byref(b), 5) == 1
    assert lib.kc_batch_prepare(ctypes.byref(a), 5) == 1, "and it is re-sized for the older model"

def test_an_allocation_that_fails_is_not_a_prepared_arena(lib):
    """`batch_prepare` documents 0 on ENOMEM; it used to report success with a NULL buffer.

    `b_rows()` returns 0 and records nothing, so the loop over `keep_p` could never see a failed
    allocation - and because `B.owner` was already set, `batch_fits()` then handed the half-built
    arena back as a cache hit forever, so the first batch would write through NULL instead of
    returning -2.
    """
    m, keep = _model(2, ctx=8)
    m.head.R = (1 << 31) - 1              # B.LOG = 8 rows x 2^31 floats: 64 GiB, nobody grants this
    rc = lib.kc_batch_prepare(ctypes.byref(m), 8)
    if rc == 1:                           # a host whose allocator overcommits that far
        lib.kc_batch_release()
        pytest.skip("this allocator granted the 64 GiB request")
    assert rc == 0
    assert lib.kc_batch_reuse_ok(ctypes.byref(m), 8) == 0, "a half-built arena must not look reusable"

def _bind(lib, name, argtypes, restype):
    if not hasattr(lib, name):
        pytest.skip("this CPU library predates %s" % name)
    fn = getattr(lib, name)
    fn.argtypes = argtypes
    fn.restype = restype
    return fn


def test_the_pair_table_stride_covers_the_widest_gemv_input(lib):
    """K4: the stride is (B.MW + 1) / 2 with MW = max(D, NFF, NV*HK, NH*HD), not max(D, NFF).

    `pair_tables()` fills one row of B.TAB with C/2 eight-float entries for an input of C values, so
    the stride must cover every width a batched GEMV is fed: the head-down input (D), the FFN down
    (NFF), attn_b's q/k row (NH*HD) and gdn_b's gated channel row (NV*HK). Sizing it from max(D, NFF)
    left the wider two writing past their row, and only success was pinned before this.
    """
    probe = _bind(lib, "kc_batch_pair_rows", [ctypes.POINTER(cpu.Model)], ctypes.c_int)
    cases = [
        (_model(3), (64, 64, 32, 16)),                 # D ties NFF; NV*HK is the wider input
        (_model(3, nh=16), (64, 64, 32, 128)),         # NH*HD: the width the old stride missed
        (_model(3, nv=16, hk=8), (64, 64, 128, 16)),   # NV*HK
        (_model(3, nff=192), (64, 192, 32, 16)),       # NFF
    ]
    for (m, _keep), expected in cases:
        widths = (m.D, m.NFF, m.NV * m.HK, m.NH * m.HD)
        assert widths == expected, "the fixture geometry changed"
        assert lib.kc_batch_prepare(ctypes.byref(m), 3) == 1
        want = (max(widths) + 1) // 2
        got = probe(ctypes.byref(m))
        assert got == want, "pair stride %d, but the widest GEMV input (%d) needs %d" % (
            got, max(widths), want)
        for w in widths:                          # every input fits its row, with no assumption about which one
            assert got * 2 >= w
        lib.kc_batch_release()


def test_the_replay_scratch_holds_one_slot_per_thread(lib):
    """K6: R1/R2/R3 are sized by omp_get_max_threads() at prepare time, not by a fixed 64.

    The replay is indexed by omp_get_thread_num() and writes `max(CC, 2*NK*HK)` floats (R1),
    `2*NK*HK` (R2) and `2*NV` (R3) per slot, so a 64-slot assumption silently ran past the scratch
    on a machine that can start more threads, and wasted memory on one that cannot.
    """
    slots = _bind(lib, "kc_batch_replay_slots",
                  [ctypes.POINTER(cpu.Model)] + [ctypes.POINTER(ctypes.c_int)] * 4, ctypes.c_int)
    threads_probe = _bind(lib, "kc_omp_threads", [], ctypes.c_int)
    m, keep = _model(3, cc=32, nv=8, hk=4)
    assert lib.kc_batch_prepare(ctypes.byref(m), 3) == 1
    rt, r1, r2, r3 = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    assert slots(ctypes.byref(m), ctypes.byref(rt), ctypes.byref(r1), ctypes.byref(r2),
                 ctypes.byref(r3)) == 0
    threads = max(1, threads_probe())
    qk = 2 * m.NK * m.HK
    assert rt.value == threads, "scratch slots %d, but omp can start %d threads" % (rt.value, threads)
    assert r1.value == threads * max(m.CONV_CH, qk)
    assert r2.value == threads * qk
    assert r3.value == threads * 2 * m.NV
    other, keep_other = _model(2)                 # somebody else's arena is not described by these numbers
    assert slots(ctypes.byref(other), ctypes.byref(rt), ctypes.byref(r1), ctypes.byref(r2),
                 ctypes.byref(r3)) == -1


def test_step_batch_refuses_bounds_before_it_prepares_the_arena(lib):
    """The batched entry point's bounds: row count, position range and token ids.

    Each is checked before the arena or any weight is touched, so a refused call leaves the model
    exactly as it was. A token id past `emb.R` would make embed_b read past its W/S; a position past
    `ctx` would write the K/V cache off the end. The last two calls carry in-range bounds and stop
    at the stack guard (HD > 512 -> -5), which proves the bounds themselves accept a legal batch.
    """
    step = _bind(lib, "kc_step_batch",
                 [ctypes.POINTER(cpu.Model), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                  ctypes.c_int, ctypes.POINTER(ctypes.c_int)], ctypes.c_int)
    m, keep = _model(3, ctx=8)
    m.emb.R = 16
    m.HD = 1024                     # past attn_b's tmp[512]: a legal batch stops at batch_check (-5)
    good = (ctypes.c_int * 8)(0, 1, 2, 3)
    out = (ctypes.c_int * 8)()

    def run(toks, nt, pos0):
        return step(ctypes.byref(m), toks, nt, pos0, out)

    assert step(ctypes.byref(m), None, 2, 0, out) == -1
    assert step(ctypes.byref(m), good, 2, 0, None) == -1
    for nt in (0, 1, 9):                        # 2 <= nt <= KC_MAXB (8)
        assert run(good, nt, 0) == -1, "nt=%d must be refused" % nt
    assert run(good, 2, -1) == -1
    assert run(good, 2, 7) == -1, "7 + 2 rows do not fit ctx 8"
    assert run((ctypes.c_int * 2)(-1, 0), 2, 0) == -1
    assert run((ctypes.c_int * 2)(16, 0), 2, 0) == -1, "emb.R is 16"
    assert lib.kc_batch_reuse_ok(ctypes.byref(m), 2) == 0, (
        "a refused batch must not have prepared an arena")
    assert run(good, 2, 0) == -5, "in-range bounds must reach the stack guard, not -1"
    assert run(good, 8, 0) == -5, "the largest legal batch must reach it too"


def test_plain_decode_refuses_a_token_or_position_outside_the_model(lib):
    """kc_step()'s guards, before it opens the OpenMP region or reads embed.W: a token id outside
    emb.R or a position outside ctx would read the embedding or write the cache out of bounds."""
    step = _bind(lib, "kc_step",
                 [ctypes.POINTER(cpu.Model), ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_int)
    m, keep = _model(3, ctx=8)
    m.emb.R = 16
    assert step(None, 0, 0, 0) == -1
    assert step(ctypes.byref(m), -1, 0, 0) == -1
    assert step(ctypes.byref(m), 16, 0, 0) == -1
    assert step(ctypes.byref(m), 0, -1, 0) == -1
    assert step(ctypes.byref(m), 0, 8, 0) == -1


def test_a_damaged_weight_code_is_clamped_to_the_zero_pair(lib):
    """The 4-bit code clamp: codes 9..15 are unused, and the W0/W1 tables hold only 9 entries.

    `embed()` and `embed_b()` do `if(code > 8) code = 8`, because 8 is the both-zero pair. A corrupt
    or future pack with a 9..15 nibble must then produce zeros, not index W0[15]. A row of code 15
    through kc_embed() is the cheapest way to see it: with the clamp the whole token vector is 0.0,
    without it the table is read past its end. The code-0 call is the control that proves the same
    harness really runs embed().
    """
    embed = _bind(lib, "kc_embed", [ctypes.POINTER(cpu.Model), ctypes.c_int], None)

    def token_vector(code):
        m, keep = _model(1, d=64, vocab=8)
        m.HB = 8
        words = (ctypes.c_uint32 * 64)()
        for i in range(64):
            words[i] = code * 0x11111111          # every nibble in every word is `code`
        scale = (ctypes.c_float * 8)(*[1.0] * 8)
        m.emb.W = ctypes.cast(words, cpu.PU8)
        m.emb.S = ctypes.cast(scale, cpu.PF)
        m.emb.C, m.emb.R = 128, 8
        folded = (ctypes.c_float * 128)()          # one 128-channel group
        h = (ctypes.c_float * 64)()
        sD = (ctypes.c_float * 64)(*[1.0] * 64)
        m.m = ctypes.cast(folded, cpu.PF)
        m.h = ctypes.cast(h, cpu.PF)
        m.sD = ctypes.cast(sD, cpu.PF)
        embed(ctypes.byref(m), 3)
        return m, (keep, words, scale, folded, h, sD), list(h)

    control, keep_control, h0 = token_vector(0)
    assert any(x != 0.0 for x in h0), "the harness did not run embed(): code 0 gives a nonzero row"
    damaged, keep_damaged, h15 = token_vector(15)
    assert h15 == [0.0] * 64, "code 15 must be the both-zero pair, got %r" % (h15[:8],)
