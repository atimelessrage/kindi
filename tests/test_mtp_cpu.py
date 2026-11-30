"""The CPU MTP head's arithmetic and its draft scoring, without a 6.8 GB pack.

The head's real weights and acceptance numbers live in the tracked evidence page
`docs/benchmarks/2026-11-25-i7-8086k-27b-cpu-mtp/` (claim `mtp-cpu-20261125`, made with
`tools/mtp_cpu_bench.py`; no speed claim); these tests pin the pieces that can go
silently wrong: the Q4_0 layout and the C GEMV built on it, the
folded-input transform, the Hadamard block transform, and the scoring loop's bookkeeping.
"""
import numpy as np

from kindi import cpu, mtp_cpu


def _q4_bytes(rows, cols, seed=3):
    rng = np.random.RandomState(seed)
    nb = cols // 32
    d = rng.uniform(0.005, 0.02, size=(rows, nb)).astype(np.float16)
    qs = rng.randint(0, 256, size=(rows, nb, 16)).astype(np.uint8)
    raw = np.empty((rows, nb, 18), dtype=np.uint8)
    raw[:, :, 0:2] = np.frombuffer(d.tobytes(), dtype=np.uint8).reshape(rows, nb, 2)
    raw[:, :, 2:] = qs
    return raw.reshape(rows * nb, 18)


def test_trits_decodes_every_column_of_a_ptq1_block():
    """A PTQ1_0 block is 128 trits in three byte groups (16 + 8 + 2); the head's embedding needs all
    of them.  The local copy this pins used to fill only the first 80 and leave 48 uninitialised."""
    from kindi.convert import trits_from_raw
    raw = np.random.RandomState(7).randint(0, 256, size=(6, 28)).astype(np.uint8)
    got = mtp_cpu.trits(raw)
    assert got.shape == (6, 128)
    assert set(np.unique(got).tolist()) <= {0, 1, 2}
    assert np.array_equal(got, trits_from_raw(raw))
    assert np.any(got[:, 80:] != got[:, :48])          # the tail is decoded, not a copy of the head


def test_q4_dequant_layout():
    """element j < 16 is the low nibble of qs[j], element j + 16 the high nibble, times the fp16 scale."""
    raw = np.zeros((1, 18), dtype=np.uint8)
    raw[0, 0:2] = np.frombuffer(np.float16(1.0).tobytes(), dtype=np.uint8)
    raw[0, 2:] = 9 | (7 << 4)                       # 9 - 8 = +1 and 7 - 8 = -1
    v = mtp_cpu.q4_dequant(raw, 1, 32)
    assert np.array_equal(v[0, :16], np.ones(16, dtype=np.float32))
    assert np.array_equal(v[0, 16:], -np.ones(16, dtype=np.float32))


def test_q4_gemv_matches_the_dequantised_matrix():
    raw = _q4_bytes(16, 64)
    W = mtp_cpu.q4_dequant(raw, 16, 64)
    x = np.random.RandomState(11).randn(64).astype(np.float32)
    assert np.allclose(cpu.q4_gemv(raw, x, 16, 64), W @ x, atol=1e-5)


def test_q4_gemv_refuses_a_wrong_shape():
    raw = _q4_bytes(4, 32)
    try:
        cpu.q4_gemv(raw, np.zeros(32, dtype=np.float32), 4, 64)
    except ValueError:
        pass
    else:
        raise AssertionError("a mis-sized Q4_0 matrix was accepted")


def test_fwht_is_the_hadamard_matrix():
    n = 8
    H = np.array([[(-1.0) ** bin(i & j).count("1") for j in range(n)] for i in range(n)]) / np.sqrt(n)
    x = np.random.RandomState(2).randn(n).astype(np.float32)
    assert np.allclose(mtp_cpu.fwht(x, n), H @ x, atol=1e-6)


def test_fold_preserves_dot_products():
    """folding the input is only sound if the transform is orthogonal: dot(fold(w), fold(x)) == dot(w, x)."""
    rng = np.random.RandomState(5)
    x, w = rng.randn(64).astype(np.float32), rng.randn(64).astype(np.float32)
    signs = np.where(rng.rand(64) < 0.5, -1.0, 1.0).astype(np.float32)
    assert abs(float(mtp_cpu.fold(x, signs, 16) @ mtp_cpu.fold(w, signs, 16)) - float(x @ w)) < 1e-4


class _Engine(object):
    """The scoring loop only needs greedy steps and the residual row; the head supplies the drafts."""
    head_name = "output.weight"
    ylog_n = 300

    def __init__(self, seq):
        self.seq, self.i = list(seq), 0

    def reset(self):
        self.i = 0

    def feed(self, tok, pos):
        pass

    def step(self, tok, pos):
        t = self.seq[self.i]
        self.i += 1
        return t

    def get_hidden(self):
        return np.zeros(4, dtype=np.float32)


class _Drafter(object):
    """Any drafter: the loop only calls reset() and draft(prefix, hin, k)."""

    def __init__(self):
        self.calls = []

    def reset(self):
        self.calls = []

    def draft(self, prefix, hin, k):
        self.calls.append((len(prefix), k))
        return [11, 12]


def test_score_drafts_keeps_the_model_tokens_and_counts_matches():
    seq = [10, 11, 12, 13, 14, 15, 16, 17]
    eng, drafter = _Engine(seq), _Drafter()
    out, stats = mtp_cpu.score_drafts(eng, [1, 2], 6, drafter, k=2)
    assert out == seq[:6]                     # exactly the plain greedy tokens
    # a draft is scored only when its position was actually decoded: with a prefix of L known tokens
    # the drafts sit at positions L and L+1, and a draft past the end of the run is not offered
    offered = want = 0
    for base, _ in drafter.calls:
        for i, cand in enumerate([11, 12]):
            at = base + i - len([1, 2])
            if 0 <= at < len(out):
                offered += 1
                want += out[at] == cand
    assert stats["offered"] == offered
    assert stats["matched"] == want
    assert len(stats["depth"]) == 2            # every depth is recorded, including the last
    # the per-position view the sweep's `pos` field reads: each draft counts at the position it was
    # offered for and at its own depth, so the cells sum back to the totals and a position the run
    # never decoded has no cell at all
    ids = [1, 2]
    want_pos = {}
    for base, _ in drafter.calls:
        for depth, cand in enumerate([11, 12]):
            at = base + depth - len(ids)
            if 0 <= at < len(out):
                cell = want_pos.setdefault(len(ids) + at, {"offered": [0, 0], "matched": [0, 0]})
                cell["offered"][depth] += 1
                cell["matched"][depth] += out[at] == cand
    assert stats["pos"] == want_pos
    assert sum(sum(c["offered"]) for c in stats["pos"].values()) == stats["offered"]
    assert sum(sum(c["matched"]) for c in stats["pos"].values()) == stats["matched"]


class _BatchEngine(object):
    """A position-indexed fake with the batch contract `speculative_decode` calls.

    `step(pos)`/`step_batch(q)` return the model's next token at each absolute position, so the
    speculative output is the same sequence plain decode would produce and the test is about the
    loop's bookkeeping, not a model.  `batch_rollback` rewinds the cursor to the kept row.
    """

    def __init__(self, seq, dim=4):
        self.seq, self.dim = list(seq), int(dim)
        self.lib = _Lib()            # exercises the batch_hidden branch the real engine takes
        self.i = 0
        self.q = 0
        self.kept = []

    def reset(self):
        self.i = 0

    def feed(self, tok, pos):
        self.i = int(pos) + 1

    def step(self, tok, pos):
        self.i = int(pos) + 1
        return self.seq[int(pos)]

    def step_batch(self, rows, q):
        self.q = int(q)
        self.i = self.q + len(rows)
        return [self.seq[self.q + j] for j in range(len(rows))]

    def batch_rollback(self, keep):
        self.kept.append(int(keep))
        self.i = self.q + int(keep)
        return int(keep)

    def batch_hidden(self, row):
        return np.zeros(self.dim, dtype=np.float32)

    def get_hidden(self):
        return np.zeros(self.dim, dtype=np.float32)


class _Lib(object):
    """Marker only: the loop checks ``hasattr(eng.lib, "kc_batch_hidden")`` before the read."""

    kc_batch_hidden = object()


class _NextDrafter(object):
    """Draft the fake's own next token (always accepted) or a fixed miss."""

    def __init__(self, seq, miss=False):
        self.seq, self.miss, self.calls = seq, bool(miss), []

    def reset(self):
        self.calls = []

    def draft(self, prefix, hin, k=None):
        self.calls.append((len(prefix), int(k or 1)))
        if self.miss:
            return [999] * int(k or 1)
        return [self.seq[len(prefix) - 1]] * int(k or 1)


def test_speculative_decode_k1_accepts_one_guessed_token_exactly():
    """CP1 at k=1: one draft, a 2-row verify, and the same tokens as plain decode.

    The `3/45 (6.7%)` 2.5 27B k=1 figure is measured by `tools/mtp_k1_bench.py` on the real
    pack; this pins the loop's k=1 shape (one offer per round, depth length 1, 2 rows
    verified, rollback to the accepted prefix) without a multi-gigabyte download.
    """
    seq = [20 + i for i in range(32)]
    eng, dr = _BatchEngine(seq), _NextDrafter(seq)
    out, stats = mtp_cpu.speculative_decode(eng, [1, 2, 3], 6, dr, k=1)
    assert out == seq[2:8]                      # the first pending token is seq[len(ids)-1]
    assert stats["offered"] == stats["matched"] == stats["rounds"]
    assert stats["depth"] == [stats["rounds"]]
    assert stats["rows"] == 2 * stats["rounds"]
    assert stats["kept"] == 2 * stats["rounds"]
    assert all(k == 2 for k in eng.kept)
    assert all(k == 1 for _, k in dr.calls)


def test_speculative_decode_k1_miss_still_returns_plain_decode():
    """A rejected guess costs a 2-row pass but never changes the token stream."""
    seq = [40 + i for i in range(32)]
    eng, dr = _BatchEngine(seq), _NextDrafter(seq, miss=True)
    out, stats = mtp_cpu.speculative_decode(eng, [1, 2, 3], 5, dr, k=1)
    assert out == seq[2:7]
    assert stats["matched"] == 0
    assert stats["offered"] == stats["rounds"] == 5
    assert stats["depth"] == [0]
    assert stats["rows"] == 10 and stats["kept"] == 5
    assert eng.kept == [1] * 5


def test_seed_last_seeds_the_whole_prompt():
    """A seeded window covers every prompt row; with ``seed_last`` it also covers the last one, whose
    next token is the first the model generated (the row the first draft reads)."""
    class Eng(object):
        head_name, ylog_n, head_off, HB = "output.weight", 4, 0, 512

        def __init__(self):
            self.pos = -1

        def reset(self):
            self.pos = -1

        def feed(self, tok, pos):
            self.pos = int(pos)

        def step(self, tok, pos):
            self.pos = int(pos)
            return (int(tok) + 1) % 8

        def get_hidden(self):
            return [float(self.pos)]

        def gemv_rows(self, name, rows, x):
            return np.zeros(4, dtype=np.float32)

    class Dr(object):
        def __init__(self, seed_last):
            self.seed_last, self.calls = seed_last, []

        def reset(self):
            self.calls = []

        def seed(self, rows):
            self.calls.append([(int(p), int(t)) for p, _h, t in rows])

        def draft(self, prefix, hin, k=None):
            return [0] * int(k or 1)

    ids = [3, 5, 7]
    plain, _ = mtp_cpu.score_drafts(Eng(), ids, 4, Dr(False), k=1)
    whole = []
    for seed_last in (False, True):
        dr = Dr(seed_last)
        out, _ = mtp_cpu.score_drafts(Eng(), ids, 4, dr, k=1)
        assert out == plain
        whole.append(dr.calls[0])
        if seed_last:
            assert dr.calls[0][-1] == (len(ids) - 1, out[0])   # the row the first draft reads
    assert whole[0] == [(0, 5), (1, 7)]
    assert whole[1] == [(0, 5), (1, 7), (2, plain[0])]


def test_grow_window_only_grows_and_clears():
    head = object.__new__(mtp_cpu.Head)
    head.dims = {"NHKV": 2, "HD": 4}
    head.W = 4
    head.K = np.zeros((4, 2, 4), np.float32)
    head.V = np.zeros((4, 2, 4), np.float32)
    head.kp = np.full(4, -(1 << 30), np.int64)
    head.K[3, 1, 2] = 7.0
    assert head.grow_window(4) is False and head.W == 4
    assert head.grow_window(9) is True and head.W == 9
    assert head.K.shape == (9, 2, 4) and head.kp.shape == (9,)
    assert head.K[3, 1, 2] == 0.0 and int(head.kp.max()) == -(1 << 30)


def test_score_drafts_hands_the_head_the_row_it_reads():
    """The head's row q reads the residual at q and the token at q + 1 (blk.64 is trained that way).

    This pins the plumbing without a pack: a stub engine tags every residual with its position.
    """
    class Stub(object):
        def __init__(self):
            self.pos = -1
            self.seen = []
            self.head_name, self.ylog_n, self.head_off, self.HB = "output.weight", 4, 0, 512

        def reset(self):
            self.pos = -1

        def feed(self, tok, pos):
            self.pos = int(pos)

        def step(self, tok, pos):
            self.pos = int(pos)
            return (int(tok) + 1) % 8

        def get_hidden(self):
            return [float(self.pos)]                 # the residual at the position just reached

        def gemv_rows(self, name, rows, x):
            import numpy as np
            return np.zeros(4, dtype="float32")

    class Drafter(object):
        def __init__(self):
            self.rows = []

        def reset(self):
            pass

        def draft(self, prefix, hin, k=None):
            self.rows.append((len(prefix), hin[0]))
            return [0] * int(k or 1)

    eng, dr = Stub(), Drafter()
    ids = [3, 5, 7]
    mtp_cpu.score_drafts(eng, ids, 6, dr, k=2)
    # every round drafts rows from len(prefix) - 2, and receives the residual at that position
    assert [(p - 2) for p, _pos in dr.rows] == [pos for _, pos in dr.rows]
    assert [p for p, _ in dr.rows] == [4, 5, 6, 7, 8]      # one row per token after the first
