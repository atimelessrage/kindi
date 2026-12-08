"""Sampler order: top-k, then top-p, then temperature (llama.cpp), and the hf order."""
import math

import numpy as np
import pytest

from kindi import sampling
from kindi.sampling import Sampler, apply_presence, penalize


class RecordingRng(object):
    def __init__(self):
        self.idx = None
        self.p = None

    def choice(self, idx, p=None):
        self.idx = [int(i) for i in np.asarray(idx)]
        self.p = None if p is None else [float(x) for x in np.asarray(p)]
        return self.idx[0]


def pick(z, cand=None, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0):
    cand = list(range(len(z))) if cand is None else cand
    rng = RecordingRng()
    out = Sampler._pick(np.asarray(cand, dtype=np.int64), np.asarray(z, dtype=np.float64),
                        temperature, top_p, top_k, rng, min_p)
    return out, rng


def test_top_k_keeps_the_k_best_candidates():
    out, rng = pick([3.0, 2.0, 1.0, 0.0], top_k=2)
    assert set(rng.idx) == {0, 1}
    assert out in (0, 1)


def test_top_p_keeps_the_nucleus():
    _, rng = pick([math.log(0.6), math.log(0.3), math.log(0.1)], top_p=0.8)
    assert set(rng.idx) == {0, 1}


def test_engine_fault_is_not_a_request_error():
    """Every generating route maps ValueError to 400 invalid_request_error; non-finite logits are
    a server fault, so the exception must not be ValueError or the 5xx path never sees it."""
    assert not issubclass(sampling.EngineFault, ValueError)


def test_distribution_refuses_nan_and_inf():
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(sampling.EngineFault):
            sampling.distribution([0, 1, 2], [1.0, bad, 0.5], 1.0, 1.0, 0)


def test_pick_from_logits_refuses_nan_and_inf():
    rng = RecordingRng()
    for bad in (float("nan"), float("inf")):
        with pytest.raises(sampling.EngineFault):
            sampling.pick_from_logits([1.0, bad], 0, 1.0, 0, rng)


def test_pick_from_logits_sampled_with_a_mask_keeps_the_finite_check_on_raw_logits():
    """temperature > 0 + allowed used to crash: the mask was written into the logits as -inf and
    `distribution` refuses a non-finite candidate. The allowed ids are now selected first."""
    rng = RecordingRng()
    out = sampling.pick_from_logits(np.array([1.0, 2.0, 3.0]), 0.8, 1.0, 0, rng, allowed=[1])
    assert out == 1
    assert rng.idx == [1]
    assert rng.p is not None and abs(sum(rng.p) - 1.0) < 1e-9   # a distribution over the allowed id
    # a masked sampled call over several ids never leaves the mask, and non-finite raw logits still raise
    for _ in range(20):
        assert sampling.pick_from_logits(np.array([0.0, 5.0, 1.0, 4.0]), 1.0, 1.0, 0, RecordingRng(),
                                         allowed=[0, 2]) in (0, 2)
    with pytest.raises(sampling.EngineFault):
        sampling.pick_from_logits(np.array([1.0, np.nan]), 1.0, 1.0, 0, RecordingRng(), allowed=[1])


def test_pick_from_logits_temperature_zero_with_a_mask_takes_the_best_allowed():
    out = sampling.pick_from_logits(np.array([9.0, 1.0, 2.0]), 0, 1.0, 0, RecordingRng(), allowed=[1, 2])
    assert out == 2
    assert sampling.pick_from_logits(np.array([1.0]), 1.0, 1.0, 0, RecordingRng(), allowed=[]) is None


def test_hf_order_applies_temperature_before_top_p(monkeypatch):
    z = [math.log(0.6), math.log(0.3), math.log(0.1)]
    _, llama = pick(z, temperature=0.4, top_p=0.8)
    monkeypatch.setattr(sampling, "SAMPLER_ORDER", "hf")
    _, hf = pick(z, temperature=0.4, top_p=0.8)
    assert set(llama.idx) == {0, 1}
    assert set(hf.idx) == {0}


def test_min_p_drops_low_probability_tokens():
    _, rng = pick([math.log(0.8), math.log(0.15), math.log(0.05)], min_p=0.5)
    assert set(rng.idx) == {0}


def test_repeat_penalty_only_moves_recent_tokens():
    cand = np.array([1, 2, 3])
    z = np.array([2.0, -2.0, 1.0])
    assert penalize(cand, z, 2.0, [1, 2]).tolist() == [1.0, -4.0, 1.0]


def test_presence_penalty_is_additive_once_per_token():
    # OpenAI semantics: a seen token loses pp once, no matter how often it appeared
    cand = np.array([1, 2, 3])
    z = np.array([2.0, 1.0, 0.0])
    seen = np.zeros(8, dtype=bool)
    seen[[1, 1, 2]] = True
    assert apply_presence(cand, z, 1.5, seen).tolist() == [0.5, -0.5, 0.0]


def test_negative_presence_penalty_rewards_seen_tokens():
    cand = np.array([1, 2])
    z = np.array([0.0, 0.0])
    seen = np.array([False, False, True], dtype=bool)      # token 2 is in the prompt
    assert apply_presence(cand, z, -1.0, seen).tolist() == [0.0, 1.0]


def test_presence_penalty_zero_is_a_no_op():
    z = np.array([1.0, 2.0])
    assert apply_presence(np.array([1, 2]), z, 0.0, np.ones(3, dtype=bool)) is z


def test_presence_penalty_changes_a_greedy_choice():
    class HostEngine(object):
        ylog = np.array([2.0, 1.0, 0.0])
        ylog_n = 3
        ylog_map = None

    seen = np.array([True, False, False], dtype=bool)
    assert Sampler(HostEngine())(0, 0.0, 1.0, 0, None, presence=(1.5, seen)) == 1


def test_greedy_bypasses_sampling():
    # a minimal engine object: Sampler takes the host path, and temperature 0 returns the argmax
    assert Sampler(object())(7, 0.0, 1.0, 0, None) == 7


class _ConstrainedHostEngine(object):
    def __init__(self):
        self.ylog = np.array([2.0, 1.0, 0.0])
        self.ylog_n = 3
        self.ylog_map = None


def test_allowed_set_overrides_greedy():
    # a grammar that accepts only token 1: greedy picks 1, not the argmax 0
    assert Sampler(_ConstrainedHostEngine())(0, 0.0, 1.0, 0, None, allowed=[1]) == 1


def test_allowed_set_with_temperature_stays_inside():
    rng = RecordingRng()
    out = Sampler(_ConstrainedHostEngine())(0, 1.0, 1.0, 0, rng, allowed=[1, 2])
    assert set(rng.idx) == {1, 2}
    assert out in (1, 2)


def test_allowed_none_leaves_uncostrained_behaviour():
    assert Sampler(_ConstrainedHostEngine())(0, 0.0, 1.0, 0, None, allowed=None) == 0


def test_allowed_empty_intersection_is_a_loud_error():
    try:
        Sampler(_ConstrainedHostEngine())(0, 0.0, 1.0, 0, None, allowed=[])
    except ValueError as e:
        assert "no allowed token" in str(e)
    else:
        raise AssertionError("an empty allowed set must raise, not silently free-pick")


class _CpuEngine(object):
    """The CPU engine's logit shape: the whole vocabulary in ``ylog``, and no ``ylog_map``."""

    def __init__(self, n):
        self.ylog = np.round(np.random.default_rng(7).standard_normal(n) * 1e3).astype(np.float32) / 1e3
        self.ylog_n = n
        self.ylog_map = None


class _LogitEngine(object):
    """A host-logit engine with caller-supplied values, for candidate-path equivalence checks."""

    def __init__(self, z):
        self.ylog = np.asarray(z, dtype=np.float32)
        self.ylog_n = self.ylog.size
        self.ylog_map = None


def _old_penalized(eng, temperature, top_p, top_k, rng, pp, seen):
    """The pre-candidate-band presence path: full row, penalty, band, pick."""
    s = Sampler(eng)
    cand, z = s._logits()
    z = apply_presence(cand, z, pp, seen)
    if temperature <= 0:
        return int(cand[int(np.argmax(z))])
    band = z >= z.max() - sampling.BAND_T * temperature
    return s._pick(cand[band], z[band], temperature, top_p, int(top_k or 0), rng, 0.0)


def _old_constrained(allowed):
    """The generic path ``Sampler._constrained`` used before ``_masked_logits``."""
    eng = _CpuEngine(97)
    s = Sampler(eng)
    cand, z = s._logits()
    keep = np.isin(cand, np.asarray(allowed, dtype=np.int64))
    return cand[keep], z[keep]


def test_masked_logits_is_the_generic_selection():
    """The CPU fast path must be the same (ids, logits) pair as arange + np.isin, not a re-pick."""
    eng = _CpuEngine(97)
    s = Sampler(eng)
    for allowed in ([0, 5, 6, 96], list(range(0, 97, 7)), [3], [-4, 2, 200]):
        cand, z = s._masked_logits(np.asarray(allowed, dtype=np.int64))
        old_cand, old_z = _old_constrained(allowed)
        assert cand.tolist() == old_cand.tolist(), allowed
        assert z.tolist() == old_z.tolist(), allowed


def test_constrained_pick_matches_the_generic_path():
    """Same token from the fast path and the pre-change path, greedy and sampled."""
    eng = _CpuEngine(97)
    s = Sampler(eng)
    for allowed in ([0, 5, 6, 96], list(range(0, 97, 5)), [40, 41]):
        fast = s._constrained(np.asarray(allowed, dtype=np.int64), 0.0, 1.0, 0, RecordingRng(), 0.0,
                              None, None)
        cand, z = _old_constrained(allowed)
        assert fast == int(cand[int(np.argmax(z))])
    ids = np.asarray([0, 5, 6, 96], dtype=np.int64)
    rng_fast, rng_old = RecordingRng(), RecordingRng()
    fast = s._constrained(ids, 0.7, 1.0, 0, rng_fast, 0.0, None, None)
    cand, z = _old_constrained([0, 5, 6, 96])
    band = z >= z.max() - sampling.BAND_T * 0.7
    old = Sampler._pick(cand[band], z[band], 0.7, 1.0, 0, rng_old, 0.0)
    assert fast == old
    assert rng_fast.idx == rng_old.idx


def test_host_topk_path_matches_the_full_vocabulary_pick():
    """The CPU candidate-first path returns the same draw as the old full-row path at the
    shipped top_k=20 shape, including the offered distribution."""
    eng = _CpuEngine(5003)
    s = Sampler(eng)
    rng_fast, rng_old = RecordingRng(), RecordingRng()
    fast = s(0, 0.7, 0.8, 20, rng_fast)
    old = Sampler._pick(
        np.arange(eng.ylog_n, dtype=np.int64), np.asarray(eng.ylog, dtype=np.float64),
        0.7, 0.8, 20, rng_old,
    )
    assert fast == old
    assert rng_fast.idx == rng_old.idx
    assert rng_fast.p == pytest.approx(rng_old.p)


def test_host_topk_still_refuses_a_nonfinite_tail():
    """The fast path checks the whole row, not only the candidates it returns."""
    eng = _CpuEngine(128)
    eng.ylog[-1] = np.nan
    with pytest.raises(sampling.EngineFault):
        Sampler(eng)(0, 0.7, 0.8, 20, RecordingRng())


def test_presence_candidate_path_matches_the_full_row():
    """The publisher presence-only path offers the same tokens and probabilities as the old
    full-vocabulary path, greedy and sampled, for positive and negative presence."""
    rng0 = np.random.default_rng(1234)
    z = rng0.standard_normal(5003).astype(np.float32) * 20.0
    eng = _LogitEngine(z)
    seen = rng0.random(z.size) < 0.3
    for temperature in (0.0, 0.7, 1.5):
        for top_k in (0, 20):
            for pp in (1.5, 2.0, -1.5, -2.0):
                fast_rng = RecordingRng()
                fast = Sampler(eng)(0, temperature, 0.8, top_k, fast_rng, presence=(pp, seen))
                old_rng = RecordingRng()
                old = _old_penalized(eng, temperature, 0.8, top_k, old_rng, pp, seen)
                assert fast == old, (temperature, top_k, pp)
                if temperature > 0:
                    assert fast_rng.idx == old_rng.idx, (temperature, top_k, pp)
                    assert fast_rng.p == pytest.approx(old_rng.p), (temperature, top_k, pp)


def test_presence_candidate_path_keeps_a_token_promoted_by_the_penalty():
    """Greedy with top_k=1: the raw runner-up is only reachable through the presence margin.

    Positive presence drops the seen raw leader by 2, so the raw runner-up (1.5 below it)
    wins; a negative presence raises the seen runner-up.  Both must be candidates even
    though the raw top-k is one id.
    """
    z = np.array([10.0, 8.5, 0.0], dtype=np.float32)
    assert Sampler(_LogitEngine(z))(0, 0.0, 1.0, 1, None,
                                    presence=(2.0, np.array([True, False, False]))) == 1
    z = np.array([10.0, 9.5, 0.0], dtype=np.float32)
    assert Sampler(_LogitEngine(z))(0, 0.0, 1.0, 1, None,
                                    presence=(-1.0, np.array([False, True, False]))) == 1


def test_presence_candidate_margin_is_additive_in_logits():
    """The presence margin scales with the band's temperature, not with presence itself.

    At temperature 0.5 the final band is 15 logits wide, and a positive presence of 2 can
    lower the leader by 2: a runner-up 16.5 below the raw leader is still inside the final
    band.  A `(BAND_T + pp) * temperature` margin (16) would drop it; the correct margin is
    `BAND_T * temperature + pp` (17).
    """
    z = np.array([10.0, -6.5, -20.0], dtype=np.float32)
    seen = np.array([True, False, False])
    fast_rng, old_rng = RecordingRng(), RecordingRng()
    fast = Sampler(_LogitEngine(z))(0, 0.5, 1.0, 0, fast_rng, presence=(2.0, seen))
    old = _old_penalized(_LogitEngine(z), 0.5, 1.0, 0, old_rng, 2.0, seen)
    assert fast == old
    assert fast_rng.idx == old_rng.idx
    assert fast_rng.p == pytest.approx(old_rng.p)


def test_presence_candidate_path_drops_the_cold_tail():
    """The candidate set is bounded, not another full-vocabulary copy."""
    z = np.zeros(10000, dtype=np.float32)
    z[:20] = 100.0 + np.arange(20)
    cand, _ = Sampler(_LogitEngine(z))._presence_candidates(0.7, 20, 1.5)
    assert len(cand) == 20
    assert cand.tolist() == list(range(20))


def test_presence_candidate_path_maps_ids_like_the_full_row():
    """A mapped logit row (negative ids, duplicates) keeps the old filtered id order."""
    class _MappedEngine(_LogitEngine):
        def __init__(self, z, ids):
            super().__init__(z)
            self.ylog_map = np.asarray(ids, dtype=np.int64)

    z = np.array([10.0, 9.0, 8.0, 7.0, -5.0, 100.0], dtype=np.float32)
    eng = _MappedEngine(z, [-1, 5, 2, 5, 9, -2])
    seen = np.zeros(12, dtype=bool)
    seen[[2, 5]] = True
    for temperature in (0.0, 0.7):
        for top_k in (0, 2):
            for pp in (1.5, 2.0, -1.5, -2.0):
                fast_rng, old_rng = RecordingRng(), RecordingRng()
                fast = Sampler(eng)(0, temperature, 0.8, top_k, fast_rng, presence=(pp, seen))
                old = _old_penalized(eng, temperature, 0.8, top_k, old_rng, pp, seen)
                assert fast == old, (temperature, top_k, pp)
                if temperature > 0:
                    assert fast_rng.idx == old_rng.idx, (temperature, top_k, pp)
                    assert fast_rng.p == pytest.approx(old_rng.p), (temperature, top_k, pp)


def test_presence_candidate_path_refuses_a_nonfinite_tail():
    """Selection is an optimisation, not a reduction in the finite-logit contract."""
    z = np.zeros(128, dtype=np.float32)
    z[-1] = np.nan
    seen = np.zeros(128, dtype=bool)
    with pytest.raises(sampling.EngineFault):
        Sampler(_LogitEngine(z))(0, 0.7, 0.8, 20, RecordingRng(), presence=(1.5, seen))


class _ScriptedRng(object):
    """``random_sample`` replays scripted draws; ``choice`` takes the most likely candidate and
    records the distribution it was offered."""

    def __init__(self, draws):
        self.draws = list(draws)
        self.idx = None
        self.p = None

    def random_sample(self):
        return self.draws.pop(0) if self.draws else 0.0

    def choice(self, idx, p=None):
        self.idx = [int(i) for i in np.asarray(idx)]
        self.p = None if p is None else [float(x) for x in np.asarray(p)]
        return self.idx[int(np.argmax(self.p))]


def _target(probs):
    ids = np.arange(len(probs), dtype=np.int64)
    return lambda i: (ids, np.asarray(probs, dtype=np.float64))


def test_spec_accept_kept_drafts_are_followed_by_one_token_from_the_target():
    """Every draft kept -> one more token drawn from p after the last (DSPINE's exactness)."""
    rng = _ScriptedRng([])
    out = sampling.spec_accept(_target([1.0, 0.0]), [0, 0], rng)
    assert out == [0, 0, 0]
    assert rng.idx == [0, 1] and rng.p == [1.0, 0.0]


def test_spec_accept_a_deterministic_draft_is_kept_with_probability_p():
    """q is one-hot on the draft, so it is kept with min(1, p(d)): p(d)=0.5 and a 0.4 draw keeps it."""
    rng = _ScriptedRng([0.4])
    out = sampling.spec_accept(_target([0.5, 0.5]), [0], rng)
    assert out[0] == 0
    assert len(out) == 2                       # the pass then draws one more token from the target


def test_spec_accept_a_rejected_draft_is_replaced_from_the_residual():
    """Rejection draws from p without the draft, renormalised - not from p itself."""
    rng = _ScriptedRng([0.9])                  # 0.9 >= p(d)=0.5: reject
    out = sampling.spec_accept(_target([0.2, 0.3, 0.5]), [2], rng)
    assert len(out) == 1
    assert rng.idx == [0, 1, 2]
    assert rng.p == [pytest.approx(0.4), pytest.approx(0.6), pytest.approx(0.0)]
    assert out == [1]


def test_spec_accept_an_explicit_draft_distribution_uses_p_over_q():
    qid = np.asarray([0, 1], dtype=np.int64)

    def qdists(i):
        return qid, np.asarray([0.25, 0.75])

    rng = _ScriptedRng([0.99])                 # p(d)/q(d) = 0.5/0.25 = 2 -> clamped to 1: kept
    out = sampling.spec_accept(_target([0.5, 0.5]), [0], rng, qdists=qdists)
    assert out[0] == 0
    assert len(out) == 2


def test_spec_accept_rejection_with_an_explicit_draft_uses_max_p_minus_q():
    qid = np.asarray([0, 1, 2], dtype=np.int64)

    def qdists(i):
        return qid, np.asarray([0.6, 0.1, 0.3])

    rng = _ScriptedRng([0.9])                  # 0.9 >= p(0)/q(0) = 0.2/0.6: reject
    out = sampling.spec_accept(_target([0.2, 0.4, 0.4]), [0], rng, qdists=qdists)
    assert len(out) == 1
    assert rng.p == [pytest.approx(0.0), pytest.approx(0.75), pytest.approx(0.25)]
    assert out == [1]


def test_spec_accept_falls_back_to_the_target_when_the_residual_is_empty():
    """p <= q everywhere: max(0, p - q) sums to zero, so the replacement is drawn from p."""
    qid = np.asarray([0, 1], dtype=np.int64)

    def qdists(i):
        return qid, np.asarray([0.5, 0.7])

    rng = _ScriptedRng([0.9])                  # p(0)/q(0) = 0.4/0.5: reject, residual is all zero
    out = sampling.spec_accept(_target([0.4, 0.6]), [0], rng, qdists=qdists)
    assert rng.p == [pytest.approx(0.4), pytest.approx(0.6)]
    assert len(out) == 1


def test_a_penalty_applies_inside_the_allowed_set():
    """`allowed` restricts the pick, it does not disable the repeat penalty (JSON grammar)."""
    eng = _ConstrainedHostEngine()             # logits [2, 1, 0], no ylog_map
    # the penalty divides token 0 (2.0) by 3: [0.67, 1, 0], so greedy inside {0, 1} moves to 1
    assert Sampler(eng)(0, 0.0, 1.0, 0, None, penalty=(3.0, [0]), allowed=[0, 1]) == 1
    # and the allowed set still wins: token 2 is never returned even though it is not penalised
    assert Sampler(eng)(0, 0.0, 1.0, 0, None, penalty=(3.0, [0]), allowed=[0]) == 0


def test_a_penalty_applies_inside_the_allowed_set_when_sampling():
    """The sampled path: the penalty moves probability inside the allowed set, it does not leak out."""
    rng = RecordingRng()
    eng = _ConstrainedHostEngine()             # logits [2, 1, 0]
    out = Sampler(eng)(0, 1.0, 1.0, 0, rng, penalty=(3.0, [0]), allowed=[0, 1])
    assert set(rng.idx) == {0, 1}
    assert out in (0, 1)
    prob = dict(zip(rng.idx, rng.p, strict=True))
    assert prob[1] > prob[0]                   # 2/3 after the penalty is below 1


def test_a_penalty_and_a_presence_penalty_compose_without_an_allowed_set():
    rng = RecordingRng()
    eng = _ConstrainedHostEngine()
    seen = np.array([True, False, False], dtype=bool)
    Sampler(eng)(0, 1.0, 1.0, 0, rng, penalty=(3.0, [0]), presence=(1.5, seen))
    assert set(rng.idx) == {0, 1, 2}
    prob = dict(zip(rng.idx, rng.p, strict=True))
    assert prob[0] < prob[1]                   # 2/3 - 1.5 makes token 0 lose to token 1
