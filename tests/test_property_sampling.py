# SPDX-License-Identifier: AGPL-3.0-only
"""Property harness for the sampler and speculative acceptance, black box.

The contract is the sampler chain the server and the backends share: a probability
distribution over candidate tokens, a mask that never returns an unoffered token,
greedy == argmax, nested top-p / min-p supports, and `spec_accept`'s exactness law
(the emitted token is distributed as the target distribution) - the last one as a
seeded long-run frequency check rather than a peek at the residual arithmetic.

Determinism: seeded `numpy.random.RandomState` everywhere; the statistical test uses
a fixed seed, so its tolerance is not a flake source.
"""
import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from kindi.sampling import EngineFault, distribution, pick_from_logits, spec_accept

PROPERTY = settings(derandomize=True, database=None, max_examples=50, deadline=None)

LOGTIS = st.lists(st.floats(min_value=-8.0, max_value=8.0, allow_nan=False, allow_infinity=False),
                  min_size=1, max_size=12)
TEMPERATURES = st.floats(min_value=0.05, max_value=4.0, allow_nan=False, allow_infinity=False)
TOP_P = st.floats(min_value=0.01, max_value=1.0, allow_nan=False, allow_infinity=False)
TOP_K = st.integers(min_value=0, max_value=12)


def _ids(z):
    return np.arange(len(z), dtype=np.int64)


@given(LOGTIS, TEMPERATURES, TOP_P, TOP_K)
@PROPERTY
def test_s1_the_distribution_is_a_probability_distribution(z, temperature, top_p, top_k):
    ids, probabilities = distribution(_ids(z), np.asarray(z), temperature, top_p, top_k)
    assert len(ids) == len(probabilities) >= 1
    assert len(set(ids.tolist())) == len(ids)
    assert set(ids.tolist()) <= set(range(len(z)))
    assert abs(float(probabilities.sum()) - 1.0) < 1e-9
    assert np.all(probabilities >= 0.0)
    # the candidates come back best-logit first, so the probabilities never increase
    assert np.all(np.diff(probabilities) <= 1e-12)


@given(LOGTIS, TEMPERATURES, TOP_P, st.integers(min_value=1, max_value=12))
@PROPERTY
def test_s2_top_k_bounds_the_support(z, temperature, top_p, top_k):
    ids, _probabilities = distribution(_ids(z), np.asarray(z), temperature, top_p, top_k)
    assert len(ids) <= top_k


@given(LOGTIS, TEMPERATURES, TOP_P, TOP_P, TOP_K)
@PROPERTY
def test_s3_a_larger_top_p_keeps_a_superset(z, temperature, first_p, second_p, top_k):
    z = np.asarray(z)
    small_p, large_p = min(first_p, second_p), max(first_p, second_p)
    small, _ = distribution(_ids(z), z, temperature, small_p, top_k)
    large, _ = distribution(_ids(z), z, temperature, large_p, top_k)
    assert set(small.tolist()) <= set(large.tolist())


@given(LOGTIS, TEMPERATURES, TOP_P, TOP_K,
       st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
       st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False))
@PROPERTY
def test_s4_a_larger_min_p_keeps_a_subset(z, temperature, top_p, top_k, loose, strict):
    z = np.asarray(z)
    loose, strict = min(loose, strict), max(loose, strict)
    less, _ = distribution(_ids(z), z, temperature, top_p, top_k, min_p=loose)
    more, _ = distribution(_ids(z), z, temperature, top_p, top_k, min_p=strict)
    assert set(more.tolist()) <= set(less.tolist())


@given(LOGTIS, st.lists(st.integers(min_value=0, max_value=11), unique=True, max_size=6))
@PROPERTY
def test_s5_greedy_takes_the_best_allowed_token(z, offered):
    offered = sorted(token for token in offered if token < len(z))
    if not offered:
        return
    best = max(offered, key=lambda token: (z[token], -token))
    picked = pick_from_logits(z, 0.0, 1.0, 0, np.random.RandomState(0), allowed=set(offered))
    assert picked == best, (z, offered)


@given(LOGTIS, st.lists(st.integers(min_value=0, max_value=11), unique=True, min_size=1, max_size=6),
       TEMPERATURES)
@PROPERTY
def test_s6_sampling_never_leaves_the_allowed_set(z, offered, temperature):
    offered = [token for token in offered if token < len(z)]
    if not offered:
        return
    picked = pick_from_logits(z, temperature, 0.9, 2, np.random.RandomState(1), allowed=set(offered))
    assert picked in offered, (z, offered, temperature)


@given(LOGTIS, TEMPERATURES)
@PROPERTY
def test_s7_an_allowed_set_outside_the_vocabulary_is_not_a_pick(z, temperature):
    picked = pick_from_logits(z, temperature, 1.0, 0, np.random.RandomState(0),
                              allowed={len(z) + 5})
    assert picked is None


@given(LOGTIS, st.integers(min_value=0, max_value=6))
@PROPERTY
def test_s8_a_nan_logit_is_an_engine_fault_not_a_request_error(z, position):
    z = list(z)
    z[position % len(z)] = float("nan")
    try:
        distribution(_ids(z), np.asarray(z), 1.0, 1.0, 0)
    except EngineFault:
        return
    raise AssertionError("NaN logits must raise EngineFault: %r" % (z,))


def test_s9_speculative_acceptance_is_distributed_as_the_target():
    """The exactness law, as a fixed-seed frequency check (never a flake: the seed is fixed).

    A deterministic draft is one-hot, so a rejection replaces token 2 with a draw from
    p without it - the mixture must equal p over the whole pass.
    """
    rng = np.random.RandomState(1234)
    target = np.array([0.2, 0.3, 0.5])
    ids = np.arange(3, dtype=np.int64)
    trials, counts = 4000, np.zeros(3, dtype=np.int64)
    for _ in range(trials):
        emitted = spec_accept(lambda _i: (ids, target), [2], rng)
        # rejected -> the single emitted token; kept -> the draft, then one target token
        assert 1 <= len(emitted) <= 2
        counts[emitted[0]] += 1
    observed = counts / float(trials)
    sigma = np.sqrt(target * (1.0 - target) / trials)
    assert np.all(np.abs(observed - target) <= 5.0 * sigma + 1e-12), (observed, target)


def test_s10_kept_drafts_are_returned_verbatim_plus_one_target_token():
    rng = np.random.RandomState(7)
    ids = np.arange(2, dtype=np.int64)
    emitted = spec_accept(lambda _i: (ids, np.array([1.0, 0.0])), [0, 0, 0], rng)
    assert emitted == [0, 0, 0, 0]


@given(st.lists(st.integers(min_value=0, max_value=2), min_size=1, max_size=4),
       st.lists(st.floats(min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False),
                min_size=3, max_size=3))
@PROPERTY
def test_s11_speculative_output_is_drafts_then_one_token(draft, weights):
    total = sum(weights)
    probs = np.array([weight / total for weight in weights])
    ids = np.arange(3, dtype=np.int64)
    rng = np.random.RandomState(11)
    emitted = spec_accept(lambda _i: (ids, probs), list(draft), rng)
    assert 1 <= len(emitted) <= len(draft) + 1
    if len(emitted) == len(draft) + 1:
        assert emitted[:-1] == list(draft)


def test_s12_speculative_sampling_is_reproducible_from_its_seed():
    ids = np.arange(3, dtype=np.int64)
    probs = np.array([0.2, 0.3, 0.5])

    def run(seed):
        rng = np.random.RandomState(seed)
        return [spec_accept(lambda _i: (ids, probs), [2, 2], rng)[0] for _ in range(20)]

    assert run(3) == run(3)
