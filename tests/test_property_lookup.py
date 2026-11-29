# SPDX-License-Identifier: AGPL-3.0-only
"""Property harness for prompt-lookup drafting, black box.

The reference in `property_models.lookup_continuation` is a brute-force scan of the
history from the requirement sentence ("the tokens that followed the last earlier
occurrence of the longest matching suffix"), not the index the implementation keeps.
Properties:

  L1 proposal     a draft is a prefix of the specified continuation and never longer
                  than kmax; no repeat in the history means no draft
  L2 equivalence  extending an index token by token equals building it from scratch
  L3 refusal      a changed prefix is refused and the index is unchanged
  L4 monotonicity better acceptance never shortens the chosen draft length, worse
                  acceptance never lengthens it
"""
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from property_models import lookup_continuation, lookup_histories

from kindi.lookup import Lookup

PROPERTY = settings(derandomize=True, database=None, max_examples=50, deadline=None)


@given(lookup_histories(), st.integers(min_value=1, max_value=6))
@PROPERTY
def test_l1_a_draft_is_the_specified_continuation(history, kmax):
    lookup = Lookup(list(history))
    draft = lookup.draft(kmax)
    continuation = lookup_continuation(history, kmax=kmax)
    assert 0 <= len(draft) <= kmax
    if not continuation:
        assert draft == [], (history, kmax)
        return
    assert draft == continuation[:len(draft)], (history, kmax, continuation)
    if draft:
        assert draft[0] == continuation[0]


@given(lookup_histories(), st.integers(min_value=1, max_value=6),
       st.integers(min_value=1, max_value=4))
@PROPERTY
def test_l1b_the_draft_length_grows_with_the_acceptance_not_the_history(history, kmax, extra):
    """After a perfect accept history the length is at least the prior's, same history."""
    lookup = Lookup(list(history))
    prior = lookup.draft(kmax)
    for _ in range(extra):
        lookup.kept(kmax, kmax)
    improved = lookup.draft(kmax)
    assert len(improved) >= min(len(prior), kmax)
    continuation = lookup_continuation(history, kmax=kmax)
    assert improved == continuation[:len(improved)]


@given(lookup_histories(), st.integers(min_value=0, max_value=40), st.integers(min_value=1, max_value=6))
@PROPERTY
def test_l2_incremental_indexing_equals_a_fresh_index(history, split, kmax):
    split = min(split, len(history))
    incremental = Lookup(list(history[:split]))
    assert incremental.extend_prompt(list(history)) is True
    fresh = Lookup(list(history))
    assert incremental.draft(kmax) == fresh.draft(kmax), (history, split, kmax)
    assert incremental.length(kmax) == fresh.length(kmax)
    assert incremental.draft(kmax) == lookup_continuation(history, kmax=kmax)[:len(incremental.draft(kmax))]


@given(lookup_histories(), lookup_histories(), st.integers(min_value=1, max_value=6))
@PROPERTY
def test_l3_a_changed_prefix_is_refused_and_changes_nothing(history, other, kmax):
    assume(not (len(other) >= len(history) and list(other[:len(history)]) == list(history)))
    lookup = Lookup(list(history))
    before = lookup.draft(kmax)
    assert lookup.extend_prompt(list(other)) is False, (history, other)
    assert lookup.draft(kmax) == before


@given(lookup_histories(), st.lists(st.tuples(st.integers(min_value=0, max_value=4),
                                              st.integers(min_value=1, max_value=4)), max_size=12))
@PROPERTY
def test_l4_acceptance_feedback_moves_the_length_in_one_direction(history, passes):
    lookup = Lookup(list(history))
    for kept, checked in passes:
        kept = min(kept, checked)
        before = lookup.length(4)
        lookup.kept(kept, checked)
        after = lookup.length(4)
        if kept == checked:
            assert after >= before, (passes, before, after)
        elif kept == 0:
            # a partial pass has no direction: it moves the acceptance toward j/n, which
            # can be above or below the prior
            assert after <= before, (passes, before, after)
