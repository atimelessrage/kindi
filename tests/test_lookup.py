# SPDX-License-Identifier: AGPL-3.0-only
"""Prompt-lookup drafting: the proposal, its length policy, the index reuse and the acceptance
feedback (REQ speculation, CPU-only).

The contract the engine depends on: `draft(kmax)` proposes the tokens that followed the last
occurrence of the text's tail, never more than `kmax`, and nothing when a draft is expected to
cost time (a 4-token match still gets one token so the acceptance can be re-measured);
`extend_prompt` reuses the index for an appended prompt only when the old text is a prefix;
`kept(j, n)` is the only feedback, and it moves the drafted length.
"""
from kindi.lookup import CHECK_COST, Lookup


def test_a_repeated_phrase_is_proposed_verbatim():
    # "1 2 3" occurred earlier and was followed by 4 5: that is the draft
    lk = Lookup([1, 2, 3, 4, 5, 1, 2, 3])
    assert lk.draft(2) == [4]               # the 60% prior buys one token
    lk.kept(2, 2)                           # perfect acceptance buys two, still copied verbatim
    assert lk.draft(2) == [4, 5]


def test_the_draft_never_exceeds_kmax():
    lk = Lookup([1, 2, 3, 4, 5, 6, 7, 1, 2, 3])
    for _ in range(20):
        lk.kept(8, 8)                        # perfect acceptance: the length policy wants more
    assert len(lk.draft(2)) <= 2
    assert lk.draft(0) == []


def test_no_earlier_match_proposes_nothing():
    assert Lookup([7, 8, 9]).draft(4) == []
    assert Lookup([]).draft(4) == []


def test_the_acceptance_moves_the_draft_length():
    """The length is the token rate per check-pass cost, so a better acceptance buys more tokens."""
    lk = Lookup([1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5])
    assert lk.length(4) == 1                 # the 60% prior
    for _ in range(3):
        lk.kept(4, 4)                        # every drafted token kept
    assert lk.length(4) > 1


def test_a_rejected_pass_shrinks_the_length_toward_no_draft():
    lk = Lookup([1, 2, 3, 4, 5, 6, 1, 2, 3, 4])
    for _ in range(6):
        lk.kept(0, 4)                        # every draft rejected
    assert lk.length(4) == 0
    assert lk.draft(4) == [5]                # the 4-token match still measures acceptance once


def test_a_short_match_does_not_draft_when_the_length_is_zero():
    # only a 2-gram repeats, so there is no nmax-gram to re-measure acceptance with
    lk = Lookup([1, 2, 1, 2])
    for _ in range(6):
        lk.kept(0, 4)
    assert lk.draft(4) == []


def test_the_check_cost_table_bounds_the_length():
    assert CHECK_COST[1] == 1.0 and list(CHECK_COST) == list(range(1, 9))
    # a check pass that costs 99 steps cannot pay for any draft
    lk = Lookup([1, 2, 3, 4, 5, 6, 1, 2, 3, 4], cost={k: 99.0 for k in range(2, 9)})
    assert lk.length(4) == 0


def test_extend_prompt_reuses_the_index_when_the_old_text_is_a_prefix():
    lk = Lookup([1, 2, 3, 4, 5, 6, 7, 1, 2, 3])
    lk.kept(4, 4)                            # a measured acceptance...
    assert lk.extend_prompt([1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5]) is True
    assert lk.h == [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5]
    assert (lk.acc, lk.tries) == (3.0, 5.0)  # ...is reset: it belonged to the old prompt
    # the appended 4, 5 completes the earlier "2 3 4 5" match, whose continuation is 6
    assert lk.draft(2) == [6]


def test_extend_prompt_refuses_a_changed_or_shortened_text():
    lk = Lookup([1, 2, 3, 4])
    assert lk.extend_prompt([9, 2, 3, 4]) is False
    assert lk.h == [1, 2, 3, 4]
    assert lk.extend_prompt([1, 2]) is False
    assert lk.h == [1, 2, 3, 4]


def test_match_context_prefers_the_occurrence_with_the_longer_shared_suffix():
    """The newest occurrence of the tail is followed by 40, but the older one shares a longer
    context (1 2 ...) with the text's end, so the older continuation is the better draft."""
    ids = [1, 2, 7, 8, 9, 10, 30,
           99, 2, 7, 8, 9, 10, 40,
           1, 2, 7, 8, 9, 10]
    assert Lookup(ids).draft(4) == [40]
    assert Lookup(ids, match_context=True).draft(4) == [30]
