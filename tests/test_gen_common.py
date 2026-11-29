"""The decode helpers shared by the server and the per-family generation loops.

The loop detector is the one that a review found blind at its own documented minimum: `P * reps` is not
monotone in the period, so a `break` at the first period that did not fit skipped the periods that did.
"""
from kindi.gen_common import ContextOverflow, looping


def test_a_four_rep_block_at_min_span_is_detected():
    """`min_span` promises a loop once a period repeats four times and reaches 240 tokens.

    P=59 needs 295 (59 * 5) while P=60 needs 240 (60 * 4), so a scan that stops at the first product over
    n missed every period from 8 to 60 at exactly 240 tokens.
    """
    assert looping(list(range(60)) * 4) is True
    assert looping(list(range(10)) * 24) is True
    assert looping(list(range(4)) * 60) is True


def test_the_detector_needs_the_full_min_span():
    gen = list(range(60)) * 4
    assert looping(gen[:239]) is False
    assert looping(gen[:240]) is True


def test_a_short_repeat_is_not_a_loop():
    assert looping(list(range(60)) * 3) is False          # three repeats are under the four-rep rule
    assert looping([]) is False
    assert looping([1, 2, 3] * 3) is False                # too short for any 240-token span


def test_context_overflow_keeps_the_openai_wording():
    error = ContextOverflow(9000, 8192, reserve=1)
    assert isinstance(error, OverflowError)
    assert (error.n, error.ctx) == (9000, 8192)
    assert "maximum context length is 8192" in str(error)
