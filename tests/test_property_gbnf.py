# SPDX-License-Identifier: AGPL-3.0-only
"""Property harness for GBNF grammars (REQ-0018), black box.

`property_models` renders a random regular grammar to GBNF text *and* computes its
language independently (set algebra over words, never an automaton), so the two
implementations can disagree. Properties:

  G1 language      done(advance(start, w)) == (w in L) for every word up to the cap
  G2 liveness      advance(start, w) is not None == w prefixes some word of L
                   (the dead-end rule: the sampler's allowed set is never empty)
  G3 model-based   character-by-character commands against a reference model that
                   tracks (buffer, still-extendable, complete) - the abstract state,
                   not the NFA's
  G4 contract      vocab_allowed is exactly the token texts advance() accepts
"""
from hypothesis import given, settings
from hypothesis import strategies as st
from property_models import (
    LETTERS,
    MAX_WORD,
    MODEL_CAP,
    all_words,
    ast_alphabet,
    ast_words,
    gbnf_cases,
    gbnf_text,
    token_vocabularies,
)

from kindi.gbnf import Grammar

PROPERTY = settings(derandomize=True, database=None, max_examples=25, deadline=None)


def compile_grammar(ast):
    return Grammar.from_string("root ::= " + gbnf_text(ast))


@given(gbnf_cases())
@PROPERTY
def test_g1_acceptance_equals_the_reference_language(ast):
    grammar = compile_grammar(ast)
    language = ast_words(ast, MODEL_CAP)
    text = gbnf_text(ast)
    for word in all_words(ast_alphabet(ast), MAX_WORD):
        accepted = grammar.done(grammar.advance(grammar.start(), word))
        assert accepted == (word in language), (text, word, language)


@given(gbnf_cases())
@PROPERTY
def test_g2_a_prefix_is_live_exactly_when_the_language_can_still_finish(ast):
    grammar = compile_grammar(ast)
    language = ast_words(ast, MODEL_CAP)
    text = gbnf_text(ast)
    for word in all_words(ast_alphabet(ast), MAX_WORD):
        live = grammar.advance(grammar.start(), word) is not None
        extendable = any(candidate.startswith(word) for candidate in language)
        assert live == extendable, (text, word)


@given(gbnf_cases(), st.lists(st.sampled_from(LETTERS), max_size=MAX_WORD))
@PROPERTY
def test_g3_the_character_stream_matches_the_abstract_state(ast, commands):
    """Model-based: each command appends one character; the model predicts the rest."""
    grammar = compile_grammar(ast)
    language = ast_words(ast, MODEL_CAP)
    text = gbnf_text(ast)
    state, buffer = grammar.start(), ""
    for command in commands:
        buffer += command
        state = grammar.advance(state, command)
        extendable = any(candidate.startswith(buffer) for candidate in language)
        assert (state is not None) == extendable, (text, buffer)
        if state is None:
            return                   # the model says the language died here; nothing follows
        assert grammar.done(state) == (buffer in language), (text, buffer)


@given(gbnf_cases(), st.integers(min_value=0, max_value=MAX_WORD))
@PROPERTY
def test_g4_the_token_mask_is_the_accepted_token_set(ast, cut):
    grammar = compile_grammar(ast)
    word = next(iter(ast_words(ast, MODEL_CAP)), "")
    prefix = word[:cut]
    state = grammar.advance(grammar.start(), prefix)
    assert state is not None, (gbnf_text(ast), prefix)
    texts = _vocabulary()
    expected = [i for i, token in enumerate(texts) if grammar.advance(state, token) is not None]
    assert grammar.vocab_allowed(state, texts).tolist() == expected


def _vocabulary():
    # a deterministic vocabulary: single characters, whole words, structure and junk
    vocab = list(LETTERS) + [""] + ['"', "|", "(", ")", "?", "*", "+", "{2}"]
    vocab += [word for word in all_words(LETTERS, 2)]
    vocab += ["abc", "aaa", "aab", "\n", " "]
    return vocab


@given(token_vocabularies())
@PROPERTY
def test_g4b_the_token_mask_matches_advance_on_arbitrary_texts(texts):
    grammar = Grammar.from_string('root ::= "ab" | "a" [bc] "d"')
    for prefix in ("", "a", "ab", "ac", "ad"):
        state = grammar.advance(grammar.start(), prefix)
        if state is None:
            continue
        expected = [i for i, token in enumerate(texts) if grammar.advance(state, token) is not None]
        assert grammar.vocab_allowed(state, texts).tolist() == expected
