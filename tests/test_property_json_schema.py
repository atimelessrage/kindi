# SPDX-License-Identifier: AGPL-3.0-only
"""Property harness for the JSON-schema automaton (REQ-0018), black box.

The reference model is `property_models.valid_document` plus the schema-driven
instance generator; neither shares a line with `kindi.jsongrammar`. Properties:

  P1 soundness      accepted text is valid JSON and validates against the schema
  P2 soundness      ... also under inserted/deleted/replaced characters
  P3 completeness   every schema-ordered instance generated from the schema is accepted
  P4 safety         every prefix of an accepted document is a live state (no dead ends)
  P5 algebra        advance(advance(s, a), b) == advance(s, a + b) (a monoid action)
  P6 contract       vocab_allowed(state, texts) is exactly the tokens advance() accepts

Fixed, derandomized generation (see `PROPERTY`), so a run is reproducible; a
failure still shrinks to a minimal document and prints Hypothesis' blob.
"""
import json

from hypothesis import given, settings
from hypothesis import strategies as st
from property_models import mutated_documents, schema_documents, token_vocabularies, valid_document

from kindi.jsongrammar import grammar_from_schema

PROPERTY = settings(derandomize=True, database=None, max_examples=40, deadline=None)


def walk(grammar, text):
    """The observable state after a text, or None when the automaton rejects it."""
    state = grammar.start()
    for ch in text:
        state = grammar.advance(state, ch)
        if state is None:
            return None
    return state


@given(schema_documents())
@PROPERTY
def test_p3_every_generated_instance_is_accepted(schema_document):
    schema, value, text = schema_document
    assert valid_document(value, schema), "the generator produced an invalid value: %r" % (schema,)
    grammar = grammar_from_schema(schema)
    state = walk(grammar, text)
    assert state is not None, (schema, text)
    assert grammar.done(state), (schema, text)


@given(mutated_documents())
@PROPERTY
def test_p1_p2_accepted_text_is_a_valid_document(mutation):
    """Soundness, including corrupted documents the automaton still accepts."""
    schema, text = mutation
    grammar = grammar_from_schema(schema)
    state = walk(grammar, text)
    if state is None or not grammar.done(state):
        return                       # rejected texts are unconstrained: only soundness matters
    parsed = json.loads(text)        # an accepted document must be JSON at all
    assert valid_document(parsed, schema), (schema, text)


@given(schema_documents())
@PROPERTY
def test_p4_every_prefix_of_an_accepted_document_is_live(schema_document):
    schema, _value, text = schema_document
    grammar = grammar_from_schema(schema)
    state = grammar.start()
    for index, ch in enumerate(text):
        state = grammar.advance(state, ch)
        assert state is not None, (schema, text[:index + 1])
    assert grammar.done(state)


@given(schema_documents(), st.integers(min_value=0, max_value=200))
@PROPERTY
def test_p5_advance_is_a_monoid_action(schema_document, split):
    """Splitting a document anywhere cannot change the state it lands in."""
    schema, _value, text = schema_document
    grammar = grammar_from_schema(schema)
    cut = min(split, len(text))
    stepwise = grammar.advance(walk(grammar, text[:cut]), text[cut:])
    assert stepwise == walk(grammar, text)


@given(schema_documents(), st.integers(min_value=0, max_value=200))
@PROPERTY
def test_p5_a_state_is_immutable_under_advance(schema_document, split):
    """Advancing does not mutate the state it started from: the same prefix re-advances alike."""
    schema, _value, text = schema_document
    grammar = grammar_from_schema(schema)
    cut = min(split, len(text))
    prefix_state = walk(grammar, text[:cut])
    first = grammar.advance(prefix_state, text[cut:])
    second = grammar.advance(prefix_state, text[cut:])
    assert first == second
    assert grammar.done(first) == grammar.done(second)


@given(schema_documents(), token_vocabularies())
@PROPERTY
def test_p6_the_token_mask_is_the_accepted_token_set(schema_document, texts):
    """The sampler only ever sees ids whose text the automaton accepts, and never fewer."""
    schema, _value, text = schema_document
    grammar = grammar_from_schema(schema)
    state = walk(grammar, text[:len(text) // 2])
    expected = [i for i, token in enumerate(texts) if grammar.advance(state, token) is not None]
    assert grammar.vocab_allowed(state, texts).tolist() == expected
