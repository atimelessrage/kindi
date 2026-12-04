# SPDX-License-Identifier: AGPL-3.0-only
"""JsonGrammar: schema-ordered JSON automaton conformance (REQ-0018, CPU-only)."""
import json
import random

import pytest

from kindi.jsongrammar import grammar_from_schema, json_object_grammar

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "addr": {"type": "object", "properties": {"city": {"type": "string"}},
                 "required": ["city"]},
        "mood": {"enum": ["happy", "sad"]},
    },
    "required": ["name", "age", "mood"],
}


def walk(grammar, text):
    st = grammar.start()
    for ch in text:
        st = grammar.advance(st, ch)
        if st is None:
            return None
    return st


def test_valid_document_walks_to_done():
    g = grammar_from_schema(SCHEMA)
    st = walk(g, '{"name": " Ada ", "age": -36, "tags": ["a", "b"], '
                 '"addr": {"city": "London"}, "mood": "happy"}')
    assert st is not None and g.done(st)
    # and it really parses, with the required fields
    parsed = json.loads('{"name": " Ada ", "age": -36, "tags": ["a", "b"], '
                        '"addr": {"city": "London"}, "mood": "happy"}')
    assert parsed["name"] == " Ada "


def test_number_prefix_has_no_dead_end():
    """`1.e` was a live number buffer although no completion of it is a number (the exponent
    needed the fraction to have digits), so the automaton walked into a state it could not leave."""
    g = grammar_from_schema({"type": "object", "properties": {"x": {"type": "number"}},
                             "required": ["x"]})
    assert walk(g, '{"x": 1.') is not None          # still a prefix of 1.5
    assert walk(g, '{"x": 1.e') is None            # no number starts like that
    assert walk(g, '{"x": 1e') is not None          # and a bare exponent prefix stays live
    assert g.done(walk(g, '{"x": 1.5e-3}'))
    assert g.done(walk(g, '{"x": -0.25}'))


def test_optionals_can_be_skipped():
    g = grammar_from_schema(SCHEMA)
    assert g.done(walk(g, '{"name": "x\\u00e9", "age": 0, "mood": "sad"}'))
    assert g.done(walk(g, '{"name": "x", "age": 2, "mood": "happy"}'))


@pytest.mark.parametrize("doc", [
    '{"age": 3, "name": "x", "mood": "happy"}',          # required out of order
    '{"name": "x", "mood": "happy"}',                     # missing a required property
    '{"name": "x", "age": 2, "mood": "meh"}',             # enum value not in the set
    '{"name": "x", "age": 1.5, "mood": "happy"}',         # integer needs canonical form
    '{"name": 5, "age": 2, "mood": "happy"}',             # wrong scalar type
    '{"name": "x", "age": 1.2.3, "mood": "happy"}',      # number prefix is dead after 1.2.3
    '{"name": "x", "age": 1e2.3, "mood": "happy"}',      # no fraction after an exponent
    '{"nam": "x", "age": 2, "mood": "happy"}',          # a proper prefix of a key is not the key
    '{"name": "x", "age": 2, "extras": 1, "mood": "happy"}',  # unknown key
    '{"name": "x", "age": 2, "mood": "happy",}',          # trailing comma
])
def test_schema_violations_are_rejected(doc):
    g = grammar_from_schema(SCHEMA)
    assert walk(g, doc) is None


def test_random_schema_instances_walk_and_parse():
    g = grammar_from_schema(SCHEMA)
    rng = random.Random(11)
    for _ in range(40):
        doc = {
            "name": "".join(rng.choice("ab \tλ🎉") for _ in range(rng.randrange(0, 12))),
            "age": rng.randrange(-999, 999),
            "mood": rng.choice(["happy", "sad"]),
        }
        if rng.random() < 0.5:
            doc["tags"] = [rng.choice(["x", "y"]) for _ in range(rng.randrange(0, 3))]
        if rng.random() < 0.5:
            doc["addr"] = {"city": rng.choice(["L", "M"])}
        # reorder to schema order (name, age, tags, addr, mood)
        ordered = {**{k: doc[k] for k in ("name", "age", "tags", "addr", "mood") if k in doc}}
        text = json.dumps(ordered, ensure_ascii=False)
        st = walk(g, text)
        assert st is not None and g.done(st), text
        assert json.loads(text) == ordered


def test_json_object_accepts_nested_generic():
    g = json_object_grammar()
    text = '{"a": 1.5e3, "b": [true, false, null, {"c": "d"}], "e": "x\\n\\u263A"}'
    assert g.done(walk(g, text))
    assert g.done(walk(g, '{"a\\u0041": [1]}'))
    assert g.done(walk(g, '{"a":{"b":{"c":{"d":[]}}}}'))
    assert walk(g, '{"a": 01}') is None
    assert walk(g, '{} x') is None
    assert not g.done(walk(g, '{"a": "unterminated}'))


@pytest.mark.parametrize("schema", [
    {"type": "frob"},
    {"type": "object", "properties": {"x": {"enum": [{"a": 1}]}}},
    {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["y"]},
    {"properties": "not-a-dict"},
    {"type": "array", "items": "not-a-dict"},
    {"type": "object", "properties": {"x": {"type": "string"}}, "minLength": 2},   # unsupported key
    {"type": "object", "properties": {"x": {"enum": "happy"}}},                     # enum is not an array
    {"type": "object", "properties": {"x": {"enum": []}}},                          # empty enum
    {"type": "object", "properties": {"x": {"type": []}}},                          # empty type list
    {"type": "object", "properties": {"x": {"type": ["string", "frob"]}}},          # unknown type
    {"type": "object", "properties": {"x": {"type": "string"}}, "required": "x"},   # required is not a list
])
def test_invalid_schemas_are_refused(schema):
    with pytest.raises(ValueError):
        grammar_from_schema(schema)


# every char the automaton can ever consume: JSON structure, scalars, the schema's
# keys and enum literals, and a few generic word chars for free-form names
_ALPHABET = set('"{}[],:0123456789tfntruefalsn-.eE)') | set(' \t')
for _name, _sub in SCHEMA["properties"].items():
    _ALPHABET |= set(_name)
    _ALPHABET |= set("".join(_sub.get("enum", [])))
ALPHABET = sorted(_ALPHABET)


def _reachable_states(grammar, limit=3000):
    seen = {grammar.start()}
    frontier = [grammar.start()]
    while frontier and len(seen) < limit:
        st = frontier.pop()
        for ch in ALPHABET:
            nxt = grammar._step(st, ch)
            if nxt is not None and nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    return seen


def test_every_reachable_state_is_live():
    """Forward completeness: every reachable state has at least one continuation."""
    for grammar in (grammar_from_schema(SCHEMA), json_object_grammar()):
        for st in _reachable_states(grammar):
            assert any(grammar._step(st, ch) is not None for ch in ALPHABET), st


def test_no_comma_after_the_last_property():
    # after every named property is consumed, ',' is a dead end: it must be rejected
    # at the automaton level (the GPU gate found the empty allowed set this made).
    g = grammar_from_schema(SCHEMA)
    st = walk(g, '{"name": "x", "age": 2, "mood": "happy"')
    assert st is not None
    assert g.advance(st, ",") is None
    assert g.done(walk(g, '{"name": "x", "age": 2, "mood": "happy"}'))


def test_vocab_allowed_caches_and_filters():
    g = grammar_from_schema(SCHEMA)
    texts = ["{", '"', "}", "[", "]", ",", ":", "0", '"name"', '"age"', "x", " "]
    ids = g.vocab_allowed(g.start(), texts)
    assert ids.tolist() == [0, 11]
    again = g.vocab_allowed(g.start(), texts)
    assert again is ids


def test_vocab_allowed_after_open_brace_expects_a_key():
    g = grammar_from_schema(SCHEMA)
    st = walk(g, "{")
    texts = ["{", '"', "}", "[", "]", ",", ":", '"name"', '"age"', '"mood"', '"tags"', "0"]
    ids = g.vocab_allowed(st, texts)
    # after '{': a key-start or the name key; '"' alone is a key start
    assert ids.tolist() == [1, 7]
def test_enum_literals_that_prefix_each_other_both_complete():
    """`enum [1, 12]` is two legal documents, not one: the shorter literal must end at its
    terminator instead of waiting for the longer sibling (2026-11-29 audit)."""
    g = grammar_from_schema({"type": "object", "properties": {"x": {"enum": [1, 12]}},
                             "required": ["x"]})
    assert g.done(walk(g, '{"x": 1}'))
    assert g.done(walk(g, '{"x": 12}'))
    st = walk(g, '{"x": 1')
    assert st is not None and not g.done(st)      # it can still become 12
    assert walk(g, '{"x": 2}') is None

    g = grammar_from_schema({"type": "object", "properties": {"x": {"enum": ["a", "ab"]}},
                             "required": ["x"]})
    assert g.done(walk(g, '{"x": "a"}'))
    assert g.done(walk(g, '{"x": "ab"}'))
    assert walk(g, '{"x": "b"}') is None


def test_a_root_level_enum_with_prefix_literals_is_done_at_the_shorter_one():
    g = grammar_from_schema({"enum": [1, 12]})
    assert g.done(walk(g, "1"))
    assert g.done(walk(g, "12"))
    assert walk(g, "13") is None


def test_a_type_union_accepts_every_listed_type():
    """`type: ["integer", "number"]` means any number; taking the first branch rejected 1.5
    (2026-11-29 audit)."""
    for types in (["integer", "number"], ["number", "integer"]):
        g = grammar_from_schema({"type": "object", "properties": {"x": {"type": types}},
                                 "required": ["x"]})
        for doc in ('{"x": 2}', '{"x": -3}', '{"x": 0}', '{"x": 1.5}', '{"x": 2.5e-3}'):
            assert g.done(walk(g, doc)), (types, doc)
        for doc in ('{"x": "2"}', '{"x": 1.2.3}', '{"x": true}'):
            assert walk(g, doc) is None, (types, doc)


def test_a_union_of_disjoint_types_still_rejects_the_others():
    g = grammar_from_schema({"type": "object", "properties": {"x": {"type": ["boolean", "null"]}},
                             "required": ["x"]})
    assert g.done(walk(g, '{"x": true}'))
    assert g.done(walk(g, '{"x": null}'))
    assert walk(g, '{"x": 2}') is None
def test_a_root_level_number_schema_completes_without_a_delimiter():
    """A root scalar has no `}` to end it: the finished number must itself be a complete
    document, or EOS is never allowed and a `type: number` reply can only stop at
    max_tokens (found by the property harness, 2026-11-29)."""
    for schema, docs in (({"type": "integer"}, ["0", "42", "-7"]),
                         ({"type": "number"}, ["0", "1.5", "-2.5e3"]),
                         ({"type": ["integer", "number"]}, ["7", "0.25"])):
        grammar = grammar_from_schema(schema)
        for doc in docs:
            state = walk(grammar, doc)
            assert state is not None and grammar.done(state), (schema, doc)
    assert walk(grammar_from_schema({"type": "integer"}), "1.5") is None
    assert walk(grammar_from_schema({"type": "number"}), "1.2.3") is None


def test_an_array_schema_must_say_what_its_items_are():
    """`{"type": "array"}` used to compile to an unbounded array (the "any_arr" node), so the reply
    could not be finished to a delimiter and the constraint named nothing. It is a 400 now."""
    for schema in ({"type": "array"},
                   {"type": "object", "properties": {"a": {"type": "array"}}},
                   {"type": ["array", "null"], "items": None}):
        with pytest.raises(ValueError, match='an array schema needs an "items" schema'):
            grammar_from_schema(schema)


def test_nonfinite_enum_and_const_are_rejected():
    """json.dumps writes NaN/Infinity by default; neither is valid JSON, so a schema that
    names one cannot compile into a constrained grammar."""
    for schema in ({"enum": [float("nan")]}, {"const": float("inf")},
                   {"type": "object", "properties": {"x": {"enum": [float("-inf")]}}}):
        with pytest.raises(ValueError, match="finite"):
            grammar_from_schema(schema)


def test_a_deep_schema_is_rejected_before_recursion():
    schema = {"type": "array", "items": None}
    inner = schema
    for _ in range(140):
        inner["items"] = {"type": "array", "items": {"type": "string"}}
        inner = inner["items"]
    with pytest.raises(ValueError, match="nested too deeply"):
        grammar_from_schema(schema)


def test_required_must_be_an_array_of_property_names():
    """A `required` that is a string (or holds non-strings) was accepted whenever the schema had no
    `properties` block, because the object branch returned "any object" before checking it."""
    for schema in ({"required": "a"},
                   {"type": "object", "required": "a"},
                   {"type": "object", "required": {"a": 1}},
                   {"type": "object", "properties": {"a": {"type": "string"}}, "required": [1]}):
        with pytest.raises(ValueError, match="required must be an array of property names"):
            grammar_from_schema(schema)
    grammar_from_schema({"type": "object", "required": []})        # an empty list is legal
