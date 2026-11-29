# SPDX-License-Identifier: AGPL-3.0-only
"""Independent reference models and generators for the property-based harness.

Nothing in this module imports `kindi`. Each model is written from the requirement
text - the GBNF/schema contract of REQ-0018, the prompt-lookup drafting contract -
so a failing property is a disagreement between two independent implementations,
not a mirror of the code under test.

Determinism: the suites that use these strategies set ``derandomize=True`` and no
example database, so the same commit produces the same examples, and Hypothesis
still prints (and shrinks) a failing counterexample and its reproduction blob.
"""
import itertools
import json
import math

from hypothesis import strategies as st

# --- JSON schema: model ----------------------------------------------------

JSON_ALPHABET = '{}[]",:0123456789.-+eE \tabfcnrstu'
_SCALAR_KINDS = ("string", "integer", "number", "boolean", "null")
MAX_WORD = 5           # longest GBNF word the language model enumerates


def _json_text(value):
    """The canonical JSON text of a literal - the unit an `enum` compares."""
    return json.dumps(value, ensure_ascii=False)


def _same_literal(a, b):
    # 1 and True are equal in Python but different JSON literals, and 1 vs 1.0 differ too.
    return _json_text(a) == _json_text(b)


def valid_document(value, schema):
    """An independent validator for the schema subset REQ-0018 accepts.

    Deliberately strict where JSON is: a bool is not an integer, `1.0` is not an
    integer, and an enum matches by canonical literal text.
    """
    if "enum" in schema:
        return any(_same_literal(value, lit) for lit in schema["enum"])
    typ = schema.get("type")
    if isinstance(typ, list):
        return any(valid_document(value, {k: v for k, v in schema.items() if k != "type"}
                                  | {"type": one}) for one in typ)
    if typ is None and "properties" in schema:
        typ = "object"
    if typ == "object":
        if not isinstance(value, dict):
            return False
        props = schema.get("properties") or {}
        if any(key not in props for key in value):
            return False
        if any(name not in value for name in schema.get("required") or ()):
            return False
        return all(valid_document(sub, props[name]) for name, sub in value.items())
    if typ == "array":
        if not isinstance(value, list):
            return False
        items = schema.get("items")
        return all(valid_document(item, items) for item in value) if items else True
    if typ == "string":
        return isinstance(value, str)
    if typ == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if typ == "number":
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value))
    if typ == "boolean":
        return isinstance(value, bool)
    if typ == "null":
        return value is None
    raise AssertionError("the reference model does not know the schema %r" % (schema,))


def _enum_literals():
    return st.one_of(st.booleans(), st.none(), st.integers(min_value=-20, max_value=20),
                     st.text(alphabet="abc", max_size=3))


def scalar_schemas():
    return st.one_of(
        st.sampled_from([{"type": kind} for kind in _SCALAR_KINDS]),
        st.lists(st.sampled_from(_SCALAR_KINDS), min_size=2, max_size=3, unique=True)
        .map(lambda kinds: {"type": kinds}),
        st.lists(_enum_literals(), min_size=1, max_size=3).map(lambda vs: {"enum": vs}),
    )


@st.composite
def object_schemas(draw, depth=0, max_props=3):
    names = draw(st.lists(st.text(alphabet="abcdef", min_size=1, max_size=3),
                          min_size=0, max_size=max_props, unique=True))
    props = {}
    for name in names:
        if depth:
            props[name] = draw(st.one_of(scalar_schemas(), array_schemas(depth - 1),
                                         object_schemas(depth - 1, 2)))
        else:
            props[name] = draw(scalar_schemas())
    schema = {"type": "object", "properties": props}
    if names:
        required = draw(st.lists(st.sampled_from(names), unique=True))
        if required:
            schema["required"] = required
    return schema


def array_schemas(depth=0):
    inner = scalar_schemas() if depth == 0 else st.one_of(scalar_schemas(), object_schemas(depth - 1))
    return inner.map(lambda sub: {"type": "array", "items": sub})


def root_schemas(depth=1):
    return st.one_of(object_schemas(depth), array_schemas(depth), scalar_schemas())


@st.composite
def instances(draw, schema):
    """A schema-valid value, built in the schema's own property order."""
    if "enum" in schema:
        return draw(st.sampled_from(schema["enum"]))
    typ = schema.get("type")
    if isinstance(typ, list):
        typ = draw(st.sampled_from(typ))
    if typ is None:
        typ = "object"
    if typ == "string":
        return draw(st.text(alphabet="abc \u00e9", max_size=6))
    if typ == "integer":
        return draw(st.integers(min_value=-999, max_value=999))
    if typ == "number":
        return draw(st.floats(min_value=-1e6, max_value=1e6,
                              allow_nan=False, allow_infinity=False))
    if typ == "boolean":
        return draw(st.booleans())
    if typ == "null":
        return None
    if typ == "array":
        return draw(st.lists(instances(schema["items"]), max_size=3))
    required = set(schema.get("required") or ())
    out = {}
    for name, sub in (schema.get("properties") or {}).items():
        if name in required or draw(st.booleans()):
            out[name] = draw(instances(sub))
    return out


@st.composite
def schema_documents(draw, depth=1):
    """(schema, value, canonical text in schema order)."""
    schema = draw(root_schemas(depth))
    value = draw(instances(schema))
    return schema, value, json.dumps(value, ensure_ascii=False)


@st.composite
def mutated_documents(draw):
    """A valid document with 1-3 insert/delete/replace edits.

    Most edits are rejected by the automaton; the property only constrains the ones it
    accepts, and this generator is what makes those non-trivial.
    """
    schema, _value, text = draw(schema_documents())
    for _ in range(draw(st.integers(min_value=1, max_value=3))):
        index = draw(st.integers(min_value=0, max_value=len(text)))
        op = draw(st.sampled_from(("insert", "delete", "replace")))
        ch = draw(st.sampled_from(JSON_ALPHABET))
        if op == "insert" or index == len(text):
            text = text[:index] + ch + text[index:]
        elif op == "delete":
            text = text[:index] + text[index + 1:]
        else:
            text = text[:index] + ch + text[index + 1:]
    return schema, text


def token_vocabularies():
    """Token texts a sampler might offer: fragments, whole keys, structure, junk."""
    fragment = st.text(alphabet='{}[]",:0123456789abcdef \t', min_size=0, max_size=4)
    return st.lists(fragment, min_size=1, max_size=12)


# --- GBNF: model -----------------------------------------------------------

LETTERS = "abc"
# The language model enumerates words up to MAX_WORD; one more character is enough to
# witness "this prefix can still finish" because an unbounded repetition only ever wraps
# a one-character atom here (see _gbnf_extend), so it tiles the word one character at a time.
MODEL_CAP = MAX_WORD + 1


def _single_char_nodes():
    """Atoms that match exactly one character - the only bodies a `*`/`+` may take here."""
    return st.one_of(
        st.sampled_from(LETTERS).map(lambda ch: ("lit", ch)),
        st.text(alphabet=LETTERS, min_size=1, max_size=2).map(lambda s: ("class", s)),
        st.tuples(st.sampled_from(LETTERS), st.sampled_from(LETTERS))
        .map(lambda lo_hi: ("range",) + tuple(sorted(lo_hi))),
    )


def _gbnf_leaves():
    return st.one_of(
        st.text(alphabet=LETTERS, min_size=1, max_size=2).map(lambda s: ("lit", s)),
        st.text(alphabet=LETTERS, min_size=1, max_size=3).map(lambda s: ("class", s)),
        st.tuples(st.sampled_from(LETTERS), st.sampled_from(LETTERS))
        .map(lambda lo_hi: ("range",) + tuple(sorted(lo_hi))),
    )


def _gbnf_extend(children):
    return st.one_of(
        st.lists(children, min_size=1, max_size=3).map(lambda xs: ("seq", tuple(xs))),
        st.lists(children, min_size=2, max_size=3).map(lambda xs: ("alt", tuple(xs))),
        children.map(lambda child: ("opt", child)),
        _single_char_nodes().map(lambda child: ("star", child)),
        _single_char_nodes().map(lambda child: ("plus", child)),
        st.tuples(children, st.integers(min_value=0, max_value=2),
                  st.integers(min_value=0, max_value=3))
        .map(lambda args: ("rep", args[0], min(args[1], args[2]), args[2])),
    )


def gbnf_asts():
    """Regular GBNF ASTs whose longest word is short enough to enumerate."""
    return st.recursive(_gbnf_leaves(), _gbnf_extend, max_leaves=9)


def _has_zero_repeat(node):
    """`{0,0}` is the empty language; the parser is not asked to accept that shape."""
    kind = node[0]
    if kind == "rep" and node[3] == 0:
        return True
    if kind in ("seq", "alt"):
        return any(_has_zero_repeat(child) for child in node[1])
    if kind in ("opt", "star", "plus", "rep"):
        return _has_zero_repeat(node[1])
    return False


def gbnf_cases():
    """ASTs the harness can model exactly: short words, no empty-repetition corner."""
    return gbnf_asts().filter(lambda ast: ast_max_len(ast) <= MAX_WORD
                             and not _has_zero_repeat(ast))


def ast_max_len(node):
    kind = node[0]
    if kind == "lit":
        return len(node[1])
    if kind in ("class", "range"):
        return 1
    if kind == "seq":
        return sum(ast_max_len(child) for child in node[1])
    if kind == "alt":
        return max(ast_max_len(child) for child in node[1])
    if kind == "opt":
        return ast_max_len(node[1])
    if kind in ("star", "plus"):
        return MAX_WORD
    if kind == "rep":
        return node[3] * ast_max_len(node[1])
    raise AssertionError("unknown AST node %r" % (node,))


def _nullable(node):
    kind = node[0]
    if kind == "lit":
        return node[1] == ""
    if kind in ("class", "range"):
        return False
    if kind == "seq":
        return all(_nullable(child) for child in node[1])
    if kind == "alt":
        return any(_nullable(child) for child in node[1])
    if kind in ("opt", "star"):
        return True
    if kind == "plus":
        return _nullable(node[1])
    if kind == "rep":
        return node[2] == 0 or _nullable(node[1])
    raise AssertionError("unknown AST node %r" % (node,))


def ast_alphabet(node):
    kind = node[0]
    if kind == "lit":
        return set(node[1])
    if kind == "class":
        return set(node[1])
    if kind == "range":
        return {chr(code) for code in range(ord(node[1]), ord(node[2]) + 1)}
    if kind in ("seq", "alt"):
        out = set()
        for child in node[1]:
            out |= ast_alphabet(child)
        return out
    return ast_alphabet(node[1])


def ast_words(node, cap=MAX_WORD):
    """The language of the AST, as every word of at most `cap` characters."""
    kind = node[0]
    if kind == "lit":
        return {node[1]} if len(node[1]) <= cap else set()
    if kind == "class":
        return set(node[1])
    if kind == "range":
        return {chr(code) for code in range(ord(node[1]), ord(node[2]) + 1)}
    if kind == "alt":
        out = set()
        for child in node[1]:
            out |= ast_words(child, cap)
        return out
    if kind == "seq":
        out = {""}
        for child in node[1]:
            out = _concat(out, ast_words(child, cap), cap)
        return out
    if kind == "opt":
        return {""} | ast_words(node[1], cap)
    if kind in ("star", "plus"):
        body = ast_words(node[1], cap) - {""}
        closure, frontier = {""}, {""}
        while frontier:
            grown = _concat(frontier, body, cap) - closure
            closure |= grown
            frontier = grown
        if kind == "star":
            return closure
        # (x)+ holds "" exactly when x can: one empty repetition
        return closure if _nullable(node[1]) else closure - {""}
    if kind == "rep":
        body, low, high = ast_words(node[1], cap), node[2], node[3]
        out = set()
        for times in range(low, high + 1):
            part = {""}
            for _ in range(times):
                part = _concat(part, body, cap)
            out |= part
        return out
    raise AssertionError("unknown AST node %r" % (node,))


def _concat(left, right, cap):
    return {a + b for a in left for b in right if len(a) + len(b) <= cap}


def gbnf_text(node):
    """The AST as GBNF text, grouped so a quantifier binds one item."""
    kind = node[0]
    if kind == "lit":
        return '"%s"' % node[1]
    if kind == "class":
        return "[%s]" % node[1]
    if kind == "range":
        return "[%s-%s]" % (node[1], node[2])
    if kind == "seq":
        return " ".join(_atom(child) for child in node[1])
    if kind == "alt":
        return " | ".join(_atom(child) for child in node[1])
    return _atom(node)


def _atom(node):
    """One GBNF item that a following `?`/`*`/`+`/`{m,n}` binds to."""
    kind = node[0]
    if kind in ("lit", "class", "range"):
        return gbnf_text(node)
    if kind == "opt":
        return _atom(node[1]) + "?"
    if kind == "star":
        return _atom(node[1]) + "*"
    if kind == "plus":
        return _atom(node[1]) + "+"
    if kind == "rep":
        return _atom(node[1]) + "{%d,%d}" % (node[2], node[3])
    return "(" + gbnf_text(node) + ")"


def all_words(alphabet, max_len):
    """Every string over alphabet of length 0..max_len, shortest first."""
    letters = "".join(sorted(alphabet))
    for length in range(max_len + 1):
        for parts in itertools.product(letters, repeat=length):
            yield "".join(parts)


# --- prompt lookup: model --------------------------------------------------

def lookup_continuation(history, nmin=2, nmax=4, kmax=4):
    """What followed the last earlier occurrence of the longest repeating n-gram.

    The requirement is the sentence in `kindi/lookup.py`'s docstring: the draft is the
    text after the most recent earlier occurrence of the longest matching suffix, so
    this scans the history independently of the index the code maintains.
    """
    for size in range(nmax, nmin - 1, -1):
        if len(history) < size:
            continue
        tail = list(history[-size:])
        for start in range(len(history) - size - 1, -1, -1):
            if list(history[start:start + size]) == tail:
                return list(history[start + size:start + size + kmax])
    return []


def lookup_histories():
    return st.lists(st.integers(min_value=0, max_value=3), min_size=0, max_size=24)

# --- prompt cache: models --------------------------------------------------

class _LruStore(object):
    """The bookkeeping both caches share: entries keyed by their exact tokens, least recently
    saved evicted first while more than `keep` remain, or while the optional byte cap is over.

    Recency is an insertion counter, not a clock: the implementation stamps `used` with
    `time.time()` at each save and evicts the minimum, which is the same order whenever saves
    are distinct events (every save writes the disk first), and a counter cannot tie.
    """

    def __init__(self, keep, limit_bytes=0):
        self.keep = int(keep)
        self.limit = int(limit_bytes)
        self.entries = {}                 # token tuple -> {"p": int, "seq": int, "bytes": int, "blocks": tuple}
        self.block_bytes = {}             # shared K/V block key -> bytes on disk
        self.byte_evictions = 0
        self.seq = 0

    def _add(self, tokens, bytes_=0, blocks=()):
        self.seq += 1
        self.entries[tokens] = {"p": len(tokens), "seq": self.seq, "bytes": int(bytes_),
                                "blocks": tuple(blocks)}

    def _held(self):
        """The disk bytes a turn set holds: each turn's own files plus each shared block once."""
        used = set()
        for entry in self.entries.values():
            used.update(entry["blocks"])
        return sum(entry["bytes"] for entry in self.entries.values()) + sum(
            self.block_bytes.get(block, 0) for block in used)

    def _evict(self):
        while self.entries:
            over_keep = len(self.entries) > self.keep
            over_bytes = self.limit > 0 and self._held() > self.limit
            if not (over_keep or over_bytes):
                break
            if over_bytes:
                self.byte_evictions += 1
            oldest = min(self.entries, key=lambda t: self.entries[t]["seq"])
            del self.entries[oldest]
        used = set()
        for entry in self.entries.values():
            used.update(entry["blocks"])
        for block in list(self.block_bytes):
            if block not in used:
                del self.block_bytes[block]

    def load(self, tokens):
        """A load is a use: both caches stamp `used` on it, so it becomes the most recent."""
        tokens = tuple(tokens)
        if tokens not in self.entries:
            return False
        self.seq += 1
        self.entries[tokens]["seq"] = self.seq
        return True

    def best(self, T, lo, hi):
        """The longest stored token tuple with lo < len <= hi that T starts with, or None."""
        T = list(T)
        candidates = [t for t in self.entries if lo < len(t) <= hi and T[:len(t)] == list(t)]
        return max(candidates, key=len) if candidates else None

    def tokens(self):
        return sorted(self.entries)


class OpeningModel(_LruStore):
    """`Openings`: an entry per exact prompt, a repeat save is a no-op, nothing is replaced.

    The requirement is the class docstring in `kindi/cache.py` - the engine state after a
    prompt, found again by its longest stored prefix - so this keeps only what `best`,
    `load` and a restart read: the token tuples and their save order.
    """

    def save(self, tokens):
        tokens = tuple(tokens)
        if tokens in self.entries:
            return False                  # `save` returns early on a key it holds
        self._add(tokens)
        self._evict()
        return True


class TurnsModel(_LruStore):
    """`Turns`: a new turn replaces the older turns of the same conversation, then LRU eviction.

    The requirement is `Turns._write`: "a new turn replaces the older turns of the same
    conversation" (an older turn is one whose tokens are a prefix of the new turn's), and at
    most `keep` conversations and `disk_mb` of disk stay. The model is given each finished
    turn's measured directory bytes (and any shared-block sizes); it evicts the least recently
    used turn until both the count and byte limits hold. Dropping a turn removes its entry; its
    K/V blocks may stay shared with other turns and are not counted unless an entry references
    them.
    """

    def __init__(self, keep, disk_mb=0):
        super().__init__(keep, int(disk_mb) * 2 ** 20)

    def capture(self, tokens, bytes_=0, blocks=(), block_bytes=None):
        tokens = tuple(tokens)
        if block_bytes:
            self.block_bytes.update(block_bytes)
        for older in [t for t in self.entries if len(t) <= len(tokens) and tokens[:len(t)] == t]:
            del self.entries[older]
        self._add(tokens, bytes_, blocks)
        self._evict()
        return tokens

    def drop(self, tokens):
        self.entries.pop(tuple(tokens), None)
