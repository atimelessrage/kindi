# SPDX-License-Identifier: AGPL-3.0-only
"""Strict JSON-body decoding for both Kindi HTTP stacks.

Python's ``json.loads`` accepts ``NaN``/``Infinity`` and turns ``1e9999`` into
infinity; neither is JSON. A 16 MiB body can also nest deeply enough to make the
recursive decoder raise ``RecursionError``, which is not a client error unless it
is caught here. Both servers use this module so their boundaries cannot drift.
"""
import json
import math

MAX_JSON_DEPTH = 128


class JSONBodyError(ValueError):
    """A body that is not valid JSON or is outside the accepted shape."""


class NonFiniteJSON(JSONBodyError):
    """A JSON literal Python accepts but JSON forbids (NaN, Infinity, 1e9999)."""


def reject_constant(value):
    """The decoder hook that refuses NaN/Infinity instead of accepting them."""
    raise NonFiniteJSON("%s is not a JSON number" % value)


def finite_float(text):
    """The decoder hook that refuses an overflowing literal such as 1e9999."""
    value = float(text)
    if not math.isfinite(value):
        raise NonFiniteJSON("a JSON number is outside the finite range")
    return value


def depth_exceeds(value, limit=MAX_JSON_DEPTH):
    """True when a parsed JSON value nests deeper than ``limit``."""
    stack = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > limit:
            return True
        if isinstance(node, dict):
            stack.extend((child, depth + 1) for child in node.values())
        elif isinstance(node, list):
            stack.extend((child, depth + 1) for child in node)
    return False


def loads(raw, max_depth=MAX_JSON_DEPTH):
    """Parse one request body, with finite numbers and bounded nesting.

    ``raw`` is bytes or text. An empty body is the empty object, matching the
    existing body readers. Every failure is a :class:`JSONBodyError`; callers
    map it to their 400 response without leaking a decoder exception.
    """
    if isinstance(raw, (bytes, bytearray, memoryview)):
        try:
            raw = bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            raise JSONBodyError("the body is not JSON") from None
    if not isinstance(raw, str):
        raise JSONBodyError("the body is not JSON")
    try:
        value = json.loads(raw or "{}", parse_constant=reject_constant,
                           parse_float=finite_float)
    except RecursionError:
        raise JSONBodyError("the body is nested too deeply") from None
    except NonFiniteJSON:
        raise JSONBodyError("the body contains a non-finite number; JSON numbers must be finite") from None
    except ValueError:
        raise JSONBodyError("the body is not JSON") from None
    if depth_exceeds(value, max_depth):
        raise JSONBodyError("the body is nested too deeply")
    return value
