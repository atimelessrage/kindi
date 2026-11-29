"""Decoding helpers shared by the HTTP server and the per-family generation loops.

These five names used to live in `kindi/server.py`, so every backend generator imported the HTTP
module to reach them (`from .server import ...` inside `*_gen.py`) while the server imported the
backends - a cycle that made a backend unit test drag in FastAPI, and that left one owner for code
three callers depend on. They are independent of the server (no engine, no FastAPI, no state), so
they live below both. `kindi.server` re-exports them, so existing imports keep working.
"""
THINK_CLOSE = "\n\nI have thought enough; time to act.\n</think>\n\n"


class ContextOverflow(OverflowError):
    """The prompt does not fit the context. The message is OpenAI's wording: client libraries (litellm, which the
    terminus-2 agent harness uses, and the OpenAI SDKs) recognise it as a context-window error and shorten the
    conversation in place of sending the same request again."""

    def __init__(self, n, ctx, reserve=1):
        self.n, self.ctx = int(n), int(ctx)
        OverflowError.__init__(self, "This model's maximum context length is %d tokens. However, your messages "
                               "resulted in %d tokens (%d are needed for the reply to start). Please reduce the length "
                               "of the messages." % (self.ctx, self.n, self.n + reserve))


def looping(gen, min_span=240):
    """True when the last tokens are one block of 4..256 tokens repeated (at least 4 times and min_span tokens):
    a model stuck in a loop. Short legitimate repeats (table rules, a few identical lines) stay below it."""
    n = len(gen)
    for P in range(4, 257):
        reps = max(4, -(-min_span // P))
        if P * reps > n:
            # not a break: P * reps is not monotone (P=59 needs 295, P=60 needs 240), so a period whose own
            # min_span fits can sit after one that did not. A 60-token block repeated 4 times was missed here
            # at exactly 240 tokens because P=7 ended the scan first.
            continue
        tail = gen[n - P:]
        if all(gen[n - (k + 1) * P:n - k * P] == tail for k in range(1, reps)):
            return True
    return False


def response_format_schema(response_format):
    """The JSON schema inside a json_schema response_format, or None (REQ-0018).

    Accepts the OpenAI shape {"type": "json_schema", "json_schema": {"name": ...,
    "schema": {...}}} and the bare {"schema": {...}} shape; a json_schema payload
    that IS the schema (its only keys are not "schema"/"name") is taken as the
    schema itself when it does not look like the wrapper.
    """
    js = response_format.get("json_schema")
    if not isinstance(js, dict):
        return None
    if isinstance(js.get("schema"), dict):
        return js["schema"]
    if set(js) <= {"schema", "name", "strict"}:
        return None
    return js


def response_format_grammar(response_format, req=None):
    """Build the decode grammar for a response_format (assumes `_validate_request` passed).

    Validation already compiled the automaton to answer an invalid grammar with a 400 before the
    engine runs, so it parks the result on the request (`_grammar`) and generation reuses that
    object instead of building the same automaton a second time.
    """
    parked = req.get("_grammar") if isinstance(req, dict) else None
    if parked is not None:
        return parked
    from .jsongrammar import grammar_from_schema, json_object_grammar

    if response_format.get("type") == "json_object":
        return json_object_grammar()
    if response_format.get("type") == "grammar":
        from .gbnf import Grammar

        return Grammar.from_string(response_format.get("grammar") or "")
    return grammar_from_schema(response_format_schema(response_format))
