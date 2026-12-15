# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded JSON request-body reader shared by the HTTP routes.

All routes that read a JSON body must use this reader instead of await request.json():
it checks the declared Content-Length, enforces the byte cap on the stream even when the
header is missing or lies, and parses in a worker thread so a large body does not block the
event loop.  Callers keep their own error mapping (RequestTooLarge, invalid JSON, queue
admission).
"""
from starlette.concurrency import run_in_threadpool

from .jsonbody import MAX_JSON_DEPTH, MAX_JSON_NODES, JSONBodyError
from .jsonbody import loads as load_json_body

MAX_BODY_BYTES = 16 * 1024 * 1024


class RequestTooLarge(ValueError):
    """The request body exceeds the configured byte cap: an HTTP 413, not an engine error."""


class BodyError(ValueError):
    """The request body is valid UTF-8 JSON shape but exceeds syntax/depth/node limits."""


def parse_json(raw, max_depth=MAX_JSON_DEPTH, max_nodes=MAX_JSON_NODES):
    """Decode one JSON body and raise BodyError for syntax or structure limit failures."""
    try:
        return load_json_body(raw, max_depth, max_nodes)
    except JSONBodyError as exc:
        raise BodyError(str(exc)) from None


async def read_json_body(request, limit, parse):
    """Read a capped request body and call parse(raw) in the threadpool."""
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            too_large = int(declared) > limit
        except ValueError:
            too_large = False
        if too_large:
            raise RequestTooLarge("the request body is larger than %d bytes" % limit)
    body = bytearray()
    async for piece in request.stream():
        body.extend(piece)
        if len(body) > limit:
            raise RequestTooLarge("the request body is larger than %d bytes" % limit)
    return await run_in_threadpool(parse, bytes(body))
