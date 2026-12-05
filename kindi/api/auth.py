# SPDX-License-Identifier: AGPL-3.0-only
"""One bearer-token check for every Kindi HTTP surface.

The OpenAI server (``kindi.server``) and the DeepSeek server
(``kindi.dsv41_server``) must answer the same question the same way: does this
request carry the configured key, compared in constant time? Keeping the answer
here means a new server cannot quietly copy the check with ``==`` (the 2026-11-22
audit found exactly that in the DeepSeek handler).

An empty key means "no authentication", the loopback default. ``header`` is the
raw ``Authorization`` value; both server stacks look it up case-insensitively,
and ``None`` and ``""`` both mean "no header".

This module has no FastAPI or HTTP-server dependency so it can be imported and
unit-tested on a CPU-only host. It also owns the loopback/fail-closed bind rule
both servers apply before they build an engine.
"""
import hashlib
import hmac


def _digest(data):
    return hashlib.sha256(data).digest()


def is_loopback(host):
    """True for the local-only bind addresses both servers accept without a key."""
    h = str(host or "").strip().lower()
    return h in ("127.0.0.1", "localhost", "::1") or h.startswith("127.")


def bind_refusal(host, api_key, allow_no_auth=False):
    """The fail-closed startup message for a keyless non-loopback bind, or None.

    Both HTTP stacks call this before they build an engine: a keyless bind on the LAN
    exposes every route, and the explicit ``KINDI_ALLOW_NO_AUTH=1`` override is the only
    way to accept that risk knowingly.
    """
    if api_key or is_loopback(host) or allow_no_auth:
        return None
    return ("refusing to serve on %s without an API key; bind --host 127.0.0.1 or set --api-key "
            "(KINDI_ALLOW_NO_AUTH=1 overrides)" % host)


def bearer_matches(header, key):
    """True when ``header`` is ``Bearer <key>``, or when no key is configured.

    The comparison is over SHA-256 digests, not the raw strings: ``compare_digest``
    returns immediately on a length mismatch, so comparing the header directly would
    leak whether the guess has the key's length (a timing oracle for the key length).
    Digests are always the same length, so only match/no-match leaks.
    """
    if not key:
        return True
    supplied = (header or "").encode("utf-8")
    return hmac.compare_digest(_digest(supplied), _digest(("Bearer " + key).encode("utf-8")))


def health_is_detailed(host, api_key, header):
    """True when ``/health`` may return the queue, slot and expert inventory.

    A keyed server requires the key. A keyless server keeps the detailed view local:
    the same rule as the main server, so a deliberate ``KINDI_ALLOW_NO_AUTH=1`` LAN
    bind cannot turn the probe into an unauthenticated host inventory.
    """
    if api_key:
        return bearer_matches(header, api_key)
    return is_loopback(host)
