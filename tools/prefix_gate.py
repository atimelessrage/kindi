"""Validate a stable-prefix agent prompt-reuse gate report.

The roadmap asks for a measurable answer, not a promise: a 2K stable
system/tools prefix followed by four turns, cache on versus
``KINDI_PROMPT_CACHE=0``, and one restart.  This module owns the report
arithmetic; a model run owns the rows.

Report schema (version 1)::

    {
      "schema": 1,
      "model": "bonsai2-2b",
      "stable_prefix_tokens": 2200,
      "stable_prefix_sha256": "<64 lowercase hex characters>",
      "restart_after_turn": 2,
      "restart_loader": "loaded a saved opening of 2,200 tokens",
      "turns": [
        {"turn": 0, "mode": "on", "prompt_tokens": 2200,
         "cached_tokens": 0, "new_suffix_tokens": 0,
         "prompt_s": 1.0, "reply_tokens": [11, 12]},
        ...
      ]
    }

``turn`` is the zero-based logical turn.  Every turn has one ``on`` row and
one ``off`` row with the same prompt, suffix and reply.  ``restart_after_turn``
names the last turn before the server restart, so the next turn's cache row is
also checked.  The gate is report-only so it can run on a laptop with no pack.

Usage::

    python -m tools.prefix_gate report.json
    python -m tools.prefix_gate report.json --json > verdict.json

Exit status is 0 only when every check passes, 1 when the gate fails and 2
when the report cannot be read.
"""
import argparse
import json
import math
import re
import statistics
from typing import TypeGuard

MIN_PREFIX_TOKENS = 2048
CHECKPOINT_QUANTUM = 256
MIN_SPEEDUP = 1.10
_SCHEMA = 1
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value: object) -> TypeGuard[int | float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _p50(values):
    return float(statistics.median(values)) if values else None


def _bad(failures, message):
    failures.append(message)


def validate(report, min_speedup=MIN_SPEEDUP):
    """Return ``{"ok": bool, "failures": [...], "summary": {...}}``.

    The function never raises on malformed input: a missing field is a gate
    failure with a readable reason, because this command is also the first
    thing a reviewer runs against a report produced by another machine.
    """
    failures = []
    summary = {"prefix_tokens": None, "warm_turns": 0, "restart_turn": None,
               "speedup": None}
    if not _number(min_speedup) or min_speedup < MIN_SPEEDUP:
        _bad(failures, "min_speedup must be a finite number of at least 1.10")
        min_speedup = MIN_SPEEDUP
    if not isinstance(report, dict):
        _bad(failures, "report must be a JSON object")
        return {"ok": False, "failures": failures, "summary": summary}

    if not _is_int(report.get("schema")) or report["schema"] != _SCHEMA:
        _bad(failures, "schema must be %d" % _SCHEMA)
    model = report.get("model")
    if not isinstance(model, str) or not model.strip():
        _bad(failures, "model must be a non-empty string")

    prefix = report.get("stable_prefix_tokens")
    if not _is_int(prefix) or prefix < MIN_PREFIX_TOKENS:
        _bad(failures, "stable_prefix_tokens must be an integer of at least 2,048")
    else:
        summary["prefix_tokens"] = prefix
        if prefix > 2 ** 31 - 1:
            _bad(failures, "stable_prefix_tokens is implausibly large")

    digest = report.get("stable_prefix_sha256")
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        _bad(failures, "stable_prefix_sha256 must be 64 lowercase hex characters")

    restart = report.get("restart_after_turn")
    if not _is_int(restart) or restart < 0:
        _bad(failures, "restart_after_turn must be a non-negative integer")
        restart = None
    loader = report.get("restart_loader")
    if not isinstance(loader, str) or not loader.strip():
        _bad(failures, "restart_loader must record the post-restart loader line")

    raw_turns = report.get("turns")
    if not isinstance(raw_turns, list) or len(raw_turns) < 2:
        _bad(failures, "turns must contain at least one warm turn in each mode")
        raw_turns = []

    by_mode = {"on": {}, "off": {}}
    for i, row in enumerate(raw_turns):
        if not isinstance(row, dict):
            _bad(failures, "turn %d must be an object" % i)
            continue
        n, mode = row.get("turn"), row.get("mode")
        if not _is_int(n) or n < 0:
            _bad(failures, "turn %d has an invalid number" % i)
            continue
        if not isinstance(mode, str) or mode not in by_mode:
            _bad(failures, "turn %d has an invalid mode" % i)
            continue
        if n in by_mode[mode]:
            _bad(failures, "turn %d has a duplicate %s row" % (n, mode))
            continue
        by_mode[mode][n] = row

    on, off = by_mode["on"], by_mode["off"]
    numbers = sorted(set(on) | set(off))
    if numbers != list(range(len(numbers))):
        _bad(failures, "turn numbers must be contiguous from zero")
    if set(on) != set(off):
        _bad(failures, "every turn must have both an on and an off row")
    if len(numbers) != 4:
        _bad(failures, "the gate needs exactly four turns")
    if restart is not None and restart >= len(numbers) - 1:
        _bad(failures, "restart_after_turn must leave at least one post-restart turn")
    summary["restart_turn"] = restart + 1 if _is_int(restart) else None

    warm_on, warm_off = [], []
    for n in numbers:
        a, b = on.get(n), off.get(n)
        if a is None or b is None:
            continue
        label = "turn %d" % n
        for row, mode in ((a, "on"), (b, "off")):
            p = row.get("prompt_tokens")
            cached = row.get("cached_tokens")
            suffix = row.get("new_suffix_tokens")
            seconds = row.get("prompt_s")
            reply = row.get("reply_tokens")
            if not _is_int(p) or p <= 0:
                _bad(failures, "%s %s prompt_tokens must be a positive integer" % (label, mode))
            if not _is_int(cached) or cached < 0:
                _bad(failures, "%s %s cached_tokens must be a non-negative integer" % (label, mode))
            elif _is_int(p) and cached > p:
                _bad(failures, "%s %s cached_tokens cannot exceed prompt_tokens" % (label, mode))
            if not _is_int(suffix) or suffix < 0:
                _bad(failures, "%s %s new_suffix_tokens must be a non-negative integer" % (label, mode))
            if not _number(seconds) or seconds <= 0:
                _bad(failures, "%s %s prompt_s must be positive" % (label, mode))
            if (not isinstance(reply, list) or not reply
                    or any(not _is_int(t) for t in reply)):
                _bad(failures, "%s %s reply_tokens must be a non-empty integer list" % (label, mode))
            if n == 0 and _is_int(p) and _is_int(prefix) and p < prefix:
                _bad(failures, "%s %s cold prompt %d is shorter than the stable prefix %d"
                     % (label, mode, p, prefix))
            if n == 0 and _is_int(suffix) and suffix != 0:
                _bad(failures, "%s %s cold new suffix must be 0" % (label, mode))
        if (a.get("prompt_tokens") != b.get("prompt_tokens")
                or a.get("new_suffix_tokens") != b.get("new_suffix_tokens")):
            _bad(failures, "%s must use the same prompt and new suffix in both modes" % label)
        if a.get("reply_tokens") != b.get("reply_tokens"):
            _bad(failures, "%s replies must be identical with cache on and off" % label)
        if b.get("cached_tokens") != 0:
            _bad(failures, "%s cache-off cached_tokens must be 0" % label)

        if n == 0:
            if a.get("cached_tokens") != 0:
                _bad(failures, "%s is the fresh turn; cache-on cached_tokens must be 0" % label)
        else:
            warm_on.append(a)
            warm_off.append(b)
            cached = a.get("cached_tokens")
            prompt = a.get("prompt_tokens")
            suffix = a.get("new_suffix_tokens")
            if _is_int(suffix) and suffix <= 0:
                _bad(failures, "%s new suffix must be positive" % label)
            previous_prompt = on.get(n - 1, {}).get("prompt_tokens")
            if (_is_int(previous_prompt) and _is_int(prompt) and _is_int(suffix)
                    and prompt < previous_prompt + suffix):
                _bad(failures, "%s prompt growth %d is below previous prompt %d plus new suffix %d"
                     % (label, prompt, previous_prompt, suffix))
            if _is_int(cached) and _is_int(prefix) and cached < prefix - CHECKPOINT_QUANTUM:
                where = " after restart" if _is_int(restart) and n >= restart + 1 else ""
                _bad(failures, "%s%s cached %d is below the stable prefix minus %d"
                     % (label, where, cached, CHECKPOINT_QUANTUM))
            if (_is_int(cached) and _is_int(prompt) and _is_int(suffix)
                    and prompt - cached > suffix + CHECKPOINT_QUANTUM):
                where = " after restart" if _is_int(restart) and n >= restart + 1 else ""
                _bad(failures, "%s%s re-read %d exceeds the new suffix %d plus %d"
                     % (label, where, prompt - cached, suffix, CHECKPOINT_QUANTUM))

    summary["warm_turns"] = len(warm_on)
    if warm_on:
        on_s = [r.get("prompt_s") for r in warm_on if _number(r.get("prompt_s")) and r["prompt_s"] > 0]
        off_s = [r.get("prompt_s") for r in warm_off if _number(r.get("prompt_s")) and r["prompt_s"] > 0]
        if len(on_s) == len(warm_on) and len(off_s) == len(warm_off):
            on_p50, off_p50 = _p50(on_s), _p50(off_s)
            if on_p50 and off_p50:
                speedup = off_p50 / on_p50
                if not math.isfinite(speedup):
                    _bad(failures, "warm p50 speedup must be finite")
                else:
                    summary["speedup"] = round(speedup, 3)
                    if speedup < min_speedup:
                        _bad(failures, "warm p50 must be at least %.2fx the cache-off read (got %.3fx)"
                             % (min_speedup, speedup))
        else:
            _bad(failures, "every warm turn needs a positive prompt_s for the p50 check")
    else:
        _bad(failures, "the gate needs at least one warm turn")

    return {"ok": not failures, "failures": failures, "summary": summary}


def _text(result):
    if result["ok"]:
        s = result["summary"]
        return ("PASS stable-prefix gate: %d-token prefix, %d warm turn(s), restart before turn %s, "
                "warm p50 %.3fx" % (s["prefix_tokens"], s["warm_turns"],
                                    s["restart_turn"], s["speedup"]))
    return "FAIL stable-prefix gate:\n" + "\n".join("- " + f for f in result["failures"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate a stable-prefix agent-cache gate report.")
    parser.add_argument("report", help="JSON report path")
    parser.add_argument("--json", action="store_true", help="print the verdict as JSON")
    parser.add_argument("--min-speedup", type=float, default=MIN_SPEEDUP,
                        help="minimum warm p50 speedup over cache-off (default: 1.10)")
    args = parser.parse_args(argv)
    try:
        with open(args.report, encoding="utf-8") as handle:
            report = json.load(handle)
    except (OSError, ValueError) as exc:
        result = {"ok": False, "failures": ["could not read report: %s" % exc], "summary": {}}
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 2
    result = validate(report, min_speedup=args.min_speedup)
    print(json.dumps(result, sort_keys=True, allow_nan=False) if args.json else _text(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
