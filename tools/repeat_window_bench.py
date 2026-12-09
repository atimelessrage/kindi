#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# ruff: noqa: I001 - the repo root must be on sys.path before the kindi imports.
"""Focused benchmark for the QW-4 repeat-penalty window.

The server used to rebuild the repeat window from ``prompt + reply`` on every
decoded token::

    recent = set((prompt + gen)[-rlast:] if rlast > 0 else prompt + gen)

With a long prompt that is O(prompt + reply) work per token even when the window
is fixed-size.  ``kindi.server._RepeatWindow`` keeps a deque, a Counter and the
token set, and each call processes only the tokens appended since the last call.

This tool times the old expression and the shipped window on the same prompt and
reply (batched, medians of repeats), then times the real ``Sampler`` call over a
synthetic full-vocabulary row with a fixed penalty set.  The sampler is measured
on its own; the combined figure is arithmetic on those two measurements and is
labelled an estimate.  No model is loaded, no server runs, and no tok/s claim is
made: the window is one small stage inside a decode step.
"""
import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kindi.sampling import Sampler                      # noqa: E402
from kindi.server import _RepeatWindow                  # noqa: E402

SCHEMA = 1
SEED = 1234
RP = 1.5
TEMPERATURE = 0.7
TOP_P = 0.9
TOP_K = 20


def _random_state(seed):
    """numpy's runtime has RandomState; pylint's numpy model does not expose it."""
    return np.random.RandomState(seed)  # pylint: disable=no-member


class FakeEngine(object):
    """The CPU sampler contract: one full logits row and no device buffers."""

    def __init__(self, vocab, seed=SEED):
        rs = _random_state(seed)
        self.ylog = (rs.randn(vocab) * 2.0).astype(np.float32)
        self.ylog_n = int(vocab)
        self.ylog_map = None


def old_window(prompt, gen, rlast):
    """The pre-QW-4 expression, verbatim in behaviour."""
    return set((prompt + gen)[-rlast:] if rlast > 0 else prompt + gen)


def build_gen(reply_len, seed=SEED):
    rs = _random_state(seed)
    return [int(value) for value in rs.randint(0, 4096, size=reply_len)]


def check_equivalent(prompt, gen, rlast):
    """The two arms must produce the same set at every step."""
    window = _RepeatWindow(prompt, rlast, RP)
    seen = []
    for index in range(len(gen)):
        seen.append(gen[index])
        got = window.update(seen)[1]
        want = old_window(prompt, seen, rlast)
        if got != want:
            raise SystemExit("the window differs from the old slice at step %d" % index)
    return True


def time_window(prompt, gen, rlast, arm, repeats, inner):
    """Median seconds for ``inner`` complete replies in one timing block."""
    runs = []
    for _ in range(repeats):
        seen = []
        window = None
        started = time.perf_counter()
        for _ in range(inner):
            del seen[:]
            if arm == "new":
                window = _RepeatWindow(prompt, rlast, RP)
            for token in gen:
                seen.append(token)
                if arm == "old":
                    old_window(prompt, seen, rlast)
                else:
                    if window is None:
                        raise AssertionError("the new arm has no window")
                    window.update(seen)
        runs.append(time.perf_counter() - started)
    return statistics.median(runs)


def time_sampler(sampler, codes, reply_len, repeats):
    """Median seconds for ``reply_len`` real sampler calls with a fixed set."""
    runs = []
    for _ in range(repeats):
        rng = _random_state(SEED)
        started = time.perf_counter()
        for _ in range(reply_len):
            sampler(0, TEMPERATURE, TOP_P, TOP_K, rng, 0.0, (RP, codes))
        runs.append(time.perf_counter() - started)
    return statistics.median(runs)


def bench_case(prompt_len, reply_len, rlast, repeats, inner, vocab, with_sampler):
    rs = _random_state(prompt_len + reply_len + (0 if rlast > 0 else 1))
    prompt = [int(value) for value in rs.randint(0, 4096, size=prompt_len)]
    gen = build_gen(reply_len)
    check_equivalent(prompt, gen, rlast)
    row = {
        "prompt_len": prompt_len,
        "reply_len": reply_len,
        "rlast": rlast,
        "repeats": repeats,
        "window_ms_per_token": {},
    }
    for arm in ("old", "new"):
        seconds = time_window(prompt, gen, rlast, arm, repeats, inner)
        row["window_ms_per_token"][arm] = round(
            seconds * 1000.0 / (reply_len * inner), 6)
    row["window_speedup"] = round(
        row["window_ms_per_token"]["old"] / max(row["window_ms_per_token"]["new"], 1e-9), 3)
    if with_sampler:
        sampler = Sampler(FakeEngine(vocab))
        codes = old_window(prompt, gen, rlast)
        seconds = time_sampler(sampler, codes, reply_len, repeats)
        row["sampler_ms_per_token"] = round(seconds * 1000.0 / reply_len, 6)
        row["estimated_end_to_end_ms_per_token"] = {
            arm: round(row["sampler_ms_per_token"] + row["window_ms_per_token"][arm], 6)
            for arm in ("old", "new")}
        row["estimated_end_to_end_change_percent"] = round(
            (row["estimated_end_to_end_ms_per_token"]["old"]
             / row["estimated_end_to_end_ms_per_token"]["new"] - 1.0) * 100.0, 3)
    return row


def build_parser():
    parser = argparse.ArgumentParser(description="Focused QW-4 repeat-window benchmark.")
    parser.add_argument("--prompt-len", type=int, action="append", default=None)
    parser.add_argument("--rlast", type=int, action="append", default=None)
    parser.add_argument("--reply-len", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--inner", type=int, default=20,
                        help="complete replies per window timing block")
    parser.add_argument("--vocab", type=int, default=248320)
    parser.add_argument("--no-sampler", action="store_true", help="window stage only")
    parser.add_argument("--json-out", default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    prompt_lens = args.prompt_len or [2048, 8192]
    rlasts = args.rlast or [64, -1]
    if args.reply_len < 1 or args.repeats < 1 or args.inner < 1 or args.vocab < 2:
        raise SystemExit("reply length, repeats, inner and vocabulary must be positive")
    cases = []
    for prompt_len in prompt_lens:
        for rlast in rlasts:
            if prompt_len < 1 or rlast == 0 or rlast < -1:
                raise SystemExit("prompt length must be positive and rlast 64/-1 style")
            cases.append(bench_case(prompt_len, args.reply_len, rlast, args.repeats,
                                    args.inner, args.vocab, not args.no_sampler))
    report = {
        "schema": SCHEMA,
        "measured": time.strftime("%Y-%m-%d"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "method": ("wall seconds, median of repeats; window batched over replies; "
                   "sampler measured separately; combined values are estimates"),
        "vocab": args.vocab,
        "inner": args.inner,
        "repeat_penalty": RP,
        "sampling": {"temperature": TEMPERATURE, "top_p": TOP_P, "top_k": TOP_K},
        "cases": cases,
    }
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("%8s %6s %11s %11s %9s %11s" % (
        "prompt", "rlast", "old ms/tok", "new ms/tok", "window x", "sampler ms"))
    for row in cases:
        sampler = row.get("sampler_ms_per_token")
        print("%8d %6d %11.4f %11.4f %8.2fx %11.4f" % (
            row["prompt_len"], row["rlast"], row["window_ms_per_token"]["old"],
            row["window_ms_per_token"]["new"], row["window_speedup"],
            sampler if sampler is not None else float("nan")))
        if sampler is not None:
            print("%8s %6s   estimated end to end: %.4f -> %.4f ms (%+.2f%%)" % (
                "", "", row["estimated_end_to_end_ms_per_token"]["old"],
                row["estimated_end_to_end_ms_per_token"]["new"],
                row["estimated_end_to_end_change_percent"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
