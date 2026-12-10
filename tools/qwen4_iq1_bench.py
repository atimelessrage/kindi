#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Derive the 2k-context IQ1_S benchmark summary from its tracked evidence.

The 2026-12-09 IQ1_S page quotes a 64-token benchmark and served rates.  The 2026-12-10 rows
add a 2,048-token prompt (``llama-bench -p 2048 -n 128``) for three K/V cache types and one
served 1,895-token request.  Those numbers first lived in a hand-written ``results-2k.json``
and two prefill cells drifted from the logs; this tool parses the tracked logs so the summary and
the page table come from one place.  The claim numbers themselves are gated by
``tools/check_claims.py``.

    python tools/qwen4_iq1_bench.py --check      # nonzero on a drift
    python tools/qwen4_iq1_bench.py --write      # rewrite results-2k.json

The parser is strict on purpose: a row without a spread, a duplicate test row, a non-finite
rate or a served response without ``timings`` is an error, not a silent skip.
"""
import argparse
import json
import math
import os
import sys

CACHE_LOGS = {
    "f16": "bench-2k-f16.txt",
    "q8_0": "bench-2k-q8_0.txt",
    "q4_0": "bench-2k-q4_0.txt",
}
# llama-bench test name -> results-2k.json key
TESTS = (("tg128", "tg128_%s_tok_s"), ("pp2048", "pp2048_%s_tok_s"))
SUMMARY = "results-2k.json"
SERVED = "served-2k.json"
README = "README.md"
COMMAND = ("llama-bench -m <IQ1_S shard 1> -dev Vulkan0 -ngl 99 -ncmoe 0 "
           "-ot per_layer_token_embd=CPU -lm mmap -lzm on -fa on -p 2048 -n 128 -r 3 "
           "-t 1 --poll 75")
PAGE = os.path.join("docs", "benchmarks", "2026-12-09-i7-8086k-arc-a770-qwen4-iq1-vulkan")


class LogError(ValueError):
    """A benchmark log or served response cannot be read as evidence."""


def format_cell(value, spread):
    """The page's cell form: two decimals, a spread, no unit."""
    return "%.2f \u00b1 %.2f" % (float(value), float(spread))


def parse_rate(cell):
    """``"51.16 ± 0.15"`` -> ``(51.16, 0.15)``; anything else is an error."""
    parts = str(cell).split("\u00b1")
    if len(parts) != 2:
        raise LogError("a rate needs one spread: %r" % cell)
    try:
        value, spread = float(parts[0].strip()), float(parts[1].strip())
    except ValueError:
        raise LogError("a rate is two numbers: %r" % cell) from None
    if not math.isfinite(value) or not math.isfinite(spread) or value < 0 or spread < 0:
        raise LogError("a rate and its spread must be finite and non-negative: %r" % cell)
    return value, spread


def parse_bench(text):
    """A llama-bench markdown table -> ``{test: (tok_s, spread)}``.

    The table's second-to-last cell is the test name and the last is the rate.  Lines without a
    spread (the header, the separator, the device banner) are skipped; a row whose test name
    appears twice is refused, because one of the two values would be lost.
    """
    rows = {}
    for line in str(text).splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 2 or "\u00b1" not in cells[-1]:
            continue
        test = cells[-2]
        if not test:
            raise LogError("a benchmark row has no test name: %r" % line)
        if test in rows:
            raise LogError("duplicate benchmark row %r" % test)
        rows[test] = parse_rate(cells[-1])
    if not rows:
        raise LogError("no benchmark rows with a spread")
    return rows


def parse_served(payload):
    """The served request's ``timings`` as the summary's ``served`` block."""
    timings = payload.get("timings") if isinstance(payload, dict) else None
    if not isinstance(timings, dict):
        raise LogError("a served response needs a timings object")
    out = {}
    for key in ("prompt_n", "predicted_n"):
        value = timings.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise LogError("served timings.%s must be a positive integer, got %r" % (key, value))
        out[key] = value
    rate = timings.get("predicted_per_second")
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        raise LogError("served timings.predicted_per_second must be finite and positive, got %r"
                       % (rate,))
    out["predicted_per_second"] = round(float(rate), 2)
    return out


def summarize_tables(tables, served):
    """The three parsed logs and the served block -> the summary body."""
    body = {"bench": {}, "served": served}
    # Test-major order matches the tracked file: the three generation rows, then the three
    # prefill rows.  The file is written with --write and compared byte for byte by a test.
    for test, key in TESTS:
        for cache in CACHE_LOGS:
            if cache not in tables:
                raise LogError("no parsed table for the %s K/V cache" % cache)
            if test not in tables[cache]:
                raise LogError("%s log has no %s row" % (cache, test))
            body["bench"][key % cache] = tables[cache][test][0]
    return body


def read_evidence(root):
    """The three parsed logs and the served block: everything the summary derives from."""
    tables = {cache: parse_bench(_read(os.path.join(root, name)))
              for cache, name in CACHE_LOGS.items()}
    with open(os.path.join(root, SERVED), encoding="utf-8") as handle:
        served = parse_served(json.load(handle))
    return tables, served


def summarize_files(root):
    """Read the four tracked evidence files under ``root`` and derive the summary body."""
    return summarize_tables(*read_evidence(root))


def check_tree(root, evidence=None):
    """Every disagreement between the logs, the summary and the page table, as text.

    The whole tracked document is compared, metadata and key set included, and every page cell
    with its spread; a missing or unreadable summary is drift too: the page would then quote
    numbers no tracked file backs.
    """
    try:
        if evidence is None:
            evidence = read_evidence(root)
        expected = json.loads(build_document(summarize_tables(*evidence)))
    except (OSError, ValueError) as exc:
        return ["%s: %s" % (SUMMARY, exc)]
    try:
        have = json.loads(_read(os.path.join(root, SUMMARY)))
    except (OSError, ValueError) as exc:
        return ["%s: %s" % (SUMMARY, exc)]
    problems = ["%s: %s" % (SUMMARY, problem) for problem in _diff(expected, have)]
    problems += _page_problems(root, evidence[0])
    return problems


def _diff(expected, have, prefix=""):
    """Differences between the derived document and the tracked one, key by key.

    A non-number where a rate belongs is a difference, not a crash, and an extra key is a
    difference too: nothing in the summary may come from outside the logs.
    """
    where = prefix or SUMMARY
    if isinstance(expected, dict):
        if not isinstance(have, dict):
            return ["%s is not an object" % where]
        problems = []
        for key, value in expected.items():
            child = "%s.%s" % (prefix, key) if prefix else key
            problems += _diff(value, have.get(key, _MISSING), child)
        for key in have:
            if key not in expected:
                problems.append("%s.%s is not derived from the logs" % (where, key))
        return problems
    if have is _MISSING:
        return ["%s is missing" % where]
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if isinstance(have, bool) or not isinstance(have, (int, float)):
            return ["%s is %r, the logs say %r" % (where, have, expected)]
        if round(float(have), 2) != round(float(expected), 2):
            return ["%s is %r, the logs say %r" % (where, have, expected)]
        return []
    if have != expected:
        return ["%s is %r, the logs say %r" % (where, have, expected)]
    return []


def _page_problems(root, tables):
    """Every page cell that differs from the parsed rate or spread, or is missing."""
    try:
        cells = page_cells(os.path.join(root, README))
    except (OSError, ValueError) as exc:
        return ["%s: %s" % (README, exc)]
    problems = []
    for cache in CACHE_LOGS:
        for test in ("tg128", "pp2048"):
            if test not in tables.get(cache, {}):
                continue                        # summarize_tables names the missing row
            want = format_cell(*tables[cache][test])
            got = cells.get((cache, test))
            if got is None:
                problems.append("%s: no %s %s cell" % (README, cache, test))
            elif got != want:
                problems.append('%s: the %s %s cell is "%s", the logs say "%s"'
                                % (README, cache, test, got, want))
    return problems


def page_cells(path):
    """The 2k table's rate cells: ``{(cache, test): "51.16 ± 0.15"}``.

    The table has one row per K/V cache; the generation cell is the second and the prefill cell
    the third.  A cell keeps its spread so a page that drops a spread or rounds differently
    fails the comparison.
    """
    cells = {}
    for line in _read(path).splitlines():
        line = line.strip()
        if not line.startswith("|") or "\u00b1" not in line or "tok/s" not in line:
            continue
        parts = [part.strip() for part in line.strip("|").split("|")]
        if len(parts) < 3:
            continue
        first = parts[0].lower()
        if "f16" in first:
            cache = "f16"
        elif "q8_0" in first:
            cache = "q8_0"
        elif "q4_0" in first:
            cache = "q4_0"
        else:
            continue
        for test, index in (("tg128", 1), ("pp2048", 2)):
            cells[(cache, test)] = parts[index].replace(" tok/s", "").replace("*", "").strip()
    return cells


_MISSING = object()


def build_document(body):
    """The tracked summary file's content: the fixed metadata plus the derived body."""
    document = {"measured": "2026-12-10", "context": 2048, "tokens": 128,
                "command": COMMAND, "bench": body["bench"], "served": body["served"]}
    return json.dumps(document, indent=2) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), PAGE),
        help="the benchmark directory that holds the four evidence files")
    parser.add_argument("--check", action="store_true", help="fail on a drift (default)")
    parser.add_argument("--write", action="store_true", help="rewrite results-2k.json")
    args = parser.parse_args(argv)
    if args.check and args.write:
        parser.error("choose --check or --write")
    try:
        evidence = read_evidence(args.root)
        body = summarize_tables(*evidence)
    except (OSError, ValueError) as exc:
        print("%s: %s" % (SUMMARY, exc), file=sys.stderr)
        return 1
    if args.write:
        with open(os.path.join(args.root, SUMMARY), "w", encoding="utf-8", newline="\n") as handle:
            handle.write(build_document(body))
        print("wrote %s" % os.path.join(args.root, SUMMARY))
        return 0
    problems = check_tree(args.root, evidence)
    for problem in problems:
        print("DRIFT %s" % problem)
    if problems:
        return 1
    print("OK: the 2k IQ1_S summary re-derives from %d logs and %s"
          % (len(CACHE_LOGS), SERVED))
    return 0


def _read(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


if __name__ == "__main__":
    sys.exit(main())
