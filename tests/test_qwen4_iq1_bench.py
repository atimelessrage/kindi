# SPDX-License-Identifier: AGPL-3.0-only
"""The 2k IQ1_S benchmark summary is derived from its tracked logs.

The page under ``docs/benchmarks/2026-12-09-i7-8086k-arc-a770-qwen4-iq1-vulkan/`` quotes four
numbers per K/V cache (generation and prefill, each with a spread) and one served rate.  They
used to live in a hand-written ``results-2k.json``; two of them drifted from the tracked
``llama-bench`` logs.  These tests require one parser to re-derive the whole summary, and
require the page's table cells to equal the parser's output with their spreads.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import qwen4_iq1_bench as bench  # noqa: E402

PAGE = os.path.join(ROOT, "docs", "benchmarks",
                    "2026-12-09-i7-8086k-arc-a770-qwen4-iq1-vulkan")
CACHES = ("f16", "q8_0", "q4_0")


def _row(test, rate):
    return ("| qwen4exp 35B.A3B IQ1_S - 1.5625 bpw |  19.80 GiB |  Vulkan |  99 |       1 |"
            "         75 |       mmap | on |  %8s | %20s |" % (test, rate))


def _log(rows):
    header = ("| model | size | backend | ngl | threads | poll | lm | lazy_mode | test | t/s |\n"
              "| --- | ---: | --- | --: | ---: | ---: | --- | --- | --- | ---: |\n")
    return header + "\n".join(_row(test, rate) for test, rate in rows) + "\n"


def _copy_page(tmp_path):
    dest = str(tmp_path / "page")
    shutil.copytree(PAGE, dest)
    return dest


# ---- requirement: the tracked summary comes from the tracked logs ----------------
def test_the_tracked_summary_is_rederived_from_the_four_evidence_files():
    got = bench.summarize_files(PAGE)
    with open(os.path.join(PAGE, "results-2k.json"), encoding="utf-8") as handle:
        want = json.load(handle)
    assert got["bench"] == want["bench"]
    assert got["served"] == want["served"]


def test_the_page_table_quotes_the_derived_rates_and_their_spreads():
    cells = bench.page_cells(os.path.join(PAGE, "README.md"))
    rows = {cache: bench.parse_bench(_read(os.path.join(PAGE, bench.CACHE_LOGS[cache])))
            for cache in CACHES}
    for cache in CACHES:
        for test in ("tg128", "pp2048"):
            value, spread = rows[cache][test]
            assert cells[(cache, test)] == bench.format_cell(value, spread), (cache, test)


def test_write_reproduces_the_tracked_file_byte_for_byte(tmp_path):
    dest = _copy_page(tmp_path)
    path = os.path.join(dest, "results-2k.json")
    with open(path, "rb") as handle:
        before = handle.read()
    expected = before.replace(b"\r\n", b"\n")  # Windows checkouts may turn tracked LF into CRLF
    os.remove(path)
    assert bench.main(["--root", dest, "--write"]) == 0
    with open(path, "rb") as handle:
        after = handle.read()
    assert b"\r\n" not in after
    assert after == expected


# ---- a drift must fail the check ------------------------------------------------
def test_a_changed_log_is_reported_as_drift(tmp_path):
    dest = _copy_page(tmp_path)
    path = os.path.join(dest, "bench-2k-q8_0.txt")
    text = _read(path).replace("51.16 ± 0.15", "40.00 ± 0.15")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    problems = bench.check_tree(dest)
    assert problems and "tg128_q8_0_tok_s" in " ".join(problems)
    assert bench.main(["--root", dest, "--check"]) == 1


def test_a_missing_result_file_is_drift_not_a_crash(tmp_path):
    dest = _copy_page(tmp_path)
    os.remove(os.path.join(dest, "results-2k.json"))
    problems = bench.check_tree(dest)
    assert problems and "results-2k.json" in " ".join(problems)


def test_a_changed_page_cell_is_drift(tmp_path):
    """The README table is the claim a reader sees; the command must fail when a cell it quotes
    disagrees with the logs, including a dropped spread."""
    for i, wrong in enumerate(("99.99 \u00b1 0.15", "51.16")):
        dest = str(tmp_path / ("page%d" % i))
        shutil.copytree(PAGE, dest)
        path = os.path.join(dest, "README.md")
        text = _read(path).replace("51.16 \u00b1 0.15", wrong)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        problems = bench.check_tree(dest)
        assert problems and "README.md" in " ".join(problems), wrong
        assert bench.main(["--root", dest, "--check"]) == 1


def test_changed_metadata_is_drift(tmp_path):
    """``context`` and ``measured`` define the claim; a summary that changes them while the numbers
    stay must fail, because the page would then describe a different run."""
    dest = _copy_page(tmp_path)
    path = os.path.join(dest, "results-2k.json")
    document = json.loads(_read(path))
    document["context"] = 4096
    document["measured"] = "1999-01-01"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(document, handle, indent=2)
        handle.write("\n")
    problems = bench.check_tree(dest)
    joined = " ".join(problems)
    assert "context" in joined and "measured" in joined
    assert bench.main(["--root", dest, "--check"]) == 1


def test_an_unexpected_summary_key_is_drift(tmp_path):
    dest = _copy_page(tmp_path)
    path = os.path.join(dest, "results-2k.json")
    document = json.loads(_read(path))
    document["bench"]["tg128_f16_tok_s_note"] = 1
    document["served"]["note"] = "hand edit"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(document, handle, indent=2)
        handle.write("\n")
    problems = bench.check_tree(dest)
    joined = " ".join(problems)
    assert "tg128_f16_tok_s_note" in joined and "served.note" in joined


def test_a_corrupt_summary_value_is_drift_not_a_crash(tmp_path):
    """A hand edit can leave valid JSON with a string where a rate belongs; the check must name it
    and return 1, not raise out of ``float``."""
    dest = _copy_page(tmp_path)
    path = os.path.join(dest, "results-2k.json")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"bench": {"tg128_q8_0_tok_s": "51.16-ish"}, "served": {}}, handle)
    problems = bench.check_tree(dest)
    assert problems and "tg128_q8_0_tok_s" in " ".join(problems)
    assert bench.main(["--root", dest, "--check"]) == 1


# ---- parser refusals -----------------------------------------------------------
def test_a_log_without_tg128_is_an_error():
    table = bench.parse_bench(_log([("pp2048", "197.38 ± 2.46")]))
    with pytest.raises(ValueError, match="tg128"):
        bench.summarize_tables({"f16": table, "q8_0": table, "q4_0": table},
                               {"prompt_n": 1, "predicted_n": 1, "predicted_per_second": 1.0})


def test_a_duplicate_row_is_refused():
    with pytest.raises(ValueError, match="duplicate"):
        bench.parse_bench(_log([("tg128", "51.16 ± 0.15"), ("tg128", "51.16 ± 0.15")]))


def test_a_malformed_rate_is_refused():
    for cell in ("51.16", "abc ± 1", "51.16 ± ", "nan ± 1", "-1 ± 1", "51.16 ± -1"):
        with pytest.raises(ValueError):
            bench.parse_rate(cell)


def test_a_served_response_without_timings_is_refused():
    with pytest.raises(ValueError, match="timings"):
        bench.parse_served({"choices": []})
    with pytest.raises(ValueError, match="predicted_per_second"):
        bench.parse_served({"timings": {"prompt_n": 5, "predicted_n": 2}})


@given(st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
       st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False))
@settings(max_examples=50, deadline=None)
def test_a_formatted_cell_round_trips_through_the_parser(value, spread):
    text = bench.format_cell(value, spread)
    assert bench.parse_rate(text) == (round(value, 2), round(spread, 2))


def test_the_cli_check_passes_on_the_tracked_repository():
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "qwen4_iq1_bench.py"),
                          "--check"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stdout + out.stderr


def _read(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()
