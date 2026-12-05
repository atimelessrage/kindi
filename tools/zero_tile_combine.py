"""Combine the per-pack zero-tile audit reports into one evidence summary.

Each input is the ``--json`` report written by ``tools.zero_tile_audit`` for one
pack.  The combined file keeps the per-pack summaries (not the per-tensor rows,
which stay in the reports and in ``per-tensor.csv``), sums the tensor row count,
and records ``no-go`` unless a report names a candidate at its threshold.

Usage::

    python -m tools.zero_tile_combine \
        docs/benchmarks/2026-12-05-i7-8086k-cpu-zero-tile-audit/reports/bonsai-2b.json \
        docs/benchmarks/2026-12-05-i7-8086k-cpu-zero-tile-audit/reports/bonsai-4b.json \
        docs/benchmarks/2026-12-05-i7-8086k-cpu-zero-tile-audit/reports/bonsai-9b.json \
        docs/benchmarks/2026-12-05-i7-8086k-cpu-zero-tile-audit/reports/bonsai-2.5-27b.json \
        --measured 2026-12-05 --host "i7-8086K, Windows, CPU only" \
        --json docs/benchmarks/2026-12-05-i7-8086k-cpu-zero-tile-audit/results.json

Pack order follows the argument order, so pass the reports in the order the
combined file should list them. A shell glob sorts lexically and will not put
2.5 27B last.

Exit status is 0 when the reports combine and 2 when an input cannot be read or
does not describe a zero-tile audit.
"""
import argparse
import json
import os
import sys

SCHEMA = 1
PER_TENSOR_CSV = "per-tensor.csv"
COUNTED = "stored ternary trits (trit 1); dpm scale values are counted separately"
GATE = "trit tiles; zero scales are reported separately"
PACK_FIELDS = ("pack", "model", "source_sha256", "tensors", "weights", "zero_trits",
               "zero_fraction", "zero_scales", "scale_groups", "zero_scale_fraction", "tiles")
TILE_FIELDS = ("tile_rows", "tile_cols", "tiles", "all_zero", "all_zero_fraction",
               "coverage", "covered_weights", "aligned_tensors", "unaligned_tensors",
               "candidates")


class CombineError(ValueError):
    """The inputs cannot be combined into a zero-tile evidence summary."""


def _read(path):
    try:
        with open(path, encoding="utf-8") as handle:
            report = json.load(handle)
    except OSError as exc:
        raise CombineError("could not read %s: %s" % (path, exc)) from None
    except ValueError as exc:
        raise CombineError("%s is not valid JSON: %s" % (path, exc)) from None
    if not isinstance(report, dict):
        raise CombineError("%s must contain a JSON object" % path)
    return report


def _check_report(report, path):
    if report.get("schema") != SCHEMA:
        raise CombineError("%s has schema %r, expected %d"
                           % (path, report.get("schema"), SCHEMA))
    for key in ("pack", "model", "source_sha256"):
        if not isinstance(report.get(key), str) or not report[key]:
            raise CombineError("%s has no %s" % (path, key))
    tiles = report.get("tiles")
    if not isinstance(tiles, dict) or not tiles:
        raise CombineError("%s has no tile summaries" % path)
    for shape, tile in tiles.items():
        if not isinstance(tile, dict) or not isinstance(tile.get("candidates"), list):
            raise CombineError("%s has an invalid %s tile summary" % (path, shape))
    return report


def combine(reports, measured, host):
    """Build the combined evidence dict from per-pack report paths."""
    for name, value in (("measured", measured), ("host", host)):
        if not isinstance(value, str) or not value:
            raise CombineError("%s must be a non-empty string" % name)
    reports = list(reports)
    if not reports:
        raise CombineError("at least one per-pack report is required")
    packs = []
    seen = set()
    threshold = None
    rows = 0
    candidate = False
    for path in reports:
        report = _check_report(_read(path), path)
        pack = report["pack"]
        if pack in seen:
            raise CombineError("pack %r appears more than once" % pack)
        seen.add(pack)
        if threshold is None:
            threshold = float(report["threshold"])
        elif float(report["threshold"]) != threshold:
            raise CombineError("pack %r uses threshold %s, not %s"
                               % (pack, report["threshold"], threshold))
        rows += report["tensors"]
        candidate = candidate or any(tile["candidates"] for tile in report["tiles"].values())
        summary = {key: report[key] for key in PACK_FIELDS if key != "tiles"}
        summary["tiles"] = {shape: {key: tile[key] for key in TILE_FIELDS}
                            for shape, tile in report["tiles"].items()}
        packs.append(summary)
    return {
        "schema": SCHEMA,
        "measured": measured,
        "host": host,
        "threshold": threshold,
        "decision": "candidate" if candidate else "no-go",
        "counted": COUNTED,
        "gate": GATE,
        "per_tensor_csv": PER_TENSOR_CSV,
        "per_tensor_rows": rows,
        "packs": packs,
    }


def _write_json(path, report):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Combine per-pack zero-tile audit reports into one summary.")
    parser.add_argument("reports", nargs="+",
                        help="per-pack JSON reports; output keeps this order")
    parser.add_argument("--measured", required=True, help="measurement date (YYYY-MM-DD)")
    parser.add_argument("--host", required=True, help="host description recorded in the summary")
    parser.add_argument("--json", metavar="PATH",
                        help="write the combined report here instead of stdout")
    args = parser.parse_args(argv)
    if args.json:
        target = os.path.normcase(os.path.abspath(args.json))
        if any(os.path.normcase(os.path.abspath(path)) == target for path in args.reports):
            print("zero-tile combine: --json must not overwrite an input report",
                  file=sys.stderr)
            return 2
    try:
        report = combine(args.reports, args.measured, args.host)
        if args.json:
            _write_json(args.json, report)
        else:
            json.dump(report, sys.stdout, indent=2, allow_nan=False)
            sys.stdout.write("\n")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print("zero-tile combine: %s" % exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
