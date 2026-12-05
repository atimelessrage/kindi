"""Measure zero trits and all-zero tiles in a converted Kindi ternary pack.

Roadmap ternary speed proposal #5 is a measurement gate, not a kernel proposal:
a structured skip is worth prototyping only when an aligned tensor has at least
15% all-zero tiles.  This tool reads the pack's own ``bcodes.bin``,
``bcodes_index.json`` and ``dpm.bin``, decodes the four balanced trits in every
byte, and reports the zero-trit fraction plus 8x8, 16x16 and 1x128 full-tile
counts.

A trit value of 1 is the exact zero weight when its scale is nonzero
(weight = (trit - 1) * scale).  Tiles are counted only when their row and column
extents fit exactly; a partial edge tile is reported as unaligned, not
extrapolated.  The 1x128 shape is one scale group.  Scale values are not folded
into the trit tile test: a zero scale also makes its group zero, so zero scale
groups are counted separately for evidence.  The 15% gate remains the trit-tile
gate; the zero-scale count is reported alongside it, not silently merged.

Usage::

    python -m tools.zero_tile_audit PACK
    python -m tools.zero_tile_audit PACK --json report.json
    python -m tools.zero_tile_audit PACK --json report.json --csv tensors.csv
    python -m tools.zero_tile_audit PACK --tiles 8x8,16x16,1x128 --threshold 0.15

Exit status is 0 for a measured pack and 2 when the pack or arguments cannot be
read.  This is a report tool: it does not modify the pack or run a model.
"""
import argparse
import csv
import json
import math
import os
import re
import sys
from typing import TypeGuard

import numpy as np

SCHEMA = 1
TILE_SHAPES = ((8, 8), (16, 16), (1, 128))
SLOT_QUANTUM = 32                 # batching unit; a real 1x128 phase is 32 slots
DEFAULT_THRESHOLD = 0.15
ALL_ZERO_BYTE = 40                # 1 + 3*1 + 9*1 + 27*1: four zero trits
ZERO_PER_BYTE = tuple(
    sum(1 for shift in (0, 1, 2, 3) if (value // (3 ** shift)) % 3 == 1)
    for value in range(81)
)
ZERO_BYTE_WEIGHTS = np.asarray(ZERO_PER_BYTE, dtype=np.int64)


class PackError(ValueError):
    """The pack cannot be measured as a ternary pack."""


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _fraction(part, whole):
    return None if not whole else round(float(part) / float(whole), 12)


def _shape_key(rows, cols):
    return "%dx%d" % (rows, cols)


def _read_json(path, what):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as exc:
        raise PackError("could not read %s: %s" % (what, exc)) from None
    except ValueError as exc:
        raise PackError("%s is not valid JSON: %s" % (what, exc)) from None


def _validate_tile_shapes(tile_shapes):
    """Normalize the tile geometry shared by the pack and single-tensor scans."""
    shapes = []
    try:
        for rows, cols in tile_shapes:
            if not _is_int(rows) or not _is_int(cols) or rows <= 0 or cols <= 0 or cols % 4:
                raise ValueError("tile shapes need positive integer rows and byte-aligned columns")
            if (rows, cols) in shapes:
                raise ValueError("tile shape %dx%d is repeated" % (rows, cols))
            shapes.append((rows, cols))
    except (TypeError, ValueError) as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError("tile shapes must be (rows, columns) pairs") from None
    if not shapes:
        raise ValueError("at least one tile shape is required")
    return tuple(shapes)


def load_specs(pack):
    """Read the pack manifest and tensor index, and validate every byte region."""
    root = os.fspath(pack)
    if not os.path.isdir(root):
        raise PackError("%s is not a pack directory" % root)
    index_path = os.path.join(root, "bcodes_index.json")
    manifest_path = os.path.join(root, "kindi_pack.json")
    index = _read_json(index_path, "bcodes_index.json")
    manifest = _read_json(manifest_path, "kindi_pack.json")
    if not isinstance(manifest, dict):
        raise PackError("kindi_pack.json must contain a JSON object")
    tensors = index.get("tensors") if isinstance(index, dict) else None
    if not isinstance(tensors, dict) or not tensors:
        raise PackError("the pack has no ternary tensors in bcodes_index.json")

    bc_path = os.path.join(root, "bcodes.bin")
    dpm_path = os.path.join(root, "dpm.bin")
    try:
        size = os.path.getsize(bc_path)
    except OSError as exc:
        raise PackError("could not read bcodes.bin: %s" % exc) from None
    try:
        dpm_size = os.path.getsize(dpm_path)
    except OSError as exc:
        raise PackError("could not read dpm.bin: %s" % exc) from None

    specs = []
    for name, record in tensors.items():
        if not isinstance(name, str) or not name:
            raise PackError("bcodes_index.json has an empty tensor name")
        if not isinstance(record, dict):
            raise PackError("tensor %s has no record" % name)
        rows, cols, offset = record.get("rows"), record.get("ne0"), record.get("bc_off")
        dpm = record.get("dpm_off")
        if not _is_int(rows) or not _is_int(cols) or rows <= 0 or cols <= 0:
            raise PackError("tensor %s has invalid rows/ne0" % name)
        if cols % 4:
            raise PackError("tensor %s has %d columns, not a multiple of 4" % (name, cols))
        if cols % 128:
            raise PackError("tensor %s has %d columns, not a multiple of 128 "
                            "(whole scale phases)" % (name, cols))
        if not _is_int(offset) or offset < 0:
            raise PackError("tensor %s has invalid bc_off" % name)
        needed = (cols // 4) * rows
        if offset + needed > size:
            raise PackError("tensor %s is truncated: bytes [%d, %d) exceed bcodes.bin (%d)"
                            % (name, offset, offset + needed, size))
        if not _is_int(dpm) or dpm < 0 or dpm % 2:
            raise PackError("tensor %s has invalid dpm_off" % name)
        phases = cols // 128
        dpm_needed = phases * rows * 2
        if dpm + dpm_needed > dpm_size:
            raise PackError("tensor %s is truncated: bytes [%d, %d) exceed dpm.bin (%d)"
                            % (name, dpm, dpm + dpm_needed, dpm_size))
        specs.append({"name": name, "rows": rows, "cols": cols, "bc_off": offset,
                      "dpm_off": dpm, "phases": phases})
    return manifest, specs, bc_path, dpm_path


def audit_tensor(codes, spec, tile_shapes=TILE_SHAPES, slot_batch=SLOT_QUANTUM):
    """Measure one tensor's zero trits and full-tile counts."""
    if not _is_int(slot_batch) or slot_batch < SLOT_QUANTUM or slot_batch % SLOT_QUANTUM:
        raise ValueError("slot_batch must be a positive multiple of %d" % SLOT_QUANTUM)
    tile_shapes = _validate_tile_shapes(tile_shapes)
    rows, cols = int(spec["rows"]), int(spec["cols"])
    slots = cols // 4
    offset = int(spec["bc_off"])
    region = codes[offset:offset + slots * rows]
    if len(region) != slots * rows:
        raise PackError("tensor %s is truncated" % spec["name"])
    matrix = np.asarray(region).reshape(slots, rows)

    valid = []
    for tile_rows, tile_cols in tile_shapes:
        if rows % tile_rows == 0 and cols % tile_cols == 0:
            valid.append((tile_rows, tile_cols, tile_cols // 4))
    counts = {(tile_rows, tile_cols): 0 for tile_rows, tile_cols, _ in valid}
    batch = slot_batch
    for _, _, tile_slots in valid:
        batch = math.lcm(batch, tile_slots)

    zero_trits = 0
    for start in range(0, slots, batch):
        count = min(batch, slots - start)
        block = np.asarray(matrix[start:start + count])
        if not block.size:
            continue
        highest = int(block.max())
        if highest > 80:
            raise PackError("tensor %s stores byte %d, outside the ternary alphabet"
                            % (spec["name"], highest))
        histogram = np.bincount(block.reshape(-1), minlength=81)
        zero_trits += int(histogram @ ZERO_BYTE_WEIGHTS)
        for tile_rows, tile_cols, tile_slots in valid:
            tiles = block.reshape(count // tile_slots, tile_slots, rows // tile_rows, tile_rows)
            counts[(tile_rows, tile_cols)] += int((tiles == ALL_ZERO_BYTE).all(axis=(1, 3)).sum())

    weights = rows * cols
    report = {
        "name": spec["name"],
        "rows": rows,
        "cols": cols,
        "weights": weights,
        "zero_trits": zero_trits,
        "zero_fraction": _fraction(zero_trits, weights),
        "tiles": {},
    }
    for tile_rows, tile_cols in tile_shapes:
        key = _shape_key(tile_rows, tile_cols)
        total = (rows // tile_rows) * (cols // tile_cols) if (tile_rows, tile_cols) in counts else 0
        all_zero = counts.get((tile_rows, tile_cols), 0)
        report["tiles"][key] = {
            "tile_rows": tile_rows,
            "tile_cols": tile_cols,
            "aligned": total > 0,
            "tiles": total,
            "all_zero": all_zero,
            "fraction": _fraction(all_zero, total),
        }
    return report


def audit_pack(pack, tile_shapes=TILE_SHAPES, threshold=DEFAULT_THRESHOLD, slot_batch=SLOT_QUANTUM):
    """Measure every tensor of ``pack`` and aggregate the requested tile shapes."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a finite number in [0, 1]")
    try:
        threshold = float(threshold)
    except (OverflowError, TypeError, ValueError):
        raise ValueError("threshold must be a finite number in [0, 1]") from None
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be a finite number in [0, 1]")
    tile_shapes = _validate_tile_shapes(tile_shapes)

    manifest, specs, bc_path, dpm_path = load_specs(pack)
    codes = np.memmap(bc_path, dtype=np.uint8, mode="r")
    scales = (np.memmap(dpm_path, dtype=np.float16, mode="r")
              if os.path.getsize(dpm_path) else np.empty(0, dtype=np.float16))
    per_tensor = []
    total_weights = total_zero = total_zero_scales = total_scale_groups = 0
    summaries = {
        _shape_key(rows, cols): {
            "tile_rows": rows, "tile_cols": cols, "tiles": 0, "all_zero": 0,
            "covered_weights": 0, "aligned_tensors": 0, "unaligned_tensors": 0,
            "candidates": [],
        }
        for rows, cols in tile_shapes
    }

    for spec in specs:
        measured = audit_tensor(codes, spec, tile_shapes, slot_batch=slot_batch)
        scale_start = spec["dpm_off"] // 2
        scale_count = spec["phases"] * spec["rows"]
        scale_region = np.asarray(scales[scale_start:scale_start + scale_count])
        if len(scale_region) != scale_count:
            raise PackError("tensor %s is truncated" % spec["name"])
        zero_scales = int((scale_region == 0).sum())
        measured["zero_scales"] = zero_scales
        measured["scale_groups"] = scale_count
        measured["zero_scale_fraction"] = _fraction(zero_scales, scale_count)
        per_tensor.append(measured)
        total_weights += measured["weights"]
        total_zero += measured["zero_trits"]
        total_zero_scales += zero_scales
        total_scale_groups += scale_count
        for key, summary in summaries.items():
            tile = measured["tiles"][key]
            if tile["aligned"]:
                summary["aligned_tensors"] += 1
                summary["tiles"] += tile["tiles"]
                summary["all_zero"] += tile["all_zero"]
                summary["covered_weights"] += tile["tiles"] * tile["tile_rows"] * tile["tile_cols"]
                if tile["fraction"] is not None and tile["fraction"] >= threshold:
                    summary["candidates"].append({
                        "tensor": measured["name"],
                        "all_zero": tile["all_zero"],
                        "tiles": tile["tiles"],
                        "fraction": tile["fraction"],
                    })
            else:
                summary["unaligned_tensors"] += 1

    for summary in summaries.values():
        summary["all_zero_fraction"] = _fraction(summary["all_zero"], summary["tiles"])
        summary["coverage"] = _fraction(summary["covered_weights"], total_weights)
        summary["candidates"].sort(key=lambda row: (-row["fraction"], row["tensor"]))

    return {
        "schema": SCHEMA,
        "pack": os.path.basename(os.path.normpath(os.fspath(pack))),
        "model": manifest.get("model"),
        "source_sha256": manifest.get("source_sha256"),
        "threshold": threshold,
        "tensors": len(specs),
        "weights": total_weights,
        "zero_trits": total_zero,
        "zero_fraction": _fraction(total_zero, total_weights),
        "zero_scales": total_zero_scales,
        "scale_groups": total_scale_groups,
        "zero_scale_fraction": _fraction(total_zero_scales, total_scale_groups),
        "tiles": summaries,
        "per_tensor": per_tensor,
    }


def parse_tile_shapes(text):
    shapes = []
    for part in str(text).split(","):
        part = part.strip()
        match = re.fullmatch(r"(\d+)x(\d+)", part)
        if match is None:
            raise ValueError("tile shape %r must look like 8x8" % part)
        rows, cols = int(match.group(1)), int(match.group(2))
        if rows <= 0 or cols <= 0 or cols % 4:
            raise ValueError("tile shape %r needs positive rows and columns in whole bytes" % part)
        if (rows, cols) in shapes:
            raise ValueError("tile shape %r is repeated" % part)
        shapes.append((rows, cols))
    if not shapes:
        raise ValueError("at least one tile shape is required")
    return tuple(shapes)


def format_report(report, top=5):
    lines = [
        "pack: %s" % report["pack"],
        "model: %s" % (report.get("model") or "not recorded"),
        "source sha256: %s" % (report.get("source_sha256") or "not recorded"),
        "tensors: %d; weights: %s; zero trits: %s (%.6f%%)" % (
            report["tensors"], format(report["weights"], ","), format(report["zero_trits"], ","),
            100.0 * (report["zero_fraction"] or 0.0)),
        "zero scales: %s/%s groups (%s)" % (
            format(report["zero_scales"], ","), format(report["scale_groups"], ","),
            "n/a" if report["zero_scale_fraction"] is None
            else "%.6f%%" % (100.0 * report["zero_scale_fraction"])),
    ]
    for key, summary in report["tiles"].items():
        lines.append(
            "%s: %s/%s all-zero tiles (%s); coverage %s; aligned %d, unaligned %d" % (
                key, format(summary["all_zero"], ","), format(summary["tiles"], ","),
                "n/a" if summary["all_zero_fraction"] is None
                else "%.6f%%" % (100.0 * summary["all_zero_fraction"]),
                "n/a" if summary["coverage"] is None else "%.3f%%" % (100.0 * summary["coverage"]),
                summary["aligned_tensors"], summary["unaligned_tensors"]))
        for row in summary["candidates"][:top]:
            lines.append("  %s: %s/%s tiles (%.3f%%)" % (
                row["tensor"], format(row["all_zero"], ","), format(row["tiles"], ","),
                100.0 * row["fraction"]))
    return "\n".join(lines)


def _write_json(path, report):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def csv_rows(report):
    """Return the per-tensor evidence rows used by the committed CSV."""
    shapes = tuple(report["tiles"])
    rows = []
    for tensor in report["per_tensor"]:
        row = {
            "pack": report["pack"], "tensor": tensor["name"],
            "rows": tensor["rows"], "cols": tensor["cols"],
            "weights": tensor["weights"], "zero_trits": tensor["zero_trits"],
            "zero_fraction": tensor["zero_fraction"],
            "zero_scales": tensor["zero_scales"],
            "scale_groups": tensor["scale_groups"],
            "zero_scale_fraction": tensor["zero_scale_fraction"],
        }
        for shape in shapes:
            tile = tensor["tiles"][shape]
            row[shape + "_aligned"] = "yes" if tile["aligned"] else "no"
            row[shape + "_tiles"] = tile["tiles"]
            row[shape + "_all_zero"] = tile["all_zero"]
            row[shape + "_fraction"] = "" if tile["fraction"] is None else tile["fraction"]
        rows.append(row)
    return rows


def _write_csv(path, report):
    rows = csv_rows(report)
    fields = list(rows[0])
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Measure zero trits and all-zero tiles in a Kindi ternary pack.")
    parser.add_argument("pack", help="converted pack directory")
    parser.add_argument("--json", metavar="PATH", help="write the complete report as JSON")
    parser.add_argument("--csv", metavar="PATH", help="write per-tensor evidence rows as CSV")
    parser.add_argument("--tiles", default="8x8,16x16,1x128",
                        help="comma-separated tile shapes (default: 8x8,16x16,1x128)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="candidate fraction (default: 0.15)")
    parser.add_argument("--top", type=int, default=5,
                        help="candidate rows printed per tile shape (default: 5)")
    args = parser.parse_args(argv)
    try:
        shapes = parse_tile_shapes(args.tiles)
        if not math.isfinite(args.threshold) or not 0.0 <= args.threshold <= 1.0:
            raise ValueError("threshold must be a finite number in [0, 1]")
        if args.top < 0:
            raise ValueError("top must be non-negative")
        report = audit_pack(args.pack, shapes, threshold=args.threshold)
        if args.json:
            _write_json(args.json, report)
        if args.csv:
            _write_csv(args.csv, report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print("zero-tile audit: %s" % exc, file=sys.stderr)
        return 2
    print(format_report(report, top=args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
