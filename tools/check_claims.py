"""Evidence-claims harness: a number in a doc may not outlive the run that produced it.

Every measured gate owns one `docs/claims/<gate>.json`. A claim records the numbers the docs quote,
the artifact the run left behind, and how to recompute each number from that artifact. This checker
re-derives every number, then checks that the exact text the docs quote is still there. A doc edit that
changes a number without a new run, or a run whose artifact no longer supports the quoted figure, fails
here instead of passing review.

    python tools/check_claims.py            # exit 1 with every problem it found
    python tools/check_claims.py --list     # gate -> numbers, for coverage review

Kinds of check (one per number, `check` field):
    {"kind": "json",   "file": ..., "pointer": "/3/kld_nats", "expect": 2.07e-07}
    {"kind": "csv",    "file": ..., "where": {"mode": "tc", "model": "2b"}, "field": "read",
                       "expect": 471.7}
    {"kind": "ratio",  "a": {"file": ..., "pointer": ...}, "b": {...}, "expect": 470}
                       # a/b may instead be {"terms": [{file, pointer}, ...]} to ratio two sums
    {"kind": "sum",    "terms": [{"file": ..., "pointer": ...}, ...], "expect": 6.0}
    {"kind": "median", "values": [{"file": ..., "pointer": ...}, ...], "expect": 2.0}
    {"kind": "count",  "file": ..., "pointer": "/steps", "field": "match", "equals": true}
    {"kind": "compare","pairs": [[file_a, pointer_a, file_b, pointer_b], ...],
                       "expect_percent": 1.0}          # max relative gap, in percent
    {"kind": "text",   "file": ..., "needle": "486-488 MiB"}   # verbatim in the artifact
    {"kind": "git",    "op": "diffstat", "revs": ["v0.6.0", "v0.6.1"], "field": "files",
                       "expect": 16}                   # numbers about the repository itself
    {"kind": "npz",    "file": .../gate-q40.npz, "op": "identity" | "accept" | "max_rowvec_gap",
                       "expect": "45/45" | 2.098e-05}   # a same-rows MTP artifact, re-scored

A `git` check re-derives a figure from a revision range rather than from a file: `commits`
(`rev-list --count a..b`), `diffstat` (`files`/`insertions`/`deletions` of `git diff --numstat`),
`deleted` (files removed between two revisions) and `treefiles` (tracked files at one revision,
optionally narrowed by `path` and a basename `match` glob). Its evidence is not a file but a ref:
an evidence entry `ref:<tag-or-commit>` must resolve to a commit, so a claim on a tag cannot survive
the tag moving or disappearing.

Numbers are compared with a relative tolerance (`tolerance`, default 0.2% = the rounding the docs use).
Artifacts must be tracked: a claim cannot rest on gitignored local output, because no future reader or
CI run can reproduce it. Gitignored runs are named in the doc text as such and stay out of the registry.
"""
from __future__ import print_function

import csv
import fnmatch
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.dirname(HERE)
CLAIMS_DIR = "docs/claims"
REGISTRY = "docs/claims/REGISTRY.json"
DEFAULT_TOLERANCE = 0.002
REQUIRED_CLAIM_KEYS = ("gate", "title", "measured", "commit", "command", "evidence", "numbers")
REQUIRED_NUMBER_KEYS = ("id", "display", "quoted_in", "check")


class ClaimError(Exception):
    pass


def _root(root):
    return DEFAULT_ROOT if root is None else root


def _join(root, rel):
    return os.path.join(_root(root), rel.replace("/", os.sep))


def _read(root, rel):
    path = _join(root, rel)
    if not os.path.isfile(path):
        raise ClaimError("missing artifact: %s" % rel)
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _json(root, rel):
    try:
        return json.loads(_read(root, rel))
    except ValueError as exc:
        raise ClaimError("%s is not JSON: %s" % (rel, exc))


def norm(text):
    """Collapse whitespace so a display string survives the doc's line wrapping."""
    return re.sub(r"\s+", " ", text).strip()


def _pointer(obj, pointer, rel):
    cur = obj
    if pointer in ("", "/"):
        return cur
    for part in pointer.strip("/").split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        try:
            cur = cur[int(part)] if isinstance(cur, list) else cur[part]
        except (KeyError, IndexError, ValueError, TypeError):
            raise ClaimError("%s has no %s" % (rel, pointer))
    return cur


def _number(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ClaimError("%s is not a number: %r" % (what, value))
    return float(value)


def _close(got, expect, tolerance):
    expect = _number(expect, "expect")
    if expect == 0:
        return abs(got) <= tolerance
    return abs(got - expect) / abs(expect) <= tolerance


def _row_value(root, spec):
    """Pick the row of a CSV by exact field match, then return one numeric field of it."""
    text = _read(root, spec["file"])
    where = spec.get("where") or {}
    rows = list(csv.DictReader(text.splitlines()))
    if not rows:
        raise ClaimError("%s has no rows" % spec["file"])
    unknown = sorted(set(where) - set(rows[0]))
    if unknown:
        raise ClaimError("%s has no column %s" % (spec["file"], ", ".join(unknown)))
    for row in rows:
        if all(str(row.get(k, "")).strip() == str(v) for k, v in where.items()):
            return float(row[spec["field"]])
    raise ClaimError("%s has no row matching %r" % (spec["file"], where))


def _git(root, args):
    """Run one read-only git query against the repository, rewriting a failure as a claim error."""
    command = ["git", "-C", _root(root)] + list(args)
    try:
        out = subprocess.check_output(command, stderr=subprocess.STDOUT)
    except (subprocess.CalledProcessError, OSError) as exc:
        detail = (getattr(exc, "output", b"") or b"").decode("utf-8", "replace").strip()
        raise ClaimError("git %s failed: %s" % (" ".join(args), detail or exc))
    return out.decode("utf-8", "replace")


def _refs(root, patterns):
    """Local refs a claim names by pattern rather than by snapshot, so a rebase cannot hide the set.

    A list pins more than one namespace (for example the remote PR branches and the
    retired ``pr/*`` tags) without one moving local branch joining the set.
    """
    if not patterns:
        return []
    if isinstance(patterns, str):
        patterns = [patterns]
    out = _git(root, ["for-each-ref", "--format=%(refname)"] + list(patterns))
    refs = [line.strip() for line in out.splitlines() if line.strip()]
    if not refs:
        raise ClaimError("no refs match %r; the claim's PR snapshot is missing" % (patterns,))
    return refs


def _paths(root, args):
    """A path set from one git query."""
    return set(line.strip() for line in _git(root, args).splitlines() if line.strip())


def _proposed_paths(root, base, patterns):
    """Every path any matching ref changes against its merge base with ``base``: one PR set's footprint."""
    paths = set()
    for ref in _refs(root, patterns):
        paths |= _paths(root, ["diff", "--name-only", "%s...%s" % (base, ref)])
    return paths


def _git_value(root, spec):
    """One repository figure, recomputed from the revision range the claim names."""
    op = spec.get("op")
    if op == "commits":
        first, second = spec["revs"]
        args = ["rev-list", "--count", "%s..%s" % (first, second)]
        excluded = _refs(root, spec.get("exclude_globs") or spec.get("exclude_glob"))
        if excluded:
            args += ["--not"] + excluded
        return float(_git(root, args).strip())
    if op == "deleted":
        first, second = spec["revs"]
        names = _git(root, ["diff", "--diff-filter=D", "--name-only", first, second])
        return float(len([line for line in names.splitlines() if line.strip()]))
    if op == "diffstat":
        first, second = spec["revs"]
        field = spec.get("field", "files")
        if field not in ("files", "insertions", "deletions"):
            raise ClaimError("unknown diffstat field %r" % field)
        counts = {"files": 0, "insertions": 0, "deletions": 0}
        for line in _git(root, ["diff", "--numstat", first, second]).splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            counts["files"] += 1
            # a binary file shows "-" in both columns; it counts as a changed file, no lines
            if len(parts) > 1 and parts[0].isdigit():
                counts["insertions"] += int(parts[0])
            if len(parts) > 1 and parts[1].isdigit():
                counts["deletions"] += int(parts[1])
        return float(counts[field])
    if op == "treefiles":
        args = ["ls-tree", "-r", "--name-only", spec["rev"]]
        if spec.get("path"):
            args += ["--", spec["path"]]
        names = [line for line in _git(root, args).splitlines() if line.strip()]
        if spec.get("match"):
            names = [name for name in names if fnmatch.fnmatch(os.path.basename(name), spec["match"])]
        return float(len(names))
    if op == "paths":
        first, second = spec["revs"]
        field = spec.get("field", "gap")
        if field not in ("gap", "union"):
            raise ClaimError("unknown paths field %r" % field)
        proposed = _proposed_paths(root, first, spec.get("exclude_globs") or spec.get("exclude_glob"))
        if field == "union":
            return float(len(proposed))
        changed = _paths(root, ["diff", "--name-only", first, second])
        return float(len(changed - proposed))
    raise ClaimError("unknown git op %r" % op)


def _npz_gate(root, spec):
    """Re-derive a figure from a `tools/mtp_same_rows.py` artifact (one .npz per replayed gate).

    Ops: ``identity`` (the replayed head's draft lists equal the recorded head's, "matched/total"),
    ``accept`` (the replayed drafts against the model's own greedy tokens, "matched/offered") and
    ``max_rowvec_gap`` (the largest |replayed first row - recorded first row| over every round).
    The rules are re-implemented here, not imported from the tool: a check sharing the tool's code
    would not catch the tool being wrong, and this number is the reason the artifact is tracked.
    """
    import numpy as np

    path = _join(root, spec["file"])
    if not os.path.exists(path):
        raise ClaimError("%s does not exist" % spec["file"])
    op = spec.get("op")
    if op not in ("identity", "accept", "max_rowvec_gap"):
        raise ClaimError("unknown npz op %r" % (op,))
    matched = offered = 0
    worst = 0.0
    with np.load(path) as z:
        names = set(z.files)
        i = 0
        while ("ids_%d" % i) in names:
            ids = [int(x) for x in np.asarray(z["ids_%d" % i])]
            toks = [int(x) for x in np.asarray(z["tokens_%d" % i])]
            recorded = [[int(x) for x in row] for row in np.asarray(z["drafts_%d" % i])]
            if ("arc_drafts_%d" % i) not in names:
                raise ClaimError("%s was never replayed (prompt %d has no arc_drafts)"
                                 % (spec["file"], i))
            replayed = [[int(x) for x in row] for row in np.asarray(z["arc_drafts_%d" % i])]
            if len(replayed) != len(recorded):
                raise ClaimError("%s: prompt %d has %d replayed rounds, %d recorded"
                                 % (spec["file"], i, len(replayed), len(recorded)))
            if op == "identity":
                for arc, rec in zip(replayed, recorded, strict=True):
                    offered += 1
                    matched += int(list(arc) == list(rec))
            elif op == "accept":
                at = {len(ids) + j: tok for j, tok in enumerate(toks)}
                for r, drafts in enumerate(replayed):
                    base = len(ids) + 1 + r      # round r drafts from base, like score_drafts
                    for j, cand in enumerate(drafts):
                        pos = base + j
                        if pos not in at:          # a draft past the last generated token is not offered
                            continue
                        offered += 1
                        matched += int(at[pos] == cand)
            else:
                key = "arc_row0_%d" % i
                if key not in names:
                    raise ClaimError("%s has no %s, so the gap cannot be re-derived"
                                     % (spec["file"], key))
                arc0 = np.asarray(z[key], dtype=np.float64)
                ref = np.asarray(z["rowvec_%d" % i], dtype=np.float64)
                if arc0.shape != ref.shape:
                    raise ClaimError("%s: %s %s does not match rowvec %s"
                                     % (spec["file"], key, arc0.shape, ref.shape))
                worst = max(worst, float(np.abs(arc0 - ref).max()))
            i += 1
    if i == 0:
        raise ClaimError("%s holds no prompts" % spec["file"])
    if op == "max_rowvec_gap":
        return worst
    return "%d/%d" % (matched, offered)


def _snapshot_value(root, spec):
    """Read one field of a tracked git snapshot, validating it against the fixed range.

    The snapshot exists so a clean clone can re-derive the historical no-PR counts without
    the local PR refs: every commit must still be in ``tag..base``, and the changed-file set
    must equal the current diff, with the PR and no-PR file lists partitioning it.
    """
    rel = spec["file"]
    data = _json(root, rel)
    if not isinstance(data, dict):
        raise ClaimError("%s must be a JSON object" % rel)
    field = spec.get("field")
    if field not in ("commits", "changed", "pr_files", "no_pr_files"):
        raise ClaimError("unknown snapshot field %r" % (field,))
    values = data.get(field)
    if not isinstance(values, list) or not all(isinstance(value, str) and value.strip() for value in values):
        raise ClaimError("%s.%s must be a non-empty list of strings" % (rel, field))
    if len(values) != len(set(values)):
        raise ClaimError("%s.%s has duplicate entries" % (rel, field))
    if values != sorted(values):
        raise ClaimError("%s.%s is not sorted" % (rel, field))
    tag, base = data.get("tag"), data.get("base")
    if not tag or not base:
        raise ClaimError("%s needs tag and base" % rel)
    if field == "commits":
        known = set(_git(root, ["rev-list", "%s..%s" % (tag, base)]).splitlines())
        missing = sorted(set(values) - known)
        if missing:
            raise ClaimError("%s.commits names %d commit(s) outside %s..%s (first %s)"
                             % (rel, len(missing), tag, base, missing[0]))
        return float(len(values))
    changed = set(_git(root, ["diff", "--name-only", "%s..%s" % (tag, base)]).splitlines())
    snapshot_changed = data.get("changed")
    if not isinstance(snapshot_changed, list) or set(snapshot_changed) != changed:
        raise ClaimError("%s.changed no longer matches %s..%s" % (rel, tag, base))
    pr_files = data.get("pr_files")
    no_pr_files = data.get("no_pr_files")
    if not isinstance(pr_files, list) or not isinstance(no_pr_files, list):
        raise ClaimError("%s needs pr_files and no_pr_files lists" % rel)
    if set(no_pr_files) != changed - set(pr_files):
        raise ClaimError("%s: no_pr_files is not changed minus pr_files" % rel)
    if field == "changed":
        return float(len(values))
    return float(len(values))


def _term_value(root, term, what):
    return _number(_pointer(_json(root, term["file"]), term["pointer"], term["file"]), what)


def _artifact_value(root, spec, what):
    """One numeric operand: a JSON pointer, or a sum of pointers when the claim groups terms."""
    if "terms" in spec:
        terms = spec["terms"]
        if not terms:
            raise ClaimError("%s has no terms" % what)
        return float(sum(_term_value(root, t, what) for t in terms))
    return _term_value(root, spec, what)


def run_check(root, spec):
    """Recompute one number; returns the value the artifact gives (or None for a text check)."""
    kind = spec.get("kind")
    if kind == "git":
        return _git_value(root, spec)
    if kind == "snapshot":
        return _snapshot_value(root, spec)
    if kind == "json":
        value = _pointer(_json(root, spec["file"]), spec["pointer"], spec["file"])
        return _number(value, "%s%s" % (spec["file"], spec["pointer"])) * spec.get("scale", 1.0)
    if kind == "csv":
        return _row_value(root, spec)
    if kind == "text":
        needle = spec["needle"]
        if norm(needle) not in norm(_read(root, spec["file"])):
            raise ClaimError("%s does not contain %r" % (spec["file"], needle))
        return None
    if kind == "ratio":
        a = _artifact_value(root, spec["a"], "numerator")
        b = _artifact_value(root, spec["b"], "denominator")
        if b == 0:
            raise ClaimError("ratio denominator is zero")
        return a / b
    if kind in ("sum", "median"):
        key = "terms" if kind == "sum" else "values"
        values = [_term_value(root, term, kind + " term") for term in spec[key]]
        if not values:
            raise ClaimError("%s has no %s" % (kind, key))
        scale = spec.get("scale", 1.0)
        if kind == "sum":
            return float(sum(values)) * scale
        values.sort()
        middle = len(values) // 2
        if len(values) % 2:
            return values[middle] * scale
        return (values[middle - 1] + values[middle]) / 2.0 * scale
    if kind == "count":
        rows = _pointer(_json(root, spec["file"]), spec["pointer"], spec["file"])
        if not isinstance(rows, list):
            raise ClaimError("%s%s is not a list" % (spec["file"], spec["pointer"]))
        if "total" in spec and len(rows) != int(spec["total"]):
            raise ClaimError("%s%s has %d rows, expected %d"
                             % (spec["file"], spec["pointer"], len(rows), int(spec["total"])))
        field, equals = spec["field"], spec["equals"]
        return float(sum(1 for row in rows if isinstance(row, dict) and row.get(field) == equals))
    if kind == "npz":
        return _npz_gate(root, spec)
    if kind == "compare":
        worst = 0.0
        for file_a, ptr_a, file_b, ptr_b in spec["pairs"]:
            a = _number(_pointer(_json(root, file_a), ptr_a, file_a), "compare a")
            b = _number(_pointer(_json(root, file_b), ptr_b, file_b), "compare b")
            if b == 0:
                raise ClaimError("compare denominator is zero")
            worst = max(worst, abs(a - b) / abs(b) * 100.0)
        return worst
    raise ClaimError("unknown check kind %r" % kind)


def _tracked(root, rel):
    """True when git tracks the artifact; a claim may not rest on local-only output."""
    try:
        subprocess.check_output(["git", "-C", _root(root), "ls-files", "--error-unmatch", rel],
                                stderr=subprocess.STDOUT)
        return True
    except (subprocess.CalledProcessError, OSError):
        return False


def load_claims(root=None):
    directory = _join(root, CLAIMS_DIR)
    if not os.path.isdir(directory):
        raise ClaimError("no %s directory" % CLAIMS_DIR)
    claims = []
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".json") or name == os.path.basename(REGISTRY):
            continue
        path = "%s/%s" % (CLAIMS_DIR, name)
        try:
            claim = _json(root, path)
        except ClaimError as exc:
            raise ClaimError("%s: %s" % (name, exc))
        if not isinstance(claim, dict):
            raise ClaimError("%s: a claim must be a JSON object" % name)
        missing = [k for k in REQUIRED_CLAIM_KEYS if k not in claim]
        if missing:
            raise ClaimError("%s: missing %s" % (name, ", ".join(repr(m) for m in missing)))
        claim["_file"] = path
        claims.append(claim)
    return claims


def load_registry(root=None):
    try:
        registry = _json(root, REGISTRY)
    except ClaimError as exc:
        raise ClaimError("%s: %s" % (REGISTRY, exc))
    if not isinstance(registry, dict) or not isinstance(registry.get("docs"), list):
        raise ClaimError("%s must be an object with a docs list" % REGISTRY)
    return registry


def check_claim(claim, root=None, tracked=True):
    """Every problem with one claim: schema, tracked evidence, reproduced numbers, surviving quotes."""
    problems = []
    name = claim.get("gate") or claim.get("_file")

    for key in REQUIRED_CLAIM_KEYS:
        if key not in claim:
            problems.append("%s: missing %r" % (name, key))
    if problems:
        return problems
    if not re.match(r"^[a-z0-9][a-z0-9-]*$", claim["gate"]):
        problems.append("%s: gate must be lowercase words with dashes" % name)
    if not claim["evidence"]:
        problems.append("%s: evidence is empty" % name)

    for rel in claim["evidence"]:
        if rel.startswith("ref:"):
            try:
                _git(root, ["rev-parse", "--verify", "--quiet", rel[4:] + "^{commit}"])
            except ClaimError:
                problems.append("%s: evidence %s does not resolve to a commit" % (name, rel))
            continue
        if not os.path.exists(_join(root, rel)):
            problems.append("%s: evidence %s does not exist" % (name, rel))
        elif tracked and not _tracked(root, rel):
            problems.append("%s: evidence %s is not tracked by git" % (name, rel))

    docs = {}
    for doc in claim.get("docs", []):
        docs[doc] = True

    seen = set()
    for number in claim["numbers"]:
        ident = number.get("id") if isinstance(number, dict) else None
        if not isinstance(number, dict):
            problems.append("%s: a number must be an object" % name)
            continue
        missing = [k for k in REQUIRED_NUMBER_KEYS if k not in number]
        if missing:
            problems.append("%s/%s: missing %s" % (name, ident or "?", ", ".join(missing)))
            continue
        if ident in seen:
            problems.append("%s: duplicate number id %r" % (name, ident))
        seen.add(ident)
        for doc in number["quoted_in"]:
            docs[doc] = True
            try:
                text = norm(_read(root, doc))
            except ClaimError as exc:
                problems.append("%s/%s: %s" % (name, ident, exc))
                continue
            if norm(number["display"]) not in text:
                problems.append("%s/%s: %s no longer quotes %r"
                                % (name, ident, doc, number["display"]))
        tolerance = number.get("tolerance", DEFAULT_TOLERANCE)
        try:
            got = run_check(root, number["check"])
        except ClaimError as exc:
            problems.append("%s/%s: %s" % (name, ident, exc))
            continue
        if got is None:
            continue
        if "expect" not in number["check"]:
            problems.append("%s/%s: check has no expect" % (name, ident))
            continue
        if isinstance(got, str):        # npz counts ("45/45"): an equality, not a tolerance
            want = str(number["check"]["expect"])
            if norm(got) != norm(want):
                problems.append("%s/%s: artifact says %r, the claim quotes %r"
                                % (name, ident, got, want))
            continue
        # "compare" is a bound (the gap must stay under it), every other kind is an equality.
        if number["check"].get("kind") == "compare":
            limit = _number(number["check"]["expect"], "expect") + tolerance * 100.0
            if got > limit:
                problems.append("%s/%s: artifacts differ by %.2f%%, over the quoted %.2f%%"
                                % (name, ident, got, limit))
            continue
        if not _close(got, number["check"]["expect"], tolerance):
            problems.append("%s/%s: artifact says %r, the claim quotes %r (tolerance %.3g%%)"
                            % (name, ident, round(got, 6), number["check"]["expect"],
                               tolerance * 100.0))
    claim["_docs"] = sorted(docs)
    return problems


def cited_dirs(registry, root=None):
    """Every docs/benchmarks/<dir> the claimed docs cite, with the docs that cite it."""
    # A citation to a run is a directory containing the page/artifact, not a bare
    # script such as benchmarks/build_cross_mode.py at the benchmarks root.
    pattern = re.compile(r"(?:docs/)?benchmarks/([A-Za-z0-9][A-Za-z0-9._-]*)/")
    cites = {}
    for doc in registry["docs"]:
        try:
            text = _read(root, doc)
        except ClaimError:
            continue
        for match in pattern.finditer(text):
            cites.setdefault(match.group(1), set()).add(doc)
    return dict((k, sorted(v)) for k, v in cites.items())


def claim_dirs(claims):
    dirs = set()
    for claim in claims:
        for rel in claim.get("evidence", []):
            parts = rel.split("/")
            if "benchmarks" in parts:
                after = parts[parts.index("benchmarks") + 1:]
                if after:
                    dirs.add(after[0])
    return dirs


def check_registry(claims, root=None):
    """A benchmark citation must be claimed, or listed as debt with a reason."""
    registry = load_registry(root)
    problems = []
    entries = registry.get("unclaimed") or []
    listed = {}
    for entry in entries:
        if not isinstance(entry, dict) or "dir" not in entry or "reason" not in entry:
            problems.append("%s: every unclaimed entry needs dir and reason" % REGISTRY)
            continue
        listed[entry["dir"]] = entry
    claimed = claim_dirs(claims)
    cites = cited_dirs(registry, root)
    for directory in sorted(cites):
        if directory in claimed or directory in listed:
            continue
        problems.append("unclaimed benchmark citation: docs/benchmarks/%s cited by %s"
                        % (directory, ", ".join(cites[directory])))
    for directory in sorted(claimed & set(listed)):
        problems.append("%s is both claimed and listed as unclaimed" % directory)
    return problems, registry, cited_count(cites, claimed), cites


def cited_count(cites, claimed):
    return len(set(cites) - set(claimed))


def main(argv):
    root = None
    args = [a for a in argv[1:] if not a.startswith("-")]
    if args:
        root = args[0]
    try:
        claims = load_claims(root)
        problems = []
        for claim in claims:
            problems.extend(check_claim(claim, root=root))
        registry_problems, registry, outstanding, cites = check_registry(claims, root)
    except ClaimError as exc:
        print("FAIL %s" % exc)
        return 1
    problems.extend(registry_problems)

    if "--list" in argv[1:]:
        for claim in claims:
            print("%-26s %-10s %s" % (claim.get("gate"), claim.get("measured"),
                                       ", ".join(n["id"] for n in claim["numbers"])))
        print("%d gates, %d numbers, %d cited benchmark dirs, %d listed as debt"
              % (len(claims), sum(len(c["numbers"]) for c in claims), len(cites), outstanding))
        return 0 if not problems else 1

    for problem in problems:
        print("FAIL %s" % problem)
    if problems:
        print("\n%d problem(s) across %d claims; a quoted number must match its run"
              % (len(problems), len(claims)))
        return 1
    print("OK %d gates, %d numbers re-derived from tracked evidence; %d docs keep their quotes; "
          "%d benchmark citation(s) listed as debt"
          % (len(claims), sum(len(c["numbers"]) for c in claims), len(registry["docs"]), outstanding))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
