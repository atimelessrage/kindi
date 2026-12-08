"""The evidence-claims harness: a quoted number must still match the run behind it.

Two layers of tests:

* the repository's own claims must reproduce from their tracked artifacts and all nine registered
  docs must still quote them (`tools/check_claims.py` run for real), and
* the checker itself must fail when a doc number drifts, when an artifact moves, when evidence is
  not tracked, or when a doc starts citing a benchmark run no claim accounts for. A checker that
  cannot fail is worse than none, so the negative cases are built on a small fixture tree.
"""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import check_claims  # noqa: E402


def _write(root, rel, text):
    path = os.path.join(str(root), rel.replace("/", os.sep))
    parent = os.path.dirname(path)
    if not os.path.isdir(parent):
        os.makedirs(parent)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def _fixture(tmp_path, value=471.7, doc_number="471.7", extra_doc="", unclaimed=None):
    """One gate, one CSV artifact, one doc that quotes it."""
    root = str(tmp_path)
    _write(root, "docs/benchmarks/run-a/data.csv", "mode,model,read\ntc,2b,%s\n" % value)
    _write(root, "docs/DOC.md", "The plan engine reads %s tok/s.\n%s" % (doc_number, extra_doc))
    claim = {
        "gate": "run-a",
        "title": "fixture gate",
        "measured": "2026-01-01",
        "commit": "0000000",
        "command": "python -m kindi bench",
        "evidence": ["docs/benchmarks/run-a/data.csv"],
        "numbers": [{
            "id": "read-2b",
            "display": doc_number,
            "quoted_in": ["docs/DOC.md"],
            "check": {"kind": "csv", "file": "docs/benchmarks/run-a/data.csv",
                      "where": {"mode": "tc", "model": "2b"}, "field": "read", "expect": 471.7},
        }],
    }
    _write(root, "docs/claims/run-a.json", json.dumps(claim, indent=1))
    _write(root, "docs/claims/REGISTRY.json", json.dumps(
        {"docs": ["docs/DOC.md"], "unclaimed": unclaimed or []}, indent=1))
    return root


def _problems(root):
    claims = check_claims.load_claims(root)
    problems = []
    for claim in claims:
        problems.extend(check_claims.check_claim(claim, root=root, tracked=False))
    registry_problems, _registry, _outstanding, _cites = check_claims.check_registry(claims, root)
    problems.extend(registry_problems)
    return problems


def test_repository_claims_reproduce():
    """Every claimed number in the nine docs is re-derived here, from tracked evidence."""
    result = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "check_claims.py"),
                             ROOT], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK " in result.stdout


def test_repository_claim_files_are_one_per_gate():
    claims = check_claims.load_claims(ROOT)
    assert claims, "no claims found"
    for claim in claims:
        assert os.path.basename(claim["_file"]) == claim["gate"] + ".json", claim["_file"]


def test_repository_evidence_is_tracked():
    claims = check_claims.load_claims(ROOT)
    for claim in claims:
        for rel in claim["evidence"]:
            if rel.startswith("ref:"):
                # a git-derived claim rests on a tag or commit, not on a file
                assert check_claims._git(ROOT, ["rev-parse", "--verify", rel[4:] + "^{commit}"]).strip(), rel
                continue
            assert os.path.isfile(os.path.join(ROOT, rel.replace("/", os.sep))), rel
            assert check_claims._tracked(ROOT, rel), "%s rests on untracked %s" % (claim["gate"], rel)


def test_qwen4_finish_summary_matches_its_raw_rows():
    """The Qwen4 claim's summary is derived from, not a second copy of, ab.jsonl."""
    from qwen4_arc_finish_ab import summarize

    directory = os.path.join(ROOT, "docs", "benchmarks",
                             "2026-12-07-i7-8086k-arc-a770-qwen4-clfinish")
    rows = []
    with open(os.path.join(directory, "ab.jsonl"), encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    with open(os.path.join(directory, "ab_summary.json"), encoding="utf-8") as handle:
        summary = json.load(handle)
    derived = summarize(rows)
    for key in ("stable_legacy_s", "stable_current_s", "improvement_pct"):
        assert derived[key] == summary[key], (key, derived[key], summary[key])


def test_repository_citations_are_accounted_for():
    claims = check_claims.load_claims(ROOT)
    problems, registry, outstanding, cites = check_claims.check_registry(claims, ROOT)
    assert not problems, problems
    assert cites, "the registry's docs cite no benchmark runs; the coverage rule would be vacuous"
    with open(os.path.join(ROOT, "docs", "development", "CLAIMS-BASELINE.json"), encoding="utf-8") as handle:
        baseline = json.load(handle)
    assert set(registry["docs"]) == set(baseline["docs"]), registry["docs"]
    # The MTP, Bonsai 2.5 and Arc-kernel docs cite device-run pages that no claim JSON owns yet:
    # each is debt with its reason, and the reviewed baseline pins the count so a new unclaimed
    # citation is argued for without editing this test.
    assert len(registry["unclaimed"]) == baseline["unclaimed"], registry["unclaimed"]
    assert all(entry["reason"].strip() for entry in registry["unclaimed"])
    assert outstanding == baseline["unclaimed"], "benchmark citations listed as debt grew to %d" % outstanding


def test_bare_benchmark_scripts_are_not_run_citations():
    """A link to benchmarks/build_cross_mode.py is a script, not a measured-run directory."""
    registry = {"docs": ["docs/BENCHMARKS.md"], "unclaimed": []}
    cites = check_claims.cited_dirs(registry, ROOT)
    assert "build_cross_mode.py" not in cites


def test_a_fixture_claim_passes_and_then_a_doc_drift_fails(tmp_path):
    root = _fixture(tmp_path)
    assert _problems(root) == []

    _write(root, "docs/DOC.md", "The plan engine reads 480.0 tok/s.\n")
    problems = _problems(root)
    assert any("no longer quotes '471.7'" in p for p in problems), problems


def test_an_artifact_that_moved_fails(tmp_path):
    root = _fixture(tmp_path, value=500.0)
    problems = _problems(root)
    assert any("artifact says" in p for p in problems), problems


def test_a_number_within_tolerance_passes(tmp_path):
    root = _fixture(tmp_path, value=471.9)
    assert _problems(root) == []


def test_untracked_evidence_is_refused(tmp_path):
    root = _fixture(tmp_path)
    claims = check_claims.load_claims(root)
    problems = check_claims.check_claim(claims[0], root=root, tracked=True)
    assert any("not tracked by git" in p for p in problems), problems


def test_a_new_unregistered_citation_fails(tmp_path):
    root = _fixture(tmp_path, extra_doc="See `docs/benchmarks/run-b/RESULTS.md` too.\n")
    problems = _problems(root)
    assert any("unclaimed benchmark citation" in p and "run-b" in p for p in problems), problems


def test_a_listed_debt_entry_is_accepted(tmp_path):
    root = _fixture(tmp_path, extra_doc="See `docs/benchmarks/run-b/RESULTS.md` too.\n",
                    unclaimed=[{"dir": "run-b", "reason": "numbers not requoted yet"}])
    assert _problems(root) == []


def test_a_claim_missing_a_number_fails(tmp_path):
    root = _fixture(tmp_path)
    claim_path = os.path.join(root, "docs", "claims", "run-a.json")
    claim = json.load(open(claim_path, encoding="utf-8"))
    del claim["numbers"]
    _write(root, "docs/claims/run-a.json", json.dumps(claim, indent=1))
    with pytest.raises(check_claims.ClaimError) as exc:
        check_claims.load_claims(root)
    assert "missing 'numbers'" in str(exc.value)


def test_ratio_and_compare_kinds(tmp_path):
    root = _fixture(tmp_path)
    _write(root, "docs/benchmarks/run-a/pair.json", json.dumps(
        {"a": 109.2, "b": 110.7, "big": 471.7, "small": 0.001}))
    spec_ratio = {"kind": "ratio",
                  "a": {"file": "docs/benchmarks/run-a/pair.json", "pointer": "/big"},
                  "b": {"file": "docs/benchmarks/run-a/pair.json", "pointer": "/small"},
                  "expect": 471700}
    assert check_claims.run_check(root, spec_ratio) == pytest.approx(471700.0, rel=0.01)
    spec_terms = {"kind": "ratio",
                  "a": {"terms": [{"file": "docs/benchmarks/run-a/pair.json", "pointer": "/a"},
                                  {"file": "docs/benchmarks/run-a/pair.json", "pointer": "/b"}]},
                  "b": {"file": "docs/benchmarks/run-a/pair.json", "pointer": "/small"},
                  "expect": 219900}
    assert check_claims.run_check(root, spec_terms) == pytest.approx(219900.0, rel=0.01)
    spec_pair = {"kind": "compare", "expect_percent": 2.0,
                 "pairs": [["docs/benchmarks/run-a/pair.json", "/a",
                            "docs/benchmarks/run-a/pair.json", "/b"]]}
    assert check_claims.run_check(root, spec_pair) == pytest.approx(1.355, abs=0.05)
    spec_tight = dict(spec_pair, expect=1.0)
    claim_path = os.path.join(root, "docs", "claims", "run-a.json")
    claim = json.load(open(claim_path, encoding="utf-8"))
    claim["numbers"].append({"id": "parity", "display": "471.7", "quoted_in": ["docs/DOC.md"],
                             "check": spec_tight})
    _write(root, "docs/claims/run-a.json", json.dumps(claim, indent=1))
    problems = _problems(root)
    assert any("over the quoted" in p for p in problems), problems


def test_sum_and_median_kinds_rederive_from_their_terms(tmp_path):
    """A median-of-runs figure is claimed from the runs, not from a hand-written summary."""
    root = _fixture(tmp_path)
    _write(root, "docs/benchmarks/run-a/runs.json", json.dumps({"a": 1.0, "b": 3.0, "c": 2.0}))
    terms = [{"file": "docs/benchmarks/run-a/runs.json", "pointer": "/a"},
             {"file": "docs/benchmarks/run-a/runs.json", "pointer": "/b"},
             {"file": "docs/benchmarks/run-a/runs.json", "pointer": "/c"}]
    assert check_claims.run_check(root, {"kind": "sum", "terms": terms, "expect": 6.0}) == 6.0
    assert check_claims.run_check(root, {"kind": "median", "values": terms, "expect": 2.0}) == 2.0
    assert check_claims.run_check(root, {"kind": "median", "values": terms[:2],
                                        "expect": 2.0}) == 2.0
    _write(root, "docs/benchmarks/run-a/steps.json",
           json.dumps([{"match": True}, {"match": False}, {"match": True}]))
    assert check_claims.run_check(root, {"kind": "count",
                                         "file": "docs/benchmarks/run-a/steps.json",
                                         "pointer": "", "field": "match", "equals": True,
                                         "total": 3, "expect": 2}) == 2
    with pytest.raises(check_claims.ClaimError):
        check_claims.run_check(root, {"kind": "count",
                                      "file": "docs/benchmarks/run-a/steps.json",
                                      "pointer": "", "field": "match", "equals": True,
                                      "total": 4, "expect": 2})
    with pytest.raises(check_claims.ClaimError):
        check_claims.run_check(root, {"kind": "median", "values": [], "expect": 0})


def test_text_kind_needs_the_needle_in_the_artifact(tmp_path):
    root = _fixture(tmp_path)
    spec = {"kind": "text", "file": "docs/benchmarks/run-a/data.csv", "needle": "tc,2b"}
    assert check_claims.run_check(root, spec) is None
    spec["needle"] = "tc,9b,133.9"
    with pytest.raises(check_claims.ClaimError):
        check_claims.run_check(root, spec)



def _git_fixture(tmp_path, doc_number="1"):
    """A real two-commit repository, so the git kind is checked against git, not a mock."""
    root = str(tmp_path)

    def run(*args):
        subprocess.check_call(
            ["git", "-C", root, "-c", "user.email=t@example.invalid", "-c", "user.name=test"] + list(args),
            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    run("init", "-q")
    _write(root, "docs/DOC.md", "The fork is %s commits ahead." % doc_number)
    _write(root, "a.txt", "one\n")
    run("add", "docs/DOC.md", "a.txt")
    run("commit", "-qm", "one")
    run("tag", "v1")
    _write(root, "a.txt", "one\ntwo\nthree\n")
    _write(root, "b.txt", "x\n")
    run("add", "a.txt", "b.txt")
    run("commit", "-qm", "two")
    _write(root, "docs/claims/REGISTRY.json", json.dumps({"docs": ["docs/DOC.md"], "unclaimed": []}))
    claim = {
        "gate": "repo",
        "title": "fixture git gate",
        "measured": "2026-01-01",
        "commit": "HEAD",
        "command": "git rev-list --count v1..HEAD",
        "evidence": ["ref:v1"],
        "numbers": [{
            "id": "ahead", "display": doc_number + " commits", "quoted_in": ["docs/DOC.md"],
            "check": {"kind": "git", "op": "commits", "revs": ["v1", "HEAD"], "expect": 1},
        }],
    }
    _write(root, "docs/claims/repo.json", json.dumps(claim, indent=1))
    return root


def test_git_kind_recomputes_from_a_revision_range(tmp_path):
    root = _git_fixture(tmp_path)
    assert check_claims.run_check(root, {"kind": "git", "op": "commits", "revs": ["v1", "HEAD"]}) == 1.0
    assert check_claims.run_check(root, {"kind": "git", "op": "diffstat", "revs": ["v1", "HEAD"],
                                         "field": "files"}) == 2.0
    assert check_claims.run_check(root, {"kind": "git", "op": "diffstat", "revs": ["v1", "HEAD"],
                                         "field": "insertions"}) == 3.0
    assert check_claims.run_check(root, {"kind": "git", "op": "diffstat", "revs": ["v1", "HEAD"],
                                         "field": "deletions"}) == 0.0
    assert check_claims.run_check(root, {"kind": "git", "op": "treefiles", "rev": "HEAD",
                                         "path": ".", "match": "*.txt"}) == 2.0
    assert check_claims.run_check(root, {"kind": "git", "op": "deleted", "revs": ["v1", "HEAD"]}) == 0.0


def test_a_git_claim_passes_and_a_wrong_expectation_fails(tmp_path):
    root = _git_fixture(tmp_path)
    assert _problems(root) == []
    claim_path = os.path.join(root, "docs", "claims", "repo.json")
    claim = json.load(open(claim_path, encoding="utf-8"))
    claim["numbers"][0]["check"]["expect"] = 2
    _write(root, "docs/claims/repo.json", json.dumps(claim, indent=1))
    problems = _problems(root)
    assert any("artifact says" in p for p in problems), problems


def test_ref_evidence_must_resolve_to_a_commit(tmp_path):
    root = _git_fixture(tmp_path)
    claim_path = os.path.join(root, "docs", "claims", "repo.json")
    claim = json.load(open(claim_path, encoding="utf-8"))
    claim["evidence"] = ["ref:nope-not-a-tag"]
    _write(root, "docs/claims/repo.json", json.dumps(claim, indent=1))
    problems = _problems(root)
    assert any("does not resolve to a commit" in p for p in problems), problems


def _pr_fixture(tmp_path):
    """A repository with a pr/* branch, so the exclusion and paths ops are checked against git."""
    root = _git_fixture(tmp_path)

    def run(*args):
        subprocess.check_call(
            ["git", "-C", root, "-c", "user.email=t@example.invalid", "-c", "user.name=test"] + list(args),
            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    run("branch", "pr/one")
    _write(root, "c.txt", "y\n")
    run("add", "c.txt")
    run("commit", "-qm", "three")
    return root


def test_commits_can_exclude_the_refs_a_pull_request_already_proposes(tmp_path):
    root = _pr_fixture(tmp_path)
    assert check_claims.run_check(root, {"kind": "git", "op": "commits", "revs": ["v1", "HEAD"]}) == 2.0
    assert check_claims.run_check(root, {"kind": "git", "op": "commits", "revs": ["v1", "HEAD"],
                                        "exclude_glob": "refs/heads/pr/*"}) == 1.0


def test_paths_separates_the_unproposed_gap_from_the_pr_footprint(tmp_path):
    root = _pr_fixture(tmp_path)
    spec = {"kind": "git", "op": "paths", "revs": ["v1", "HEAD"], "exclude_glob": "refs/heads/pr/*"}
    assert check_claims.run_check(root, spec) == 1.0                        # c.txt is the only gap
    assert check_claims.run_check(root, dict(spec, field="union")) == 2.0   # a.txt and b.txt
    with pytest.raises(check_claims.ClaimError):
        check_claims.run_check(root, dict(spec, field="everything"))


def _same_rows_artifact(path):
    """A minimal replayed artifact: 3 rounds, 4-d rows, drafts and replayed drafts hand-picked."""
    import numpy as np

    ids, toks = [7, 8], [10, 20, 30, 40]
    # round r drafts from base len(ids)+1+r; at[3]=20, at[4]=30, at[5]=40 (tokens[1..])
    arc = [[20, 30, 40, 99], [30, 40, 99, 99], [40, 99, 98, 97]]
    drafts = [arc[0], [20, 30, 99, 99], arc[2]]                      # round 1 differs
    np.savez(str(path), allow_pickle=False,
             meta_json=np.array("{}"),
             ids_0=np.asarray(ids, dtype=np.int64),
             tokens_0=np.asarray(toks, dtype=np.int64),
             drafts_0=np.asarray(drafts, dtype=np.int64),
             arc_drafts_0=np.asarray(arc, dtype=np.int64),
             rowvec_0=np.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
             arc_row0_0=np.asarray([[1.0, 4.0], [3.0, 4.0], [5.0, 6.0]]))
    return str(path)


def test_npz_check_rederives_counts_and_the_row_gap(tmp_path):
    """The npz kind scores an artifact itself: identity against the recorded drafts, accept against
    the model's own tokens on the `score_drafts` positions, and the gap from the stored row vectors."""
    _same_rows_artifact(tmp_path / "gate.npz")          # writes the artifact the claim spec reads below
    root = str(tmp_path)

    def run(op, expect):
        return check_claims.run_check(root, {"kind": "npz", "file": "gate.npz", "op": op,
                                             "expect": expect})

    # round r drafts from base len(ids)+1+r: r0 offers positions 3..5 (at[6] does not exist)
    assert run("accept", "6/6") == "6/6"
    assert run("identity", "2/3") == "2/3"
    assert run("max_rowvec_gap", 2.0) == 2.0

    with pytest.raises(check_claims.ClaimError):
        check_claims.run_check(root, {"kind": "npz", "file": "gate.npz", "op": "nonsense"})
    with pytest.raises(check_claims.ClaimError):
        check_claims.run_check(root, {"kind": "npz", "file": "nope.npz", "op": "identity"})


def test_npz_check_refuses_an_artifact_that_was_never_replayed(tmp_path):
    """A recording has `drafts` but no `arc_*`: the checker must say so, not score zero rounds."""
    import numpy as np

    path = str(tmp_path / "rows.npz")
    np.savez(path, allow_pickle=False, meta_json=np.array("{}"),
             ids_0=np.asarray([7, 8], dtype=np.int64),
             tokens_0=np.asarray([10, 20, 30, 40], dtype=np.int64),
             drafts_0=np.asarray([[10, 99, 99, 99], [20, 30, 99, 99], [30, 40, 99, 97]],
                                 dtype=np.int64))
    with pytest.raises(check_claims.ClaimError) as exc:
        check_claims.run_check(str(tmp_path), {"kind": "npz", "file": "rows.npz",
                                               "op": "identity", "expect": "0/3"})
    assert "never replayed" in str(exc.value)


def test_the_tracked_mtp_gate_artifacts_rederive_the_published_numbers():
    """The page's six figures come from the two committed .npz files, not from prose."""
    page = "docs/benchmarks/2026-11-28-i7-8086k-arc-a770-mtp-gate"

    def run(arm, op, expect):
        return check_claims.run_check(ROOT, {"kind": "npz", "file": "%s/%s.npz" % (page, arm),
                                             "op": op, "expect": expect})

    assert run("gate-q40", "identity", "45/45") == "45/45"
    assert run("gate-q40", "accept", "13/162") == "13/162"
    assert abs(run("gate-q40", "max_rowvec_gap", 2.098e-05) - 2.098e-05) <= 2.098e-05 * 0.002
    assert run("gate-i8", "identity", "16/45") == "16/45"
    assert run("gate-i8", "accept", "11/162") == "11/162"
    assert abs(run("gate-i8", "max_rowvec_gap", 3.020) - 3.020) <= 3.020 * 0.002


def test_pr_ref_globs_name_their_namespaces_and_do_not_match_local_branches(tmp_path):
    """A fresh clone without the remote PR refs fails loudly instead of silently counting zero."""
    root = tmp_path / "repo"
    root.mkdir()

    def git(*args):
        return subprocess.run(["git"] + list(args), cwd=root, check=True,
                              capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "claims@example.invalid")
    git("config", "user.name", "Claims Test")
    (root / "a.txt").write_text("a", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-q", "-m", "base")
    git("tag", "base")
    (root / "b.txt").write_text("b", encoding="utf-8")
    git("add", "b.txt")
    git("commit", "-q", "-m", "next")
    head = git("rev-parse", "HEAD")
    git("update-ref", "refs/remotes/myfork/pr/one", head)
    git("update-ref", "refs/tags/pr/one", head)
    git("update-ref", "refs/heads/pr/moving", head)
    globs = ["refs/remotes/myfork/pr/*", "refs/tags/pr/*"]
    assert check_claims._refs(str(root), globs) == ["refs/remotes/myfork/pr/one", "refs/tags/pr/one"]
    assert check_claims._git_value(str(root), {
        "op": "commits", "revs": ["base", "HEAD"], "exclude_globs": globs}) == 0
    with pytest.raises(check_claims.ClaimError, match="no refs match"):
        check_claims._refs(str(root), "refs/remotes/other/pr/*")
