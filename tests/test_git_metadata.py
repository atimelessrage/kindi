# SPDX-License-Identifier: AGPL-3.0-only
"""Every commit Git will ever push must carry its author and committer headers.

Git's porcelain fills in an empty identity when a commit object has no ``author``/``committer``
line (``git log`` shows ``|||``), so such a commit can live on a branch for weeks and pass
``git fsck`` without ``--strict`` - and then the first push fails, because the receiving side runs
``index-pack --strict`` and answers ``missingAuthor`` (GitHub reports it as HTTP 500). Eighteen
such commits were built by a script that ran ``git commit-tree`` with no identity configured, and
they blocked the 2026-11-29 push of this branch until the range was rebuilt with the canonical
``Kindi Maintainers <noreply@kindi.invalid>`` identity and identical trees.

The check runs over the commits reachable from HEAD, so an unpublished commit is caught locally,
before a push. The local-config identity is checked too: an empty ``user.name``/``user.email`` is
exactly the state that produces these objects.
"""
import subprocess

import pytest

FIELDS = ("%H", "%an", "%ae", "%cn", "%ce")


def _git(*args):
    out = subprocess.run(["git"] + list(args), capture_output=True, text=True, timeout=120)
    return out.returncode, out.stdout


def offenders(rows):
    """Rows from ``git log --format=%H|%an|%ae|%cn|%ce`` that have no identity."""
    bad = []
    for row in rows:
        sha, an, ae, cn, ce = row.split("|")
        if not (an and ae and cn and ce):
            bad.append(sha)
    return bad


def test_the_parser_flags_a_commit_without_an_author():
    """The check must fail on the shape the repair removed, not only on today's history."""
    good = "a" * 40 + "|Kindi Maintainers|noreply@kindi.invalid|Kindi Maintainers|noreply@kindi.invalid"
    bad = "b" * 40 + "||||"
    assert offenders([good]) == []
    assert offenders([good, bad]) == ["b" * 40]


def test_every_reachable_commit_has_an_author_and_committer():
    rc, _ = _git("rev-parse", "--git-dir")
    if rc != 0:
        pytest.skip("not a git checkout")
    rc, out = _git("log", "HEAD", "--format=" + "|".join(FIELDS))
    assert rc == 0 and out.strip(), "git log produced no commits"
    rows = out.strip().splitlines()
    assert len(rows) > 100, "only %d commits scanned; the range check did not run" % len(rows)
    bad = offenders(rows)
    assert not bad, ("%d commit(s) have no author/committer header, which fails a strict "
                     "index-pack on push (see this module's docstring): %s"
                     % (len(bad), ", ".join(bad[:5])))


def test_the_repository_has_an_identity_to_build_commits_with():
    rc, _ = _git("rev-parse", "--git-dir")
    if rc != 0:
        pytest.skip("not a git checkout")
    rc, name = _git("config", "user.name")
    rc2, email = _git("config", "user.email")
    assert rc == 0 and name.strip(), "git config user.name is unset: commit-tree writes a header-less commit"
    assert rc2 == 0 and email.strip(), "git config user.email is unset: commit-tree writes a header-less commit"
