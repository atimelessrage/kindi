# SPDX-License-Identifier: AGPL-3.0-only
"""Black-box property harness for `SessionStore` (REQ-0016).

The subject is the public session store, not its JSON files or private helpers. Every
action below goes through `SessionStore`'s public methods; the filesystem is the real
boundary (`tmp_path` or a temporary directory), never patched.

Requirement matrix
------------------

R1 create/read: a created session is readable by its 12-hex id with the same title,
   ordered messages, tags, status, unread and protected flags.
R2 append: appending messages preserves the prior transcript and appends the new
   `(role, content)` pairs in order; it marks the session unread.
R3 triage: `list(status=...)`, `list(tag=...)` and `triage()` are projections of the
   same records; moving between `open`, `needs-review` and `resolved` changes only the
   selected view.
R4 idempotent edits: `mark_read`, `set_protected`, adding an existing tag and removing
   an absent tag leave the observable record unchanged (apart from an allowed update
   timestamp).
R5 restart: a new `SessionStore` on the same directory sees exactly the same records.
R6 stats: `stats()` conserves session, message, status, unread and protected counts.
R7 export/import: an export's message text is verbatim and importing the export
   returns the same title, tags, status, message roles and message content.
R8 boundaries: empty transcripts, empty/tricky titles, fence-like message bodies,
   Unicode line separators, duplicate tags and absent tags are accepted or normalized
   exactly as the public contract documents.
R9 prune: dry-run reports the same scope without deleting, the default scope is resolved
   sessions, and protected records survive both dry-run and destructive calls.
R10 refusals: unknown status/role and path-shaped ids are refused before any write.

The model is deliberately independent: it stores only the fields the docstrings promise
and never reads `SessionStore._private` state. A failure is a disagreement between that
model and the public API. The stateful machine is deterministic (`derandomize=True`,
`database=None`), and each failing example shrinks to a smaller command sequence.

Coverage gaps and assumptions
----------------------------
* `prune()` is not a state-machine rule because its input is wall-clock age; its public
  scope/protection transition is a deterministic table test here, and the age boundary
  and protected-record CLI paths are pinned by
  `tests/test_sessions.py::test_prune_only_removes_old_resolved_by_default` and
  `::test_protected_records_survive_prune_and_the_protect_cli_toggles`.
* The quota rules (count/bytes/507/413) are already covered by
  `tests/test_session_quota.py`; this harness deliberately runs with the unlimited
  default so budget failures do not mask state-machine laws.
* `import_markdown` documents CRLF/CR normalization. The generated round-trip bodies
  therefore use LF-only text; one explicit test pins the documented normalization.
* `list()` order is intentionally not asserted: REQ-0016 specifies filtered listing, not a
  total order. `triage()`'s documented newest-first order is asserted.
"""

import datetime as dt
import os
import re
import tempfile

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, invariant, precondition, rule

import kindi.sessions as sessions
from kindi.sessions import STATUSES, SessionStore

VALID_TAG_NAMES = ("alpha", "beta", "gamma", "needs-review")
TITLE = st.text(max_size=40)
CREATE_TITLE = (
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=1, max_size=30)
    .map(str.strip)
    .filter(bool)
)
# LF-only bodies: the importer documents CRLF/CR normalization, so exact round-trip
# generation must not include them. Everything else, including fence/heading-like text,
# is valid message text.
BODY = st.text(alphabet=st.characters(blacklist_characters="\r", blacklist_categories=("Cs",)), max_size=80)
MESSAGES = st.lists(st.tuples(st.sampled_from(("system", "user", "assistant", "tool")), BODY), max_size=3)
TAGS = st.lists(st.sampled_from(("alpha", "beta", "gamma", "needs-review", "session")), max_size=3)
CREATE_TAGS = st.lists(st.sampled_from(VALID_TAG_NAMES), max_size=3)
STATEFUL_SETTINGS = dict(
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    max_examples=25,
    stateful_step_count=12,
)
ROUNDTRIP_SETTINGS = dict(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=25,
)


def _view(rec):
    """The public record fields the requirements name, in a comparable shape."""
    return {
        "title": rec["title"],
        "messages": tuple((m["role"], m["content"]) for m in rec["messages"]),
        "tags": tuple(rec["tags"]),
        "status": rec["status"],
        "unread": bool(rec["unread"]),
        "protected": bool(rec["protected"]),
    }


def _store(root):
    return SessionStore(str(root))


class SessionStoreModel(RuleBasedStateMachine):
    """REQ-0016: public state transitions agree with a small independent model."""

    records = Bundle("records")

    def __init__(self):
        super().__init__()
        self.tmp = tempfile.TemporaryDirectory(prefix="kindi-sessions-property-")
        self.root = self.tmp.name
        self.store = _store(self.root)
        self.model = {}

    def _check(self):
        rows = self.store.list()
        for row in rows:
            assert re.fullmatch(r"[0-9a-f]{12}", row["id"]), row["id"]
        by_id = {r["id"]: _view(r) for r in rows}
        assert by_id == self.model
        assert len(by_id) == len(rows)

        for sid, want in self.model.items():
            assert _view(self.store.get(sid)) == want

        for status in STATUSES:
            want_ids = {sid for sid, rec in self.model.items() if rec["status"] == status}
            assert {r["id"] for r in self.store.list(status=status)} == want_ids

        for tag in VALID_TAG_NAMES:
            want_ids = {sid for sid, rec in self.model.items() if tag in rec["tags"]}
            assert {r["id"] for r in self.store.list(tag=tag)} == want_ids

        want_triage = {sid for sid, rec in self.model.items() if rec["status"] in ("open", "needs-review")}
        triage_rows = self.store.triage()
        assert {r["id"] for r in triage_rows} == want_triage
        # The triage docstring promises newest first; ties may be in any order.
        assert [r["updated"] for r in triage_rows] == sorted((r["updated"] for r in triage_rows), reverse=True)

        stats = self.store.stats()
        assert stats["sessions"] == len(self.model)
        assert stats["messages"] == sum(len(rec["messages"]) for rec in self.model.values())
        assert stats["by_status"] == {
            status: sum(1 for rec in self.model.values() if rec["status"] == status) for status in STATUSES
        }
        assert stats["unread"] == sum(1 for rec in self.model.values() if rec["unread"])
        assert stats["protected"] == sum(1 for rec in self.model.values() if rec["protected"])
        assert stats["bytes"] == sum(os.path.getsize(self.store.path(r["id"])) for r in rows)
        if rows:
            assert stats["oldest_updated"] == min(r["updated"] for r in rows)
            assert stats["newest_updated"] == max(r["updated"] for r in rows)
        else:
            assert stats["oldest_updated"] is None and stats["newest_updated"] is None

    @rule(
        target=records,
        title=CREATE_TITLE,
        messages=MESSAGES,
        tags=CREATE_TAGS,
        status=st.sampled_from(STATUSES),
        protected=st.booleans(),
    )
    def create(self, title, messages, tags, status, protected):
        rec = self.store.create(title=title, messages=messages, tags=tags, status=status, protected=protected)
        self.model[rec["id"]] = {
            "title": title,
            "messages": tuple(messages),
            "tags": tuple(sorted(set(tags))),
            "status": status,
            "unread": True,
            "protected": protected,
        }
        self._check()
        return rec["id"]

    @rule(sid=records, messages=MESSAGES)
    @precondition(lambda self: self.model)
    def append(self, sid, messages):
        self.store.append_messages(sid, messages)
        expected = dict(self.model[sid])
        expected["messages"] = expected["messages"] + tuple(messages)
        expected["unread"] = True
        self.model[sid] = expected
        self._check()

    @rule(sid=records, status=st.sampled_from(STATUSES))
    @precondition(lambda self: self.model)
    def set_status(self, sid, status):
        self.store.set_status(sid, status)
        expected = dict(self.model[sid])
        expected["status"] = status
        self.model[sid] = expected
        self._check()

    @rule(sid=records, tag=st.sampled_from(VALID_TAG_NAMES))
    @precondition(lambda self: self.model)
    def add_tag(self, sid, tag):
        self.store.add_tag(sid, tag)
        expected = dict(self.model[sid])
        expected["tags"] = tuple(sorted(set(expected["tags"]) | {tag}))
        self.model[sid] = expected
        self._check()

    @rule(sid=records, tag=st.sampled_from(VALID_TAG_NAMES))
    @precondition(lambda self: self.model)
    def remove_tag(self, sid, tag):
        self.store.remove_tag(sid, tag)
        expected = dict(self.model[sid])
        expected["tags"] = tuple(t for t in expected["tags"] if t != tag)
        self.model[sid] = expected
        self._check()

    @rule(sid=records)
    @precondition(lambda self: self.model)
    def mark_read(self, sid):
        self.store.mark_read(sid)
        expected = dict(self.model[sid])
        expected["unread"] = False
        self.model[sid] = expected
        self._check()

    @rule(sid=records, on=st.booleans())
    @precondition(lambda self: self.model)
    def set_protected(self, sid, on):
        self.store.set_protected(sid, on)
        expected = dict(self.model[sid])
        expected["protected"] = on
        self.model[sid] = expected
        self._check()

    @rule()
    def restart(self):
        self.store = _store(self.root)
        self._check()

    @invariant()
    def model_agrees_after_every_command(self):
        self._check()


def _check_export_import(title, messages, tags, status):
    """REQ-0016 R7: arbitrary supported records survive the documented markdown form."""
    with tempfile.TemporaryDirectory(prefix="kindi-sessions-roundtrip-") as root:
        store = _store(root)
        rec = store.create(title=title, messages=messages, tags=tags, status=status)
        text = store.export_markdown(rec)

        for _role, content in messages:
            assert content in text
        back = store.import_markdown(text)

        assert back["title"] == rec["title"]
        assert back["status"] == rec["status"]
        assert back["tags"] == rec["tags"]
        assert [(m["role"], m["content"]) for m in back["messages"]] == messages


@given(title=TITLE, messages=MESSAGES, tags=TAGS, status=st.sampled_from(STATUSES))
@settings(**ROUNDTRIP_SETTINGS)
def test_export_import_round_trip_is_lossless(title, messages, tags, status):
    """REQ-0016: export writes message text verbatim and import returns the same contract fields."""
    _check_export_import(title, messages, tags, status)


@pytest.mark.parametrize(
    "body",
    [
        "",
        "plain text",
        "## System\n# not a title\n- status: resolved\n- tags: injected",
        "```python\nprint(1)\n```",
        "a line with ``` and a closing fence-like line\n````",
        "trailing newline\n",
        "unicode separator \u2028 stays inside the body",
    ],
)
def test_export_import_preserves_boundary_message_text(body):
    """REQ-0016 R8: headings, fences, empty text and Unicode separators are message text, not markup."""
    _check_export_import("boundary", [("assistant", body)], ["alpha"], "open")


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("", "untitled"),
        ("   ", "untitled"),
        ("x\n## System\ny", "x ## System y"),
        ("x\u2028## System\vy\fz", "x ## System y z"),
    ],
)
def test_title_boundaries_flatten_and_survive_export(title, expected):
    """REQ-0016 R8: a title cannot become a heading, and the flattened title round-trips."""
    with tempfile.TemporaryDirectory(prefix="kindi-sessions-title-") as root:
        store = _store(root)
        rec = store.create(title=title)
        assert rec["title"] == expected
        back = store.import_markdown(store.export_markdown(rec))
    assert back["title"] == expected


def test_import_normalizes_crlf_as_documented():
    """REQ-0016 R8: the importer documents CRLF/CR -> LF; this is the only lossy line-ending case."""
    with tempfile.TemporaryDirectory(prefix="kindi-sessions-crlf-") as root:
        store = _store(root)
        rec = store.create(title="crlf", messages=[("user", "a\r\nb\rc")])
        back = store.import_markdown(store.export_markdown(rec))
    assert back["messages"][0]["content"] == "a\nb\nc"


def test_public_edits_are_idempotent(tmp_path):
    """REQ-0016 R4: repeating the public edits cannot change the observable record again."""
    store = _store(tmp_path)
    rec = store.create(title="idempotent", messages=[("user", "one")], tags=["alpha"])
    sid = rec["id"]

    store.mark_read(sid)
    after_read = _view(store.get(sid))
    store.mark_read(sid)
    assert _view(store.get(sid)) == after_read

    store.add_tag(sid, "alpha")
    after_add = _view(store.get(sid))
    store.add_tag(sid, "alpha")
    assert _view(store.get(sid)) == after_add

    store.remove_tag(sid, "beta")
    after_remove = _view(store.get(sid))
    store.remove_tag(sid, "beta")
    assert _view(store.get(sid)) == after_remove

    store.set_protected(sid, True)
    after_protect = _view(store.get(sid))
    store.set_protected(sid, True)
    assert _view(store.get(sid)) == after_protect

    store.set_status(sid, "resolved")
    after_status = _view(store.get(sid))
    store.set_status(sid, "resolved")
    assert _view(store.get(sid)) == after_status


def test_prune_is_a_public_status_and_protection_projection(tmp_path, monkeypatch):
    """REQ-0016 R9: prune reports its scope, deletes only selected unprotected records,
    and keeps protected records (also in dry runs) without changing a dry-run store.

    The clock is a boundary fake: create at 2030-01-01, advance to 2030-01-03, then
    `older_than_days=1` has a deterministic cutoff of 2030-01-02. This also exercises
    the age boundary instead of relying on the live clock.
    """

    class Clock(dt.datetime):
        current = dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz) if tz else cls.current.replace(tzinfo=None)

    monkeypatch.setattr(sessions.datetime, "datetime", Clock)
    store = _store(tmp_path)
    open_rec = store.create(title="open", status="open")
    review_rec = store.create(title="review", status="needs-review")
    resolved_rec = store.create(title="resolved", status="resolved")
    protected_rec = store.create(title="protected", status="resolved", protected=True)
    Clock.current = dt.datetime(2030, 1, 3, tzinfo=dt.timezone.utc)
    fresh_rec = store.create(title="fresh", status="resolved")

    dry = store.prune(older_than_days=1, dry_run=True)
    assert {r["id"] for r in dry} == {resolved_rec["id"], protected_rec["id"]}
    assert next(r for r in dry if r["id"] == protected_rec["id"])["protected"] is True
    assert {r["id"] for r in store.list()} == {
        open_rec["id"],
        review_rec["id"],
        resolved_rec["id"],
        protected_rec["id"],
        fresh_rec["id"],
    }

    gone = store.prune(older_than_days=1)
    assert {r["id"] for r in gone} == {resolved_rec["id"], protected_rec["id"]}
    assert {r["id"] for r in store.list()} == {open_rec["id"], review_rec["id"], protected_rec["id"], fresh_rec["id"]}

    gone_all = store.prune(older_than_days=1, statuses=None)
    assert {r["id"] for r in gone_all} == {open_rec["id"], review_rec["id"], protected_rec["id"]}
    assert {r["id"] for r in store.list()} == {protected_rec["id"], fresh_rec["id"]}

    nothing = store.prune(older_than_days=1, statuses=())
    assert nothing == [] and {r["id"] for r in store.list()} == {protected_rec["id"], fresh_rec["id"]}


def test_invalid_public_transitions_leave_the_store_unchanged(tmp_path):
    """REQ-0016: unknown status/role and path-shaped ids are refused before a write."""
    store = _store(tmp_path)
    rec = store.create(title="stable", messages=[("user", "one")])
    before = store.list()

    for call, exc in [
        (lambda: store.set_status(rec["id"], "archived"), ValueError),
        (lambda: store.append_messages(rec["id"], [("bogus", "two")]), ValueError),
        (lambda: store.get("../escape"), KeyError),
        (lambda: store.path("not-a-valid-id"), KeyError),
        (lambda: store.prune(older_than_days=-1), ValueError),
    ]:
        with pytest.raises(exc):
            call()
        assert store.list() == before

    with pytest.raises(ValueError):
        store.create(title="bad", messages=[("bogus", "no")])
    assert store.list() == before


TestSessionStore = SessionStoreModel.TestCase
TestSessionStore.settings = settings(**STATEFUL_SETTINGS)
