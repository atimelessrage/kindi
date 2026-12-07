# SPDX-License-Identifier: AGPL-3.0-only
"""Session-store budgets: count and byte caps at the one write boundary (REQ-0016 / HIF-5).

The 2026-12-06 review left session storage unbounded: `POST /sessions` and `kindi chat`
could add one JSON file per request until the disk filled. These tests pin the policy
that closes it:

* `0` means unlimited, so an existing installation keeps today's behaviour;
* every accepted record remains readable, and neither the file count nor the stored
  bytes may exceed a positive cap;
* a refused write leaves no file, no temp file and no changed record behind;
* a record that shrinks (for example removing a tag) is allowed when the store is
  already at its byte cap, because it cannot grow the store.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from kindi import sessions


def _store(root, max_sessions=0, max_bytes=0):
    return sessions.SessionStore(str(root), max_sessions=max_sessions, max_bytes=max_bytes)


def _bytes(root):
    return sum(os.path.getsize(os.path.join(str(root), name))
               for name in os.listdir(str(root)) if name.endswith(".json"))


def _quota_status(exc):
    return getattr(exc, "status", None)


def test_from_config_reads_the_state_directory_and_mib_budget(tmp_path):
    """CLI and server share one constructor, so the unit conversion cannot drift."""
    store = sessions.SessionStore.from_config(
        {"state_dir": str(tmp_path), "session_max": 2, "session_disk_mb": 3})
    assert store.root == os.path.abspath(str(tmp_path / "sessions"))
    assert store.max_sessions == 2
    assert store.max_bytes == 3 * 2 ** 20


def test_from_config_falls_back_to_the_default_state_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    store = sessions.SessionStore.from_config({})
    assert store.root == os.path.abspath(str(tmp_path / ".kindi" / "sessions"))


def test_zero_budgets_keep_the_store_unlimited(tmp_path):
    """An existing installation that sets neither key must not change behaviour."""
    st_ = _store(tmp_path)
    for i in range(12):
        st_.create(title="session %d" % i)
    assert len(st_.list()) == 12


def test_a_count_budget_refuses_the_next_create_and_writes_nothing(tmp_path):
    store = _store(tmp_path, max_sessions=2)
    first = store.create(title="one")
    second = store.create(title="two")

    with pytest.raises(ValueError, match="session store is full") as caught:
        store.create(title="three")

    assert _quota_status(caught.value) == 507
    assert {r["id"] for r in store.list()} == {second["id"], first["id"]}
    assert not [name for name in os.listdir(str(tmp_path)) if ".tmp" in name]


def test_a_count_budget_is_seen_by_a_second_store_on_the_same_root(tmp_path):
    """The cap is a property of the directory, not of one Python object."""
    first = _store(tmp_path, max_sessions=1)
    rec = first.create(title="one")
    other = _store(tmp_path, max_sessions=1)

    with pytest.raises(ValueError, match="session store is full") as caught:
        other.create(title="two")

    assert _quota_status(caught.value) == 507
    assert [r["id"] for r in other.list()] == [rec["id"]]


def test_two_processes_cannot_both_take_the_last_count_slot(tmp_path):
    """The count check and the save are one locked transaction, not a check-then-write race."""
    root = str(tmp_path / "sessions")
    script = (
        "import sys\n"
        "from kindi.sessions import SessionQuotaExceeded, SessionStore\n"
        "try:\n"
        "    SessionStore(sys.argv[1], max_sessions=1).create(title=sys.argv[2])\n"
        "    print('created')\n"
        "except SessionQuotaExceeded as exc:\n"
        "    print('quota %d' % exc.status)\n"
    )
    project = str(Path(__file__).resolve().parents[1])
    procs = [subprocess.Popen([sys.executable, "-c", script, root, title], cwd=project,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for title in ("process one", "process two")]
    results = []
    for proc in procs:
        out, err = proc.communicate(timeout=30)
        assert proc.returncode == 0, err
        results.append(out.strip())

    assert sorted(results) == ["created", "quota 507"], results
    assert len(_store(tmp_path / "sessions", max_sessions=1).list()) == 1


def test_one_session_larger_than_the_whole_byte_budget_is_413(tmp_path):
    store = _store(tmp_path, max_bytes=400)
    with pytest.raises(ValueError, match="session_disk_mb") as caught:
        store.create(title="too big", messages=[("user", "x" * 2000)])

    assert _quota_status(caught.value) == 413
    assert store.list() == []
    assert _bytes(tmp_path) == 0


def test_a_byte_budget_refuses_a_write_that_would_grow_the_store(tmp_path):
    store = _store(tmp_path, max_bytes=1400)
    first = store.create(title="one", messages=[("user", "x" * 500)])
    used = _bytes(tmp_path)
    assert used <= 1400

    with pytest.raises(ValueError, match="session store is full") as caught:
        store.create(title="two", messages=[("user", "y" * 500)])

    assert _quota_status(caught.value) == 507
    assert [r["id"] for r in store.list()] == [first["id"]]
    assert _bytes(tmp_path) == used


def test_a_shrinking_update_is_allowed_when_the_store_is_at_its_byte_budget(tmp_path):
    seed = _store(tmp_path)
    rec = seed.create(title="one", messages=[("user", "x" * 500)],
                      tags=["a-very-long-tag-name"])
    used = os.path.getsize(seed.path(rec["id"]))
    store = _store(tmp_path, max_bytes=used)

    store.remove_tag(rec["id"], "a-very-long-tag-name")

    assert store.get(rec["id"])["tags"] == []
    assert _bytes(tmp_path) <= used


def test_a_shrinking_update_is_allowed_even_when_the_record_already_exceeds_the_budget(tmp_path):
    """A lowered budget must not trap an existing record: shrinking is always safe."""
    seed = _store(tmp_path)
    rec = seed.create(title="one", messages=[("user", "x" * 500)],
                      tags=["a-very-long-tag-name"])
    used = os.path.getsize(seed.path(rec["id"]))
    cap = used - 5
    store = _store(tmp_path, max_bytes=cap)
    assert used > cap

    store.remove_tag(rec["id"], "a-very-long-tag-name")

    assert store.get(rec["id"])["tags"] == []
    assert os.path.getsize(seed.path(rec["id"])) <= cap


def test_a_failed_create_leaves_no_temporary_file(tmp_path):
    store = _store(tmp_path, max_bytes=1400)
    store.create(title="one", messages=[("user", "x" * 500)])
    with pytest.raises(ValueError):
        store.create(title="two", messages=[("user", "y" * 500)])
    assert not [name for name in os.listdir(str(tmp_path)) if ".tmp" in name]


def test_a_crash_left_temp_file_counts_toward_the_byte_budget(tmp_path):
    """A killed writer's temp file still occupies disk, so it cannot be a free unbudgeted write."""
    store = _store(tmp_path, max_bytes=500)
    stale = tmp_path / "old.json.deadbeef.tmp"
    stale.write_text("x" * 450, encoding="utf-8")

    with pytest.raises(ValueError, match="session store is full") as caught:
        store.create(title="new")

    assert _quota_status(caught.value) == 507
    assert store.list() == []


def test_an_append_that_would_grow_a_full_store_is_refused_without_changing_it(tmp_path):
    """The cap lives at the one write boundary, so appends are bounded too, not only creates."""
    seed = _store(tmp_path)
    rec = seed.create(title="one", messages=[("user", "x" * 300)])
    other = seed.create(title="two", messages=[("user", "z" * 300)])
    one_size = os.path.getsize(seed.path(rec["id"]))
    # Room for a small append to this record, but not for both records under the cap.
    store = _store(tmp_path, max_bytes=one_size + 260)
    before = store.get(rec["id"])

    with pytest.raises(ValueError, match="session store is full") as caught:
        store.append_messages(rec["id"], [("user", "y" * 20)])

    assert _quota_status(caught.value) == 507
    assert store.get(rec["id"]) == before
    assert store.get(other["id"]) == other
    assert not [name for name in os.listdir(str(tmp_path)) if ".tmp" in name]


def test_a_negative_budget_is_refused_at_construction(tmp_path):
    for kwargs in ({"max_sessions": -1}, {"max_bytes": -1}):
        with pytest.raises(ValueError, match="non-negative"):
            sessions.SessionStore(str(tmp_path / "s"), **kwargs)


@given(
    max_sessions=st.integers(min_value=0, max_value=3),
    max_bytes=st.integers(min_value=0, max_value=2600),
    payloads=st.lists(st.integers(min_value=0, max_value=900), min_size=0, max_size=8),
)
@settings(max_examples=40, deadline=None, database=None)
def test_every_accepted_create_stays_inside_the_budget(max_sessions, max_bytes, payloads):
    """After any sequence of creates, count and bytes never exceed positive caps.

    This is the external invariant, not a mirror of the check: the test measures the
    files with `os.path.getsize`, and each accepted record must still round-trip.
    """
    root = tempfile.mkdtemp(prefix="kindi-session-quota-")
    try:
        store = _store(root, max_sessions=max_sessions, max_bytes=max_bytes)
        accepted = []
        for i, size in enumerate(payloads):
            try:
                rec = store.create(title="s%d" % i, messages=[("user", "x" * size)])
            except ValueError as exc:
                assert _quota_status(exc) in (413, 507)
                continue
            accepted.append((rec["id"], size))
            assert store.get(rec["id"])["messages"][0]["content"] == "x" * size
        assert len(store.list()) == len(accepted)
        if max_sessions:
            assert len(accepted) <= max_sessions
        if max_bytes:
            assert _bytes(root) <= max_bytes
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_the_server_maps_a_full_store_to_507(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from kindi import server

    class FakeEngine(object):
        ctx = 4096

    class FakeKindi(object):
        cp = None
        supports_logprobs = False

        def __init__(self):
            self.eng = FakeEngine()
            self.busy = {"active": False, "phase": "", "prompt_tokens": 0, "cached": 0,
                         "read": 0, "generated": 0, "started": 0.0}
            self.stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0,
                          "completion_tokens": 0}
            self.t0 = 0.0

        def head_active(self):
            return "exact"

        def after_turn(self, locked=False):
            return None

        def drafting(self):
            return {"enabled": False, "method": None, "drafter": None, "last": None}

        def progress(self):
            return None

    state = tmp_path / "state"
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: FakeKindi())
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": "",
                             "state_dir": str(state), "session_max": 1},
                            log=lambda *a: None)
    with TestClient(app) as client:
        first = client.post("/sessions", json={"title": "one"})
        second = client.post("/sessions", json={"title": "two"})
        listing = client.get("/sessions")

    assert first.status_code == 201, first.text
    assert second.status_code == 507, second.text
    assert second.json()["error"]["type"] == "insufficient_storage"
    assert [s["title"] for s in listing.json()["sessions"]] == ["one"]


def test_the_server_maps_an_oversized_session_to_413(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from kindi import server

    class FakeEngine(object):
        ctx = 4096

    class FakeKindi(object):
        cp = None
        supports_logprobs = False

        def __init__(self):
            self.eng = FakeEngine()
            self.busy = {"active": False, "phase": "", "prompt_tokens": 0, "cached": 0,
                         "read": 0, "generated": 0, "started": 0.0}
            self.stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0,
                          "completion_tokens": 0}
            self.t0 = 0.0

        def head_active(self):
            return "exact"

        def after_turn(self, locked=False):
            return None

        def drafting(self):
            return {"enabled": False, "method": None, "drafter": None, "last": None}

        def progress(self):
            return None

    state = tmp_path / "state"
    monkeypatch.setattr(server, "_make_engine", lambda cfg, log: FakeKindi())
    app = server.create_app({"model_name": "bonsai2-2b", "api_key": "",
                             "state_dir": str(state), "session_disk_mb": 1},
                            log=lambda *a: None)
    with TestClient(app) as client:
        r = client.post("/sessions", json={"title": "big",
                                            "messages": [{"role": "user", "content": "x" * (2 * 2 ** 20)}]})
        listing = client.get("/sessions")

    assert r.status_code == 413, r.text
    assert r.json()["error"]["type"] == "request_too_large"
    assert listing.json() == {"sessions": []}
