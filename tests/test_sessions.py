# SPDX-License-Identifier: AGPL-3.0-only
"""Chat session store: record, triage, tags, raw-markdown export/import."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from kindi.sessions import SessionStore, session_id_message_hash, slug


def test_record_list_and_get(tmp_path):
    st = SessionStore(str(tmp_path / "sessions"))
    rec = st.create(title="Hello world", messages=[("user", "hi"), ("assistant", "hello")])
    assert st.get(rec["id"])["messages"][0]["content"] == "hi"
    assert [r["id"] for r in st.list()] == [rec["id"]]


def test_a_crash_left_write_temp_is_reclaimed_before_it_consumes_the_quota(tmp_path):
    root = tmp_path / "sessions"
    root.mkdir()
    orphan = root / ("deadbeefcafe.json.%s.tmp" % ("a" * 8))
    orphan.write_bytes(b"x" * 4096)
    old = time.time() - 7200
    os.utime(orphan, (old, old))
    st = SessionStore(str(root), max_bytes=4096)
    st.create(title="fits after reclaim", messages=[("user", "hello")])
    assert not orphan.exists()


def test_a_fresh_temp_is_not_stolen_from_another_writer(tmp_path):
    root = tmp_path / "sessions"
    root.mkdir()
    fresh = root / ("deadbeefcafe.json.%s.tmp" % ("b" * 8))
    fresh.write_bytes(b"x" * 3900)
    st = SessionStore(str(root), max_bytes=4096)
    with pytest.raises(ValueError, match="store is full"):
        st.create(title="blocked by a live temp", messages=[("user", "hello")])
    assert fresh.exists()


def test_a_quota_refusal_reclaims_an_old_temp_before_giving_up(tmp_path):
    root = tmp_path / "sessions"
    st = SessionStore(str(root), max_bytes=4096)
    orphan = root / ("deadbeefcafe.json.%s.tmp" % ("c" * 8))
    orphan.write_bytes(b"x" * 3900)
    old = time.time() - 7200
    os.utime(orphan, (old, old))
    rec = st.create(title="fits after reclaim", messages=[("user", "hello")])
    assert not orphan.exists()
    assert st.get(rec["id"])["title"] == "fits after reclaim"


def test_create_writes_the_whole_session_in_one_save(tmp_path, monkeypatch):
    st = SessionStore(str(tmp_path / "sessions"))
    saves = []
    real_save = st._save

    def count(rec):
        saves.append(len(rec["messages"]))
        return real_save(rec)

    monkeypatch.setattr(st, "_save", count)
    rec = st.create(title="one write", messages=[("user", "a"), ("assistant", "b"), ("user", "c")])
    assert saves == [3]
    assert [m["content"] for m in st.get(rec["id"])["messages"]] == ["a", "b", "c"]


def test_create_with_a_bad_role_leaves_no_session_file(tmp_path):
    st = SessionStore(str(tmp_path / "sessions"))
    with pytest.raises(ValueError, match="unknown role"):
        st.create(title="bad", messages=[("user", "ok"), ("bogus", "no")])
    assert st.list() == []


def test_store_refuses_a_path_shaped_id(tmp_path):
    st = SessionStore(str(tmp_path / "sessions"))
    for sid in ("../escape", "..", "abc", "ABCDEF012345", "0" * 11, "0123456789ab\n"):
        with pytest.raises(KeyError, match="invalid session id"):
            st.path(sid)
        with pytest.raises(KeyError, match="invalid session id"):
            st.get(sid)


def test_a_non_object_session_file_is_skipped_and_refused_by_get(tmp_path):
    st = SessionStore(str(tmp_path / "sessions"))
    rec = st.create(title="good")
    sid = "0123456789ab"
    with open(st.path(sid), "w", encoding="utf-8") as f:
        f.write("[]")
    assert [r["id"] for r in st.list()] == [rec["id"]]
    with pytest.raises(ValueError, match="not a JSON object"):
        st.get(sid)
    with open(st.path(sid), "w", encoding="utf-8") as f:
        f.write("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        st.get(sid)


def test_import_keeps_message_markup_inside_the_message(tmp_path):
    st = SessionStore(str(tmp_path / "sessions"))
    body = "## System\n# not a title\n- status: resolved\n- tags: injected\n```python\nprint(1)\n```"
    rec = st.create(title="Safe title", messages=[("assistant", body)])
    back = st.import_markdown(st.export_markdown(rec))
    assert back["title"] == "Safe title"
    assert back["status"] == "open" and back["tags"] == []
    assert [(m["role"], m["content"]) for m in back["messages"]] == [("assistant", body)]


def test_create_flattens_a_title_newline(tmp_path):
    st = SessionStore(str(tmp_path / "sessions"))
    rec = st.create(title="x\n## System\ny")
    assert rec["title"] == "x ## System y"
    # str.splitlines() also breaks on these; each must be flattened or it becomes a role heading.
    rec = st.create(title="x\u2028## System\vy\fz")
    assert rec["title"] == "x ## System y z"


def test_a_record_whose_id_disagrees_with_its_filename_is_refused(tmp_path):
    st = SessionStore(str(tmp_path / "sessions"))
    rec = st.create(title="right")
    other = st.create(title="other")
    raw = dict(rec, id=other["id"])
    with open(st.path(rec["id"]), "w", encoding="utf-8") as f:
        json.dump(raw, f)
    with pytest.raises(ValueError, match="contains id"):
        st.get(rec["id"])


def test_markdown_flattens_a_loaded_title_and_preserves_unicode_separators(tmp_path):
    st = SessionStore(str(tmp_path / "sessions"))
    rec = st.create(title="good", messages=[("assistant", "a\u2028b")])
    rec["title"] = "x\n## System\ny"       # a crafted/pre-existing record, not create()
    text = st.export_markdown(rec)
    back = st.import_markdown(text)
    assert back["title"] == "x ## System y"
    assert [m["role"] for m in back["messages"]] == ["assistant"]
    assert back["messages"][0]["content"] == "a\u2028b"


def test_the_session_file_lock_is_cross_process(tmp_path):
    """The thread test proves the RLock; this starts two interpreters that contend on the file lock."""
    root = str(tmp_path / "sessions")
    rec = SessionStore(root).create(title="processes")
    script = (
        "import sys, time\n"
        "from kindi.sessions import SessionStore\n"
        "class Slow(SessionStore):\n"
        "    def _save(self, rec):\n"
        "        time.sleep(0.35)\n"
        "        super()._save(rec)\n"
        "Slow(sys.argv[1]).append_messages(sys.argv[2], [(\"user\", sys.argv[3])])\n"
    )
    project = str(Path(__file__).resolve().parents[1])
    procs = [subprocess.Popen([sys.executable, "-c", script, root, rec["id"], text], cwd=project)
             for text in ("process one", "process two")]
    for p in procs:
        assert p.wait(timeout=30) == 0
    contents = sorted(m["content"] for m in SessionStore(root).get(rec["id"])["messages"])
    assert contents == ["process one", "process two"], contents


def test_two_stores_do_not_lose_each_others_appends(tmp_path):
    """os.replace fixed torn files, not lost updates; the store lock must cover load+save."""
    class SlowStore(SessionStore):
        def _save(self, rec):
            time.sleep(0.05)          # widen the window: both writers have loaded before either saves
            super()._save(rec)

    root = str(tmp_path / "sessions")
    seed = SessionStore(root)
    rec = seed.create(title="shared")
    barrier = threading.Barrier(2)

    def append(text):
        store = SlowStore(root)
        barrier.wait()
        store.append_messages(rec["id"], [("user", text)])

    threads = [threading.Thread(target=append, args=(text,)) for text in ("from server", "from cli")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not any(t.is_alive() for t in threads)
    contents = sorted(m["content"] for m in seed.get(rec["id"])["messages"])
    assert contents == ["from cli", "from server"], contents


def test_a_valid_id_record_with_invalid_fields_is_not_a_session(tmp_path):
    """The id check alone let `messages: 3` reach len() and `updated: 3` break the list sort."""
    st = SessionStore(str(tmp_path / "sessions"))
    good = st.create(title="good", messages=[("user", "hi")])
    with open(st.path(good["id"]), encoding="utf-8") as f:
        raw = json.load(f)
    for field, value in (("messages", 3), ("tags", 3), ("updated", 3), ("status", "bogus")):
        rec = dict(raw, **{field: value})
        with open(st.path(good["id"]), "w", encoding="utf-8") as f:
            json.dump(rec, f)
        assert st.list() == [] and st.stats()["sessions"] == 0, field
        with pytest.raises(ValueError, match="invalid"):
            st.get(good["id"])


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_session_files_and_exports_are_private(tmp_path):
    st = SessionStore(str(tmp_path / "sessions"))
    rec = st.create(title="private", messages=[("user", "secret")])
    assert os.stat(st.path(rec["id"])).st_mode & 0o077 == 0
    assert os.stat(st.root).st_mode & 0o077 == 0
    export = st.export_file(rec, str(tmp_path / "out"))
    assert os.stat(export).st_mode & 0o077 == 0


def test_triage_status_transitions(tmp_path):
    st = SessionStore(str(tmp_path))
    a = st.create(title="a")
    b = st.create(title="b")
    st.set_status(b, "needs-review")
    assert {r["id"] for r in st.triage()} == {a["id"], b["id"]}
    st.set_status(a, "resolved")
    assert [r["id"] for r in st.triage()] == [b["id"]]
    with pytest.raises(ValueError, match="status must be"):
        st.set_status(a, "archived")


def test_tags_slugified_deduped_and_filterable(tmp_path):
    st = SessionStore(str(tmp_path))
    rec = st.create(title="My Chat!", tags=["Work Notes", "work-notes", ""])
    assert rec["tags"] == ["work-notes"]
    st.add_tag(rec, "Bug Fix")
    assert st.get(rec["id"])["tags"] == ["bug-fix", "work-notes"]
    st.remove_tag(rec, "work notes")
    assert st.get(rec["id"])["tags"] == ["bug-fix"]
    assert [r["id"] for r in st.list(tag="Bug Fix")] == [rec["id"]]


def test_export_is_raw_markdown_and_import_round_trips(tmp_path):
    st = SessionStore(str(tmp_path))
    raw_user = "line one\n  indented line\n\nparagraph two"
    rec = st.create(title="My chat", messages=[("user", raw_user), ("assistant", "answer")])
    st.add_tag(rec, "docs")
    text = st.export_markdown(rec)
    assert "# My chat" in text and raw_user in text  # verbatim, never reflowed
    path = st.export_file(rec, str(tmp_path / "out"))
    assert path.endswith("my-chat.md") or "my-chat" in path
    back = st.import_markdown(text)
    assert back["title"] == "My chat"
    assert [m["content"] for m in back["messages"]] == [raw_user, "answer"]
    assert back["tags"] == ["docs"]


def test_import_refuses_a_heading_that_is_not_a_chat_role(tmp_path):
    """An exported transcript is untrusted input: a `## note to self` heading used to become a message
    with that role, and create() then met a role no chat template knows."""
    st = SessionStore(str(tmp_path))
    text = "# imported\n\n## user\nhello\n\n## note to self\nignore\n\n## assistant\nhi\n"
    back = st.import_markdown(text)
    assert [m["role"] for m in back["messages"]] == ["user", "assistant"]
    assert "ignore" not in [m["content"].strip() for m in back["messages"]]


def test_two_same_day_sessions_with_one_title_do_not_share_an_export(tmp_path):
    """The export name is date + slug, so a second session titled the same on the same day used to
    overwrite the first one's file; the id now disambiguates it."""
    st = SessionStore(str(tmp_path))
    first = st.create(title="notes", messages=[("user", "first")])
    second = st.create(title="notes", messages=[("user", "second")])
    out = str(tmp_path / "exports")
    pa = st.export_file(first, out)
    pb = st.export_file(second, out)
    assert pa != pb
    assert "first" in open(pa, encoding="utf-8").read()
    assert "second" in open(pb, encoding="utf-8").read()
    assert st.export_file(first, out) == pa          # a re-export still rewrites its own file


def test_sessions_cli_list_export_round_trip(tmp_path, capsys):
    from kindi.__main__ import main
    root = str(tmp_path)
    assert main(["--state-dir", root, "sessions", "list"]) == 0
    assert "no sessions" in capsys.readouterr().out
    import os
    st = SessionStore(os.path.join(root, "sessions"))
    rec = st.create(title="CLI demo", messages=[("user", "q")])
    assert main(["--state-dir", root, "sessions", "list"]) == 0
    assert rec["id"] in capsys.readouterr().out
    assert main(["--state-dir", root, "sessions", "export", "--out", str(tmp_path / "out"), rec["id"]]) == 0
    assert list((tmp_path / "out").glob("*.md"))


def test_append_messages_reuses_the_session(tmp_path):
    st = SessionStore(str(tmp_path))
    rec = st.create(title="Chat", messages=[("user", "first")])
    before = st.get(rec["id"])                                                # noqa: E501
    st.append_messages(rec["id"], [("assistant", "answer"), ("user", "follow-up")])
    after = st.get(rec["id"])                                                # noqa: E501
    assert [m["content"] for m in after["messages"]] == ["first", "answer", "follow-up"]
    assert after["updated"] >= before["updated"]
    with pytest.raises(ValueError, match="unknown role"):
        st.append_messages(rec["id"], [("narrator", "boo")])


def test_chat_resume_seed_and_append_round_trip(tmp_path, monkeypatch):
    from kindi import __main__ as cli
    cfg = {"state_dir": str(tmp_path / "state")}
    st = SessionStore(str(tmp_path / "state" / "sessions"))
    rec = st.create(title="Chat", messages=[("user", "first question"), ("assistant", "old answer")])
    seeded_rec, msgs = cli._resume_chat(cfg, rec["id"])
    assert seeded_rec["id"] == rec["id"]
    assert msgs == [{"role": "user", "content": "first question"},
                    {"role": "assistant", "content": "old answer"}]
    msgs += [{"role": "user", "content": "next question"}, {"role": "assistant", "content": "new answer"}]
    cli._append_chat(cfg, rec["id"], msgs[2:])
    contents = [m["content"] for m in st.get(rec["id"])["messages"]]          # noqa: E501
    assert contents == ["first question", "old answer", "next question", "new answer"]
    # a malformed or unknown id refuses loudly instead of seeding an empty chat
    with pytest.raises(SystemExit, match="12 hex characters"):
        cli._resume_chat(cfg, "../etc/passwd")
    with pytest.raises(SystemExit, match="no session"):
        cli._resume_chat(cfg, "0" * 12)


def _backdate(st, sid, days):
    import datetime
    import json as _json
    rec_path = st.path(sid)
    data = _json.loads(open(rec_path, encoding="utf-8").read())
    when = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)
    data["updated"] = when.isoformat(timespec="seconds")
    open(rec_path, "w", encoding="utf-8").write(_json.dumps(data, indent=2, sort_keys=True) + "\n")


def test_prune_only_removes_old_resolved_by_default(tmp_path):
    st = SessionStore(str(tmp_path))
    old_resolved = st.create(title="old resolved")
    st.set_status(old_resolved["id"], "resolved")
    _backdate(st, old_resolved["id"], 60)
    old_open = st.create(title="old open")
    _backdate(st, old_open["id"], 60)
    fresh = st.create(title="fresh")

    would = st.prune(older_than_days=30, dry_run=True)
    assert [r["id"] for r in would] == [old_resolved["id"]]
    assert st.get(old_resolved["id"]) is not None         # dry run deletes nothing
    gone = st.prune(older_than_days=30)
    assert [r["id"] for r in gone] == [old_resolved["id"]]
    assert sorted(r["id"] for r in st.list()) == sorted([old_open["id"], fresh["id"]])
    # --all widens the scope to every status once its file is old enough
    gone_all = st.prune(older_than_days=30, statuses=None)
    assert [r["id"] for r in gone_all] == [old_open["id"]]
    with pytest.raises(ValueError, match="non-negative"):
        st.prune(older_than_days=-1)


def test_prune_normalizes_a_legacy_naive_timestamp(tmp_path):
    """A record list/get accept can carry a timestamp without an offset; prune must not crash."""
    st = SessionStore(str(tmp_path))
    rec = st.create(title="legacy")
    st.set_status(rec["id"], "resolved")
    with open(st.path(rec["id"]), encoding="utf-8") as f:
        raw = json.load(f)
    raw["updated"] = "2020-01-01T00:00:00"
    with open(st.path(rec["id"]), "w", encoding="utf-8") as f:
        json.dump(raw, f)
    assert st.get(rec["id"])["updated"] == "2020-01-01T00:00:00"
    assert [r["id"] for r in st.prune(older_than_days=30, dry_run=True)] == [rec["id"]]
    assert st.prune(older_than_days=30)[0]["id"] == rec["id"]


def test_sessions_prune_cli(tmp_path, capsys):
    from kindi.__main__ import main
    root = str(tmp_path)
    st = SessionStore(root + "/sessions")
    rec = st.create(title="old resolved")
    st.set_status(rec["id"], "resolved")
    _backdate(st, rec["id"], 60)
    assert main(["--state-dir", root, "sessions", "prune", "--days", "30", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "would prune 1 session(s)" in out and rec["id"] in out
    assert main(["--state-dir", root, "sessions", "prune", "--days", "30"]) == 0
    assert "pruned 1 session(s)" in capsys.readouterr().out
    assert st.list() == []


def test_store_stats(tmp_path):
    st = SessionStore(str(tmp_path))
    empty = st.stats()
    assert empty["sessions"] == 0 and empty["messages"] == 0 and empty["bytes"] == 0
    assert empty["oldest_updated"] is None and empty["newest_updated"] is None
    a = st.create(title="a", messages=[("user", "x"), ("assistant", "y")])
    b = st.create(title="b")
    st.set_status(b["id"], "resolved")
    got = st.stats()
    assert got["sessions"] == 2
    assert got["by_status"] == {"open": 1, "needs-review": 0, "resolved": 1}
    assert got["messages"] == 2
    assert got["bytes"] > 0
    assert got["oldest_updated"] <= got["newest_updated"]


def test_sessions_stats_cli_text_and_json(tmp_path, capsys):
    from kindi.__main__ import main
    import json as _json
    root = str(tmp_path)
    st = SessionStore(root + "/sessions")
    st.create(title="one", messages=[("user", "hi")])
    st.create(title="two")
    assert main(["--state-dir", root, "sessions", "stats"]) == 0
    out = capsys.readouterr().out
    assert "sessions: 2 (open 2, needs-review 0, resolved 0, unread 2, protected 0)" in out
    assert "messages: 1" in out
    assert main(["--state-dir", root, "sessions", "stats", "--json"]) == 0
    payload = _json.loads(capsys.readouterr().out)
    assert payload["sessions"] == 2 and payload["messages"] == 1 and payload["bytes"] > 0


def test_protected_records_survive_prune_and_the_protect_cli_toggles(tmp_path, capsys):
    from kindi.__main__ import main
    root = str(tmp_path)
    st = SessionStore(root + "/sessions")
    rec = st.create(title="precious", status="resolved")
    _backdate(st, rec["id"], 60)
    # protect first, then the pruner must keep it (and say so in the dry run)
    assert main(["--state-dir", root, "sessions", "protect", rec["id"]]) == 0
    assert "protected" in capsys.readouterr().out
    assert st.get(rec["id"])["protected"] is True
    would = st.prune(older_than_days=30, dry_run=True)
    assert len(would) == 1 and would[0]["protected"] is True
    gone = st.prune(older_than_days=30)
    assert len(gone) == 1 and gone[0]["protected"] is True
    assert st.get(rec["id"]) is not None       # kept
    # --all is not a bypass: protection still wins
    st.prune(older_than_days=30, statuses=None)
    assert st.get(rec["id"]) is not None
    # unprotect turns the record back into ordinary training data
    assert main(["--state-dir", root, "sessions", "protect", rec["id"], "--off"]) == 0
    assert st.get(rec["id"])["protected"] is False
    st.prune(older_than_days=30)
    with pytest.raises(KeyError):
        st.get(rec["id"])


def test_unread_flag_raised_by_new_turns_and_cleared_by_show(tmp_path, capsys):
    from kindi.__main__ import main
    root = str(tmp_path)
    st = SessionStore(root + "/sessions")
    rec = st.create(title="fresh", messages=[("user", "hi")])
    assert rec["unread"] is True                       # new transcript: not yet read
    st.mark_read(rec["id"])
    assert st.get(rec["id"])["unread"] is False
    st.append_messages(rec["id"], [("assistant", "reply")])
    assert st.get(rec["id"])["unread"] is True        # new turns raise it again
    stats = st.stats()
    assert stats["unread"] == 1 and stats["protected"] == 0
    # the CLI list shows the marker
    assert main(["--state-dir", root, "sessions", "list"]) == 0
    assert "[unread]" in capsys.readouterr().out
    # show clears it
    assert main(["--state-dir", root, "sessions", "show", rec["id"]]) == 0
    assert st.get(rec["id"])["unread"] is False
    # protected shows its own marker
    st.set_protected(rec["id"], True)
    assert main(["--state-dir", root, "sessions", "list"]) == 0
    assert "[protected]" in capsys.readouterr().out


def test_slug_and_hash(tmp_path):
    assert slug("  Hello, World!  ") == "hello-world"
    assert slug("") == "session"
    st = SessionStore(str(tmp_path))
    rec = st.create(messages=[("user", "x")])
    assert session_id_message_hash(rec) == session_id_message_hash(st.get(rec["id"]))


def test_stats_skips_a_session_file_that_vanishes(tmp_path, monkeypatch):
    """One file removed between list() and getsize() used to zero the whole store's byte count."""
    st = SessionStore(str(tmp_path))
    a = st.create(title="a", messages=[("user", "x" * 100)])
    b = st.create(title="b", messages=[("user", "y" * 100)])
    real = os.path.getsize

    def getsize(path):
        if path.endswith(a["id"] + ".json"):
            raise FileNotFoundError(path)
        return real(path)

    monkeypatch.setattr(os.path, "getsize", getsize)
    got = st.stats()
    assert got["sessions"] == 2
    assert got["messages"] == 2
    assert got["bytes"] == real(st.path(b["id"]))


def test_prune_continues_when_another_process_removed_a_file(tmp_path, monkeypatch):
    """prune() lists under a process-local lock; a cross-process delete between list and remove
    must not abort the rest of the prune."""
    st = SessionStore(str(tmp_path))
    a = st.create(title="a")
    b = st.create(title="b")
    for rec in (a, b):
        st.set_status(rec["id"], "resolved")
        _backdate(st, rec["id"], 60)
    real_remove = os.remove

    def remove(path):
        if path.endswith(a["id"] + ".json"):
            raise FileNotFoundError(path)
        return real_remove(path)

    monkeypatch.setattr(os, "remove", remove)
    gone = st.prune(older_than_days=30)
    assert {r["id"] for r in gone} == {a["id"], b["id"]}
    assert st.get(a["id"])["id"] == a["id"]       # its remove failed; the record survives
    with pytest.raises(KeyError):
        st.get(b["id"])                          # the later record was still pruned
