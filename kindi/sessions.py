# SPDX-License-Identifier: AGPL-3.0-only
"""Chat session history: a host-only store for `kindi chat` turns.

Sessions live as one JSON file each under `<state_dir>/sessions/`. A session
has a title, an ordered message list, tags, and a triage status
(`open` -> `needs-review` -> `resolved`). Export is raw markdown: the exact
message text, verbatim, with a small header — no rewriting, no reflowing —
and `import_markdown` reads that same format back.
"""
import contextlib
import datetime
import functools
import hashlib
import json
import os
import re
import stat
import threading
import time
import uuid

STATUSES = ("open", "needs-review", "resolved")
_SID_RE = re.compile(r"[0-9a-f]{12}")


def _message_fence(content):
    """A backtick fence longer than any run in the message, so message text cannot close it."""
    run = max((len(m.group(0)) for m in re.finditer(r"`+", content)), default=0)
    return "`" * max(3, run + 1)


_STORE_LOCK = threading.RLock()
_WRITE_TMP_RE = re.compile(r".+\.json(?:\.[0-9a-f]{8})?\.tmp$")


@contextlib.contextmanager
def _store_lock(root):
    """Serialize a read-modify-write across threads and processes.

    os.replace made each file atomic, but two writers that both loaded the old record still lost
    one update. The lock file is next to the store; POSIX uses flock, Windows msvcrt.locking. The
    process-wide RLock is reentrant and keeps two stores in one process from contending on two
    descriptors for the same file.
    """
    with _STORE_LOCK:
        fd = os.open(os.path.join(root, ".lock"), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
            os.lseek(fd, 0, os.SEEK_SET)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            if os.name == "nt":
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    import msvcrt
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            os.close(fd)


def _mutating(fn):
    """Hold the store lock for the whole load-modify-save sequence, not just the write."""
    @functools.wraps(fn)
    def locked(self, *args, **kwargs):
        with _store_lock(self.root):
            return fn(self, *args, **kwargs)
    return locked


def _flatten_title(title):
    """One line, using every separator str.splitlines() recognizes; a title cannot become a heading."""
    return re.sub(r"[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]", " ", str(title or "untitled")).strip() or "untitled"


def _record_error(rec):
    """Why a decoded record is not a session, or None. One schema check for get/list/stats/summaries."""
    if not isinstance(rec, dict):
        return "is not a JSON object"
    rid = rec.get("id")
    if not isinstance(rid, str) or _SID_RE.fullmatch(rid) is None:
        return "has an invalid id"
    if not isinstance(rec.get("title"), str):
        return "has an invalid title"
    if not isinstance(rec.get("created"), str) or not isinstance(rec.get("updated"), str):
        return "has invalid timestamps"
    if rec.get("status") not in STATUSES:
        return "has an invalid status"
    messages = rec.get("messages")
    if not isinstance(messages, list):
        return "has invalid messages"
    for m in messages:
        if (not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant", "tool")
                or not isinstance(m.get("content"), str)):
            return "has an invalid message"
    tags = rec.get("tags") or []
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        return "has invalid tags"
    if not isinstance(rec.get("unread", False), bool) or not isinstance(rec.get("protected", False), bool):
        return "has invalid flags"
    return None


def slug(title, fallback="session"):
    """A safe lowercase dash slug for filenames and titles."""
    s = re.sub(r"[^a-z0-9]+", "-", str(title or "").lower()).strip("-")
    return (s or fallback)[:60]


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _fsync_dir(path):
    """Best-effort parent-directory fsync after an atomic rename (POSIX only)."""
    if os.name == "nt":
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class SessionQuotaExceeded(ValueError):
    """A session write would exceed the store's configured count or byte budget.

    `status` is the HTTP mapping the server uses: 413 for a single record larger than
    the whole budget, 507 when the store itself is full. The CLI turns both into a
    one-line `SystemExit`. `0` budgets never raise.
    """

    def __init__(self, message, status=507, error_type="insufficient_storage"):
        ValueError.__init__(self, message)
        self.status = int(status)
        self.error_type = error_type


def _encoded(rec):
    """The exact JSON text `_save` writes; quota checks must measure this, not an estimate."""
    return json.dumps(rec, indent=2, sort_keys=True) + "\n"


def _encoded_size(text):
    """Bytes `_write_text` will put on disk, including Windows text-mode newlines."""
    return len(text.encode("utf-8")) + (text.count("\n") if os.linesep == "\r\n" else 0)


def _regular_size(path):
    """st_size of a regular file, or None: a symlink, directory or missing entry is not a session."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return st.st_size if stat.S_ISREG(st.st_mode) else None


class SessionStore(object):
    """One JSON file per session in a directory; no GPU, no pack needed."""

    def __init__(self, root, max_sessions=0, max_bytes=0):
        for label, value in (("max_sessions", max_sessions), ("max_bytes", max_bytes)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("%s must be a non-negative integer (got %r)" % (label, value))
        self.root = os.path.abspath(root)
        self.max_sessions = max_sessions
        self.max_bytes = max_bytes
        os.makedirs(self.root, mode=0o700, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(self.root, 0o700)
            except OSError:
                pass

    def _reclaim_temporaries_locked(self, max_age=3600):
        """Remove old crash-left write temps; callers already hold `_store_lock`.

        `_write_text` removes its temp on every error, but a killed process cannot. An
        orphan is otherwise permanent: `_stored_bytes` counts it, so it can keep a full
        store full forever. The grace keeps a temp another writer created just before
        this scan. This runs only when a write first exceeds the byte budget (see
        `_check_quota`), not on every `SessionStore` construction: the server builds one
        per session route.
        """
        cutoff = time.time() - max_age
        for name in os.listdir(self.root):
            if _WRITE_TMP_RE.fullmatch(name) is None:
                continue
            path = os.path.join(self.root, name)
            try:
                st = os.lstat(path)
                if stat.S_ISREG(st.st_mode) and st.st_mtime <= cutoff:
                    os.remove(path)
            except OSError:
                pass

    @classmethod
    def from_config(cls, cfg, state_dir=None):
        """Build the store both the CLI and server use, with one MiB conversion."""
        root = state_dir if state_dir is not None else cfg.get("state_dir") or os.path.join(os.getcwd(), ".kindi")
        return cls(os.path.join(root, "sessions"),
                   max_sessions=int(cfg.get("session_max", 0) or 0),
                   max_bytes=int(cfg.get("session_disk_mb", 0) or 0) * 2 ** 20)

    def path(self, sid):
        # The store is a public API (the CLI calls it directly), so the id invariant lives here and not
        # only in the HTTP router: an id that is not exactly the 12 lowercase hex create() emits must
        # never become a filesystem path. `_SID_RE.fullmatch` also rejects `..`, `/`, NUL and suffixes.
        sid = str(sid)
        if _SID_RE.fullmatch(sid) is None:
            raise KeyError("invalid session id %r" % (sid,))
        return os.path.join(self.root, sid + ".json")

    # ---- creation and messages ----
    @_mutating
    def create(self, title="", messages=None, tags=None, status="open", protected=False):
        if status not in STATUSES:
            raise ValueError("status must be one of %s (got %r)" % (STATUSES, status))
        sid = uuid.uuid4().hex[:12]
        # splitlines() also breaks on these, so a title carrying one must be flattened or it becomes a
        # heading/message on import; the fence protects message bodies, not the title.
        title = _flatten_title(title)
        rec = {"id": sid, "title": title, "created": _now(),
               "updated": _now(), "messages": [], "tags": sorted({slug(t) for t in (tags or []) if slug(t) != "session"}),
               "status": status, "protected": bool(protected), "unread": True}
        for role, content in (messages or []):
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError("unknown role %r" % role)
            rec["messages"].append({"role": role, "content": str(content), "ts": _now()})
        self._save(rec)
        return rec

    @_mutating
    def add_message(self, rec_or_id, role, content):
        rec = self._coerce(rec_or_id)
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError("unknown role %r" % role)
        rec["messages"].append({"role": role, "content": str(content), "ts": _now()})
        rec["unread"] = True
        rec["updated"] = _now()
        self._save(rec)
        return rec

    @_mutating
    def mark_read(self, rec_or_id):
        """Clear the unread flag (a session that was just shown)."""
        rec = self._coerce(rec_or_id)
        if rec.get("unread"):
            rec["unread"] = False
            self._save(rec)
        return rec

    @_mutating
    def set_protected(self, rec_or_id, on=True):
        """Protect a record from destructive ops (prune treats it like a delete-refusal)."""
        rec = self._coerce(rec_or_id)
        rec["protected"] = bool(on)
        self._save(rec)
        return rec

    @_mutating
    def append_messages(self, rec_or_id, messages):
        """Append new turns to a stored session and save once (`kindi chat --resume` reuses the id)."""
        rec = self._coerce(rec_or_id)
        for role, _content in (messages or []):
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError("unknown role %r" % role)
        for role, content in (messages or []):
            rec["messages"].append({"role": role, "content": str(content), "ts": _now()})
        rec["unread"] = True
        rec["updated"] = _now()
        self._save(rec)
        return rec

    def stats(self):
        """Store-level visibility for retention decisions: counts by status, message totals,
        bytes on disk, and the oldest/newest last-update (None when the store is empty)."""
        rows = self.list()
        by_status = {s: 0 for s in STATUSES}
        for r in rows:
            if r.get("status") in by_status:
                by_status[r["status"]] += 1
        total_bytes = 0
        for r in rows:
            try:
                total_bytes += os.path.getsize(self.path(r["id"]))
            except OSError:
                continue      # a file another process removed is not evidence the store is empty
        updates = sorted(r.get("updated") for r in rows if r.get("updated"))
        return {"sessions": len(rows), "by_status": by_status,
                "messages": sum(len(r.get("messages") or []) for r in rows),
                "bytes": total_bytes,
                "unread": sum(1 for r in rows if r.get("unread")),
                "protected": sum(1 for r in rows if r.get("protected")),
                "oldest_updated": updates[0] if updates else None,
                "newest_updated": updates[-1] if updates else None}

    # ---- retention ----
    @_mutating
    def prune(self, older_than_days=30, statuses=("resolved",), dry_run=False):
        """Delete (or list) sessions whose last update is older than the cutoff.

        By default only ``resolved`` sessions go; pass ``statuses`` to widen
        the scope (``None`` means any status). Returns the pruned client-side
        records (id, title, status, updated) either way.
        """
        if older_than_days is None or int(older_than_days) < 0:
            raise ValueError("older_than_days must be a non-negative number")
        cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=int(older_than_days))
        out = []
        for rec in self.list():
            if statuses is not None and rec.get("status") not in statuses:
                continue
            try:
                when = datetime.datetime.fromisoformat(str(rec.get("updated") or ""))
            except ValueError:
                continue          # an unparseable timestamp is not evidence it is old
            if when.tzinfo is None:
                when = when.replace(tzinfo=datetime.timezone.utc)   # legacy/hand-edited record
            if when < cutoff:
                row = {"id": rec["id"], "title": rec.get("title", "untitled"),
                       "status": rec.get("status"), "updated": rec.get("updated")}
                if rec.get("protected"):
                    # protected records survive pruning; the row still reports them so the
                    # operator sees what was kept (and why)
                    row["protected"] = True
                    out.append(row)
                    continue
                out.append(row)
                if not dry_run:
                    try:
                        os.remove(self.path(rec["id"]))
                    except FileNotFoundError:
                        pass      # another process pruned it between list() and here
        return out

    # ---- triage and tags ----
    @_mutating
    def set_status(self, rec_or_id, status):
        if status not in STATUSES:
            raise ValueError("status must be one of %s (got %r)" % (STATUSES, status))
        rec = self._coerce(rec_or_id)
        rec["status"] = status
        rec["updated"] = _now()
        self._save(rec)
        return rec

    @_mutating
    def add_tag(self, rec_or_id, tag):
        rec = self._coerce(rec_or_id)
        t = slug(tag) if str(tag or "").strip() else ""
        if t and t not in rec["tags"]:
            rec["tags"].append(t)
            rec["tags"].sort()
            rec["updated"] = _now()
            self._save(rec)
        return rec

    @_mutating
    def remove_tag(self, rec_or_id, tag):
        rec = self._coerce(rec_or_id)
        t = slug(tag) if str(tag or "").strip() else ""
        if t in rec["tags"]:
            rec["tags"].remove(t)
            rec["updated"] = _now()
            self._save(rec)
        return rec

    # ---- lookup ----
    def get(self, sid):
        p = self.path(sid)
        sid = str(sid)
        if not os.path.isfile(p):
            raise KeyError("no session %r in %s" % (sid, self.root))
        try:
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
        except ValueError as e:
            raise ValueError("session %r is not valid JSON: %s" % (sid, e)) from e
        err = _record_error(rec)
        if err is not None:
            raise ValueError("session %r %s" % (sid, err))
        if rec["id"] != sid:
            raise ValueError("session %r contains id %r" % (sid, rec["id"]))
        return rec

    def list(self, status=None, tag=None):
        out = []
        if not os.path.isdir(self.root):
            return out
        for name in sorted(os.listdir(self.root)):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.root, name), encoding="utf-8") as f:
                    rec = json.load(f)
            except (OSError, ValueError):
                continue
            err = _record_error(rec)
            if err is not None or name != rec["id"] + ".json":
                continue                     # a malformed, non-object or renamed record is not a session
            if status is not None and rec.get("status") != status:
                continue
            if tag is not None and slug(tag) not in (rec.get("tags") or []):
                continue
            out.append(rec)
        out.sort(key=lambda r: (r.get("updated") or "", r.get("id") or ""), reverse=True)
        return out

    def triage(self):
        """Sessions still needing attention: open or needs-review, newest first."""
        return [r for r in self.list() if r.get("status") in ("open", "needs-review")]

    # ---- raw-markdown export / import ----
    def export_markdown(self, rec_or_id):
        rec = self._coerce(rec_or_id)
        lines = ["# %s" % _flatten_title(rec["title"]), "",
                 "- id: %s" % rec["id"],
                 "- created: %s" % rec["created"],
                 "- status: %s" % rec["status"],
                 "- tags: %s" % (", ".join(rec.get("tags") or []) or "-"), ""]
        for m in rec.get("messages") or []:
            content = str(m["content"])
            fence = _message_fence(content)
            lines.append("## %s" % m["role"].capitalize())
            lines.append(fence + "kindi-message")
            lines.append(content)
            lines.append(fence)
            lines.append("")
        return "\n".join(lines)

    def export_file(self, rec_or_id, directory):
        rec = self._coerce(rec_or_id)
        os.makedirs(directory, exist_ok=True)
        stem = "%s-%s" % (rec["created"][:10], slug(_flatten_title(rec["title"])) or rec["id"])
        path = os.path.join(directory, stem + ".md")
        if os.path.isfile(path) and self._exported_id(path) != rec["id"]:
            # two sessions with the same title on the same day used to overwrite each other's
            # export; the id disambiguates the second one (re-exporting a session still
            # rewrites its own file)
            path = os.path.join(directory, "%s-%s.md" % (stem, rec["id"]))
        self._write_text(path, self.export_markdown(rec))
        return path

    @staticmethod
    def _exported_id(path):
        """The `- id:` line of an exported file, or None: tells a name collision from a re-export."""
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.startswith("- id: "):
                        return line[6:].strip()
        except OSError:
            return None
        return None

    def import_markdown(self, text):
        """Parse the format `export_markdown` writes.

        New exports put every message body inside a fence chosen longer than any backtick run in it,
        so a body line that looks like a heading or metadata is opaque. Line endings are normalized
        to \n; other characters, including Unicode line separators, are preserved. Old exports (no
        fence) are still accepted, but metadata is read only before the first message; a `## System`
        body line in an old export remains inherently ambiguous, which is why new exports are fenced.
        """
        title, tags, status, messages, cur = "imported", [], "open", [], None
        fence, in_messages = None, False
        # split("\n") preserves Unicode line separators inside fenced message bodies; splitlines()
        # would turn them into newlines and change the text. Normalize CRLF/CR first for old exports.
        text = str(text).replace("\r\n", "\n").replace("\r", "\n")
        for line in text.split("\n"):
            if fence is not None:
                if line == fence:
                    cur, fence = None, None
                elif cur is not None:
                    cur["lines"].append(line)
                continue
            if line.startswith("## "):
                role = line[3:].strip().lower()
                # an exported transcript is untrusted input: a heading that is not a chat role
                # starts no message, instead of carrying an unknown role into create()
                if role in ("system", "user", "assistant", "tool"):
                    cur = {"role": role, "lines": [], "fenced": False}
                    messages.append(cur)
                    in_messages = True
                else:
                    cur = None
                continue
            if cur is not None:
                m = re.fullmatch(r"(`{3,})kindi-message", line)
                if m:
                    cur["fenced"] = True
                    fence = m.group(1)
                    continue
            if not in_messages:
                if line.startswith("# "):
                    title = line[2:].strip() or title
                elif line.startswith("- tags:"):
                    tags = [t for t in re.split(r"[,\s]+", line.split(":", 1)[1].strip()) if t and t != "-"]
                elif line.startswith("- status:"):
                    status = line.split(":", 1)[1].strip() or status
                continue
            if cur is not None:
                cur["lines"].append(line)
        if status not in STATUSES:
            status = "open"
        msgs = []
        for m in messages:
            content = "\n".join(m["lines"])
            if not m["fenced"]:
                content = content.strip("\n")
            msgs.append((m["role"], content))
        return self.create(title=title, messages=msgs, tags=tags, status=status)

    # ---- internals ----
    def _write_text(self, path, text):
        """Atomically replace path with text, mode 0600, fsynced before the rename.

        The rename is atomic but does not order the data before the name; a power loss could leave
        an empty or partial file. The temp is unique per write and removed on any failure.
        """
        tmp = "%s.%s.tmp" % (path, uuid.uuid4().hex[:8])
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            _fsync_dir(os.path.dirname(path))
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _stored_bytes(self, exclude=None):
        """Bytes held by session files, measured on disk; `exclude` is the record being replaced.

        Crash-left `*.tmp` files count too: they occupy the same budget until removed.
        """
        skip = os.path.normcase(os.path.abspath(exclude)) if exclude is not None else None
        total = 0
        for name in os.listdir(self.root):
            if not name.endswith((".json", ".tmp")):
                continue
            path = os.path.join(self.root, name)
            if skip is not None and os.path.normcase(os.path.abspath(path)) == skip:
                continue
            size = _regular_size(path)
            if size is not None:
                total += size
        return total

    def _check_quota(self, rec, text):
        """Refuse a write that would break a configured budget, before any file is created.

        The checks run under the store's cross-process mutation lock (every public writer is
        decorated with `_mutating`), so two processes cannot both see room for the last record.
        A shrinking update is always allowed: it cannot grow the store. `max_sessions` counts
        valid records through `list()`; `max_bytes` counts every regular `*.json` or crash-left
        `*.tmp` file on disk, including one that later turns out to be malformed, because it still
        consumes space.
        """
        if not self.max_sessions and not self.max_bytes:
            return
        path = self.path(rec["id"])
        old = _regular_size(path)
        new = _encoded_size(text)
        if self.max_bytes and not (old is not None and new <= old):
            if new > self.max_bytes:
                raise SessionQuotaExceeded(
                    "session needs %d bytes; session_disk_mb allows %d bytes"
                    % (new, self.max_bytes), status=413, error_type="request_too_large")
            if old is None or new > old:
                used = self._stored_bytes(exclude=path)
                if used + new > self.max_bytes:
                    # Reclaim only old crash leftovers, never a live writer's temp.
                    self._reclaim_temporaries_locked()
                    used = self._stored_bytes(exclude=path)
                if used + new > self.max_bytes:
                    raise SessionQuotaExceeded(
                        "session store is full: %d of %d bytes used" % (used, self.max_bytes))
        if old is None and self.max_sessions:
            count = len(self.list())
            if count >= self.max_sessions:
                raise SessionQuotaExceeded(
                    "session store is full: %d of %d sessions" % (count, self.max_sessions))

    def _save(self, rec):
        text = _encoded(rec)
        self._check_quota(rec, text)
        self._write_text(self.path(rec["id"]), text)

    def _coerce(self, rec_or_id):
        if isinstance(rec_or_id, dict):
            err = _record_error(rec_or_id)
            if err is not None:
                raise ValueError("session record %s" % err)
            return rec_or_id
        return self.get(str(rec_or_id))


def session_id_message_hash(rec):
    """A stable short hash of a session's transcript (for dedupe/logging)."""
    blob = "\n".join("%s:%s" % (m["role"], m["content"]) for m in rec.get("messages") or [])
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
