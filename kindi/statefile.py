# SPDX-License-Identifier: AGPL-3.0-only
"""Small helpers for durable local state files and cross-process locks.

The session store, the saved-session disk tier and the cache use temporary files plus
os.replace so a crash cannot publish a partial file.  This module keeps the shared part
small: a lock file that works on POSIX and Windows, a unique temporary name, fsync before
the rename and cleanup on failure.
"""
import contextlib
import errno
import os
import threading
import time
import uuid

_LOCK = threading.RLock()
_LOCK_CONTENDED = {errno.EACCES, errno.EAGAIN, getattr(errno, "EDEADLK", errno.EACCES)}


def _lock_fd_windows(fd, retry_s=0.05):
    """Windows byte lock loop; LK_LOCK gives up after about ten seconds, so retry LK_NBLCK."""
    while True:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return
        except OSError as exc:
            if exc.errno not in _LOCK_CONTENDED and getattr(exc, "winerror", None) not in (33, 36):
                raise
            time.sleep(retry_s)


def lock_fd(fd):
    """Take an exclusive blocking byte lock at offset 0.

    POSIX uses flock. Windows retries `msvcrt.LK_NBLCK` until the holder releases the byte or
    exits (the OS drops its lock), instead of `LK_LOCK`'s ~10 s give-up on long cache/KV writes.
    """
    if os.name == "nt":
        _lock_fd_windows(fd)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX)


def unlock_fd(fd):
    """Release a lock taken by lock_fd; best effort because closing the fd also releases it."""
    if os.name == "nt":
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        try:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass


@contextlib.contextmanager
def file_lock(path):
    """Serialize across threads and processes on one lock file.

    POSIX uses flock; Windows uses msvcrt.locking.  The process-wide RLock keeps two
    threads in one process from contending on two descriptors for the same file.
    """
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with _LOCK:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
            lock_fd(fd)
            yield
        finally:
            unlock_fd(fd)
            os.close(fd)


def fsync_file(path):
    """Flush one completed file to its backing storage."""
    with open(path, "r+b") as handle:
        os.fsync(handle.fileno())


def fsync_dir(path):
    """Flush a directory entry where the platform supports it (best effort)."""
    if os.name == "nt":
        return
    try:
        fd = os.open(path or ".", os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write_bytes(path, data, durable=True):
    """Write bytes through a unique temporary file and an atomic rename.

    Creates parent directories, removes the temporary file on any failure and optionally
    fsyncs the file and its directory before returning.
    """
    target = os.path.abspath(os.fspath(path))
    parent = os.path.dirname(target)
    os.makedirs(parent, exist_ok=True)
    tmp = "%s.%s.tmp" % (target, uuid.uuid4().hex)
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            if durable:
                os.fsync(handle.fileno())
        os.replace(tmp, target)
        if durable:
            fsync_dir(parent)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def atomic_write_text(path, text, encoding="utf-8", durable=True):
    """Write text through atomic_write_bytes."""
    atomic_write_bytes(path, text.encode(encoding), durable=durable)
