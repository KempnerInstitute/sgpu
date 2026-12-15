import contextlib
import os
import signal
import sqlite3
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from typing import NamedTuple

from . import _cliutil
from .scope import store
from .scope.errors import ScopeError

STAGING_SUFFIX = ".staging"

SNAPSHOT_SUFFIX = ".snapshot"

ABANDONED_AFTER = 12 * 3600

LOCK_WAIT_MS = 1000


class CopyRejected(ScopeError):
    """A copy that was made but did not verify; the destination still holds what it held."""


class SnapshotTimeout(ScopeError):
    """A live snapshot abandoned at its deadline; the destination still holds what it held."""


class Stopped(BaseException):
    """SIGTERM arrived during a copy; raised so the copy unwinds and removes its staging file."""


@contextlib.contextmanager
def stopping_on_sigterm() -> Iterator[None]:
    """While copies run, SIGTERM raises Stopped, so each copy's finally removes its staging file.

    Without this, SIGTERM ends Python at once and leaves the staging file for a later copy to
    remove after ABANDONED_AFTER. Only the main thread can take a signal; elsewhere this does
    nothing.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def stop(signum: int, _frame: object) -> None:
        raise Stopped("stopped by signal %d" % signum)

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


class SameFile(ScopeError):
    """A copy refused before it began, because its destination is its source under another name."""


class Verified(NamedTuple):
    note: str
    inode: int
    size: int


class Identity(NamedTuple):
    real: str
    inode: tuple[int, int] | None


def identity(path: str) -> Identity:
    """path's real path, and its (st_dev, st_ino) when it exists."""
    real = os.path.realpath(path)
    try:
        held = os.stat(real)
    except OSError:
        return Identity(real, None)
    return Identity(real, (held.st_dev, held.st_ino))


def same_place(one: Identity, other: Identity) -> bool:
    """Whether two identities are one file or directory, reached through any link or mount."""
    return one.real == other.real or (one.inode is not None and one.inode == other.inode)


def copy_bytes(src: str, dst: str, before: os.stat_result | None = None) -> None:
    """Write src's bytes into dst, and refuse them if src changed after `before` was taken."""
    before = before or os.stat(src)
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        while True:
            chunk = fin.read(8 << 20)
            if not chunk:
                break
            fout.write(chunk)
        fout.flush()
        os.fsync(fout.fileno())
    after = os.stat(src)
    if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
        raise ScopeError(
            "%s was written while it was being copied, so the copy is not trustworthy. It "
            "looked quiescent, so something other than the collector touched it, most likely a merge or a "
            "refresh. Run this again once that has finished."
            % os.path.basename(src))


def same_filesystem(src: str, dst: str) -> bool:
    try:
        return os.stat(src).st_dev == os.stat(os.path.dirname(dst) or ".").st_dev
    except OSError:
        return False


def snapshot(src: str, into: str, nolock: bool | None,
             timeout: float = _cliutil.SNAPSHOT_TIMEOUT) -> None:
    """Copy src into `into` with SQLite's backup API, and give up after timeout seconds in all.

    A step that cannot lock src waits LOCK_WAIT_MS and is tried again, and the deadline is
    checked after every step, so a source held under an exclusive lock, or one written so often
    that the copy keeps starting over, raises SnapshotTimeout about a second after the deadline.
    """
    deadline = time.monotonic() + timeout

    def progress(status: int, _remaining: int, _total: int) -> None:
        if status != sqlite3.SQLITE_DONE and time.monotonic() >= deadline:
            raise SnapshotTimeout(
                "%s gave no complete snapshot within %gs: it stayed locked, or was written so "
                "often that the copy kept starting over. Nothing was replaced; run this again "
                "later, or allow more time with --timeout." % (os.path.basename(src), timeout))

    source = store.connect(src, nolock=nolock, read_only=True)
    try:
        source.execute("PRAGMA busy_timeout=%d" % LOCK_WAIT_MS)
        target = sqlite3.connect(into)
        try:
            source.backup(target, pages=4096, progress=progress, sleep=0.05)
        finally:
            target.close()
    finally:
        source.close()


def checks_out(path: str, expect_rows: int | None, nolock: bool | None,
               table: str = "archived_jobs") -> tuple[bool, str]:
    """Whether path opens, passes quick_check, and holds expect_rows rows (any if None)."""
    try:
        db = store.connect(path, nolock=nolock, read_only=True)
    except (sqlite3.Error, OSError, store.StoreError) as exc:
        return False, "will not open: %s" % exc
    try:
        verdict = db.execute("PRAGMA quick_check(1)").fetchone()[0]
        if verdict != "ok":
            return False, "quick_check says %s" % verdict
        rows = db.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0]
    except (sqlite3.Error, store.StoreError) as exc:
        return False, "cannot be read: %s" % exc
    finally:
        db.close()
    if expect_rows is not None and rows != expect_rows:
        return False, "holds %d row(s), the source has %d" % (rows, expect_rows)
    return True, "%d row(s)" % rows


def beside(path: str, suffix: str) -> str:
    """A new empty file in path's directory, named so that no reader or keepalive takes it.

    Files of this kind for the same path that have not changed for ABANDONED_AFTER are removed
    first: a copy that was killed leaves its file behind, and a younger one may still be in use.
    """
    folder = os.path.dirname(os.path.abspath(path))
    prefix = ".%s." % os.path.basename(path)
    cutoff = time.time() - ABANDONED_AFTER
    try:
        names = os.listdir(folder)
    except OSError:
        names = []
    for name in names:
        if not (name.startswith(prefix) and name.endswith(suffix)):
            continue
        try:
            if os.path.getmtime(os.path.join(folder, name)) < cutoff:
                os.unlink(os.path.join(folder, name))
        except OSError:
            pass
    handle, made = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=folder)
    os.close(handle)
    return made


def _remove(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _sync_directory(folder: str) -> None:
    """fsync a directory so a rename in it survives a crash; a filesystem may refuse, harmlessly."""
    try:
        handle = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(handle)
    except OSError:
        pass
    finally:
        os.close(handle)


def publish(staging: str, dst: str) -> None:
    """Rename a finished file over dst, synced first, so dst is either the old file or this one."""
    handle = os.open(staging, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)
    os.replace(staging, dst)
    _sync_directory(os.path.dirname(os.path.abspath(dst)))


def publish_text(path: str, text: str, prepare: Callable[[str], None] | None = None) -> None:
    """Replace path with text through a staging file beside it, so path is never half written."""
    staging = beside(path, STAGING_SUFFIX)
    try:
        with open(staging, "w") as handle:
            handle.write(text)
        if prepare is not None:
            prepare(staging)
        publish(staging, path)
    finally:
        _remove(staging)


def _rows(path: str, nolock: bool | None, table: str) -> int:
    db = store.connect(path, nolock=nolock, read_only=True)
    try:
        return db.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0]
    finally:
        db.close()


def _copy_quiescent(src: str, staging: str, nolock: bool | None, table: str) -> int:
    before = os.stat(src)
    expect = _rows(src, nolock, table)
    copy_bytes(src, staging, before)
    return expect


def _copy_live(src: str, staging: str, nolock: bool | None, local: bool,
               table: str, timeout: float) -> int | None:
    if local:
        snapshot(src, staging, nolock, timeout=timeout)
        return None
    staged = beside(src, SNAPSHOT_SUFFIX)
    try:
        snapshot(src, staged, nolock, timeout=timeout)
        expect = _rows(staged, nolock, table)
        copy_bytes(staged, staging)
    finally:
        _remove(staged)
    return expect


def replace_verified(src: str, dst: str, nolock: bool | None, quiescent: bool,
                     table: str = "archived_jobs", verify_nolock: bool | None = None,
                     prepare: Callable[[str], None] | None = None,
                     timeout: float = _cliutil.SNAPSHOT_TIMEOUT) -> Verified:
    """Copy src over dst, and say what verified the copy and which file now holds it.

    The copy is made in a staging file beside dst and verified there with quick_check, which
    reads only the copy, and against a row count read from the same bytes that were copied;
    only a copy that verified is renamed over dst. On any failure dst holds what it held and
    the staging file is gone. CopyRejected means the copy was made but did not verify. A
    quiescent src is byte-copied; a live one is snapshotted with the backup API, beside src
    first when dst is on another filesystem. A snapshot that takes longer than timeout seconds,
    lock waits included, raises SnapshotTimeout. A dst that is src under any name raises
    SameFile before anything is staged: renaming a snapshot over src would lose what a writer
    commits after the snapshot.
    """
    if same_place(identity(src), identity(dst)):
        raise SameFile(
            "%s is %s under another name. Copying a database over itself replaces it with a "
            "snapshot and loses whatever a writer commits after that snapshot, so nothing was "
            "copied." % (dst, src))
    local = same_filesystem(src, dst)
    staging = beside(dst, STAGING_SUFFIX)
    try:
        expect = (_copy_quiescent(src, staging, nolock, table) if quiescent
                  else _copy_live(src, staging, nolock, local, table, timeout))
        good, why = checks_out(staging, expect, verify_nolock, table=table)
        if not good:
            raise CopyRejected(why)
        if prepare is not None:
            prepare(staging)
        held = os.stat(staging)
        publish(staging, dst)
        return Verified(why, held.st_ino, held.st_size)
    finally:
        _remove(staging)
