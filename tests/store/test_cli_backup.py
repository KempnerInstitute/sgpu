import os
import signal
import sqlite3
import threading
import time
from contextlib import closing

import pytest

from sgpu import _sqlitecopy
from sgpu.scope import store
from sgpu.store import cli
from tests import stopped_child

TWO_DAYS = 2 * 86400


def _shard(path, age=TWO_DAYS):
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, 60, "")
        store.write_run(db, cluster="", step=60, job=store.Job(
            jobid_raw=1, run_start=1_000_000, jobid="1", state="COMPLETED",
            partition="kempner", user="alice", gpus_alloc=1, nodes=1,
            started_at=1_000_000, ended_at=1_000_600, elapsed_s=600))
    _age(path, age)
    return path


def _age(path, seconds):
    when = time.time() - seconds
    os.utime(str(path), (when, when))


def _archive(tmp_path):
    root = tmp_path / "arch"
    root.mkdir()
    _shard(root / "series-2026-01.sqlite3")
    return root


def test_a_shard_that_is_not_a_database_fails_without_stopping_the_others(tmp_path, capsys):
    root = _archive(tmp_path)
    junk = root / "series-2026-02.sqlite3"
    junk.write_bytes(b"this is not a database" * 256)
    _age(junk, TWO_DAYS)
    code = cli.main(["backup", "--store", str(root)])
    said = capsys.readouterr()
    assert code == 1
    assert "series-2026-02.sqlite3   FAILED:" in said.err and "not a database" in said.err
    assert "series-2026-01.sqlite3   copied (quiescent, byte copy)" in said.out, said.out
    assert "1 copied, 0 already current, 1 failed" in said.out
    assert not (root / cli.BACKUP_DIR / "series-2026-02.sqlite3").exists()


def _torn(src, dst, before=None):
    with open(src, "rb") as whole, open(dst, "wb") as part:
        part.write(whole.read(100))


def _leftovers(folder):
    return sorted(name for name in os.listdir(str(folder)) if name.startswith("."))


def test_a_copy_that_does_not_verify_is_reported_as_bad(tmp_path, monkeypatch, capsys):
    root = _archive(tmp_path)
    monkeypatch.setattr(_sqlitecopy, "copy_bytes", _torn)
    code = cli.main(["backup", "--store", str(root)])
    said = capsys.readouterr()
    assert code == 1
    assert "series-2026-01.sqlite3   COPY IS BAD:" in said.err, said.err
    assert "0 copied, 0 already current, 1 failed" in said.out
    assert not (root / cli.BACKUP_DIR / "series-2026-01.sqlite3").exists()
    assert _leftovers(root / cli.BACKUP_DIR) == [], "the staging file was left behind"


def test_a_shard_that_vanished_before_its_copy_is_reported(tmp_path, capsys):
    root = _archive(tmp_path)
    (root / "series-2026-02.sqlite3").symlink_to(tmp_path / "gone.sqlite3")
    code = cli.main(["backup", "--store", str(root)])
    said = capsys.readouterr()
    assert code == 1
    assert "series-2026-02.sqlite3   cannot be read:" in said.err, said.err
    assert "1 copied, 0 already current, 1 failed" in said.out


def test_touch_only_counts_a_copy_it_cannot_touch_as_failed(tmp_path, capsys):
    into = tmp_path / "copies"
    into.mkdir()
    _shard(into / "series-2026-01.sqlite3", age=60 * 86400)
    (into / "series-2026-02.sqlite3").symlink_to(tmp_path / "gone.sqlite3")
    code = cli.main(["backup", "--into", str(into), "--touch-only"])
    out = capsys.readouterr().out
    assert code == 1
    assert "series-2026-01.sqlite3   touched" in out, out
    assert "series-2026-02.sqlite3   could not touch (" in out
    assert "1 copy date(s) moved forward, 1 failed" in out
    assert time.time() - os.path.getmtime(str(into / "series-2026-01.sqlite3")) < 3600


def test_touch_only_on_a_destination_that_does_not_exist_fails(tmp_path, capsys):
    code = cli.main(["backup", "--into", str(tmp_path / "nowhere"), "--touch-only"])
    said = capsys.readouterr()
    assert code == 1
    assert "%s cannot be listed" % (tmp_path / "nowhere") in said.err
    assert "0 copy date(s) moved forward, 1 failed" in said.out


def test_touch_only_on_an_empty_destination_says_nothing_has_been_copied_there(tmp_path, capsys):
    (tmp_path / "copies").mkdir()
    assert cli.main(["backup", "--into", str(tmp_path / "copies"), "--touch-only"]) == 0
    out = capsys.readouterr().out
    assert "(nothing copied here yet)" in out
    assert "0 copy date(s) moved forward, 0 failed" in out


def _help(*argv):
    with pytest.raises(SystemExit):
        cli.main(list(argv) + ["--help"])


def test_the_backup_help_names_the_read_only_locations_it_writes_into(capsys):
    _help("backup")
    text = " ".join(capsys.readouterr().out.split())
    assert "beside itself" not in text
    assert "every location of [[store.location]] in scope.toml with access = \"read\"" in text
    assert "with none, <archive>/%s" % cli.BACKUP_DIR in text
    _help()
    listing = " ".join(capsys.readouterr().out.split())
    assert "copy each shard into every read-only [[store.location]]" in listing


def test_a_copy_that_fails_keeps_the_previous_one_and_the_next_backup_copies_again(
        tmp_path, monkeypatch, capsys):
    root = _archive(tmp_path)
    assert cli.main(["backup", "--store", str(root)]) == 0
    copy = root / cli.BACKUP_DIR / "series-2026-01.sqlite3"
    kept = copy.read_bytes()
    _write(root / "series-2026-01.sqlite3", 2)
    _age(root / "series-2026-01.sqlite3", TWO_DAYS)
    real = _sqlitecopy.copy_bytes

    def full(src, dst, before=None):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_sqlitecopy, "copy_bytes", full)
    capsys.readouterr()
    assert cli.main(["backup", "--store", str(root)]) == 1
    assert "series-2026-01.sqlite3   FAILED: [Errno 28] No space left on device" in (
        capsys.readouterr().err)
    assert copy.read_bytes() == kept, "a copy that failed lost the previous one"
    assert _leftovers(copy.parent) == [], "the staging file was left behind"
    monkeypatch.setattr(_sqlitecopy, "copy_bytes", real)
    assert cli.main(["backup", "--store", str(root)]) == 0
    assert "series-2026-01.sqlite3   copied" in capsys.readouterr().out


def test_a_copy_that_did_not_verify_never_counts_as_current(tmp_path, monkeypatch, capsys):
    root = _archive(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(_sqlitecopy, "copy_bytes", _torn)
        assert cli.main(["backup", "--store", str(root)]) == 1
    capsys.readouterr()
    assert cli.main(["backup", "--store", str(root)]) == 0
    out = capsys.readouterr().out
    assert "series-2026-01.sqlite3   copied" in out, out
    assert "up to date" not in out


def _damage(path):
    """Break a b-tree that a row count does not read, so the shard opens and counts but is bad."""
    db = sqlite3.connect(str(path))
    try:
        size = db.execute("PRAGMA page_size").fetchone()[0]
        root = db.execute("SELECT rootpage FROM sqlite_master WHERE name = 'host_scrapes'"
                          ).fetchone()[0]
    finally:
        db.close()
    with open(str(path), "r+b") as raw:
        raw.seek((root - 1) * size + 3)
        raw.write(b"\xff\xff")


@pytest.mark.parametrize("age", [TWO_DAYS, 60], ids=["quiescent", "live"])
@pytest.mark.parametrize("across", [False, True], ids=["same filesystem", "across filesystems"])
def test_a_damaged_but_readable_shard_keeps_the_previous_copy(age, across, tmp_path, monkeypatch,
                                                              capsys):
    root = _archive(tmp_path)
    shard = root / "series-2026-01.sqlite3"
    assert cli.main(["backup", "--store", str(root)]) == 0
    copy = root / cli.BACKUP_DIR / "series-2026-01.sqlite3"
    kept = copy.read_bytes()
    _damage(shard)
    _age(shard, age)
    assert _jobs(shard) == 1, "the damage changed the row count, so this proves less"
    if across:
        monkeypatch.setattr(_sqlitecopy, "same_filesystem", lambda a, b: False)
    capsys.readouterr()

    for _again in range(2):
        assert cli.main(["backup", "--store", str(root)]) == 1
        said = capsys.readouterr()
        assert "series-2026-01.sqlite3   COPY IS BAD: quick_check says" in said.err, said.err
        assert "up to date" not in said.out, "a copy that never verified counted as current"
        assert copy.read_bytes() == kept, "a copy that did not verify replaced a good one"
        assert _leftovers(copy.parent) == [], "the staging file was left behind"
    good, why = _sqlitecopy.checks_out(str(copy), 1, None)
    assert good, why


def test_a_run_written_during_a_live_copy_does_not_fail_its_verification(
        tmp_path, monkeypatch, capsys):
    root = tmp_path / "arch"
    root.mkdir()
    shard = _shard(root / "series-2026-08.sqlite3", age=0)
    real = _sqlitecopy.snapshot

    def busy(src, into, nolock, timeout):
        with closing(store.connect(str(shard))) as db, db:
            store.write_run(db, cluster="", step=60, job=store.Job(
                jobid_raw=2, run_start=1_000_000, jobid="2", state="COMPLETED",
                partition="kempner", user="alice", gpus_alloc=1, nodes=1,
                started_at=1_000_000, ended_at=1_000_600, elapsed_s=600))
        real(src, into, nolock, timeout)

    monkeypatch.setattr(_sqlitecopy, "snapshot", busy)
    code = cli.main(["backup", "--store", str(root)])
    said = capsys.readouterr()
    assert code == 0, said.err
    assert "series-2026-08.sqlite3   copied (live, backup API), verified 2 row(s)" in said.out


def test_a_staging_file_a_killed_copy_left_is_removed_once_it_is_old(tmp_path, capsys):
    root = _archive(tmp_path)
    into = root / cli.BACKUP_DIR
    into.mkdir()
    old = into / ".series-2026-01.sqlite3.abandoned.staging"
    young = into / ".series-2026-01.sqlite3.running.staging"
    old.write_bytes(b"x")
    young.write_bytes(b"x")
    _age(old, TWO_DAYS)
    assert cli.main(["backup", "--store", str(root)]) == 0
    assert _leftovers(into) == [young.name]


def _write(shard, jobid_raw):
    with closing(store.connect(str(shard))) as db, db:
        store.write_run(db, cluster="", step=60, job=store.Job(
            jobid_raw=jobid_raw, run_start=1_000_000, jobid=str(jobid_raw), state="COMPLETED",
            partition="kempner", user="alice", gpus_alloc=1, nodes=1,
            started_at=1_000_000, ended_at=1_000_600, elapsed_s=600))


def _jobs(path):
    with closing(store.connect(str(path), read_only=True)) as db, db:
        return db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone()[0]


def _record(copy):
    return copy.parent / (copy.name + cli.COPY_RECORD)


def test_a_failed_copy_and_a_touch_leave_an_outdated_copy_to_be_copied_again(
        tmp_path, monkeypatch, capsys):
    root = tmp_path / "arch"
    root.mkdir()
    shard = _shard(root / "series-2026-08.sqlite3", age=3600)
    assert cli.main(["backup", "--store", str(root)]) == 0
    copy = root / cli.BACKUP_DIR / "series-2026-08.sqlite3"
    _age(copy, 1800)
    _write(shard, 2)
    real = _sqlitecopy.snapshot

    def full(src, into, nolock, timeout):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_sqlitecopy, "snapshot", full)
    assert cli.main(["backup", "--store", str(root)]) == 1
    assert cli.main(["backup", "--store", str(root), "--touch-only"]) == 0
    assert copy.stat().st_mtime > shard.stat().st_mtime, "the touch did not move the copy past it"
    monkeypatch.setattr(_sqlitecopy, "snapshot", real)
    capsys.readouterr()

    assert cli.main(["backup", "--store", str(root)]) == 0
    out = capsys.readouterr().out
    assert "series-2026-08.sqlite3   copied (live, backup API), verified 2 row(s)" in out, out
    assert _jobs(copy) == 2
    assert cli.main(["backup", "--store", str(root)]) == 0
    assert "series-2026-08.sqlite3   up to date, touched" in capsys.readouterr().out


def test_a_copy_that_something_else_replaced_is_copied_again(tmp_path, capsys):
    root = _archive(tmp_path)
    assert cli.main(["backup", "--store", str(root)]) == 0
    copy = root / cli.BACKUP_DIR / "series-2026-01.sqlite3"
    other = tmp_path / "other.sqlite3"
    other.write_bytes(copy.read_bytes())
    os.replace(str(other), str(copy))
    capsys.readouterr()
    assert cli.main(["backup", "--store", str(root)]) == 0
    assert "series-2026-01.sqlite3   copied" in capsys.readouterr().out


def test_a_copy_without_a_record_is_copied_again_once(tmp_path, capsys):
    root = _archive(tmp_path)
    assert cli.main(["backup", "--store", str(root)]) == 0
    copy = root / cli.BACKUP_DIR / "series-2026-01.sqlite3"
    assert _record(copy).exists()
    _record(copy).unlink()
    capsys.readouterr()
    assert cli.main(["backup", "--store", str(root), "--dry-run"]) == 0
    assert "series-2026-01.sqlite3   would copy" in capsys.readouterr().out
    assert cli.main(["backup", "--store", str(root)]) == 0
    assert "series-2026-01.sqlite3   copied" in capsys.readouterr().out
    assert cli.main(["backup", "--store", str(root)]) == 0
    assert "series-2026-01.sqlite3   up to date, touched" in capsys.readouterr().out


def test_a_shard_written_during_its_copy_is_copied_again_by_the_next_backup(
        tmp_path, monkeypatch, capsys):
    root = tmp_path / "arch"
    root.mkdir()
    shard = _shard(root / "series-2026-08.sqlite3", age=0)
    real = _sqlitecopy.snapshot

    def busy(src, into, nolock, timeout):
        real(src, into, nolock, timeout)
        _write(shard, 2)

    with monkeypatch.context() as patch:
        patch.setattr(_sqlitecopy, "snapshot", busy)
        assert cli.main(["backup", "--store", str(root)]) == 0
    capsys.readouterr()
    assert cli.main(["backup", "--store", str(root)]) == 0
    assert "series-2026-08.sqlite3   copied (live, backup API), verified 2 row(s)" in (
        capsys.readouterr().out)


def test_touch_only_moves_the_record_date_with_the_copy(tmp_path, capsys):
    root = _archive(tmp_path)
    assert cli.main(["backup", "--store", str(root)]) == 0
    record = _record(root / cli.BACKUP_DIR / "series-2026-01.sqlite3")
    _age(record, 60 * 86400)
    assert cli.main(["backup", "--store", str(root), "--touch-only"]) == 0
    assert time.time() - record.stat().st_mtime < 3600, "the record would age out and be purged"


def _pending(shard, column="jobid_raw"):
    """A writer holding the shard's write lock, with one more row inserted and not committed."""
    writer = sqlite3.connect(str(shard), isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    table = "archived_jobs"
    names = [row[1] for row in writer.execute("PRAGMA table_info(%s)" % table)]
    picked = ", ".join("%s + 1" % name if name == column else name for name in names)
    writer.execute("INSERT INTO %s (%s) SELECT %s FROM %s"
                   % (table, ", ".join(names), picked, table))
    return writer


def _named(tmp_path, root, spelling):
    if spelling == "plain":
        return root
    if spelling == "dotted":
        (tmp_path / "elsewhere").mkdir()
        return tmp_path / "elsewhere" / ".." / root.name
    (tmp_path / "alias").symlink_to(root)
    return tmp_path / "alias"


@pytest.mark.parametrize("age", [TWO_DAYS, 0], ids=["quiescent", "live"])
@pytest.mark.parametrize("spelling", ["plain", "dotted", "linked directory"])
def test_a_backup_into_the_archive_itself_is_refused_and_a_writer_keeps_its_rows(
        spelling, age, tmp_path, capsys):
    root = tmp_path / "arch"
    root.mkdir()
    shard = _shard(root / "series-2026-08.sqlite3", age=age)
    inode = shard.stat().st_ino
    writer = _pending(shard)
    try:
        code = cli.main(["backup", "--store", str(root), "--into",
                         str(_named(tmp_path, root, spelling))])
        writer.execute("COMMIT")
    finally:
        writer.close()
    assert code == 2
    assert "is the archive %s itself" % root in capsys.readouterr().err
    assert shard.stat().st_ino == inode, "the backup replaced the shard it was copying"
    assert _jobs(shard) == 2, "a run committed during the backup was lost"
    assert _leftovers(root) == [], "the refused backup staged a copy"


def test_a_read_only_location_that_is_the_archive_under_another_name_is_never_written(
        tmp_path, monkeypatch, capsys):
    from sgpu.scope import config as jconfig
    root = _archive(tmp_path)
    shard = root / "series-2026-01.sqlite3"
    inode = shard.stat().st_ino
    (tmp_path / "alias").symlink_to(root)
    config = tmp_path / "scope.toml"
    config.write_text('[[store.location]]\npath = "%s"\naccess = "read-write"\n\n'
                      '[[store.location]]\npath = "%s"\naccess = "read"\n'
                      % (root, tmp_path / "alias"))
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(config))
    monkeypatch.setattr(jconfig, "_active", None)
    for touch in ([], ["--touch-only"]):
        assert cli.main(["backup", "--store", str(root)] + touch) == 2
        assert "error:" in capsys.readouterr().err
    assert shard.stat().st_ino == inode, "the backup replaced the shard it was copying"
    assert not os.path.exists(str(shard) + cli.COPY_RECORD)


def test_a_copy_that_is_a_hard_link_of_its_shard_is_refused(tmp_path, capsys):
    root = _archive(tmp_path)
    shard = root / "series-2026-01.sqlite3"
    into = tmp_path / "copies"
    into.mkdir()
    os.link(str(shard), str(into / shard.name))
    inode = shard.stat().st_ino
    assert cli.main(["backup", "--store", str(root), "--into", str(into)]) == 1
    said = capsys.readouterr()
    assert "series-2026-01.sqlite3   FAILED: %s is %s under another name" % (
        into / shard.name, shard) in said.err, said.err
    assert "0 copied, 0 already current, 1 failed" in said.out
    assert (into / shard.name).stat().st_ino == inode == shard.stat().st_ino
    assert _leftovers(into) == [] and _leftovers(root) == []


@pytest.mark.parametrize("quiescent", [True, False], ids=["byte copy", "backup API"])
@pytest.mark.parametrize("spelling", ["plain", "linked directory", "linked file", "hard link"])
def test_the_copy_helper_refuses_a_destination_that_is_its_source_before_staging(
        spelling, quiescent, tmp_path):
    root = _archive(tmp_path)
    shard = root / "series-2026-01.sqlite3"
    if spelling == "plain":
        dst = shard
    elif spelling == "linked directory":
        (tmp_path / "alias").symlink_to(root)
        dst = tmp_path / "alias" / shard.name
    elif spelling == "linked file":
        dst = tmp_path / "link.sqlite3"
        dst.symlink_to(shard)
    else:
        dst = tmp_path / "linked.sqlite3"
        os.link(str(shard), str(dst))
    inode = shard.stat().st_ino
    with pytest.raises(_sqlitecopy.SameFile, match="under another name"):
        _sqlitecopy.replace_verified(str(shard), str(dst), None, quiescent)
    assert shard.stat().st_ino == inode
    assert _leftovers(root) == [] and _leftovers(tmp_path) == []
    assert _jobs(shard) == 1


def _while_locked(path, call):
    """call() run while another connection holds path under an exclusive lock.

    Returns call's result and whether it was still running after a minute, a deadline of the
    test's own, far past the one under test; the lock is then released so a stuck call ends.
    """
    holder = sqlite3.connect(str(path), isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    done = {}
    worker = threading.Thread(target=lambda: done.update(code=call()), daemon=True)
    try:
        worker.start()
        worker.join(60)
        stuck = worker.is_alive()
    finally:
        holder.execute("ROLLBACK")
        holder.close()
        worker.join(120)
    return done.get("code"), stuck


@pytest.mark.parametrize("across", [False, True], ids=["same filesystem", "across filesystems"])
def test_a_live_shard_held_under_an_exclusive_lock_gives_up_at_its_deadline(
        across, tmp_path, monkeypatch, capsys):
    root = tmp_path / "arch"
    root.mkdir()
    shard = _shard(root / "series-2026-08.sqlite3", age=0)
    assert cli.main(["backup", "--store", str(root)]) == 0
    copy = root / cli.BACKUP_DIR / shard.name
    kept = copy.read_bytes()
    _write(shard, 2)
    if across:
        monkeypatch.setattr(_sqlitecopy, "same_filesystem", lambda a, b: False)
    capsys.readouterr()
    code, stuck = _while_locked(shard, lambda: cli.main(
        ["backup", "--store", str(root), "--timeout", "1"]))
    said = capsys.readouterr()
    assert not stuck, "the backup waited on the lock past its deadline"
    assert code == 1, said.err
    assert ("series-2026-08.sqlite3   FAILED: series-2026-08.sqlite3 gave no complete snapshot "
            "within 1s" in said.err), said.err
    assert "0 copied, 0 already current, 1 failed" in said.out
    assert copy.read_bytes() == kept, "a snapshot that ran out of time replaced the copy"
    assert _leftovers(copy.parent) == [] and _leftovers(root) == []
    assert cli.main(["backup", "--store", str(root)]) == 0
    assert _jobs(copy) == 2, "the next backup did not copy the shard again"


@pytest.mark.parametrize("across", [False, True], ids=["same filesystem", "across filesystems"])
def test_sigterm_during_a_snapshot_removes_its_staging_file_and_keeps_the_copy(across, tmp_path):
    root = tmp_path / "arch"
    root.mkdir()
    shard = _shard(root / "series-2026-08.sqlite3", age=0)
    into = tmp_path / "copies"
    assert cli.main(["backup", "--store", str(root), "--into", str(into)]) == 0
    kept = (into / shard.name).read_bytes()
    _write(shard, 2)
    code = ("from sgpu import _sqlitecopy\n"
            "from sgpu.store import cli\n"
            "%sraise SystemExit(cli.main(['backup', '--store', %r, '--into', %r, "
            "'--timeout', '600']))\n"
            % ("_sqlitecopy.same_filesystem = lambda a, b: False\n" if across else "",
               str(root), str(into)))
    folder, suffix = ((root, _sqlitecopy.SNAPSHOT_SUFFIX) if across
                      else (into, _sqlitecopy.STAGING_SUFFIX))
    appeared, status, err = stopped_child.stopped_while_locked(
        tmp_path, shard, code, folder, suffix)
    assert appeared, "the child never began its snapshot: %s" % err
    assert status == cli.STOPPED_BY_SIGTERM, err
    assert "stopped by signal %d" % signal.SIGTERM in err and "staging file removed" in err
    assert _leftovers(into) == [] and _leftovers(root) == [], "SIGTERM left a staging file"
    assert (into / shard.name).read_bytes() == kept


def test_a_backup_timeout_must_be_above_zero(tmp_path, capsys):
    root = _archive(tmp_path)
    for wrong in ("0", "-5", "nan", "inf", "-inf"):
        assert cli.main(["backup", "--store", str(root), "--timeout=%s" % wrong]) == 2
        assert "--timeout is a finite number of seconds above 0" in capsys.readouterr().err
    assert not (root / cli.BACKUP_DIR).exists()
