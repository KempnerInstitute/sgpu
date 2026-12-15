import os
import signal
import sqlite3
import threading

import pytest

from sgpu import _sqlitecopy
from sgpu.sweep import load_store, replicate, settings
from tests import stopped_child


def _store(path, rows=3):
    db = load_store.connect(str(path))
    try:
        db.executemany(
            "INSERT OR REPLACE INTO job_observations "
            "(run_id, partition, jobid, label, qualified, observed_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [("r1", "kempner", str(n), "idle", 1, "2026-09-03T00:00:00Z")
             for n in range(rows)])
        db.commit()
    finally:
        db.close()
    return path


def _rows(path, table="job_observations"):
    db = sqlite3.connect("file:%s?mode=ro&nolock=1" % path, uri=True)
    try:
        return db.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0]
    finally:
        db.close()


def test_a_replica_holds_what_the_store_holds(tmp_path):
    source = _store(tmp_path / "idle.sqlite3", rows=5)
    into = tmp_path / "bak"
    assert replicate.run(into=str(into), db=str(source)) == 0
    copy = into / "idle.sqlite3"
    assert copy.exists()
    assert _rows(copy) == _rows(source) == 5


def test_a_replica_is_verified_before_it_replaces_the_previous_one(tmp_path, monkeypatch,
                                                                   capsys):
    source = _store(tmp_path / "idle.sqlite3", rows=4)
    into = tmp_path / "bak"
    assert replicate.run(into=str(into), db=str(source)) == 0
    kept = (into / "idle.sqlite3").read_bytes()

    def broken(src, into, nolock, timeout):
        with open(into, "wb") as out:
            out.write(b"not a database")

    monkeypatch.setattr(_sqlitecopy, "snapshot", broken)
    capsys.readouterr()
    assert replicate.run(into=str(into), db=str(source)) == 1
    assert "COPY IS BAD" in capsys.readouterr().err
    assert (into / "idle.sqlite3").read_bytes() == kept, "a bad copy replaced a good replica"
    assert os.listdir(str(into)) == ["idle.sqlite3"], "the staging file was left behind"


def test_a_row_written_during_replication_does_not_fail_its_verification(tmp_path,
                                                                        monkeypatch):
    source = _store(tmp_path / "idle.sqlite3", rows=3)
    into = tmp_path / "bak"
    monkeypatch.setattr(_sqlitecopy, "same_filesystem", lambda a, b: False)
    real = _sqlitecopy.snapshot

    def busy(src, staged, nolock, timeout):
        _store(source, rows=4)
        real(src, staged, nolock, timeout)

    monkeypatch.setattr(_sqlitecopy, "snapshot", busy)
    assert replicate.run(into=str(into), db=str(source)) == 0
    assert _rows(into / "idle.sqlite3") == 4


def test_replication_stages_beside_the_source_when_it_crosses_a_boundary(tmp_path,
                                                                        monkeypatch):
    source = _store(tmp_path / "idle.sqlite3")
    into = tmp_path / "bak"
    monkeypatch.setattr(_sqlitecopy, "same_filesystem", lambda a, b: False)
    staged = []
    real = _sqlitecopy.snapshot
    monkeypatch.setattr(_sqlitecopy, "snapshot",
                        lambda s, dst, nolock, timeout: (staged.append(dst)
                                                         or real(s, dst, nolock, timeout)))

    assert replicate.run(into=str(into), db=str(source)) == 0
    assert len(staged) == 1, staged
    assert os.path.dirname(staged[0]) == str(tmp_path), "the snapshot crossed the boundary"
    assert os.path.basename(staged[0]).startswith(".idle.sqlite3."), staged
    assert not os.path.exists(staged[0]), "the staged snapshot was left behind"
    assert _rows(into / "idle.sqlite3") == 3
    assert os.listdir(str(into)) == ["idle.sqlite3"], "the staging file was left behind"


def test_a_store_mode_that_is_not_a_permission_mode_copies_nothing(tmp_path, monkeypatch):
    source = _store(tmp_path / "idle.sqlite3")
    config = tmp_path / "sweep.toml"
    config.write_text('[store]\nmode = "0880"\n')
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(config))
    settings._CONFIG_CACHE.clear()
    with pytest.raises(settings.ConfigError,
                       match=r'\[store\] mode must be an octal file mode from "0000" to "0777"'):
        replicate.run(into=str(tmp_path / "bak"), db=str(source))
    assert not (tmp_path / "bak").exists()


def test_no_replicas_configured_is_not_a_failure(tmp_path, monkeypatch):
    source = _store(tmp_path / "idle.sqlite3")
    monkeypatch.delenv("SGPU_SWEEP_DB_REPLICAS", raising=False)
    monkeypatch.setenv("SGPU_SWEEP_DB", str(source))
    assert replicate.run() == 0


def test_a_store_that_is_not_there_is_said_rather_than_copied(tmp_path):
    assert replicate.run(into=str(tmp_path / "bak"),
                         db=str(tmp_path / "absent.sqlite3")) == 1


def test_the_copy_is_readable_with_locking_disabled(tmp_path):
    source = _store(tmp_path / "idle.sqlite3", rows=2)
    into = tmp_path / "bak"
    assert replicate.run(into=str(into), db=str(source)) == 0
    good, why = _sqlitecopy.checks_out(str(into / "idle.sqlite3"), 2, True,
                                       table=replicate.COUNTED)
    assert good, why


def _damage(path):
    """Break a b-tree that the row count does not read, so the store opens and counts but is bad."""
    db = sqlite3.connect(str(path))
    try:
        size = db.execute("PRAGMA page_size").fetchone()[0]
        root = db.execute("SELECT rootpage FROM sqlite_master WHERE tbl_name <> ? "
                          "AND rootpage > 1 ORDER BY rootpage LIMIT 1",
                          (replicate.COUNTED,)).fetchone()[0]
    finally:
        db.close()
    with open(str(path), "r+b") as raw:
        raw.seek((root - 1) * size + 3)
        raw.write(b"\xff\xff")


def test_a_damaged_store_does_not_replace_a_replica_across_a_boundary(tmp_path, monkeypatch,
                                                                     capsys):
    source = _store(tmp_path / "idle.sqlite3", rows=3)
    into = tmp_path / "bak"
    assert replicate.run(into=str(into), db=str(source)) == 0
    kept = (into / "idle.sqlite3").read_bytes()
    _damage(source)
    assert _rows(source) == 3, "the damage changed the row count, so this proves less"
    monkeypatch.setattr(_sqlitecopy, "same_filesystem", lambda a, b: False)
    capsys.readouterr()

    assert replicate.run(into=str(into), db=str(source)) == 1
    assert "COPY IS BAD: quick_check says" in capsys.readouterr().err
    assert (into / "idle.sqlite3").read_bytes() == kept, "a damaged copy replaced a good replica"
    assert os.listdir(str(into)) == ["idle.sqlite3"], "the staging file was left behind"


def test_a_copy_is_checked_page_by_page_and_row_by_row(tmp_path):
    source = _store(tmp_path / "idle.sqlite3", rows=3)
    good, why = _sqlitecopy.checks_out(str(source), 99, True, table=replicate.COUNTED)
    assert not good and "holds 3 row(s)" in why, why
    good, why = _sqlitecopy.checks_out(str(source), 3, True, table=replicate.COUNTED)
    assert good and why == "3 row(s)", why
    _damage(source)
    good, why = _sqlitecopy.checks_out(str(source), 3, True, table=replicate.COUNTED)
    assert not good and "quick_check says" in why, why


def _pending(path):
    """A writer holding the store's write lock, with one more observation not committed yet."""
    writer = sqlite3.connect(str(path), isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("INSERT INTO job_observations (run_id, partition, jobid, label, qualified, "
                   "observed_at) VALUES ('r2', 'kempner', '99', 'idle', 1, "
                   "'2026-09-03T01:00:00Z')")
    return writer


@pytest.mark.parametrize("named", ["--into its own directory", "--into a linked directory",
                                   "a configured replica through a link"])
def test_a_replica_that_is_the_store_itself_is_refused_and_a_writer_keeps_its_rows(
        named, tmp_path, monkeypatch, capsys):
    source = _store(tmp_path / "idle.sqlite3", rows=3)
    inode = source.stat().st_ino
    (tmp_path / "alias").symlink_to(tmp_path)
    into = ""
    if named == "--into its own directory":
        into = str(tmp_path)
    elif named == "--into a linked directory":
        into = str(tmp_path / "alias")
    else:
        monkeypatch.setenv("SGPU_SWEEP_DB_REPLICAS", "%s:%s" % (
            tmp_path / "bak" / "idle.sqlite3", tmp_path / "alias" / "idle.sqlite3"))
    writer = _pending(source)
    try:
        code = replicate.run(into=into, db=str(source))
        writer.execute("COMMIT")
    finally:
        writer.close()
    assert code == 2
    assert "is the store %s itself" % source in capsys.readouterr().err
    assert source.stat().st_ino == inode, "replication replaced the store it was copying"
    assert _rows(source) == 4, "an observation committed during replication was lost"
    assert not (tmp_path / "bak").exists(), "a replica was written before the refusal"
    assert sorted(os.listdir(str(tmp_path))) == ["alias", "idle.sqlite3"]


@pytest.mark.parametrize("across", [False, True], ids=["same filesystem", "across filesystems"])
def test_a_store_held_under_an_exclusive_lock_gives_up_at_its_deadline(
        across, tmp_path, monkeypatch, capsys):
    source = _store(tmp_path / "idle.sqlite3", rows=3)
    into = tmp_path / "bak"
    assert replicate.run(into=str(into), db=str(source)) == 0
    kept = (into / "idle.sqlite3").read_bytes()
    _store(source, rows=4)
    if across:
        monkeypatch.setattr(_sqlitecopy, "same_filesystem", lambda a, b: False)
    capsys.readouterr()
    holder = sqlite3.connect(str(source), isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    done = {}
    worker = threading.Thread(target=lambda: done.update(
        code=replicate.run(into=str(into), db=str(source), timeout=1)), daemon=True)
    try:
        worker.start()
        worker.join(60)
        stuck = worker.is_alive()
    finally:
        holder.execute("ROLLBACK")
        holder.close()
        worker.join(120)
    err = capsys.readouterr().err
    assert not stuck, "replication waited on the lock past its deadline"
    assert done == {"code": 1}, err
    assert "failed: SnapshotTimeout: idle.sqlite3 gave no complete snapshot within 1s" in err
    assert (into / "idle.sqlite3").read_bytes() == kept, "a timed-out copy replaced the replica"
    assert os.listdir(str(into)) == ["idle.sqlite3"], "the staging file was left behind"
    assert sorted(os.listdir(str(tmp_path))) == ["bak", "idle.sqlite3"], "a snapshot was left"


def test_sigterm_during_a_snapshot_removes_its_staging_file_and_keeps_the_replica(tmp_path):
    source = _store(tmp_path / "idle.sqlite3", rows=3)
    into = tmp_path / "bak"
    assert replicate.run(into=str(into), db=str(source)) == 0
    kept = (into / "idle.sqlite3").read_bytes()
    _store(source, rows=4)
    code = ("from sgpu.sweep import replicate\n"
            "raise SystemExit(replicate.run(into=%r, db=%r, timeout=600))\n"
            % (str(into), str(source)))
    appeared, status, err = stopped_child.stopped_while_locked(
        tmp_path, source, code, into, _sqlitecopy.STAGING_SUFFIX)
    assert appeared, "the child never began its snapshot: %s" % err
    assert status == replicate.STOPPED_BY_SIGTERM, err
    assert "stopped by signal %d" % signal.SIGTERM in err and "staging file removed" in err
    assert os.listdir(str(into)) == ["idle.sqlite3"], "SIGTERM left a staging file"
    assert (into / "idle.sqlite3").read_bytes() == kept


def test_the_replicate_step_passes_its_timeout_and_refuses_one_that_is_not_above_zero(
        tmp_path, monkeypatch, capsys):
    from sgpu.sweep import cli
    source = _store(tmp_path / "idle.sqlite3")
    asked = {}
    real = replicate.run
    monkeypatch.setattr(replicate, "run", lambda **kwargs: asked.update(kwargs) or 0)
    assert cli.invoke(["replicate", "--db", str(source), "--into", str(tmp_path / "bak"),
                       "--timeout", "7"]) == 0
    assert asked["timeout"] == 7
    monkeypatch.setattr(replicate, "run", real)
    for wrong in (0, -5, float("nan"), float("inf"), float("-inf")):
        assert replicate.run(into=str(tmp_path / "bak"), db=str(source), timeout=wrong) == 2
        assert "--timeout is a finite number of seconds above 0" in capsys.readouterr().err
    assert not (tmp_path / "bak").exists()
