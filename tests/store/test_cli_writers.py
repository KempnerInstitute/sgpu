import fcntl
import hashlib
import os
import sqlite3
import threading
from contextlib import closing

import pytest

from sgpu import _lockprobe
from sgpu.scope import config as jconfig
from sgpu.scope import store
from sgpu.store import cli, collect

AUGUST = 1_785_542_400


class _Run:
    def __init__(self, raw, start, end):
        self.jobid, self.jobid_raw = str(raw), raw
        self.start, self.end, self.duration = start, end, end - start
        self.gpus, self.unfinished = 1, False
        self.state, self.partition, self.user = "COMPLETED", "kempner", "alice"
        self.account, self.qos, self.gpu_model, self.nodes = "new_lab", "normal", "H200", "1"
        self.submitted, self.eligible = start - 3600, start - 1800
        self.timelimit, self.timelimit_s = "1-00:00:00", 86400
        self.cpus, self.mem_bytes = 16, 64 * 1024 ** 3


@pytest.fixture
def sacct(monkeypatch):
    """sinfo and sacct knowing one run, and an endpoint a test never reaches."""
    runs = [_Run(41, AUGUST, AUGUST + 600)]
    monkeypatch.setattr(collect, "known_partitions", lambda timeout: ["kempner"])
    monkeypatch.setattr(collect, "runs_ending_in",
                        lambda began, ended, partitions, timeout, report_failures=False: (
                            [r for r in runs if began <= r.end <= ended], 0))
    monkeypatch.setattr(collect, "fetch_run",
                        lambda *a, **k: pytest.fail("a refused writer reached Prometheus"))
    return runs


def _shard(path, account="old_lab"):
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, 60, "")
        store.write_run(db, cluster="", step=60, job=store.Job(
            jobid_raw=41, run_start=AUGUST, jobid="41", state="COMPLETED", partition="kempner",
            user="alice", account=account, gpus_alloc=1, nodes=1, started_at=AUGUST,
            ended_at=AUGUST + 600, elapsed_s=600))
    return path


def _part(parts):
    part = _shard(parts / "01-2026-08-1.sqlite3", account="part_lab")
    (parts / (part.name + cli.DONE_SUFFIX)).write_text("")
    return part


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _columns(path):
    with closing(sqlite3.connect(str(path))) as db, db:
        return {row[1] for row in db.execute("PRAGMA table_info(archived_jobs)")}


WRITERS = {
    "collect": lambda arch, parts: ["collect", "--store", str(arch), "--month", "2026-08"],
    "merge": lambda arch, parts: ["merge", "--parts", str(parts), "--into", str(arch)],
    "refresh-identity": lambda arch, parts: ["refresh-identity", "--month", "2026-08",
                                             "--store", str(arch)],
}


def _site(tmp_path):
    arch, parts = tmp_path / "arch", tmp_path / "parts"
    arch.mkdir()
    parts.mkdir()
    _part(parts)
    return arch, parts, _shard(arch / "series-2026-08.sqlite3")


def _locked(directory):
    """Another command's hold on the archive's writer lock."""
    handle = open(directory / cli.LOCK_NAME, "a+")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


@pytest.mark.parametrize("command", sorted(WRITERS))
def test_every_command_that_writes_the_archive_refuses_while_another_holds_its_lock(
        command, tmp_path, sacct, capsys):
    arch, parts, shard = _site(tmp_path)
    before = _digest(shard)
    holder = _locked(arch)
    try:
        assert cli.main(WRITERS[command](arch, parts)) == 2
    finally:
        holder.close()
    assert "already writing %s" % arch in capsys.readouterr().err
    assert _digest(shard) == before, "%s wrote while another command held the lock" % command


@pytest.mark.parametrize("command", sorted(WRITERS))
def test_a_dry_run_of_every_writer_neither_waits_for_the_lock_nor_writes(
        command, tmp_path, sacct, capsys):
    arch, parts, shard = _site(tmp_path)
    before = _digest(shard)
    holder = _locked(arch)
    try:
        assert cli.main(WRITERS[command](arch, parts) + ["--dry-run"]) == 0
    finally:
        holder.close()
    assert _digest(shard) == before, "a dry run of %s wrote the shard" % command


@pytest.mark.parametrize("command", sorted(WRITERS))
def test_every_writer_refuses_before_writing_when_the_lock_service_does_not_answer(
        command, tmp_path, monkeypatch, sacct, capsys):
    arch, parts = tmp_path / "arch", tmp_path / "parts"
    arch.mkdir()
    parts.mkdir()
    _part(parts)
    before = {}
    if command == "refresh-identity":
        shard = _shard(arch / "series-2026-08.sqlite3")
        before[shard.name] = shard.read_bytes()
    monkeypatch.setenv("SGPU_LOCK_PROBE_SECONDS", "0.5")
    monkeypatch.setattr(_lockprobe, "CHILD_CODE", "import time\ntime.sleep(30)\n")
    monkeypatch.setattr(_lockprobe, "_PASSED", set())
    assert cli.main(WRITERS[command](arch, parts)) == 2
    assert "did not answer in 0.5 s, so nothing was opened or written" in capsys.readouterr().err
    assert {path.name: path.read_bytes() for path in arch.iterdir()} == before
    assert not (arch / cli.LOCK_NAME).exists()


def test_a_refresh_takes_the_lock_and_gives_it_back(tmp_path, sacct, capsys):
    _arch, _parts, shard = _site(tmp_path)
    assert cli.main(WRITERS["refresh-identity"](tmp_path / "arch", None)) == 0
    assert (tmp_path / "arch" / cli.LOCK_NAME).exists()
    assert not cli._HELD, "the refresh left its lock held"
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        assert db.execute("SELECT account FROM archived_jobs").fetchone()[0] == "new_lab"


def _older_shard(path):
    """A shard written before the later archived_jobs columns existed."""
    _shard(path)
    later = {column for table, column, _decl in store.LATER_COLUMNS if table == "archived_jobs"}
    db = sqlite3.connect(str(path))
    try:
        keep = [row[1] for row in db.execute("PRAGMA table_info(archived_jobs)")
                if row[1] not in later]
        db.executescript(
            "DROP VIEW job_quality; DROP VIEW job_window_cover; "
            "CREATE TABLE older AS SELECT %s FROM archived_jobs; DROP TABLE archived_jobs; "
            "ALTER TABLE older RENAME TO archived_jobs;" % ", ".join(keep))
    finally:
        db.close()
    return path


def test_a_dry_run_refresh_reads_an_older_shard_without_upgrading_it(tmp_path, sacct, capsys):
    shard = _older_shard(tmp_path / "series-2026-08.sqlite3")
    before = _digest(shard)
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(tmp_path),
                     "--dry-run"]) == 0
    assert "would update 1 of 1 archived run(s)" in capsys.readouterr().out
    assert "qos" not in _columns(shard) and _digest(shard) == before, "a dry run upgraded it"


def test_a_refresh_upgrades_an_older_shard_and_fills_it(tmp_path, sacct, capsys):
    shard = _older_shard(tmp_path / "series-2026-08.sqlite3")
    assert cli.main(["refresh-identity", "--month", "2026-08", "--store", str(tmp_path)]) == 0
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        assert tuple(db.execute("SELECT account, qos FROM archived_jobs").fetchone()) == (
            "new_lab", "normal")


@pytest.fixture
def read_only_copy(tmp_path, monkeypatch):
    """A scope config naming a read-write archive and a read-only copy of it."""
    primary, copy = tmp_path / "primary", tmp_path / "copy"
    primary.mkdir()
    copy.mkdir()
    config = tmp_path / "scope.toml"
    config.write_text('[[store.location]]\npath = "%s"\naccess = "read-write"\n\n'
                      '[[store.location]]\npath = "%s"\naccess = "read"\n' % (primary, copy))
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(config))
    monkeypatch.setattr(jconfig, "_active", None)
    return copy


@pytest.mark.parametrize("command", sorted(WRITERS))
def test_no_writer_writes_into_a_location_configured_read_only(
        command, tmp_path, read_only_copy, sacct, capsys):
    parts = tmp_path / "parts"
    parts.mkdir()
    _part(parts)
    shard = _shard(read_only_copy / "series-2026-08.sqlite3")
    before = _digest(shard)
    assert cli.main(WRITERS[command](read_only_copy, parts)) == 2
    assert "access = 'read'" in capsys.readouterr().err
    assert _digest(shard) == before
    assert not (read_only_copy / cli.LOCK_NAME).exists()


def test_a_merge_into_a_directory_not_made_yet_makes_it(tmp_path, capsys):
    parts = tmp_path / "parts"
    parts.mkdir()
    _part(parts)
    into = tmp_path / "new-arch"
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into)]) == 0
    assert (into / "series-2026-08.sqlite3").exists()


def test_a_collect_into_a_directory_not_made_yet_makes_it_and_holds_its_lock(
        tmp_path, sacct, capsys):
    target = tmp_path / "new-arch"
    assert cli.main(["collect", "--store", str(target), "--month", "2026-03"]) == 0
    assert "nothing due" in capsys.readouterr().out
    assert (target / cli.LOCK_NAME).exists()


def _out_argv(arch, out, month="2026-08"):
    return ["collect", "--store", str(arch), "--month", month, "--out", str(out)]


def _alias(tmp_path, arch, shard, spelling):
    if spelling == "plain":
        return shard
    if spelling == "dotted":
        return tmp_path / "parts" / ".." / "arch" / shard.name
    if spelling == "linked directory":
        (tmp_path / "alias").symlink_to(arch)
        return tmp_path / "alias" / shard.name
    if spelling == "linked file":
        (tmp_path / "link.sqlite3").symlink_to(shard)
        return tmp_path / "link.sqlite3"
    (tmp_path / "elsewhere").mkdir()
    os.link(str(shard), str(tmp_path / "elsewhere" / "01-2026-08-1.sqlite3"))
    return tmp_path / "elsewhere" / "01-2026-08-1.sqlite3"


@pytest.mark.parametrize("spelling", ["plain", "dotted", "linked directory", "linked file",
                                      "hard link"])
def test_collect_out_refuses_every_name_for_an_archive_shard(
        spelling, tmp_path, sacct, capsys):
    arch, _parts, shard = _site(tmp_path)
    out = _alias(tmp_path, arch, shard, spelling)
    before = _digest(shard)
    holder = _locked(arch)
    try:
        assert cli.main(_out_argv(arch, out)) == 2
        assert cli.main(_out_argv(arch, out) + ["--dry-run"]) == 2
    finally:
        holder.close()
    assert "where shards live" in capsys.readouterr().err
    assert _digest(shard) == before, "a collect --out wrote a shard past the archive's lock"


def test_collect_out_refuses_a_new_file_in_the_archive_directory(tmp_path, sacct, capsys):
    arch, _parts, _shard_path = _site(tmp_path)
    assert cli.main(_out_argv(arch, arch / "01-2026-03-1.sqlite3", "2026-03")) == 2
    assert "where shards live" in capsys.readouterr().err
    assert not (arch / "01-2026-03-1.sqlite3").exists()


def test_collect_out_refuses_a_linked_read_only_location(
        tmp_path, read_only_copy, sacct, capsys):
    primary = tmp_path / "primary"
    (tmp_path / "copy-alias").symlink_to(read_only_copy)
    out = tmp_path / "copy-alias" / "01-2026-03-1.sqlite3"
    assert cli.main(_out_argv(primary, out, "2026-03")) == 2
    assert "access = 'read'" in capsys.readouterr().err
    assert os.listdir(str(read_only_copy)) == []


def _scope(tmp_path, monkeypatch, *locations, timeout=None):
    """A scope config listing these (path, access) locations, read afresh."""
    config = tmp_path / "scope.toml"
    text = "" if timeout is None else "[store]\ntimeout = %d\n\n" % timeout
    config.write_text(text + "\n".join('[[store.location]]\npath = "%s"\naccess = "%s"\n'
                                       % (path, access) for path, access in locations))
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(config))
    monkeypatch.setattr(jconfig, "_active", None)


@pytest.fixture
def read_only_alias(tmp_path, monkeypatch):
    """A read-only copy that scope.toml names only through a link to it."""
    primary, copy = tmp_path / "primary", tmp_path / "copy"
    primary.mkdir()
    copy.mkdir()
    (tmp_path / "copy-alias").symlink_to(copy)
    _scope(tmp_path, monkeypatch, (primary, "read-write"), (tmp_path / "copy-alias", "read"))
    return copy


@pytest.mark.parametrize("command", sorted(WRITERS))
def test_no_writer_writes_into_a_read_only_location_that_scope_names_through_a_link(
        command, tmp_path, read_only_alias, sacct, capsys):
    parts = tmp_path / "parts"
    parts.mkdir()
    _part(parts)
    shard = _shard(read_only_alias / "series-2026-08.sqlite3")
    before = _digest(shard)
    assert cli.main(WRITERS[command](read_only_alias, parts)) == 2
    assert "access = 'read' as %s" % (tmp_path / "copy-alias") in capsys.readouterr().err
    assert _digest(shard) == before
    assert not (read_only_alias / cli.LOCK_NAME).exists()


def test_collect_out_refuses_a_read_only_location_that_scope_names_through_a_link(
        tmp_path, read_only_alias, sacct, capsys):
    out = read_only_alias / "01-2026-03-1.sqlite3"
    assert cli.main(_out_argv(tmp_path / "primary", out, "2026-03")) == 2
    assert "access = 'read'" in capsys.readouterr().err
    assert os.listdir(str(read_only_alias)) == []


def _other_archive(tmp_path, monkeypatch, where, direction):
    """A second archive, not the one selected, named in configuration and in --out differently."""
    other = tmp_path / "other"
    other.mkdir()
    shard = _shard(other / "series-2026-08.sqlite3")
    (tmp_path / "other-alias").symlink_to(other)
    configured, given = ((tmp_path / "other-alias", other) if direction == "config links"
                         else (other, tmp_path / "other-alias"))
    if where == "scope.toml":
        _scope(tmp_path, monkeypatch, (tmp_path / "arch", "read-write"),
               (configured, "read-write"))
    else:
        path = tmp_path / "store.toml"
        path.write_text('[store]\npartitions = ["kempner*"]\ncollect_to = "%s"\n' % configured)
        monkeypatch.setenv("SGPU_STORE_CONFIG", str(path))
    return other, shard, given / shard.name


@pytest.mark.parametrize("direction", ["config links", "argument links"])
@pytest.mark.parametrize("where", ["scope.toml", "store.toml"])
def test_collect_out_refuses_a_shard_of_an_archive_that_is_not_selected(
        where, direction, tmp_path, monkeypatch, sacct, capsys):
    arch, _parts, _shard_path = _site(tmp_path)
    other, shard, out = _other_archive(tmp_path, monkeypatch, where, direction)
    before = _digest(shard)
    holder = _locked(other)
    try:
        assert cli.main(_out_argv(arch, out)) == 2
    finally:
        holder.close()
    assert "where shards live" in capsys.readouterr().err
    assert _digest(shard) == before, "a collect --out wrote past the other archive's lock"
    assert not os.path.exists(str(other / shard.name) + cli.OUT_LOCK_SUFFIX)


def test_collect_out_refuses_a_hard_link_to_a_shard_of_another_archive(
        tmp_path, monkeypatch, sacct, capsys):
    arch, _parts, _shard_path = _site(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    shard = _shard(other / "series-2026-08.sqlite3")
    (tmp_path / "elsewhere").mkdir()
    out = tmp_path / "elsewhere" / "01-2026-08-1.sqlite3"
    os.link(str(shard), str(out))
    before = _digest(shard)
    assert cli.main(_out_argv(arch, out)) == 2
    assert "one file with 2 names" in capsys.readouterr().err
    assert _digest(shard) == before
    assert not os.path.exists(str(out) + cli.OUT_LOCK_SUFFIX)


@pytest.mark.parametrize("command", sorted(WRITERS))
def test_two_writers_through_two_names_of_one_archive_share_its_lock(
        command, tmp_path, sacct, capsys):
    arch, parts, shard = _site(tmp_path)
    (tmp_path / "alias").symlink_to(arch)
    before = _digest(shard)
    holder = _locked(arch)
    try:
        assert cli.main(WRITERS[command](tmp_path / "alias", parts)) == 2
    finally:
        holder.close()
    assert "already writing %s" % (tmp_path / "alias") in capsys.readouterr().err
    assert _digest(shard) == before


def test_a_read_only_location_that_does_not_answer_does_not_stall_a_writer(
        tmp_path, monkeypatch, sacct, capsys):
    from sgpu import _sqlitecopy
    primary, copy = tmp_path / "primary", tmp_path / "copy"
    primary.mkdir()
    copy.mkdir()
    _scope(tmp_path, monkeypatch, (primary, "read-write"), (copy, "read"), timeout=1)
    release = threading.Event()
    real = _sqlitecopy.identity
    asked = []

    def hung(path):
        if path == str(copy):
            asked.append(path)
            release.wait(120)
        return real(path)

    monkeypatch.setattr(_sqlitecopy, "identity", hung)
    try:
        code = cli.main(_out_argv(primary, tmp_path / "parts" / "01-2026-03-1.sqlite3",
                                  "2026-03"))
    finally:
        release.set()
    err = capsys.readouterr().err
    assert code == 0, err
    assert "%s did not answer within 1s" % copy in err
    assert len(asked) == 1, "the hung location was asked more than once"


def test_collect_out_outside_the_archive_needs_only_its_own_lock(tmp_path, sacct, capsys):
    arch, parts, _shard_path = _site(tmp_path)
    beside = arch / "parts"
    holder = _locked(arch)
    try:
        for out in (parts / "02-2026-03-1.sqlite3", beside / "03-2026-03-1.sqlite3"):
            assert cli.main(_out_argv(arch, out, "2026-03")) == 0
            assert os.path.exists(str(out) + cli.OUT_LOCK_SUFFIX)
    finally:
        holder.close()
    assert "nothing due" in capsys.readouterr().out
