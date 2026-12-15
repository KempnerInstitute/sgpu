import sqlite3
from contextlib import closing

from sgpu.scope import store
from sgpu.store import cli

MARCH = 1_772_323_200


def _part(path, jobid_raw, step=60):
    ended = MARCH + 3600
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, step, "")
        store.write_run(
            db, cluster="", step=step,
            job=store.Job(jobid_raw=jobid_raw, run_start=ended - 600, jobid=str(jobid_raw),
                          state="COMPLETED", partition="kempner", user="alice",
                          gpus_alloc=1, nodes=1, started_at=ended - 600, ended_at=ended,
                          elapsed_s=600))
    _done(path)
    return path


def _done(path):
    (path.parent / (path.name + cli.DONE_SUFFIX)).write_text("")


def _held(shard):
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        return sorted(r[0] for r in db.execute("SELECT jobid_raw FROM archived_jobs"))


def _dirs(tmp_path):
    parts, into = tmp_path / "parts", tmp_path / "arch"
    parts.mkdir()
    into.mkdir()
    return parts, into


def test_merge_into_a_directory_that_cannot_be_written_is_refused(tmp_path, capsys):
    parts = tmp_path / "parts"
    parts.mkdir()
    _part(parts / "01-2026-03-1.sqlite3", 41)
    target = tmp_path / "missing" / "arch"
    assert cli.main(["merge", "--parts", str(parts), "--into", str(target)]) == 1
    assert "cannot write %s" % target in capsys.readouterr().err
    assert not target.exists()


def test_a_part_built_on_another_grid_is_refused_and_the_shard_keeps_what_it_had(tmp_path,
                                                                              capsys):
    parts, into = _dirs(tmp_path)
    _part(parts / "01-2026-03-1.sqlite3", 41)
    _part(parts / "02-2026-03-2.sqlite3", 42, step=30)
    code = cli.main(["merge", "--parts", str(parts), "--into", str(into)])
    said = capsys.readouterr()
    assert code == 1
    assert "02-2026-03-2.sqlite3" in said.err and "step=30s" in said.err, said.err
    assert "1 part(s) folded, 0 in progress, 1 refused" in said.out, said.out
    assert _held(into / "series-2026-03.sqlite3") == [41]


def test_a_part_that_records_no_grid_is_refused_rather_than_copied_blindly(tmp_path, capsys):
    parts, into = _dirs(tmp_path)
    empty = parts / "01-2026-03-1.sqlite3"
    store.connect(str(empty)).close()
    _done(empty)
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into)]) == 1
    assert "records no grid" in capsys.readouterr().err


def test_delete_removes_each_folded_part_and_its_marker_and_keeps_a_refused_one(tmp_path,
                                                                             capsys):
    parts, into = _dirs(tmp_path)
    folded = _part(parts / "01-2026-03-1.sqlite3", 41)
    refused = _part(parts / "02-2026-03-2.sqlite3", 42, step=30)
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into), "--delete"]) == 1
    assert not folded.exists()
    assert not (parts / (folded.name + cli.DONE_SUFFIX)).exists()
    assert refused.exists(), "a part that was not folded in was deleted"
    assert (parts / (refused.name + cli.DONE_SUFFIX)).exists()
    assert _held(into / "series-2026-03.sqlite3") == [41]


def _sampled(path, uuid, values):
    ended = MARCH + 3600
    with closing(store.connect(str(path))) as db, db:
        store.pin_grid(db, 7200, 60, "")
        store.write_run(
            db, cluster="", step=60,
            job=store.Job(jobid_raw=41, run_start=ended - 600, jobid="41", state="COMPLETED",
                          partition="kempner", user="alice", gpus_alloc=1, nodes=1,
                          started_at=ended - 600, ended_at=ended, elapsed_s=600),
            cards=[store.Card(41, ended - 600, uuid, "n1")],
            fragments=[store.Fragment(41, ended - 600, "gpu", uuid, "smact", ended - 600,
                                      values)])
    return path


class _DiskFull:
    """A shard connection whose first gpu_scrapes write fails the way a full disk would."""

    def __init__(self, db):
        self.db = db

    def __enter__(self):
        self.db.__enter__()
        return self

    def __exit__(self, *exc):
        return self.db.__exit__(*exc)

    def execute(self, *args):
        return self.db.execute(*args)

    def executemany(self, statement, rows):
        if statement.startswith("INSERT INTO gpu_scrapes "):
            raise sqlite3.OperationalError("disk I/O error")
        return self.db.executemany(statement, rows)


def test_a_fold_that_fails_part_way_is_reported_and_keeps_the_shard_and_the_part(
        tmp_path, monkeypatch, capsys):
    parts, into = _dirs(tmp_path)
    shard = _sampled(into / "series-2026-03.sqlite3", "GPU-OLD", [90.0, 90.0])
    part = _sampled(parts / "01-2026-03-1.sqlite3", "GPU-NEW", [1.0, 2.0])
    _done(part)
    real = store.merge_into
    monkeypatch.setattr(store, "merge_into",
                        lambda db, path, nolock=None: real(_DiskFull(db), path, nolock))
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into), "--delete"]) == 1
    said = capsys.readouterr()
    assert "01-2026-03-1.sqlite3: disk I/O error" in said.err, said.err
    assert "series-2026-03.sqlite3 holds what it held before this part" in said.err
    assert "0 part(s) folded, 0 in progress, 1 refused" in said.out, said.out
    assert part.exists(), "--delete removed a part that was never folded in"
    with closing(store.connect(str(shard), read_only=True)) as db, db:
        assert [r[0] for r in db.execute("SELECT uuid FROM archived_gpus")] == ["GPU-OLD"]
        assert [r[0] for r in db.execute("SELECT uuid FROM gpu_scrapes")] == ["GPU-OLD"]


def test_a_part_that_is_not_a_database_is_refused_rather_than_crashing(tmp_path, capsys):
    parts, into = _dirs(tmp_path)
    broken = parts / "01-2026-03-1.sqlite3"
    broken.write_text("not a database")
    _done(broken)
    _part(parts / "02-2026-03-2.sqlite3", 42)
    assert cli.main(["merge", "--parts", str(parts), "--into", str(into)]) == 1
    assert "01-2026-03-1.sqlite3 is not a readable part" in capsys.readouterr().err
    assert _held(into / "series-2026-03.sqlite3") == [42]
