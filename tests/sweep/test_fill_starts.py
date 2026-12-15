import sqlite3
import time

import pytest
from typer.testing import CliRunner

from sgpu.scope import slurm
from sgpu.scope.errors import ScopeError
from sgpu.sweep import cli, fill_starts, load_store, settings


def stamp(seconds):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def accounting(rows):
    def run(cmd, timeout, what, soft=False):
        assert cmd[:8] == ["sacct", "-D", "-X", "-n", "-P", "-o", "JobID,Start,End", "-j"]
        return "".join("%s|%s|%s\n" % (
            jobid, time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start)),
            time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(end)) if end else "Unknown")
            for jobid, start, end in rows if jobid in cmd[8].split(","))
    return run


def observation(db, run="one", jobid="12", at=150, start=None):
    db.execute("INSERT INTO job_observations"
               " (run_id, partition, jobid, label, qualified, observed_at, start_s)"
               " VALUES (?, 'gpu', ?, 'wasteful', 1, ?, ?)", (run, jobid, stamp(at), start))
    db.commit()


def action(db, start=0, at=250, status="planned", outcome="", attempt=""):
    db.execute("INSERT INTO job_actions"
               " (jobid, start_s, action, status, decided_at, outcome, attempt)"
               " VALUES ('12', ?, 'kill', ?, ?, ?, ?)", (start, status, stamp(at), outcome, attempt))
    db.commit()


def test_observations_reused_id_and_action(empty_store):
    db = empty_store
    observation(db)
    observation(db, run="two", at=250, start=0)
    action(db)
    planned = fill_starts.plan(db, accounting([("12", 100, 180), ("12", 200, None)]))
    assert planned.observations_filled == 2
    assert planned.actions_filled == 1
    fill_starts.apply(db, planned)
    assert db.execute("SELECT start_s FROM job_observations ORDER BY run_id").fetchall() == [
        (100,), (200,)]
    assert db.execute("SELECT start_s FROM job_actions").fetchone() == (200,)
    again = fill_starts.plan(db, lambda *a, **k: pytest.fail("unnecessary sacct"))
    assert again.observations_to_fill == again.actions_to_fill == 0


@pytest.mark.parametrize("old,new,expected", [
    (("done", 260, "", ""), ("done", 250, "", ""), 250),
    (("done", 240, "", ""), ("done", 250, "", ""), 240),
    (("done", 240, "", ""), ("planned", 250, "", ""), 240),
    (("planned", 240, "attempted", "a"), ("failed", 250, "", "a"), 250),
    (("planned", 240, "attempted", "a"), ("planned", 250, "", ""), 240),
])
def test_collision_precedence(empty_store, old, new, expected):
    action(empty_store, 100, old[1], old[0], old[2], old[3])
    action(empty_store, 0, new[1], new[0], new[2], new[3])
    planned = fill_starts.plan(empty_store, accounting([("12", 100, None)]))
    assert planned.collisions == 1
    fill_starts.apply(empty_store, planned)
    assert empty_store.execute("SELECT start_s, decided_at FROM job_actions").fetchall() == [
        (100, stamp(expected))]


def test_unresolved_and_ambiguous(empty_store):
    observation(empty_store)
    observation(empty_store, "missing", "99")
    action(empty_store, at=50)
    planned = fill_starts.plan(empty_store, accounting([("12", 100, None), ("12", 120, None)]))
    assert planned.observations_unresolved == 2
    assert planned.actions_unresolved == 1
    assert planned.unknown_ids == 1
    fill_starts.apply(empty_store, planned)
    assert empty_store.execute("SELECT start_s FROM job_observations").fetchall() == [(None,), (None,)]
    assert empty_store.execute("SELECT start_s FROM job_actions").fetchone() == (0,)


@pytest.mark.parametrize("write", [False, True])
def test_cli_dry_run_and_write(empty_store, monkeypatch, write):
    observation(empty_store)
    path = empty_store.execute("PRAGMA database_list").fetchone()[2]
    monkeypatch.setattr(slurm, "run_capture", accounting([("12", 100, None)]))
    before = open(path, "rb").read()
    args = ["fill-starts", "--db", path] + (["--write"] if write else [])
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert "observations" in result.output
    assert empty_store.execute("SELECT start_s FROM job_observations").fetchone() == (
        100 if write else None,)
    if not write:
        assert open(path, "rb").read() == before
    else:
        before = open(path, "rb").read()
        assert CliRunner().invoke(cli.app, args).exit_code == 0
        assert open(path, "rb").read() == before


def test_cli_write_honors_nolock(empty_store, monkeypatch):
    observation(empty_store)
    action(empty_store)
    path = empty_store.execute("PRAGMA database_list").fetchone()[2]
    monkeypatch.setattr(slurm, "run_capture", accounting([("12", 100, None)]))
    monkeypatch.setattr(settings, "needs_nolock", lambda store: True)
    real_connect = load_store.connect
    calls = []

    def connect(store, nolock=False):
        calls.append((store, nolock))
        return real_connect(store, nolock)

    monkeypatch.setattr(load_store, "connect", connect)
    result = CliRunner().invoke(cli.app, ["fill-starts", "--db", path, "--write"])
    assert result.exit_code == 0, result.output
    assert calls == [(path, True)]
    assert empty_store.execute("SELECT start_s FROM job_observations").fetchone() == (100,)
    assert empty_store.execute("SELECT start_s FROM job_actions").fetchone() == (100,)


@pytest.mark.parametrize("raises", [False, True])
def test_sacct_failure_writes_nothing(empty_store, monkeypatch, raises):
    observation(empty_store)
    path = empty_store.execute("PRAGMA database_list").fetchone()[2]
    before = open(path, "rb").read()

    def fail(*args, **kwargs):
        if raises:
            raise ScopeError("private accounting diagnostic")
        return None

    monkeypatch.setattr(slurm, "run_capture", fail)
    result = CliRunner().invoke(cli.app, ["fill-starts", "--db", path, "--write"])
    assert result.exit_code == 1
    assert "sacct" in result.output
    assert open(path, "rb").read() == before


def test_apply_rolls_back(empty_store):
    observation(empty_store)
    action(empty_store)
    planned = fill_starts.plan(empty_store, accounting([("12", 100, None)]))
    empty_store.execute("CREATE TRIGGER refuse BEFORE UPDATE ON job_actions"
                        " BEGIN SELECT RAISE(ABORT, 'refused'); END")
    empty_store.commit()
    with pytest.raises(sqlite3.Error):
        fill_starts.apply(empty_store, planned)
    assert empty_store.execute("SELECT start_s FROM job_observations").fetchone() == (None,)


def test_a_store_without_start_columns_is_named(tmp_path, capsys):
    path = tmp_path / "old.sqlite3"
    db = sqlite3.connect(str(path))
    db.execute("CREATE TABLE job_observations (jobid TEXT)")
    db.execute("CREATE TABLE job_actions (jobid TEXT)")
    db.commit()
    db.close()
    assert fill_starts.run_from(str(path)) == 1
    assert "no start_s columns" in capsys.readouterr().err


def test_job_ids_go_to_sacct_in_chunks_of_200(empty_store):
    for index in range(201):
        observation(empty_store, jobid=str(1000 + index))
    asked = []

    def run(cmd, timeout, what, soft=False):
        asked.append(cmd[8].split(","))
        return ""

    fill_starts.plan(empty_store, run=run)
    assert [len(chunk) for chunk in asked] == [200, 1]
