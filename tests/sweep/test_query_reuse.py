import csv
import datetime
import io
import json
import sqlite3

import pytest

from sgpu.sweep import load_actions, load_store, query, settings

OLD_START = 1772636400
NEW_START = 1796720400
OLD_TEXT = "2026-03-04T15:00:00Z"
NEW_TEXT = "2026-12-08T09:00:00Z"


def _obs(run_id, jobid, start_s, user="alice", partition="gpu", qualified=True, metrics=None):
    return {
        "run_id": run_id, "partition": partition, "jobid": jobid, "name": "train",
        "user": user, "account": "lab", "label": "wasteful",
        "verdict": "wasteful" if qualified else "inefficient", "window": "180m",
        "withheld": "", "qualified": qualified, "summary": "idle", "start_s": start_s,
        "observed_at": run_id, "sweep_metrics": metrics or {}, "verdict_metrics": [],
    }


def _action(jobid, action, user, run_id, start_s, decided_at):
    return {
        "jobid": jobid, "action": action, "status": "planned", "decided_at": decided_at,
        "user": user, "partition": "gpu", "run_id": run_id, "start_s": start_s,
        "target": jobid if action == "kill" else "%s@x" % user,
    }


def _write(tmp_path, name, records):
    artifact = tmp_path / name
    artifact.write_text("".join(json.dumps(r) + "\n" for r in records))
    return str(artifact)


class _Args:
    def __init__(self, **kw):
        defaults = dict(
            csv=True, limit=100, partition="", user="", since="", until="",
            jobids=False, classes="", class_counts=False, min_strikes=1,
            confirmed=False, status="", action="", by_user=False, terms=[],
            runs=[], start="", run=[], job=[], min=False, metric=False,
            full=False, actions=False, pending=False, unhealthy=False,
            round=False, checks=False, jobid="",
        )
        defaults.update(kw)
        self.__dict__.update(defaults)


@pytest.fixture
def path(tmp_path):
    path = str(tmp_path / "idle.sqlite3")
    db = load_store.connect(path)
    for run in ("2026-03-04T16:00:00Z", "2026-03-04T18:00:00Z", "2026-03-04T20:00:00Z"):
        load_store.load_file(db, _write(
            tmp_path, "idle_%s.jsonl" % run.replace(":", ""),
            [_obs(run, "7", OLD_START, metrics={"GPU%": 0.0})],
        ))
    new = "2026-12-08T10:00:00Z"
    load_store.load_file(db, _write(tmp_path, "idle_new.jsonl", [
        _obs(new, "7", NEW_START, user="bob", metrics={"GPU%": 50.0}),
        _obs(new, "8", None),
    ]))
    load_actions.load_file(db, _write(tmp_path, "kills_x.jsonl", [
        _action("7", "kill", "alice", "2026-03-04T20:00:00Z", OLD_START, "2026-03-04T20:00:05Z"),
        _action("7", "kill", "bob", new, NEW_START, "2026-12-08T10:00:05Z"),
        _action("7", "email", "bob", "2026-12-08T11:00:00Z", 0, "2026-12-08T11:00:05Z"),
    ]))
    db.close()
    return path


@pytest.fixture
def reused(path, monkeypatch):
    monkeypatch.setattr(query, "_DISPLAY_ZONE", datetime.timezone.utc)
    handle = query.connect(path)
    yield handle
    handle.close()


def _csv(capsys):
    captured = capsys.readouterr()
    return list(csv.DictReader(io.StringIO(captured.out))), captured.err


def test_offenders_newest_job(reused, capsys):
    query.cmd_offenders(reused, _Args())
    rows, err = _csv(capsys)
    jobs = [row for row in rows if row["jobid"] == "7"]
    assert len(jobs) == 1
    assert jobs[0]["user"] == "bob"
    assert jobs[0]["strikes"] == "1"
    assert "job ID 7 also names 1 older job" in err
    assert "  sgpu sweep query job 7 --start " + OLD_TEXT in err


def test_offenders_min_strikes_selects_older_job(reused, capsys):
    query.cmd_offenders(reused, _Args(min_strikes=2))
    rows, err = _csv(capsys)
    jobs = [row for row in rows if row["jobid"] == "7"]
    assert len(jobs) == 1
    assert jobs[0]["user"] == "alice"
    assert jobs[0]["strikes"] == "3"
    assert "note: job ID" not in err


def test_offenders_metrics_do_not_mix_jobs(reused, capsys):
    query.cmd_offenders(reused, _Args(metric=True))
    rows, _ = _csv(capsys)
    jobs = [row for row in rows if row["jobid"] == "7"]
    assert len(jobs) == 1
    assert jobs[0]["GPU%"] == "50.0"


def test_offenders_jobids_are_unique(reused, capsys):
    query.cmd_offenders(reused, _Args(jobids=True))
    captured = capsys.readouterr()
    assert sorted(captured.out.split()) == ["7", "8"]
    assert "job ID 7 also names 1 older job" in captured.err


def test_job_rows_across_runs_keeps_newest(reused):
    rows, headers, others = query.job_rows(
        reused, _Args(), runs=["2026-03-04T16:00:00Z", "2026-12-08T10:00:00Z"],
    )
    jobs = [dict(zip(headers, row)) for row in rows if row[headers.index("jobid")] == "7"]
    assert jobs
    assert all(row["user"] == "bob" for row in jobs)
    assert others == {"7": (NEW_START, [OLD_START])}


def test_hist_notes_reused_id(reused, capsys):
    query.cmd_hist(reused, _Args(
        runs=["2026-03-04T16:00:00Z", "2026-12-08T10:00:00Z"], csv=False,
    ))
    assert "job ID 7 also names 1 older job" in capsys.readouterr().err


def test_latest_actions_belong_to_newest_job(reused, capsys):
    query.cmd_latest(reused, _Args(actions=True))
    rows, _ = _csv(capsys)
    jobs = [row for row in rows if row["jobid"] == "7"]
    assert len(jobs) == 1
    assert jobs[0]["user"] == "bob"
    assert jobs[0]["killed"] == "planned"
    assert jobs[0]["emailed"] == "planned"


def test_partitions_counts_distinct_jobs(reused, capsys):
    query.cmd_partitions(reused, _Args())
    rows, _ = _csv(capsys)
    assert next(row for row in rows if row["partition"] == "gpu")["jobs"] == "3"


def test_users_counts_distinct_jobs(reused, capsys):
    query.cmd_users(reused, _Args())
    rows, _ = _csv(capsys)
    assert {row["user"]: row["jobs"] for row in rows} == {"alice": "2", "bob": "1"}


def test_job_defaults_to_newest(reused, capsys):
    query.cmd_job(reused, _Args(jobid="7"))
    rows, err = _csv(capsys)
    assert len(rows) == 1
    assert "job ID 7 also names 1 older job" in err


def test_job_metrics_do_not_mix_jobs(reused, capsys):
    query.cmd_job(reused, _Args(jobid="7", csv=False))
    out = capsys.readouterr().out
    metric_lines = [line for line in out.splitlines() if line.strip().startswith("GPU%")]
    assert len(metric_lines) == 1
    assert metric_lines[0].rstrip().endswith("50.0")


def test_job_date_selects_older_job(reused, capsys):
    query.cmd_job(reused, _Args(jobid="7", start="2026-03-04"))
    rows, err = _csv(capsys)
    assert len(rows) == 3
    assert "also names 1 other job" in err
    assert "  sgpu sweep query job 7 --start " + NEW_TEXT in err


def test_job_instant_selects_older_job(reused, capsys):
    query.cmd_job(reused, _Args(jobid="7", start=OLD_TEXT))
    rows, _ = _csv(capsys)
    assert len(rows) == 3


def test_job_bound_before_all_starts_lists_choices(reused):
    with pytest.raises(settings.ConfigError) as exc:
        query.cmd_job(reused, _Args(jobid="7", start="2026-01-01"))
    assert str(exc.value) == (
        "job ID 7 has no job started at or before 2026-01-01T23:59:59Z; "
        "--start takes one of: " + NEW_TEXT + ", " + OLD_TEXT
    )


def test_job_unknown_start(reused, capsys):
    query.cmd_job(reused, _Args(jobid="8", start="0"))
    rows, _ = _csv(capsys)
    assert len(rows) == 1


def test_start_bound():
    assert query.start_bound("0") == 0
    assert query.start_bound("2026-03-04") == OLD_START - 15 * 3600 + 86399
    assert query.start_bound(OLD_TEXT) == OLD_START
    assert query.start_bound("2026-03-04T15:00") == OLD_START
    for text in ("24h", "x"):
        with pytest.raises(settings.ConfigError, match="^--start takes 0, a UTC instant"):
            query.start_bound(text)


def test_actions_unknown_start_follows_same_user(reused, capsys):
    query.cmd_actions(reused, _Args(job=["7"], since="2026-01-01"))
    rows, err = _csv(capsys)
    assert sorted((row["user"], row["action"]) for row in rows) == [
        ("bob", "email"), ("bob", "kill"),
    ]
    assert "  sgpu sweep query actions --job 7 --start " + OLD_TEXT in err


def test_actions_date_selects_older_job(reused, capsys):
    query.cmd_actions(reused, _Args(job=["7"], since="2026-01-01", start="2026-03-04"))
    rows, _ = _csv(capsys)
    assert [(row["user"], row["action"]) for row in rows] == [("alice", "kill")]


@pytest.mark.parametrize("jobs", [[], ["7", "8"]])
def test_actions_start_needs_one_job(reused, jobs):
    with pytest.raises(settings.ConfigError, match="needs exactly one --job ID"):
        query.cmd_actions(reused, _Args(job=jobs, start="2026-03-04"))


def test_offenders_without_start_column(reused, monkeypatch, capsys):
    original = query._has

    def has(db, table, column):
        return False if column == "start_s" else original(db, table, column)

    monkeypatch.setattr(query, "_has", has)
    query.cmd_offenders(reused, _Args())
    rows, err = _csv(capsys)
    jobs = [row for row in rows if row["jobid"] == "7"]
    assert len(jobs) == 1
    assert jobs[0]["strikes"] == "4"
    assert "note: job ID" not in err


def test_newest_jobs_preserves_rows_and_applies_limit():
    rows = [("7", 1, "a"), ("7", 2, "b"), ("7", 2, "c"), ("9", 0, "d")]
    headers = ["jobid", "job_start", "x"]
    assert query.newest_jobs(rows, headers, 2) == (
        [["7", "b"], ["7", "c"]], ["jobid", "x"], {"7": (2, [1])},
    )
    assert query.newest_jobs(rows, headers, -1) == (
        [["7", "b"], ["7", "c"], ["9", "d"]], ["jobid", "x"], {"7": (2, [1])},
    )


def test_note_other_jobs_plural_and_unknown_start(monkeypatch, capsys):
    monkeypatch.setattr(query, "_DISPLAY_ZONE", datetime.timezone.utc)
    query.note_other_jobs({"5": (NEW_START, [OLD_START, 0])})
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "also names 2 older jobs" in captured.err
    assert "start unknown" in captured.err
    assert "see them with" in captured.err
    old_line = "  sgpu sweep query job 5 --start " + OLD_TEXT
    unknown_line = "  sgpu sweep query job 5 --start 0"
    assert captured.err.index(old_line) < captured.err.index(unknown_line)


def test_repeat_offenders_view_separates_starts(path):
    db = sqlite3.connect(path)
    try:
        rows = db.execute("SELECT start_s FROM repeat_offenders WHERE jobid = '7'").fetchall()
    finally:
        db.close()
    assert sorted(rows) == [(OLD_START,), (NEW_START,)]


def test_connect_replaces_old_repeat_offenders_view(tmp_path):
    path = str(tmp_path / "old.sqlite3")
    load_store.connect(path).close()
    db = sqlite3.connect(path)
    try:
        db.execute("DROP VIEW repeat_offenders")
        db.execute(
            "CREATE VIEW repeat_offenders AS SELECT jobid, COUNT(*) AS strikes "
            "FROM job_observations WHERE qualified = 1 GROUP BY jobid"
        )
        db.commit()
    finally:
        db.close()
    db = load_store.connect(path)
    try:
        sql = db.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'view' AND name = 'repeat_offenders'"
        ).fetchone()[0]
    finally:
        db.close()
    assert "start_s" in sql


def test_actions_start_without_a_window_reads_every_run(reused, capsys):
    query.cmd_actions(reused, _Args(job=["7"], start="2026-03-04"))
    rows, _ = _csv(capsys)
    assert [(row["user"], row["action"]) for row in rows] == [("alice", "kill")]


def test_pick_start_takes_an_unknown_start_only_for_zero():
    assert query._pick_start("8", {0}, "") == 0
    assert query._pick_start("9", {NEW_START, 0}, "0") == 0
    with pytest.raises(settings.ConfigError, match="--start takes one of: 2026-12-08T09:00:00Z, 0"):
        query._pick_start("9", {NEW_START, 0}, "2026-01-01")


def test_an_unknown_action_start_takes_no_later_start(path, tmp_path, monkeypatch, capsys):
    db = load_store.connect(path)
    load_actions.load_file(db, _write(tmp_path, "kills_y.jsonl", [
        _action("7", "kill", "alice", "2026-03-01T00:00:00Z", 0, "2026-03-01T00:00:05Z")]))
    db.close()
    monkeypatch.setattr(query, "_DISPLAY_ZONE", datetime.timezone.utc)
    handle = query.connect(path)
    try:
        query.cmd_actions(handle, _Args(job=["7"], since="2026-01-01", start="0"))
    finally:
        handle.close()
    rows, _ = _csv(capsys)
    assert [(row["user"], row["action"]) for row in rows] == [("alice", "kill")]
