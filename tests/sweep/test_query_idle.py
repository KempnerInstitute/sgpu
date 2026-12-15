"""Query output and preview columns for the idle GPUs of a job."""

import contextlib
import csv
import io
import json
import sqlite3

import pytest

from sgpu.sweep import load_actions, load_store, query, sweep

from .conftest import judged_health

R1 = "2026-11-01T00:00:00Z"
R2 = "2026-11-02T00:00:00Z"


def _record(run, jobid, count, rule):
    return dict(run_id=run, observed_at=run, partition="gpu", jobid=jobid,
                name="train", user="alice", account="lab", label="wasteful",
                verdict="wasteful", qualified=True, withheld="", summary="idle",
                window="180m", sweep_metrics={}, verdict_metrics=[], gpus_alloc=4,
                gpus_idle=count, idle_rule=rule, idle_units=["n1:0", "n1:1", "n1:2"])


@pytest.fixture(params=[False, True], ids=["current", "older"])
def store(tmp_path, request):
    path = str(tmp_path / "idle.sqlite3")
    db = load_store.connect(path)
    for run, rule in ((R1, "all"), (R2, "any")):
        artifact = tmp_path / ("idle_%s.jsonl" % run[:10])
        artifact.write_text("".join(json.dumps(_record(run, job, count, rule)) + "\n"
                                   for job, count in (("partial", 3), ("full", 4),
                                                      ("unknown", None))))
        load_store.load_file(db, str(artifact))
        health = tmp_path / "health.json"
        health.write_text(json.dumps(judged_health(run_id=run, swept_at=run, idle_rule=rule)))
        load_actions.load_health(db, str(health))
    db.close()
    if request.param:
        db = sqlite3.connect(path)
        for column in ("gpus_idle", "idle_rule", "idle_units"):
            db.execute("ALTER TABLE job_observations DROP COLUMN %s" % column)
        db.execute("ALTER TABLE sweep_health DROP COLUMN idle_rule")
        db.commit()
        db.close()
    handle = query.connect(path)
    yield handle, request.param
    handle.close()


def _ask(db, argv):
    path = db.execute("PRAGMA database_list").fetchone()[2]
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        query.main(["--db", path] + argv)
    return output.getvalue()


def test_job_idle_fields(store):
    db, older = store
    body = _ask(db, ["job", "partial", "--csv"])
    rows = list(csv.DictReader(io.StringIO(body)))
    assert {"idle_gpus", "idle_rule", "idle_units"} <= rows[0].keys()
    assert [r["idle_gpus"] for r in rows] == (["", ""] if older else ["3/4", "3/4"])
    assert [r["idle_rule"] for r in rows] == (["", ""] if older else ["all", "any"])
    assert all(r["idle_units"] == "" if older else "n1:0" in r["idle_units"] for r in rows)
    table = _ask(db, ["job", "partial"])
    assert all(column in table for column in ("idle_gpus", "idle_rule", "idle_units"))
    if not older:
        assert all(value in table for value in ("3/4", "any", "n1:0", "n1:1", "n1:2"))


@pytest.mark.parametrize("command", [["latest"], ["offenders"], ["hist", R2]])
@pytest.mark.parametrize("flag", ["--full", "--csv"])
def test_idle_job_tables(store, command, flag):
    db, older = store
    body = _ask(db, command + [flag])
    assert "idle_gpus" in body
    if older:
        assert "3/4" not in body and "4/4" not in body
    else:
        assert "3/4" in body and "4/4" in body
    if flag == "--csv":
        lines = body.splitlines()
        header = next(i for i, line in enumerate(lines) if "idle_gpus" in line)
        rows = list(csv.DictReader(io.StringIO("\n".join(lines[header:]))))
        assert {r["idle_gpus"] for r in rows} == ({""} if older else {"3/4", "4/4", ""})
    assert "idle_gpus" not in _ask(db, command)


def test_health_idle_rules(store):
    db, older = store
    rows = list(csv.DictReader(io.StringIO(_ask(db, ["health", "--csv"]))))
    assert [r["idle_rule"] for r in rows] == (["", ""] if older else ["any", "all"])
    assert ("idle_rule" in _ask(db, ["health"])) == (not older)


def test_health_table_of_a_site_on_all_has_no_rule_column(tmp_path):
    path = str(tmp_path / "idle.sqlite3")
    db = load_store.connect(path)
    health = tmp_path / "health.json"
    health.write_text(json.dumps(judged_health(run_id=R1, swept_at=R1, idle_rule="all")))
    load_actions.load_health(db, str(health))
    db.close()
    handle = query.connect(path)
    try:
        assert "idle_rule" not in _ask(handle, ["health"])
        assert "idle_rule" in _ask(handle, ["health", "--csv"])
    finally:
        handle.close()


def test_empty_stored_rule_reads_as_all(store):
    db, older = store
    if older:
        return
    path = db.execute("PRAGMA database_list").fetchone()[2]
    with contextlib.closing(sqlite3.connect(path)) as writer, writer:
        writer.execute("UPDATE job_observations SET idle_rule = ''")
        writer.execute("UPDATE sweep_health SET idle_rule = ''")
    rows = list(csv.DictReader(io.StringIO(_ask(db, ["job", "partial", "--csv"]))))
    assert {row["idle_rule"] for row in rows} == {"all"}
    rows = list(csv.DictReader(io.StringIO(_ask(db, ["health", "--csv"]))))
    assert {row["idle_rule"] for row in rows} == {"all"}


def test_offenders_idle_count_is_from_the_last_selected_observation(store):
    db, older = store
    if older:
        return
    path = db.execute("PRAGMA database_list").fetchone()[2]
    with contextlib.closing(sqlite3.connect(path)) as writer, writer:
        writer.execute("UPDATE job_observations SET gpus_idle = 1 WHERE run_id = ?", (R1,))
        writer.execute("UPDATE job_observations SET gpus_idle = NULL"
                       " WHERE run_id = ? AND jobid = 'full'", (R2,))
    rows = list(csv.DictReader(io.StringIO(_ask(db, ["offenders", "--csv"]))))
    counts = {row["jobid"]: row["idle_gpus"] for row in rows}
    assert counts == {"partial": "3/4", "full": "", "unknown": ""}
    rows = list(csv.DictReader(io.StringIO(
        _ask(db, ["offenders", "--run", R1, "--min-strikes", "1", "--csv"]))))
    assert {row["idle_gpus"] for row in rows} == {"1/4"}


@pytest.mark.parametrize("rule", ["all", "any"])
def test_preview_idle_column(rule, capsys):
    records = [_record(R2, job, count, chosen)
               for job, count, chosen in (("partial", 3, rule), ("full", 4, "all"),
                                         ("unknown", None, "all"))]
    sweep.preview("gpu", records, {"qualified_jobs": 3}, 1)
    body = capsys.readouterr().out
    header = body.splitlines()[0].split()
    if rule == "any":
        assert header == ["partition", "jobid", "user", "verdict", "confirmed",
                          "idle_gpus", "why"]
        assert "3/4" in body and "4/4" in body
        assert "None" not in body
        assert next(line for line in body.splitlines() if "unknown" in line).split() == [
            "gpu", "unknown", "alice", "wasteful", "yes", "idle"]
    else:
        assert header == ["partition", "jobid", "user", "verdict", "confirmed", "why"]
        assert "3/4" not in body and "4/4" not in body
