import contextlib
import csv
import io
import itertools
import json
import os
import re
import sqlite3
import subprocess
import sys
import time

import pytest

from sgpu.sweep import load_actions, query, query_worker, requeues, settings, vocabulary
from sgpu.sweep import load_store as load_sqlite
from tests import child_env
from tests.digits import spelled
from tests.imported import imported_modules

from .conftest import judged_health, round_record


def _observation(run_id, jobid, partition="gpu", user="alice", qualified=True):
    return {
        "run_id": run_id, "partition": partition, "jobid": jobid, "name": "train",
        "user": user, "account": "lab", "label": "wasteful",
        "verdict": "wasteful" if qualified else "inefficient", "window": "180m",
        "withheld": "", "qualified": qualified, "summary": "idle",
        "observed_at": run_id, "sweep_metrics": {}, "verdict_metrics": [],
    }


def _ago(seconds):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - seconds))


@pytest.fixture
def store(tmp_path):
    path = str(tmp_path / "idle.sqlite3")
    db = load_sqlite.connect(path)
    new = _ago(600)
    files = {
        "old1": [_observation(_ago(604800), "old", "gpu")],
        "old2": [_observation(_ago(604700), "old", "gpu")],
        "old3": [_observation(_ago(604600), "old", "gpu")],
        "new1": [_observation(_ago(3000), "new", "gpu")],
        "new2": [_observation(new, "new", "gpu"),
                 _observation(new, "other", "rtx", user="bob", qualified=False)],
    }
    for name, records in files.items():
        artifact = tmp_path / ("idle_%s.jsonl" % name)
        artifact.write_text("".join(json.dumps(r) + "\n" for r in records))
        load_sqlite.load_file(db, str(artifact))
    db.close()
    handle = query.connect(path)
    yield handle
    handle.close()


class _Args:
    def __init__(self, **kw):
        defaults = dict(csv=False, limit=100, partition="", user="", since="", until="",
                        jobids=False, classes="", class_counts=False, min_strikes=1,
                        confirmed=False, status="", action="",
                        by_user=False, terms=[], runs=[], start="",
                        run=[], job=[], min=False, metric=False, full=False,
                        actions=False, pending=False, unhealthy=False, round=False, checks=False)
        defaults.update(kw)
        self.__dict__.update(defaults)


def _csv_rows(capsys):
    body = capsys.readouterr().out
    return list(csv.DictReader(io.StringIO(body)))


def _query_failures(monkeypatch, count, statement, exc):
    original = query.connect
    active = []

    class Connection:
        def __init__(self, db):
            self.db = db
            self.statements = 0

        def execute(self, *args, **kwargs):
            if not self.statements:
                active.append(self)
            self.statements += 1
            if len(active) <= count and self.statements == statement:
                raise exc
            return self.db.execute(*args, **kwargs)

        def close(self):
            self.db.close()

    monkeypatch.setattr(query, "connect", lambda *a, **kw: Connection(original(*a, **kw)))
    return active


def _query_args(store):
    path = store.execute("PRAGMA database_list").fetchone()[2]
    return query.QueryArgs(command="latest", db=path, csv=True)


@pytest.mark.parametrize("statement", [1, 2])
def test_query_worker_retries_stale_reads_without_leaking_output(store, monkeypatch, statement):
    args = _query_args(store)
    expected = query_worker.answer(args)
    assert expected[0] == 0
    active = _query_failures(monkeypatch, 1, statement, sqlite3.OperationalError("disk I/O error"))
    assert query_worker.answer(args) == expected
    assert "disk I/O error" not in expected[2]
    assert len(active) == 2


def test_query_worker_reports_a_second_stale_failure(store, monkeypatch):
    args = _query_args(store)
    active = _query_failures(monkeypatch, 2, 1, sqlite3.OperationalError("disk I/O error"))
    code, out, err = query_worker.answer(args)
    assert code == 1
    assert "query: disk I/O error" in err
    assert len(active) == 2


def test_query_worker_does_not_retry_a_locked_database(store, monkeypatch):
    args = _query_args(store)
    active = _query_failures(monkeypatch, 1, 1, sqlite3.OperationalError("database is locked"))
    code, out, err = query_worker.answer(args)
    assert code == 1
    assert "query: database is locked" in err
    assert len(active) == 1


def test_answer_here_reports_stale_reads_by_default(store, monkeypatch, capsys):
    args = _query_args(store)
    active = _query_failures(monkeypatch, 1, 1, sqlite3.OperationalError("disk I/O error"))
    assert query.answer_here(args) == 1
    assert "query: disk I/O error" in capsys.readouterr().err
    assert len(active) == 1


def test_latest_filters_by_partition(store, capsys):
    query.cmd_latest(store, _Args(partition="rtx"))
    body = capsys.readouterr().out
    assert "rtx" in body and "gpu" not in body


def test_latest_confirmed_drops_what_the_stages_disagreed_on(store, capsys):
    query.cmd_latest(store, _Args(confirmed=True))
    body = capsys.readouterr().out
    assert "other" not in body


def test_latest_unfiltered_still_shows_everything(store, capsys):
    query.cmd_latest(store, _Args())
    body = capsys.readouterr().out
    assert "other" in body and "new" in body


def test_offenders_without_since_is_all_of_history(store, capsys):
    query.cmd_offenders(store, _Args(min_strikes=3))
    body = capsys.readouterr().out
    assert "old" in body


def test_since_recounts_strikes_rather_than_filtering_a_total(store, capsys):
    query.cmd_offenders(store, _Args(min_strikes=2, since="1h"))
    body = capsys.readouterr().out
    assert "new" in body
    assert "\n  old " not in body and not body.startswith("  old ")


def test_since_below_the_threshold_excludes_the_job(store, capsys):
    query.cmd_offenders(store, _Args(min_strikes=3, since="1h"))
    assert "new" not in capsys.readouterr().out


def test_offenders_filters_by_partition(store, capsys):
    query.cmd_offenders(store, _Args(min_strikes=1, partition="rtx"))
    assert "(nothing)" in capsys.readouterr().out


def _offender_ids(capsys):
    return [row["jobid"] for row in _csv_rows(capsys)]


@pytest.mark.parametrize("kw", [dict(min_strikes=2, since="24h"), dict(min_strikes=3),
                                dict(min_strikes=1), dict(min_strikes=1, partition="rtx"),
                                dict(min_strikes=1, limit=1)],
                         ids=["since", "three-strikes", "every-strike", "partition", "limit"])
def test_metric_columns_never_change_which_jobs_are_offenders(store, capsys, kw):
    query.cmd_offenders(store, _Args(csv=True, **kw))
    plain = _offender_ids(capsys)
    query.cmd_offenders(store, _Args(csv=True, metric=True, **kw))
    assert _offender_ids(capsys) == plain


def test_one_old_unqualified_observation_is_no_metric_offender(tmp_path, capsys):
    path = str(tmp_path / "idle.sqlite3")
    db = load_sqlite.connect(path)
    artifact = tmp_path / "idle_old.jsonl"
    old = _observation(_ago(604800), "old", qualified=False)
    old["sweep_metrics"] = {"GPU%": 0.0}
    artifact.write_text(json.dumps(old) + "\n")
    load_sqlite.load_file(db, str(artifact))
    db.close()
    from sgpu.sweep import cli
    assert cli.main(["query", "offenders", "--metric", "--since", "24h", "--min-strikes", "2",
                     "--csv", "--db", path]) == 0
    assert _offender_ids(capsys) == []


def test_the_metric_columns_still_average_every_run_of_an_offender(tmp_path, capsys):
    path = str(tmp_path / "idle.sqlite3")
    db = load_sqlite.connect(path)
    for name, ago, qualified, gpu in (("a", 604800, False, 40.0), ("b", 3000, True, 0.0),
                                      ("c", 600, True, 2.0)):
        record = _observation(_ago(ago), "7", qualified=qualified)
        record["sweep_metrics"] = {"GPU%": gpu}
        artifact = tmp_path / ("idle_%s.jsonl" % name)
        artifact.write_text(json.dumps(record) + "\n")
        load_sqlite.load_file(db, str(artifact))
    db.close()
    handle = query.connect(path)
    query.cmd_offenders(handle, _Args(csv=True, metric=True, since="24h", min_strikes=2))
    handle.close()
    rows = _csv_rows(capsys)
    assert [(r["jobid"], r["GPU%"], r["runs"]) for r in rows] == [("7", "14.0", "3")]


def test_the_note_says_which_window_was_counted(store, capsys):
    query.cmd_offenders(store, _Args(min_strikes=1, since="1h"))
    assert "counted within --since 1h" in capsys.readouterr().out


def test_an_age_becomes_an_instant():
    got = query.since_instant("1h")
    assert got.endswith("Z") and got < time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def test_an_instant_is_passed_through_untouched():
    assert query.since_instant("2026-08-12T00:00:00Z") == "2026-08-12T00:00:00Z"


def test_empty_means_all_of_history():
    assert query.since_instant("") == ""


@pytest.mark.parametrize("text", spelled("24h") + spelled("2026-08-12T00:00:00Z"), ids=ascii)
def test_a_since_in_digits_other_than_ascii_is_refused(text):
    with pytest.raises(settings.ConfigError, match="--since takes"):
        query.since_instant(text)


@pytest.fixture
def acted(tmp_path):
    path = str(tmp_path / "acted.sqlite3")
    db = load_sqlite.connect(path)
    records = [
        {"jobid": "1", "action": "kill", "status": "planned", "decided_at": _ago(60),
         "user": "alice", "partition": "gpu", "target": "1"},
        {"jobid": "2", "action": "kill", "status": "skipped", "decided_at": _ago(60),
         "user": "bob", "partition": "rtx", "detail": "account lab is on NEVER_KILL"},
        {"jobid": "1", "action": "email", "status": "failed", "decided_at": _ago(60),
         "user": "alice", "partition": "gpu", "target": "a@x", "detail": "550 no user"},
    ]
    artifact = tmp_path / "kills_x.jsonl"
    artifact.write_text("".join(json.dumps(r) + "\n" for r in records))
    load_actions.load_file(db, str(artifact))
    db.close()
    handle = query.connect(path)
    yield handle
    handle.close()


def test_actions_filters_by_status(acted, capsys):
    query.cmd_actions(acted, _Args(status="failed", csv=True))
    rows = _csv_rows(capsys)
    assert [r["status"] for r in rows] == ["failed"]
    assert rows[0]["detail"] == "550 no user"


def test_actions_filters_by_action(acted, capsys):
    query.cmd_actions(acted, _Args(action="email", csv=True))
    assert [r["action"] for r in _csv_rows(capsys)] == ["email"]


def test_actions_filters_by_user(acted, capsys):
    query.cmd_actions(acted, _Args(user="bob", csv=True))
    assert [r["user"] for r in _csv_rows(capsys)] == ["bob"]


def test_actions_unfiltered_shows_every_outcome(acted, capsys):
    query.cmd_actions(acted, _Args(csv=True))
    assert sorted(r["status"] for r in _csv_rows(capsys)) \
        == ["failed", "planned", "skipped"]


def test_by_user_puts_one_block_per_person(acted, capsys):
    query.cmd_actions(acted, _Args(by_user=True))
    body = capsys.readouterr().out
    assert "alice; 1 job(s)" in body
    assert "bob; 1 job(s)" in body
    assert body.index("alice") < body.index("bob")


@pytest.mark.parametrize("argv", [
    ["--csv", "actions"],
    ["actions", "--csv"],
])
def test_csv_works_on_either_side_of_the_subcommand(tmp_path, capsys, argv):
    path = str(tmp_path / "w.sqlite3")
    db = load_sqlite.connect(path)
    record = {"jobid": "1", "action": "kill", "status": "planned",
              "decided_at": _ago(60), "user": "alice", "partition": "gpu"}
    artifact = tmp_path / "kills_x.jsonl"
    artifact.write_text(json.dumps(record) + "\n")
    load_actions.load_file(db, str(artifact))
    db.close()

    assert query.main(argv + ["--db", path]) == 0
    assert capsys.readouterr().out.splitlines()[0].startswith("user,partition,jobid")


def test_the_actions_note_says_nothing_was_carried_out(acted, capsys):
    query.cmd_actions(acted, _Args())
    assert "decided, not carried out" in capsys.readouterr().out


def test_pending_notices_lists_kills_with_no_notice_recorded(tmp_path):
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                   " partition, user) VALUES ('1','kill','planned','2026-08-13T00:00:00Z',"
                   " 'R1','gpu','alice')")
        db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                   " partition, user) VALUES ('2','kill','done','2026-08-13T00:00:00Z',"
                   " 'R1','gpu','bob')")
        db.execute("INSERT INTO job_observations (run_id, partition, jobid, name, user,"
                   " label, qualified, summary, observed_at) VALUES ('R1','gpu','1',"
                   " 'train-bert','alice','wasteful',1,'never reached 2%',"
                   " '2026-08-13T00:00:00Z')")
    rows, headers = query.pending_notices(db, "2026-08-01")
    by_job = {row[headers.index("jobid")]: row for row in rows}
    assert set(by_job) == {"1", "2"}
    assert by_job["1"][headers.index("name")] == "train-bert"
    assert by_job["1"][headers.index("summary")] == "never reached 2%"
    assert by_job["2"][headers.index("name")] == ""
    db.close()


def test_pending_notices_leaves_out_kills_with_no_second_source(tmp_path):
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                   " partition, user, detail) VALUES ('1','kill','planned','2026-08-13T00:00:00Z',"
                   " 'R1','gpu','alice',?)", (vocabulary.NO_SECOND_SOURCE,))
        db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                   " partition, user, detail) VALUES ('2','kill','planned','2026-08-13T00:00:00Z',"
                   " 'R1','gpu','bob','dry run')")
    rows, headers = query.pending_notices(db, "2026-08-01")
    assert [row[headers.index("jobid")] for row in rows] == ["2"]
    db.close()


def test_a_job_already_notified_does_not_appear_again_for_its_owner(tmp_path):
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                   " partition, user) VALUES ('1','kill','done','2026-08-13T00:00:00Z',"
                   " 'R1','gpu','alice')")
    assert len(query.pending_notices(db, "2026-08-01")[0]) == 1
    with db:
        db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                   " partition, user, target) VALUES ('1','email','done',"
                   " '2026-08-13T01:00:00Z','R1','gpu','alice','alice@example.edu')")
    assert query.pending_notices(db, "2026-08-01")[0] == []
    db.close()


def _act(db, jobid, action, status, user, start, decided_at, outcome="", source=""):
    db.execute("INSERT INTO job_actions (jobid, start_s, action, status, decided_at, run_id,"
               " partition, user, outcome, source) VALUES (?, ?, ?, ?, ?, 'R1', 'gpu', ?, ?, ?)",
               (jobid, start, action, status, decided_at, user, outcome, source))


def test_a_notice_to_the_last_owner_of_a_reused_job_id_does_not_cover_the_new_one(tmp_path):
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        _act(db, "4242", "email", "done", "alice", 1_769_900_000, "2026-02-01T00:05:00Z")
        _act(db, "4242", "kill", "planned", "bob", 1_794_000_000, "2026-11-07T00:00:00Z")
    rows, headers = query.pending_notices(db, "2026-11-01")
    assert [(r[headers.index("jobid")], r[headers.index("user")]) for r in rows] == \
        [("4242", "bob")]
    assert query.notified(db, [("4242", "bob", 1_794_000_000)]) == set()
    assert query.notified(db, [("4242", "alice", 1_769_900_000)]) == \
        {("4242", "alice", 1_769_900_000)}
    db.close()


@pytest.mark.parametrize("restarts,told", [((0, 1), False), ((16, 17), False), ((0, 0), True),
                                           ((1, 0), True), ((0, 2), True), (None, True)])
def test_a_job_accounting_shows_restarted_is_not_told_twice(tmp_path, accounting, restarts,
                                                            told):
    runs, asked = accounting
    runs["5555"] = (list(zip((1_794_000_000, 1_794_007_200), restarts)) if restarts else None)
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        _act(db, "5555", "email", "done", "carol", 1_794_000_000, "2026-11-06T00:05:00Z")
        _act(db, "5555", "kill", "planned", "carol", 1_794_007_200, "2026-11-07T00:00:00Z")
    lineage = requeues.Lineage()
    assert len(query.pending_notices(db, "2026-11-01", lineage=lineage)[0]) == int(told)
    assert query.notified(db, [("5555", "carol", 1_794_007_200)], lineage=lineage) == \
        (set() if told else {("5555", "carol", 1_794_007_200)})
    assert asked == ["5555"], "accounting is asked once per job id"
    assert ("5555" in lineage.unanswered) is (restarts is None)
    db.close()


def test_a_notice_about_the_same_run_covers_it_whoever_it_names(tmp_path):
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        _act(db, "6", "email", "done", "?", 1_794_000_000, "2026-11-06T00:05:00Z")
    assert query.notified(db, [("6", "erin", 1_794_000_000), ("6", "erin", 0)]) == \
        {("6", "erin", 1_794_000_000)}
    db.close()


def test_a_requeued_job_decided_twice_is_one_pending_notice(tmp_path, accounting):
    runs, _ = accounting
    for jobid in ("7", "8"):
        runs[jobid] = [(1_794_000_000, 0), (1_794_007_200, 1)]
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        _act(db, "7", "kill", "planned", "carol", 1_794_000_000, "2026-11-06T00:00:00Z")
        _act(db, "7", "kill", "planned", "carol", 1_794_007_200, "2026-11-07T00:00:00Z")
        _act(db, "8", "kill", "done", "carol", 1_794_000_000, "2026-11-06T00:00:00Z")
        _act(db, "8", "kill", "planned", "carol", 1_794_007_200, "2026-11-07T00:00:00Z")
    rows, headers = query.pending_notices(db, "2026-11-01", lineage=requeues.Lineage())
    kept = [(r[headers.index("jobid")], r[headers.index("start_s")],
             r[headers.index("status")]) for r in rows]
    assert kept == [("7", 1_794_007_200, "planned"), ("8", 1_794_000_000, "done")], \
        "the newest plan, and a cancellation over a later plan"
    db.close()


FEBRUARY, NOVEMBER, DAY = 1_769_900_000, 1_794_000_000, 86400

RUNS = {"1": [(FEBRUARY, 0), (FEBRUARY + DAY, 1), (NOVEMBER, 2)],
        "2": [(FEBRUARY, 0), (NOVEMBER, 0)],
        "3": [(FEBRUARY, 0), (FEBRUARY + DAY, 0), (NOVEMBER, 1)],
        "4": [(NOVEMBER, 0)],
        "5": None}


@pytest.mark.parametrize("one,other,same", [
    (("1", "alice", FEBRUARY), ("1", "alice", NOVEMBER), True),
    (("1", "alice", FEBRUARY + DAY), ("1", "alice", NOVEMBER), True),
    (("2", "alice", FEBRUARY), ("2", "alice", NOVEMBER), False),
    (("3", "alice", FEBRUARY), ("3", "alice", NOVEMBER), False),
    (("4", "alice", FEBRUARY), ("4", "alice", NOVEMBER), False),
    (("5", "alice", FEBRUARY), ("5", "alice", NOVEMBER), False),
    (("1", "alice", FEBRUARY), ("1", "bob", NOVEMBER), False),
    (("1", "?", NOVEMBER), ("1", "bob", NOVEMBER), True),
    (("1", "alice", 0), ("1", "alice", NOVEMBER), True),
    (("1", "alice", 0), ("1", "bob", 0), False),
    (("1", "alice", NOVEMBER), ("2", "alice", NOVEMBER), False),
])
def test_two_records_are_one_job_when_one_run_or_one_lineage_of_restarts(accounting, one,
                                                                         other, same):
    runs, _ = accounting
    runs.update(RUNS)
    assert query.same_job(one, other, requeues.Lineage()) is same
    assert query.same_job(other, one, requeues.Lineage()) is same


def test_without_accounting_two_runs_of_one_owners_job_id_are_two_jobs(accounting):
    _, asked = accounting
    assert query.same_job(("1", "alice", FEBRUARY), ("1", "alice", NOVEMBER)) is False
    assert asked == []


def test_either_id_of_an_array_element_names_the_same_job():
    element = ("4200_7", "alice", NOVEMBER, "4242")
    assert query.same_job(("4242", "alice", NOVEMBER), element) is True
    assert query.same_job(element, ("4242", "alice", NOVEMBER, "")) is True
    assert query.same_job(element, ("4200_8", "alice", NOVEMBER, "4243")) is False
    assert query.same_job(element, ("4200", "alice", NOVEMBER)) is False
    assert query.same_job(element, ("4242", "alice", FEBRUARY)) is False, "another run"


_ONE_ELEMENT = (("100", "alice", NOVEMBER, ""), ("90_3", "alice", NOVEMBER, "100"),
                ("90_3", "alice", NOVEMBER, ""))
_OTHER_RUN = ("90_3", "alice", FEBRUARY, "")
_OTHER_ELEMENT = ("90_4", "alice", NOVEMBER, "101")


@pytest.mark.parametrize("best", _ONE_ELEMENT)
@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_an_id_learned_from_one_record_joins_the_records_of_its_job_in_any_order(order, best):
    items = [_OTHER_RUN] + [_ONE_ELEMENT[at] for at in order] + [_OTHER_ELEMENT]
    assert query._per_job(items, lambda item: item, lambda item: item == best) == \
        [_OTHER_RUN, best, _OTHER_ELEMENT], (
            "the raw id, the element with it and the element alone are one job, kept once")


def test_a_notice_covers_the_same_owners_job_id_only_across_requeues(tmp_path, accounting):
    runs, _ = accounting
    runs["4242"] = [(NOVEMBER - DAY, 0), (NOVEMBER, 0)]
    runs["5555"] = [(NOVEMBER - 31 * DAY, 0), (NOVEMBER, 1)]
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        _act(db, "4242", "email", "done", "alice", NOVEMBER - DAY, "2026-11-06T00:05:00Z")
        _act(db, "4242", "kill", "planned", "alice", NOVEMBER, "2026-11-07T00:00:00Z")
        _act(db, "5555", "email", "done", "alice", NOVEMBER - 31 * DAY, "2026-10-07T00:05:00Z")
        _act(db, "5555", "kill", "planned", "alice", NOVEMBER, "2026-11-07T00:00:00Z")
    lineage = requeues.Lineage()
    rows, headers = query.pending_notices(db, "2026-11-01", lineage=lineage)
    assert [(r[headers.index("jobid")], r[headers.index("user")]) for r in rows] == \
        [("4242", "alice")], "a day apart and another job; 31 days apart and requeued"
    assert query.notified(db, [("4242", "alice", NOVEMBER), ("5555", "alice", NOVEMBER)],
                          lineage=lineage) == {("5555", "alice", NOVEMBER)}
    db.close()


def test_one_owners_two_jobs_on_a_reused_id_are_two_pending_notices(tmp_path):
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        _act(db, "9", "kill", "planned", "carol", FEBRUARY, "2026-02-01T00:00:00Z")
        _act(db, "9", "kill", "planned", "carol", NOVEMBER, "2026-11-07T00:00:00Z")
    rows, headers = query.pending_notices(db, "")
    assert sorted(r[headers.index("start_s")] for r in rows) == [FEBRUARY, NOVEMBER]
    db.close()


def test_a_notice_sent_before_the_cancellation_does_not_cover_it(tmp_path):
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                   " partition, user, target) VALUES ('1','email','done',"
                   " '2026-08-13T01:00:00Z','R1','gpu','alice','alice@example.edu')")
        db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                   " partition, user) VALUES ('1','kill','planned','2026-08-13T02:00:00Z',"
                   " 'R2','gpu','alice')")
    assert query.pending_notices(db, "2026-08-01")[0] == [], "a later plan is still covered"
    with db:
        db.execute("UPDATE job_actions SET status = 'done', decided_at = '2026-08-13T03:00:00Z'"
                   " WHERE action = 'kill'")
    assert len(query.pending_notices(db, "2026-08-01")[0]) == 1, "the cancellation is not"
    db.close()


def test_notified_names_only_jobs_whose_notice_was_delivered(tmp_path):
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        for jobid, status in (("1", "done"), ("2", "skipped"), ("3", "failed")):
            db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                       " partition, user) VALUES (?, 'email', ?, '2026-08-13T01:00:00Z',"
                       " 'R1', 'gpu', 'alice')", (jobid, status))
    asked = [(jobid, "alice", 0) for jobid in ("1", "2", "3", "4")]
    assert query.notified(db, asked) == {("1", "alice", 0)}
    assert query.notified(db, []) == set()
    db.close()


class _Counted:
    """A connection that keeps how many values each statement it runs binds."""

    def __init__(self, db):
        self.db = db
        self.bound: list[int] = []

    def __getattr__(self, name):
        return getattr(self.db, name)

    def execute(self, sql, values=()):
        self.bound.append(len(values))
        return self.db.execute(sql, values)

    def executemany(self, sql, rows):
        rows = list(rows)
        self.bound.extend({len(row) for row in rows})
        return self.db.executemany(sql, rows)


def _many_notices(tmp_path):
    """A store with a delivered notice about each of 1499 array elements, which also names its
    raw id, and those elements as (jobid, user, start_s, jobid_raw)."""
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    jobs = [("90_%d" % n, "alice", NOVEMBER, str(10_000 + n)) for n in range(1, 1500)]
    with db:
        db.executemany("INSERT INTO job_actions (jobid, start_s, action, status, decided_at,"
                       " run_id, partition, user, jobid_raw, source) VALUES (?, ?, 'email',"
                       " 'done', '2026-11-07T00:05:00Z', 'R1', 'gpu', ?, ?, 'decided')",
                       [(jobid, start, user, raw) for jobid, user, start, raw in jobs])
    return db, jobs


def test_a_notice_lookup_binds_no_more_values_than_an_old_sqlite_takes(tmp_path):
    db, jobs = _many_notices(tmp_path)
    counted = _Counted(db)
    assert query.notified(counted, jobs) == set(jobs), "every batch was asked and answered"
    assert max(counted.bound) <= 999, "a statement bound %d values" % max(counted.bound)
    db.close()


@pytest.mark.skipif(sys.version_info < (3, 11),
                    reason="Connection.setlimit is new in Python 3.11; the count of bound "
                           "values above covers older versions")
def test_a_notice_lookup_runs_on_an_sqlite_limited_to_999_values(tmp_path):
    import sqlite3
    db, jobs = _many_notices(tmp_path)
    db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
    assert query.notified(db, jobs) == set(jobs)
    db.close()


def _many_runs(tmp_path, count=1200, more=()):
    """A store of ``count`` runs a minute apart, each observing one confirmed job of its own,
    and the runs ``more`` names with the job each observes, opened read-only as a query opens
    it."""
    path = str(tmp_path / "idle.sqlite3")
    db = load_sqlite.connect(path)
    runs = [time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOVEMBER + 60 * n))
            for n in range(count)]
    with db:
        observed = [(run, str(n)) for n, run in enumerate(runs)] + list(more)
        db.executemany("INSERT INTO sweep_runs (run_id, partition, source_file, loaded_at,"
                       " jobs, qualified) VALUES (?, 'gpu', 'idle.jsonl', ?, 1, 1)",
                       [(run, run) for run, _ in observed])
        db.executemany("INSERT INTO job_observations (run_id, partition, jobid, user, label,"
                       " verdict, qualified, observed_at) VALUES (?, 'gpu', ?, 'alice',"
                       " 'wasteful', 'wasteful', 1, ?)",
                       [(run, jobid, run) for run, jobid in observed])
    db.close()
    return query.connect(path), runs


def test_a_selection_of_more_runs_or_jobs_than_an_old_sqlite_binds_is_answered_whole(
        tmp_path, capsys):
    db, runs = _many_runs(tmp_path)
    counted = _Counted(db)
    jobs = [str(n) for n in range(len(runs))]
    everything = "1-%d" % len(runs)
    query.cmd_hist(counted, _Args(runs=[everything], limit=5000, csv=True))
    printed = list(csv.reader(io.StringIO(capsys.readouterr().out)))
    listed, their_jobs = printed[:len(runs) + 1], printed[len(runs) + 1:]
    assert [row[listed[0].index("run_id")] for row in listed[1:]] == runs[::-1]
    assert sorted(row[their_jobs[0].index("jobid")] for row in their_jobs[1:]) == sorted(jobs)
    query.cmd_latest(counted, _Args(run=[everything], job=jobs, limit=5000, csv=True))
    assert sorted(row["jobid"] for row in _csv_rows(capsys)) == sorted(jobs)
    assert sorted(record["jobid"] for record in query.wasteful(counted, runs, unsent=False)) \
        == sorted(jobs)
    assert max(counted.bound) <= 999, "a statement bound %d values" % max(counted.bound)
    db.close()


def test_a_selected_run_or_job_id_holding_sql_is_matched_as_it_is_and_changes_nothing(
        tmp_path, capsys):
    odd_job = "9'); DROP TABLE job_observations; --"
    odd_run = "2026-12-01T00:00:00Z'; DELETE FROM sweep_runs WHERE '1' = '1"
    db, _ = _many_runs(tmp_path, count=3, more=[(odd_run, odd_job)])
    query.cmd_hist(db, _Args(runs=[odd_run], limit=50, csv=True))
    printed = list(csv.reader(io.StringIO(capsys.readouterr().out)))
    assert [row[printed[0].index("run_id")] for row in printed[1:2]] == [odd_run]
    assert [row[printed[2].index("jobid")] for row in printed[3:]] == [odd_job]
    query.cmd_latest(db, _Args(run=["1-4"], job=[odd_job, "1"], limit=50, csv=True))
    assert sorted(row["jobid"] for row in _csv_rows(capsys)) == sorted([odd_job, "1"])
    assert [record["jobid"] for record in query.wasteful(db, [odd_run], unsent=False)] == \
        [odd_job]
    assert db.execute("SELECT COUNT(*) FROM job_observations").fetchone()[0] == 4
    assert db.execute("SELECT COUNT(*) FROM sweep_runs").fetchone()[0] == 4
    assert db.execute("SELECT name FROM sqlite_temp_master").fetchall() == [], (
        "every TEMP table of a selection is dropped")
    db.close()


def _linked(db, jobid, raw, start):
    db.execute("INSERT INTO job_observations (run_id, partition, jobid, user, label, verdict,"
               " qualified, observed_at, start_s, jobid_raw) VALUES (?, 'gpu', ?, 'alice',"
               " 'wasteful', 'wasteful', 1, ?, ?, ?)",
               ("R%d" % start, jobid, "R%d" % start, start, raw))


@pytest.mark.parametrize("restarts,told", [((0, 1), True), ((0, 0), False), (None, False)],
                         ids=["requeued", "another-job", "accounting-silent"])
def test_an_id_that_a_stored_record_of_another_run_names_counts_only_across_requeues(
        tmp_path, accounting, restarts, told):
    runs, asked = accounting
    runs["90_3"] = list(zip((FEBRUARY, NOVEMBER), restarts)) if restarts else None
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        _act(db, "100", "email", "done", "alice", NOVEMBER, "2026-11-07T00:05:00Z")
        _linked(db, "90_3", "100", FEBRUARY)
    element = ("90_3", "alice", NOVEMBER, "")
    lineage = requeues.Lineage()
    assert query.notified(db, [element], lineage=lineage) == ({element} if told else set()), (
        "90_3 had raw id 100 in February; it is this run's raw id only if accounting puts "
        "both runs in one job")
    assert asked == ["90_3"], "accounting is asked once, for the job id at hand"
    db.close()


def test_a_notice_lookup_finds_every_id_by_index(tmp_path):
    db, jobs = _many_notices(tmp_path)
    with db:
        _linked(db, "90_1", "10001", NOVEMBER)
    plans = []

    class Planned(_Counted):
        def execute(self, sql, values=()):
            if sql.lstrip().startswith("SELECT"):
                plans.extend(str(step[-1]) for step in
                             self.db.execute("EXPLAIN QUERY PLAN " + sql, values))
            return super().execute(sql, values)

    asked = [("90_1", "alice", NOVEMBER, ""), ("10002", "alice", NOVEMBER, "")]
    assert query.notified(Planned(db), asked) == set(asked)
    assert plans and not [step for step in plans
                          if re.match(r"SCAN (TABLE )?job_(observations|actions)\b", step)], plans
    db.close()


def test_a_notice_that_may_have_gone_out_counts_as_sent(tmp_path):
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        for jobid, outcome in (("1", "sending"), ("2", "unknown"), ("3", "")):
            _act(db, jobid, "email", "failed", "alice", 0, "2026-08-13T01:00:00Z", outcome)
            _act(db, jobid, "kill", "planned", "alice", 0, "2026-08-13T00:00:00Z")
    asked = [(jobid, "alice", 0) for jobid in ("1", "2", "3")]
    assert query.notified(db, asked) == {("1", "alice", 0), ("2", "alice", 0)}
    rows, headers = query.pending_notices(db, "2026-08-01")
    assert [r[headers.index("jobid")] for r in rows] == ["3"], "a refused notice is owed"
    db.close()


def test_a_stored_health_snapshot_keeps_what_the_kill_stage_reads(tmp_path):
    from sgpu.sweep import kill_jobs
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    snapshot = {"run_id": "R1", "partition": "gpu", "swept_at": "2026-08-13T00:00:00Z",
                "window": "180m", "healthy": True, "identity_ok": True,
                "reasons": ["first", "second; still second"],
                "judged_labels": ["gpu-wasteful", "wasteful"],
                "problem_nodes": {"n1": ["drained: bad gpu"]}, "silent_nodes": ["n2"]}
    path = tmp_path / "health.json"
    path.write_text(json.dumps(snapshot))
    load_actions.load_health(db, str(path))
    found = query.health_rows(db, ["R1"], "gpu")
    assert found["judged_labels"] == ["gpu-wasteful", "wasteful"]
    assert found["reasons"] == ["first", "second; still second"]
    assert kill_jobs.avoid_nodes(found) == {"n1": ["drained: bad gpu"],
                                            "n2": ["no GPU metrics"]}
    db.close()


def _stored_whole(tmp_path, snapshot, kept=None):
    """The newest stored snapshot of gpu once ``snapshot`` is loaded and its row's healthy and
    reasons are set to refused; ``kept`` replaces the whole snapshot the row keeps."""
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    path = tmp_path / "health.json"
    path.write_text(json.dumps(snapshot))
    load_actions.load_health(db, str(path))
    with db:
        db.execute("UPDATE sweep_health SET healthy = 0, reasons = 'refused in the store'")
        if kept is not None:
            db.execute("UPDATE sweep_health SET snapshot = ?", (kept,))
    found = query.health_rows(db, ["R1"], "gpu")
    db.close()
    return found


def test_a_stored_health_snapshot_is_kept_whole_and_its_columns_win(tmp_path):
    snapshot = judged_health()
    found = _stored_whole(tmp_path, snapshot)
    assert (found["healthy"], found["reasons"]) == (False, ["refused in the store"])
    assert found == dict(snapshot, healthy=False, reasons=["refused in the store"])


@pytest.mark.parametrize("kept", ["", "not json", "[1]"], ids=["empty", "not-json", "list"])
def test_a_row_that_keeps_no_whole_snapshot_gives_only_its_columns(tmp_path, kept):
    found = _stored_whole(tmp_path, judged_health(), kept)
    assert sorted(found) == ["healthy", "judged_labels", "partition", "problem_nodes",
                             "reasons", "run_id", "silent_nodes", "swept_at", "window"]


def test_the_health_question_shows_dark_gpus_and_blank_for_a_run_before_they_were_counted(
        tmp_path, capsys):
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    for run_id, counts in (("2026-08-13T00:00:00Z", {"power_gpus": 9, "zero_power_gpus": 8}),
                           ("2026-08-12T00:00:00Z", {})):
        path = tmp_path / ("health-%s.json" % run_id[:10])
        path.write_text(json.dumps(dict(run_id=run_id, partition="gpu", swept_at=run_id,
                                        window="180m", identity_ok=True, power_units=2,
                                        zero_power_units=1, **counts)))
        load_actions.load_health(db, str(path))
    db.close()
    handle = query.connect(str(tmp_path / "idle.sqlite3"))
    query.cmd_health(handle, _Args(csv=True, run=[], unhealthy=False))
    handle.close()
    rows = _csv_rows(capsys)
    assert [(r["dark"], r["gpus"]) for r in rows] == [("8", "9"), ("", "")]


def test_the_health_question_reads_a_store_from_before_gpus_were_counted(tmp_path, capsys):
    import sqlite3
    path = str(tmp_path / "old.sqlite3")
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE sweep_health (run_id TEXT, partition TEXT, swept_at TEXT,"
               " window TEXT, slurm_jobs INTEGER, classified_jobs INTEGER,"
               " measured_jobs INTEGER, qualified_jobs INTEGER, power_units INTEGER,"
               " zero_power_units INTEGER, identity_ok INTEGER, healthy INTEGER,"
               " reasons TEXT)")
    db.execute("INSERT INTO sweep_health VALUES ('2026-08-13T00:00:00Z', 'gpu',"
               " '2026-08-13T00:00:00Z', '180m', 1, 1, 1, 0, 1, 0, 1, 1, '')")
    db.commit()
    db.close()
    handle = query.connect(path)
    query.cmd_health(handle, _Args(csv=True, run=[], unhealthy=False))
    handle.close()
    assert [(r["dark"], r["gpus"]) for r in _csv_rows(capsys)] == [("", "")]


def test_a_store_from_before_the_evidence_columns_still_reads(tmp_path):
    import sqlite3
    db = sqlite3.connect(str(tmp_path / "old.sqlite3"))
    db.execute("CREATE TABLE sweep_health (run_id TEXT, partition TEXT, swept_at TEXT,"
               " window TEXT, healthy INTEGER, reasons TEXT)")
    db.execute("INSERT INTO sweep_health VALUES ('R1', 'gpu', '2026-08-13T00:00:00Z',"
               " '180m', 1, '')")
    found = query.health_rows(db, [], "gpu")
    assert found["judged_labels"] == [] and found["problem_nodes"] == {}
    assert found["silent_nodes"] == [] and found["healthy"] is True
    db.close()


def test_a_skipped_kill_is_owed_nothing(tmp_path):
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                   " partition, user) VALUES ('1','kill','skipped',"
                   " '2026-08-13T00:00:00Z','R1','gpu','alice')")
    assert query.pending_notices(db, "2026-08-01")[0] == []
    db.close()


def test_a_planned_or_skipped_notice_does_not_block_a_later_one(tmp_path):
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    with db:
        db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                   " partition, user) VALUES ('1','kill','done','2026-08-13T00:00:00Z',"
                   " 'R1','gpu','alice')")
    for status in ("planned", "skipped", "failed"):
        with db:
            db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                       " partition, user) VALUES ('1','email',?,'2026-08-13T01:00:00Z',"
                       " 'R1','gpu','alice')"
                       " ON CONFLICT (jobid, start_s, action, source)"
                       " DO UPDATE SET status = excluded.status",
                       (status,))
        assert len(query.pending_notices(db, "2026-08-01")[0]) == 1, status
    with db:
        db.execute("UPDATE job_actions SET status = 'done' WHERE action = 'email'")
    assert query.pending_notices(db, "2026-08-01")[0] == []
    db.close()


def test_latest_takes_a_partition_a_user_or_an_account(store, capsys):
    query.cmd_latest(store, _Args(terms=["rtx"]))
    printed = capsys.readouterr().out
    assert "other" in printed and "new" not in printed

    query.cmd_latest(store, _Args(terms=["bob"]))
    assert "other" in capsys.readouterr().out

    query.cmd_latest(store, _Args(terms=["lab"]))
    printed = capsys.readouterr().out
    assert "new" in printed and "other" in printed


def test_several_names_mean_either(store, capsys):
    query.cmd_latest(store, _Args(terms=["alice", "rtx"]))
    printed = capsys.readouterr().out
    assert "new" in printed and "other" in printed
    assert "matched against partition, user or account" in printed


def test_a_name_that_is_nothing_says_so_even_with_no_rows(store, capsys):
    query.cmd_latest(store, _Args(terms=["alise"]))
    printed = capsys.readouterr()
    assert "(nothing)" in printed.out
    assert "'alise' names no partition, user or account" in printed.err


def test_a_name_that_is_two_things_matches_both(tmp_path):
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    for run, (partition, account) in enumerate([("kempner_dev", "other_lab"),
                                                ("other_part", "kempner_dev")], 1):
        artifact = tmp_path / ("idle_%d.jsonl" % run)
        record = _observation("2026-08-1%dT00:00:00Z" % run, str(run), partition)
        record["account"] = account
        artifact.write_text(json.dumps(record) + "\n")
        load_sqlite.load_file(db, str(artifact))
    where, values = query.whoever(["kempner_dev"])
    rows, _ = query.query(db, "SELECT jobid FROM job_observations o WHERE 1=1" + where, values)
    assert sorted(r[0] for r in rows) == ["1", "2"], "matched one column only"
    db.close()


def _runs(db):
    return [r[0] for r in query.query(
        db, "SELECT DISTINCT run_id FROM sweep_runs ORDER BY run_id DESC")[0]]


def test_hist_can_be_named_by_index_range_or_run_id(store, capsys):
    known = _runs(store)
    assert len(known) >= 4

    query.cmd_hist(store, _Args(runs=["1"]))
    assert known[0] in capsys.readouterr().out

    query.cmd_hist(store, _Args(runs=["2-3"]))
    printed = capsys.readouterr().out
    assert known[1] in printed and known[2] in printed and known[0] not in printed

    query.cmd_hist(store, _Args(runs=[known[3]]))
    printed = capsys.readouterr().out
    assert known[3] in printed and known[0] not in printed


def test_selectors_can_be_mixed_and_are_not_repeated(store, capsys):
    known = _runs(store)
    query.cmd_hist(store, _Args(runs=["1", "1-2", known[0]]))
    printed = capsys.readouterr().out
    assert printed.count(known[0]) == 1, "the same run listed twice"
    assert known[1] in printed


def test_a_run_selection_narrows_the_pending_notices(decided):
    runs = query.known_runs(decided, "job_actions")
    everything, _ = query.pending_notices(decided, "")
    one, _ = query.pending_notices(decided, "", runs=[runs[0]])
    assert 0 < len(one) < len(everything)


def test_a_status_selection_separates_killed_from_planned(decided):
    planned, _ = query.pending_notices(decided, "", statuses=("planned",))
    done, _ = query.pending_notices(decided, "", statuses=("done",))
    assert {r[2] for r in planned} <= {"planned"}
    assert {r[2] for r in done} <= {"done"}


def test_the_interlock_can_be_turned_off(decided):
    rows, headers = query.pending_notices(decided, "")
    jobid, user = rows[0][headers.index("jobid")], rows[0][headers.index("user")]
    path = decided.execute("PRAGMA database_list").fetchall()[0][2]
    writable = load_sqlite.connect(path)
    with writable:
        writable.execute("INSERT OR REPLACE INTO job_actions "
                         "(jobid, action, status, decided_at, user) VALUES (?,?,?,?,?)",
                         (jobid, "email", "done", "2026-08-12T00:00:00Z", user))
    writable.close()
    held, _ = query.pending_notices(decided, "")
    assert jobid not in {r[headers.index("jobid")] for r in held}
    again, _ = query.pending_notices(decided, "", unsent=False)
    assert jobid in {r[headers.index("jobid")] for r in again}


def test_the_metric_and_gpu_joins_survive_the_parameterisation(decided):
    for kw in ({}, {"unsent": False}, {"runs": ["latest"]}):
        rows, headers = query.pending_notices(decided, "", **kw)
        assert rows, kw
        assert "gpus" in headers and "metric_pairs" in headers


def test_no_since_means_all_of_history(decided):
    assert query.pending_notices(decided, "")[0]


def test_the_index_column_numbers_from_the_whole_history(store, capsys):
    known = _runs(store)
    query.cmd_hist(store, _Args(runs=["3"]))
    row = [ln for ln in capsys.readouterr().out.splitlines() if known[2] in ln][0]
    assert row.split()[0] == "3"


def test_an_index_nobody_has_is_a_complaint_not_an_empty_table(store, capsys):
    with pytest.raises(settings.ConfigError):
        query.cmd_hist(store, _Args(runs=["99"]))
    err = capsys.readouterr().err
    assert "99" in err and "only" in err and "run" in err


def test_a_run_id_that_matches_nothing_says_which(store, capsys):
    with pytest.raises(settings.ConfigError):
        query.cmd_hist(store, _Args(runs=["2026-99-99T00:00:00Z"]))
    assert "no run_id matches" in capsys.readouterr().err


def test_a_run_id_prefix_selects_a_day(store, capsys):
    known = _runs(store)
    day = known[0][:10]
    query.cmd_hist(store, _Args(runs=[day]))
    printed = capsys.readouterr().out
    assert known[0] in printed


def test_the_one_ambiguous_shape_says_what_it_read(capsys):
    chosen, complaints = query.pick_runs(["2026-08-13T00:00:00Z"], ["2026-08"])
    assert chosen == []
    assert complaints and "full timestamp" in complaints[0] and "--since" in complaints[0]


def test_a_run_id_is_never_read_as_an_index():
    known = ["2026-08-13T20:17:30Z", "2026-08-12T18:34:33Z"]
    assert query.pick_runs(known, [known[1]])[0] == [known[1]]
    assert query.pick_runs(known, ["2"])[0] == [known[1]]


@pytest.mark.parametrize("selector", spelled("2") + spelled("1-2") + spelled("2026-08-13T"),
                         ids=ascii)
def test_a_run_selector_in_digits_other_than_ascii_selects_nothing(selector):
    known = ["2026-08-13T20:17:30Z", "2026-08-12T18:34:33Z"]
    assert query.pick_runs(known, [selector]) == ([], ["%s: no run_id matches" % selector])
    assert query._suggest(selector) == ""


def _help_for(*argv):
    import contextlib
    import io
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert query.main(list(argv) + ["--help"]) == 0
    return out.getvalue()


def test_the_usage_names_the_command_somebody_actually_types():
    assert "Usage: sgpu sweep query" in _help_for()
    for question in ("latest", "hist", "offenders"):
        assert "Usage: sgpu sweep query %s" % question in _help_for(question), question


def test_the_help_shows_the_shared_vocabulary():
    printed = _help_for()
    assert "[NAME] to narrow" in printed and "[RUN] lists that run" in printed
    for form in ("--run", "--job", "--min", "--metric", "in any order"):
        assert form in printed, form
    assert "latest alice --run 3 --min" in printed


def test_the_help_does_not_name_a_script_that_no_longer_exists():
    assert "query.py" not in _help_for()


def test_every_question_description_stays_on_its_own_line():
    listing = _help_for().split("Commands:")[1]
    lines = {line.strip().split(" ")[0]: line for line in listing.splitlines() if line.strip()}
    for name in [*query.COMMANDS, "sql"]:
        assert name in lines, "%r is not in the help" % name
        assert len(lines[name].split()) > 1, "%r has no description on its line" % name


def test_no_help_line_is_wider_than_a_terminal():
    for line in _help_for().splitlines():
        assert len(line) <= 79, "%d chars: %r" % (len(line), line)


def test_importing_this_module_does_not_read_a_config_file(tmp_path, monkeypatch):
    monkeypatch.delenv("SGPU_SWEEP_BASE")
    broken = tmp_path / "config.toml"
    broken.write_text("[paths]\nlogs = $nonsense\n")
    done = subprocess.run(
        [sys.executable, "-c", "import sgpu.sweep.query; print('imported')"],
        capture_output=True, text=True,
        env=child_env.environment(SGPU_SWEEP_CONFIG=str(broken)))
    assert done.returncode == 0, done.stderr
    assert "imported" in done.stdout

    good = tmp_path / "good.toml"
    good.write_text('[paths]\nbase = "%s"\n' % tmp_path)
    os.environ["SGPU_SWEEP_CONFIG"] = str(good)
    try:
        settings._CONFIG_CACHE.clear()
        assert query._default_db() == str(tmp_path / "idle.sqlite3")
    finally:
        os.environ.pop("SGPU_SWEEP_CONFIG", None)
        settings._CONFIG_CACHE.clear()


@pytest.fixture
def spread(tmp_path):
    path = str(tmp_path / "spread.sqlite3")
    db = load_sqlite.connect(path)
    files = {
        "old_both": [_observation("2026-08-01T00:00:00Z", "g1", "gpu"),
                     _observation("2026-08-01T00:00:00Z", "r1", "rtx", user="bob")],
        "new_gpu": [_observation("2026-08-02T00:00:00Z", "g2", "gpu")],
    }
    for name, records in files.items():
        artifact = tmp_path / ("idle_%s.jsonl" % name)
        artifact.write_text("".join(json.dumps(r) + "\n" for r in records))
        load_sqlite.load_file(db, str(artifact))
    db.close()
    handle = query.connect(path)
    yield handle
    handle.close()


def test_latest_keeps_a_partition_whose_newest_run_is_older(spread, capsys):
    query.cmd_latest(spread, _Args(csv=True))
    rows = _csv_rows(capsys)
    assert {r["partition"] for r in rows} == {"gpu", "rtx"}
    assert {r["jobid"] for r in rows} == {"g2", "r1"}


def test_selectors_narrow_and_compose_in_any_order(spread, capsys):
    query.cmd_latest(spread, _Args(csv=True))
    everything = {r["jobid"] for r in _csv_rows(capsys)}

    query.cmd_latest(spread, _Args(csv=True, terms=["rtx"]))
    by_name = {r["jobid"] for r in _csv_rows(capsys)}
    query.cmd_latest(spread, _Args(csv=True, job=["r1"]))
    by_job = {r["jobid"] for r in _csv_rows(capsys)}
    query.cmd_latest(spread, _Args(csv=True, terms=["rtx"], job=["r1"]))
    both = {r["jobid"] for r in _csv_rows(capsys)}

    assert by_name < everything and by_job < everything
    assert both == by_name & by_job, "combining selectors must narrow, not widen"


def test_a_run_selection_replaces_the_latest_default(spread, capsys):
    query.cmd_latest(spread, _Args(csv=True, run=["2026-08-01T00:00:00Z"]))
    rows = _csv_rows(capsys)
    assert {r["jobid"] for r in rows} == {"g1", "r1"}


def test_a_run_index_counts_from_the_newest(spread, capsys):
    query.cmd_latest(spread, _Args(csv=True, run=["2"]))
    assert {r["jobid"] for r in _csv_rows(capsys)} == {"g1", "r1"}


def test_an_account_name_is_refused_by_actions_which_has_no_such_column(acted, capsys):
    query.cmd_actions(acted, _Args(terms=["lab"]))
    printed = capsys.readouterr()
    assert "names no partition or user" in printed.err
    assert "(nothing)" in printed.out


def test_a_bare_name_still_finds_a_user_in_actions(acted, capsys):
    query.cmd_actions(acted, _Args(csv=True, terms=["bob"]))
    assert {r["user"] for r in _csv_rows(capsys)} == {"bob"}


def _widest(capsys):
    return max((len(line) for line in capsys.readouterr().out.splitlines()), default=0)


def test_min_drops_the_widest_column(store, capsys):
    query.cmd_latest(store, _Args(csv=True, min=True))
    headers = _csv_rows(capsys)[0].keys()
    assert "name" not in headers and "account" not in headers
    assert set(headers) == {"run_id", "jobid", "user", "partition", "verdict", "confirmed"}


def test_min_is_narrower_once_a_name_is_a_real_length(tmp_path, capsys):
    path = str(tmp_path / "wide.sqlite3")
    db = load_sqlite.connect(path)
    record = _observation("2026-08-01T00:00:00Z", "j1", "kempner_h100_priority2")
    record["name"] = "train_llama_70b_multinode_resume_from_checkpoint"
    record["account"] = "kempner_someone_very_long_lab"
    artifact = tmp_path / "idle_x.jsonl"
    artifact.write_text(json.dumps(record) + "\n")
    load_sqlite.load_file(db, str(artifact))
    db.close()

    handle = query.connect(path)
    try:
        query.cmd_latest(handle, _Args())
        wide = _widest(capsys)
        query.cmd_latest(handle, _Args(min=True))
        narrow = _widest(capsys)
    finally:
        handle.close()
    assert narrow < wide, "%d is not narrower than %d" % (narrow, wide)


def test_metric_reads_its_columns_from_the_store(tmp_path, capsys):
    path = str(tmp_path / "odd.sqlite3")
    db = load_sqlite.connect(path)
    record = _observation("2026-08-01T00:00:00Z", "j1", "gpu")
    record["sweep_metrics"] = {"GPU%": 1.5, "SOMETHING_NEW": 42.0}
    artifact = tmp_path / "idle_x.jsonl"
    artifact.write_text(json.dumps(record) + "\n")
    load_sqlite.load_file(db, str(artifact))
    db.close()

    handle = query.connect(path)
    try:
        query.cmd_latest(handle, _Args(csv=True, metric=True))
        row = _csv_rows(capsys)[0]
        assert row["SOMETHING_NEW"] == "42.0"
        assert row["GPU%"] == "1.5"
        assert list(row).index("GPU%") < list(row).index("SOMETHING_NEW")
    finally:
        handle.close()


@pytest.fixture
def measured(tmp_path):
    path = str(tmp_path / "measured.sqlite3")
    db = load_sqlite.connect(path)
    for run, gpu, power in (("2026-08-01T00:00:00Z", 0.0, 60.0),
                            ("2026-08-02T00:00:00Z", 1.0, 80.0)):
        record = _observation(run, "j1", "gpu")
        record["sweep_metrics"] = {"GPU%": gpu, "POWER_W": power}
        artifact = tmp_path / ("idle_%s.jsonl" % run[:10])
        artifact.write_text(json.dumps(record) + "\n")
        load_sqlite.load_file(db, str(artifact))
    db.close()
    handle = query.connect(path)
    yield handle
    handle.close()


def test_the_metric_mean_covers_every_run_not_only_the_selected_one(measured, capsys):
    query.cmd_latest(measured, _Args(csv=True, metric=True))
    row = _csv_rows(capsys)[0]
    assert int(row["runs"]) == 2, "the mean must cover both observations"
    assert float(row["GPU%"]) == 0.5, "mean of 0.0 and 1.0, not the latest run's 1.0"
    assert float(row["POWER_W"]) == 70.0


def test_narrowing_to_one_run_still_means_over_all_of_them(measured, capsys):
    query.cmd_latest(measured, _Args(csv=True, metric=True, run=["2026-08-01T00:00:00Z"]))
    row = _csv_rows(capsys)[0]
    assert int(row["runs"]) == 2 and float(row["GPU%"]) == 0.5


def test_a_store_with_no_metrics_says_so_rather_than_failing(store, capsys):
    query.cmd_latest(store, _Args(metric=True))
    printed = capsys.readouterr().out
    assert "holds no metrics" in printed
    assert "runs" in printed


def test_the_metric_mean_agrees_with_the_job_report(measured, capsys):
    query.cmd_job(measured, _Args(jobid="j1"))
    printed = capsys.readouterr().out
    from_job = dict(line.split()[:2] for line in printed.splitlines()
                    if line.strip().startswith(("GPU%", "POWER_W")))
    assert from_job, printed

    query.cmd_latest(measured, _Args(csv=True, metric=True))
    row = _csv_rows(capsys)[0]
    for metric, mean in from_job.items():
        assert float(row[metric]) == float(mean), "%s: %s vs %s" % (metric, row[metric], mean)


def test_min_and_metric_are_refused_together(capsys):
    assert query.main(["latest", "--min", "--metric"]) == 2
    assert "not allowed with" in capsys.readouterr().err


def test_hist_lists_the_jobs_in_the_run_it_names(store, capsys):
    query.cmd_hist(store, _Args(runs=["1"]))
    printed = capsys.readouterr().out
    assert "run_id" in printed and "confirmed" in printed
    assert "new" in printed, "the jobs in that run have to be listed"


def test_hist_with_no_selector_is_still_the_history(store, capsys):
    query.cmd_hist(store, _Args())
    printed = capsys.readouterr().out
    assert "gaps between run_ids" in printed
    assert "partitions" in printed


def _path(db):
    return db.execute("PRAGMA database_list").fetchall()[0][2]


def _ask(db, argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        query.main(["--db", _path(db)] + argv)
    return out.getvalue()


def test_a_flag_before_a_name_does_not_swallow_it(spread):
    before = _ask(spread, ["latest", "rtx", "--run", "2", "--csv"])
    after = _ask(spread, ["latest", "--run", "2", "rtx", "--csv"])
    assert before == after, "the flag swallowed the name:\n%r\n%r" % (before, after)
    assert "r1" in before


def test_several_runs_can_be_named_by_comma_or_by_repeating(spread):
    commas = _ask(spread, ["latest", "--run", "1,2", "--csv"])
    assert commas == _ask(spread, ["latest", "--run", "1", "--run", "2", "--csv"])
    assert "g1" in commas and "g2" in commas and "r1" in commas


def test_a_repeated_flag_does_not_accumulate_across_calls(spread):
    _ask(spread, ["latest", "--run", "2", "--csv"])
    assert "g2" in _ask(spread, ["latest", "--csv"]), "the previous --run leaked into this call"


def test_hist_takes_the_same_comma_form_as_the_flag(spread):
    assert _ask(spread, ["hist", "1,2", "--csv"]) == _ask(spread, ["hist", "1", "2", "--csv"])


def test_the_old_name_still_answers_and_says_what_it_is_now(spread, capsys):
    assert _ask(spread, ["runs", "1", "--csv"]) == _ask(spread, ["hist", "1", "--csv"])
    assert "`runs` is now `hist`" in capsys.readouterr().err


def test_the_old_name_is_not_in_the_help():
    printed = _help_for()
    assert "hist" in printed and "runs " not in printed


def test_the_job_name_is_not_in_the_default_columns(store, capsys):
    query.cmd_latest(store, _Args(csv=True))
    assert "name" not in _csv_rows(capsys)[0]


def test_full_puts_the_job_name_back(store, capsys):
    query.cmd_latest(store, _Args(csv=True, full=True))
    row = _csv_rows(capsys)[0]
    assert row["name"] == "train"
    assert "account" in row


@pytest.fixture
def decided(tmp_path):
    path = str(tmp_path / "decided.sqlite3")
    db = load_sqlite.connect(path)
    rounds = (("2026-08-01T00:00:00Z", "carol", "9"),
              ("2026-08-02T00:00:00Z", "dave", "10"))
    for run, user, jobid in rounds:
        observed = tmp_path / ("idle_%s.jsonl" % run[:10])
        observed.write_text(json.dumps(_observation(run, jobid, "gpu", user=user)) + "\n")
        load_sqlite.load_file(db, str(observed))
        record = {"jobid": jobid, "action": "kill", "status": "planned",
                  "decided_at": run, "user": user, "partition": "gpu",
                  "run_id": run, "target": jobid}
        artifact = tmp_path / ("kills_%s.jsonl" % run[:10])
        artifact.write_text(json.dumps(record) + "\n")
        load_actions.load_file(db, str(artifact))
    db.close()
    handle = query.connect(path)
    yield handle
    handle.close()


def test_actions_shows_the_newest_run_by_default(decided, capsys):
    query.cmd_actions(decided, _Args(csv=True))
    assert {r["user"] for r in _csv_rows(capsys)} == {"dave"}


def test_since_widens_actions_past_the_newest_run(decided, capsys):
    query.cmd_actions(decided, _Args(csv=True, since="2020-01-01T00:00:00Z"))
    assert {r["user"] for r in _csv_rows(capsys)} == {"carol", "dave"}


def test_naming_a_run_beats_the_default(decided, capsys):
    query.cmd_actions(decided, _Args(csv=True, run=["2026-08-01T00:00:00Z"]))
    assert {r["user"] for r in _csv_rows(capsys)} == {"carol"}


def test_a_decision_with_no_run_id_is_not_in_a_run_scoped_view(tmp_path, capsys):
    path = str(tmp_path / "mixed.sqlite3")
    db = load_sqlite.connect(path)
    records = [{"jobid": "1", "action": "kill", "status": "planned", "user": "old",
                "partition": "gpu", "decided_at": "2026-08-01T00:00:00Z"},
               {"jobid": "2", "action": "kill", "status": "planned", "user": "new",
                "partition": "gpu", "decided_at": "2026-08-02T00:00:00Z",
                "run_id": "2026-08-02T00:00:00Z"}]
    artifact = tmp_path / "kills_x.jsonl"
    artifact.write_text("".join(json.dumps(r) + "\n" for r in records))
    load_actions.load_file(db, str(artifact))
    db.close()

    handle = query.connect(path)
    try:
        query.cmd_actions(handle, _Args(csv=True))
        assert {r["user"] for r in _csv_rows(capsys)} == {"new"}
        query.cmd_actions(handle, _Args(csv=True, since="2020-01-01T00:00:00Z"))
        assert {r["user"] for r in _csv_rows(capsys)} == {"old", "new"}
    finally:
        handle.close()


def test_actions_says_that_it_narrowed(acted, capsys):
    query.cmd_actions(acted, _Args())
    printed = capsys.readouterr().out
    assert "newest run" in printed and "--since" in printed


def test_a_flag_written_without_its_dashes_is_guessed(acted, capsys):
    query.cmd_actions(acted, _Args(terms=["run", "1"]))
    err = capsys.readouterr().err
    assert "did you mean --run?" in err
    assert "`--run 1`, or `--job 1`" in err


def test_a_run_id_typed_as_a_name_is_guessed_too(store, capsys):
    query.cmd_latest(store, _Args(terms=["2026-08-13T22:22:35Z"]))
    assert "did you mean `--run 2026-08-13T22:22:35Z`?" in capsys.readouterr().err


def test_an_ordinary_typo_gets_no_bogus_suggestion(store, capsys):
    query.cmd_latest(store, _Args(terms=["alise"]))
    err = capsys.readouterr().err
    assert "names no partition, user or account" in err
    assert "did you mean" not in err


def test_a_decided_at_timestamp_names_the_run_that_was_in_effect():
    known = ["2026-08-13T22:22:35Z", "2026-08-13T20:17:30Z"]
    chosen, complaints = query.pick_runs(known, ["2026-08-13T22:24:15Z"])
    assert chosen == []
    assert "the run in effect then was 2026-08-13T22:22:35Z" in complaints[0]


def test_a_timestamp_before_every_run_suggests_nothing(capsys):
    chosen, complaints = query.pick_runs(["2026-08-13T22:22:35Z"], ["2020-01-01T00:00:00Z"])
    assert chosen == [] and "in effect" not in complaints[0]


def test_an_ordinary_typo_is_not_given_a_run(capsys):
    chosen, complaints = query.pick_runs(["2026-08-13T22:22:35Z"], ["banana"])
    assert chosen == [] and complaints == ["banana: no run_id matches"]


def test_the_actions_footer_names_the_runs_it_is_showing(decided, capsys):
    query.cmd_actions(decided, _Args())
    printed = capsys.readouterr().out
    assert "showing each partition's newest run: 2026-08-02T00:00:00Z" in printed
    query.cmd_actions(decided, _Args(csv=True, run=["2026-08-02T00:00:00Z"]))
    assert {r["user"] for r in _csv_rows(capsys)} == {"dave"}


def test_a_question_typed_as_a_run_names_the_command_that_asks_it(store, capsys):
    query.cmd_hist(store, _Args(runs=["1", "actions"]))
    err = capsys.readouterr().err
    assert "'actions' is a question, not a run" in err
    assert "sgpu sweep query actions --run 1" in err
    assert "sgpu sweep query hist 1 --actions" in err


def test_a_question_typed_as_a_run_does_not_become_a_selector(store, capsys):
    query.cmd_hist(store, _Args(runs=["1", "actions"]))
    printed = capsys.readouterr().out
    assert "run_id" in printed and "(nothing)" not in printed


def test_hist_can_show_what_a_run_decided(decided, capsys):
    query.cmd_hist(decided, _Args(runs=["2026-08-02T00:00:00Z"], actions=True))
    printed = capsys.readouterr().out
    assert "dave" in printed and "killed" in printed and "emailed" in printed


def test_the_outcome_columns_are_opt_in(decided, capsys):
    query.cmd_hist(decided, _Args(runs=["2026-08-02T00:00:00Z"]))
    printed = capsys.readouterr().out
    assert "killed" not in printed and "emailed" not in printed


def test_the_outcome_view_is_one_row_per_job(decided, capsys):
    query.cmd_latest(decided, _Args(csv=True, actions=True, run=["2026-08-02T00:00:00Z"]))
    rows = _csv_rows(capsys)
    assert len(rows) == 1
    assert rows[0]["killed"] == "planned" and rows[0]["emailed"] == "-"


def test_a_job_with_no_decision_shows_a_dash_rather_than_vanishing(decided, capsys):
    query.cmd_latest(decided, _Args(csv=True, actions=True, run=["2026-08-02T00:00:00Z"]))
    assert _csv_rows(capsys)[0]["emailed"] == "-", "no email row: say so, do not drop the job"


@pytest.mark.parametrize("observed,told", [
    (dict(jobid="4200_7", jobid_raw="4242"), ("4242", "")),
    (dict(jobid="4242"), ("4200_7", "4242")),
], ids=["told-under-the-raw-id", "told-as-the-element"])
def test_the_emailed_column_counts_a_notice_under_either_id_of_an_array_element(
        tmp_path, capsys, observed, told):
    path = str(tmp_path / "idle.sqlite3")
    db = load_sqlite.connect(path)
    run = "2026-11-07T00:00:00Z"
    artifact = tmp_path / "idle_gpu.jsonl"
    artifact.write_text("".join(
        json.dumps(dict(_observation(run, job["jobid"]), start_s=1_794_000_000,
                        jobid_raw=job.get("jobid_raw", ""))) + "\n"
        for job in (observed, dict(jobid="4200_8", jobid_raw="4243"))))
    load_sqlite.load_file(db, str(artifact))
    with db:
        db.execute("INSERT INTO job_actions (jobid, start_s, action, status, decided_at, run_id,"
                   " partition, user, jobid_raw) VALUES (?, 1794000000, 'email', 'done',"
                   " '2026-11-06T00:05:00Z', '2026-11-06T00:00:00Z', 'gpu', 'alice', ?)", told)
    db.close()
    handle = query.connect(path)
    try:
        query.cmd_latest(handle, _Args(csv=True, actions=True))
    finally:
        handle.close()
    shown = {r["jobid"]: r["emailed"] for r in _csv_rows(capsys)}
    assert shown[observed["jobid"]] == "done", "the notice under its other id covers it"
    assert shown == {observed["jobid"]: "done", "4200_8": "-"}, "the next element was not told"


def test_the_outcome_is_current_standing_not_what_the_run_did(decided, capsys):
    query.cmd_latest(decided, _Args(actions=True, run=["2026-08-01T00:00:00Z"]))
    printed = capsys.readouterr().out
    assert "standing NOW, not what the selected run did" in printed


def test_pending_keeps_what_was_not_carried_out(tmp_path, capsys):
    path = str(tmp_path / "outcomes.sqlite3")
    db = load_sqlite.connect(path)
    run = "2026-08-01T00:00:00Z"
    observed = [_observation(run, "done1"), _observation(run, "half"),
                _observation(run, "none")]
    artifact = tmp_path / "idle_x.jsonl"
    artifact.write_text("".join(json.dumps(r) + "\n" for r in observed))
    load_sqlite.load_file(db, str(artifact))
    decisions = [
        {"jobid": "done1", "action": "kill", "status": "done", "decided_at": run,
         "user": "alice", "partition": "gpu", "run_id": run},
        {"jobid": "done1", "action": "email", "status": "done", "decided_at": run,
         "user": "alice", "partition": "gpu", "run_id": run},
        {"jobid": "half", "action": "kill", "status": "done", "decided_at": run,
         "user": "alice", "partition": "gpu", "run_id": run},
        {"jobid": "half", "action": "email", "status": "skipped", "decided_at": run,
         "user": "alice", "partition": "gpu", "run_id": run, "detail": "no address"},
    ]
    acted = tmp_path / "kills_x.jsonl"
    acted.write_text("".join(json.dumps(r) + "\n" for r in decisions))
    load_actions.load_file(db, str(acted))
    db.close()

    handle = query.connect(path)
    try:
        handle_args = _Args(csv=True, actions=True, run=[run])
        query.cmd_latest(handle, handle_args)
        assert {r["jobid"] for r in _csv_rows(capsys)} == {"done1", "half", "none"}

        query.cmd_latest(handle, _Args(csv=True, pending=True, run=[run]))
        left = {r["jobid"] for r in _csv_rows(capsys)}
        assert left == {"half", "none"}, "done/done is finished; the other two are not"
    finally:
        handle.close()


def test_pending_implies_the_columns_it_filters_on(decided, capsys):
    query.cmd_latest(decided, _Args(csv=True, pending=True, run=["2026-08-02T00:00:00Z"]))
    assert "killed" in _csv_rows(capsys)[0]


def test_the_tally_counts_what_the_check_is_actually_about(decided, capsys):
    query.cmd_latest(decided, _Args(actions=True, run=["2026-08-02T00:00:00Z"]))
    printed = capsys.readouterr().out
    assert "1 confirmed, 0 killed, 0 notices delivered" in printed


def test_the_tally_names_jobs_nobody_can_be_told_about(tmp_path, capsys):
    path = str(tmp_path / "silent.sqlite3")
    db = load_sqlite.connect(path)
    run = "2026-08-01T00:00:00Z"
    artifact = tmp_path / "idle_x.jsonl"
    artifact.write_text(json.dumps(_observation(run, "j1")) + "\n")
    load_sqlite.load_file(db, str(artifact))
    acted = tmp_path / "kills_x.jsonl"
    acted.write_text(json.dumps(
        {"jobid": "j1", "action": "email", "status": "skipped", "decided_at": run,
         "user": "alice", "partition": "gpu", "run_id": run, "detail": "no address"}) + "\n")
    load_actions.load_file(db, str(acted))
    db.close()

    handle = query.connect(path)
    try:
        query.cmd_latest(handle, _Args(actions=True, run=[run]))
        assert "1 with nobody to tell" in capsys.readouterr().out
    finally:
        handle.close()


def test_users_counts_only_the_selected_run(spread, capsys):
    query.cmd_users(spread, _Args(csv=True))
    everyone = {r["user"]: r["confirmed_obs"] for r in _csv_rows(capsys)}
    query.cmd_users(spread, _Args(csv=True, run=["2026-08-02T00:00:00Z"]))
    scoped = {r["user"]: r["confirmed_obs"] for r in _csv_rows(capsys)}
    assert set(scoped) < set(everyone), "scoping must narrow the population"


def test_users_says_what_it_was_scoped_to(spread, capsys):
    query.cmd_users(spread, _Args(terms=["rtx"]))
    assert "scoped to: name rtx" in capsys.readouterr().out


def test_an_unscoped_aggregate_claims_no_scope(spread, capsys):
    query.cmd_users(spread, _Args())
    assert "scoped to" not in capsys.readouterr().out


def test_partitions_is_scoped_the_same_way(spread, capsys):
    query.cmd_partitions(spread, _Args(csv=True, run=["2026-08-02T00:00:00Z"]))
    assert {r["partition"] for r in _csv_rows(capsys)} == {"gpu"}


@pytest.mark.parametrize("command", ["users", "partitions", "latest", "offenders", "actions",
                                     "health"])
def test_a_run_selection_that_matches_no_run_is_refused(spread, capsys, command):
    path = spread.execute("PRAGMA database_list").fetchall()[0][2]
    assert query.main(["--db", path, command, "--run", "999999", "--csv"]) == 2
    said = capsys.readouterr()
    assert said.out == "", "a --run that matches nothing still answered: %r" % said.out
    assert "--run '999999' matches no run in this store" in said.err, said.err


def test_a_selection_that_matches_some_runs_answers_for_those(spread, capsys):
    query.cmd_users(spread, _Args(csv=True, run=["2026-08-02T00:00:00Z"]))
    alone = _csv_rows(capsys)
    query.cmd_users(spread, _Args(csv=True, run=["2026-08-02T00:00:00Z", "999999"]))
    assert _csv_rows(capsys) == alone


def test_hist_refuses_runs_named_that_match_no_run(spread, capsys):
    path = spread.execute("PRAGMA database_list").fetchall()[0][2]
    assert query.main(["--db", path, "hist", "999999", "--csv"]) == 2
    said = capsys.readouterr()
    assert said.out == "", "hist answered for runs that match nothing: %r" % said.out
    assert "hist: '999999' matches no run in this store" in said.err, said.err


def test_hist_answers_for_the_runs_named_that_match_and_warns_about_the_rest(spread, capsys):
    path = spread.execute("PRAGMA database_list").fetchall()[0][2]
    assert query.main(["--db", path, "hist", "1", "--csv"]) == 0
    alone = capsys.readouterr().out
    assert query.main(["--db", path, "hist", "1", "999999", "--csv"]) == 0
    said = capsys.readouterr()
    assert said.out == alone and alone
    assert "999999: there are only 2 runs" in said.err, said.err


def test_confirmed_narrows_every_report_that_shows_job_rows(store, capsys):
    query.cmd_latest(store, _Args(csv=True, confirmed=True))
    assert "other" not in {r["jobid"] for r in _csv_rows(capsys)}
    query.cmd_hist(store, _Args(runs=["1"], csv=True, confirmed=True))
    assert "other" not in capsys.readouterr().out


def _listed_jobs(capsys):
    lines = capsys.readouterr().out.splitlines()
    start = next(index for index, line in enumerate(lines) if "jobid" in line.split(","))
    return sorted(row["jobid"] for row in csv.DictReader(lines[start:]))


@pytest.mark.parametrize("argv", [["latest"], ["hist", "1"]], ids=["latest", "hist"])
def test_confirmed_is_accepted_wherever_job_rows_are_shown(store, capsys, argv):
    path = store.execute("PRAGMA database_list").fetchall()[0][2]
    assert query.main(["--db", path, *argv, "--csv"]) == 0
    assert _listed_jobs(capsys) == ["new", "other"]
    assert query.main(["--db", path, *argv, "--confirmed", "--csv"]) == 0
    assert _listed_jobs(capsys) == ["new"]


@pytest.mark.parametrize("text", ["24h", "7d", "90m", "45s"])
def test_since_turns_an_age_into_a_utc_instant(text):
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", query.since_instant(text))


@pytest.mark.parametrize("text", ["", "2026-11-01", "2026-11-01T09:00",
                                  "2026-11-01T09:00:00Z"])
def test_since_keeps_an_instant_as_given(text):
    assert query.since_instant(text) == text


@pytest.mark.parametrize("text", ["2w", "1h30m", "24 h", "1.5h", "-1d", "yesterday",
                                  "2026/11/01", "R1", "1e308d"])
def test_since_refuses_what_it_cannot_read(text):
    with pytest.raises(settings.ConfigError) as raised:
        query.since_instant(text)
    said = str(raised.value)
    assert repr(text) in said
    assert "a whole number with s, m, h or d" in said and "2026-11-01T09:00:00Z" in said


@pytest.mark.parametrize("text", ["36501d", "99999999999999999999d", "9" * 400 + "s"],
                         ids=lambda text: text[:24])
def test_since_refuses_an_age_too_long_to_count_back(text):
    with pytest.raises(settings.ConfigError) as raised:
        query.since_instant(text)
    assert str(raised.value).startswith("--since: invalid duration %r: longer than 36500d"
                                        % text)


def _queries_taking_since():
    import typer.main

    from sgpu.sweep import cli
    group = typer.main.get_command(cli.app).get_command(None, "query")
    return sorted(name for name in group.list_commands(None)
                  if any("--since" in param.opts
                         for param in group.get_command(None, name).params))


def test_the_since_queries_are_the_ones_expected():
    assert {"offenders", "users", "partitions", "actions", "pending-notices",
            "health"} <= set(_queries_taking_since())


@pytest.mark.parametrize("command", _queries_taking_since())
def test_every_query_refuses_a_since_it_cannot_read_before_opening_a_store(command, capsys):
    assert query.main([command, "--db", "/nonexistent-for-this-test", "--since", "2w"]) == 2
    err = capsys.readouterr().err
    assert "--since takes an age" in err and "'2w'" in err
    assert "no store" not in err


@pytest.mark.parametrize("command", _queries_taking_since())
def test_every_query_refuses_a_since_too_long_to_count_back_before_opening_a_store(command,
                                                                                    capsys):
    assert query.main([command, "--db", "/nonexistent-for-this-test",
                       "--since", "99999999999999999999d"]) == 2
    err = capsys.readouterr().err
    assert "--since: invalid duration '99999999999999999999d': longer than 36500d" in err
    assert "no store" not in err and "Traceback" not in err


def test_confirmed_is_never_asked_of_a_table_without_that_column(store):
    args = _Args(confirmed=True)
    with query.narrow(store, args, "job_observations", "o.") as (_, where, _):
        assert "qualified" in where
    for table in ("job_actions", "sweep_health"):
        with query.narrow(store, args, table, "a.") as (_, where, _):
            assert "qualified" not in where, table


@pytest.fixture(autouse=True)
def _utc_display():
    query.set_display_zone(query.records.resolve_zone("UTC"))
    yield
    query.set_display_zone(None)


def test_a_run_id_is_never_reformatted_because_it_is_an_identifier(store, capsys):
    query.set_display_zone(query.records.resolve_zone("Asia/Tokyo"))
    known = _runs(store)
    query.cmd_hist(store, _Args(runs=[]))
    printed = capsys.readouterr().out
    assert known[0] in printed, "the stored run_id must still be printed verbatim"
    assert "JST" in printed, "and the local reading beside it"


def test_the_when_column_is_the_run_id_in_the_display_zone(store, capsys):
    query.set_display_zone(query.records.resolve_zone("UTC"))
    query.cmd_hist(store, _Args(runs=[]))
    utc = capsys.readouterr().out
    query.set_display_zone(query.records.resolve_zone("Asia/Tokyo"))
    query.cmd_hist(store, _Args(runs=[]))
    tokyo = capsys.readouterr().out
    assert "when" in utc and "UTC" in utc
    assert "JST" in tokyo
    assert utc != tokyo


def test_csv_carries_the_stored_value_and_no_display_column(store, capsys):
    query.set_display_zone(query.records.resolve_zone("Asia/Tokyo"))
    known = _runs(store)
    query.cmd_hist(store, _Args(runs=[], csv=True))
    printed = capsys.readouterr().out
    assert known[0] in printed
    assert "JST" not in printed
    assert "when" not in printed.splitlines()[0]


def test_a_run_can_be_selected_by_the_spelling_it_was_shown_as(store):
    query.set_display_zone(query.records.resolve_zone("Asia/Tokyo"))
    known = _runs(store)
    shown = query.records.in_zone(known[0], query.records.resolve_zone("Asia/Tokyo"))
    assert shown != known[0]
    chosen, complaints = query.pick_runs(known, [shown])
    assert chosen == [known[0]] and not complaints
    assert query.pick_runs(known, [known[0]])[0] == [known[0]]


def test_a_cell_that_is_not_an_instant_survives_the_display_pass(store, capsys):
    query.set_display_zone(query.records.resolve_zone("Asia/Tokyo"))
    query.cmd_latest(store, _Args())
    printed = capsys.readouterr().out
    assert "alice" in printed and "gpu" in printed


def test_a_store_that_never_answers_is_bounded_and_says_so(tmp_path):
    from sgpu.sweep import query

    fifo = tmp_path / "idle.sqlite3"
    os.mkfifo(str(fifo))
    args = query.QueryArgs(command="users", db=str(fifo))
    start = time.monotonic()
    os.environ["SGPU_QUERY_TIMEOUT"] = "2"
    try:
        code = query.run_question(args)
    finally:
        os.environ.pop("SGPU_QUERY_TIMEOUT", None)
    spent = time.monotonic() - start
    assert code == 1
    assert spent < 20, "the bound did not hold: %.1fs" % spent


def test_the_bound_is_generous_because_there_is_no_second_source(tmp_path):
    from sgpu.sweep import query
    assert query.QUERY_TIMEOUT >= 30


def test_a_real_question_still_answers_through_the_child(empty_store, tmp_path):

    db = str(tmp_path / "idle.sqlite3")
    done = subprocess.run(
        [sys.executable, "-c",
         "from sgpu.sweep import query;"
         "raise SystemExit(query.run_question(query.QueryArgs(command='users', db=%r)))" % db],
        capture_output=True, text=True, timeout=180, env=child_env.environment())
    assert done.returncode == 0, (done.stdout, done.stderr[-2000:])
    assert done.stdout.strip(), (done.stdout, done.stderr[-800:])


QUERY_PATH = ("query", "query_worker", "settings", "records", "vocabulary")

BANNED = ("requests", "urllib.request", "http.client", "sgpu.scope.prometheus")


def test_no_module_on_the_query_path_imports_the_network():
    import pathlib

    root = pathlib.Path(query.__file__).parent
    for stem in QUERY_PATH:
        path = root / (stem + ".py")
        assert path.exists(), "%s is not on the query path any more; fix QUERY_PATH" % stem
        names = imported_modules(path, "sgpu.sweep")
        for banned in BANNED:
            assert not any(str(n) == banned or str(n).startswith(banned + ".")
                           for n in names), "%s.py imports %s" % (stem, banned)


def test_reaching_the_query_through_the_cli_loads_no_client():
    done = subprocess.run(
        [sys.executable, "-c",
         "import sys; from sgpu.sweep import cli;"
         "bad = sorted(m for m in sys.modules"
         " if 'prometheus' in m or m in ('requests', 'urllib.request', 'http.client'));"
         "print(bad)"],
        capture_output=True, text=True, timeout=180, env=child_env.environment())
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "[]", "importing sweep.cli pulled in %s" % done.stdout


def test_a_real_query_completes_with_the_network_taken_away(empty_store, tmp_path):
    guard = tmp_path / "sitecustomize.py"
    guard.write_text(
        "import socket\n"
        "def _no(*a, **k):\n"
        "    raise RuntimeError('the query opened a socket')\n"
        "socket.socket = _no\n"
        "socket.create_connection = _no\n")
    env = child_env.environment()
    env["PYTHONPATH"] = str(tmp_path) + (os.pathsep + env["PYTHONPATH"]
                                         if env.get("PYTHONPATH") else "")
    db = str(tmp_path / "idle.sqlite3")
    done = subprocess.run(
        [sys.executable, "-c",
         "from sgpu.sweep import query;"
         "raise SystemExit(query.run_question(query.QueryArgs(command='users', db=%r)))" % db],
        capture_output=True, text=True, timeout=180, env=env)
    assert "opened a socket" not in (done.stdout + done.stderr), done.stderr[-2000:]
    assert done.returncode == 0, (done.stdout, done.stderr[-2000:])
    assert done.stdout.strip(), "no answer came back with the network removed"


def test_the_writable_store_is_read_first():
    from sgpu.sweep import settings

    lay = settings.Layout("/base", "/lustre/idle.sqlite3", ("/nfs/idle.sqlite3",))
    assert lay.reads == ("/lustre/idle.sqlite3", "/nfs/idle.sqlite3")


def test_naming_one_store_reads_only_that_one():
    args = query.QueryArgs(command="users", db="/only/this.sqlite3")
    assert query._locations(args) == ("/only/this.sqlite3",)


def test_replicas_come_from_the_config_or_the_environment(monkeypatch):
    from sgpu.sweep import settings

    table = {"paths": {"db": "/lustre/idle.sqlite3",
                       "db_replicas": ["/a/idle.sqlite3", "/b/idle.sqlite3"]}}
    monkeypatch.delenv("SGPU_SWEEP_DB_REPLICAS", raising=False)
    assert settings.store_replicas(table) == ("/a/idle.sqlite3", "/b/idle.sqlite3")
    assert settings.store_replicas({"paths": {"db_replicas": "/one.sqlite3"}}) \
        == ("/one.sqlite3",)
    monkeypatch.setenv("SGPU_SWEEP_DB_REPLICAS", "/x.sqlite3:/y.sqlite3")
    assert settings.store_replicas(table) == ("/x.sqlite3", "/y.sqlite3")


def test_a_query_falls_through_a_stalled_store_to_the_copy(empty_store, tmp_path):
    stalled = tmp_path / "stalled" / "idle.sqlite3"
    stalled.parent.mkdir()
    os.mkfifo(str(stalled))
    good = str(tmp_path / "idle.sqlite3")

    env = child_env.environment()
    env["SGPU_SWEEP_DB"] = str(stalled)
    env["SGPU_SWEEP_DB_REPLICAS"] = good
    start = time.time()
    done = subprocess.run(
        [sys.executable, "-c",
         "from sgpu.sweep import query;"
         "bounds = iter([3.0]);"
         "query._timeout = lambda: next(bounds, 60.0);"
         "raise SystemExit(query.run_question(query.QueryArgs(command='users')))"],
        capture_output=True, text=True, timeout=120, env=env)
    spent = time.time() - start

    assert done.returncode == 0, (done.stdout, done.stderr[-1500:])
    assert "served from %s" % good in done.stderr, done.stderr[-1500:]
    assert spent < 40, "the fall-through took %.1fs" % spent


def test_a_store_that_is_simply_absent_also_falls_through(empty_store, tmp_path):
    env = child_env.environment()
    env["SGPU_SWEEP_DB"] = str(tmp_path / "not-here.sqlite3")
    env["SGPU_SWEEP_DB_REPLICAS"] = str(tmp_path / "idle.sqlite3")
    done = subprocess.run(
        [sys.executable, "-c",
         "from sgpu.sweep import query;"
         "raise SystemExit(query.run_question(query.QueryArgs(command='users')))"],
        capture_output=True, text=True, timeout=120, env=env)
    assert done.returncode == 0, (done.stdout, done.stderr[-1500:])
    assert "served from" in done.stderr


@pytest.fixture
def tracked_clients(monkeypatch):
    """Every query worker client started, each counting its close() calls."""
    from sgpu import _bounded

    made = []

    class Tracked(_bounded.Client):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.closes = 0
            made.append(self)

        def close(self):
            self.closes += 1
            super().close()

    monkeypatch.setattr(_bounded, "Client", Tracked)
    yield made
    for client in made:
        if client._proc is not None:
            client.abandon("left running by the test")


def _reaped(client):
    return client._proc is None and client.closes == 1


def test_a_missing_primary_and_the_replica_that_answered_are_both_closed(
        empty_store, tmp_path, monkeypatch, capsys, tracked_clients):
    missing = str(tmp_path / "gone" / "idle.sqlite3")
    good = str(tmp_path / "idle.sqlite3")
    monkeypatch.setattr(query, "_locations", lambda args: (missing, good))

    assert query.run_question(query.QueryArgs(command="users")) == 0
    assert "served from %s" % good in capsys.readouterr().err
    assert len(tracked_clients) == 2
    primary, replica = tracked_clients
    assert not primary.dead, "the primary refused the question; its worker is still alive"
    assert _reaped(primary), "the worker of the location that refused was left running"
    assert _reaped(replica), "the worker of the location that answered was left running"


def test_a_worker_is_closed_when_writing_its_answer_fails(
        empty_store, tmp_path, monkeypatch, tracked_clients):
    class Broken:
        def write(self, text):
            raise BrokenPipeError("reader went away")

    monkeypatch.setattr(query, "_locations", lambda args: (str(tmp_path / "idle.sqlite3"),))
    monkeypatch.setattr(query.sys, "stdout", Broken())
    with pytest.raises(BrokenPipeError):
        query.run_question(query.QueryArgs(command="users"))
    client, = tracked_clients
    assert _reaped(client), "the worker was left running after the output failed"


def test_when_nothing_answers_every_location_is_named(tmp_path):
    env = child_env.environment()
    env["SGPU_SWEEP_DB"] = str(tmp_path / "a.sqlite3")
    env["SGPU_SWEEP_DB_REPLICAS"] = str(tmp_path / "b.sqlite3")
    done = subprocess.run(
        [sys.executable, "-c",
         "from sgpu.sweep import query;"
         "raise SystemExit(query.run_question(query.QueryArgs(command='users')))"],
        capture_output=True, text=True, timeout=120, env=env)
    assert done.returncode == 1
    assert "no store answered" in done.stderr
    assert "a.sqlite3" in done.stderr and "b.sqlite3" in done.stderr


def _legacy_store(tmp_path, name="old.sqlite3"):
    """Current schema minus the GPU columns, so reads must tolerate their absence."""
    import sqlite3

    dropped = {"gpu_label", "gpu_verdict", "gpu_qualified"}
    kept, seen = [], set()
    for line in load_sqlite.schema_sql().splitlines():
        name_of = line.strip().split(" ")[0].strip(",")
        if name_of in dropped:
            seen.add(name_of)
            continue
        kept.append(line)
    assert seen == dropped, "schema.sql no longer declares %s as this helper matches" % (
        dropped - seen)
    old = "\n".join(kept)
    path = str(tmp_path / name)
    raw = sqlite3.connect(path)
    raw.executescript(old)
    raw.execute("INSERT INTO job_observations"
                " (run_id, partition, jobid, label, verdict, qualified, observed_at)"
                " VALUES ('R1','gpu','100','wasteful','wasteful',1,'R1')")
    raw.commit()
    raw.close()
    return path


def test_a_store_with_no_gpu_columns_still_answers_every_read(tmp_path):
    """query.connect is read-only and never migrates, so the columns may be absent."""
    db = query.connect(_legacy_store(tmp_path))
    try:
        seen = query.observed(db, [])
        assert [r["jobid"] for r in seen] == ["100"]
        assert seen[0]["qualified"] is True
        assert seen[0]["gpu_qualified"] is False
        assert [r["jobid"] for r in query.wasteful(db)] == ["100"]
        assert query.wasteful(db, column="gpu_qualified") == [], (
            "no such verdict was ever recorded, which is an empty answer not an error")
    finally:
        db.close()


def test_the_gpu_verdict_survives_a_write_and_a_read(tmp_path):
    path = str(tmp_path / "s.sqlite3")
    record = _observation("R1", "100", qualified=False)
    record.update(label="inefficient", verdict="inefficient", gpu_label="wasteful",
                  gpu_verdict="wasteful", gpu_qualified=True)
    db = load_sqlite.connect(path)
    artifact = tmp_path / "idle.jsonl"
    artifact.write_text(json.dumps(record) + "\n")
    load_sqlite.load_file(db, str(artifact))
    db.close()

    db = query.connect(path)
    try:
        assert [r["jobid"] for r in query.wasteful(db)] == []
        assert [r["jobid"] for r in query.wasteful(db, column="gpu_qualified")] == ["100"]
    finally:
        db.close()


def _reused(tmp_path, owner="bob"):
    """Job id 4242 was alice's in February (canceled and told) and is the owner's in November."""
    path = str(tmp_path / "reused.sqlite3")
    db = load_sqlite.connect(path)
    for run, user, start in (("2026-02-01T00:00:00Z", "alice", 1_769_900_000),
                             ("2026-11-07T00:00:00Z", owner, 1_794_000_000)):
        record = _observation(run, "4242", user=user)
        record["start_s"] = start
        artifact = tmp_path / ("idle_%s.jsonl" % run[:7])
        artifact.write_text(json.dumps(record) + "\n")
        load_sqlite.load_file(db, str(artifact))
    with db:
        _act(db, "4242", "kill", "done", "alice", 1_769_900_000, "2026-02-01T00:01:00Z")
        _act(db, "4242", "email", "done", "alice", 1_769_900_000, "2026-02-01T00:05:00Z",
             source="killed")
        _act(db, "4242", "kill", "planned", owner, 1_794_000_000, "2026-11-07T00:01:00Z")
    db.close()
    return path


def test_a_warning_for_one_owners_job_on_a_reused_id_reaches_them(tmp_path):
    db = query.connect(_reused(tmp_path, owner="alice"))
    try:
        found = query.wasteful(db, ["2026-11-07T00:00:00Z"], source="wasteful")
        assert [(r["user"], r["start_s"]) for r in found] == [("alice", 1_794_000_000)]
        both = query.wasteful(db, ["2026-02-01T00:00:00Z", "2026-11-07T00:00:00Z"],
                              unsent=False)
        assert sorted(r["start_s"] for r in both) == [1_769_900_000, 1_794_000_000]
    finally:
        db.close()


def test_a_warning_for_a_reused_job_id_reaches_its_new_owner(tmp_path):
    db = query.connect(_reused(tmp_path))
    try:
        found = query.wasteful(db, ["2026-11-07T00:00:00Z"], source="wasteful")
        assert [(r["jobid"], r["user"]) for r in found] == [("4242", "bob")]
        both = query.wasteful(db, ["2026-02-01T00:00:00Z", "2026-11-07T00:00:00Z"],
                              unsent=False)
        assert sorted(r["user"] for r in both) == ["alice", "bob"], "two jobs, not one"
        assert query.wasteful(db, ["2026-02-01T00:00:00Z"], source="wasteful") == []
    finally:
        db.close()


def test_the_report_shows_each_owner_of_a_reused_job_id_their_own_actions(tmp_path, capsys):
    db = query.connect(_reused(tmp_path))
    try:
        query.cmd_latest(db, _Args(csv=True, actions=True))
        assert [(r["user"], r["killed"], r["emailed"]) for r in _csv_rows(capsys)] == \
            [("bob", "planned", "-")]
        query.cmd_hist(db, _Args(csv=True, actions=True, runs=["2026-02-01T00:00:00Z"]))
        body = capsys.readouterr().out
        assert "alice,gpu,yes,done,done" in body
    finally:
        db.close()


def _old_store(tmp_path, keep_outcome=True, key="jobid, action"):
    """A store from before job_actions had its present key, opened read-only."""
    sql = load_sqlite.schema_sql().replace("    jobid_raw  TEXT NOT NULL DEFAULT '',\n", "")
    if "start_s" not in key:
        sql = sql.replace("    start_s    INTEGER NOT NULL DEFAULT 0,\n", "")
    sql = sql.replace("PRIMARY KEY (jobid, start_s, action, source)", "PRIMARY KEY (%s)" % key)
    if not keep_outcome:
        sql = sql.replace("    source     TEXT NOT NULL DEFAULT '',\n", "")
        sql = sql.replace("    outcome    TEXT NOT NULL DEFAULT '',\n", "")
    path = str(tmp_path / "old.sqlite3")
    import sqlite3
    db = sqlite3.connect(path)
    db.executescript(sql)
    for jobid, user in (("1", "alice"), ("2", "bob")):
        db.execute("INSERT INTO job_observations (run_id, partition, jobid, user, label,"
                   " qualified, observed_at) VALUES ('R1', 'gpu', ?, ?, 'wasteful', 1,"
                   " '2026-08-13T00:00:00Z')", (jobid, user))
        db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                   " partition, user) VALUES (?, 'kill', 'planned', '2026-08-13T00:00:00Z',"
                   " 'R1', 'gpu', ?)", (jobid, user))
    for jobid, user in (("1", "alice"), ("2", "carol")):
        db.execute("INSERT INTO job_actions (jobid, action, status, decided_at, run_id,"
                   " partition, user) VALUES (?, 'email', 'done', '2026-08-13T01:00:00Z',"
                   " 'R1', 'gpu', ?)", (jobid, user))
    db.commit()
    db.close()
    return query.connect(path)


@pytest.mark.parametrize("keep_outcome,key", [(True, "jobid, action"),
                                              (False, "jobid, action"),
                                              (True, "jobid, start_s, action")])
def test_a_store_from_before_its_present_key_still_answers(tmp_path, capsys, keep_outcome,
                                                           key):
    db = _old_store(tmp_path, keep_outcome, key)
    try:
        rows, headers = query.pending_notices(db, "2026-08-01")
        assert [(r[headers.index("jobid")], r[headers.index("start_s")]) for r in rows] == \
            [("2", 0)], "carol's notice does not cover bob's job"
        assert query.notified(db, [("1", "alice", 0), ("2", "bob", 0)]) == {("1", "alice", 0)}
        assert [r["jobid"] for r in query.wasteful(db, ["R1"], source="wasteful")] == ["2"]
        query.cmd_latest(db, _Args(csv=True, actions=True))
        assert {(r["jobid"], r["emailed"]) for r in _csv_rows(capsys)} == \
            {("1", "done"), ("2", "-")}
    finally:
        db.close()


@pytest.fixture
def windowed(tmp_path):
    path = str(tmp_path / "windowed.sqlite3")
    db = load_sqlite.connect(path)
    observations = [
        _observation("2026-11-12T23:59:59Z", "inside", "gpu", user="alice"),
        _observation("2026-11-13T00:00:00Z", "outside", "rtx", user="bob"),
    ]
    for index, record in enumerate(observations):
        artifact = tmp_path / ("idle_window_%s.jsonl" % index)
        artifact.write_text(json.dumps(record) + "\n")
        load_sqlite.load_file(db, str(artifact))
    actions = [
        {"jobid": "inside", "action": "kill", "status": "planned",
         "decided_at": "2026-11-12T23:59:59Z", "user": "alice", "partition": "gpu",
         "run_id": "2026-11-12T23:59:59Z", "target": "inside"},
        {"jobid": "outside", "action": "kill", "status": "planned",
         "decided_at": "2026-11-13T00:00:00Z", "user": "bob", "partition": "rtx",
         "run_id": "2026-11-13T00:00:00Z", "target": "outside"},
    ]
    artifact = tmp_path / "kills_window.jsonl"
    artifact.write_text("".join(json.dumps(record) + "\n" for record in actions))
    load_actions.load_file(db, str(artifact))
    db.close()
    handle = query.connect(path)
    yield handle
    handle.close()


@pytest.mark.parametrize(("text", "expected"), [
    ("2026-11-12", "2026-11-13T00:00:00Z"),
    ("2026-12-31", "2027-01-01T00:00:00Z"),
    ("2026-11-12T09:00", "2026-11-12T09:00:00Z"),
    ("", ""),
])
def test_an_end_date_ends_with_its_day_and_an_end_instant_is_written_out_whole(text, expected):
    assert query.until_instant(text) == expected


def test_an_end_date_that_does_not_exist_is_refused():
    with pytest.raises(settings.ConfigError, match="-E/--endtime"):
        query.until_instant("2026-13-40")


@pytest.mark.parametrize("until", ["2026-11-12T00:00:00Z", "2026-11-11T23:59:59Z"])
def test_a_window_that_ends_at_or_before_its_start_is_refused(until):
    with pytest.raises(settings.ConfigError, match="window holds nothing"):
        query.window(_Args(since="2026-11-12T00:00:00Z", until=until))


def test_a_start_alone_leaves_the_window_open_until_now():
    assert query.window(_Args(since="2026-11-12"))[1] == ""


def test_users_with_one_day_as_start_and_end_counts_that_day_alone(windowed, capsys):
    query.cmd_users(windowed, _Args(csv=True, since="2026-11-12", until="2026-11-12"))
    rows = _csv_rows(capsys)
    assert [(row["user"], row["confirmed_obs"]) for row in rows] == [("alice", "1")]


def test_users_with_a_start_alone_counts_everything_after_it(windowed, capsys):
    query.cmd_users(windowed, _Args(csv=True, since="2026-11-12"))
    assert {row["user"] for row in _csv_rows(capsys)} == {"alice", "bob"}


@pytest.mark.parametrize("question,column,expected", [
    ("offenders", "jobid", {"inside"}),
    ("partitions", "partition", {"gpu"}),
    ("actions", "jobid", {"inside"}),
])
def test_an_end_date_leaves_out_the_next_day(windowed, capsys, question, column, expected):
    query.COMMANDS[question](windowed, _Args(csv=True, min_strikes=1, until="2026-11-12"))
    assert {row[column] for row in _csv_rows(capsys)} == expected


def test_actions_with_an_end_alone_is_not_held_to_the_newest_run(decided, capsys):
    query.cmd_actions(decided, _Args(csv=True, until="2026-08-03"))
    assert {row["jobid"] for row in _csv_rows(capsys)} == {"9", "10"}


def test_health_bounds_swept_at_from_the_start_to_before_the_end():
    since, until = query.window(_Args(since="2026-11-12", until="2026-11-12"))
    values = []
    where = query.bounded("", values, "h.swept_at", since, until)
    assert where == " AND h.swept_at >= ? AND h.swept_at < ?"
    assert values == ["2026-11-12", "2026-11-13T00:00:00Z"]


def test_offenders_jobids_prints_each_id_alone(windowed):
    lines = _ask(windowed, ["offenders", "--min-strikes", "1", "--jobids"]).splitlines()
    assert sorted(lines) == ["inside", "outside"]


def test_latest_jobids_keeps_to_the_run_selection(windowed):
    assert _ask(windowed, ["latest", "--run", "2026-11-12T23:59:59Z",
                           "--jobids"]).splitlines() == ["inside"]


def test_hist_jobids_prints_the_jobs_of_the_named_run(windowed):
    assert _ask(windowed, ["hist", "2026-11-12T23:59:59Z", "--jobids"]).splitlines() == ["inside"]


@pytest.mark.parametrize("question", ["users", "partitions"])
def test_a_totals_question_with_jobids_prints_the_jobs_it_counts(windowed, question):
    lines = _ask(windowed, [question, "--jobids"]).splitlines()
    assert sorted(lines) == ["inside", "outside"]


def test_actions_jobids_keeps_to_the_window(windowed):
    assert _ask(windowed, ["actions", "-E", "2026-11-12", "--jobids"]).splitlines() == ["inside"]


@pytest.fixture
def many_jobs(tmp_path):
    path = str(tmp_path / "many_jobs.sqlite3")
    db = load_sqlite.connect(path)
    artifact = tmp_path / "idle_many.jsonl"
    artifact.write_text("".join(
        json.dumps(_observation("2026-11-12T23:59:59Z", "job-%03d" % index)) + "\n"
        for index in range(120)))
    load_sqlite.load_file(db, str(artifact))
    db.close()
    handle = query.connect(path)
    yield handle
    handle.close()


def test_jobids_has_no_row_limit_unless_one_is_typed(many_jobs):
    lines = _ask(many_jobs, ["latest", "--jobids"]).splitlines()
    assert sorted(lines) == ["job-%03d" % index for index in range(120)]
    assert len(set(_ask(many_jobs, ["latest", "--jobids", "--limit", "3"]).splitlines())) == 3


def _status(db, argv):
    return query.main(["--db", _path(db)] + argv)


def test_an_empty_jobids_answer_prints_nothing_and_succeeds(windowed, capsys):
    assert _status(windowed, ["users", "--partition", "absent", "--jobids"]) == 0
    assert capsys.readouterr().out == ""


def test_hist_jobids_without_a_run_is_refused(windowed, capsys):
    assert _status(windowed, ["hist", "--jobids"]) == 2
    assert "hist --jobids needs a run" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [
    ["latest", "--jobids", "--csv"],
    ["--csv", "latest", "--jobids"],
    ["latest", "--jobids", "--min"],
    ["latest", "--jobids", "--metric"],
    ["latest", "--jobids", "--actions"],
    ["latest", "--jobids", "--full"],
    ["actions", "--jobids", "--by-user"],
])
def test_jobids_refuses_the_flags_that_shape_a_table(windowed, argv):
    assert _status(windowed, argv) == 2


def test_min_and_csv_together_still_answer_without_jobids(windowed):
    assert _status(windowed, ["latest", "--min", "--csv"]) == 0


@pytest.mark.parametrize("start", ["-S", "--starttime", "--since"])
def test_every_spelling_of_the_start_bounds_the_window_the_same(windowed, start):
    argv = ["users", start, "2026-11-12", "--endtime", "2026-11-12", "--jobids"]
    assert _ask(windowed, argv).splitlines() == ["inside"]


def test_a_date_given_as_a_name_suggests_a_window(windowed, capsys):
    _ask(windowed, ["users", "2026-11-12"])
    assert "`-S 2026-11-12 -E 2026-11-12`" in capsys.readouterr().err


def _stored_gate(tmp_path, health=None, round_record=None):
    """A store with the health snapshot of R1 in gpu and the round record of R1, when given."""
    db = load_sqlite.connect(str(tmp_path / "idle.sqlite3"))
    if health is not None:
        path = tmp_path / "idle_gpu.health.json"
        path.write_text(json.dumps(health))
        load_actions.load_health(db, str(path))
    if round_record is not None:
        path = tmp_path / "idle.round.json"
        path.write_text(json.dumps(round_record))
        load_actions.load_round(db, str(path))
    return db


def _round(**kw):
    record = {"schema": 1, "run_id": "R1", "decided_at": "2026-11-17T00:00:00Z",
              "healthy": True, "reasons": [], "unchecked": [], "partitions": {"gpu": "healthy"},
              "partitions_judged": 1, "partitions_refused": 0, "classified_jobs": 10,
              "confirmed_jobs": 1, "history_median": None, "history_runs": 0,
              "judged_labels": ["wasteful"], "checks": []}
    record.update(kw)
    return record


def test_gate_refusal_names_a_run_that_has_no_snapshot(tmp_path):
    db = _stored_gate(tmp_path, round_record=_round())
    assert query.gate_refusal(db, "R1", "gpu") == "run R1 of gpu was never judged by the health gate"
    assert query.gate_refusal(db, "R2", "gpu") == "run R2 of gpu was never judged by the health gate"
    db.close()


def test_gate_refusal_names_a_snapshot_the_gate_never_judged(tmp_path):
    db = _stored_gate(tmp_path, health=judged_health(healthy=None), round_record=_round())
    assert query.gate_refusal(db, "R1", "gpu") == "run R1 of gpu was never judged by the health gate"
    db.close()


def test_gate_refusal_gives_the_reasons_of_a_refused_partition(tmp_path):
    health = judged_health(healthy=False, reasons=["first", "second"])
    db = _stored_gate(tmp_path, health=health, round_record=_round())
    assert query.gate_refusal(db, "R1", "gpu") == "health gate refused run R1 of gpu: first; second"
    db.close()


def test_gate_refusal_names_a_run_with_no_round_decision(tmp_path):
    db = _stored_gate(tmp_path, health=judged_health())
    assert query.gate_refusal(db, "R1", "gpu") == "run R1 has no round decision"
    db.close()


def test_gate_refusal_gives_the_reasons_of_a_refused_round(tmp_path):
    db = _stored_gate(tmp_path, health=judged_health(),
                      round_record=_round(healthy=False, reasons=["a", "b"]))
    assert query.gate_refusal(db, "R1", "gpu") == "round gate refused run R1: a; b"
    db.close()


def test_gate_refusal_is_none_when_the_partition_and_the_round_are_healthy(tmp_path):
    db = _stored_gate(tmp_path, health=judged_health(), round_record=_round())
    assert query.gate_refusal(db, "R1", "gpu") is None
    db.close()


def test_a_store_without_the_round_table_has_no_round_decision(tmp_path):
    db = _stored_gate(tmp_path, health=judged_health())
    db.execute("DROP TABLE round_health")
    assert query.round_row(db, "R1") is None
    assert query.gate_refusal(db, "R1", "gpu") == "run R1 has no round decision"
    db.close()


def test_round_row_takes_healthy_from_the_row(tmp_path):
    db = _stored_gate(tmp_path, round_record=_round())
    with db:
        db.execute("UPDATE round_health SET healthy = 0")
    assert query.round_row(db, "R1")["healthy"] is False
    db.close()


R1 = "2026-11-10T00:00:00Z"
R2 = "2026-11-11T00:00:00Z"
REFUSED_CHECK = {"check": "slurm", "scope": "partition", "outcome": "refused", "message": "down"}
PASSED_CHECK = {"check": "slurm", "scope": "partition", "outcome": "pass", "message": ""}


def _judged(tmp_path, rounds, tables=True):
    """A store of runs: each run_id maps to its partitions' healthy flags and its round record."""
    path = str(tmp_path / "judged.sqlite3")
    db = load_sqlite.connect(path)
    for number, (run_id, (partitions, decision)) in enumerate(rounds.items()):
        artifact = tmp_path / ("idle_%d.jsonl" % number)
        artifact.write_text("".join(
            json.dumps(_observation(run_id, "job-" + name, name)) + "\n" for name in partitions))
        load_sqlite.load_file(db, str(artifact))
        for name, flag in partitions.items():
            health = tmp_path / ("%d-%s.health.json" % (number, name))
            health.write_text(json.dumps(judged_health(
                partition=name, run_id=run_id, healthy=flag, reasons=[] if flag else ["slurm down"],
                checks=[PASSED_CHECK if flag else REFUSED_CHECK])))
            load_actions.load_health(db, str(health))
        if decision is not None:
            record = tmp_path / ("%d.round.json" % number)
            record.write_text(json.dumps(decision))
            load_actions.load_round(db, str(record))
    if not tables:
        db.execute("DROP TABLE round_health")
        db.execute("DROP TABLE health_checks")
        db.commit()
    db.close()
    handle = query.connect(path)
    return handle


def _sections(db, argv):
    """The run table and the job table that a csv `hist RUN` prints one after the other."""
    lines = _ask(db, argv).splitlines()
    split = next(index for index, line in enumerate(lines)
                 if line.startswith(("run_id,jobid", "partition,jobid")))
    return (list(csv.DictReader(lines[:split])), list(csv.DictReader(lines[split:])))


def _health_of(rows):
    return {row["partition"]: row["health"] for row in rows}


def test_a_refused_partition_marks_its_jobs_and_a_healthy_round_marks_the_others(tmp_path):
    db = _judged(tmp_path, {R1: ({"gpu": True, "rtx": False}, round_record(R1))})
    runs, jobs = _sections(db, ["hist", R1, "--min", "--csv"])
    assert list(jobs[0]) == ["run_id", "jobid", "user", "partition", "verdict", "confirmed",
                             "health"]
    assert _health_of(jobs) == {"gpu": "yes", "rtx": "NO"}
    assert [row["health"] for row in runs] == ["yes"]
    db.close()


def test_a_refused_round_marks_every_job_of_the_run_and_the_run(tmp_path):
    db = _judged(tmp_path, {R1: ({"gpu": True, "rtx": True},
                                 round_record(R1, healthy=False, reasons=["x"]))})
    runs, jobs = _sections(db, ["hist", R1, "--csv"])
    assert _health_of(jobs) == {"gpu": "NO", "rtx": "NO"}
    assert list(jobs[0])[-1] == "health" and [row["health"] for row in runs] == ["NO"]
    db.close()


def test_a_run_without_a_round_row_is_unknown_unless_a_partition_was_refused(tmp_path):
    db = _judged(tmp_path, {R1: ({"gpu": True, "rtx": False}, None)})
    runs, jobs = _sections(db, ["hist", R1, "--min", "--csv"])
    assert _health_of(jobs) == {"gpu": "?", "rtx": "NO"}
    assert [row["health"] for row in runs] == ["?"]
    db.close()


def test_the_full_listing_of_a_run_ends_in_the_health_column(tmp_path):
    db = _judged(tmp_path, {R1: ({"gpu": True}, round_record(R1))})
    lines = _ask(db, ["hist", R1, "--full", "--csv"]).splitlines()
    header = next(line for line in lines if line.startswith("partition,jobid"))
    assert header.endswith(",health") and lines[-1].endswith(",yes")
    db.close()


def test_a_store_from_before_the_round_tables_answers_hist_with_a_question_mark(tmp_path):
    db = _judged(tmp_path, {R1: ({"gpu": True}, round_record(R1))}, tables=False)
    runs, jobs = _sections(db, ["hist", R1, "--min", "--csv"])
    assert [row["health"] for row in runs] == ["?"] and _health_of(jobs) == {"gpu": "?"}
    for flag in ("--round", "--checks"):
        assert _ask(db, ["health", flag, "--csv"]).splitlines()[1:] == []
    db.close()


def _two_rounds(tmp_path):
    return _judged(tmp_path, {
        R1: ({"gpu": True, "rtx": False}, round_record(R1, healthy=False, reasons=["a", "b"],
                                                      partitions_refused=1, partitions_judged=2,
                                                      classified_jobs=20, confirmed_jobs=3,
                                                      decided_at=R1)),
        R2: ({"gpu": True}, round_record(R2, unchecked=["lustre"], decided_at=R2))})


def test_health_round_lists_each_run_newest_first_with_its_figures(tmp_path):
    db = _two_rounds(tmp_path)
    rows = list(csv.DictReader(io.StringIO(_ask(db, ["health", "--round", "--csv"]))))
    assert list(rows[0]) == ["run_id", "decided_at", "healthy", "judged", "refused", "classified",
                             "confirmed", "unchecked", "reasons"]
    assert [row["run_id"] for row in rows] == [R2, R1]
    assert [row["healthy"] for row in rows] == ["yes", "NO"]
    assert (rows[1]["judged"], rows[1]["refused"], rows[1]["classified"], rows[1]["confirmed"],
            rows[1]["reasons"]) == ("2", "1", "20", "3", "a\nb")
    assert rows[0]["unchecked"] == "lustre"
    db.close()


def test_health_round_unhealthy_keeps_only_the_refused_rounds(tmp_path):
    db = _two_rounds(tmp_path)
    rows = list(csv.DictReader(io.StringIO(_ask(db, ["health", "--round", "--unhealthy",
                                                     "--csv"]))))
    assert [row["run_id"] for row in rows] == [R1]
    db.close()


def test_health_round_honors_run_since_and_limit(tmp_path):
    db = _two_rounds(tmp_path)

    def listed(*argv):
        return [row["run_id"] for row in csv.DictReader(
            io.StringIO(_ask(db, ["health", "--round", "--csv", *argv])))]

    assert listed("--run", R1) == [R1]
    assert listed("--since", "2026-11-11") == [R2]
    assert listed("--limit", "1") == [R2]
    db.close()


def test_health_checks_lists_each_stored_check(tmp_path):
    db = _two_rounds(tmp_path)
    rows = list(csv.DictReader(io.StringIO(_ask(db, ["health", "--checks", "--csv"]))))
    assert list(rows[0]) == ["run_id", "partition", "check", "scope", "outcome", "message"]
    assert [(r["run_id"], r["partition"], r["outcome"]) for r in rows] == [
        (R2, "gpu", "pass"), (R1, "gpu", "pass"), (R1, "rtx", "refused")]
    assert rows[2]["check"] == "slurm" and rows[2]["message"] == "down"
    only = list(csv.DictReader(io.StringIO(_ask(db, ["health", "--checks", "--partition", "rtx",
                                                    "--csv"]))))
    assert [r["partition"] for r in only] == ["rtx"]
    db.close()


def test_health_checks_unhealthy_keeps_only_the_refused_checks(tmp_path):
    db = _two_rounds(tmp_path)
    rows = list(csv.DictReader(io.StringIO(_ask(db, ["health", "--checks", "--unhealthy",
                                                     "--csv"]))))
    assert [(r["run_id"], r["partition"], r["outcome"]) for r in rows] == [(R1, "rtx", "refused")]
    db.close()


@pytest.mark.parametrize("argv, named", [
    (["rtx"], "search terms"),
    (["--partition", "rtx"], "--partition"),
    (["rtx", "--partition", "rtx"], "search terms, --partition"),
])
def test_health_round_takes_no_partition_to_narrow_by(tmp_path, capsys, argv, named):
    db = _two_rounds(tmp_path)
    assert _status(db, ["health", "--round"] + argv) == 2
    assert "--round lists whole rounds, so it takes no %s" % named in capsys.readouterr().err
    db.close()


def test_health_round_with_checks_is_a_usage_error(tmp_path, capsys):
    db = _two_rounds(tmp_path)
    assert _status(db, ["health", "--round", "--checks"]) == 2
    assert "--round: not allowed with --checks" in capsys.readouterr().err
    db.close()
