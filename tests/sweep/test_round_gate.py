import json
import re
import sqlite3

import pytest

from sgpu.sweep import health_gate, round_gate, settings

RUN = "2026-11-17T03:12:06Z"
CLUSTER_NAMES = ["maint_reservation", "slurm_control", "scheduler", "storage", "status_page"]


def _check(name, outcome="pass", message=""):
    return {"check": name, "scope": health_gate.CHECK_SCOPES[name], "outcome": outcome,
            "message": message}


def _snapshot(partition="kempner", classified=10, confirmed=1, run_id=RUN, **kw):
    base = {"partition": partition, "run_id": run_id, "healthy": True,
            "classified_jobs": classified, "qualified_jobs": confirmed,
            "gpu_qualified_jobs": 0, "either_qualified_jobs": confirmed, "checks": []}
    base.update(kw)
    return base


def _bounds(**kw):
    return health_gate.HealthBounds(**kw)


def _decide(snapshots, **kw):
    return round_gate.decide(snapshots, _bounds(), **kw)


SIX = [(17, 8), (64, 2), (3, 0), (73, 20), (27, 4), (1, 0)]


def _six():
    return [_snapshot("p%d" % index, classified, confirmed)
            for index, (classified, confirmed) in enumerate(SIX)]


def test_a_pooled_share_far_above_the_history_refuses_the_round():
    record = _decide(_six(), median=0.028, runs=20)
    assert record["healthy"] is False
    assert record["reasons"] == ["confirmed share 18% over all partitions is 6.6x the median of "
                                 "3% over 20 runs"]
    assert (record["classified_jobs"], record["confirmed_jobs"]) == (185, 34)
    assert (record["history_median"], record["history_runs"]) == (0.028, 20)
    assert "pooled_share" not in record["unchecked"]


def test_the_same_pooled_share_under_a_higher_median_is_healthy():
    record = _decide(_six(), median=0.10, runs=20)
    assert record["healthy"] is True and record["reasons"] == []
    entry = record["checks"][-1]
    assert (entry["check"], entry["outcome"]) == ("pooled_share", "pass")


def test_the_record_has_exactly_the_documented_keys():
    record = _decide([_snapshot("kempner"), _snapshot("kempner_dev", healthy=None)],
                     median=0.1, runs=20)
    assert sorted(record) == sorted([
        "schema", "run_id", "decided_at", "healthy", "reasons", "unchecked", "partitions",
        "partitions_judged", "partitions_refused", "classified_jobs", "confirmed_jobs",
        "history_median", "history_runs", "judged_labels", "checks"])
    assert record["schema"] == round_gate.SCHEMA == 1
    assert record["run_id"] == RUN
    assert record["partitions"] == {"kempner": "healthy", "kempner_dev": "unjudged"}
    assert (record["partitions_judged"], record["partitions_refused"]) == (1, 0)
    assert record["judged_labels"] == ["wasteful"]


def test_an_unhealthy_partition_is_counted_as_refused():
    record = _decide([_snapshot("a", healthy=False), _snapshot("b")], median=0.1, runs=20)
    assert record["partitions"] == {"a": "unhealthy", "b": "healthy"}
    assert (record["partitions_judged"], record["partitions_refused"]) == (2, 1)


def test_a_refused_cluster_check_refuses_the_round_and_names_the_partition():
    snapshot = _snapshot("kempner", checks=[_check("storage", "refused", "the scratch is slow")])
    record = _decide([snapshot], median=0.1, runs=20)
    assert record["healthy"] is False
    assert record["reasons"] == ["the scratch is slow (in kempner)"]
    assert record["checks"][0] == {"check": "storage", "scope": "cluster",
                                   "outcome": "refused", "message": "the scratch is slow",
                                   "partitions": ["kempner"]}


def test_one_message_in_two_partitions_gives_one_reason_naming_both():
    refused = [_check("storage", "refused", "the scratch is slow")]
    record = _decide([_snapshot("kempner", checks=refused),
                      _snapshot("kempner_h100", checks=refused)], median=0.1, runs=20)
    assert record["reasons"] == ["the scratch is slow (in kempner, kempner_h100)"]
    assert [entry["partitions"] for entry in record["checks"]
            if entry["check"] == "storage"] == [["kempner", "kempner_h100"]]


def test_distinct_outcomes_of_one_check_are_separate_entries_in_check_order():
    first = _snapshot("a", checks=[_check("status_page", "note", "degraded"),
                                   _check("storage", "pass")])
    second = _snapshot("b", checks=[_check("status_page", "pass"),
                                    _check("storage", "refused", "slow")])
    record = _decide([first, second], median=0.1, runs=20)
    assert [(entry["check"], entry["outcome"]) for entry in record["checks"]] == [
        ("storage", "pass"), ("storage", "refused"), ("status_page", "note"),
        ("status_page", "pass"), ("pooled_share", "pass")]


def test_partition_scope_checks_do_not_refuse_the_round():
    snapshot = _snapshot("kempner", checks=[
        {"check": "coverage", "scope": "partition", "outcome": "refused", "message": "gaps"}])
    record = _decide([snapshot], median=0.1, runs=20)
    assert record["healthy"] is True
    assert all(entry["check"] != "coverage" for entry in record["checks"])


def test_too_little_history_leaves_the_pooled_share_unchecked():
    record = round_gate.decide(_six(), _bounds(min_history_runs=5), median=0.028, runs=3)
    assert record["healthy"] is True
    assert "pooled_share" in record["unchecked"]
    entry = record["checks"][-1]
    assert (entry["outcome"], entry["message"]) == (
        "unchecked", "no round history yet: 3 run(s) recorded, 5 needed")


def test_no_median_leaves_the_pooled_share_unchecked():
    record = _decide(_six())
    assert record["healthy"] is True and "pooled_share" in record["unchecked"]


def test_a_round_that_classified_nothing_notes_the_pooled_share():
    record = _decide([_snapshot(classified=0, confirmed=0)], median=0.1, runs=20)
    assert record["healthy"] is True
    entry = record["checks"][-1]
    assert (entry["outcome"], entry["message"]) == ("note", "no jobs were classified in this round")
    assert "pooled_share" not in record["unchecked"]


def test_snapshots_without_checks_leave_the_cluster_checks_unchecked():
    record = _decide([_snapshot()], median=0.1, runs=20)
    assert record["unchecked"] == CLUSTER_NAMES
    record = _decide([_snapshot()])
    assert record["unchecked"] == CLUSTER_NAMES + ["pooled_share"]


def test_a_cluster_check_that_ran_is_not_unchecked():
    snapshot = _snapshot(checks=[_check("storage"), _check("scheduler", "unchecked", "no data")])
    record = _decide([snapshot], median=0.1, runs=20)
    assert record["unchecked"] == ["maint_reservation", "slurm_control", "scheduler",
                                   "status_page"]


def test_a_required_cluster_check_that_did_not_run_refuses_the_round():
    bounds = _bounds(required_checks=["storage", "status_page"])
    record = round_gate.decide([_snapshot()], bounds, median=0.1, runs=20)
    assert record["healthy"] is False
    assert record["reasons"] == [
        "storage is in [health] required_checks but did not run in any partition",
        "status_page is in [health] required_checks but did not run in any partition"]


def test_cluster_checks_that_did_not_run_are_not_a_reason_unless_required():
    record = round_gate.decide([_snapshot()], _bounds(required_checks=[]), median=0.1, runs=20)
    assert record["healthy"] is True and record["reasons"] == []
    assert record["unchecked"] == CLUSTER_NAMES


def test_a_required_check_that_ran_in_one_partition_is_not_a_reason():
    snapshots = [_snapshot("a", checks=[_check("storage")]), _snapshot("b")]
    record = round_gate.decide(snapshots, _bounds(required_checks=["storage"]), median=0.1,
                               runs=20)
    assert record["healthy"] is True


def test_a_required_check_that_a_partition_refused_gives_one_reason():
    snapshot = _snapshot("a", checks=[_check("storage", "refused", "storage is in [health] "
                                              "required_checks but did not run: no data")])
    record = round_gate.decide([snapshot], _bounds(required_checks=["storage"]), median=0.1,
                               runs=20)
    assert [why for why in record["reasons"] if "storage" in why] == [
        "storage is in [health] required_checks but did not run: no data (in a)"]


def test_a_required_partition_check_does_not_refuse_the_round_here():
    record = round_gate.decide([_snapshot()], _bounds(required_checks=["coverage"]), median=0.1,
                               runs=20)
    assert record["healthy"] is True


def test_one_snapshot_alone_gives_a_decision():
    record = _decide([_snapshot()], median=0.1, runs=20)
    assert record["healthy"] is True and record["partitions"] == {"kempner": "healthy"}


def test_the_confirmed_count_follows_the_judged_labels():
    snapshot = _snapshot(classified=10, confirmed=1, gpu_qualified_jobs=5,
                         either_qualified_jobs=6)
    record = _decide([snapshot], labels=["gpu-wasteful"])
    assert record["confirmed_jobs"] == 5 and record["judged_labels"] == ["gpu-wasteful"]
    record = _decide([snapshot], labels=["wasteful", "gpu-wasteful"])
    assert record["confirmed_jobs"] == 6


def test_no_snapshot_refuses_the_round():
    record = _decide([])
    assert record["healthy"] is False
    assert record["reasons"] == ["no partition of this round has a health snapshot, so the "
                                 "round cannot be judged"]
    assert record["run_id"] == "" and record["partitions"] == {}


def test_snapshots_of_two_runs_are_not_one_round():
    record = _decide([_snapshot("a", run_id="R2"), _snapshot("b", run_id="R1")],
                     median=0.1, runs=20)
    assert record["healthy"] is False
    assert record["reasons"] == ["the snapshots name runs R1, R2, so they are not one round"]


def test_a_round_with_no_judged_partition_cannot_be_judged():
    record = _decide([_snapshot("a", healthy=None), _snapshot("b", healthy="yes")],
                     median=0.1, runs=20)
    assert record["healthy"] is False
    assert record["reasons"] == ["no partition of run %s was judged (health-gate did not run), "
                                 "so the round cannot be judged" % RUN]
    assert record["partitions"] == {"a": "unjudged", "b": "unjudged"}


def test_the_history_reason_comes_first():
    record = _decide([], history="the store could not be read")
    assert record["reasons"][0] == "the store could not be read"
    assert len(record["reasons"]) == 2


def test_malformed_refuses_a_record_that_cannot_be_used():
    good = _decide([_snapshot()], median=0.1, runs=20)
    assert round_gate.malformed(good) == []
    assert round_gate.malformed({k: v for k, v in good.items() if k != "run_id"})
    assert round_gate.malformed(dict(good, run_id=""))
    assert round_gate.malformed(dict(good, healthy="true"))
    assert round_gate.malformed(dict(good, healthy=1))
    wrong = dict(good, checks=[{"check": "storage", "scope": "cluster", "outcome": "maybe",
                                "message": ""}])
    assert any("maybe" in why for why in round_gate.malformed(wrong))
    assert round_gate.malformed({})


@pytest.mark.parametrize("field, value, message", [
    ("decided_at", None, "decided_at is null, not a time"),
    ("decided_at", 5, "decided_at is 5, not a time"),
    ("decided_at", "", 'decided_at is "", not a time'),
    ("partitions_refused", -2, "partitions_refused is -2, not a count"),
    ("classified_jobs", -1, "classified_jobs is -1, not a count"),
    ("confirmed_jobs", True, "confirmed_jobs is true, not a count"),
    ("partitions_judged", "3", 'partitions_judged is "3", not a count'),
    ("unchecked", "storage", "unchecked is not a list of text"),
    ("unchecked", ["storage", 3], "unchecked is not a list of text"),
    ("partitions", None, "partitions is not an object of text to text"),
    ("partitions", ["a"], "partitions is not an object of text to text"),
    ("partitions", {"a": 1}, "partitions is not an object of text to text"),
    ("partitions", {1: "healthy"}, "partitions is not an object of text to text"),
    ("judged_labels", None, "judged_labels is not a list of text"),
    ("judged_labels", "wasteful", "judged_labels is not a list of text"),
    ("judged_labels", ["wasteful", 2], "judged_labels is not a list of text"),
    ("checks", [3], "a check is not an object with the text keys check, scope, outcome and "
                    "message"),
    ("checks", [{"check": "storage", "scope": "cluster", "outcome": "pass"}],
     "a check is not an object with the text keys check, scope, outcome and message"),
    ("checks", [{"check": "storage", "scope": 1, "outcome": "pass", "message": ""}],
     "a check is not an object with the text keys check, scope, outcome and message"),
])
def test_malformed_names_each_bad_field(field, value, message):
    good = _decide([_snapshot()], median=0.1, runs=20)
    bad = dict(good, **{field: value})
    if value is None:
        del bad[field]
    assert round_gate.malformed(bad) == [message]


def test_a_decided_record_has_no_malformed_field():
    for record in (_decide([_snapshot()], median=0.1, runs=20), _decide(_six()),
                   _decide([_snapshot("a", healthy=False), _snapshot("b", healthy=None)])):
        assert round_gate.malformed(dict(record, run_id=record["run_id"] or RUN)) == []


@pytest.mark.parametrize("field, value, message", [
    ("classified_jobs", -1, "classified_jobs is -1, not a count"),
    ("decided_at", "", 'decided_at is "", not a time'),
    ("unchecked", ["storage", 3], "unchecked is not a list of text"),
    ("run_id", "", 'run_id is "", not a run id'),
    ("partitions", {"a": 1}, "partitions is not an object of text to text"),
])
def test_load_round_refuses_a_bad_field_and_stores_nothing(tmp_path, empty_store, field, value,
                                                           message):
    from sgpu.sweep import load_actions
    record = dict(_decide([_snapshot()], median=0.1, runs=20), **{field: value})
    path = _write(tmp_path, "idle.round.json", record)
    with pytest.raises(ValueError, match=re.escape(message)):
        load_actions.load_round(empty_store, path)
    assert empty_store.execute("SELECT COUNT(*) FROM round_health").fetchone()[0] == 0


def _write(tmp_path, name, snapshot):
    path = tmp_path / name
    path.write_text(json.dumps(snapshot))
    return str(path)


def test_gate_writes_the_record_it_returns(tmp_path):
    paths = [_write(tmp_path, "idle_a.health.json", _snapshot("a")),
             _write(tmp_path, "idle_b.health.json", _snapshot("b"))]
    out = tmp_path / "out" / "idle.round.json"
    record = round_gate.gate(paths, str(out))
    assert json.loads(out.read_text()) == record
    assert record["run_id"] == RUN and record["partitions"] == {"a": "healthy", "b": "healthy"}
    assert round_gate.malformed(record) == []


def test_gate_leaves_an_unreadable_snapshot_unjudged(tmp_path):
    good = _write(tmp_path, "idle_a.health.json", _snapshot("a"))
    broken = tmp_path / "idle_b.health.json"
    broken.write_text("{")
    record = round_gate.gate([good, str(broken)], str(tmp_path / "idle.round.json"))
    assert record["partitions"] == {"a": "healthy", "b": "unjudged"}


def test_gate_takes_the_history_from_the_store(tmp_path, empty_store):
    for index in range(5):
        _stored(empty_store, "2026-11-1%d" % index, "a", 100, 1)
    paths = [_write(tmp_path, "idle_a.health.json", _snapshot("a", classified=10, confirmed=5))]
    record = round_gate.gate(paths, str(tmp_path / "idle.round.json"), db=empty_store)
    assert (record["history_runs"], record["history_median"]) == (5, pytest.approx(0.01))
    assert record["healthy"] is False


def test_read_beside_finds_the_record_under_both_names(tmp_path):
    assert round_gate.read_beside(str(tmp_path / "idle_a.health.json")) is None
    (tmp_path / "idle.round.json.last").write_text('{"run_id": "LAST"}')
    assert round_gate.read_beside(str(tmp_path / "idle_a.health.json")) == {"run_id": "LAST"}
    (tmp_path / "idle.round.json").write_text('{"run_id": "NEW"}')
    assert round_gate.read_beside(str(tmp_path / "idle_a.health.json")) == {"run_id": "NEW"}
    assert round_gate.FILE_NAME == "idle.round.json"


def test_read_beside_gives_an_empty_record_for_a_file_that_is_not_an_object(tmp_path):
    (tmp_path / "idle.round.json").write_text("[1]")
    assert round_gate.read_beside(str(tmp_path / "x.json")) == {}
    (tmp_path / "idle.round.json").write_text("{")
    assert round_gate.read_beside(str(tmp_path / "x.json")) == {}


def test_the_layout_names_the_round_file(tmp_path):
    assert settings.Layout(str(tmp_path)).round_file() == str(tmp_path / "idle.round.json")


def _stored(db, run_id, partition, classified, confirmed, healthy=None, snapshot=None):
    db.execute("INSERT INTO sweep_health (run_id, partition, swept_at, classified_jobs,"
               " qualified_jobs, healthy, snapshot) VALUES (?, ?, ?, ?, ?, ?, ?)",
               (run_id, partition, run_id, classified, confirmed, healthy,
                json.dumps(snapshot) if snapshot is not None else ""))
    db.commit()


def test_the_pooled_history_is_the_median_of_each_runs_pooled_share(empty_store):
    _stored(empty_store, "R1", "a", 10, 1)
    _stored(empty_store, "R1", "b", 10, 3)
    _stored(empty_store, "R2", "a", 20, 2)
    _stored(empty_store, "R3", "a", 10, 0)
    _stored(empty_store, "R3", "b", 10, 1)
    _stored(empty_store, "R4", "a", 0, 0)
    _stored(empty_store, "R5", "a", 10, 9)
    found = round_gate.pooled_history(empty_store, "qualified_jobs", "R5")
    assert found == (pytest.approx(0.1), 3)
    assert round_gate.pooled_history(empty_store, "qualified_jobs", "R3") == (
        pytest.approx(0.15), 2)


def test_the_pooled_history_of_nothing_is_none_and_zero(empty_store):
    assert round_gate.pooled_history(None, "qualified_jobs", "R9") == (None, 0)
    assert round_gate.pooled_history(empty_store, "no_such_column", "R9") == (None, 0)
    assert round_gate.pooled_history(empty_store, "qualified_jobs", "R9") == (None, 0)


def test_the_pooled_history_counts_either_label_from_the_observations(empty_store):
    _stored(empty_store, "R1", "a", 10, 0)
    empty_store.executemany(
        "INSERT INTO job_observations (run_id, partition, jobid, label, qualified,"
        " gpu_qualified, observed_at) VALUES ('R1', 'a', ?, 'wasteful', ?, ?, 'R1')",
        [("1", 1, 0), ("2", 0, 1), ("3", 1, 1)])
    empty_store.commit()
    assert round_gate.pooled_history(
        empty_store, health_gate.EITHER_CONFIRMED_COUNTER, "R2") == (pytest.approx(0.3), 1)


def test_counted_names_the_expression_or_none(empty_store):
    assert health_gate.counted(empty_store, "qualified_jobs") == "h.qualified_jobs"
    assert health_gate.counted(empty_store, "no_such_column") is None
    assert health_gate.counted(empty_store, health_gate.EITHER_CONFIRMED_COUNTER) == (
        health_gate.EITHER_IN_STORE)


def test_stored_snapshots_take_healthy_from_the_row(empty_store):
    _stored(empty_store, "R1", "a", 10, 1, healthy=1, snapshot={"partition": "a", "healthy": 0})
    _stored(empty_store, "R1", "b", 10, 1, healthy=0, snapshot={"partition": "b"})
    _stored(empty_store, "R1", "c", 10, 1, healthy=None,
            snapshot={"partition": "c", "healthy": True})
    _stored(empty_store, "R1", "d", 10, 1, healthy=1, snapshot=None)
    _stored(empty_store, "R2", "e", 10, 1, healthy=1, snapshot={"partition": "e"})
    found = round_gate.stored_snapshots(empty_store, "R1")
    assert [(one.get("partition"), one.get("healthy", "absent")) for one in found] == [
        ("a", True), ("b", False), ("c", "absent"), ("d", True)]


def _run_step(tmp_path, capsys, *argv):
    status = round_gate.main(list(argv))
    return status, capsys.readouterr().err


def test_the_step_judges_snapshot_files(tmp_path, capsys):
    refused = [_check("storage", "refused", "the scratch is slow")]
    paths = [_write(tmp_path, "idle_a.health.json", _snapshot("a", checks=refused)),
             _write(tmp_path, "idle_b.health.json", _snapshot("b"))]
    out = tmp_path / "idle.round.json"
    status, said = _run_step(tmp_path, capsys, *paths, "--out", str(out))
    assert status == 0
    assert said.startswith("round-gate: run %s; unhealthy\n" % RUN)
    assert "  refused: the scratch is slow (in a)\n" in said
    assert "  unchecked: maint_reservation, slurm_control, scheduler, status_page, " \
        "pooled_share\n" in said
    assert json.loads(out.read_text())["healthy"] is False


def test_the_step_judges_the_stored_snapshots_of_a_run(tmp_path, capsys, empty_store):
    _stored(empty_store, "R1", "a", 10, 1, healthy=1, snapshot=_snapshot("a", run_id="R1"))
    _stored(empty_store, "R1", "b", 10, 1, healthy=1, snapshot=_snapshot("b", run_id="R1"))
    out = tmp_path / "round" / "idle.round.json"
    status, said = _run_step(tmp_path, capsys, "--db", str(tmp_path / "idle.sqlite3"),
                             "--run", "R1", "--out", str(out))
    assert status == 0
    assert said.startswith("round-gate: run R1; healthy\n")
    record = json.loads(out.read_text())
    assert record["partitions"] == {"a": "healthy", "b": "healthy"}


def test_the_step_reads_the_configured_store_without_db(tmp_path, capsys):
    from sgpu.sweep import load_store
    db = load_store.connect(settings.layout().db)
    _stored(db, "R1", "a", 10, 1, healthy=1, snapshot=_snapshot("a", run_id="R1"))
    db.close()
    out = tmp_path / "idle.round.json"
    status, said = _run_step(tmp_path, capsys, "--run", "R1", "--out", str(out))
    assert status == 0
    assert said.startswith("round-gate: run R1; healthy\n")
    assert json.loads(out.read_text())["partitions"] == {"a": "healthy"}


def test_the_step_writes_a_refusal_for_a_run_the_store_does_not_hold(tmp_path, capsys,
                                                                     empty_store):
    out = tmp_path / "idle.round.json"
    status, said = _run_step(tmp_path, capsys, "--db", str(tmp_path / "idle.sqlite3"),
                             "--run", "R7", "--out", str(out))
    assert status == 0
    assert said.startswith("round-gate: run R7; unhealthy\n")
    assert json.loads(out.read_text())["run_id"] == "R7"


def test_the_step_refuses_snapshots_with_a_run_and_neither_without(tmp_path, capsys):
    out = str(tmp_path / "idle.round.json")
    assert round_gate.main(["x.health.json", "--run", "R1", "--out", out]) == 2
    assert round_gate.main(["--out", out]) == 2
    capsys.readouterr()


def test_the_step_returns_one_when_the_record_cannot_be_written(tmp_path, capsys):
    path = _write(tmp_path, "idle_a.health.json", _snapshot("a"))
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    status, said = _run_step(tmp_path, capsys, path, "--out", str(blocked))
    assert status == 1
    assert "round-gate:" in said


def test_a_store_without_the_health_table_has_no_stored_snapshots(tmp_path, capsys):
    path = tmp_path / "bare.sqlite3"
    bare = sqlite3.connect(str(path))
    assert round_gate.stored_snapshots(bare, "R1") == []
    bare.close()
    out = tmp_path / "idle.round.json"
    _run_step(tmp_path, capsys, "--db", str(path), "--run", "R1", "--out", str(out))
    assert json.loads(out.read_text())["reasons"] == [round_gate.NO_SNAPSHOT]


class _Locked:
    def execute(self, *_args):
        raise sqlite3.OperationalError("database is locked")


def test_a_locked_store_raises_instead_of_reading_as_empty():
    with pytest.raises(sqlite3.OperationalError):
        round_gate.stored_snapshots(_Locked(), "R1")


def test_the_step_refuses_a_run_whose_stored_snapshots_cannot_be_read(
        tmp_path, capsys, empty_store, monkeypatch):
    def locked(_db, _run):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(round_gate, "stored_snapshots", locked)
    out = tmp_path / "idle.round.json"
    _run_step(tmp_path, capsys, "--db", str(tmp_path / "idle.sqlite3"), "--run", "R1",
              "--out", str(out))
    record = json.loads(out.read_text())
    assert record["healthy"] is False
    assert record["reasons"][0].startswith("the stored snapshots of run R1")


def test_the_step_names_an_unreadable_snapshot_file(tmp_path, capsys):
    good = _write(tmp_path, "idle_a.health.json", _snapshot("a"))
    broken = tmp_path / "idle_b.health.json"
    broken.write_text("{")
    out = tmp_path / "idle.round.json"
    _, said = _run_step(tmp_path, capsys, good, str(broken), "--out", str(out))
    assert any(line.startswith("  unreadable: %s" % broken) for line in said.splitlines())
    assert json.loads(out.read_text())["partitions"]["b"] == "unjudged"
