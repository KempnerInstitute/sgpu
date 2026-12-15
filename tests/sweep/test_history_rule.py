"""Health history judged by the idle rule of each run."""

import json
import sqlite3
from pathlib import Path

import pytest

from sgpu.sweep import health_gate, round_gate

from .conftest import judged_health


def _store(runs: list[tuple[str, int]], with_rule: bool = True) -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE sweep_health (run_id TEXT, partition TEXT, swept_at TEXT,"
               " classified_jobs INTEGER, qualified_jobs INTEGER%s)"
               % (", idle_rule TEXT" if with_rule else ""))
    for index, (rule, share) in enumerate(runs):
        values = (f"R{index:03d}", "gpu", f"R{index:03d}", 100, share)
        if with_rule:
            db.execute("INSERT INTO sweep_health VALUES (?, ?, ?, ?, ?, ?)", (*values, rule))
        else:
            db.execute("INSERT INTO sweep_health VALUES (?, ?, ?, ?, ?)", values)
    return db


def _gate(tmp_path: Path, db: sqlite3.Connection, round_check: bool,
          rule: str | None, share: int) -> tuple[dict, dict]:
    snapshot = judged_health(run_id="R999", slurm_jobs=100, classified_jobs=100,
                             measured_jobs=100, wasteful_jobs=share, qualified_jobs=share,
                             either_qualified_jobs=share)
    if rule is not None:
        snapshot["idle_rule"] = rule
    path = tmp_path / "idle_gpu.health.json"
    path.write_text(json.dumps(snapshot))
    if round_check:
        record = round_gate.gate([str(path)], str(tmp_path / "idle.round.json"), db=db)
        check_name = "pooled_share"
    else:
        record = health_gate.gate(str(path), db=db, table={})
        check_name = "history_jump"
    check = next(one for one in record["checks"] if one["check"] == check_name)
    return record, check


@pytest.mark.parametrize("round_check", [False, True], ids=["partition", "round"])
@pytest.mark.parametrize("runs, rule, share, median, count, outcome", [
    ([("all", 3)] * 6, "any", 15, None, 0, "unchecked"),
    ([("any", 15)] * 5, "any", 16, 0.15, 5, "pass"),
    ([("all", 3)] * 5 + [("any", 15)] * 6, "all", 3, 0.03, 5, "pass"),
])
def test_history_uses_only_the_snapshot_rule(tmp_path, round_check, runs, rule, share,
                                           median, count, outcome):
    with _store(runs) as db:
        record, check = _gate(tmp_path, db, round_check, rule, share)
    db.close()
    assert record["history_runs"] == count
    if median is None:
        assert record["history_median"] is None
    else:
        assert record["history_median"] == pytest.approx(median)
    assert check["outcome"] == outcome
    if outcome == "unchecked":
        assert check["message"] == (
            "no round history yet: 0 run(s) recorded, 5 needed" if round_check else
            "no history yet: 0 run(s) recorded, 5 needed")
    else:
        assert check["message"] == ""


@pytest.mark.parametrize("round_check", [False, True], ids=["partition", "round"])
@pytest.mark.parametrize("rule, count, outcome", [
    (None, 6, "pass"), ("all", 6, "pass"), ("any", 0, "unchecked"),
])
def test_older_store_history_belongs_to_all(tmp_path, round_check, rule, count, outcome):
    with _store([("all", 3)] * 6, with_rule=False) as db:
        record, check = _gate(tmp_path, db, round_check, rule, 3)
    db.close()
    assert record["history_runs"] == count
    assert record["history_median"] == (0.03 if count else None)
    assert check["outcome"] == outcome


@pytest.mark.parametrize("round_check", [False, True], ids=["partition", "round"])
def test_blank_stored_rule_and_absent_snapshot_rule_mean_all(tmp_path, round_check):
    with _store([("", 3)] * 5 + [("any", 15)] * 6) as db:
        record, check = _gate(tmp_path, db, round_check, None, 3)
    db.close()
    assert (record["history_median"], record["history_runs"]) == (0.03, 5)
    assert check["outcome"] == "pass"


@pytest.mark.parametrize("round_check", [False, True], ids=["partition", "round"])
def test_history_filters_the_rule_before_limiting_runs(tmp_path, round_check):
    with _store([("any", 15)] * 5 + [("all", 3)] * 21) as db:
        record, check = _gate(tmp_path, db, round_check, "any", 16)
    db.close()
    assert (record["history_median"], record["history_runs"]) == (0.15, 5)
    assert check["outcome"] == "pass"


@pytest.mark.parametrize("rule", [None, "all", "any"])
def test_malformed_accepts_valid_or_absent_idle_rule(rule):
    snapshot = judged_health()
    if rule is not None:
        snapshot["idle_rule"] = rule
    assert health_gate.malformed(snapshot) == []
    assert health_gate.missing(snapshot) == []


@pytest.mark.parametrize("rule", ["", "other", None, 1, [], {}])
def test_malformed_reports_invalid_idle_rule(rule):
    assert health_gate.malformed(dict(judged_health(), idle_rule=rule)) == [
        'the snapshot is malformed: idle_rule is %s, not "all" or "any"'
        % json.dumps(rule)]
