"""Health gate and round gate for the cpu class."""

import contextlib
import json
import sqlite3
from pathlib import Path

import pytest

from sgpu.sweep import health_gate, load_store, round_gate

from .conftest import judged_health

CPU = ["cpu-wasteful"]


def _cpu(**kw) -> dict:
    base = dict(judged_labels=list(CPU), cpu_good_jobs=2, cpu_bad_jobs=2, cpu_small_jobs=1,
                cpu_candidates=6, cpu_qualified_jobs=1, gpu_good_jobs=5, gpu_bad_jobs=1,
                good_jobs=7, bad_jobs=3, kind_refused_jobs=0, cpu_slurm_jobs=10,
                cpu_measured_jobs=10, cpu_idle_count=0, cpu_nodes_with_jobs=20,
                cpu_silent_nodes=[], cpu_silent_node_count=0, cpu_history_median=None,
                cpu_history_runs=0)
    base.update(kw)
    return judged_health(**base)


def _without(snapshot: dict, *keys: str) -> dict:
    return {key: value for key, value in snapshot.items() if key not in keys}


def _entry(name: str, outcome: str, message: str = "") -> dict:
    return {"check": name, "scope": health_gate.PARTITION, "outcome": outcome,
            "message": message}


def _check(snapshot: dict, name: str, labels=CPU, **kw) -> dict:
    checks = health_gate.examine(snapshot, health_gate.HealthBounds(), labels=list(labels), **kw)
    return next(one for one in checks if one["check"] == name)


def _store(path: Path, rows: list[tuple[str, int | None, int, int]]) -> sqlite3.Connection:
    db = load_store.connect(str(path / "store.db"))
    for index, (partition, idle, qualified, base) in enumerate(rows):
        db.execute(
            "INSERT INTO sweep_health (run_id, partition, swept_at, cpu_good_jobs, cpu_bad_jobs,"
            " cpu_candidates, cpu_qualified_jobs, cpu_idle_count)"
            " VALUES (?, ?, ?, ?, 0, ?, ?, ?)",
            (f"R{index:03d}", partition, f"R{index:03d}", base - base // 2, base // 2,
             qualified, idle))
    db.commit()
    return db


def _write(path: Path, snapshot: dict) -> str:
    path.write_text(json.dumps(snapshot))
    return str(path)


@pytest.mark.parametrize("labels, counter", [
    (["cpu-wasteful"], "cpu_qualified_jobs"),
    (["wasteful", "cpu-wasteful"], "qualified_jobs"),
    (["gpu-wasteful", "cpu-wasteful"], "gpu_qualified_jobs"),
    (["wasteful", "gpu-wasteful", "cpu-wasteful"], "either_qualified_jobs"),
])
def test_counter_for_leaves_cpu_out_of_the_gpu_counter(labels, counter):
    assert health_gate.counter_for(labels) == counter


def test_gpu_labels_judge_the_same_with_and_without_the_cpu_keys():
    plain = _without(_cpu(judged_labels=["wasteful"]), *[
        key for key in _cpu() if key.startswith("cpu_") or key in (
            "gpu_good_jobs", "gpu_bad_jobs", "good_jobs", "bad_jobs", "kind_refused_jobs")])
    full = _cpu(judged_labels=["wasteful"])
    bounds = health_gate.HealthBounds()
    checks = health_gate.examine(full, bounds, labels=["wasteful"])
    assert checks == health_gate.examine(plain, bounds, labels=["wasteful"])
    assert health_gate.judge(full, bounds, labels=["wasteful"]) == health_gate.judge(
        plain, bounds, labels=["wasteful"])
    assert not [one for one in checks if one["check"].startswith("cpu_")]


@pytest.mark.parametrize("change, outcome, message", [
    ({}, "pass", ""),
    ({"cpu_measured_jobs": 8}, "pass", ""),
    ({"cpu_measured_jobs": 7}, "refused",
     "CPU series for 7 of 10 jobs squeue lists (70%, needs 80%)"),
    ({"cpu_slurm_jobs": 0, "cpu_measured_jobs": 0}, "note",
     "squeue reported no CPU jobs, so there is nothing to compare against"),
])
def test_cpu_series_ratio(change, outcome, message):
    assert _check(_cpu(**change), "cpu_series_ratio") == _entry("cpu_series_ratio", outcome,
                                                                message)


@pytest.mark.parametrize("change, outcome, message", [
    ({}, "pass", ""),
    ({"cpu_qualified_jobs": 5}, "pass", ""),
    ({"cpu_qualified_jobs": 6}, "refused",
     "6 of 10 CPU jobs confirmed wasteful (60%, allowed 50% here)"),
    ({"cpu_good_jobs": 0, "cpu_bad_jobs": 0, "cpu_candidates": 0, "cpu_qualified_jobs": 0,
      "cpu_small_jobs": 0}, "note", "no CPU jobs were judged"),
])
def test_cpu_confirmed_share(change, outcome, message):
    assert _check(_cpu(**change), "cpu_confirmed_share") == _entry("cpu_confirmed_share",
                                                                   outcome, message)


@pytest.mark.parametrize("change, outcome, message", [
    ({}, "pass", ""),
    ({"cpu_silent_nodes": ["n1"], "cpu_silent_node_count": 1}, "pass", ""),
    ({"cpu_silent_nodes": ["n1", "n2"], "cpu_silent_node_count": 2}, "refused",
     "2 of 20 nodes with CPU jobs reported no CPU metrics (10%, allowed under 10%): n1, n2; "
     "an exporter or scrape fault reads as idle"),
    ({"cpu_nodes_with_jobs": 0}, "note",
     "no node had a CPU job, so silent nodes could not be judged"),
])
def test_cpu_silent_nodes(change, outcome, message):
    assert _check(_cpu(**change), "cpu_silent_nodes") == _entry("cpu_silent_nodes", outcome,
                                                                message)


@pytest.mark.parametrize("name, key", [
    ("cpu_series_ratio", "cpu_measured_jobs"),
    ("cpu_series_ratio", "cpu_slurm_jobs"),
    ("cpu_confirmed_share", "cpu_candidates"),
    ("cpu_confirmed_share", "cpu_qualified_jobs"),
    ("cpu_silent_nodes", "cpu_nodes_with_jobs"),
    ("cpu_silent_nodes", "cpu_silent_nodes"),
    ("cpu_history_jump", "cpu_idle_count"),
    ("cpu_history_jump", "cpu_good_jobs"),
])
def test_cpu_check_refuses_when_its_key_is_absent(name, key):
    assert _check(_without(_cpu(), key), name) == _entry(
        name, "refused", "the snapshot has no %s, so it cannot be ruled out" % key)


def test_cpu_history_jump_passes_below_the_jump():
    assert _check(_cpu(), "cpu_history_jump", cpu_median=0.1, cpu_runs=5) == _entry(
        "cpu_history_jump", "pass")


def test_cpu_history_jump_refuses_a_jump():
    assert _check(_cpu(cpu_qualified_jobs=4), "cpu_history_jump", cpu_median=0.1,
                  cpu_runs=5) == _entry(
        "cpu_history_jump", "refused",
        "CPU confirmed share 40% is 4.0x this partition's median of 10% over 5 runs")


@pytest.mark.parametrize("median, runs", [(0.1, 4), (None, 0)])
def test_cpu_history_jump_is_unchecked_with_too_few_runs(median, runs):
    assert _check(_cpu(cpu_qualified_jobs=4), "cpu_history_jump", cpu_median=median,
                  cpu_runs=runs) == _entry(
        "cpu_history_jump", "unchecked",
        "no CPU history yet: %d run(s) recorded, 5 needed" % runs)


def test_cpu_history_jump_has_nothing_to_judge_without_a_base():
    snapshot = _cpu(cpu_good_jobs=0, cpu_bad_jobs=0, cpu_candidates=0, cpu_qualified_jobs=0,
                    cpu_small_jobs=0)
    assert _check(snapshot, "cpu_history_jump", cpu_median=0.1, cpu_runs=5) == _entry(
        "cpu_history_jump", "note", "no CPU jobs were judged")


def test_cpu_history_counts_only_the_same_partition_and_idle_count(tmp_path):
    rows = ([("gpu", 0, 1, 10)] * 5 + [("gpu", 1, 5, 10)] * 6 + [("other", 0, 9, 10)] * 6
            + [("gpu", 0, 0, 0)] * 3)
    with contextlib.closing(_store(tmp_path, rows)) as db:
        assert health_gate.cpu_history_median(db, "gpu", 0) == (pytest.approx(0.1), 5)
        assert health_gate.cpu_history_median(db, "gpu", 1) == (pytest.approx(0.5), 6)
        assert health_gate.cpu_history_median(db, "gpu", 2) == (None, 0)
        assert health_gate.cpu_history_median(db, "absent", 0) == (None, 0)


def test_cpu_history_of_a_null_idle_count_is_its_own_history(tmp_path):
    with contextlib.closing(_store(tmp_path, [("gpu", None, 2, 10)] * 3 + [("gpu", 0, 9, 10)])) as db:
        assert health_gate.cpu_history_median(db, "gpu", None) == (pytest.approx(0.2), 3)


def test_cpu_history_is_empty_without_the_cpu_columns_or_a_store():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE sweep_health (run_id TEXT, partition TEXT, swept_at TEXT,"
               " classified_jobs INTEGER, qualified_jobs INTEGER)")
    db.execute("INSERT INTO sweep_health VALUES ('R000', 'gpu', 'R000', 100, 3)")
    assert health_gate.cpu_history_median(db, "gpu", 0) == (None, 0)
    db.close()
    assert health_gate.cpu_history_median(None, "gpu", 0) == (None, 0)


@pytest.mark.parametrize("check", ["confirmed_share", "history_jump"])
def test_gpu_checks_note_that_a_cpu_only_round_acts_on_no_gpu_class(check):
    assert _check(_cpu(), check, median=0.03, runs=9) == _entry(
        check, "note", "the round acts on no GPU class")


@pytest.mark.parametrize("key, value, what", [
    ("cpu_good_jobs", "x", "a whole number, 0 or more"),
    ("cpu_bad_jobs", -1, "a whole number, 0 or more"),
    ("cpu_small_jobs", 1.5, "a whole number, 0 or more"),
    ("cpu_candidates", None, "a whole number, 0 or more"),
    ("cpu_qualified_jobs", True, "a whole number, 0 or more"),
    ("kind_refused_jobs", "1", "a whole number, 0 or more"),
    ("cpu_slurm_jobs", [], "a whole number, 0 or more"),
    ("cpu_nodes_with_jobs", -2, "a whole number, 0 or more"),
    ("cpu_history_runs", "5", "a whole number, 0 or more"),
    ("cpu_idle_count", "0", "a whole number, 0 or more, or null"),
    ("cpu_idle_count", -1, "a whole number, 0 or more, or null"),
    ("cpu_silent_nodes", "n1", "a list of names"),
    ("cpu_silent_nodes", [1], "a list of names"),
    ("cpu_history_median", "0.1", "a finite number, 0 or more, or null"),
    ("cpu_history_median", -0.5, "a finite number, 0 or more, or null"),
])
def test_malformed_reports_each_cpu_key_of_the_wrong_type(key, value, what):
    found = health_gate.malformed(_cpu(**{key: value}))
    assert ("the snapshot is malformed: %s is %s, not %s" % (key, json.dumps(value), what)) in found


@pytest.mark.parametrize("change, message", [
    ({"cpu_qualified_jobs": 7}, "cpu_qualified_jobs is 7, more than cpu_candidates (6)"),
    ({"cpu_small_jobs": 5}, "cpu_small_jobs is 5, more than cpu_bad_jobs (2)"),
    ({"cpu_measured_jobs": 11}, "cpu_measured_jobs is 11, more than cpu_slurm_jobs (10)"),
    ({"cpu_silent_nodes": ["a"] * 21, "cpu_silent_node_count": 21},
     "cpu_silent_node_count is 21, more than cpu_nodes_with_jobs (20)"),
])
def test_malformed_reports_each_cpu_part_above_its_whole(change, message):
    assert health_gate.malformed(_cpu(**change)) == [
        "the snapshot is malformed: %s" % message]


def test_malformed_reports_a_silent_count_that_is_not_the_length_of_the_names():
    assert health_gate.malformed(_cpu(cpu_silent_nodes=["n1"], cpu_silent_node_count=2)) == [
        "the snapshot is malformed: cpu_silent_node_count is 2, but cpu_silent_nodes "
        "names 1 node(s)"]


@pytest.mark.parametrize("median, runs, message", [
    (0.1, 0, "cpu_history_median is 0.1 while cpu_history_runs is 0; the gate writes a median "
             "exactly when it read a run"),
    (None, 3, "cpu_history_median is null while cpu_history_runs is 3; the gate writes a "
              "median exactly when it read a run"),
])
def test_malformed_ties_the_cpu_median_to_the_cpu_runs(median, runs, message):
    assert health_gate.malformed(_cpu(cpu_history_median=median, cpu_history_runs=runs)) == [
        "the snapshot is malformed: %s" % message]


def test_malformed_accepts_a_snapshot_without_the_cpu_keys_and_one_with_them():
    assert health_gate.malformed(judged_health()) == []
    assert health_gate.malformed(_cpu()) == []
    assert health_gate.malformed(_cpu(cpu_idle_count=None)) == []


def test_judged_again_passes_a_healthy_cpu_snapshot():
    assert health_gate.judged_again(_cpu(), health_gate.HealthBounds()) == []


def test_judged_again_refuses_a_cpu_snapshot_without_the_candidates():
    assert health_gate.judged_again(_without(_cpu(), "cpu_candidates"),
                                    health_gate.HealthBounds()) == [
        "the snapshot has no cpu_candidates, which the gate's checks read, so it cannot be "
        "judged again"]


def test_judged_again_needs_no_cpu_key_for_gpu_labels():
    plain = _without(_cpu(judged_labels=["wasteful"]), "cpu_candidates", "cpu_idle_count")
    assert health_gate.missing(plain) == []
    assert health_gate.judged_again(plain, health_gate.HealthBounds()) == []


def test_coverage_of_reads_the_cpu_qualified_records():
    observations = [
        {"cpu_qualified": True, "verdict_metrics": [{"n": 5, "expected": 10}]},
        {"cpu_qualified": False, "verdict_metrics": [{"n": 10, "expected": 10}]},
        {"qualified": True, "verdict_metrics": [{"n": 1, "expected": 10}]},
    ]
    assert health_gate.coverage_of(observations, CPU) == 0.5
    assert health_gate.coverage_of(observations, ["wasteful"]) == pytest.approx(0.1)
    assert health_gate.coverage_of(observations, ["wasteful", "cpu-wasteful"]) == pytest.approx(0.3)
    assert health_gate.coverage_of(observations[1:2], CPU) is None


@pytest.mark.parametrize("labels, candidates, refused", [
    (CPU, 0, False),
    (CPU, 3, True),
    (["wasteful"], 3, False),
])
def test_no_observation_is_needed_only_without_cpu_candidates(labels, candidates, refused):
    snapshot = _cpu(wasteful_jobs=0, gpu_wasteful_jobs=0, qualified_jobs=0, gpu_qualified_jobs=0,
                    either_qualified_jobs=0, cpu_candidates=candidates, cpu_qualified_jobs=0)
    found, problem = health_gate._run_observations(snapshot, [("a.jsonl", [])], labels)
    assert found is None
    assert problem == (
        "no observations of run R1 were found in a.jsonl, so its coverage cannot be judged; "
        "another run's never stands in for it" if refused else "")


def test_gate_writes_the_cpu_history_only_with_the_cpu_label(tmp_path):
    snapshot = _without(
        _cpu(wasteful_jobs=0, gpu_wasteful_jobs=0, qualified_jobs=0, gpu_qualified_jobs=0,
             either_qualified_jobs=0, cpu_candidates=0, cpu_qualified_jobs=0),
        "cpu_history_median", "cpu_history_runs")
    rows = [("gpu", 0, 1, 10)] * 5
    with contextlib.closing(_store(tmp_path, rows)) as db:
        path = _write(tmp_path / "idle_gpu.health.json", snapshot)
        plain = health_gate.gate(path, db=db, table={}, labels=["wasteful"])
        assert "cpu_history_median" not in plain and "cpu_history_runs" not in plain
        assert not [one for one in plain["checks"] if one["check"].startswith("cpu_")]
        assert "cpu_history_median" not in json.loads(Path(path).read_text())
        path = _write(tmp_path / "idle_gpu.health.json", snapshot)
        found = health_gate.gate(path, db=db, table={}, labels=["cpu-wasteful"])
        assert (found["cpu_history_median"], found["cpu_history_runs"]) == (pytest.approx(0.1), 5)
        assert found["history_runs"] == 0 and found["history_median"] is None
        assert {one["check"]: one["outcome"] for one in found["checks"]}["cpu_history_jump"] == "pass"
        on_disk = json.loads(Path(path).read_text())
        assert on_disk["cpu_history_runs"] == 5


def test_gate_judges_the_cpu_share_against_the_stored_history(tmp_path):
    snapshot = _cpu(cpu_qualified_jobs=4, wasteful_jobs=0, gpu_wasteful_jobs=0, qualified_jobs=0,
                    gpu_qualified_jobs=0, either_qualified_jobs=0)
    with contextlib.closing(_store(tmp_path, [("gpu", 0, 1, 10)] * 5)) as db:
        path = _write(tmp_path / "idle_gpu.health.json", snapshot)
        found = health_gate.gate(path, db=db, table={}, labels=["cpu-wasteful"])
    jump = next(one for one in found["checks"] if one["check"] == "cpu_history_jump")
    assert jump["outcome"] == "refused"
    assert jump["message"] == (
        "CPU confirmed share 40% is 4.0x this partition's median of 10% over 5 runs")
    assert jump["message"] in found["reasons"]


def _round(snapshots, labels=CPU, **kw) -> dict:
    return round_gate.decide(snapshots, health_gate.HealthBounds(), labels=labels, **kw)


def _round_check(record: dict, name: str) -> dict:
    return next(one for one in record["checks"] if one["check"] == name)


def _cluster_entry(name: str, outcome: str, message: str = "", partitions=("gpu",)) -> dict:
    return {"check": name, "scope": health_gate.CLUSTER, "outcome": outcome,
            "message": message, "partitions": list(partitions)}


def test_cpu_pooled_share_passes_below_the_limit_and_the_jump():
    record = _round([_cpu(run_id="R999")], cpu_median=0.1, cpu_runs=5)
    assert _round_check(record, "cpu_pooled_share") == _cluster_entry("cpu_pooled_share", "pass")
    assert record["healthy"] is True
    assert (record["cpu_history_median"], record["cpu_history_runs"]) == (0.1, 5)
    assert round_gate.malformed(record) == []


def test_cpu_pooled_share_refuses_above_the_limit():
    record = _round([_cpu(run_id="R999", cpu_qualified_jobs=6)], cpu_median=0.5, cpu_runs=5)
    message = "6 of 10 CPU jobs confirmed wasteful over all partitions (60%, allowed 50% here)"
    assert _round_check(record, "cpu_pooled_share") == _cluster_entry(
        "cpu_pooled_share", "refused", message)
    assert record["healthy"] is False
    assert message in record["reasons"]


def test_cpu_pooled_share_refuses_a_jump_over_the_pooled_history():
    pooled = [_cpu(run_id="R999", partition="a", cpu_qualified_jobs=2),
              _cpu(run_id="R999", partition="b", cpu_qualified_jobs=2)]
    assert _round_check(_round(pooled, cpu_median=0.1, cpu_runs=5),
                        "cpu_pooled_share")["outcome"] == "pass"
    record = _round([_cpu(run_id="R999", cpu_qualified_jobs=4)], cpu_median=0.1, cpu_runs=5)
    message = ("CPU confirmed share 40% over all partitions is 4.0x the median of 10% over "
               "5 runs")
    assert _round_check(record, "cpu_pooled_share") == _cluster_entry(
        "cpu_pooled_share", "refused", message)
    assert message in record["reasons"]


@pytest.mark.parametrize("median, runs", [(0.1, 4), (None, 0)])
def test_cpu_pooled_share_is_unchecked_with_too_few_runs(median, runs):
    record = _round([_cpu(run_id="R999")], cpu_median=median, cpu_runs=runs)
    assert _round_check(record, "cpu_pooled_share") == _cluster_entry(
        "cpu_pooled_share", "unchecked",
        "no CPU round history yet: %d run(s) recorded, 5 needed" % runs)
    assert "cpu_pooled_share" in record["unchecked"]
    assert record["healthy"] is True


def test_cpu_pooled_share_is_unchecked_when_the_snapshots_hold_different_idle_counts():
    snapshots = [_cpu(run_id="R999", partition="a", cpu_idle_count=0),
                 _cpu(run_id="R999", partition="b", cpu_idle_count=1)]
    record = _round(snapshots, cpu_median=0.1, cpu_runs=5)
    assert _round_check(record, "cpu_pooled_share") == _cluster_entry(
        "cpu_pooled_share", "unchecked",
        "the snapshots hold different CPU idle counts, so no CPU history is pooled",
        partitions=("a", "b"))
    assert "cpu_pooled_share" in record["unchecked"]


def test_cpu_pooled_share_has_nothing_to_judge_without_a_base():
    snapshot = _cpu(run_id="R999", cpu_good_jobs=0, cpu_bad_jobs=0, cpu_candidates=0,
                    cpu_qualified_jobs=0, cpu_small_jobs=0)
    assert _round_check(_round([snapshot]), "cpu_pooled_share") == _cluster_entry(
        "cpu_pooled_share", "note", "no CPU jobs were judged in this round")


def test_a_cpu_only_round_notes_that_it_acts_on_no_gpu_class():
    record = _round([_cpu(run_id="R999")], median=0.03, runs=9)
    assert _round_check(record, "pooled_share") == _cluster_entry(
        "pooled_share", "note", "the round acts on no GPU class")
    assert "pooled_share" not in record["unchecked"]


def test_a_cpu_only_round_counts_cpu_jobs_in_both_totals_of_the_record():
    record = _round([_cpu(run_id="R999", classified_jobs=40), _cpu(run_id="R999", partition="b")])
    assert (record["classified_jobs"], record["confirmed_jobs"]) == (20, 2)


def test_a_round_with_a_gpu_label_keeps_the_gpu_totals_of_the_record():
    record = _round([_cpu(run_id="R999", classified_jobs=40, qualified_jobs=3)],
                    labels=["wasteful", "cpu-wasteful"])
    assert (record["classified_jobs"], record["confirmed_jobs"]) == (40, 3)


def test_a_round_with_gpu_and_cpu_labels_judges_both_pooled_shares():
    record = _round([_cpu(run_id="R999")], labels=["wasteful", "cpu-wasteful"], median=0.1,
                    runs=5, cpu_median=0.1, cpu_runs=5)
    names = [one["check"] for one in record["checks"]]
    assert names[-2:] == ["pooled_share", "cpu_pooled_share"]
    assert _round_check(record, "pooled_share")["outcome"] == "pass"
    assert _round_check(record, "cpu_pooled_share")["outcome"] == "pass"
    assert record["judged_labels"] == ["cpu-wasteful", "wasteful"]


@pytest.mark.parametrize("labels", [None, ["wasteful"], ["gpu-wasteful"]])
def test_a_round_without_the_cpu_label_equals_the_round_without_the_cpu_keys(labels):
    full = _cpu(run_id="R999", judged_labels=["wasteful"])
    plain = _without(full, *[key for key in full if key.startswith("cpu_")])
    kept = _round([full], labels=labels, median=0.03, runs=7, cpu_median=0.1, cpu_runs=5)
    same = _round([plain], labels=labels, median=0.03, runs=7)
    kept.pop("decided_at"), same.pop("decided_at")
    assert kept == same
    assert "cpu_pooled_share" not in [one["check"] for one in kept["checks"]]
    assert "cpu_history_runs" not in kept


def test_cpu_pooled_history_pools_only_earlier_rounds_of_the_same_idle_count(tmp_path):
    rows = ([("gpu", 0, 1, 10)] * 5 + [("gpu", 1, 5, 10)] * 6 + [("gpu", None, 7, 10)] * 2)
    with contextlib.closing(_store(tmp_path, rows)) as db:
        assert round_gate.cpu_pooled_history(db, "R999", 0) == (pytest.approx(0.1), 5)
        assert round_gate.cpu_pooled_history(db, "R999", 1) == (pytest.approx(0.5), 6)
        assert round_gate.cpu_pooled_history(db, "R999", None) == (pytest.approx(0.7), 2)
        assert round_gate.cpu_pooled_history(db, "R999", 2) == (None, 0)
        assert round_gate.cpu_pooled_history(db, "R003", 0) == (pytest.approx(0.1), 3)


def test_cpu_pooled_history_is_empty_without_the_cpu_columns_or_a_store():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE sweep_health (run_id TEXT, classified_jobs INTEGER,"
               " qualified_jobs INTEGER)")
    db.execute("INSERT INTO sweep_health VALUES ('R000', 100, 3)")
    assert round_gate.cpu_pooled_history(db, "R999", 0) == (None, 0)
    db.close()
    assert round_gate.cpu_pooled_history(None, "R999", 0) == (None, 0)


@pytest.mark.parametrize("stored, runs, outcome", [
    (0, 5, "pass"),
    (1, 0, "unchecked"),
])
def test_the_round_gate_pools_only_history_of_the_same_idle_count(tmp_path, stored, runs, outcome):
    snapshot = _cpu(run_id="R999", cpu_idle_count=0)
    with contextlib.closing(_store(tmp_path, [("gpu", stored, 1, 10)] * 5)) as db:
        path = _write(tmp_path / "idle_gpu.health.json", snapshot)
        record = round_gate.gate([path], str(tmp_path / "idle.round.json"), db=db, labels=CPU)
    assert record["cpu_history_runs"] == runs
    assert _round_check(record, "cpu_pooled_share")["outcome"] == outcome
    if runs:
        assert record["cpu_history_median"] == pytest.approx(0.1)
    else:
        assert record["cpu_history_median"] is None
        assert _round_check(record, "cpu_pooled_share")["message"] == (
            "no CPU round history yet: 0 run(s) recorded, 5 needed")


def test_the_round_gate_does_not_pool_history_of_snapshots_with_different_idle_counts(tmp_path):
    snapshots = [_cpu(run_id="R999", partition="a", cpu_idle_count=0),
                 _cpu(run_id="R999", partition="b", cpu_idle_count=1)]
    with contextlib.closing(_store(tmp_path, [("a", 0, 1, 10)] * 6)) as db:
        paths = [_write(tmp_path / ("idle_%s.health.json" % one["partition"]), one)
                 for one in snapshots]
        record = round_gate.gate(paths, str(tmp_path / "idle.round.json"), db=db, labels=CPU)
    assert (record["cpu_history_median"], record["cpu_history_runs"]) == (None, 0)
    assert _round_check(record, "cpu_pooled_share")["outcome"] == "unchecked"
