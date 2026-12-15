import http.client
import json
import os
import pathlib
import re
import time

import pytest

from sgpu.sweep import (
    disruption,
    health_gate,
    kill_jobs,
    records,
    scheduler,
    settings,
    status_page,
    storage_health,
)
from sgpu.sweep.sweep import Evidence

from .conftest import judged_health, round_record


def _fresh(record, labels):
    """A re-measurement that passes on evidence fresh for the rest of the test."""
    return Evidence(int(time.time()), 3600)


def _health(**kw):
    base = dict(partition="kempner_h100", run_id="R1", swept_at=records.utcnow(),
                window="180m", slurm_jobs=100, classified_jobs=100, measured_jobs=100,
                no_data_jobs=0, wasteful_jobs=5, qualified_jobs=5, gpu_wasteful_jobs=0,
                gpu_qualified_jobs=0, either_qualified_jobs=5,
                power_units=100, zero_power_units=0, power_gpus=100, zero_power_gpus=0,
                identity_ok=True, coverage=0.99,
                window_end=int(time.time()), maint_reservations=[], reservation_ok=True,
                partition_nodes=50, disrupted_nodes=0, disruption_ok=True,
                nodes_now_ok=True, nodes_now_total=50, unhealthy_nodes_now=0,
                problem_nodes={}, slurm_ok=True, slurm_latency_s=0.2, sched_ok=True,
                sched_agent_queue=0, sched_last_cycle_us=200000, silent_nodes=[],
                silent_node_count=0, nodes_with_jobs=40, unexpanded_jobs=0)
    base.update(kw)
    return base


def _without(*keys, **kw):
    snapshot = _health(**kw)
    for key in keys:
        snapshot.pop(key, None)
    return snapshot


def _judged(**kw):
    """:func:`_health` as the gate writes it back when it judges it healthy."""
    snapshot = _health(healthy=True, reasons=[], notes=[], judged_labels=["wasteful"],
                       history_median=None, history_runs=0)
    snapshot.update(kw)
    return snapshot


def _bounds(**kw):
    return health_gate.HealthBounds(**kw)


def _config(tmp_path, monkeypatch, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    settings._CONFIG_CACHE.clear()
    return str(path)


def test_every_check_runs_and_all_of_them_are_reported():
    healthy, reasons, _ = health_gate.judge(
        _health(identity_ok=False, classified_jobs=60, measured_jobs=60, wasteful_jobs=40,
                qualified_jobs=40, either_qualified_jobs=40, coverage=0.1),
        _bounds())
    assert not healthy
    assert len(reasons) == 4
    assert reasons[0].startswith("squeue failed")


def test_a_check_is_added_by_writing_one_and_naming_it(monkeypatch):
    def _always_refuses(evidence):
        return health_gate._refuse("a new way the cluster was found to lie")

    monkeypatch.setattr(health_gate, "NAMED_CHECKS",
                        health_gate.NAMED_CHECKS + (("extra", "partition", _always_refuses),))
    healthy, reasons, _ = health_gate.judge(_health(), _bounds())
    assert not healthy and reasons == ["a new way the cluster was found to lie"]


def test_a_check_with_no_basis_is_a_note_and_never_a_pass():
    healthy, reasons, notes = health_gate.judge(
        _health(power_gpus=0, zero_power_gpus=0), _bounds())
    assert healthy and reasons == []
    assert any("liveness could not be checked" in note for note in notes)


def test_a_snapshot_without_per_gpu_power_counts_refuses():
    healthy, reasons, _ = health_gate.judge(_without("power_gpus", "zero_power_gpus"),
                                            _bounds())
    assert not healthy
    assert reasons == ["the snapshot has no per-GPU power counts, so it cannot be ruled out"]


def test_a_measurable_partition_is_healthy():
    healthy, reasons, _ = health_gate.judge(_health(), _bounds())
    assert healthy and reasons == []


def test_prometheus_missing_most_of_what_squeue_lists():
    healthy, reasons, _ = health_gate.judge(
        _health(slurm_jobs=71, classified_jobs=12, measured_jobs=12), _bounds())
    assert not healthy
    assert "12 of 71" in reasons[0]


def test_a_partition_of_dark_gpus_is_an_exporter_fault_not_idleness():
    healthy, reasons, _ = health_gate.judge(
        _health(power_gpus=7, zero_power_gpus=7), _bounds())
    assert not healthy and reasons[0].startswith("7 of 7 GPUs draw under 5 W")


def test_a_window_of_gaps_refuses():
    healthy, reasons, _ = health_gate.judge(_health(coverage=0.12), _bounds())
    assert not healthy and "expected samples" in reasons[0]


EARLIER, NOW = "2026-08-12T06:00:00Z", "2026-08-12T09:00:00Z"

STEM = "idle_kempner_h100"


def _observed(run_id, coverage, partition="kempner_h100"):
    return {"run_id": run_id, "partition": partition, "jobid": "1", "qualified": True,
            "verdict_metrics": [{"metric": "GPU%", "n": round(coverage * 180), "expected": 180}]}


def _gated(tmp_path, snapshot=None, loaded=(), unloaded=(), table=None, labels=None):
    for suffix, observations in ((".jsonl.last", loaded), (".jsonl", unloaded)):
        if observations:
            (tmp_path / (STEM + suffix)).write_text(
                "".join(json.dumps(one) + "\n" for one in observations))
    path = tmp_path / (STEM + ".health.json")
    path.write_text(json.dumps(snapshot or _health(run_id=NOW)))
    return health_gate.gate(str(path), table=table or {}, labels=labels)


def test_the_gate_judges_its_own_runs_coverage_not_the_one_loaded_before(tmp_path):
    health = _gated(tmp_path, loaded=[_observed(EARLIER, 1.0)], unloaded=[_observed(NOW, 0.1)])
    assert health["coverage"] == pytest.approx(0.1)
    assert health["healthy"] is False
    assert health["reasons"] == ["the confirmed jobs have 10% of their expected samples (needs "
                                 "50%); mostly gaps, and a gap reads as idle"]


def test_the_loaded_copy_of_its_own_run_is_judged(tmp_path):
    health = _gated(tmp_path, loaded=[_observed(NOW, 0.9)])
    assert health["coverage"] == pytest.approx(0.9) and health["healthy"] is True


def test_no_observations_of_its_own_run_refuse_rather_than_borrow_another_runs(tmp_path):
    health = _gated(tmp_path, loaded=[_observed(EARLIER, 1.0)])
    assert "coverage" not in health and health["healthy"] is False
    assert health["reasons"] == [
        "no observations of run %s were found in %s.jsonl.last or %s.jsonl, so its coverage "
        "cannot be judged; another run's never stands in for it" % (NOW, STEM, STEM)]


def test_observations_of_its_run_that_name_another_partition_refuse(tmp_path):
    health = _gated(tmp_path, unloaded=[_observed(NOW, 1.0, partition="kempner_rtx")])
    assert health["healthy"] is False
    assert health["reasons"][0] == (
        "the observations of run %s in %s.jsonl name partition kempner_rtx, not kempner_h100, "
        "so they cannot be judged with this snapshot" % (NOW, STEM))


def test_two_copies_of_its_run_that_differ_refuse(tmp_path):
    health = _gated(tmp_path, loaded=[_observed(NOW, 1.0)], unloaded=[_observed(NOW, 0.1)])
    assert "coverage" not in health and health["healthy"] is False
    assert "hold different observations of run %s" % NOW in health["reasons"][0]


def test_a_copy_of_its_run_that_cannot_be_looked_up_leaves_it_unjudged(tmp_path, capsys,
                                                                       stat_fails):
    for suffix, coverage in ((".jsonl.last", 1.0), (".jsonl", 0.1)):
        (tmp_path / (STEM + suffix)).write_text(json.dumps(_observed(NOW, coverage)) + "\n")
    stat_fails(tmp_path / (STEM + ".jsonl"))
    path = tmp_path / (STEM + ".health.json")
    path.write_text(json.dumps(_health(run_id=NOW)))
    assert health_gate.main([str(path)]) == 1
    printed = capsys.readouterr().err
    assert "was not judged" in printed and "Input/output error" in printed
    assert "healthy" not in json.loads(path.read_text())


def _gated_with_store(tmp_path, store):
    (tmp_path / (STEM + ".jsonl")).write_text(json.dumps(_observed(NOW, 1.0)) + "\n")
    path = tmp_path / (STEM + ".health.json")
    path.write_text(json.dumps(_health(run_id=NOW)))
    assert health_gate.main([str(path), "--db", str(store)]) == 0
    return json.loads(path.read_text())


HISTORY_UNREAD = "could not be read for this partition's earlier runs"


def test_a_store_that_cannot_be_looked_up_refuses_rather_than_holding_no_history(tmp_path,
                                                                                stat_fails):
    store = tmp_path / "idle.sqlite3"
    stat_fails(store)
    health = _gated_with_store(tmp_path, store)
    assert health["healthy"] is False
    assert HISTORY_UNREAD in health["reasons"][0] and "Input/output error" in health["reasons"][0]


def test_a_store_that_cannot_be_opened_refuses_rather_than_holding_no_history(tmp_path,
                                                                             empty_store):
    if os.geteuid() == 0:
        pytest.skip("root opens a file whatever its mode")
    store = tmp_path / "idle.sqlite3"
    store.chmod(0)
    health = _gated_with_store(tmp_path, store)
    assert health["healthy"] is False and HISTORY_UNREAD in health["reasons"][0]


def test_a_store_that_is_not_a_database_refuses_rather_than_holding_no_history(tmp_path):
    store = tmp_path / "idle.sqlite3"
    store.write_text("not a database")
    health = _gated_with_store(tmp_path, store)
    assert health["healthy"] is False
    assert HISTORY_UNREAD in health["reasons"][0] and "not a database" in health["reasons"][0]


@pytest.mark.parametrize("made", [None, b""], ids=["absent", "empty"])
def test_a_store_that_is_absent_or_holds_no_runs_is_no_history(tmp_path, made):
    store = tmp_path / "idle.sqlite3"
    if made is not None:
        store.write_bytes(made)
    health = _gated_with_store(tmp_path, store)
    assert health["healthy"] is True
    assert any("no history yet" in note for note in health["notes"])


def test_a_sweep_with_nothing_wasteful_takes_no_coverage_from_another_run(tmp_path):
    snapshot = _health(run_id=NOW, wasteful_jobs=0, gpu_wasteful_jobs=0, qualified_jobs=0,
                       either_qualified_jobs=0)
    health = _gated(tmp_path, snapshot, loaded=[_observed(EARLIER, 0.1)])
    assert "coverage" not in health and health["healthy"] is True
    assert "no coverage figure in the snapshot" in health["notes"]


def _gpu_observed(n, expected=181):
    return {"run_id": NOW, "partition": "kempner_h100", "jobid": "2", "qualified": False,
            "gpu_qualified": True,
            "verdict_metrics": [{"metric": "GPU%", "n": n, "expected": expected}]}


GPU_ONLY = dict(qualified_jobs=0, gpu_wasteful_jobs=1, gpu_qualified_jobs=1,
                either_qualified_jobs=1)

STRICT = {"health": {"min_coverage": 1.0}}

GPU_ROUNDS = pytest.mark.parametrize("labels", [["gpu-wasteful"], ["wasteful", "gpu-wasteful"]],
                                     ids=["gpu-only", "both"])


@GPU_ROUNDS
def test_a_round_on_gpu_wasteful_judges_the_coverage_of_its_gpu_confirmed_jobs(tmp_path, labels):
    health = _gated(tmp_path, _health(run_id=NOW, **GPU_ONLY), unloaded=[_gpu_observed(180)],
                    table=STRICT, labels=labels)
    assert health["coverage"] == pytest.approx(180 / 181)
    assert health["healthy"] is False
    assert health["reasons"] == ["the confirmed jobs have 99% of their expected samples (needs "
                                 "100%); mostly gaps, and a gap reads as idle"]


@GPU_ROUNDS
def test_a_gpu_confirmed_job_with_every_expected_sample_passes(tmp_path, labels):
    health = _gated(tmp_path, _health(run_id=NOW, **GPU_ONLY), unloaded=[_gpu_observed(181)],
                    table=STRICT, labels=labels)
    assert health["coverage"] == pytest.approx(1.0) and health["healthy"] is True


@GPU_ROUNDS
@pytest.mark.parametrize("rows", [[], [{"metric": "GPU%", "n": 180, "expected": 0}]],
                         ids=["no-rows", "nothing-expected"])
def test_confirmed_jobs_whose_observations_give_no_coverage_refuse(tmp_path, labels, rows):
    observed = dict(_gpu_observed(180), verdict_metrics=rows)
    health = _gated(tmp_path, _health(run_id=NOW, **GPU_ONLY), unloaded=[observed],
                    labels=labels)
    assert health["coverage"] is None and health["healthy"] is False
    assert health["reasons"] == ["the observations of the confirmed jobs give no expected sample "
                                 "counts, so their coverage cannot be judged; a gap reads as "
                                 "idle"]


def test_a_round_on_wasteful_alone_does_not_judge_gpu_only_jobs_it_will_not_act_on(tmp_path):
    health = _gated(tmp_path, _health(run_id=NOW, **GPU_ONLY), unloaded=[_gpu_observed(18)],
                    table=STRICT)
    assert health["coverage"] is None and health["healthy"] is True
    assert "no coverage figure in the snapshot" in health["notes"]


@GPU_ROUNDS
def test_a_quiet_partition_is_still_a_coverage_note_on_a_gpu_round(tmp_path, labels):
    snapshot = _health(run_id=NOW, wasteful_jobs=0, gpu_wasteful_jobs=0, qualified_jobs=0,
                       gpu_qualified_jobs=0, either_qualified_jobs=0)
    health = _gated(tmp_path, snapshot, loaded=[dict(_gpu_observed(18), run_id=EARLIER)],
                    labels=labels)
    assert "coverage" not in health and health["healthy"] is True
    assert "no coverage figure in the snapshot" in health["notes"]


BOTH = ["wasteful", "gpu-wasteful"]


@pytest.mark.parametrize("labels, counter", [
    (None, "qualified_jobs"), (["wasteful"], "qualified_jobs"),
    (["gpu-wasteful"], "gpu_qualified_jobs"), (BOTH, "either_qualified_jobs"),
    (["gpu-wasteful", "wasteful"], "either_qualified_jobs")])
def test_the_confirmed_count_is_of_the_jobs_the_labels_act_on(labels, counter):
    assert health_gate.counter_for(labels) == counter


@pytest.mark.parametrize("labels, healthy", [(["wasteful"], True), (["gpu-wasteful"], True),
                                             (BOTH, False)], ids=["wasteful", "gpu", "both"])
def test_a_round_on_both_labels_bounds_the_share_confirmed_under_either(labels, healthy):
    snapshot = _health(wasteful_jobs=30, gpu_wasteful_jobs=30, qualified_jobs=30,
                       gpu_qualified_jobs=30, either_qualified_jobs=60)
    got, reasons, _ = health_gate.judge(snapshot, _bounds(), labels=labels)
    assert got is healthy
    assert reasons == ([] if healthy else
                       ["60 of 100 jobs confirmed wasteful (60%, allowed 50% here)"])


def test_a_snapshot_without_the_count_the_round_acts_on_refuses():
    healthy, reasons, _ = health_gate.judge(_without("either_qualified_jobs"), _bounds(),
                                            labels=BOTH)
    assert not healthy
    assert reasons == ["the snapshot has no count of the jobs confirmed wasteful or "
                       "gpu-wasteful, so it cannot be ruled out"]


def _history(db, partition, run_id, swept_at, observed):
    db.execute("INSERT INTO sweep_health (run_id, partition, swept_at, classified_jobs,"
               " qualified_jobs, gpu_qualified_jobs) VALUES (?, ?, ?, 10, ?, ?)",
               (run_id, partition, swept_at, sum(q for q, _ in observed),
                sum(g for _, g in observed)))
    db.executemany("INSERT INTO job_observations (run_id, partition, jobid, label, qualified,"
                   " gpu_qualified, observed_at) VALUES (?, ?, ?, 'wasteful', ?, ?, ?)",
                   [(run_id, partition, str(index), q, g, run_id)
                    for index, (q, g) in enumerate(observed)])


def test_the_history_of_a_round_on_both_labels_counts_either_in_the_stored_observations(
        empty_store):
    _history(empty_store, "kempner_h100", "R1", "2026-11-01T00:00:00Z",
             [(1, 1), (0, 1), (1, 0), (0, 0)])
    _history(empty_store, "kempner_h100", "R2", "2026-11-02T00:00:00Z", [(0, 1)])
    _history(empty_store, "kempner_h100", "R3", "2026-11-03T00:00:00Z", [])
    _history(empty_store, "kempner_rtx", "R2", "2026-11-02T00:00:00Z", [(1, 1)] * 9)
    assert health_gate.history_median(empty_store, "kempner_h100",
                                      health_gate.EITHER_CONFIRMED_COUNTER) == (
        pytest.approx(0.1), 3)
    assert health_gate.history_median(empty_store, "kempner_h100",
                                      health_gate.GPU_CONFIRMED_COUNTER) == (
        pytest.approx(0.1), 3)
    _history(empty_store, "kempner_h100", "R4", "2026-11-04T00:00:00Z", [(1, 0)] * 4)
    assert health_gate.history_median(empty_store, "kempner_h100",
                                      health_gate.EITHER_CONFIRMED_COUNTER) == (
        pytest.approx(0.2), 4)


def test_squeue_failing_during_the_sweep_refuses():
    healthy, reasons, _ = health_gate.judge(_health(identity_ok=False), _bounds())
    assert not healthy and "never_kill" in reasons[0]


def test_the_same_86_percent_is_healthy_on_rtx_and_not_on_h100():
    rtx = _health(partition="kempner_rtx", slurm_jobs=7, classified_jobs=7,
                  measured_jobs=7, power_units=7, wasteful_jobs=6, qualified_jobs=6,
                  either_qualified_jobs=6)
    assert health_gate.judge(rtx, _bounds(max_confirmed_share=0.95))[0] is True

    h100 = dict(rtx, partition="kempner_h100")
    healthy, reasons, _ = health_gate.judge(h100, _bounds(max_confirmed_share=0.25))
    assert not healthy and "86%" in reasons[0] and "25%" in reasons[0]


def test_the_bounds_come_from_the_partitions_own_table(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, """
[health]
max_confirmed_share = 0.50
[health.kempner_rtx]
max_confirmed_share = 0.95
[health.kempner_h100]
max_confirmed_share = 0.25
""")
    assert health_gate.bounds_for("kempner_rtx").max_confirmed_share == 0.95
    assert health_gate.bounds_for("kempner_h100").max_confirmed_share == 0.25
    assert health_gate.bounds_for("kempner_eng").max_confirmed_share == 0.50
    assert health_gate.bounds_for("kempner_rtx").min_series_ratio == 0.80


def test_a_mistyped_key_inside_a_partition_table_is_refused(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch,
            "[health.kempner_rtx]\nmax_confirmd_share = 0.95\n")
    with pytest.raises(settings.ConfigError) as caught:
        health_gate.bounds_for("kempner_rtx")
    assert "[health.kempner_rtx]" in str(caught.value)
    assert "max_confirmed_share" in str(caught.value)


NAN, INF = float("nan"), float("inf")

SHARE, SECONDS, SWITCH = "a share from 0 to 1", "a number of seconds above 0", "true or false"

BAD_BOUNDS = (
    [(key, value, SHARE) for key in health_gate.SHARES
     for value in (NAN, INF, -0.01, 1.01, "0.5", True)]
    + [(key, value, SECONDS) for key in health_gate.SECONDS
       for value in (NAN, INF, 0, -1, "10", True)]
    + [(key, value, SWITCH) for key in health_gate.SWITCHES for value in ("false", 0, 1)]
    + [("max_history_jump", value, "a factor of 1 or more") for value in (NAN, INF, 0.99, "3")]
    + [("min_history_runs", value, "a whole number from 1 to 20")
       for value in (0, 21, 5.0, "5", True)]
    + [("max_agent_queue", value, "a whole number, 0 or more")
       for value in (-1, 2.5, "1000", True)]
    + [("maint_grace", value, 'a duration such as "60m"')
       for value in ("soon", "60", 60, "", "1e308d", "99999999999999999999d")]
    + [("max_evidence_age", value, 'a duration above 0 such as "6h"')
       for value in ("0m", "soon", 30, "1e308d", "99999999999999999999d")]
    + [("storage_script", value, "a string")
       for value in (False, True, 0, 1, 1.5, None, [], ["check.sh"])]
)


@pytest.mark.parametrize("key,value,what", BAD_BOUNDS)
def test_a_bound_that_is_not_finite_in_range_and_of_its_type_is_refused(key, value, what):
    with pytest.raises(settings.ConfigError) as raised:
        _bounds(**{key: value})
    assert str(raised.value) == "%s must be %s, not %r" % (key, what, value)


GOOD_BOUNDS = (
    [(key, value) for key in health_gate.SHARES for value in (0, 0.5, 1, 1.0)]
    + [(key, value) for key in health_gate.SECONDS for value in (0.001, 1, 86400.0)]
    + [(key, value) for key in health_gate.SWITCHES for value in (True, False)]
    + [("max_history_jump", value) for value in (1, 1.0, 50.0)]
    + [("min_history_runs", value) for value in (1, 20)]
    + [("max_agent_queue", value) for value in (0, 1_000_000)]
    + [("maint_grace", value) for value in ("0m", "60m", "2h")]
    + [("max_evidence_age", value) for value in ("", "1s", "12h")]
    + [("storage_script", value) for value in ("", "check.sh", "/opt/site/check.sh")]
)


@pytest.mark.parametrize("key,value", GOOD_BOUNDS)
def test_a_bound_at_the_edge_of_its_range_is_kept(key, value):
    assert getattr(_bounds(**{key: value}), key) == value


@pytest.mark.parametrize("key,value,what", [
    ("timeout_s", value, SECONDS) for value in (0, -5, NAN, INF, "10", True)
] + [("required", value, SWITCH) for value in ("false", 1)])
def test_a_status_page_bound_out_of_its_range_is_refused(key, value, what):
    with pytest.raises(settings.ConfigError) as raised:
        status_page.StatusBounds(**{key: value})
    assert str(raised.value) == "%s must be %s, not %r" % (key, what, value)


def test_a_status_page_timeout_above_zero_is_kept():
    assert status_page.StatusBounds(timeout_s=0.5).timeout_s == 0.5


@pytest.mark.parametrize("text,said", [
    ("[health]\nmin_series_ratio = nan\n",
     "[health] min_series_ratio must be a share from 0 to 1, not nan"),
    ("[health.kempner_rtx]\nmax_confirmed_share = 1.5\n",
     "[health.kempner_rtx] max_confirmed_share must be a share from 0 to 1, not 1.5"),
    ("[health]\nstorage_timeout_s = -inf\n",
     "[health] storage_timeout_s must be a number of seconds above 0, not -inf"),
    ("[health.status]\ntimeout_s = 0\n",
     "[health.status] timeout_s must be a number of seconds above 0, not 0"),
])
def test_a_refused_bound_names_its_table_and_key(tmp_path, monkeypatch, text, said):
    _config(tmp_path, monkeypatch, text)
    with pytest.raises(settings.ConfigError) as raised:
        health_gate.bounds_for("kempner_rtx")
    assert str(raised.value) == said


def test_a_nan_bound_leaves_a_thin_sweep_unjudged_and_the_kill_stage_refuses_it(tmp_path):
    path = tmp_path / "idle_gpu.health.json"
    path.write_text(json.dumps(_health(slurm_jobs=20, measured_jobs=1, classified_jobs=1)))
    with pytest.raises(settings.ConfigError, match="min_series_ratio must be a share"):
        health_gate.gate(str(path), table={"health": {"min_series_ratio": NAN}})
    snapshot = json.loads(path.read_text())
    assert "healthy" not in snapshot
    assert "never judged" in kill_jobs.health_block(snapshot)


def test_the_per_partition_cap_follows_the_same_form(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "[kill]\nmax_kills = 20\n[kill.kempner_rtx]\n"
                                   "max_kills = 7\n")
    assert kill_jobs.per_partition_cap("kempner_rtx") == 7
    assert kill_jobs.per_partition_cap("kempner_h100") == 20


def test_too_little_history_is_a_note_not_a_pass():
    healthy, reasons, notes = health_gate.judge(_health(), _bounds(), median=None, runs=0)
    assert healthy and reasons == []
    assert any("no history yet" in note for note in notes)


def test_history_refuses_a_jump_against_the_partitions_own_median():
    healthy, reasons, _ = health_gate.judge(
        _health(wasteful_jobs=74, qualified_jobs=74, either_qualified_jobs=74,
                classified_jobs=100), _bounds(max_confirmed_share=0.95),
        median=0.06, runs=10)
    assert not healthy and "median" in reasons[0]


def test_history_allows_a_partition_that_is_always_mostly_idle():
    rtx = _health(partition="kempner_rtx", classified_jobs=7, wasteful_jobs=6, qualified_jobs=6,
                  either_qualified_jobs=6, slurm_jobs=7, measured_jobs=7, power_units=7)
    healthy, reasons, _ = health_gate.judge(rtx, _bounds(max_confirmed_share=0.95),
                                            median=0.83, runs=10)
    assert healthy and reasons == []


def test_nothing_classified_is_a_note_rather_than_a_division_by_zero():
    healthy, _, notes = health_gate.judge(
        _health(slurm_jobs=0, classified_jobs=0, measured_jobs=0, power_units=0,
                wasteful_jobs=0, qualified_jobs=0, either_qualified_jobs=0, coverage=None),
        _bounds())
    assert healthy
    assert len(notes) >= 3


def test_confirmed_jobs_among_none_classified_are_refused_when_judged_again():
    snapshot = judged_health(classified_jobs=0)
    reasons = ["the snapshot is malformed: measured_jobs is 10, more than classified_jobs (0)",
               "the snapshot is malformed: either_qualified_jobs is 1, more than "
               "classified_jobs (0)"]
    assert health_gate.judged_again(snapshot, _bounds()) == reasons
    assert health_gate.judge(snapshot, _bounds()) == (False, reasons, [])
    assert kill_jobs.health_block(snapshot, run_id="R1") == (
        kill_jobs.CHECKED_AGAIN % "; ".join(reasons))


AT_ODDS = [
    (dict(measured_jobs=11), "measured_jobs is 11, more than classified_jobs (10)"),
    (dict(wasteful_jobs=11), "wasteful_jobs is 11, more than measured_jobs (10)"),
    (dict(gpu_wasteful_jobs=11), "gpu_wasteful_jobs is 11, more than classified_jobs (10)"),
    (dict(qualified_jobs=2, either_qualified_jobs=2),
     "qualified_jobs is 2, more than wasteful_jobs (1)"),
    (dict(gpu_qualified_jobs=1), "gpu_qualified_jobs is 1, more than gpu_wasteful_jobs (0)"),
    (dict(either_qualified_jobs=0), "qualified_jobs is 1, more than either_qualified_jobs (0)"),
    (dict(gpu_wasteful_jobs=2, gpu_qualified_jobs=2),
     "gpu_qualified_jobs is 2, more than either_qualified_jobs (1)"),
    (dict(either_qualified_jobs=2),
     "either_qualified_jobs is 2, more than qualified_jobs and gpu_qualified_jobs together (1)"),
    (dict(wasteful_jobs=10, qualified_jobs=10, gpu_wasteful_jobs=10, gpu_qualified_jobs=10,
          either_qualified_jobs=11), "either_qualified_jobs is 11, more than classified_jobs (10)"),
    (dict(zero_power_gpus=11), "zero_power_gpus is 11, more than power_gpus (10)"),
    (dict(disrupted_nodes=51), "disrupted_nodes is 51, more than partition_nodes (50)"),
    (dict(nodes_now_total=1, unhealthy_nodes_now=2,
          problem_nodes={"n1": ["state down"], "n2": ["state down"]}),
     "unhealthy_nodes_now is 2, more than nodes_now_total (1)"),
    (dict(nodes_with_jobs=1, silent_node_count=2, silent_nodes=["n1", "n2"]),
     "silent_node_count is 2, more than nodes_with_jobs (1)"),
    (dict(unexpanded_jobs=11), "unexpanded_jobs is 11, more than slurm_jobs (10)"),
    (dict(problem_nodes={"n1": ["state down"]}),
     "unhealthy_nodes_now is 0, but problem_nodes names 1 node(s)"),
    (dict(silent_nodes=["n1"]), "silent_node_count is 0, but silent_nodes names 1 node(s)"),
    (dict(history_runs=21, history_median=0.1),
     "history_runs is 21, more than the 20 runs the gate reads"),
    (dict(history_runs=5), "history_median is null while history_runs is 5; the gate writes a "
                           "median exactly when it read a run"),
    (dict(history_median=0.1), "history_median is 0.1 while history_runs is 0; the gate writes "
                               "a median exactly when it read a run"),
]


@pytest.mark.parametrize("over,said", AT_ODDS, ids=[
    "measured", "wasteful", "gpu-wasteful", "qualified", "gpu-qualified", "qualified-either",
    "gpu-qualified-either", "either-sum", "either-classified", "dark-gpus", "disrupted",
    "unhealthy", "silent", "unexpanded", "problem-nodes", "silent-nodes", "history-runs",
    "history-no-median", "history-no-runs"])
def test_counts_that_contradict_each_other_refuse_the_snapshot(over, said):
    snapshot = judged_health(**over)
    reason = "the snapshot is malformed: " + said
    assert health_gate.malformed(snapshot) == [reason]
    assert health_gate.judge(snapshot, _bounds()) == (False, [reason], [])
    assert health_gate.judged_again(snapshot, _bounds()) == [reason]


def test_an_empty_partition_holds_its_counts_in_step_and_is_judged_healthy():
    empty = judged_health(slurm_jobs=0, classified_jobs=0, measured_jobs=0, power_units=0,
                          power_gpus=0, wasteful_jobs=0, qualified_jobs=0,
                          either_qualified_jobs=0, nodes_with_jobs=0)
    del empty["coverage"]
    assert health_gate.malformed(empty) == []
    assert health_gate.judged_again(empty, _bounds()) == []
    assert kill_jobs.health_block(empty, run_id="R1") is None


def test_execute_refuses_without_a_snapshot():
    assert "no health snapshot" in kill_jobs.health_block(None)


def test_execute_refuses_an_unjudged_snapshot():
    assert "never judged" in kill_jobs.health_block(_health())


def test_a_healthy_snapshot_does_not_block():
    assert kill_jobs.health_block(_judged()) is None


def _hours_ago(hours):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",
                         time.gmtime(time.time() - hours * 3600))


def test_a_stale_snapshot_blocks_even_though_it_says_healthy():
    blocked = kill_jobs.health_block(
        dict(_health(), healthy=True, swept_at=_hours_ago(4)))
    assert blocked is not None
    assert "4h" in blocked and "180m window it judged" in blocked


def test_a_snapshot_inside_the_bound_is_still_actionable():
    assert kill_jobs.health_block(_judged(swept_at=_hours_ago(2))) is None


def test_the_bound_is_the_window_the_sweep_judged():
    tight = _judged(window="30m", swept_at=_hours_ago(2))
    assert "30m window it judged" in kill_jobs.health_block(tight)
    assert kill_jobs.health_block(dict(tight, swept_at=_hours_ago(0))) is None

    loose = _judged(window="12h", swept_at=_hours_ago(6))
    assert kill_jobs.health_block(loose) is None


def test_an_explicit_bound_still_wins_over_the_window(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "[health]\nmax_evidence_age = '30m'\n")
    blocked = kill_jobs.health_block(
        dict(_health(), healthy=True, window="180m", swept_at=_hours_ago(1)))
    assert "max_evidence_age of 30m" in blocked


def test_a_snapshot_that_cannot_say_what_window_it_judged_is_refused():
    nameless = {k: v for k, v in _health().items() if k != "window"}
    blocked = kill_jobs.health_block(dict(nameless, healthy=True))
    assert blocked is not None and "what window it judged" in blocked


def test_a_snapshot_that_cannot_say_when_it_ran_is_refused():
    absent = {k: v for k, v in _health().items() if k != "swept_at"}
    blocked = kill_jobs.health_block(dict(absent, healthy=True))
    assert blocked is not None and "when it ran" in blocked
    for written in ("", "yesterday"):
        assert kill_jobs.health_block(dict(_health(), swept_at=written, healthy=True)) == (
            "the health snapshot reads healthy but fails the gate's checks now: the snapshot is "
            'malformed: swept_at is "%s", not a UTC time such as "2026-11-11T12:00:00Z"' % written)


def test_the_age_bound_is_per_partition(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, "[health]\nmax_evidence_age = '1h'\n"
                                   "[health.kempner_rtx]\nmax_evidence_age = '12h'\n")
    stale = _judged(swept_at=_hours_ago(4))
    assert kill_jobs.health_block(stale) is not None
    assert kill_jobs.health_block(dict(stale, partition="kempner_rtx")) is None


def test_the_override_covers_the_age_too():
    assert kill_jobs.health_block(
        dict(_health(), healthy=True, swept_at=_hours_ago(48)), skip=True) is None


def test_age_of_reads_utc_and_not_local_time():
    assert records.age_of(records.utcnow()) < 2
    assert 3590 < records.age_of(_hours_ago(1)) < 3610
    assert records.age_of("not an instant") is None


def test_the_override_is_an_argument_and_the_environment_cannot_set_it(monkeypatch):
    monkeypatch.setenv("SGPU_SWEEP_SKIP_HEALTH", "1")
    assert "no health snapshot" in kill_jobs.health_block(None)
    assert kill_jobs.health_block(None, skip=True) is None


@pytest.mark.usefixtures("cancels_jobs")
def test_a_blocked_round_records_every_job_rather_than_dropping_them():
    records = [{"jobid": "1", "qualified": True, "partition": "gpu", "user": "alice"},
               {"jobid": "2", "qualified": True, "partition": "gpu", "user": "bob"}]
    decisions = kill_jobs.decide(records, spare=[], execute=True,
                                 blocked="health gate refused: exporters are dark")
    assert [d.status for d in decisions] == ["skipped", "skipped"]
    assert "exporters are dark" in decisions[0].detail


class _NoScheduler:
    def __getattr__(self, name):
        raise AssertionError("a blocked round reached Slurm through %s" % name)


@pytest.mark.usefixtures("cancels_jobs")
def test_a_blocked_round_never_reaches_slurm():
    decisions = kill_jobs.decide([{"jobid": "1", "qualified": True, "partition": "gpu"}],
                                 spare=[], execute=True, blocked="refused",
                                 scheduler=_NoScheduler())
    assert [d.status for d in decisions] == ["skipped"]
    assert decisions[0].outcome == "skipped"


def test_a_dry_run_is_not_blocked():
    decisions = kill_jobs.decide([{"jobid": "1", "qualified": True, "partition": "gpu"}],
                                 spare=[], execute=False, blocked="refused")
    assert decisions[0].status == "planned"


class _Unanswered:
    cancelled = []

    def jobs(self, jobids):
        return None

    def cancel(self, job):
        self.cancelled.append(job)


MAINTENANCE_UNKNOWN = ("the snapshot does not say which window it judged, so a maintenance "
                       "window could not be ruled out")


@pytest.mark.parametrize("missing", ["window_end", "window"])
def test_a_snapshot_that_does_not_name_its_window_cannot_rule_out_maintenance(missing):
    assert health_gate.judge(_health(), _bounds())[0]
    healthy, reasons, _notes = health_gate.judge(_without(missing), _bounds())
    assert (healthy, reasons) == (False, [MAINTENANCE_UNKNOWN])


class _Slurm:
    """Lists every job asked about as the observation saw it, and records cancellations."""

    def __init__(self):
        self.asked, self.cancelled = [], []

    def jobs(self, jobids):
        wanted = list(jobids)
        self.asked.append(wanted)
        return {j: scheduler.JobNow(jobid=j, states=("RUNNING",), user="alice", account="lab",
                                    partition="kempner_h100", start=1_790_000_000, nodes=1,
                                    nodelist="n1", gpus=1) for j in wanted}

    def cancel(self, job):
        self.cancelled.append(job.target)
        return scheduler.Cancelled("confirmed", "canceled %s; now CANCELLED" % job.target)


def _decided_under(tmp_path, monkeypatch, snapshot, slurm_says=None, recheck=None):
    """Job 1's kill decisions, executing, under ``snapshot`` as the health gate judges it.

    ``slurm_says`` maps sinfo and scontrol to their answers about the nodes, read through
    the node check itself; without it every node is healthy.
    """
    _config(tmp_path, monkeypatch, '[kill.only]\npartitions = ["kempner_h100"]\n')
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    if slurm_says is None:
        monkeypatch.setattr(kill_jobs.disruption, "node_states",
                            lambda *a, **k: disruption.NodeStates({}, frozenset(("n1",)), True))
    else:
        monkeypatch.setattr(kill_jobs.disruption, "run_capture",
                            lambda cmd, *a, **k: slurm_says[cmd[0]])
    healthy, reasons, notes = health_gate.judge(snapshot, _bounds())
    snapshot.update(healthy=healthy, reasons=reasons, notes=notes, judged_labels=["wasteful"],
                    history_median=None, history_runs=0)
    slurm = _Slurm()
    record = {"jobid": "1", "qualified": True, "partition": "kempner_h100", "user": "alice",
              "account": "lab", "run_id": "R1", "start_s": 1_790_000_000, "gpus_alloc": 1,
              "nodes": 1}
    _status, written = kill_jobs.decide_records(
        [record], snapshot, str(tmp_path), execute=True, scheduler=slurm,
        recheck=recheck or _fresh, store=str(tmp_path / "idle.sqlite3"),
        verdict=round_record())
    return slurm, [(row["status"], row["outcome"], row["detail"])
                   for row in records.read_jsonl(written)]


def _slurm_time(epoch):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch))


@pytest.mark.usefixtures("cancels_jobs")
@pytest.mark.parametrize("restarted_ago, canceled", [(60, False), (30 * 86400, True)],
                         ids=["after-the-snapshot", "long-before-the-window"])
def test_a_slurmd_restart_during_the_kill_round_keeps_its_job_from_being_canceled(
        tmp_path, monkeypatch, restarted_ago, canceled):
    now = int(time.time())
    booted = _slurm_time(now - 40 * 86400)
    node = "NodeName=n1 State=MIXED BootTime=%s SlurmdStartTime=%s\n"
    says = {"sinfo": "n1|mix|none\n", "scontrol": node % (booted, booted)}

    def recheck(record, labels):
        says["scontrol"] = node % (booted, _slurm_time(now - restarted_ago))
        return _fresh(record, labels)

    slurm, rows = _decided_under(
        tmp_path, monkeypatch, _health(swept_at=records.utcnow(now - 600), window_end=now - 600),
        slurm_says=says, recheck=recheck)
    if canceled:
        assert slurm.cancelled == ["1"]
        return
    assert slurm.cancelled == []
    assert rows == [("failed", "attempted", kill_jobs.INTENT % "1"),
                    ("skipped", "skipped",
                     "runs on a node with a problem: n1 (SlurmdStartTime %s); the job may be "
                     "stalled by the node, not idle" % _slurm_time(now - restarted_ago))]


@pytest.mark.usefixtures("cancels_jobs")
@pytest.mark.parametrize("skip", [False, True], ids=["judged", "gate-skipped"])
@pytest.mark.parametrize("missing", ["swept_at", "window"])
def test_a_snapshot_that_does_not_say_when_its_window_began_cancels_nothing(tmp_path,
                                                                           monkeypatch,
                                                                           missing, skip):
    _config(tmp_path, monkeypatch, '[kill.only]\npartitions = ["kempner_h100"]\n')
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    slurm = _Slurm()
    record = {"jobid": "1", "qualified": True, "partition": "kempner_h100", "user": "alice",
              "account": "lab", "run_id": "R1", "start_s": 1_790_000_000, "gpus_alloc": 1,
              "nodes": 1}
    snapshot = _judged()
    del snapshot[missing]
    _status, written = kill_jobs.decide_records(
        [record], snapshot, str(tmp_path), execute=True, stale_ok=True, skip_health=skip,
        scheduler=slurm, recheck=lambda record, labels: None,
        store=str(tmp_path / "idle.sqlite3"))
    said = ("%s; %s" % (kill_jobs.GATE_SKIPPED, kill_jobs.RESTARTS_UNKNOWN) if skip else
            kill_jobs.CHECKED_AGAIN % ("the snapshot has no %s, which the gate's checks read, "
                                       "so it cannot be judged again" % missing))
    assert [(row["status"], row["detail"]) for row in records.read_jsonl(written)] == [
        ("skipped", said)]
    assert slurm.asked == [] and slurm.cancelled == []


def test_the_restart_cutoff_is_the_start_of_the_window_the_sweep_judged():
    assert kill_jobs.restart_cutoff({"swept_at": "2026-11-10T12:00:00Z", "window": "180m"}) == (
        records.epoch_of("2026-11-10T09:00:00Z"))
    for broken in (None, {}, {"swept_at": "2026-11-10T12:00:00Z", "window": "3 hours"},
                   {"swept_at": "yesterday", "window": "180m"}):
        assert kill_jobs.restart_cutoff(broken) is None


@pytest.mark.usefixtures("cancels_jobs")
def test_a_candidate_under_a_complete_snapshot_is_canceled(tmp_path, monkeypatch):
    slurm, rows = _decided_under(tmp_path, monkeypatch, _health())
    assert slurm.cancelled == ["1"]
    assert [row[:2] for row in rows] == [("failed", "attempted"), ("done", "confirmed")]


@pytest.mark.usefixtures("cancels_jobs")
@pytest.mark.parametrize("missing", ["window_end", "window"])
def test_a_snapshot_that_does_not_name_its_window_refuses_every_cancellation(tmp_path,
                                                                             monkeypatch,
                                                                             missing):
    slurm, rows = _decided_under(tmp_path, monkeypatch, _without(missing))
    assert rows == [("skipped", "skipped", "health gate refused: " + MAINTENANCE_UNKNOWN)]
    assert slurm.cancelled == [] and slurm.asked == []


SNAPSHOT_FLAGS = ("measured_ok", "identity_ok", "reservation_ok", "disruption_ok",
                  "nodes_now_ok", "slurm_ok", "sched_ok")

SNAPSHOT_COUNTS = ("slurm_jobs", "classified_jobs", "measured_jobs", "power_gpus",
                   "zero_power_gpus", "wasteful_jobs", "gpu_wasteful_jobs", "qualified_jobs",
                   "gpu_qualified_jobs", "either_qualified_jobs", "partition_nodes",
                   "disrupted_nodes", "nodes_now_total", "unhealthy_nodes_now",
                   "nodes_with_jobs", "silent_node_count", "unexpanded_jobs", "history_runs")

SNAPSHOT_NULLABLE_COUNTS = ("window_end", "sched_agent_queue", "sched_last_cycle_us")

SNAPSHOT_FIGURES = ("coverage", "slurm_latency_s", "history_median")


def _malformed(key, value, what):
    return "the snapshot is malformed: %s is %s, not %s" % (key, json.dumps(value), what)


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None, [], [True], {"ok": True}],
                         ids=["text-false", "text-true", "zero", "one", "null", "list",
                              "list-of-true", "object"])
@pytest.mark.parametrize("key", SNAPSHOT_FLAGS)
def test_a_flag_that_is_not_true_or_false_refuses_the_snapshot(key, value):
    assert health_gate.judge(_health(**{key: value}), _bounds()) == (
        False, [_malformed(key, value, "true or false")], [])


@pytest.mark.parametrize("value", ["5", "0", True, False, None, [], [5], -1, 1.5, 5.0, NAN],
                         ids=["text", "text-zero", "true", "false", "null", "list",
                              "list-of-five", "negative", "fraction", "float", "nan"])
@pytest.mark.parametrize("key", SNAPSHOT_COUNTS)
def test_a_count_that_is_not_a_whole_number_refuses_the_snapshot(key, value):
    assert health_gate.judge(_health(**{key: value}), _bounds()) == (
        False, [_malformed(key, value, "a whole number, 0 or more")], [])


@pytest.mark.parametrize("value", ["5", True, False, [], -1, 1.5, NAN],
                         ids=["text", "true", "false", "list", "negative", "fraction", "nan"])
@pytest.mark.parametrize("key", SNAPSHOT_NULLABLE_COUNTS)
def test_a_count_that_may_be_null_is_still_refused_when_it_is_not_a_whole_number(key, value):
    assert health_gate.judge(_health(**{key: value}), _bounds()) == (
        False, [_malformed(key, value, "a whole number, 0 or more, or null")], [])


@pytest.mark.parametrize("value", ["0.2", True, False, [], -0.5, NAN, INF],
                         ids=["text", "true", "false", "list", "negative", "nan", "infinite"])
@pytest.mark.parametrize("key", SNAPSHOT_FIGURES)
def test_a_figure_that_is_not_a_finite_number_refuses_the_snapshot(key, value):
    assert health_gate.judge(_health(**{key: value}), _bounds()) == (
        False, [_malformed(key, value, "a finite number, 0 or more, or null")], [])


def test_a_null_figure_or_scheduler_count_is_left_to_its_check():
    assert health_gate.judge(_health(slurm_latency_s=None, sched_agent_queue=None,
                                     sched_last_cycle_us=None), _bounds())[:2] == (True, [])
    assert health_gate.judge(_health(window_end=None), _bounds())[:2] == (
        False, [MAINTENANCE_UNKNOWN])


@pytest.mark.parametrize("page,said", [
    ("ok", 'status_page is "ok", not an object'),
    ([], "status_page is [], not an object"),
    (None, "status_page is null, not an object"),
    ({"ok": "false"}, 'status_page.ok is "false", not true or false'),
    ({"ok": 1}, "status_page.ok is 1, not true or false"),
    ({"components": {}}, "status_page.ok is missing"),
], ids=["text", "list", "null", "text-false", "one", "no-ok"])
def test_a_status_page_record_of_the_wrong_shape_refuses_the_snapshot(page, said):
    assert health_gate.judge(_health(status_page=page), _status_bounds("Netscratch")) == (
        False, ["the snapshot is malformed: " + said], [])


@pytest.mark.parametrize("value", [5, None, True, [], ["kempner_h100"], {"name": "R1"}],
                         ids=["number", "null", "true", "list", "list-of-name", "object"])
@pytest.mark.parametrize("key", ["partition", "run_id"])
def test_a_partition_or_run_that_is_not_a_string_refuses_the_snapshot(key, value):
    assert health_gate.judge(_health(**{key: value}), _bounds()) == (
        False, [_malformed(key, value, "a string")], [])


@pytest.mark.parametrize("key,value", [("partition", ["kempner_h100"]), ("partition", 5),
                                       ("run_id", 5), ("run_id", None)],
                         ids=["partition-list", "partition-number", "run-number", "run-null"])
def test_the_gate_refuses_a_partition_or_run_that_is_not_a_string(tmp_path, key, value):
    health = _gated(tmp_path, snapshot=_health(**dict({"run_id": NOW}, **{key: value})),
                    unloaded=[_observed(NOW, 1.0)])
    assert (health["healthy"], health["reasons"]) == (False, [_malformed(key, value, "a string")])


WINDOW = 'a duration such as "180m"'

INSTANT = 'a UTC time such as "2026-11-11T12:00:00Z"'

WRONG_TEXT = [
    ("window", "soon", WINDOW), ("window", "180", WINDOW), ("window", 180, WINDOW),
    ("window", "", WINDOW), ("window", None, WINDOW), ("window", ["180m"], WINDOW),
    ("swept_at", "yesterday", INSTANT), ("swept_at", "2026-11-11 12:00:00", INSTANT),
    ("swept_at", 1_793_000_000, INSTANT), ("swept_at", None, INSTANT),
    ("measure_problem", 5, "a string, or null"),
    ("measure_problem", ["squeue failed"], "a string, or null"),
]

WRONG_TEXT_IDS = ["window-word", "window-no-unit", "window-number", "window-empty",
                  "window-null", "window-list", "swept-word", "swept-no-zone", "swept-number",
                  "swept-null", "problem-number", "problem-list"]


@pytest.mark.parametrize("key,value,what", WRONG_TEXT, ids=WRONG_TEXT_IDS)
def test_a_window_time_or_problem_of_the_wrong_type_refuses_the_snapshot(key, value, what):
    assert health_gate.judge(_health(**{key: value}), _bounds()) == (
        False, [_malformed(key, value, what)], [])


@pytest.mark.parametrize("key,value,what", WRONG_TEXT, ids=WRONG_TEXT_IDS)
def test_the_gate_writes_a_refusal_for_a_window_time_or_problem_of_the_wrong_type(
        tmp_path, key, value, what):
    health = _gated(tmp_path, snapshot=_health(**dict({"run_id": NOW}, **{key: value})),
                    unloaded=[_observed(NOW, 1.0)])
    assert (health["healthy"], health["reasons"]) == (False, [_malformed(key, value, what)])


def test_health_gate_reports_a_window_it_cannot_read_as_refused(tmp_path, capsys):
    path = tmp_path / (STEM + ".health.json")
    path.write_text(json.dumps(_health(window="soon")))
    assert health_gate.main([str(path)]) == 0
    assert ("health-gate: kempner_h100; unhealthy\n  refused: %s"
            % _malformed("window", "soon", WINDOW)) in capsys.readouterr().err
    assert json.loads(path.read_text())["healthy"] is False


def test_a_null_measure_problem_is_left_to_the_unmeasured_check():
    assert health_gate.judge(_health(measured_ok=False, measure_problem=None), _bounds()) == (
        False, ["the sweep measured none of this partition's jobs: no reason was recorded"], [])


def test_every_malformed_field_is_named():
    healthy, reasons, notes = health_gate.judge(
        _health(reservation_ok="false", partition_nodes="50"), _bounds())
    assert (healthy, notes) == (False, [])
    assert reasons == [_malformed("reservation_ok", "false", "true or false"),
                       _malformed("partition_nodes", "50", "a whole number, 0 or more")]


def test_a_check_turned_off_still_needs_its_flag_to_be_true_or_false():
    off = _bounds(refuse_on_maint_reservation=False)
    assert health_gate.judge(_health(reservation_ok=False), off)[:2] == (True, [])
    assert health_gate.judge(_health(reservation_ok="false"), off)[:2] == (
        False, [_malformed("reservation_ok", "false", "true or false")])


def test_a_sweep_that_measured_nothing_is_refused_for_that_alone():
    healthy, reasons, _ = health_gate.judge(
        _health(measured_ok=False, measure_problem="Prometheus did not answer"), _bounds())
    assert (healthy, reasons) == (
        False, ["the sweep measured none of this partition's jobs: Prometheus did not answer"])


def _decided_after_the_gate(tmp_path, monkeypatch, snapshot, edit=None, skip=False):
    """Job 1's kill decisions, executing, on its artifact once health-gate has judged
    ``snapshot``, or bytes to write as it, as the snapshot file beside it; and the snapshot
    the kill stage read. ``edit`` is written over the judged snapshot's fields before the kill
    stage reads it, and ``skip`` skips the health gate there."""
    _config(tmp_path, monkeypatch, '[kill.only]\npartitions = ["kempner_h100"]\n')
    monkeypatch.setattr(kill_jobs.status_page, "live_block", lambda partition, bounds: None)
    monkeypatch.setattr(kill_jobs.disruption, "node_states",
                        lambda *a, **k: disruption.NodeStates({}, frozenset(("n1",)), True))
    slurm = _Slurm()
    monkeypatch.setattr(kill_jobs, "Scheduler", lambda: slurm)
    observed = dict(_observed("R1", 1.0), user="alice", account="lab", start_s=1_790_000_000,
                    gpus_alloc=1, nodes=1)
    artifact = tmp_path / (STEM + ".jsonl")
    artifact.write_text(json.dumps(observed) + "\n")
    path = tmp_path / (STEM + ".health.json")
    path.write_bytes(snapshot if isinstance(snapshot, bytes) else json.dumps(snapshot).encode())
    health_gate.gate(str(path), table={})
    (tmp_path / "idle.round.json").write_text(json.dumps(round_record()))
    if edit:
        path.write_text(json.dumps(dict(json.loads(path.read_text()), **edit)))
    _status, written = kill_jobs.decide_one(str(artifact), str(tmp_path), execute=True,
                                            recheck=_fresh, skip_health=skip,
                                            store=str(tmp_path / "idle.sqlite3"))
    return (json.loads(path.read_text()), slurm,
            [(row["status"], row["outcome"], row["detail"]) for row in records.read_jsonl(written)])


@pytest.mark.usefixtures("cancels_jobs")
def test_a_well_formed_snapshot_file_judged_by_the_gate_lets_the_kill_stage_cancel(
        tmp_path, monkeypatch):
    judged, slurm, rows = _decided_after_the_gate(tmp_path, monkeypatch, _health())
    assert judged["healthy"] is True
    assert slurm.cancelled == ["1"]
    assert [row[:2] for row in rows] == [("failed", "attempted"), ("done", "confirmed")]


@pytest.mark.usefixtures("cancels_jobs")
@pytest.mark.parametrize("key,value,what", [
    ("reservation_ok", "false", "true or false"),
    ("identity_ok", "false", "true or false"),
    ("measured_ok", "false", "true or false"),
    ("slurm_ok", 1, "true or false"),
    ("partition_nodes", "50", "a whole number, 0 or more"),
    ("unexpanded_jobs", False, "a whole number, 0 or more"),
    ("window_end", True, "a whole number, 0 or more, or null"),
], ids=["reservation", "identity", "measured", "controller", "nodes", "unexpanded", "window"])
def test_a_snapshot_file_with_a_malformed_field_is_refused_and_cancels_nothing(
        tmp_path, monkeypatch, key, value, what):
    judged, slurm, rows = _decided_after_the_gate(tmp_path, monkeypatch,
                                                  _health(**{key: value}))
    reason = _malformed(key, value, what)
    assert (judged["healthy"], judged["reasons"]) == (False, [reason])
    assert rows == [("skipped", "skipped", "health gate refused: " + reason)]
    assert slurm.asked == [] and slurm.cancelled == []


NOT_JSON = "the snapshot is not valid JSON ("

UNREADABLE = [
    (b"", NOT_JSON + "Expecting value: line 1 column 1 (char 0)), so it cannot be judged"),
    (b'{"healthy": true, "run_id": "R1",', NOT_JSON),
    (b"\xff\xfe{}", NOT_JSON),
    (b'"healthy"', 'the snapshot is "healthy", not a JSON object, so it cannot be judged'),
    (b'["healthy"]', 'the snapshot is ["healthy"], not a JSON object, so it cannot be judged'),
    (b"null", "the snapshot is null, not a JSON object, so it cannot be judged"),
    (b"5", "the snapshot is 5, not a JSON object, so it cannot be judged"),
]

UNREADABLE_IDS = ["empty", "cut-short", "not-text", "text", "list", "null", "number"]


@pytest.mark.parametrize("text,said", UNREADABLE, ids=UNREADABLE_IDS)
def test_a_snapshot_file_that_is_not_a_json_object_is_judged_unhealthy(tmp_path, text, said):
    path = tmp_path / (STEM + ".health.json")
    path.write_bytes(text)
    health = health_gate.gate(str(path), table={})
    written = json.loads(path.read_text())
    assert written == health
    assert written["healthy"] is False and written["notes"] == []
    assert len(written["reasons"]) == 1 and written["reasons"][0].startswith(said)


@pytest.mark.parametrize("text,said", UNREADABLE, ids=UNREADABLE_IDS)
def test_health_gate_reports_a_snapshot_file_that_is_not_a_json_object_as_refused(
        tmp_path, capsys, text, said):
    path = tmp_path / (STEM + ".health.json")
    path.write_bytes(text)
    assert health_gate.main([str(path)]) == 0
    printed = capsys.readouterr().err
    assert "health-gate: %s; unhealthy\n  refused: %s" % (path.name, said) in printed
    assert json.loads(path.read_text())["healthy"] is False


@pytest.mark.usefixtures("cancels_jobs")
@pytest.mark.parametrize("text,said", UNREADABLE, ids=UNREADABLE_IDS)
def test_a_snapshot_file_that_is_not_a_json_object_cancels_nothing(tmp_path, monkeypatch, text,
                                                                   said):
    judged, slurm, rows = _decided_after_the_gate(tmp_path, monkeypatch, text)
    assert judged["healthy"] is False and judged["reasons"][0].startswith(said)
    assert rows == [("skipped", "skipped", "health gate refused: " + judged["reasons"][0])]
    assert slurm.asked == [] and slurm.cancelled == []


def test_health_gate_reports_a_directory_at_the_snapshot_path_without_a_traceback(tmp_path,
                                                                                capsys):
    path = tmp_path / (STEM + ".health.json")
    path.mkdir()
    assert health_gate.main([str(path)]) == 1
    printed = capsys.readouterr().err
    assert "health-gate: %s was not judged (" % path.name in printed
    assert "Is a directory" in printed and "nothing may act on its sweep" in printed
    assert "Traceback" not in printed
    assert path.is_dir() and [p.name for p in tmp_path.iterdir()] == [path.name]


def _unreadable(tmp_path):
    path = tmp_path / (STEM + ".health.json")
    path.write_text(json.dumps(_health()))
    path.chmod(0)
    if os.access(str(path), os.R_OK):
        pytest.skip("this user can read a file with mode 000")
    return path


UNREADABLE_FILE = "the snapshot could not be read (Permission denied), so it cannot be judged"


def test_the_gate_writes_a_refusal_over_a_snapshot_file_it_cannot_read(tmp_path):
    path = _unreadable(tmp_path)
    health = health_gate.gate(str(path), table={})
    assert (health["healthy"], health["reasons"]) == (False, [UNREADABLE_FILE])
    assert json.loads(path.read_text()) == health


def test_health_gate_reports_a_snapshot_file_it_cannot_read_as_refused(tmp_path, capsys):
    path = _unreadable(tmp_path)
    assert health_gate.main([str(path)]) == 0
    assert ("health-gate: %s; unhealthy\n  refused: %s" % (path.name, UNREADABLE_FILE)
            in capsys.readouterr().err)


REFUSED = "the snapshot is not valid JSON (Expecting value), so it cannot be judged"


@pytest.mark.parametrize("record", [{}, {"run_id": None}, {"run_id": ""}],
                         ids=["no-run", "null-run", "empty-run"])
def test_a_refusal_that_names_no_run_is_reported_with_the_gates_reasons(record):
    refusal = dict(record, healthy=False, reasons=[REFUSED], notes=[])
    assert kill_jobs.health_block(refusal, run_id="R1") == "health gate refused: " + REFUSED


def test_a_snapshot_that_names_no_run_and_reads_healthy_is_refused_as_another_run():
    assert kill_jobs.health_block({"healthy": True, "reasons": []}, run_id="R1") == (
        "the health snapshot is of run (none), but these jobs were observed in run R1")


def test_a_refusal_of_another_run_is_reported_as_another_run():
    assert kill_jobs.health_block({"healthy": False, "reasons": [REFUSED], "run_id": "R0"},
                                  run_id="R1") == (
        "the health snapshot is of run R0, but these jobs were observed in run R1")


@pytest.mark.usefixtures("cancels_jobs")
@pytest.mark.parametrize("key,value,what", [("window", "soon", WINDOW),
                                            ("swept_at", "yesterday", INSTANT)],
                         ids=["window", "swept"])
def test_a_snapshot_file_with_a_window_or_time_of_the_wrong_type_cancels_nothing(
        tmp_path, monkeypatch, key, value, what):
    judged, slurm, rows = _decided_after_the_gate(tmp_path, monkeypatch, _health(**{key: value}))
    reason = _malformed(key, value, what)
    assert (judged["healthy"], judged["reasons"]) == (False, [reason])
    assert rows == [("skipped", "skipped", "health gate refused: " + reason)]
    assert slurm.asked == [] and slurm.cancelled == []


@pytest.mark.usefixtures("cancels_jobs")
def test_a_snapshot_file_with_a_malformed_status_page_cancels_nothing(tmp_path, monkeypatch):
    judged, slurm, rows = _decided_after_the_gate(
        tmp_path, monkeypatch, _health(**_page(ok="false")))
    reason = 'the snapshot is malformed: status_page.ok is "false", not true or false'
    assert (judged["healthy"], judged["reasons"]) == (False, [reason])
    assert rows == [("skipped", "skipped", "health gate refused: " + reason)]
    assert slurm.asked == [] and slurm.cancelled == []


@pytest.mark.usefixtures("cancels_jobs")
def test_squeue_unavailable_now_skips_instead_of_cancelling():
    scheduler = _Unanswered()
    decision = kill_jobs.decide([{"jobid": "1", "qualified": True, "partition": "gpu",
                                  "user": "alice"}],
                                spare=[], execute=True, scheduler=scheduler,
                                recheck=lambda record, labels: None)[0]
    assert decision.status == "skipped" and decision.detail == kill_jobs.SLURM_UNKNOWN
    assert scheduler.cancelled == []


def test_a_snapshot_loads_and_reads_back(empty_store, tmp_path):
    from sgpu.sweep import load_actions
    path = tmp_path / "idle_kempner_rtx.health.json"
    path.write_text(json.dumps(dict(_health(partition="kempner_rtx", slurm_jobs=7,
                                            classified_jobs=7, measured_jobs=7, wasteful_jobs=6,
                                            qualified_jobs=6, either_qualified_jobs=6),
                                    healthy=False, reasons=["86% confirmed"], notes=[])))
    assert load_actions.load_health(empty_store, str(path)) == 1
    row = empty_store.execute(
        "SELECT partition, classified_jobs, qualified_jobs, healthy, reasons"
        " FROM sweep_health").fetchone()
    assert row == ("kempner_rtx", 7, 6, 0, "86% confirmed")


@pytest.mark.parametrize("over,said", [
    (dict(reservation_ok="false"), 'reservation_ok is "false", not true or false'),
    (dict(identity_ok="yes"), 'identity_ok is "yes", not true or false'),
    (dict(identity_ok=None), "identity_ok is null, not true or false"),
    (dict(partition_nodes="50"), 'partition_nodes is "50", not a whole number, 0 or more'),
    (dict(qualified_jobs=True), "qualified_jobs is true, not a whole number, 0 or more"),
    (dict(coverage="0.9"), 'coverage is "0.9", not a finite number, 0 or more, or null'),
    (dict(run_id=5), "run_id is 5, not a string"),
    (dict(maint_reservations=[{"name": "powerwork2", "start": "soon"}]),
     'maint_reservations[0].start is "soon", not a whole number, 0 or more'),
    (dict(status_page={"ok": "false"}), 'status_page.ok is "false", not true or false'),
], ids=["reservation", "identity", "identity-null", "nodes", "confirmed", "coverage", "run",
        "reservation-start", "status-page"])
def test_load_actions_refuses_a_snapshot_the_gate_would_refuse_as_malformed(tmp_path, capsys,
                                                                            over, said):
    from sgpu.sweep import load_actions, load_store
    path = tmp_path / (STEM + ".health.json")
    path.write_text(json.dumps(dict(_health(), healthy=False, reasons=["refused"], notes=[],
                                    **over)))
    store = str(tmp_path / "idle.sqlite3")
    assert load_actions.main([str(path), "--db", store]) == 1
    assert path.exists(), "the file is left unloaded"
    assert ("health snapshot %s: the snapshot is malformed: %s" % (path, said)
            in capsys.readouterr().err)
    db = load_store.connect(store)
    try:
        assert db.execute("SELECT COUNT(*) FROM sweep_health").fetchone()[0] == 0
    finally:
        db.close()


SCHEMA = pathlib.Path(__file__).resolve().parents[2] / "docs" / "store-schema.md"


@pytest.mark.parametrize("over", [dict(identity_ok="true"), dict(partition_nodes=-1),
                                  dict(maint_reservations={})],
                         ids=["flag", "count", "other-field"])
def test_the_store_schema_says_load_actions_refuses_what_the_gate_refuses(empty_store, tmp_path,
                                                                          over):
    from sgpu.sweep import load_actions
    said = " ".join(SCHEMA.read_text().split())
    assert ("does not load a snapshot file whose `healthy` is anything but JSON `true`, `false` "
            "or `null`, or one that the health gate refuses as malformed") in said
    snapshot = dict(_health(**over), healthy=False, reasons=[], notes=[])
    path = tmp_path / (STEM + ".health.json")
    path.write_text(json.dumps(snapshot))
    with pytest.raises(ValueError, match="the snapshot is malformed"):
        load_actions.load_health(empty_store, str(path))
    assert empty_store.execute("SELECT COUNT(*) FROM sweep_health").fetchone()[0] == 0


def test_load_health_names_every_malformed_field_as_the_gate_does(empty_store, tmp_path):
    from sgpu.sweep import load_actions
    snapshot = dict(_health(reservation_ok="false", partition_nodes="50"), healthy=False,
                    reasons=[], notes=[])
    path = tmp_path / (STEM + ".health.json")
    path.write_text(json.dumps(snapshot))
    with pytest.raises(ValueError) as raised:
        load_actions.load_health(empty_store, str(path))
    assert str(raised.value) == "health snapshot %s: %s" % (
        path, "; ".join(health_gate.judge(snapshot, _bounds())[1]))


def _check_entry(name, outcome="pass", message="", scope="cluster"):
    return {"check": name, "scope": scope, "outcome": outcome, "message": message}


def _load_snapshot(db, tmp_path, **kw):
    from sgpu.sweep import load_actions
    path = tmp_path / (STEM + ".health.json")
    path.write_text(json.dumps(judged_health(**kw)))
    return load_actions.load_health(db, str(path))


def _stored_checks(db):
    return db.execute("SELECT run_id, partition, check_name, scope, outcome, message"
                      " FROM health_checks ORDER BY check_name").fetchall()


def test_a_snapshot_with_checks_loads_them_and_a_second_load_replaces_them(empty_store, tmp_path):
    first = [_check_entry("storage", "refused", "disk full"),
             _check_entry("coverage", "pass", scope="partition")]
    assert _load_snapshot(empty_store, tmp_path, checks=first) == 1
    assert _stored_checks(empty_store) == [
        ("R1", "gpu", "coverage", "partition", "pass", ""),
        ("R1", "gpu", "storage", "cluster", "refused", "disk full")]
    _load_snapshot(empty_store, tmp_path, checks=[_check_entry("scheduler", "note", "idle")])
    assert _stored_checks(empty_store) == [("R1", "gpu", "scheduler", "cluster", "note", "idle")]


def test_two_entries_of_one_check_become_one_row_with_the_worst_outcome(empty_store, tmp_path):
    _load_snapshot(empty_store, tmp_path, checks=[
        _check_entry("snapshot", "note", "first"), _check_entry("snapshot", "refused", "second"),
        _check_entry("snapshot", "pass", "third")])
    assert _stored_checks(empty_store) == [
        ("R1", "gpu", "snapshot", "cluster", "refused", "first\nsecond\nthird")]


@pytest.mark.parametrize("outcomes,worst", [
    (("pass", "note"), "note"), (("note", "unchecked"), "unchecked"),
    (("unchecked", "refused"), "refused"), (("pass", "pass"), "pass")])
def test_the_worst_outcome_of_one_check_is_the_stored_one(empty_store, tmp_path, outcomes, worst):
    _load_snapshot(empty_store, tmp_path,
                   checks=[_check_entry("storage", one) for one in outcomes])
    assert [row[4] for row in _stored_checks(empty_store)] == [worst]


def test_a_snapshot_without_checks_loads_as_before_and_adds_no_check_row(empty_store, tmp_path):
    assert _load_snapshot(empty_store, tmp_path) == 1
    assert empty_store.execute("SELECT COUNT(*) FROM sweep_health").fetchone()[0] == 1
    assert _stored_checks(empty_store) == []


def test_a_snapshot_without_checks_leaves_the_checks_of_another_partition(empty_store, tmp_path):
    _load_snapshot(empty_store, tmp_path, partition="other",
                   checks=[_check_entry("storage", "pass")])
    _load_snapshot(empty_store, tmp_path, checks=[_check_entry("storage", "refused", "x")])
    _load_snapshot(empty_store, tmp_path)
    assert [(row[1], row[4]) for row in _stored_checks(empty_store)] == [("other", "pass")]


def _round_record(**kw):
    from sgpu.sweep import round_gate
    snapshot = judged_health(checks=[_check_entry("storage", "refused", "disk full")])
    record = round_gate.decide([snapshot], health_gate.HealthBounds())
    record.update(kw)
    return record


def _write_round(tmp_path, record, name="idle.round.json"):
    path = tmp_path / name
    path.write_text(json.dumps(record))
    return str(path)


def test_a_round_record_loads_and_reads_back_and_a_second_load_replaces_it(empty_store, tmp_path):
    from sgpu.sweep import load_actions, query
    record = _round_record(run_id="R1")
    assert load_actions.load_round(empty_store, _write_round(tmp_path, record)) == 1
    assert query.round_row(empty_store, "R1") == record
    assert empty_store.execute(
        "SELECT healthy, reasons, unchecked, partitions_judged, partitions_refused,"
        " classified_jobs, confirmed_jobs FROM round_health").fetchall() == [
        (0, "\n".join(record["reasons"]), ",".join(record["unchecked"]),
         record["partitions_judged"], record["partitions_refused"],
         record["classified_jobs"], record["confirmed_jobs"])]
    changed = _round_record(run_id="R1", healthy=True, reasons=[], unchecked=["storage", "x"])
    assert load_actions.load_round(empty_store, _write_round(tmp_path, changed)) == 1
    assert query.round_row(empty_store, "R1") == changed
    assert empty_store.execute("SELECT COUNT(*), MAX(unchecked) FROM round_health"
                               ).fetchone() == (1, "storage,x")
    assert query.round_row(empty_store, "R2") is None


@pytest.mark.parametrize("over", [dict(schema=2), dict(run_id=""), dict(healthy="yes"),
                                  dict(reasons="no"), dict(checks=[{"outcome": "bad"}])],
                         ids=["schema", "run", "healthy", "reasons", "checks"])
def test_a_malformed_round_record_raises_and_stores_nothing(empty_store, tmp_path, over):
    from sgpu.sweep import load_actions, round_gate
    record = _round_record(**over)
    path = _write_round(tmp_path, record)
    with pytest.raises(ValueError) as raised:
        load_actions.load_round(empty_store, path)
    assert "; ".join(round_gate.malformed(record)) in str(raised.value)
    assert empty_store.execute("SELECT COUNT(*) FROM round_health").fetchone()[0] == 0


def test_a_round_file_that_is_not_an_object_raises_and_stores_nothing(empty_store, tmp_path):
    from sgpu.sweep import load_actions
    with pytest.raises(ValueError, match="not a JSON object"):
        load_actions.load_round(empty_store, _write_round(tmp_path, [1]))
    assert empty_store.execute("SELECT COUNT(*) FROM round_health").fetchone()[0] == 0


def test_load_actions_loads_a_round_file_and_counts_the_rows(tmp_path, capsys):
    from sgpu.sweep import load_actions, load_store
    path = _write_round(tmp_path, _round_record(run_id="R1"))
    health = tmp_path / (STEM + ".health.json")
    health.write_text(json.dumps(judged_health(checks=[_check_entry("storage")])))
    store = str(tmp_path / "idle.sqlite3")
    assert load_actions.main([path, str(health), "--db", store]) == 0
    assert not os.path.exists(path) and os.path.exists(path + load_store.LOADED_SUFFIX)
    err = capsys.readouterr().err
    assert "round rows" in err and "check rows" in err
    db = load_store.connect(store)
    try:
        assert load_actions.counts(db)["round rows"] == 1
        assert load_actions.counts(db)["check rows"] == 1
    finally:
        db.close()


def test_a_store_made_before_the_round_tables_gains_them_and_keeps_its_rows(tmp_path):
    import sqlite3

    from sgpu.sweep import load_store
    old = ";".join(statement for statement in load_store.schema_sql().split(";")
                   if not re.search(r"\b(health_checks|round_health|checks_outcome)\b", statement))
    path = str(tmp_path / "old.sqlite3")
    db = sqlite3.connect(path)
    db.executescript(old)
    db.execute("INSERT INTO sweep_health (run_id, partition, swept_at) VALUES ('R1', 'gpu', 'R1')")
    db.commit()
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert not tables & {"health_checks", "round_health"}
    db.close()
    db = load_store.connect(path)
    try:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master"
                                               " WHERE type = 'table'")}
        assert {"health_checks", "round_health"} <= tables
        assert db.execute("SELECT run_id, partition FROM sweep_health").fetchall() == [
            ("R1", "gpu")]
    finally:
        db.close()


NOON = 1_791_240_000
HOUR = 3600


def _disrupted(**kw):
    base = dict(window_end=NOON, maint_reservations=[], reservation_ok=True,
                partition_nodes=100, disrupted_nodes=0, disruption_ok=True)
    base.update(kw)
    return _health(**base)


def _maint(name="powerwork2", start=NOON - 20 * HOUR, end=NOON + 7 * HOUR):
    return {"name": name, "start": start, "end": end}


def test_a_maint_reservation_on_other_nodes_still_refuses():
    healthy, reasons, _ = health_gate.judge(
        _disrupted(maint_reservations=[_maint()]), _bounds())
    assert not healthy
    assert reasons == [r for r in reasons if "powerwork2" in r]


def test_a_maint_reservation_that_ended_within_the_grace_refuses():
    ended = NOON - 3 * HOUR - 30 * 60
    healthy, _, _ = health_gate.judge(
        _disrupted(maint_reservations=[_maint(end=ended)]), _bounds())
    assert not healthy


def test_a_maint_reservation_that_ended_before_window_and_grace_passes():
    ended = NOON - 4 * HOUR - 60
    healthy, reasons, _ = health_gate.judge(
        _disrupted(maint_reservations=[_maint(end=ended)]), _bounds())
    assert healthy and reasons == []


def test_a_future_maint_reservation_passes():
    healthy, _, _ = health_gate.judge(
        _disrupted(maint_reservations=[_maint(start=NOON + HOUR)]), _bounds())
    assert healthy


def test_an_open_ended_maint_reservation_refuses():
    healthy, _, _ = health_gate.judge(
        _disrupted(maint_reservations=[_maint(end=None)]), _bounds())
    assert not healthy


def test_a_maint_reservation_ending_past_what_the_platform_can_show_refuses_with_its_end_unknown():
    healthy, reasons, _ = health_gate.judge(
        _disrupted(maint_reservations=[_maint(end=10 ** 20)]), _bounds())
    assert not healthy
    assert [r for r in reasons if "powerwork2 (" in r and " - ?)" in r], reasons


def test_a_failed_reservation_query_refuses():
    healthy, reasons, _ = health_gate.judge(_disrupted(reservation_ok=False), _bounds())
    assert not healthy and "scontrol show reservation failed" in reasons[0]


def test_the_reservation_check_can_be_turned_off():
    healthy, _, _ = health_gate.judge(
        _disrupted(maint_reservations=[_maint()]),
        _bounds(refuse_on_maint_reservation=False))
    assert healthy


def test_thirty_percent_of_the_partition_down_refuses():
    healthy, reasons, _ = health_gate.judge(_disrupted(disrupted_nodes=30), _bounds())
    assert not healthy and "30 of 100 nodes" in reasons[0]


def test_twenty_nine_percent_of_the_partition_down_passes():
    healthy, _, _ = health_gate.judge(_disrupted(disrupted_nodes=29), _bounds())
    assert healthy


def test_unreadable_node_events_refuse():
    for broken in (dict(disruption_ok=False), dict(partition_nodes=0)):
        healthy, reasons, _ = health_gate.judge(_disrupted(**broken), _bounds())
        assert not healthy and "outage could not be ruled out" in reasons[0]


EVENTS_UNREAD = ("the partition's nodes or their events could not be read during the sweep, so "
                 "an outage could not be ruled out")

PARTITION_NODES = tuple("n%02d" % number for number in range(10))


def _sweep_slurm(events):
    """run_capture as Slurm answers a sweep of ten healthy nodes whose node events, from
    sacctmgr, are ``events``."""
    booted = _slurm_time(NOON - 40 * 86400)
    described = "".join("NodeName=%s State=MIXED BootTime=%s SlurmdStartTime=%s\n"
                        % (node, booted, booted) for node in PARTITION_NODES)

    def answer(cmd, *args, **kwargs):
        if cmd[0] == "sinfo":
            line = "%s\n" if cmd[-1] == "%N" else "%s|mix|none\n"
            return "".join(line % node for node in PARTITION_NODES)
        if cmd[0] == "sacctmgr":
            return events
        if cmd[0] == "sdiag":
            return "Agent queue size:     0\n\tLast cycle:   1000\n"
        if cmd[:2] == ["scontrol", "ping"]:
            return "Slurmctld(primary) at x is UP\n"
        if cmd[:4] == ["scontrol", "-o", "show", "reservation"]:
            return disruption.NO_RESERVATIONS + "\n"
        if cmd[:4] == ["scontrol", "-o", "show", "node"]:
            return described
        raise AssertionError("ran %r" % (cmd,))

    return answer


def _gate_on_events(monkeypatch, events):
    """The snapshot a sweep at NOON takes through the Slurm adapter when sacctmgr gives
    ``events``, and the gate's verdict on it."""
    monkeypatch.setattr(disruption, "run_capture", _sweep_slurm(events))
    snapshot = disruption.snapshot("kempner_h100", 3 * HOUR, None, now=NOON)
    return snapshot, health_gate.judge(_health(**snapshot), _bounds())


def _event(node, start, state="DOWN"):
    return "%s|%s|Unknown|%s\n" % (node, _slurm_time(start), state)


VALID_EVENTS = ("|%s|Unknown|\n" % _slurm_time(NOON - 30 * 86400)
                + _event("n01", NOON - 30 * 86400)
                + _event("n02", NOON - HOUR, "MIXED")
                + _event("n03", NOON - HOUR))


@pytest.mark.parametrize("events,down", [
    ("", 0),
    (VALID_EVENTS, 1),
    (VALID_EVENTS + "other|Unknown|Unknown|DOWN\nother\n", 1),
], ids=["no-events", "valid-records", "unreadable-records-of-another-partition"])
def test_readable_node_events_pass_the_gate(monkeypatch, events, down):
    snapshot, (healthy, reasons, _notes) = _gate_on_events(monkeypatch, events)
    assert (snapshot["disruption_ok"], snapshot["disrupted_nodes"],
            snapshot["partition_nodes"]) == (True, down, 10)
    assert healthy and reasons == []


@pytest.mark.parametrize("events", [
    "n04|Unknown|Unknown|DOWN\n",
    "n04|%s|Unknown|DOWN\n" % time.strftime("%m/%d/%Y %H:%M", time.localtime(NOON - HOUR)),
    "n04|%s|Unknown\n" % _slurm_time(NOON - HOUR),
    "n04\n",
    VALID_EVENTS + "n04|Unknown|Unknown|DRAIN\n",
    VALID_EVENTS + "n04|%s\n" % _slurm_time(NOON - HOUR),
], ids=["start-unknown", "start-not-a-date", "truncated", "name-only",
        "start-unknown-among-valid-records", "truncated-among-valid-records"])
def test_unreadable_node_events_from_sacctmgr_refuse_the_gate(monkeypatch, capsys, events):
    snapshot, (healthy, reasons, _notes) = _gate_on_events(monkeypatch, events)
    assert (snapshot["disruption_ok"], snapshot["disrupted_nodes"]) == (False, 0)
    assert not healthy and reasons == [EVENTS_UNREAD]
    assert ("sweep: kempner_h100: node events could not be read; the gate will refuse"
            in capsys.readouterr().err)


def test_the_disruption_share_is_set_per_partition(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch,
            "[health]\nmax_disrupted_share = 0.30\n"
            "[health.kempner_h100]\nmax_disrupted_share = 0.10\n")
    bounds = health_gate.bounds_for("kempner_h100")
    healthy, _, _ = health_gate.judge(_disrupted(disrupted_nodes=12), bounds)
    assert not healthy
    assert health_gate.bounds_for("other").max_disrupted_share == 0.30


def test_both_disruption_reasons_are_listed():
    healthy, reasons, _ = health_gate.judge(
        _disrupted(maint_reservations=[_maint()], disrupted_nodes=50), _bounds())
    assert not healthy and len(reasons) == 2


@pytest.mark.parametrize("key,check", [
    ("reservation_ok", "maintenance-reservation"),
    ("disruption_ok", "node-disruption"),
    ("nodes_now_ok", "current-node-state"),
    ("slurm_ok", "slurmctld"),
    ("sched_ok", "scheduler-load"),
    ("silent_nodes", "silent-node"),
])
def test_a_snapshot_missing_a_check_refuses_rather_than_passing(key, check):
    healthy, reasons, _ = health_gate.judge(_without(key), _bounds())
    assert not healthy
    assert any(check in reason and "cannot be ruled out" in reason for reason in reasons)


def test_a_snapshot_that_does_not_say_squeue_answered_refuses():
    healthy, reasons, _ = health_gate.judge(_without("identity_ok"), _bounds())
    assert not healthy and reasons[0].startswith("squeue failed")


def test_squeue_listing_nothing_while_jobs_were_measured_refuses():
    healthy, reasons, _ = health_gate.judge(_health(slurm_jobs=0), _bounds())
    assert not healthy and "squeue listed no jobs while 100 were measured" in reasons


def test_a_share_of_nodes_down_now_refuses():
    healthy, reasons, _ = health_gate.judge(
        _health(nodes_now_ok=True, nodes_now_total=10, unhealthy_nodes_now=2,
                problem_nodes={"n1": ["state down*"], "n2": ["state drain"]}), _bounds())
    assert not healthy and "down, draining or not responding" in reasons[0]


def test_few_nodes_down_now_is_healthy():
    healthy, _, _ = health_gate.judge(
        _health(nodes_now_ok=True, nodes_now_total=100, unhealthy_nodes_now=3,
                problem_nodes={"n%d" % i: ["state drain"] for i in range(3)}), _bounds())
    assert healthy


def test_unreadable_node_states_refuse():
    healthy, reasons, _ = health_gate.judge(
        _health(nodes_now_ok=False, nodes_now_total=0, unhealthy_nodes_now=0), _bounds())
    assert not healthy and "node states could not be read" in reasons[0]
    assert "sinfo or scontrol" in reasons[0]


def test_a_slow_slurmctld_refuses():
    healthy, reasons, _ = health_gate.judge(
        _health(slurm_ok=True, slurm_latency_s=30.0), _bounds())
    assert not healthy and "slurmctld took" in reasons[0]


def test_a_dead_slurmctld_refuses():
    healthy, _, _ = health_gate.judge(_health(slurm_ok=False, slurm_latency_s=0.1), _bounds())
    assert not healthy


def test_storage_without_paths_is_a_note():
    healthy, _, notes = health_gate.judge(_health(), _bounds())
    assert healthy and any("storage was not checked" in n for n in notes)


def _status(**per_path):
    return {"storage_status": {p: {"crit": [], "warn": [], **v} for p, v in per_path.items()}}


def test_a_critical_path_refuses_and_names_the_finding():
    bounds = _bounds(storage_paths=["/a", "/b"])
    healthy, reasons, _ = health_gate.judge(
        _health(**_status(**{"/a": {"exit": 0}, "/b": {"exit": 2, "crit": ["/b unresponsive"]}})),
        bounds)
    assert not healthy
    assert "/b: /b unresponsive" in reasons[0] and "/a:" not in reasons[0]


def test_a_script_that_never_finished_refuses():
    bounds = _bounds(storage_paths=["/a"])
    healthy, _, _ = health_gate.judge(_health(**_status(**{"/a": {"exit": None}})), bounds)
    assert not healthy


def test_warnings_are_a_note_unless_asked_to_refuse():
    snap = _health(**_status(**{"/a": {"exit": 1, "warn": ["/a 88% full"]}}))
    healthy, _, notes = health_gate.judge(snap, _bounds(storage_paths=["/a"]))
    assert healthy and any("88% full" in n for n in notes)
    healthy, reasons, _ = health_gate.judge(
        snap, _bounds(storage_paths=["/a"], storage_refuse_on_warn=True))
    assert not healthy and "88% full" in reasons[0]


def test_healthy_storage_passes():
    healthy, _, _ = health_gate.judge(_health(**_status(**{"/a": {"exit": 0}})),
                                      _bounds(storage_paths=["/a"]))
    assert healthy


@pytest.mark.parametrize("probe,said", [
    ({"exit": -9}, "the check was ended by signal 9"),
    ({"exit": -15, "warn": ["half a report"]}, "the check was ended by signal 15"),
    ({"exit": None, "crit": ["fs_health.sh did not finish in 120s"]},
     "fs_health.sh did not finish in 120s"),
    ({"exit": None}, "the check gave no exit status"),
    ({"exit": "0"}, "the check gave no exit status"),
    ({"exit": True}, "the check gave no exit status"),
    ({"exit": 3}, "the check exited 3, which is not 0, 1 or 2"),
    ({"exit": 64}, "the check exited 64, which is not 0, 1 or 2"),
    ({"exit": 127}, "the check exited 127, which is not 0, 1 or 2"),
    ({"exit": 1}, "the check exited 1 with no WARN line, which disagree"),
    ({"exit": 0, "crit": ["/a unresponsive"]},
     "the check exited 0 with a CRIT line, which disagree"),
    ({"exit": 1, "crit": ["/a unresponsive"], "warn": ["/a 88% full"]},
     "the check exited 1 with a CRIT line, which disagree"),
], ids=["sigkill", "sigterm-mid-report", "timed-out", "no-status", "string-status",
        "boolean-status", "exit-3", "usage-error", "not-found", "nothing-mounted",
        "ok-with-crit", "warn-with-crit"])
def test_a_storage_check_that_gave_no_explicit_answer_refuses(probe, said):
    healthy, reasons, _ = health_gate.judge(_health(**_status(**{"/a": probe})),
                                            _bounds(storage_paths=["/a"]))
    assert not healthy
    assert reasons == ["storage health is unknown: /a: %s; stalled jobs read as idle" % said]


def test_an_unknown_path_refuses_even_beside_a_path_with_only_warnings():
    snap = _health(**_status(**{"/a": {"exit": 1, "warn": ["/a 88% full"]}, "/b": {"exit": -9}}))
    healthy, reasons, _ = health_gate.judge(snap, _bounds(storage_paths=["/a", "/b"]))
    assert not healthy and "/b: the check was ended by signal 9" in reasons[0]


def test_critical_and_unknown_paths_are_both_named():
    snap = _health(**_status(**{"/a": {"exit": 2, "crit": ["/a down"]}, "/b": {"exit": -9}}))
    _, reasons, _ = health_gate.judge(snap, _bounds(storage_paths=["/a", "/b"]))
    assert reasons == ["storage is unhealthy: /a: /a down; storage health is unknown: /b: the "
                       "check was ended by signal 9; stalled jobs read as idle"]


def test_a_storage_check_killed_by_a_signal_refuses_the_round(tmp_path):
    script = tmp_path / "fs_health.sh"
    script.write_text("#!/bin/bash\necho '  OK       fine'\nkill -9 $$\n")
    script.chmod(0o755)
    found = storage_health.snapshot(["/a"], 30, script=str(script))
    assert found["storage_status"]["/a"]["exit"] == -9
    healthy, reasons, _ = health_gate.judge(_health(**found), _bounds(storage_paths=["/a"]))
    assert not healthy and "/a: the check was ended by signal 9" in reasons[0]


def test_configured_paths_with_no_check_in_the_snapshot_refuse():
    healthy, _, _ = health_gate.judge(_health(), _bounds(storage_paths=["/a"]))
    assert not healthy


def test_a_share_of_nodes_with_no_metrics_refuses():
    healthy, reasons, _ = health_gate.judge(
        _health(silent_nodes=["a", "b"], silent_node_count=2, nodes_with_jobs=10), _bounds())
    assert not healthy and "no GPU metrics" in reasons[0]


def test_one_silent_node_in_many_is_healthy():
    healthy, _, _ = health_gate.judge(
        _health(silent_nodes=["a"], silent_node_count=1, nodes_with_jobs=50), _bounds())
    assert healthy


def test_a_job_whose_node_list_could_not_be_expanded_refuses():
    healthy, reasons, _ = health_gate.judge(_health(unexpanded_jobs=2), _bounds())
    assert not healthy
    assert reasons == ["the node lists of 2 GPU job(s) could not be expanded (scontrol failed "
                       "or timed out), so silent nodes cannot be counted"]


def test_a_snapshot_without_the_unexpanded_job_count_refuses():
    healthy, reasons, _ = health_gate.judge(_without("unexpanded_jobs"), _bounds())
    assert not healthy
    assert reasons == ["the snapshot has no count of GPU jobs whose node lists could not be "
                       "expanded, so it cannot be ruled out"]


def test_silent_nodes_with_no_busy_nodes_is_a_note():
    healthy, _, notes = health_gate.judge(
        _health(silent_nodes=[], silent_node_count=0, nodes_with_jobs=0), _bounds())
    assert healthy and any("silent nodes could not be judged" in n for n in notes)


def test_a_backed_up_controller_refuses():
    healthy, reasons, _ = health_gate.judge(
        _health(sched_ok=True, sched_agent_queue=5000, sched_last_cycle_us=1000), _bounds())
    assert not healthy and "agent queue" in reasons[0]


def test_a_slow_scheduler_cycle_refuses():
    healthy, reasons, _ = health_gate.judge(
        _health(sched_ok=True, sched_agent_queue=0, sched_last_cycle_us=25_000_000), _bounds())
    assert not healthy and "scheduler cycle" in reasons[0]


def test_sdiag_without_figures_is_a_note_not_a_refusal():
    healthy, _, notes = health_gate.judge(
        _health(sched_ok=False, sched_agent_queue=None, sched_last_cycle_us=None), _bounds())
    assert healthy and any("sdiag" in n for n in notes)


def _page(**kw):
    base = {"ok": True, "fetched_at": "2026-10-23T12:00:00Z", "components": {},
            "maintenance": {}, "missing": [], "incidents": []}
    base.update(kw)
    return {"status_page": base}


def _status_bounds(*names, **kw):
    from sgpu.sweep.status_page import StatusBounds
    kw.setdefault("url", "https://status.example.org")
    return _bounds(status=StatusBounds(components=[{"name": n} for n in names], **kw))


def test_a_listed_service_in_outage_refuses():
    healthy, reasons, _ = health_gate.judge(
        _health(**_page(components={"Netscratch": "MAJOROUTAGE"})),
        _status_bounds("Netscratch"))
    assert not healthy and "Netscratch is MAJOROUTAGE" in reasons[0]


def test_a_listed_service_that_is_up_passes():
    healthy, _, _ = health_gate.judge(
        _health(**_page(components={"Netscratch": "OPERATIONAL"})), _status_bounds("Netscratch"))
    assert healthy


def test_no_listed_components_is_a_note():
    healthy, _, notes = health_gate.judge(_health(), _bounds())
    assert healthy and any("status page was not read" in n for n in notes)


def test_a_snapshot_without_the_status_key_refuses_when_a_component_is_listed():
    healthy, reasons, _ = health_gate.judge(_health(), _status_bounds("Netscratch"))
    assert not healthy and any("no status-page check" in r for r in reasons)


def test_an_unreadable_page_is_a_note_unless_required():
    snap = _health(**_page(ok=False))
    healthy, _, notes = health_gate.judge(snap, _status_bounds("Netscratch"))
    assert healthy and any("could not be read" in n for n in notes)
    healthy, _, _ = health_gate.judge(snap, _status_bounds("Netscratch", required=True))
    assert not healthy


@pytest.mark.parametrize("page,said", [
    (_page(missing=["Netscratch"]),
     "component Netscratch is not on the status page, so its state is unknown"),
    (_page(components={"Netscratch": "UNDER_REVIEW"}),
     "Netscratch is UNDER_REVIEW, a status sgpu does not know"),
    (_page(), "component Netscratch was not read, so its state is unknown"),
], ids=["not-on-the-page", "unknown-status", "not-in-the-snapshot"])
def test_a_component_of_unknown_state_refuses_only_when_the_page_is_required(page, said):
    snap = _health(**page)
    healthy, _, notes = health_gate.judge(snap, _status_bounds("Netscratch"))
    assert healthy and notes[-1] == "status page: %s" % said
    healthy, reasons, _ = health_gate.judge(snap, _status_bounds("Netscratch", required=True))
    assert not healthy
    assert reasons == ["%s; a service the job depends on is down or in an unknown state, so a "
                       "stall reads as idle" % said]


@pytest.mark.parametrize("unknown,said", [
    (["NEW_STATE"], "Netscratch is NEW_STATE, a status sgpu does not know"),
    ([""], "Netscratch is listed without a status, so its state is unknown"),
], ids=["unknown-status", "no-status"])
def test_a_required_page_refuses_an_unknown_state_beside_a_known_one(unknown, said):
    snap = _health(**_page(components={"Netscratch": ["DEGRADEDPERFORMANCE"] + unknown}))
    healthy, reasons, _ = health_gate.judge(snap, _status_bounds("Netscratch", required=True))
    assert not healthy and reasons[0].startswith(said + "; ")
    healthy, _, notes = health_gate.judge(snap, _status_bounds("Netscratch"))
    assert healthy and said in notes[-1]


@pytest.mark.parametrize("statuses", [("DEGRADEDPERFORMANCE", "UNDERMAINTENANCE"),
                                      ("UNDERMAINTENANCE", "DEGRADEDPERFORMANCE")],
                         ids=["degraded-first", "maintenance-first"])
@pytest.mark.parametrize("required", [False, True])
def test_the_gate_refuses_maintenance_beside_a_degraded_sibling(monkeypatch, statuses, required):
    doc = {"components": [{"name": "Netscratch", "status": one} for one in statuses]}
    monkeypatch.setattr(status_page, "fetch",
                        lambda url, timeout: {} if url.endswith("summary.json") else doc)
    monkeypatch.setattr(status_page, "_CACHE", {})
    bounds = _status_bounds("Netscratch", required=required)
    snap = _health(**status_page.snapshot("kempner_h100", bounds.status))
    healthy, reasons, _ = health_gate.judge(snap, bounds)
    assert not healthy and reasons[0].startswith("Netscratch is UNDERMAINTENANCE; ")


class _CutShort:
    """A status page answer whose body ends before its declared length."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read1(self, size):
        raise http.client.IncompleteRead(b'{"components": [', 4096)


def _failing(failure):
    def urlopen(request, timeout):
        raise failure
    return urlopen


@pytest.mark.parametrize("urlopen", [
    lambda request, timeout: _CutShort(),
    _failing(http.client.RemoteDisconnected("Remote end closed connection without response")),
    _failing(http.client.BadStatusLine("HTTP/1.1 garbage")),
], ids=["incomplete-read", "remote-disconnected", "bad-status-line"])
@pytest.mark.parametrize("required", [False, True])
def test_a_status_page_that_breaks_off_is_unreadable_to_the_gate(monkeypatch, urlopen, required):
    monkeypatch.setattr(status_page.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(status_page, "_CACHE", {})
    bounds = _status_bounds("Netscratch", required=required)
    snap = _health(**status_page.snapshot("kempner_h100", bounds.status))
    healthy, reasons, notes = health_gate.judge(snap, bounds)
    unread = [said for said in (reasons if required else notes) if "could not be read" in said]
    assert healthy == (not required) and unread, (reasons, notes)


CANNOT_USE = ("component Netscratch has an entry on the status page that sgpu cannot use, so "
              "its state is unknown")


@pytest.mark.parametrize("doc,summary,said", [
    ({"components": "abc"}, {}, "the status page at https://status.example.org could not be read"),
    ({"components": ["x"]}, {}, "the status page at https://status.example.org could not be read"),
    ({"components": [{"name": "Netscratch", "status": "OPERATIONAL", "activeMaintenances": "none"}]},
     {}, CANNOT_USE),
    ({"components": [{"name": "Netscratch", "status": "OPERATIONAL"}]},
     {"activeIncidents": "none"}, "the incidents on the status page could not be read"),
], ids=["components-not-a-list", "component-not-an-object", "maintenance-not-a-list",
        "incidents-not-a-list"])
@pytest.mark.parametrize("required", [False, True])
def test_a_status_page_of_a_shape_sgpu_cannot_use_is_unreadable_to_the_gate(monkeypatch, doc,
                                                                            summary, said,
                                                                            required):
    monkeypatch.setattr(status_page, "fetch",
                        lambda url, timeout: summary if url.endswith("summary.json") else doc)
    monkeypatch.setattr(status_page, "_CACHE", {})
    bounds = _status_bounds("Netscratch", required=required)
    snap = _health(**status_page.snapshot("kempner_h100", bounds.status))
    healthy, reasons, notes = health_gate.judge(snap, bounds)
    assert healthy == (not required)
    assert any(said in line for line in (reasons if required else notes)), (reasons, notes)


ACTIVE = {"name": "Monthly", "start": "2020-01-01T00:00:00Z", "end": "2099-01-01T00:00:00Z"}


@pytest.mark.parametrize("fields,said", [
    ({"status": "MAJOROUTAGE", "activeMaintenances": "none"}, "Netscratch is MAJOROUTAGE"),
    ({"status": "MAJOROUTAGE", "activeMaintenances": ["x"]}, "Netscratch is MAJOROUTAGE"),
    ({"status": 3, "activeMaintenances": [ACTIVE]}, "Netscratch has maintenance Monthly"),
    ({"activeMaintenances": ["x", ACTIVE]}, "Netscratch has maintenance Monthly"),
    ({"activeMaintenances": [{"name": "Monthly", "start": ACTIVE["start"], "duration": "soon"}]},
     "Netscratch has maintenance Monthly"),
], ids=["outage-beside-maintenance-not-a-list", "outage-beside-maintenance-not-an-object",
        "maintenance-beside-status-not-text", "maintenance-beside-one-not-an-object",
        "maintenance-with-duration-soon"])
@pytest.mark.parametrize("required", [False, True])
def test_the_gate_refuses_on_what_an_entry_can_use_beside_what_it_cannot(monkeypatch, fields,
                                                                        said, required):
    doc = {"components": [dict({"name": "Netscratch", "status": "OPERATIONAL"}, **fields)]}
    monkeypatch.setattr(status_page, "fetch",
                        lambda url, timeout: {} if url.endswith("summary.json") else doc)
    monkeypatch.setattr(status_page, "_CACHE", {})
    bounds = _status_bounds("Netscratch", required=required)
    snap = _health(**status_page.snapshot("kempner_h100", bounds.status))
    healthy, reasons, _ = health_gate.judge(snap, bounds)
    stall = "a service the job depends on is down or in an unknown state, so a stall reads as idle"
    assert not healthy
    assert reasons == (["%s; %s; %s" % (CANNOT_USE, said, stall)] if required
                       else ["%s; %s (%s)" % (said, stall, CANNOT_USE)])


def test_maintenance_in_the_judged_window_refuses():
    end = 1_793_630_000
    snap = _health(window_end=end, **_page(
        components={"Netscratch": "OPERATIONAL"},
        maintenance={"Netscratch": [{"name": "Monthly", "start": end - 600, "end": end + 600}]}))
    healthy, reasons, _ = health_gate.judge(snap, _status_bounds("Netscratch"))
    assert not healthy and "maintenance Monthly" in reasons[0]


RESERVED = "2026-11-10T00:00:00"


@pytest.mark.parametrize("value,said", [
    (None, "maint_reservations is null, not a list"),
    ({}, "maint_reservations is {}, not a list"),
    ("powerwork2", 'maint_reservations is "powerwork2", not a list'),
    (["powerwork2"], 'maint_reservations[0] is "powerwork2", not an object'),
    ([_maint(start=RESERVED)],
     'maint_reservations[0].start is "%s", not a whole number, 0 or more' % RESERVED),
    ([_maint(start=True)], "maint_reservations[0].start is true, not a whole number, 0 or more"),
    ([_maint(start=-1)], "maint_reservations[0].start is -1, not a whole number, 0 or more"),
    ([_maint(end="never")],
     'maint_reservations[0].end is "never", not a whole number, 0 or more, or null'),
    ([_maint(name=5)], "maint_reservations[0].name is 5, not a string"),
    ([{"name": "powerwork2", "end": None}], "maint_reservations[0].start is missing"),
    ([{"start": NOON, "end": None}], "maint_reservations[0].name is missing"),
], ids=["null", "object", "text", "text-entry", "text-start", "true-start", "negative-start",
        "text-end", "number-name", "no-start", "no-name"])
def test_a_maintenance_reservation_of_the_wrong_shape_refuses_the_snapshot(value, said):
    assert health_gate.judge(_disrupted(maint_reservations=value), _bounds()) == (
        False, ["the snapshot is malformed: " + said], [])


def test_a_reservation_without_an_end_or_with_a_null_one_is_well_formed():
    later = NOON + 10 * HOUR
    for reservations in ([{"name": "future", "start": later}],
                         [_maint(start=later, end=None)]):
        assert health_gate.malformed(_disrupted(maint_reservations=reservations)) == []
    healthy, reasons, _ = health_gate.judge(_disrupted(maint_reservations=[_maint(end=None)]),
                                            _bounds())
    assert not healthy and "powerwork2" in reasons[0]


@pytest.mark.parametrize("fields,said", [
    (dict(components="Netscratch"), 'status_page.components is "Netscratch", not an object'),
    (dict(components={"Netscratch": 5}),
     "status_page.components.Netscratch is 5, not a status or a list of statuses"),
    (dict(components={"Netscratch": [None]}),
     "status_page.components.Netscratch is [null], not a status or a list of statuses"),
    (dict(maintenance=[]), "status_page.maintenance is [], not an object"),
    (dict(maintenance={"Netscratch": {"start": 1}}),
     'status_page.maintenance.Netscratch is {"start": 1}, not a list'),
    (dict(maintenance={"Netscratch": [{"start": "soon", "end": None}]}),
     'status_page.maintenance.Netscratch[0].start is "soon", not a whole number, 0 or more'),
    (dict(maintenance={"Netscratch": [{"start": NOON}]}),
     "status_page.maintenance.Netscratch[0].end is missing"),
    (dict(maintenance={"Netscratch": [{"start": NOON, "end": None, "name": 5}]}),
     "status_page.maintenance.Netscratch[0].name is 5, not a string, or null"),
    (dict(missing="Netscratch"), 'status_page.missing is "Netscratch", not a list of names'),
    (dict(unreadable=[1]), "status_page.unreadable is [1], not a list of names"),
    (dict(incidents="outage"),
     'status_page.incidents is "outage", not a list of incidents, or null'),
], ids=["components-text", "states-number", "states-null", "maintenance-list",
        "windows-object", "window-start", "window-no-end", "window-name", "missing-text",
        "unreadable-number", "incidents-text"])
def test_a_status_page_record_with_a_part_of_the_wrong_shape_refuses_the_snapshot(fields, said):
    assert health_gate.judge(_health(**_page(**fields)), _status_bounds("Netscratch")) == (
        False, ["the snapshot is malformed: " + said], [])


def test_a_status_page_record_in_the_shapes_its_reader_takes_is_well_formed():
    page = _page(components={"Netscratch": "OPERATIONAL", "Home": ["OPERATIONAL", ""]},
                 maintenance={"Home": [{"start": NOON, "end": None, "name": None}]},
                 incidents=None)
    assert health_gate.malformed(_health(**page)) == []


@pytest.mark.usefixtures("cancels_jobs")
@pytest.mark.parametrize("over,said", [
    (dict(partition=["kempner_h100"]), 'partition is ["kempner_h100"], not a string'),
    (dict(maint_reservations=[_maint(start=RESERVED)]),
     'maint_reservations[0].start is "%s", not a whole number, 0 or more' % RESERVED),
    (_page(components={"Netscratch": 5}),
     "status_page.components.Netscratch is 5, not a status or a list of statuses"),
], ids=["partition", "reservation", "component"])
def test_a_snapshot_file_with_a_malformed_nested_field_cancels_nothing(tmp_path, monkeypatch,
                                                                       over, said):
    judged, slurm, rows = _decided_after_the_gate(tmp_path, monkeypatch, _health(**over))
    reason = "the snapshot is malformed: " + said
    assert (judged["healthy"], judged["reasons"]) == (False, [reason])
    assert rows == [("skipped", "skipped", "health gate refused: " + reason)]
    assert slurm.asked == [] and slurm.cancelled == []


KILL_READS = [
    (dict(judged_labels="wasteful"), 'judged_labels is "wasteful", not a list of names'),
    (dict(judged_labels=5), "judged_labels is 5, not a list of names"),
    (dict(silent_nodes="n1"), 'silent_nodes is "n1", not a list of names'),
    (dict(problem_nodes=["n1"]), 'problem_nodes is ["n1"], not an object'),
    (dict(problem_nodes={"n1": "drained"}), 'problem_nodes.n1 is "drained", not a list of reasons'),
]

KILL_READS_IDS = ["labels-text", "labels-number", "silent-text", "problems-list",
                  "problem-text"]


@pytest.mark.parametrize("over,said", KILL_READS, ids=KILL_READS_IDS)
def test_a_field_the_kill_stage_reads_of_the_wrong_type_refuses_the_snapshot(over, said):
    assert health_gate.judge(_health(**over), _bounds()) == (
        False, ["the snapshot is malformed: " + said], [])


EDITED_NOW = "the health snapshot reads healthy but fails the gate's checks now: "

EDITS = [
    (dict(window="soon"), _malformed("window", "soon", 'a duration such as "180m"')),
    (dict(reservation_ok="false"), _malformed("reservation_ok", "false", "true or false")),
    (dict(swept_at="yesterday"),
     _malformed("swept_at", "yesterday", 'a UTC time such as "2026-11-11T12:00:00Z"')),
] + [(over, "the snapshot is malformed: " + said) for over, said in KILL_READS]

EDITS_IDS = ["window", "flag", "swept"] + KILL_READS_IDS


@pytest.mark.usefixtures("cancels_jobs")
@pytest.mark.parametrize("edit,said", EDITS, ids=EDITS_IDS)
def test_a_healthy_snapshot_edited_after_the_gate_cancels_nothing(tmp_path, monkeypatch, edit,
                                                                  said):
    read, slurm, rows = _decided_after_the_gate(tmp_path, monkeypatch, _health(), edit=edit)
    assert read["healthy"] is True
    assert rows == [("skipped", "skipped", EDITED_NOW + said)]
    assert slurm.asked == [] and slurm.cancelled == []


@pytest.mark.usefixtures("cancels_jobs")
@pytest.mark.parametrize("edit,said", [EDITS[0], EDITS[1], EDITS[-2]],
                         ids=["window", "flag", "problems-list"])
def test_skipping_the_gate_does_not_lift_the_check_of_an_edited_snapshot(tmp_path, monkeypatch,
                                                                         edit, said):
    _read, slurm, rows = _decided_after_the_gate(tmp_path, monkeypatch, _health(), edit=edit,
                                                 skip=True)
    assert rows == [("skipped", "skipped", "%s; the health snapshot fails the gate's checks, "
                     "which --skip-health-gate does not lift: %s"
                     % (kill_jobs.GATE_SKIPPED, said))]
    assert slurm.asked == [] and slurm.cancelled == []


@pytest.mark.parametrize("reasons,said", [(5, "5"), ([1, "squeue failed"], "1; squeue failed"),
                                          ("squeue failed", "squeue failed")],
                         ids=["number", "list-of-mixed", "text"])
def test_a_refusal_whose_reasons_were_edited_is_still_reported_without_a_raise(reasons, said):
    refused = {"healthy": False, "reasons": reasons, "run_id": "R1"}
    assert kill_jobs.health_block(refused, run_id="R1") == "health gate refused: " + said


def _verdict_cases():
    warned = _health(**_status(**{"/a": {"exit": 1, "warn": ["/a 88% full"]}}))
    return {
        "healthy": (_health(), _bounds(), None, 0),
        "four-refusals": (_health(identity_ok=False, classified_jobs=60, measured_jobs=60,
                                  wasteful_jobs=40, qualified_jobs=40, either_qualified_jobs=40,
                                  coverage=0.1), _bounds(), None, 0),
        "few-series": (_health(slurm_jobs=71, classified_jobs=12, measured_jobs=12),
                       _bounds(), None, 0),
        "no-jobs": (_health(slurm_jobs=0, classified_jobs=0, measured_jobs=0, wasteful_jobs=0,
                            qualified_jobs=0, either_qualified_jobs=0), _bounds(), None, 0),
        "dark": (_health(power_gpus=7, zero_power_gpus=7), _bounds(), None, 0),
        "no-power": (_health(power_gpus=0, zero_power_gpus=0), _bounds(), None, 0),
        "no-power-counts": (_without("power_gpus", "zero_power_gpus"), _bounds(), None, 0),
        "confirmed": (_health(wasteful_jobs=60, qualified_jobs=60, either_qualified_jobs=60),
                      _bounds(), None, 0),
        "gaps": (_health(coverage=0.12), _bounds(), None, 0),
        "history-short": (_health(), _bounds(), None, 2),
        "history-jump": (_health(wasteful_jobs=40, qualified_jobs=40, either_qualified_jobs=40),
                         _bounds(), 0.05, 10),
        "disruption": (_health(disrupted_nodes=20), _bounds(), None, 0),
        "maintenance": (_disrupted(maint_reservations=[_maint()]), _bounds(), None, 0),
        "nodes-now": (_health(nodes_now_ok=False), _bounds(), None, 0),
        "slurm-down": (_health(slurm_ok=False), _bounds(), None, 0),
        "sched-silent": (_health(sched_ok=False), _bounds(), None, 0),
        "sched-queue": (_health(sched_agent_queue=5000), _bounds(), None, 0),
        "silent-nodes": (_health(silent_node_count=10,
                                 silent_nodes=["n%d" % i for i in range(10)]),
                         _bounds(), None, 0),
        "storage-unrun": (_health(), _bounds(storage_paths=["/a"]), None, 0),
        "storage-warn": (warned, _bounds(storage_paths=["/a"]), None, 0),
        "storage-warn-refused": (warned, _bounds(storage_paths=["/a"],
                                                 storage_refuse_on_warn=True), None, 0),
        "page-unread": (_health(**_page(ok=False)), _status_bounds("Netscratch"), None, 0),
        "page-unread-required": (_health(**_page(ok=False)),
                                 _status_bounds("Netscratch", required=True), None, 0),
        "page-outage": (_health(**_page(components={"Netscratch": "MAJOROUTAGE"})),
                        _status_bounds("Netscratch"), None, 0),
        "malformed": (_health(reservation_ok="false", partition_nodes="50"), _bounds(), None, 0),
        "unmeasured": (_health(measured_ok=False, measure_problem="Prometheus did not answer"),
                       _bounds(), None, 0),
    }


VERDICTS = {'healthy': (True,
             [],
             ['no history yet: 0 run(s) recorded, 5 needed',
              'no [health] storage_paths set, so storage was not checked',
              'no [health.status] components apply here, so the status page was not read']),
 'four-refusals': (False,
                   ['squeue failed during the sweep, so names and accounts are blank and never_kill cannot '
                    'match an account',
                    'series for 60 of 100 jobs squeue lists (60%, needs 80%)',
                    '40 of 60 jobs confirmed wasteful (67%, allowed 50% here)',
                    'the confirmed jobs have 10% of their expected samples (needs 50%); mostly gaps, and a '
                    'gap reads as idle'],
                   ['no history yet: 0 run(s) recorded, 5 needed',
                    'no [health] storage_paths set, so storage was not checked',
                    'no [health.status] components apply here, so the status page was not read']),
 'few-series': (False,
                ['series for 12 of 71 jobs squeue lists (17%, needs 80%)'],
                ['no history yet: 0 run(s) recorded, 5 needed',
                 'no [health] storage_paths set, so storage was not checked',
                 'no [health.status] components apply here, so the status page was not read']),
 'no-jobs': (True,
             [],
             ['squeue reported no jobs, so there is nothing to compare against',
              'no jobs were classified',
              'no history yet: 0 run(s) recorded, 5 needed',
              'no [health] storage_paths set, so storage was not checked',
              'no [health.status] components apply here, so the status page was not read']),
 'dark': (False,
          ['7 of 7 GPUs draw under 5 W (100%, allowed 50%); an idle GPU still draws idle power, so this '
           'reads as an exporter fault'],
          ['no history yet: 0 run(s) recorded, 5 needed',
           'no [health] storage_paths set, so storage was not checked',
           'no [health.status] components apply here, so the status page was not read']),
 'no-power': (True,
              [],
              ['no GPU reported POWER_W, so liveness could not be checked',
               'no history yet: 0 run(s) recorded, 5 needed',
               'no [health] storage_paths set, so storage was not checked',
               'no [health.status] components apply here, so the status page was not read']),
 'no-power-counts': (False,
                     ['the snapshot has no per-GPU power counts, so it cannot be ruled out'],
                     ['no history yet: 0 run(s) recorded, 5 needed',
                      'no [health] storage_paths set, so storage was not checked',
                      'no [health.status] components apply here, so the status page was not read']),
 'confirmed': (False,
               ['60 of 100 jobs confirmed wasteful (60%, allowed 50% here)'],
               ['no history yet: 0 run(s) recorded, 5 needed',
                'no [health] storage_paths set, so storage was not checked',
                'no [health.status] components apply here, so the status page was not read']),
 'gaps': (False,
          ['the confirmed jobs have 12% of their expected samples (needs 50%); mostly gaps, and a gap '
           'reads as idle'],
          ['no history yet: 0 run(s) recorded, 5 needed',
           'no [health] storage_paths set, so storage was not checked',
           'no [health.status] components apply here, so the status page was not read']),
 'history-short': (True,
                   [],
                   ['no history yet: 2 run(s) recorded, 5 needed',
                    'no [health] storage_paths set, so storage was not checked',
                    'no [health.status] components apply here, so the status page was not read']),
 'history-jump': (False,
                  ["confirmed share 40% is 8.0x this partition's median of 5% over 10 runs"],
                  ['no [health] storage_paths set, so storage was not checked',
                   'no [health.status] components apply here, so the status page was not read']),
 'disruption': (False,
                ['20 of 50 nodes in kempner_h100 (40%) went down or drained during the 180m window, '
                 'allowed under 30%'],
                ['no history yet: 0 run(s) recorded, 5 needed',
                 'no [health] storage_paths set, so storage was not checked',
                 'no [health.status] components apply here, so the status page was not read']),
 'maintenance': (False,
                 ['maintenance reservation powerwork2 (2026-10-05 02:40 - 2026-10-06 05:40) overlaps '
                  'the 180m window (or ended within the 60m grace); jobs stall during maintenance and '
                  'read as idle'],
                 ['no history yet: 0 run(s) recorded, 5 needed',
                  'no [health] storage_paths set, so storage was not checked',
                  'no [health.status] components apply here, so the status page was not read']),
 'nodes-now': (False,
               ['node states could not be read during the sweep (sinfo or scontrol gave no usable answer), '
                'so a node outage could not be ruled out'],
               ['no history yet: 0 run(s) recorded, 5 needed',
                'no [health] storage_paths set, so storage was not checked',
                'no [health.status] components apply here, so the status page was not read']),
 'slurm-down': (False,
                ['scontrol ping failed during the sweep, so slurmctld state is unknown'],
                ['no history yet: 0 run(s) recorded, 5 needed',
                 'no [health] storage_paths set, so storage was not checked',
                 'no [health.status] components apply here, so the status page was not read']),
 'sched-silent': (True,
                  [],
                  ['no history yet: 0 run(s) recorded, 5 needed',
                   'sdiag gave no figures, so scheduler load was not checked',
                   'no [health] storage_paths set, so storage was not checked',
                   'no [health.status] components apply here, so the status page was not read']),
 'sched-queue': (False,
                 ['slurmctld agent queue holds 5000 requests (allowed 1000); job state is lagging'],
                 ['no history yet: 0 run(s) recorded, 5 needed',
                  'no [health] storage_paths set, so storage was not checked',
                  'no [health.status] components apply here, so the status page was not read']),
 'silent-nodes': (False,
                  ['10 of 40 nodes with jobs reported no GPU metrics (25%, allowed under 10%); an exporter '
                   'or scrape fault reads as idle'],
                  ['no history yet: 0 run(s) recorded, 5 needed',
                   'no [health] storage_paths set, so storage was not checked',
                   'no [health.status] components apply here, so the status page was not read']),
 'storage-unrun': (False,
                   ['the snapshot has no storage check but [health] storage_paths is set'],
                   ['no history yet: 0 run(s) recorded, 5 needed',
                    'no [health.status] components apply here, so the status page was not read']),
 'storage-warn': (True,
                  [],
                  ['no history yet: 0 run(s) recorded, 5 needed',
                   'storage has warnings: /a: /a 88% full',
                   'no [health.status] components apply here, so the status page was not read']),
 'storage-warn-refused': (False,
                          ['storage has warnings: /a: /a 88% full'],
                          ['no history yet: 0 run(s) recorded, 5 needed',
                           'no [health.status] components apply here, so the status page was not read']),
 'page-unread': (True,
                 [],
                 ['no history yet: 0 run(s) recorded, 5 needed',
                  'no [health] storage_paths set, so storage was not checked',
                  'the status page at https://status.example.org could not be read']),
 'page-unread-required': (False,
                          ['the status page at https://status.example.org could not be read'],
                          ['no history yet: 0 run(s) recorded, 5 needed',
                           'no [health] storage_paths set, so storage was not checked']),
 'page-outage': (False,
                 ['Netscratch is MAJOROUTAGE; a service the job depends on is down or in an unknown state, '
                  'so a stall reads as idle'],
                 ['no history yet: 0 run(s) recorded, 5 needed',
                  'no [health] storage_paths set, so storage was not checked']),
 'malformed': (False,
               ['the snapshot is malformed: reservation_ok is "false", not true or false',
                'the snapshot is malformed: partition_nodes is "50", not a whole number, 0 or more'],
               []),
 'unmeasured': (False, ["the sweep measured none of this partition's jobs: Prometheus did not answer"], [])}


CHECK_NAMES = ["identity", "series_ratio", "dark_gpus", "confirmed_share", "coverage",
               "history_jump", "maint_reservation", "partition_disruption", "nodes_now",
               "slurm_control", "scheduler", "silent_nodes", "storage", "status_page"]

CLUSTER_NAMES = {"maint_reservation", "slurm_control", "scheduler", "storage", "status_page"}

CPU_CHECK_NAMES = ("cpu_series_ratio", "cpu_confirmed_share", "cpu_history_jump",
                   "cpu_silent_nodes")

NO_STORAGE = "no [health] storage_paths set, so storage was not checked"

NO_STATUS = "no [health.status] components apply here, so the status page was not read"


def _check(checks, name):
    return next(one for one in checks if one["check"] == name)


def test_examine_reports_each_check_once_in_order():
    checks = health_gate.examine(_health(), _bounds())
    assert [one["check"] for one in checks] == CHECK_NAMES
    assert all(set(one) == {"check", "scope", "outcome", "message"} for one in checks)
    assert {one["check"] for one in checks if one["scope"] == "cluster"} == CLUSTER_NAMES
    assert {one["scope"] for one in checks} == {"cluster", "partition"}
    assert health_gate.CHECK_SCOPES == dict({one["check"]: one["scope"] for one in checks},
                                            **dict.fromkeys(CPU_CHECK_NAMES, "partition"))


def test_examine_marks_the_checks_that_did_not_run_as_unchecked():
    checks = health_gate.examine(_health(), _bounds())
    outcomes = {one["check"]: one["outcome"] for one in checks}
    assert {name for name, outcome in outcomes.items() if outcome == "unchecked"} == {
        "history_jump", "storage", "status_page"}
    assert {outcome for name, outcome in outcomes.items()
            if name not in ("history_jump", "storage", "status_page")} == {"pass"}
    assert _check(checks, "storage")["message"] == NO_STORAGE
    assert _check(checks, "status_page")["message"] == NO_STATUS
    assert _check(checks, "identity")["message"] == ""


@pytest.mark.parametrize("case", list(VERDICTS))
def test_a_verdict_of_the_checks_is_the_verdict_judge_gave_before(case, monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    try:
        health, bounds, median, runs = _verdict_cases()[case]
        assert health_gate.verdict_of(health_gate.examine(health, bounds, median, runs)) == (
            VERDICTS[case])
        health, bounds, median, runs = _verdict_cases()[case]
        assert health_gate.judge(health, bounds, median, runs) == VERDICTS[case]
    finally:
        monkeypatch.undo()
        time.tzset()


@pytest.mark.parametrize("name,case,message", [
    ("dark_gpus", "no-power", "no GPU reported POWER_W, so liveness could not be checked"),
    ("history_jump", "history-short", "no history yet: 2 run(s) recorded, 5 needed"),
    ("scheduler", "sched-silent", "sdiag gave no figures, so scheduler load was not checked"),
    ("storage", "healthy", NO_STORAGE),
    ("status_page", "healthy", NO_STATUS),
    ("status_page", "page-unread", "the status page at https://status.example.org could not "
                                   "be read"),
], ids=["dark_gpus", "history_jump", "scheduler", "storage", "status_page", "status_page_read"])
def test_a_check_that_could_not_run_is_unchecked(name, case, message):
    health, bounds, median, runs = _verdict_cases()[case]
    entry = _check(health_gate.examine(health, bounds, median, runs), name)
    assert (entry["outcome"], entry["message"]) == ("unchecked", message)


@pytest.mark.parametrize("name,case", [("series_ratio", "no-jobs"), ("confirmed_share", "no-jobs"),
                                       ("storage", "storage-warn")])
def test_any_other_note_stays_a_note(name, case):
    health, bounds, median, runs = _verdict_cases()[case]
    assert _check(health_gate.examine(health, bounds, median, runs), name)["outcome"] == "note"


def test_a_required_check_that_did_not_run_refuses():
    required = _bounds(required_checks=["storage"])
    healthy, reasons, notes = health_gate.judge(_health(), required)
    assert not healthy and notes == [
        "no history yet: 0 run(s) recorded, 5 needed", NO_STATUS]
    assert reasons == ["storage is in [health] required_checks but did not run: " + NO_STORAGE]
    entry = _check(health_gate.examine(_health(), required), "storage")
    assert entry["outcome"] == "refused" and entry["message"] == reasons[0]


def test_a_required_check_that_ran_does_not_refuse():
    bounds = _bounds(required_checks=["storage"], storage_paths=["/a"])
    healthy, reasons, _ = health_gate.judge(_health(**_status(**{"/a": {"exit": 0}})), bounds)
    assert healthy and reasons == []


def test_a_required_status_page_that_was_not_read_refuses():
    healthy, reasons, _ = health_gate.judge(_health(), _bounds(required_checks=["status_page"]))
    assert not healthy and reasons == [
        "status_page is in [health] required_checks but did not run: " + NO_STATUS]


@pytest.mark.parametrize("value", [["nope"], ["storage", "nope"], "storage", [1]])
def test_a_required_check_that_is_not_a_check_is_refused(value):
    with pytest.raises(settings.ConfigError, match="required_checks"):
        _bounds(required_checks=value)


def test_a_configured_required_check_that_is_not_a_check_names_its_table():
    with pytest.raises(settings.ConfigError, match=r"\[health\] required_checks.*nope"):
        health_gate.bounds_for("gpu", {"health": {"required_checks": ["nope"]}})
    assert health_gate.bounds_for(
        "gpu", {"health": {"required_checks": ["storage"]}}).required_checks == ["storage"]


def _gate_checks(tmp_path, **kw):
    health = _gated(tmp_path, **kw)
    stored = json.loads((tmp_path / (STEM + ".health.json")).read_text())
    assert stored["checks"] == health["checks"]
    assert health_gate.verdict_of(stored["checks"]) == (
        stored["healthy"], stored["reasons"], stored["notes"])
    return stored["checks"]


def test_the_gate_writes_the_checks_that_give_its_verdict(tmp_path):
    checks = _gate_checks(tmp_path, loaded=[_observed(NOW, 0.9)])
    assert [one["check"] for one in checks] == CHECK_NAMES
    assert _check(checks, "coverage")["outcome"] == "pass"


def test_the_gate_writes_the_coverage_refusal_as_the_coverage_check(tmp_path):
    checks = _gate_checks(tmp_path, unloaded=[_observed(NOW, 0.1)])
    assert _check(checks, "coverage")["outcome"] == "refused"


def test_the_gate_names_observations_that_do_not_match_its_run(tmp_path):
    checks = _gate_checks(tmp_path, loaded=[_observed(EARLIER, 1.0)])
    assert [one["check"] for one in checks] == ["observations"] + CHECK_NAMES
    assert (checks[0]["scope"], checks[0]["outcome"]) == ("partition", "refused")


def test_the_gate_names_a_malformed_snapshot_once_for_each_problem(tmp_path):
    checks = _gate_checks(tmp_path, snapshot=_health(run_id=NOW, reservation_ok="false",
                                                     partition_nodes="50"))
    assert [(one["check"], one["outcome"]) for one in checks] == [("snapshot", "refused")] * 2


def test_the_gate_names_a_sweep_that_measured_nothing(tmp_path):
    checks = _gate_checks(tmp_path, snapshot=_health(
        run_id=NOW, measured_ok=False, measure_problem="down", wasteful_jobs=0,
        qualified_jobs=0, either_qualified_jobs=0))
    assert [one["check"] for one in checks] == ["measured"]


def test_the_gate_names_a_snapshot_it_cannot_read(tmp_path):
    path = tmp_path / (STEM + ".health.json")
    path.write_text("not json")
    health_gate.gate(str(path), table={})
    stored = json.loads(path.read_text())
    assert [(one["check"], one["outcome"]) for one in stored["checks"]] == [
        ("snapshot", "refused")]
    assert health_gate.verdict_of(stored["checks"]) == (False, stored["reasons"], [])


def test_the_gate_puts_the_history_refusal_first_among_the_checks(tmp_path):
    (tmp_path / (STEM + ".jsonl")).write_text(json.dumps(_observed(NOW, 1.0)) + "\n")
    path = tmp_path / (STEM + ".health.json")
    path.write_text(json.dumps(_health(run_id=NOW)))
    stored = health_gate.gate(str(path), table={}, history="the store could not be read")
    assert [one["check"] for one in stored["checks"]] == ["history"] + CHECK_NAMES
    assert stored["reasons"] == ["the store could not be read"]
    assert health_gate.verdict_of(stored["checks"]) == (
        False, stored["reasons"], stored["notes"])


def test_a_snapshot_with_well_formed_checks_is_not_refused_for_them():
    assert health_gate.malformed(_health(checks=health_gate.examine(_health(), _bounds()))) == []
    assert health_gate.malformed(_health()) == []


GOOD_CHECK = {"check": "identity", "scope": "partition", "outcome": "pass", "message": ""}


@pytest.mark.parametrize("checks,said", [
    ("identity", _malformed("checks", "identity", "a list")),
    ([1], _malformed("checks[0]", 1, "an object")),
    ([{"scope": "partition", "outcome": "pass", "message": ""}],
     "the snapshot is malformed: checks[0].check is missing"),
    ([dict(GOOD_CHECK, check=5)], _malformed("checks[0].check", 5, "a string")),
    ([dict(GOOD_CHECK, scope="zone")], _malformed("checks[0].scope", "zone",
                                                  "cluster or partition")),
    ([dict(GOOD_CHECK, outcome="fine")], _malformed("checks[0].outcome", "fine",
                                                    "pass, refused, note or unchecked")),
    ([dict(GOOD_CHECK, message=None)], _malformed("checks[0].message", None, "a string")),
    ([GOOD_CHECK, dict(GOOD_CHECK, outcome=True)],
     _malformed("checks[1].outcome", True, "pass, refused, note or unchecked")),
], ids=["text", "not-an-object", "missing-key", "check", "scope", "outcome", "message",
        "second-entry"])
def test_a_snapshot_with_malformed_checks_is_refused(checks, said):
    healthy, reasons, _ = health_gate.judge(_health(checks=checks), _bounds())
    assert not healthy and reasons == [said]
