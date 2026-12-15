import math

import pytest

from sgpu.scope import policy, running, timeseries
from sgpu.scope.dcgm import spec_named
from sgpu.scope.errors import NoRunningJob, ScopeError
from sgpu.scope.report import RenderOptions
from sgpu.scope.running import (
    Gpu,
    RunningSelection,
    add_derived,
    aggregate_by_job,
    collect_averaged,
    collect_instant,
    collect_timeseries,
    discover_gpus,
    fetch_jobs,
    job_sort_key,
    per_gpu_by_node_minor,
    per_node_pooled,
    running_records,
)

CARD = Gpu("GPU-a", 7, "n1", 0, "GPU 0", "NVIDIA H200")


def _job(raw, **overrides):
    job = {"jobid": str(raw), "user": "alice", "node": "n1", "group": "g", "name": "train",
           "gres": "gres/gpu:1", "cpus": "4", "account": "lab", "partition": "gpu",
           "start_time": "2026-11-06T09:00:00", "start_epoch": 1000,
           "elapsed_seconds": 600}
    job.update(overrides)
    return job


class Recording:
    sampling_period = 60

    def __init__(self, answer=None):
        self.answer = answer or (lambda query: [])
        self.asked = []

    def query(self, query, at, timeout=None):
        self.asked.append(query)
        found = self.answer(query)
        if isinstance(found, Exception):
            raise found
        return found

    def query_range(self, query, start, end, step, timeout=None):
        return self.query(query, start, timeout)


def _instant(by_metric):
    def answer(query):
        for metric, found in by_metric.items():
            if query.startswith(metric):
                return found
        return []
    return answer


@pytest.fixture
def labeled(monkeypatch):
    monkeypatch.setattr("sgpu.scope.config.gpu_job_label", lambda: "hpc_job")
    monkeypatch.setattr("sgpu.scope.config.gpu_job_label_series",
                        lambda: "DCGM_FI_PROF_SM_ACTIVE")


def test_a_selection_without_a_runtime_floor_is_described_as_just_running():
    assert RunningSelection(min_elapsed=0).describe() == "running"


def test_an_array_index_that_is_not_a_number_sorts_ahead_of_numbered_elements():
    assert job_sort_key({"jobid": "123_[4-9]"}) == (123, -1)
    ordered = sorted(["123_2", "123_[4-9]", "122"], key=lambda j: job_sort_key({"jobid": j}))
    assert ordered == ["122", "123_[4-9]", "123_2"]


@pytest.mark.parametrize("answer", ["", None])
def test_named_jobs_that_are_not_running_point_at_the_historical_views(monkeypatch, answer):
    monkeypatch.setattr(running, "run_capture",
                        lambda cmd, timeout, what, soft=False: answer)
    with pytest.raises(NoRunningJob) as exc:
        fetch_jobs(RunningSelection(jobids=["41", "42"]), 5)
    assert "no running job matches 41, 42" in str(exc.value)
    assert "sgpu scope -j 41" in str(exc.value)


def test_a_selection_without_a_user_asks_squeue_for_everyone(monkeypatch):
    seen = []

    def capture(cmd, timeout, what, soft=False):
        seen.append(cmd)
        return "1|1|alice|n1|g|gpu:1|4|2026-11-06T09:00:00|lab|gpu|train\n"

    monkeypatch.setattr(running, "run_capture", capture)
    jobs = fetch_jobs(RunningSelection(min_elapsed=0), 5)
    assert "-u" not in seen[0] and "-A" not in seen[0] and "-p" not in seen[0]
    assert [job["user"] for job in jobs.values()] == ["alice"]


def test_an_unreadable_ownership_series_is_an_error_naming_the_cause():
    client = Recording(lambda query: RuntimeError("503 Service Unavailable"))
    with pytest.raises(ScopeError) as exc:
        discover_gpus(client, {1: _job(1)}, None)
    assert "could not read GPU ownership from Prometheus: 503 Service Unavailable" in str(
        exc.value)


def test_join_rows_that_cannot_be_tied_to_one_card_of_a_running_job_are_skipped(capsys):
    rows = [
        {"metric": {"host": "n1", "uuid": "GPU-a", "minor_number": "0"}, "value": [0, "1"]},
        {"metric": {"host": "n1", "uuid": "GPU-b", "minor_number": "1"}, "value": [0, "x"]},
        {"metric": {"host": "n1", "uuid": "GPU-c", "minor_number": "2"}},
        {"metric": {"host": "n1", "uuid": "GPU-d", "minor_number": "3"}, "value": [0, "99"]},
        {"metric": {"host": "n1", "minor_number": "4"}, "value": [0, "1"]},
        {"metric": {"host": "n1", "uuid": "GPU-f"}, "value": [0, "1"]},
        {"metric": {"host": "n1", "uuid": "GPU-g", "minor_number": "x"}, "value": [0, "1"]},
    ]
    got = discover_gpus(Recording(lambda query: rows), {1: _job(1)}, None)
    assert got == {"GPU-a": Gpu("GPU-a", 1, "n1", 0, "GPU 0", "")}
    err = capsys.readouterr().err
    assert err.startswith("note: 1 GPU card(s) named no valid Slurm job id in nvidia_gpu_jobId, "
                          "such as GPU-b;")
    assert err.count("note:") == 1


@pytest.mark.usefixtures("labeled")
def test_a_failing_fallback_query_recovers_nothing_for_the_unclaimed_job(capsys):
    def answer(query):
        if "hpc_job" in query:
            return RuntimeError("timeout")
        return []

    assert discover_gpus(Recording(answer), {1: _job(1)}, None) == {}
    assert "resolved through" not in capsys.readouterr().err


@pytest.mark.usefixtures("labeled")
def test_fallback_rows_that_name_no_usable_card_or_job_are_skipped(capsys):
    labeled_rows = [
        {"UUID": "GPU-a", "gpu": "0", "host": "n1", "modelName": "NVIDIA H200",
         "hpc_job": "1"},
        {"UUID": "GPU-b", "gpu": "1", "host": "n1", "hpc_job": "abc"},
        {"UUID": "GPU-c", "gpu": "2", "host": "n1"},
        {"gpu": "3", "host": "n1", "hpc_job": "1"},
        {"UUID": "GPU-e", "gpu": "x", "host": "n1", "hpc_job": "1"},
        {"UUID": "GPU-f", "gpu": "5", "host": "n1", "hpc_job": "7"},
    ]

    def answer(query):
        if "hpc_job" in query:
            return [{"metric": labels, "value": [0, "1"]} for labels in labeled_rows]
        return []

    got = discover_gpus(Recording(answer), {1: _job(1)}, None)
    assert got == {"GPU-a": Gpu("GPU-a", 1, "n1", 0, "GPU 0", "NVIDIA H200")}
    assert "1 job(s) resolved through the hpc_job label" in capsys.readouterr().err


@pytest.mark.parametrize("averaged", [False, True])
def test_running_nvlink_units_and_missing_memory_temperature(averaged):
    specs = [spec_named("nvlink"), spec_named("memtemp")]

    def answer(query):
        for spec, raw in zip(specs, (1000, 0)):
            if spec.metric in query:
                return [{"metric": {"UUID": "GPU-a"}, "value": [0, str(raw)]}]
        return []

    client = Recording(answer)
    if averaged:
        metrics = collect_averaged(client, {7: _job(7)}, {"GPU-a": CARD}, specs, None, 2)
    else:
        metrics = collect_instant(client, {"GPU-a": CARD}, specs, None)
    assert metrics[7]["GPU-a"] == {"nvlink": pytest.approx(1048.576), "memtemp": None}


@pytest.mark.parametrize("name,raw,expected", [("memtemp", 0, None), ("memtemp", 61, 61),
                                             ("nvlink", 1000, 1048.576),
                                             ("temp", 0, 0)])
def test_running_series_metric_units_and_zero_readings(name, raw, expected):
    spec = spec_named(name)
    found = [{"metric": {"UUID": "GPU-a"}, "values": [[1000, str(raw)]]}]
    samples = collect_timeseries(Recording(lambda query: found), {7: _job(7)}, {"GPU-a": CARD},
                                 [spec], None, 2)
    value = samples["GPU-a"][1000][name]
    if expected is None:
        assert math.isnan(value)
    else:
        assert value == pytest.approx(expected)


def test_a_sample_that_is_not_a_number_is_kept_as_missing_rather_than_dropped():
    smact = spec_named("smact")
    client = Recording(_instant({"DCGM_FI_PROF_SM_ACTIVE": [
        {"metric": {"UUID": "GPU-a"}, "value": [0, "not-a-number"]}]}))
    metrics = collect_instant(client, {"GPU-a": CARD}, [smact], None)
    assert metrics[7]["GPU-a"] == {"smact": None}


def test_a_metric_whose_instant_query_fails_is_left_out():
    smact, power = spec_named("smact"), spec_named("power")
    client = Recording(_instant({
        "DCGM_FI_PROF_SM_ACTIVE": RuntimeError("timeout"),
        "DCGM_FI_DEV_POWER_USAGE": [{"metric": {"UUID": "GPU-a"}, "value": [0, "300"]}]}))
    metrics = collect_instant(client, {"GPU-a": CARD}, [smact, power], None)
    assert metrics[7]["GPU-a"] == {"power": 300.0 * power.scale}


def test_averaging_skips_a_job_whose_runtime_is_unknown_without_querying(capsys):
    client = Recording()
    metrics = collect_averaged(client, {7: _job(7, elapsed_seconds=None)}, {"GPU-a": CARD},
                               [spec_named("smact")], None, 2)
    assert dict(metrics) == {}
    assert client.asked == []
    assert "skipping average for job 7: unknown runtime" in capsys.readouterr().err


def test_an_average_whose_query_fails_leaves_only_that_metric_out():
    smact, power = spec_named("smact"), spec_named("power")

    def answer(query):
        if "DCGM_FI_PROF_SM_ACTIVE" in query:
            return RuntimeError("timeout")
        return [{"metric": {"UUID": "GPU-a"}, "value": [0, "250"]}]

    metrics = collect_averaged(Recording(answer), {7: _job(7)}, {"GPU-a": CARD},
                               [smact, power], None, 2)
    assert metrics[7]["GPU-a"] == {"power": 250.0 * power.scale}


def test_derived_columns_are_added_only_when_their_inputs_were_asked_for():
    results = {7: {"GPU-a": {"smact": 50.0}}}
    add_derived(results, [spec_named("smact")])
    assert results == {7: {"GPU-a": {"smact": 50.0}}}


def test_series_are_not_requested_for_a_job_whose_start_is_unknown(capsys):
    client = Recording()
    samples = collect_timeseries(client, {7: _job(7, start_epoch=None)}, {"GPU-a": CARD},
                                 [spec_named("smact")], None, 2)
    assert dict(samples) == {}
    assert client.asked == []
    assert "skipping timeseries for job 7: unknown runtime" in capsys.readouterr().err


def test_range_points_for_other_jobs_cards_are_dropped_and_unparsable_values_kept_invalid():
    smact = spec_named("smact")
    gpus = {"GPU-a": CARD, "GPU-b": Gpu("GPU-b", 8, "n2", 0, "GPU 0")}
    found = [
        {"metric": {"UUID": "GPU-a"},
         "values": [[1000, "0.5"], ["late", "0.1"], [1060, "oops"], [1120, "0.75"]]},
        {"metric": {"UUID": "GPU-z"}, "values": [[1000, "0.1"]]},
        {"metric": {"UUID": "GPU-b"}, "values": [[1000, "0.1"]]},
    ]
    jobs = {7: _job(7), 8: _job(8, elapsed_seconds=0)}
    samples = collect_timeseries(Recording(lambda query: found), jobs, gpus, [smact], None, 2)
    held = {uuid: dict(by_stamp) for uuid, by_stamp in samples.items()}
    assert sorted(held) == ["GPU-a"] and sorted(held["GPU-a"]) == [1000, 1060, 1120]
    assert held["GPU-a"][1000] == {"smact": 0.5 * smact.scale}
    assert held["GPU-a"][1120] == {"smact": 0.75 * smact.scale}
    assert math.isnan(held["GPU-a"][1060]["smact"])


@pytest.mark.parametrize("first,second", [("NaN", "0.25"), ("0.25", "NaN")],
                         ids=["number-last", "number-first"])
def test_a_number_from_any_series_of_a_card_wins_over_an_invalid_reading(first, second):
    smact = spec_named("smact")
    found = [{"metric": {"UUID": "GPU-a"}, "values": [[1000, first]]},
             {"metric": {"UUID": "GPU-a"}, "values": [[1000, second]]}]
    samples = collect_timeseries(Recording(lambda query: found), {7: _job(7)}, {"GPU-a": CARD},
                                 [smact], None, 2)
    assert {uuid: dict(by_stamp) for uuid, by_stamp in samples.items()} == {
        "GPU-a": {1000: {"smact": 0.25 * smact.scale}}}


@pytest.mark.parametrize("reading,label,withheld", [
    ("NaN", "no-data", "no valid reading"),
    ("+Inf", "no-data", "no valid reading"),
    ("busy", "no-data", "no valid reading"),
    (None, "wasteful", ""),
], ids=["nan", "inf", "text", "absent"])
def test_a_running_metric_answered_with_no_numeric_reading_withholds_the_grade(reading, label,
                                                                             withheld):
    specs = [spec_named("duty_dcgm"), spec_named("smact")]

    def answer(query):
        if query.startswith(specs[1].metric):
            if reading is None:
                return []
            value = reading
        else:
            value = "0"
        return [{"metric": {"UUID": "GPU-a"},
                 "values": [[1000 + 60 * index, value] for index in range(10)]}]

    jobs, gpus = {7: _job(7)}, {"GPU-a": CARD}
    samples = collect_timeseries(Recording(answer), jobs, gpus, specs, None, 2)
    table = timeseries.running_combined_table(jobs, samples, gpus, specs, {}, None)
    verdicts = policy.classify_units(table.records(), table.headers, RenderOptions(),
                                     level="job").verdicts
    assert [(unit.label, unit.gpu_label, unit.withheld) for unit in verdicts] == [
        (label, label, withheld)]


def test_a_running_series_whose_query_failed_is_warned_about_as_unknown(capsys):
    smact, power = spec_named("smact"), spec_named("power")
    found = [{"metric": {"UUID": "GPU-a"}, "values": [[1000, "250"]]}]

    def answer(query):
        return RuntimeError("query timed out") if query.startswith(smact.metric) else found

    samples = collect_timeseries(Recording(answer), {7: _job(7)}, {"GPU-a": CARD},
                                 [smact, power], None, 2)
    assert {uuid: dict(by_stamp) for uuid, by_stamp in samples.items()} == {
        "GPU-a": {1000: {"power": 250.0 * power.scale}}}
    assert capsys.readouterr().err == (
        "warn: job 7: the SM_ACT% range query failed: RuntimeError: query timed out; its "
        "readings are unknown, not absent\n")


def test_a_lost_running_series_query_leaves_the_rest_of_its_job_unasked(capsys):
    smact, power = spec_named("smact"), spec_named("power")
    client = Recording(lambda query: TimeoutError("timed out"))
    collect_timeseries(client, {7: _job(7)}, {"GPU-a": CARD}, [smact, power], None, 1)
    assert len(client.asked) == 1
    assert capsys.readouterr().err == (
        "warn: job 7: the SM_ACT% range query failed: TimeoutError: timed out; its readings "
        "are unknown, not absent\n"
        "warn: job 7: the POWER_W range query failed: not asked after an earlier query was "
        "lost: TimeoutError: timed out; its readings are unknown, not absent\n")


def test_a_derived_column_without_its_inputs_is_left_out_of_the_job_figure():
    mem, memtot = spec_named("mem"), spec_named("memtot")
    per_job = aggregate_by_job({7: {"GPU-a": {"mem": 40.0}}}, [mem, memtot])
    assert per_job == {7: {mem.header: 40.0}}


def test_a_card_with_no_samples_gets_no_per_card_or_per_node_row():
    smact = spec_named("smact")
    gpus = {"GPU-a": CARD, "GPU-b": Gpu("GPU-b", 7, "n2", 0, "GPU 0", "NVIDIA H200")}
    metrics = {7: {"GPU-a": {"smact": 50.0}}}
    assert list(per_gpu_by_node_minor(metrics, gpus, [smact])[7]) == [("n1", "0")]
    assert list(per_node_pooled(metrics, gpus, [smact])[7]) == ["n1"]


def test_running_records_look_up_host_figures_for_jobs_with_a_known_runtime(monkeypatch):
    asked = {}

    def host_stats_many(elapsed_by_job, at, client, timeout, failed=None):
        asked.update(elapsed_by_job)
        return {7: {"n1": {"cpus": 4, "total_time": 1200}}}

    monkeypatch.setattr(running, "host_stats_many", host_stats_many)
    records = running_records({7: _job(7), 8: _job(8, elapsed_seconds=None)}, {}, {}, [],
                              client=object())
    assert asked == {7: 600}
    assert records["7"].stats == {"total_time": 600,
                                  "nodes": {"n1": {"cpus": 4, "total_time": 1200}}}
    assert (records["7"].start, records["7"].end) == (1000, 1600)
    assert records["8"].stats == {} and records["8"].runtime == "-"
