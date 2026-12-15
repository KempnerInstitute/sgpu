import dataclasses
from unittest.mock import Mock

import pytest

from sgpu.scope import config, cpu, dcgm, policy, report, select
from sgpu.scope import timeseries as ts
from sgpu.scope.errors import ScopeError
from sgpu.scope.running import Gpu
from sgpu.scope.slurm import JobRecord


def _host(jobid: str = "200") -> ts.JobSeries:
    return ts.JobSeries(
        jobid=jobid, user="bob",
        host={"n2": {2060: {"CPU%": 4.0}, 2000: {"CPU%": 3.0}},
              "n1": {2060: {"CPU%": 2.0}, 2000: {"CPU%": 1.0}}},
        host_breaks={"n1": {2060: {"CPU%"}}})


def _running(host_only: bool) -> ts.SeriesTable:
    return ts.running_combined_table(
        {99: {"jobid": "200", "user": "bob"}}, {}, {},
        [dcgm.spec_named("duty_dcgm")], {99: _host()}, cpu.specs_named(["cpu"]),
        host_only=host_only)


def _combined(host_only: bool, uuids: bool = False, breaks: bool = False) -> ts.SeriesTable:
    return ts.combined_table([_host()], [dcgm.spec_named("duty_dcgm")],
                             cpu.specs_named(["cpu"]), uuids=uuids, breaks=breaks,
                             host_only=host_only)


def test_running_host_rows_follow_node_and_stamp_order() -> None:
    table = _running(True)
    rows = list(table.rows)
    assert [(row[4], row[2], row[-1]) for row in rows] == [
        ("n1", 2000, 1.0), ("n1", 2060, 2.0), ("n2", 2000, 3.0), ("n2", 2060, 4.0)]
    assert all(row[:2] == ["200", "bob"] and row[5:8] == [None, None, None] for row in rows)
    assert all(row[3] == ts._clock(row[2]) for row in rows)


def test_running_host_rows_are_opt_in() -> None:
    assert list(_running(False).rows) == []


def test_running_job_without_host_samples_has_no_row() -> None:
    table = ts.running_combined_table({99: {"jobid": "200"}}, {}, {}, [], {}, [],
                                      host_only=True)
    assert list(table.rows) == []


@pytest.mark.parametrize("card_jobid,host_jobid", [("100", "200"), ("300", "200")])
def test_running_card_rows_are_unchanged_and_jobs_keep_order(
        card_jobid: str, host_jobid: str) -> None:
    jobs = {9: {"jobid": host_jobid, "user": "bob"},
            7: {"jobid": card_jobid, "user": "alice"}}
    gpus = {"GPU-a": Gpu("GPU-a", 7, "n1", 0, "GPU 0", "H200")}
    samples = {"GPU-a": {2000: {"duty_dcgm": 40.0}}}
    collected = {9: _host(host_jobid), 7: _host(card_jobid)}
    specs = [dcgm.spec_named("duty_dcgm")]
    plain = ts.running_combined_table(jobs, samples, gpus, specs, collected,
                                      cpu.specs_named(["cpu"])).records()
    enabled = ts.running_combined_table(jobs, samples, gpus, specs, collected,
                                        cpu.specs_named(["cpu"]), host_only=True).records()
    assert [row for row in enabled if row["GPU"]] == plain
    expected = ([card_jobid] + [host_jobid] * 4 if card_jobid < host_jobid
                else [host_jobid] * 4 + [card_jobid])
    assert [row["JOBID"] for row in enabled] == expected


def test_combined_host_rows_have_empty_gpu_and_uuid_cells_and_host_breaks() -> None:
    table = _combined(True, uuids=True, breaks=True)
    rows = list(table.rows)
    assert [(row[4], row[2]) for row in rows] == [
        ("n1", 2000), ("n1", 2060), ("n2", 2000), ("n2", 2060)]
    assert all(row[5:8] == [None, None, None] and row[9] is None for row in rows)
    assert [row[8] for row in rows] == [
        frozenset(), frozenset({"CPU%"}), frozenset(), frozenset()]
    assert [row[-1] for row in rows] == [1.0, 2.0, 3.0, 4.0]
    assert all(row[:2] == ["200", "bob"] and row[3] == ts._clock(row[2]) for row in rows)


def test_combined_host_rows_are_opt_in() -> None:
    assert list(_combined(False).rows) == []


def test_combined_card_rows_do_not_gain_host_rows() -> None:
    job = _host()
    job.gpus = {"GPU-a": ("n1", "0", "H200")}
    job.gpu = {"GPU-a": {2000: {"GPU%": 40.0}}}
    specs = [dcgm.spec_named("duty_dcgm")]
    plain = ts.combined_table([job], specs, cpu.specs_named(["cpu"]), True).records()
    enabled = ts.combined_table([job], specs, cpu.specs_named(["cpu"]), True,
                                host_only=True).records()
    assert enabled == plain
    assert len(enabled) == 2
    assert all(row["NODE"] == "n1" and row["GPU"] == "0" for row in enabled)


def _finished(monkeypatch: pytest.MonkeyPatch, record: JobRecord,
              host_only: bool = True, fresh: bool = False) -> list[ts.JobSeries]:
    monkeypatch.setattr(ts, "discover_gpus", Mock(return_value=[]))
    return list(ts.finished_gpu(
        [record.jobid], {record.jobid: record}, [dcgm.spec_named("duty_dcgm")],
        Mock(sampling_period=60), None, host_specs=cpu.specs_named(["cpu"]),
        host_only=host_only, fresh=fresh))


def test_finished_gpu_fetches_host_series_without_with_host(
        monkeypatch: pytest.MonkeyPatch, cpu_record: JobRecord,
        capsys: pytest.CaptureFixture[str]) -> None:
    host = Mock(return_value=_host().host)
    monkeypatch.setattr(ts, "host_series", host)
    found, = _finished(monkeypatch, cpu_record)
    assert found.jobid == "200" and found.user == "bob"
    assert found.gpus == {} and found.host == _host().host
    assert host.call_args.kwargs["fresh"] is False
    assert capsys.readouterr().err == ""


def test_fresh_finished_gpu_refuses_failed_discovery(
        monkeypatch: pytest.MonkeyPatch, cpu_record: JobRecord) -> None:
    discovery = Mock(side_effect=ts.DiscoveryFailed("query timed out"))
    host = Mock()
    monkeypatch.setattr(ts, "discover_gpus", discovery)
    monkeypatch.setattr(ts, "host_series", host)
    with pytest.raises(ScopeError, match="GPU discovery failed"):
        list(ts.finished_gpu(["200"], {"200": cpu_record}, [], Mock(sampling_period=60),
                             None, fresh=True, host_only=True))
    assert discovery.call_args.kwargs == {"strict": True}
    host.assert_not_called()


@pytest.mark.parametrize("samples", [{}, {"n1": {}}])
def test_finished_gpu_without_host_samples_warns_and_skips(
        monkeypatch: pytest.MonkeyPatch, cpu_record: JobRecord,
        capsys: pytest.CaptureFixture[str], samples: dict[str, dict[int, dict]]) -> None:
    monkeypatch.setattr(ts, "host_series", Mock(return_value=samples))
    assert _finished(monkeypatch, cpu_record) == []
    assert capsys.readouterr().err == "warn: job 200 has no GPU samples\n"


def test_finished_gpu_host_fetch_is_opt_in(
        monkeypatch: pytest.MonkeyPatch, cpu_record: JobRecord,
        capsys: pytest.CaptureFixture[str]) -> None:
    host = Mock(return_value=_host().host)
    monkeypatch.setattr(ts, "host_series", host)
    assert _finished(monkeypatch, cpu_record, host_only=False) == []
    host.assert_not_called()
    assert capsys.readouterr().err == "warn: job 200 has no GPU samples\n"


def test_finished_gpu_keeps_fresh_host_breaks_and_failed_queries(
        monkeypatch: pytest.MonkeyPatch, cpu_record: JobRecord) -> None:
    def host(*args: object, fresh: bool, breaks: ts.Breaks,
             failed: dict[str, str]) -> dict[str, dict[int, dict]]:
        assert fresh
        breaks.update({"n1": {2060: {"CPU%"}}})
        failed["CPU%"] = "the CPU% range query failed: query timed out"
        return {}

    monkeypatch.setattr(ts, "host_series", host)
    found, = _finished(monkeypatch, cpu_record, fresh=True)
    assert found.gpus == {} and found.host == {}
    assert found.host_breaks == {"n1": {2060: {"CPU%"}}}
    assert found.failed == {"CPU%": "the CPU% range query failed: query timed out"}


def _steady(rates: dict[str, float], first: int) -> ts.JobSeries:
    return ts.JobSeries(
        jobid="200", user="bob",
        host={node: {first + 60 * at: {"CPU%": rate} for at in range(61)}
              for node, rate in rates.items()})


def _measure(monkeypatch: pytest.MonkeyPatch, record: JobRecord, running: bool,
             host_only: bool, series: ts.JobSeries | None = None,
             elapsed: int = 100) -> select.Measurement | None:
    series = series or _host()
    record = dataclasses.replace(record, end=record.start + elapsed, duration=elapsed)
    monkeypatch.setattr(select, "client_from_config", Mock(return_value=Mock(sampling_period=60)))
    monkeypatch.setattr(select, "store_backend", Mock(return_value=None))
    monkeypatch.setattr(select, "fetch_jobs", Mock(return_value={
        99: {"jobid": "200", "user": "bob", "start_epoch": 2000, "elapsed_seconds": elapsed}}))
    monkeypatch.setattr(select, "discover_gpus", Mock(return_value={}))
    monkeypatch.setattr(select, "collect_timeseries", Mock(return_value={}))
    monkeypatch.setattr(ts, "running_host", Mock(return_value={99: series}))
    monkeypatch.setattr(select, "select_jobs", Mock(return_value=(["200"], "fake")))
    monkeypatch.setattr(select, "fetch", Mock(return_value={"200": record}))
    monkeypatch.setattr(ts, "discover_gpus", Mock(return_value=[]))
    monkeypatch.setattr(ts, "host_series", Mock(return_value=series.host))
    request = (select.Request(mode=select.RUNNING, user="bob") if running
               else select.Request(mode=select.JOBIDS, jobids=["200"]))
    return select.measure_timeseries(
        request, config.get_config(), None, 1, [dcgm.spec_named("duty_dcgm")], 60,
        window=3600, host_specs=cpu.specs_named(["cpu"]), host_only=host_only)


@pytest.mark.parametrize("running", [False, True])
def test_measure_timeseries_includes_host_rows(
        monkeypatch: pytest.MonkeyPatch, cpu_record: JobRecord, running: bool) -> None:
    found = _measure(monkeypatch, cpu_record, running, True)
    assert found is not None
    assert len(found.rows) == 4
    assert [(row["NODE"], row["EPOCH"], row["CPU%"]) for row in found.rows] == [
        ("n1", 2000, 1.0), ("n1", 2060, 2.0), ("n2", 2000, 3.0), ("n2", 2060, 4.0)]
    assert all(row["JOBID"] == "200" and row["USER"] == "bob" and row["GPU"] == ""
               and row["MODEL"] == "" and row["GPU%"] is None for row in found.rows)


@pytest.mark.parametrize("running", [False, True])
def test_measure_timeseries_host_rows_are_opt_in(
        monkeypatch: pytest.MonkeyPatch, cpu_record: JobRecord, running: bool) -> None:
    assert _measure(monkeypatch, cpu_record, running, False) is None


@pytest.mark.parametrize("running", [False, True])
def test_host_measurement_passes_classification_verification_and_reporting(
        monkeypatch: pytest.MonkeyPatch, cpu_record: JobRecord, running: bool) -> None:
    found = _measure(monkeypatch, cpu_record, running, True,
                     series=_steady({"n1": 0.5, "n2": 2.5}, first=5600), elapsed=7200)
    assert found is not None
    options = report.RenderOptions(window=3600)
    classified = policy.classify_units(found.rows, found.columns, options,
                                       runtimes=found.runtimes)
    verdict, = classified.verdicts
    assert (verdict.cpu_label, verdict.gpu_label, verdict.withheld, verdict.found["gpus"]) == (
        "wasteful", policy.NO_DATA, "", set())
    data = policy.verify_window(found.rows, found.metrics, options,
                                 runtimes=found.runtimes, step=60)
    assert data is not None
    judged = policy.job_verdict(data)
    assert (judged.cpu_name, judged.gpu_name, judged.withheld) == (
        "inefficient", policy.NO_DATA, "")
    assert report.verdict_lines(data)


@pytest.mark.parametrize("host_only", [False, True])
def test_stored_host_series_is_given_only_when_requested(
        monkeypatch: pytest.MonkeyPatch, cpu_record: JobRecord,
        capsys: pytest.CaptureFixture[str], host_only: bool) -> None:
    backend = Mock(series=Mock(return_value=_host()))
    client = Mock(side_effect=AssertionError("stored series must not fetch"))
    found = list(select._finished_series(
        backend, ["200"], {"200": cpu_record}, [dcgm.spec_named("duty_dcgm")],
        client, None, report.RenderOptions(), 60, ts.UnitFilter(), with_host=True,
        host_only=host_only))
    assert found == ([_host()] if host_only else [])
    assert capsys.readouterr().err == ("" if host_only else "warn: job 200 has no GPU samples\n")
