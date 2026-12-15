import contextlib
import dataclasses
import io
import re
import time

import pytest

from sgpu.scope import config as config_module
from sgpu.scope import cpu, dcgm, job_eff, source
from sgpu.scope import select as select_mod
from sgpu.scope.dcgm import JobGpuData
from sgpu.scope.errors import ScopeError, SlurmTimeout
from sgpu.scope.extra_metric import SlurmMetrics
from sgpu.scope.job_ave_stats import needs_fill
from sgpu.scope.report import RenderOptions, SummaryRenderer
from sgpu.scope.rows import build_rows
from sgpu.scope.select import (
    FINISHED,
    JOBIDS,
    RUNNING,
    Request,
    emit_timeseries,
    jobstats_specs,
    resolve,
    sacct_selection,
)
from sgpu.scope.slurm import TIMESTAMP_FORMAT, JobRecord

GIB = 1024 ** 3


def _cfg():
    from sgpu.scope import config
    return config.get_config()


def test_days_becomes_a_real_window():
    selection = sacct_selection(Request(mode=FINISHED, days=1, user="alice"))
    assert selection.starttime and selection.endtime
    start = time.mktime(time.strptime(selection.starttime, TIMESTAMP_FORMAT))
    end = time.mktime(time.strptime(selection.endtime, TIMESTAMP_FORMAT))
    assert 0.9 * 86400 <= end - start <= 1.1 * 86400
    assert selection.days == 1


def test_days_window_scales():
    selection = sacct_selection(Request(mode=FINISHED, days=7, user="alice"))
    start = time.mktime(time.strptime(selection.starttime, TIMESTAMP_FORMAT))
    end = time.mktime(time.strptime(selection.endtime, TIMESTAMP_FORMAT))
    assert 6.9 * 86400 <= end - start <= 7.1 * 86400


def test_starttime_alone_closes_at_the_next_midnight():
    selection = sacct_selection(Request(mode=FINISHED, starttime="2026-07-15", user="alice"))
    assert selection.starttime == "2026-07-15T00:00:00"
    assert selection.endtime == "2026-07-16T00:00:00"


def test_explicit_window_is_left_alone():
    selection = sacct_selection(Request(mode=FINISHED, starttime="2026-07-15",
                                        endtime="2026-07-20", user="alice"))
    assert (selection.starttime, selection.endtime) == ("2026-07-15T00:00:00",
                                                        "2026-07-20T00:00:00")


def test_lastn_leaves_its_window_to_the_ladder():
    selection = sacct_selection(Request(mode=FINISHED, lastn=5, user="alice"))
    assert selection.lastn == 5
    assert selection.starttime is None and selection.endtime is None


def test_sacct_selection_carries_every_filter():
    request = Request(mode=FINISHED, days=3, lastn=None, user="alice",
                      account="kempner_lab", partition="kempner", state="failed")
    selection = sacct_selection(request)
    assert selection.days == 3 and selection.user == "alice"
    assert selection.account == "kempner_lab" and selection.partition == "kempner"
    assert selection.state == "failed"


def test_sacct_selection_passes_all_users_through():
    selection = sacct_selection(Request(mode=FINISHED, all_users=True, user=None))
    assert selection.all_users and selection.user is None


def test_running_selection_carries_every_filter():
    selection = select_mod._running_selection(
        Request(mode=RUNNING, user="alice", account="kempner_lab",
                partition="kempner", min_elapsed=600))
    assert selection.user == "alice" and selection.account == "kempner_lab"
    assert selection.partition == "kempner" and selection.min_elapsed == 600


def test_historical_yields_one_chunk_per_batch(monkeypatch, gpu_record, stream_window):
    rec2 = dataclasses.replace(gpu_record, jobid="101")
    records = {"100": gpu_record, "101": rec2}
    stream_window([(["100"], records), (["101"], records)])
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    monkeypatch.setattr(select_mod, "compute_dcgm",
                        lambda r, ids, *a, **k: {j: ({"SM_ACT%": 1.0}, {}) for j in ids})

    selected = resolve(Request(mode=FINISHED, user="alice"), _cfg(), None, 1, dcgm.catalog().default_specs)
    chunks = list(selected.chunks)
    assert [ids for ids, _r, _d in chunks] == [["100"], ["101"]]
    assert all(dcgm for _i, _r, dcgm in chunks)


def test_historical_skips_prometheus_without_specs(monkeypatch, gpu_record, stream_window):
    stream_window([(["100"], {"100": gpu_record})])
    monkeypatch.setattr(select_mod, "fetch", lambda i, t, **_kw: {"100": gpu_record})

    def boom(*a, **k):
        raise AssertionError("no Prometheus client for a --cpu report")

    monkeypatch.setattr(select_mod, "client_from_config", boom)
    monkeypatch.setattr(select_mod, "compute_dcgm", boom)
    selected = resolve(Request(mode=FINISHED, user="alice"), _cfg(), None, 1, None)
    assert [d for _i, _r, d in selected.chunks] == [{}]


def test_explicit_jobids_do_not_stream(monkeypatch, cpu_record):
    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (["111"], "1 job ID(s)"))
    monkeypatch.setattr(select_mod, "fetch", lambda i, t, **_kw: {"111": cpu_record})

    def no_stream(*a, **k):
        raise AssertionError("explicit IDs render in one pass")

    monkeypatch.setattr(select_mod, "fetch_chunks", no_stream)
    selected = resolve(Request(mode=JOBIDS, jobids=["111"], user="alice"),
                       _cfg(), None, 1, None)
    assert [ids for ids, _r, _d in selected.chunks] == [["111"]]


def test_emit_timeseries_dispatches_to_cpu_for_a_finished_request(monkeypatch, gpu_record):
    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (["100"], "x"))
    monkeypatch.setattr(select_mod, "fetch", lambda i, t, **_kw: {"100": gpu_record})
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    calls = []
    monkeypatch.setattr(select_mod, "cpu_timeseries",
                        lambda *a, **k: calls.append(("cpu", a, k)))

    def boom(*a, **k):
        raise AssertionError("the GPU/DCGM emitter must not run for a --cpu --ts request")
    monkeypatch.setattr(select_mod, "dcgm_timeseries", boom)

    emit_timeseries(Request(mode=FINISHED, user="alice"), _cfg(), None, 1, dcgm.catalog().default_specs,
                    None, RenderOptions(view="cpu"))
    assert len(calls) == 1


def test_emit_timeseries_still_dispatches_gpu_when_not_cpu_view(monkeypatch, gpu_record):
    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (["100"], "x"))
    monkeypatch.setattr(select_mod, "fetch", lambda i, t, **_kw: {"100": gpu_record})
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    calls = []
    monkeypatch.setattr(select_mod, "dcgm_timeseries",
                        lambda *a, **k: calls.append(("dcgm", a, k)))

    def boom(*a, **k):
        raise AssertionError("the CPU emitter must not run for a plain --ts request")
    monkeypatch.setattr(select_mod, "cpu_timeseries", boom)

    emit_timeseries(Request(mode=FINISHED, user="alice"), _cfg(), None, 1, dcgm.catalog().default_specs,
                    None, RenderOptions(view="all"))
    assert len(calls) == 1


def test_emit_timeseries_dispatches_to_cpu_for_a_running_request(monkeypatch):
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, t: dict(JOBS))
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    calls = []
    monkeypatch.setattr(select_mod, "running_cpu_timeseries",
                        lambda *a, **k: calls.append(("running_cpu", a, k)))
    monkeypatch.setattr(select_mod.timeseries, "running_host", lambda *a, **k: {})

    def boom(*a, **k):
        raise AssertionError("GPU discovery must not run for a --cpu --ts request")
    monkeypatch.setattr(select_mod, "discover_gpus", boom)
    monkeypatch.setattr(select_mod, "collect_timeseries", boom)

    emit_timeseries(Request(mode=RUNNING, user="alice"), _cfg(), None, 1, dcgm.catalog().default_specs,
                    None, RenderOptions(view="cpu"))
    assert len(calls) == 1


def _stub_running_cpu(monkeypatch, jobs):
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, t: dict(jobs))
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    monkeypatch.setattr(select_mod, "running_cpu_timeseries", lambda *a, **k: None)
    monkeypatch.setattr(select_mod.timeseries, "running_host", lambda *a, **k: {})


def test_emit_timeseries_reports_how_old_each_running_job_is(monkeypatch):
    _stub_running_cpu(monkeypatch, JOBS)
    got = emit_timeseries(Request(mode=RUNNING, user="alice"), _cfg(), None, 1,
                          dcgm.catalog().default_specs, None, RenderOptions(view="cpu"))
    assert got == {"7": job_eff.JobRuntime(elapsed=100, unfinished=True, start=1000)}


def test_the_runtime_map_is_keyed_as_the_series_spells_the_jobid(monkeypatch):
    _stub_running_cpu(monkeypatch, {9: {"jobid": "41220635_0", "user": "alice",
                                        "node": "n1", "name": "train",
                                        "start_epoch": 1000, "elapsed_seconds": 5400}})
    got = emit_timeseries(Request(mode=RUNNING, user="alice"), _cfg(), None, 1,
                          dcgm.catalog().default_specs, None, RenderOptions(view="cpu"))
    assert list(got) == ["41220635_0"]


def test_emit_timeseries_reports_a_finished_job_as_finished(monkeypatch, gpu_record):
    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (["100"], "x"))
    monkeypatch.setattr(select_mod, "fetch", lambda i, t, **_kw: {"100": gpu_record})
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    monkeypatch.setattr(select_mod, "cpu_timeseries", lambda *a, **k: None)
    got = emit_timeseries(Request(mode=FINISHED, user="alice"), _cfg(), None, 1,
                          dcgm.catalog().default_specs, None, RenderOptions(view="cpu"))
    assert got == {"100": job_eff.JobRuntime(elapsed=100, unfinished=False, start=1000,
                                             end=1100)}


def test_a_still_running_job_named_by_id_reads_as_unfinished(monkeypatch, gpu_record):
    live = dataclasses.replace(gpu_record, state="RUNNING")
    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (["100"], "x"))
    monkeypatch.setattr(select_mod, "fetch", lambda i, t, **_kw: {"100": live})
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    monkeypatch.setattr(select_mod, "cpu_timeseries", lambda *a, **k: None)
    got = emit_timeseries(Request(mode=JOBIDS, jobids=["100"]), _cfg(), None, 1,
                          dcgm.catalog().default_specs, None, RenderOptions(view="cpu"))
    assert got["100"].unfinished is True


@pytest.mark.parametrize("fresh", [False, True])
def test_a_request_for_fresh_scrapes_reaches_the_gpu_fetch(monkeypatch, gpu_record, fresh):
    seen = []

    def finished_gpu(*args, **kwargs):
        seen.append(kwargs["fresh"])
        return iter(())

    monkeypatch.setattr(select_mod.timeseries, "finished_gpu", finished_gpu)
    list(select_mod._finished_series(None, ["100"], {"100": gpu_record}, [], lambda: object(),
                                     None, RenderOptions(fresh_scrapes=fresh), None, None,
                                     with_host=False))
    assert seen == [fresh]


def test_a_selection_that_matched_nothing_reports_no_runtimes(monkeypatch):
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, t: {})
    got = emit_timeseries(Request(mode=RUNNING, user="alice"), _cfg(), None, 1,
                          dcgm.catalog().default_specs, None, RenderOptions(view="cpu"))
    assert got == {}


def test_emit_timeseries_dispatches_to_combined_for_a_finished_request(monkeypatch, gpu_record):
    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (["100"], "x"))
    monkeypatch.setattr(select_mod, "fetch", lambda i, t, **_kw: {"100": gpu_record})
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    calls = []
    monkeypatch.setattr(select_mod, "combined_timeseries",
                        lambda *a, **k: calls.append(("combined", a, k)))

    def boom(*a, **k):
        raise AssertionError("neither GPU-only nor CPU-only should run when combined")
    monkeypatch.setattr(select_mod, "dcgm_timeseries", boom)
    monkeypatch.setattr(select_mod, "cpu_timeseries", boom)

    emit_timeseries(Request(mode=FINISHED, user="alice"), _cfg(), None, 1, dcgm.catalog().default_specs,
                    None, RenderOptions(view="all", combined=True))
    assert len(calls) == 1


def test_emit_timeseries_combined_wins_over_cpu_only_when_both_are_set(monkeypatch, gpu_record):
    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (["100"], "x"))
    monkeypatch.setattr(select_mod, "fetch", lambda i, t, **_kw: {"100": gpu_record})
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    calls = []
    monkeypatch.setattr(select_mod, "combined_timeseries",
                        lambda *a, **k: calls.append(("combined", a, k)))

    def boom(*a, **k):
        raise AssertionError("cpu-only must not run when combined is also set")
    monkeypatch.setattr(select_mod, "cpu_timeseries", boom)

    emit_timeseries(Request(mode=FINISHED, user="alice"), _cfg(), None, 1, dcgm.catalog().default_specs,
                    None, RenderOptions(view="cpu", combined=True))
    assert len(calls) == 1


def test_emit_timeseries_dispatches_to_combined_for_a_running_request(monkeypatch):
    _patch_running(monkeypatch)
    calls = []
    monkeypatch.setattr(select_mod, "running_combined_timeseries",
                        lambda *a, **k: calls.append(("running_combined", a, k)))

    def boom(*a, **k):
        raise AssertionError("running_cpu_timeseries must not run when combined")
    monkeypatch.setattr(select_mod, "running_cpu_timeseries", boom)

    emit_timeseries(Request(mode=RUNNING, user="alice"), _cfg(), None, 1, dcgm.catalog().default_specs,
                    None, RenderOptions(view="all", combined=True))
    assert len(calls) == 1


def test_no_matching_jobs_returns_none(capsys, stream_window):
    stream_window([])
    assert resolve(Request(mode=FINISHED, user="nobody"), _cfg(), None, 1, None) is None
    assert "No matching jobs" in capsys.readouterr().err


def test_no_matching_jobs_names_all_users(capsys, stream_window):
    stream_window([])
    resolve(Request(mode=FINISHED, all_users=True, user=None), _cfg(), None, 1, None)
    assert "all users" in capsys.readouterr().err


class FakeRunningClient:
    sampling_period = 60

    def __init__(self):
        self.queries = []

    def query(self, query, at, timeout=None):
        self.queries.append(query)
        if "nvidia_gpu_jobId" in query:
            return [{"metric": {"uuid": "U0", "host": "node01:9445", "minor_number": "2"},
                     "value": [at, "7.0e+00"]}]
        for name, value in (("nvidia_gpu_duty_cycle", 90),
                            ("nvidia_gpu_memory_used_bytes", 40 * GIB),
                            ("nvidia_gpu_memory_total_bytes", 80 * GIB)):
            if name in query:
                return [{"metric": {"uuid": "U0"}, "value": [at, str(value)]}]
        if "DCGM_FI_DEV_GPU_UTIL" in query:
            return [{"metric": {"UUID": "U0"}, "value": [at, "90"]}]
        for name, value in (("cgroup_cpus", 2), ("cgroup_cpu_total_seconds", 150),
                            ("cgroup_memory_rss_bytes", 8 * GIB),
                            ("cgroup_memory_total_bytes", 16 * GIB)):
            if name in query:
                return [{"metric": {"host": "node01:9306", "jobid": "7"},
                         "value": [at, str(value)]}]
        if "DCGM_FI_PROF_SM_ACTIVE" in query:
            return [{"metric": {"UUID": "U0"}, "value": [at, "0.80"]}]
        return []


JOBS = {7: {"jobid": "7", "user": "alice", "node": "node01", "name": "train",
            "start_epoch": 1000, "elapsed_seconds": 100}}


def _patch_running(monkeypatch, client=None):
    client = client or FakeRunningClient()
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, t: dict(JOBS))
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: client)
    return client


def test_running_yields_records_that_look_finished(monkeypatch):
    _patch_running(monkeypatch)
    selected = resolve(Request(mode=RUNNING, user="alice"), _cfg(), None, 1, dcgm.catalog().default_specs)
    (jobids, records, dcgm_data), = list(selected.chunks)
    assert jobids == ["7"]
    record = records["7"]
    assert record.state == "RUNNING" and record.jobid_raw == "7"
    from sgpu.scope.jobstats import jobstats_metrics
    assert jobstats_metrics(record.stats, record.gpus).known() == {
        "CPU%": 75, "MEM%": 50, "GPU%": 90, "GMEM%": 50}
    assert dcgm_data["7"][0]["SM_ACT%"] == 80.0


def test_running_provides_the_per_gpu_metrics(monkeypatch):
    _patch_running(monkeypatch)
    selected = resolve(Request(mode=RUNNING, user="alice"), _cfg(), None, 1, dcgm.catalog().default_specs)
    (_ids, _records, dcgm_data), = list(selected.chunks)
    per_gpu = dcgm_data["7"][1]
    assert per_gpu[("node01", "2")]["SM_ACT%"] == 80.0


def test_running_without_specs_still_builds_the_summary(monkeypatch):
    client = _patch_running(monkeypatch)
    selected = resolve(Request(mode=RUNNING, user="alice"), _cfg(), None, 1, None)
    (_ids, records, _d), = list(selected.chunks)
    from sgpu.scope.jobstats import jobstats_metrics
    summary = jobstats_metrics(records["7"].stats, records["7"].gpus)
    assert (summary.value("CPU%"), summary.value("MEM%")) == (75, 50)
    assert not any("DCGM_FI_PROF" in q for q in client.queries)
    specs = jobstats_specs()
    assert specs and all(
        s.column in ("GPU%", "GMEM_GB", "GMEM_TOTAL_GB") for s in specs)


def test_running_context_names_the_owner_for_explicit_ids(monkeypatch):
    _patch_running(monkeypatch)
    selected = resolve(Request(mode=RUNNING, jobids=["7"], user=None),
                       _cfg(), None, 1, dcgm.catalog().default_specs)
    assert ("User", "alice") in selected.context


def test_running_context_says_all_users(monkeypatch):
    _patch_running(monkeypatch)
    selected = resolve(Request(mode=RUNNING, all_users=True, user=None),
                       _cfg(), None, 1, dcgm.catalog().default_specs)
    assert ("User", "(all users)") in selected.context


class _HostDown(FakeRunningClient):
    """Answers as FakeRunningClient does, but each query of a metric in ``down`` times out."""

    def __init__(self, *down):
        super().__init__()
        self.down = down

    def query(self, query, at, timeout=None):
        if any(re.search(r"\b%s\b" % name, query) for name in self.down):
            raise RuntimeError("query timed out")
        return super().query(query, at, timeout)


HOST_METRICS = ("cgroup_cpus", "cgroup_cpu_total_seconds", "cgroup_memory_rss_bytes",
                "cgroup_memory_total_bytes")


def _timed_out(metric: str, header: str) -> str:
    return "the %s query failed: RuntimeError: query timed out, so %s is unknown" % (metric,
                                                                                     header)


def _summary(selected, average=False):
    """The failures of job 7 the chunks of ``selected`` carry, and the summary they render."""
    out = io.StringIO()
    renderer = SummaryRenderer([], RenderOptions(view="all", show_dcgm=True, header=True,
                                                 time_weighted=average), out)
    failed = {}
    for jobids, records, dcgm_data in selected.chunks:
        renderer.add(build_rows(jobids, records, dcgm_data))
        failed = JobGpuData(*dcgm_data.get("7", ())).failed
    renderer.finish()
    return failed, out.getvalue()


def _running_with_host_down(monkeypatch, *down, accounted=None, average=False):
    """The running summary of job 7 with the host queries of ``down`` failing, and Slurm
    accounting giving it ``accounted``, or nothing."""
    _patch_running(monkeypatch, _HostDown(*down))
    monkeypatch.setattr("sgpu.scope.extra_metric.collect",
                        lambda jobids, timeout, **_kw: {"7": accounted} if accounted else {})
    return _summary(resolve(Request(mode=RUNNING, user="alice", average=average), _cfg(),
                            None, 1, dcgm.catalog().default_specs), average)


@pytest.mark.parametrize("average", [False, True], ids=["instant", "averaged"])
def test_a_running_job_whose_cpu_time_query_failed_is_not_graded_on_its_core_count(
        monkeypatch, average):
    failed, text = _running_with_host_down(monkeypatch, "cgroup_cpu_total_seconds",
                                           average=average)
    why = _timed_out("cgroup_cpu_total_seconds", "CPU%")
    assert ("Efficiency: unknown: %s. A metric whose query failed is unknown, not absent, so "
            "no grade is given without it." % why) in text
    assert failed == {"CPU%": why}


def test_a_running_job_whose_memory_total_query_failed_has_only_its_mem_failed(monkeypatch):
    failed, text = _running_with_host_down(monkeypatch, "cgroup_memory_total_bytes")
    assert failed == {"MEM%": _timed_out("cgroup_memory_total_bytes", "MEM%")}
    assert "Efficiency: unknown" not in text and "Graded " in text


CPU_ACCOUNTED = SlurmMetrics(jobid="7", gpus=1, total_cpu_s=150, cpu_time_s=200)


@pytest.mark.parametrize("accounted,left", [
    (None, ["CPU%", "MEM%"]),
    (CPU_ACCOUNTED, ["MEM%"]),
    (dataclasses.replace(CPU_ACCOUNTED, used_mem_bytes=8 * GIB, req_mem_bytes=16 * GIB), []),
], ids=["none", "cpu", "cpu-and-memory"])
def test_slurm_accounting_clears_only_the_host_failures_it_gives_a_figure_for(
        monkeypatch, accounted, left):
    failed, text = _running_with_host_down(monkeypatch, *HOST_METRICS, accounted=accounted)
    assert sorted(failed) == left
    assert ("Efficiency: unknown" in text) is ("CPU%" in left)


class _NoHostSeries(FakeRunningClient):
    """Answers as FakeRunningClient does, but no host series covers the job."""

    def query(self, query, at, timeout=None):
        return [] if "cgroup_" in query else super().query(query, at, timeout)


def _sacct_down(jobids, timeout, **_kw):
    raise SlurmTimeout("sacct accounting query timed out after 30s")


SACCT_DOWN = ("the Slurm accounting query failed: SlurmTimeout: sacct accounting query timed "
              "out after 30s, so %s is unknown")


def _running_with_sacct_down(monkeypatch, host_preference, client):
    config_module.build_catalogs({}, source.DEFAULT_PREFERENCE, host_preference)
    _patch_running(monkeypatch, client)
    monkeypatch.setattr("sgpu.scope.extra_metric.collect", _sacct_down)
    return _summary(resolve(Request(mode=RUNNING, user="alice"), _cfg(), None, 1,
                            dcgm.catalog().default_specs))


@pytest.mark.parametrize("host_preference,client,slurm_first", [
    (("slurm", "cgroup"), FakeRunningClient, True),
    (source.DEFAULT_HOST_PREFERENCE, _NoHostSeries, False),
], ids=["slurm-first", "slurm-fallback"])
def test_a_failed_slurm_accounting_query_leaves_the_host_figures_it_gives_unknown(
        monkeypatch, host_preference, client, slurm_first):
    failed, text = _running_with_sacct_down(monkeypatch, host_preference, client())
    assert (cpu.catalog().resolved.source_of("CPU%") == "slurm") is slurm_first
    assert failed == {header: SACCT_DOWN % header for header in ("CPU%", "MEM%")}
    assert "Efficiency: unknown: %s" % (SACCT_DOWN % "CPU%") in text


def test_a_failed_host_query_keeps_its_reason_when_the_slurm_fallback_fails_too(monkeypatch):
    failed, _text = _running_with_sacct_down(monkeypatch, source.DEFAULT_HOST_PREFERENCE,
                                             _HostDown(*HOST_METRICS))
    assert failed == {"CPU%": _timed_out("cgroup_cpus", "CPU%"),
                      "MEM%": _timed_out("cgroup_memory_rss_bytes", "MEM%")}


def _named_running(monkeypatch, *down, specs=None):
    """The summary of running job 7 named by its ID, with the queries of ``down`` failing."""
    running = JobRecord(jobid="7", state="RUNNING", name="train", runtime="00:01:40",
                        nodes="1", gpus=1, stats={}, start=1000, end=1100, duration=100,
                        jobid_raw="7", cluster="", user="alice")
    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (["7"], "1 job ID(s)"))
    monkeypatch.setattr(select_mod, "fetch", lambda i, t, **_kw: {"7": running})
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: _HostDown(*down))
    monkeypatch.setattr("sgpu.scope.extra_metric.collect", lambda jobids, timeout, **_kw: {})
    return _summary(resolve(Request(mode=JOBIDS, jobids=["7"], user="alice"), _cfg(), None, 1,
                            specs))


def test_a_running_job_named_by_id_keeps_the_host_query_that_failed(monkeypatch):
    failed, text = _named_running(monkeypatch, "cgroup_cpu_total_seconds")
    why = _timed_out("cgroup_cpu_total_seconds", "CPU%")
    assert failed == {"CPU%": why}
    assert "Efficiency: unknown: %s." % why in text


@pytest.mark.parametrize("specs", [None, "default"], ids=["no-specs", "default-specs"])
def test_a_running_job_named_by_id_keeps_the_gpu_query_that_failed(monkeypatch, specs):
    failed, text = _named_running(monkeypatch, "nvidia_gpu_duty_cycle",
                                  specs=specs and dcgm.catalog().default_specs)
    assert "GPU%" in failed and "CPU%" not in failed
    assert "Efficiency: unknown: %s." % failed["GPU%"] in text
    if specs is None:
        assert failed == {"GPU%": _timed_out("nvidia_gpu_duty_cycle", "GPU%")}


def test_running_no_jobs_returns_none(monkeypatch, capsys):
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, t: {})
    assert resolve(Request(mode=RUNNING, user="alice"), _cfg(), None, 1, None) is None
    assert "No running jobs match" in capsys.readouterr().err


def test_the_empty_running_message_names_the_filters_and_how_to_widen(monkeypatch, capsys):
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, t: {})
    resolve(Request(mode=RUNNING, user="alice", partition="kempner"),
            _cfg(), None, 1, None)
    err = capsys.readouterr().err
    assert "user alice" in err and "partition kempner" in err
    assert "drop -p to search every partition" in err
    assert "-a" not in err and "--all-users" not in err


def test_the_empty_running_message_names_the_account_filter(monkeypatch, capsys):
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, t: {})
    resolve(Request(mode=RUNNING, user="alice", account="kempner_lab"),
            _cfg(), None, 1, None)
    err = capsys.readouterr().err
    assert "account kempner_lab" in err
    assert "drop -A to search every account" in err


def _identity(pairs):
    return {k: v for k, v in pairs if k in ("User", "Account", "Partition")}


def test_the_running_header_states_the_account_and_partition_scope():
    from sgpu.scope.running import RunningSelection
    unfiltered = select_mod._running_context(RunningSelection(user="alice"), {}, {})
    assert _identity(unfiltered) == {"User": "alice",
                                     "Account": "(all accounts)",
                                     "Partition": "(all partitions)"}
    narrowed = select_mod._running_context(
        RunningSelection(user="alice", account="kempner_lab", partition="kempner"), {}, {})
    assert _identity(narrowed) == {"User": "alice",
                                   "Account": "kempner_lab",
                                   "Partition": "kempner"}


def test_the_running_header_reads_job_ids_off_squeue():
    from sgpu.scope.running import RunningSelection
    jobs = {1: {"user": "alice", "account": "kempner_lab", "partition": "kempner"},
            2: {"user": "bob", "account": "other_lab", "partition": "kempner"}}
    pairs = select_mod._running_context(RunningSelection(jobids=["1", "2"]), jobs, {})
    assert _identity(pairs) == {"User": "alice, bob",
                                "Account": "kempner_lab, other_lab",
                                "Partition": "kempner"}
    bare = select_mod._running_context(RunningSelection(jobids=["1"]), {}, {})
    assert _identity(bare) == {"User": "(explicit job IDs)"}


def test_both_branches_yield_the_same_chunk_shape(monkeypatch, gpu_record):
    _patch_running(monkeypatch)
    live = list(resolve(Request(mode=RUNNING, user="alice"),
                        _cfg(), None, 1, dcgm.catalog().default_specs).chunks)

    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (["100"], "x"))
    monkeypatch.setattr(select_mod, "fetch", lambda i, t, **_kw: {"100": gpu_record})
    monkeypatch.setattr(select_mod, "compute_dcgm",
                        lambda r, ids, *a, **k: {"100": select_mod.JobGpuData()})
    past = list(resolve(Request(mode=JOBIDS, jobids=["100"], user="alice"),
                        _cfg(), None, 1, dcgm.catalog().default_specs).chunks)

    for chunks in (live, past):
        (jobids, records, dcgm_data), = chunks
        assert isinstance(jobids, list) and isinstance(records, dict)
        assert isinstance(dcgm_data, dict)
        jid = jobids[0]
        assert records[jid].jobid_raw
        overall, per_gpu, per_node = dcgm_data[jid][:3]
        assert isinstance(overall, dict) and isinstance(per_gpu, dict)
        assert isinstance(per_node, dict)


def _record(state, stats, jobid="1"):
    return JobRecord(jobid=jobid, state=state, name="j", runtime="00:10:00",
                     nodes="1", gpus=1, stats=stats, start=0, end=600,
                     duration=600, jobid_raw=jobid, cluster="", user="u")


def test_no_jobstats_forces_the_prometheus_path_for_finished_jobs():
    finished = _record("COMPLETED", {"total_time": 600, "nodes": {}})
    assert needs_fill(finished) is False
    assert needs_fill(finished, force=True) is True


def test_a_running_job_with_no_jobstats_is_filled_either_way():
    running = _record("RUNNING", {})
    assert needs_fill(running) is True and needs_fill(running, force=True) is True


def test_no_jobstats_without_an_endpoint_is_an_error_not_a_silent_table_of_dashes():
    records = {"1": _record("COMPLETED", {"total_time": 1, "nodes": {}})}
    broken = dataclasses.replace(_cfg(), prometheus_url=None,
                                 site_prom_config_path="/nonexistent")
    with pytest.raises(ScopeError) as exc:
        select_mod._fill_running(records, ["1"], broken, None, 1, None, force=True)
    assert "--no-jobstats" in str(exc.value)


_TWO_NODE_STATS = {
    "total_time": 100,
    "nodes": {
        "n1": {"cpus": 2, "total_time": 100, "used_memory": 4, "total_memory": 8,
               "gpu_utilization": {"0": 90.0, "1": 90.0},
               "gpu_used_memory": {"0": 8, "1": 8},
               "gpu_total_memory": {"0": 10, "1": 10}},
        "n2": {"cpus": 2, "total_time": 0, "used_memory": 1, "total_memory": 8,
               "gpu_utilization": {"0": 10.0, "1": 10.0},
               "gpu_used_memory": {"0": 1, "1": 1},
               "gpu_total_memory": {"0": 10, "1": 10}},
    },
}


def _narrowed(nodename=None, gpu_ids=()):
    from sgpu.scope.jobstats import jobstats_metrics
    from sgpu.scope.select import _narrow_records

    record = JobRecord(jobid="1", state="COMPLETED", name="j", runtime="00:01:40",
                       nodes="2", gpus=4, stats=_TWO_NODE_STATS, start=0, end=100,
                       duration=100, jobid_raw="1", cluster="c", user="alice")
    records = {"1": record}
    _narrow_records(records, ["1"], nodename, gpu_ids)
    got = records["1"]
    return got, jobstats_metrics(got.stats, got.gpus)


def test_narrowing_the_summary_to_one_node_changes_its_numbers():
    _whole, metrics = _narrowed()
    assert metrics.value("GPU%") == 50

    record, metrics = _narrowed(nodename="n1")
    assert metrics.value("GPU%") == 90
    assert metrics.value("CPU%") == 50
    assert (record.nodes, record.gpus) == ("1", 2)

    _record, metrics = _narrowed(nodename="n2")
    assert metrics.value("GPU%") == 10
    assert metrics.value("CPU%") == 0


def test_gpu_count_is_cards_not_distinct_minors():
    record, _metrics = _narrowed(gpu_ids=("0",))
    assert record.gpus == 2
    assert record.nodes == "2"


def test_gpuid_leaves_the_cpu_side_alone():
    _whole, before = _narrowed()
    _record, after = _narrowed(gpu_ids=("0",))
    assert after.value("CPU%") == before.value("CPU%")
    assert after.value("GPU%") == 50


def test_narrowing_names_what_missed(monkeypatch):
    monkeypatch.setattr("sgpu.scope.extra_metric.collect", lambda jobids, timeout, **_kw: {})

    def narrow(nodename=None, gpu_ids=()):
        record = JobRecord(jobid="1", state="COMPLETED", name="j", runtime="x",
                           nodes="2", gpus=4, stats=_TWO_NODE_STATS, start=0, end=100,
                           duration=100, jobid_raw="1", cluster="c", user="alice")
        list(select_mod._enrich(iter([(["1"], {"1": record})]), _cfg(), None, 1, None,
                                nodename=nodename, gpu_ids=gpu_ids))

    with pytest.raises(ScopeError) as excinfo:
        narrow(nodename="n9")
    assert "'n9'" in str(excinfo.value) and "n1, n2" in str(excinfo.value)

    with pytest.raises(ScopeError) as excinfo:
        narrow(gpu_ids=("0", "9"))
    assert "'9'" in str(excinfo.value) and "0, 1" in str(excinfo.value)


def _gap_gpus():
    from sgpu.scope.running import Gpu
    return {"u1": Gpu("u1", 1, "goodhost", 0, "GPU 0"),
            "u2": Gpu("u2", 2, "blindhost", 0, "GPU 0"),
            "u3": Gpu("u3", 3, "blindhost", 1, "GPU 1")}


def test_cards_the_chosen_source_does_not_cover_are_named(capsys):
    samples = {"u1": {100: {"duty": 50.0}}}
    select_mod._note_gpu_series_gap(_gap_gpus(), samples, dcgm.catalog().default_specs)
    err = capsys.readouterr().err
    assert "2 of 3 job(s) have no GPU metrics" in err
    assert "blindhost" in err and "goodhost" not in err
    assert "--gpu-source" in err
    assert "probe" in err


def test_full_coverage_says_nothing(capsys):
    samples = {u: {100: {"duty": 1.0}} for u in ("u1", "u2", "u3")}
    select_mod._note_gpu_series_gap(_gap_gpus(), samples, dcgm.catalog().default_specs)
    assert capsys.readouterr().err == ""


def test_the_running_branch_supplies_per_node_figures(monkeypatch):
    _patch_running(monkeypatch)
    selected = resolve(Request(mode=RUNNING, user="alice"), _cfg(), None, 1, dcgm.catalog().default_specs)
    (_jobids, _records, dcgm_data), = list(selected.chunks)
    per_node = dcgm_data["7"].per_node
    assert per_node, "the running branch supplied no per-node figures"
    assert list(per_node) == ["node01"]
    assert per_node["node01"]["SM_ACT%"] == dcgm_data["7"].overall["SM_ACT%"]


def test_resolve_reports_whether_the_values_span_whole_runtimes(monkeypatch):
    running = _record("RUNNING", {"total_time": 600, "nodes": {}}, jobid="1")
    running = dataclasses.replace(running, end=None)
    done = _record("COMPLETED", {"total_time": 600, "nodes": {}}, jobid="2")
    assert running.unfinished and not done.unfinished

    for records, average, expected in (({"2": done}, False, True),
                                       ({"1": running}, False, False),
                                       ({"1": running}, True, True),
                                       ({"1": running, "2": done}, False, False)):
        monkeypatch.setattr(select_mod, "select_jobs",
                            lambda *a, **kw: (list(records), "2 job ID(s)"))
        monkeypatch.setattr(select_mod, "fetch", lambda *a, **kw: dict(records))
        monkeypatch.setattr(select_mod, "_enrich", lambda chunks, *a, **kw: iter(chunks))
        request = Request(mode=JOBIDS, jobids=list(records), average=average)
        resolved = resolve(request, _cfg(), None, 1, None)
        assert resolved.folded is expected, (records, average)


def test_a_window_selection_is_folded_by_construction(monkeypatch, stream_window):
    stream_window([(["1"], {})])
    monkeypatch.setattr(select_mod, "_enrich", lambda chunks, *a, **kw: iter(chunks))
    resolved = resolve(Request(mode=FINISHED, user="alice"), _cfg(), None, 1, None)
    assert resolved.folded is True


def _many_jobs(n):
    return {i: {"jobid": str(i), "user": "alice", "node": "node%02d" % i, "name": "train",
                "start_epoch": 1000, "elapsed_seconds": 600}
            for i in range(1, n + 1)}


class _ManyCardClient(FakeRunningClient):
    def __init__(self, n, host_series=True):
        super().__init__()
        self.n = n
        self.host_series = host_series

    def query(self, query, at, timeout=None):
        self.queries.append(query)
        if "nvidia_gpu_jobId" in query:
            return [{"metric": {"uuid": "U%d" % i, "host": "node%02d:9445" % i,
                                "minor_number": "0"},
                     "value": [at, "%d" % i]} for i in range(1, self.n + 1)]
        if "cgroup_" in query:
            return super().query(query, at, timeout) if self.host_series else []
        asked = re.findall(r"U\d+", query)
        return [{"metric": {"uuid": u, "UUID": u}, "value": [at, "90"]} for u in asked]


def _resolve_running_for(monkeypatch, jobs, client, cfg=None, **kw):
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, t: dict(jobs))
    monkeypatch.setattr(select_mod, "client_from_config", lambda c, t: client)
    request = Request(mode=RUNNING, user="alice", **kw)
    return resolve(request, cfg or _cfg(), None, 4, dcgm.catalog().default_specs,
                   host_specs=list((cfg or _cfg()).metrics.host_summary))


def test_the_running_view_yields_a_batch_at_a_time(monkeypatch):
    jobs = _many_jobs(20)
    resolved = _resolve_running_for(monkeypatch, jobs, _ManyCardClient(20), average=True)
    seen, sizes = [], []
    for batch, records, dcgm_data in resolved.chunks:
        assert batch, "an empty batch would make the renderer print nothing"
        seen.extend(batch)
        sizes.append((len(records), len(dcgm_data)))
    assert len(sizes) > 1, "one chunk is the eager behaviour this replaces"
    assert len(seen) == 20 and len(set(seen)) == 20
    assert seen == sorted(seen, key=lambda j: select_mod.job_sort_key({"jobid": j}))
    assert sizes == sorted(sizes)


def test_instant_yields_one_chunk(monkeypatch):
    jobs = _many_jobs(20)
    resolved = _resolve_running_for(monkeypatch, jobs, _ManyCardClient(20), average=False)
    assert len(list(resolved.chunks)) == 1


def test_the_running_sampled_line_follows_the_reduction(monkeypatch):
    for average, folded in ((True, True), (False, False)):
        resolved = _resolve_running_for(monkeypatch, _many_jobs(3), _ManyCardClient(3),
                                        average=average)
        assert resolved.folded is folded
        sampled = dict(resolved.context).get("Sampled", "")
        assert ("most recent scrape" in sampled) is not folded, (average, sampled)


def test_the_safety_net_refuses_a_sweep_past_the_limit(monkeypatch):
    cfg = dataclasses.replace(
        _cfg(), defaults=dataclasses.replace(_cfg().defaults, max_running_jobs=5))
    with pytest.raises(ScopeError) as exc:
        _resolve_running_for(monkeypatch, _many_jobs(6), _ManyCardClient(6), cfg=cfg,
                             average=True)
    message = str(exc.value)
    assert "6 running jobs" in message and "limit 5" in message
    assert "--min-elapsed" in message and "max_running_jobs" in message


def test_the_cost_estimate_prints_once_and_only_when_it_is_worth_saying(monkeypatch,
                                                                       capsys):
    wide = _resolve_running_for(monkeypatch, _many_jobs(60), _ManyCardClient(60),
                               average=True)
    capsys.readouterr()
    list(wide.chunks)
    err = capsys.readouterr().err
    assert err.count("running jobs, about") == 1, err
    assert "Ctrl-C" in err and "--min-elapsed" in err

    narrow = _resolve_running_for(monkeypatch, _many_jobs(3), _ManyCardClient(3),
                                  average=True)
    capsys.readouterr()
    list(narrow.chunks)
    assert "about" not in capsys.readouterr().err


def test_the_host_gap_note_prints_once_not_once_per_batch(monkeypatch, capsys):
    jobs = _many_jobs(20)
    resolved = _resolve_running_for(monkeypatch, jobs,
                                    _ManyCardClient(20, host_series=False), average=True)
    capsys.readouterr()
    list(resolved.chunks)
    err = capsys.readouterr().err
    assert err.count("have no CPU%/MEM%") == 1, err
    assert "20 running job(s)" in err, err


def test_batching_does_not_change_the_summary(monkeypatch):
    from sgpu.scope.report import RenderOptions, SummaryRenderer

    def render(chunk_size):
        monkeypatch.setattr(select_mod, "RUNNING_JOBS_PER_CHUNK", chunk_size)
        jobs = _many_jobs(20)
        resolved = _resolve_running_for(monkeypatch, jobs, _ManyCardClient(20),
                                        average=True)
        out = io.StringIO()
        renderer = SummaryRenderer(resolved.context,
                                   RenderOptions(view="all", header=True,
                                                 time_weighted=resolved.folded), out)
        for batch, records, dcgm_data in resolved.chunks:
            renderer.add(build_rows(batch, records, dcgm_data))
        renderer.finish()
        return out.getvalue()

    streamed = render(3)
    at_once = render(999)
    assert streamed == at_once


def _slurm_accounting(monkeypatch):
    """sacct answers every job with CPU% 10 and MEM% 25 over 100 s or 600 s; each ask is listed."""
    from sgpu.scope import extra_metric
    asked = []

    def collect(jobids, timeout, **_kw):
        asked.append(list(jobids))
        return {jid: extra_metric.SlurmMetrics(jobid=jid, gpus=1, total_cpu_s=240.0,
                                               cpu_time_s=2400.0, used_mem_bytes=4 * GIB,
                                               req_mem_bytes=16 * GIB)
                for jid in jobids}

    monkeypatch.setattr(extra_metric, "collect", collect)
    return asked


def _rendered_host_columns(resolved):
    """CPU% and MEM% by job as a consumer reads them, rows built inside the loop, and the batches."""
    seen, batches = {}, []
    for batch, records, dcgm_data in resolved.chunks:
        batches.append(list(batch))
        for row in build_rows(batch, records, dcgm_data):
            seen[row.jobid] = (row.metrics.value("CPU%"), row.metrics.value("MEM%"))
    return seen, batches


@pytest.mark.parametrize("average", [False, True])
@pytest.mark.parametrize("host_preference,shown,consulted", [
    (("slurm", "cgroup", "jobstats"), (10, 25), True),
    (("jobstats", "cgroup", "slurm"), (75, 50), False),
], ids=["slurm-preferred", "cgroup-preferred"])
def test_the_preferred_host_source_is_in_a_running_batch_when_it_is_rendered(
        monkeypatch, average, host_preference, shown, consulted):
    from sgpu.scope import config as config_module
    from sgpu.scope import source
    config_module.build_catalogs({}, source.DEFAULT_PREFERENCE, host_preference)
    asked = _slurm_accounting(monkeypatch)
    _patch_running(monkeypatch)
    resolved = resolve(Request(mode=RUNNING, user="alice", average=average), _cfg(), None, 1,
                       dcgm.catalog().default_specs)
    seen, batches = _rendered_host_columns(resolved)
    assert seen == {"7": shown}
    assert asked == (batches if consulted else [])


def test_slurm_fills_each_running_batch_without_cgroup_series_before_it_is_rendered(
        monkeypatch):
    asked = _slurm_accounting(monkeypatch)
    resolved = _resolve_running_for(monkeypatch, _many_jobs(20),
                                    _ManyCardClient(20, host_series=False), average=True)
    seen, batches = _rendered_host_columns(resolved)
    assert len(batches) > 1
    assert seen == {str(i): (10, 25) for i in range(1, 21)}
    assert asked == batches


def test_an_empty_selection_says_when_the_floor_emptied_it():
    from sgpu.scope import slurm
    from sgpu.scope.select import _floor_excused

    slurm.reset_floor_tally()
    for _ in range(3):
        slurm.note_floor(False)
    said = _floor_excused(slurm.Selection(user="alice", min_elapsed=1800))
    assert "3 job(s) were excluded" in said
    assert "--min-elapsed 0s" in said


def test_an_ordinarily_empty_window_is_given_no_excuse():
    from sgpu.scope import slurm
    from sgpu.scope.select import _floor_excused

    slurm.reset_floor_tally()
    assert _floor_excused(slurm.Selection(user="alice", min_elapsed=1800)) == ""
    slurm.note_floor(True)
    assert _floor_excused(slurm.Selection(user="alice", min_elapsed=1800)) == ""
    slurm.note_floor(False)
    assert _floor_excused(slurm.Selection(user="alice", min_elapsed=0)) == ""


class _Archive:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


def _enriched(chunks, archive):
    return select_mod._enrich(chunks, _cfg(), None, 1, [], backend=archive)


def test_a_report_closes_its_archive_when_its_chunks_run_out():
    archive = _Archive()
    assert len(list(_enriched(iter([([], {}), ([], {})]), archive))) == 2
    assert archive.closed == 1


def test_a_report_closes_its_archive_when_a_chunk_fails():
    def chunks():
        yield [], {}
        raise ScopeError("sacct went away")

    archive = _Archive()
    with pytest.raises(ScopeError):
        list(_enriched(chunks(), archive))
    assert archive.closed == 1


def test_a_report_closes_its_archive_when_its_reader_stops_early():
    archive = _Archive()
    chunks = _enriched(iter([([], {}), ([], {})]), archive)
    next(chunks)
    chunks.close()
    assert archive.closed == 1


def test_a_report_without_an_archive_has_nothing_to_close():
    assert len(list(select_mod._enrich(iter([([], {})]), _cfg(), None, 1, []))) == 1


@pytest.mark.parametrize("fails", [False, True])
def test_a_time_series_fetch_closes_its_archive_however_it_ends(monkeypatch, gpu_record,
                                                               fails):
    archive = _Archive()
    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (["100"], "x"))
    monkeypatch.setattr(select_mod, "fetch", lambda i, t, **_kw: {"100": gpu_record})
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    monkeypatch.setattr(select_mod, "store_backend", lambda cfg, request: archive)

    def render(series, specs, options, out=None):
        if fails:
            raise ScopeError("the archive answered nonsense")

    monkeypatch.setattr(select_mod, "combined_timeseries", render)
    with pytest.raises(ScopeError) if fails else contextlib.nullcontext():
        emit_timeseries(Request(mode=FINISHED, user="alice"), _cfg(), None, 1,
                        dcgm.catalog().default_specs, None,
                        RenderOptions(view="all", combined=True))
    assert archive.closed == 1
