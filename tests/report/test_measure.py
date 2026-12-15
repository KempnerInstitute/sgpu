import re

import pytest

from sgpu.report import collect, settings
from sgpu.scope import config, sources
from sgpu.scope.jobstats import GIB
from sgpu.scope.select import Resolved
from sgpu.scope.slurm import JobRecord

HEADER = "JOBID,USER,EPOCH,TIME,NODE,GPU,MODEL,GPU%\n"

CSV = (HEADER
       + "7,alice,1000,t,n1,0,H100,10\n"
       + "7,alice,1060,t,n1,0,H100,20\n"
       + "7,alice,1120,t,n1,0,H100,30\n")


class _Scope:
    def __init__(self):
        self.resolved = None
        self.csv = ""
        self.on_resolve = None
        self.resolve_requests = []
        self.series_requests = []


@pytest.fixture
def scope(monkeypatch):
    """scope's two query entry points, answering from what the test sets."""
    state = _Scope()

    def resolve(request, cfg, timeout, workers, specs, nodename=None, gpu_ids=(),
                host_specs=None):
        state.resolve_requests.append(request)
        if state.on_resolve is not None:
            state.on_resolve()
        return state.resolved

    def emit_timeseries(request, cfg, timeout, workers, specs, step, options, out=None):
        state.series_requests.append(request)
        out.write(state.csv)
        return {}

    monkeypatch.setattr("sgpu.scope.select.resolve", resolve)
    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", emit_timeseries)
    return state


def _found(jobids, context=(("Source", "live endpoint"),)):
    return Resolved(context=list(context), chunks=iter([(list(jobids), {}, {})]), folded=True)


def test_the_averaged_half_is_scopes_own_table_for_the_jobs_found(scope):
    scope.resolved = _found(["7"])
    got = collect.measure(settings.Selection(jobids=("7",), data="averaged", show="table"))
    assert got.averaged_jobs == 1
    lines = got.averaged_text.splitlines()
    assert lines[0].split()[:2] == ["JOBID", "USER"]
    assert any(line.split()[:1] == ["7"] for line in lines[1:])
    assert got.series == [] and got.stats_text == ""
    assert got.context == [("Source", "live endpoint")]
    assert got.source_note == "live endpoint"
    assert scope.series_requests == [], "an averaged page asked for the series"


def _cpu_job(jid, node):
    return JobRecord(jobid=jid, state="COMPLETED", name="j", runtime="00:01:40", nodes="1",
                     gpus=0, stats={"total_time": 100, "nodes": {"n1": node}}, start=1000,
                     end=1100, duration=100, jobid_raw=jid, cluster="c", user="alice")


def test_a_job_whose_summary_lacks_its_cpu_time_neither_pools_nor_votes_as_wasteful(scope):
    memory = {"used_memory": 8 * GIB, "total_memory": 16 * GIB}
    records = {"7": _cpu_job("7", dict(memory, cpus=2, total_time=160)),
               "8": _cpu_job("8", dict(memory, cpus=2))}
    scope.resolved = Resolved(context=[], chunks=iter([(["7", "8"], records, {})]),
                              folded=True)
    text = collect.measure(settings.Selection(jobids=("7", "8"), data="averaged",
                                              show="both")).averaged_text
    lines = re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines()
    at = lines[0].index("CPU%")
    cpu = {line.split()[0]: line[at:].split()[0] for line in lines
           if line.split()[:1] in (["7"], ["8"], ["Used/cpu-hr:"])}
    assert cpu == {"7": "80", "8": "-", "Used/cpu-hr:": "80"}
    problems = "\n".join(lines[lines.index("1. Problem jobs"):])
    problems = problems.split("2. Summary by metric")[0]
    assert "cpu-jobs=1" in problems and "alice" not in problems


def test_a_selection_scope_cannot_resolve_is_an_empty_averaged_half(scope):
    got = collect.measure(settings.Selection(jobids=("7",), data="averaged"))
    assert (got.averaged_text, got.averaged_jobs, got.context) == ("", 0, [])
    assert got.source_note == ""


def test_a_selection_that_matches_no_job_keeps_its_context(scope):
    scope.resolved = _found([], context=[("Window", "1 day"), ("Source:", "the archive")])
    got = collect.measure(settings.Selection(mode="finished", user="alice", data="averaged"))
    assert (got.averaged_text, got.averaged_jobs) == ("", 0)
    assert got.context == [("Window", "1 day"), ("Source:", "the archive")]
    assert got.source_note == "the archive"


def test_the_series_half_is_read_from_scopes_csv_with_its_stats(scope):
    scope.csv = CSV
    got = collect.measure(settings.Selection(jobids=("7",), data="series"))
    assert [(s.jobid, s.node, s.gpu, s.metric) for s in got.series] == [
        ("7", "n1", "0", "GPU%")]
    assert got.series[0].values == [10.0, 20.0, 30.0]
    assert "Per GPU" in got.stats_text and "Per node" in got.stats_text
    assert got.slice_note == "every sample collected"
    assert scope.resolve_requests == [], "a series page asked for the averaged half"


def test_a_full_page_carries_both_halves(scope):
    scope.resolved = _found(["7"])
    scope.csv = CSV
    got = collect.measure(settings.Selection(jobids=("7",), data="full"))
    assert got.averaged_jobs == 1 and len(got.series) == 1


def test_a_slice_narrows_the_series_and_says_how(scope):
    scope.csv = CSV
    got = collect.measure(settings.Selection(jobids=("7",), data="series", ts="1m"))
    assert got.series[0].stamps == [1060, 1120]
    assert got.slice_note == "the last 1m of each run"


def test_a_slice_shorter_than_a_minute_is_described_in_seconds(scope):
    scope.csv = CSV
    got = collect.measure(settings.Selection(jobids=("7",), data="series", ts="90s"))
    assert got.slice_note == "the last 90s of each run"
    assert got.series[0].stamps == [1060, 1120]


def test_an_empty_series_answer_is_no_series_and_no_stats(scope):
    got = collect.measure(settings.Selection(jobids=("7",), data="series"))
    assert (got.series, got.stats_text) == ([], "")


def test_a_csv_without_an_epoch_column_is_no_series(scope):
    scope.csv = "JOBID,USER,GPU%\n7,alice,10\n"
    got = collect.measure(settings.Selection(jobids=("7",), data="series"))
    assert (got.series, got.stats_text) == ([], "")


def test_a_unit_without_a_readable_time_is_left_out(scope):
    scope.csv = (HEADER
                 + "7,alice,soon,t,n1,0,H100,10\n"
                 + "7,alice,later,t,n1,0,H100,20\n"
                 + "7,alice,1000,t,n1,1,H100,30\n"
                 + "7,alice,1060,t,n1,1,H100,40\n")
    got = collect.measure(settings.Selection(jobids=("7",), data="series"))
    assert [(s.gpu, s.values) for s in got.series] == [("1", [30.0, 40.0])]


def test_a_slice_that_falls_between_two_samples_draws_nothing(scope):
    scope.csv = HEADER + "7,alice,1000,t,n1,0,H100,10\n" + "7,alice,1600,t,n1,0,H100,20\n"
    got = collect.measure(settings.Selection(jobids=("7",), data="series", ts="2m:3m"))
    assert (got.series, got.stats_text) == ([], "")
    assert got.slice_note == "from 2m to 3m into each run"


def test_samples_without_a_metric_column_give_no_series_and_no_stats(scope):
    scope.csv = "JOBID,USER,EPOCH,TIME,NODE,GPU,MODEL\n7,alice,1000,t,n1,0,H100\n"
    got = collect.measure(settings.Selection(jobids=("7",), data="series"))
    assert (got.series, got.stats_text) == ([], "")


def test_the_request_carries_the_window_and_the_configured_state(scope):
    cfg = config.load_config(None)
    collect.measure(settings.Selection(
        mode="finished", explicit_mode=True, user="alice", lastn=5, starttime="2026-08-01",
        endtime="2026-08-10", data="averaged"))
    request = scope.resolve_requests[0]
    assert (request.mode, request.user, request.lastn) == ("finished", "alice", 5)
    assert (request.starttime, request.endtime) == ("2026-08-01", "2026-08-10")
    assert request.days is None
    assert request.state == cfg.defaults.state


def test_a_named_state_wins_over_the_configured_one(scope):
    collect.measure(settings.Selection(mode="finished", user="alice", days=2, state="failed",
                                       data="averaged"))
    request = scope.resolve_requests[0]
    assert (request.state, request.days) == ("failed", 2)


def test_an_unbounded_finished_selection_takes_the_configured_day_window(scope):
    cfg = config.load_config(None)
    collect.measure(settings.Selection(mode="finished", user="alice", data="averaged"))
    assert scope.resolve_requests[0].days == cfg.defaults.days


def test_the_page_says_how_much_was_served_from_the_archive(scope):
    def served_one_of_two():
        sources.note_served()
        sources.note_live()
        sources.note_location("/n/archive/store")

    scope.resolved = _found(["7", "8"])
    scope.on_resolve = served_one_of_two
    got = collect.measure(settings.Selection(jobids=("7", "8"), data="averaged"))
    assert got.store_note == ("Store: 1 of 2 GPU job(s) from the archive store; "
                              "1 measured online")


def test_a_page_measured_entirely_online_carries_no_store_note(scope):
    scope.resolved = _found(["7"])
    got = collect.measure(settings.Selection(jobids=("7",), data="averaged"))
    assert got.store_note == ""


RUNNING_JOB = {7: {"jobid": "7", "user": "alice", "node": "node01", "name": "train",
                   "start_epoch": 1000, "elapsed_seconds": 600}}


class _Telemetry:
    """One running card whose latest sample is 91 while its runtime mean is 37."""

    sampling_period = 60

    def query(self, query, at, timeout=None):
        if "duty_cycle" not in query and "GPU_UTIL" not in query:
            return []
        value = "37" if "avg_over_time" in query else "91"
        return [{"metric": {"uuid": "U0", "UUID": "U0"}, "value": [at, value]}]


def _plain(text: str) -> str:
    return re.sub(r"\033\[[0-9;]*m", "", text)


def test_a_running_jobs_averaged_half_is_its_runtime_mean_not_its_latest_sample(monkeypatch):
    from sgpu.scope import select as select_mod
    from sgpu.scope.running import Gpu

    monkeypatch.setattr(select_mod, "fetch_jobs", lambda selection, timeout: dict(RUNNING_JOB))
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, timeout: _Telemetry())
    monkeypatch.setattr(select_mod, "discover_gpus", lambda client, jobs, timeout: {
        "U0": Gpu("U0", 7, "node01", 0, "GPU 0")})
    monkeypatch.setattr("sgpu.scope.extra_metric.collect", lambda jobids, timeout, **_kw: {})
    for data in ("averaged", "full"):
        got = collect.measure(settings.Selection(mode="running", explicit_mode=True,
                                                 jobids=("7",), data=data, show="table"))
        header, _rule, row = _plain(got.averaged_text).splitlines()[:3]
        assert dict(zip(header.split(), row.split()))["GPU%"] == "37", (data, row)
        assert "most recent scrape" not in got.averaged_text, data
        assert "averaged over each job's whole runtime" in dict(got.context)["Sampled"]


@pytest.mark.parametrize("mode,explicit", [("running", True), ("running", False),
                                           ("finished", True)])
def test_every_request_of_the_averaged_half_asks_for_runtime_means(mode, explicit):
    class Cfg:
        defaults = None

    request = collect._request(settings.Selection(jobids=("7",), mode=mode,
                                                  explicit_mode=explicit), Cfg())
    assert request.average, (mode, explicit)
