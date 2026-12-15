import dataclasses
import re

import pytest

from sgpu.scope import config as config_module
from sgpu.scope import dcgm, source
from sgpu.scope import select as select_mod
from sgpu.scope.dcgm import JobGpuData
from sgpu.scope.errors import ScopeError
from sgpu.scope.jobstats import jobstats_metrics
from sgpu.scope.report import RenderOptions
from sgpu.scope.running import Gpu
from sgpu.scope.select import (
    FINISHED,
    RUNNING,
    Request,
    emit_timeseries,
    measure_timeseries,
    resolve,
)
from sgpu.scope.slurm import JobRecord
from sgpu.scope.sources import StoreBackend
from sgpu.scope.timeseries import JobSeries

JOBS = {7: {"jobid": "7", "user": "alice", "node": "node01,node02", "name": "train",
            "start_epoch": 1000, "elapsed_seconds": 600}}

CARDS = {"U0": Gpu("U0", 7, "node01", 0, "GPU 0"), "U1": Gpu("U1", 7, "node02", 1, "GPU 1")}


def _cfg(**changes):
    return dataclasses.replace(config_module.get_config(), **changes)


class _JoinOnly:
    sampling_period = 60

    def query(self, query, at, timeout=None):
        if "nvidia_gpu_jobId" in query:
            return [{"metric": {"uuid": "U0", "host": "node01:9445", "minor_number": "0"},
                     "value": [at, "7"]}]
        return []


class _Archive:
    def __init__(self, summaries=None, series=None):
        self.summaries = summaries or {}
        self.held_series = series or {}
        self.summarized = []
        self.warmed = []
        self.closed = 0

    def close(self):
        self.closed += 1

    def summary(self, records, specs):
        self.summarized.append([r.jobid for r in records])
        return {r.jobid: self.summaries[r.jobid] for r in records if r.jobid in self.summaries}

    def warm(self, records):
        self.warmed.extend(r.jobid for r in records)

    def series(self, record, specs, host_specs, window, step):
        return self.held_series.get(record.jobid)


def _sacct_calls(monkeypatch):
    asked = []
    monkeypatch.setattr("sgpu.scope.extra_metric.collect",
                        lambda jobids, timeout, **_kw: asked.append(list(jobids)) or {})
    return asked


def test_an_empty_running_selection_with_nothing_to_widen_offers_no_hint(monkeypatch, capsys):
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, t: {})
    assert resolve(Request(mode=RUNNING, user="alice", min_elapsed=0), _cfg(), None, 1,
                   None) is None
    err = capsys.readouterr().err
    assert "No running jobs match (user alice, running)." in err
    assert "Widen it" not in err


def test_the_running_cost_note_gives_a_time_only_when_a_rate_is_set(capsys):
    select_mod._note_running_cost(50, 50, 3, 0)
    assert capsys.readouterr().err.startswith("note: 50 running jobs, about 150 queries.\n")
    select_mod._note_running_cost(50, 50, 3, 10)
    assert capsys.readouterr().err.startswith(
        "note: 50 running jobs, about 150 queries, ~15s at 10/s.\n")


def test_running_jobs_without_gpu_series_are_reported_as_such(monkeypatch, capsys):
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, t: dict(JOBS))

    class Silent(_JoinOnly):
        def query(self, query, at, timeout=None):
            return []

    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: Silent())
    resolved = resolve(Request(mode=RUNNING, user="alice"), _cfg(), None, 1, None)
    assert resolved.total == 1
    assert "No GPU data in Prometheus for these jobs (CPU-only, or not yet scraped)." in (
        capsys.readouterr().err)


@pytest.mark.parametrize("host_preference,consulted", [
    (source.DEFAULT_HOST_PREFERENCE, True),
    (("jobstats", "cgroup"), False),
])
def test_sacct_fills_running_cpu_figures_only_when_slurm_is_a_host_source(
        monkeypatch, host_preference, consulted):
    config_module.build_catalogs({}, source.DEFAULT_PREFERENCE, host_preference)
    asked = _sacct_calls(monkeypatch)
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, t: dict(JOBS))
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: _JoinOnly())
    resolved = resolve(Request(mode=RUNNING, user="alice"), _cfg(), None, 1, None)
    list(resolved.chunks)
    assert asked == ([["7"]] if consulted else [])


@pytest.mark.parametrize("host_preference,consulted", [
    (source.DEFAULT_HOST_PREFERENCE, True),
    (("jobstats", "cgroup"), False),
])
def test_sacct_fills_finished_cpu_figures_only_when_slurm_is_a_host_source(
        monkeypatch, gpu_record, host_preference, consulted):
    config_module.build_catalogs({}, source.DEFAULT_PREFERENCE, host_preference)
    asked = _sacct_calls(monkeypatch)
    bare = dataclasses.replace(gpu_record, stats={})
    list(select_mod._enrich(iter([(["100"], {"100": bare})]), _cfg(), None, 1, None))
    assert asked == ([["100"]] if consulted else [])


def test_a_last_n_selection_that_matches_nothing_says_so(monkeypatch, capsys):
    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: ([], "your last 5 job(s)"))
    assert resolve(Request(mode=FINISHED, user="alice", lastn=5), _cfg(), None, 1,
                   None) is None
    assert "No matching jobs for user 'alice' (your last 5 job(s))." in (
        capsys.readouterr().err)


def test_a_last_n_selection_is_fetched_in_chunks(monkeypatch, gpu_record):
    other = dataclasses.replace(gpu_record, jobid="101", jobid_raw="101")
    monkeypatch.setattr(select_mod, "select_jobs",
                        lambda sel, t: (["100", "101"], "your last 2 job(s)"))
    monkeypatch.setattr(select_mod, "fetch_chunks", lambda ids, t, **_kw: iter([
        (["100"], {"100": gpu_record}), (["101"], {"101": other})]))
    resolved = resolve(Request(mode=FINISHED, user="alice", lastn=2), _cfg(), None, 1, None)
    assert resolved.folded is True and resolved.total == 2
    assert [ids for ids, _records, _data in resolved.chunks] == [["100"], ["101"]]


def test_no_cost_is_projected_when_no_job_in_the_window_has_gpus(cpu_record):
    specs = list(dcgm.catalog().default_specs)
    cfg = _cfg(max_queries_per_second=10.0)
    assert select_mod._projected_cost(["200"], {"200": cpu_record}, 3, specs, cfg) is None


@pytest.mark.parametrize("seconds,text", [
    (45, "45s"), (89.6, "90s"), (600, "10.0 min"), (5399, "90.0 min"),
    (5400, "1.5 h"), (36000, "10.0 h"),
])
def test_a_projected_duration_reads_in_the_largest_sensible_unit(seconds, text):
    assert select_mod._duration(seconds) == text


def test_finished_requests_read_the_configured_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "_discover_site_jobstats_dir", lambda: None)
    cfg = _cfg(store=config_module.Store(path=(str(tmp_path),), timeout=7))
    backend = select_mod.store_backend(cfg, Request(mode=FINISHED, requery_empty=True))
    assert isinstance(backend, StoreBackend)
    assert backend.paths == [str(tmp_path)] and backend.timeout == 7
    assert backend.requery_empty is True
    assert select_mod.store_backend(cfg, Request(mode=FINISHED, no_store=True)) is None
    assert select_mod.store_backend(cfg, Request(mode=RUNNING)) is None
    assert select_mod.store_backend(_cfg(), Request(mode=FINISHED)) is None


def test_jobs_the_archive_answers_are_not_measured_again(monkeypatch, gpu_record):
    other = dataclasses.replace(gpu_record, jobid="101", jobid_raw="101")
    measured = []
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    monkeypatch.setattr(select_mod, "compute_dcgm", lambda records, ids, *a, **k: (
        measured.extend(ids) or {jid: JobGpuData({"SM_ACT%": 2.0}) for jid in ids}))
    archive = _Archive(summaries={"100": JobGpuData({"SM_ACT%": 1.0})})
    chunks = iter([(["100", "101"], {"100": gpu_record, "101": other})])
    (_ids, _records, data), = list(select_mod._enrich(
        chunks, _cfg(), None, 1, list(dcgm.catalog().default_specs), backend=archive))
    assert archive.summarized == [["100", "101"]]
    assert measured == ["101"]
    assert data == {"100": JobGpuData({"SM_ACT%": 1.0}), "101": JobGpuData({"SM_ACT%": 2.0})}


def test_a_narrowed_request_bypasses_the_archive_and_skips_unknown_jobs(monkeypatch,
                                                                       gpu_record):
    measured = []
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    monkeypatch.setattr(select_mod, "compute_dcgm", lambda records, ids, *a, **k: (
        measured.extend(ids) or {}))
    archive = _Archive(summaries={"100": JobGpuData({"SM_ACT%": 1.0})})
    chunks = iter([(["100", "404"], {"100": gpu_record})])
    list(select_mod._enrich(chunks, _cfg(), None, 1, list(dcgm.catalog().default_specs),
                            nodename="node01", backend=archive))
    assert archive.summarized == []
    assert measured == ["100"]


def _finished(monkeypatch, gpu_record, jobids):
    records = {jid: dataclasses.replace(gpu_record, jobid=jid, jobid_raw=jid)
               for jid in jobids}
    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (list(jobids), "x"))
    monkeypatch.setattr(select_mod, "fetch", lambda ids, t, **_kw: dict(records))
    clients = []
    monkeypatch.setattr(select_mod, "client_from_config",
                        lambda cfg, t: clients.append(object()) or clients[-1])
    return clients


def test_archived_series_are_used_and_only_the_rest_are_queried(monkeypatch, gpu_record):
    clients = _finished(monkeypatch, gpu_record, ["100", "101", "102"])
    archive = _Archive(series={"100": JobSeries(jobid="100", user="alice",
                                                gpus={"U0": ("node01", "0", "")})})
    monkeypatch.setattr(select_mod, "store_backend", lambda cfg, request: archive)
    live = []

    def finished_gpu(jobids, records, specs, client, timeout, **kw):
        live.extend(jobids)
        for jid in jobids:
            yield JobSeries(jobid=jid, user="alice")

    monkeypatch.setattr(select_mod.timeseries, "finished_gpu", finished_gpu)
    drawn = []
    monkeypatch.setattr(select_mod, "dcgm_timeseries",
                        lambda series, specs, options, out=None: drawn.extend(
                            s.jobid for s in series))
    emit_timeseries(Request(mode=FINISHED, user="alice"), _cfg(), None, 1,
                    list(dcgm.catalog().default_specs), None, RenderOptions(view="all"))
    assert archive.warmed == ["100", "101", "102"]
    assert drawn == ["100", "101", "102"]
    assert live == ["101", "102"]
    assert len(clients) == 1


def test_a_finished_time_series_request_that_matches_nothing_says_so(monkeypatch, capsys):
    monkeypatch.setattr(select_mod, "select_jobs",
                        lambda sel, t: ([], "jobs in the last 1 day(s)"))
    got = emit_timeseries(Request(mode=FINISHED, user="alice"), _cfg(), None, 1,
                          list(dcgm.catalog().default_specs), None, RenderOptions())
    assert got == {}
    assert "No matching jobs (jobs in the last 1 day(s))." in capsys.readouterr().err


def _running_series(monkeypatch):
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, t: dict(JOBS))
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    monkeypatch.setattr(select_mod, "discover_gpus", lambda client, jobs, t: dict(CARDS))
    monkeypatch.setattr(select_mod, "collect_timeseries",
                        lambda client, jobs, gpus, *a, **k: {u: {1000: {"SM_ACT%": 1.0}}
                                                             for u in gpus})
    drawn = []
    monkeypatch.setattr(select_mod, "running_timeseries",
                        lambda jobs, samples, gpus, specs, options, out=None: drawn.append(
                            sorted(gpus)))
    return drawn


def _emit_running(**options):
    return emit_timeseries(Request(mode=RUNNING, user="alice"), _cfg(), None, 1,
                           list(dcgm.catalog().default_specs), None,
                           RenderOptions(view="all", **options))


def test_a_running_time_series_can_be_narrowed_to_a_node(monkeypatch):
    drawn = _running_series(monkeypatch)
    runtimes = _emit_running(nodename="node02")
    assert drawn == [["U1"]]
    assert runtimes["7"].unfinished is True


def test_a_running_time_series_for_a_node_the_job_does_not_use_names_its_nodes(monkeypatch):
    _running_series(monkeypatch)
    with pytest.raises(ScopeError) as exc:
        _emit_running(nodename="node09")
    assert "node01, node02" in str(exc.value)


def test_a_running_time_series_can_be_narrowed_to_a_card(monkeypatch):
    drawn = _running_series(monkeypatch)
    _emit_running(gpu_ids=("1",))
    assert drawn == [["U1"]]


def test_a_card_the_running_job_does_not_hold_lists_the_ones_it_does(monkeypatch):
    _running_series(monkeypatch)
    with pytest.raises(ScopeError) as exc:
        _emit_running(gpu_ids=("7",))
    assert "no rows for GPU '7' in this selection; it used: 0, 1" in str(exc.value)


def test_a_running_series_refuses_any_card_id_that_matches_nothing(monkeypatch):
    drawn = _running_series(monkeypatch)
    with pytest.raises(ScopeError) as exc:
        _emit_running(gpu_ids=("1", "7"))
    assert str(exc.value) == "no rows for GPU '7' in this selection; it used: 0, 1"
    assert drawn == [], "a series was drawn for the ids that did match"


def _selecting(monkeypatch, count, limit=5):
    jobs = {raw: {"jobid": str(raw), "user": "alice", "node": "node01", "name": "train",
                  "start_epoch": 1000, "elapsed_seconds": 600} for raw in range(1, count + 1)}
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, t: dict(jobs))
    read = []

    def telemetry(cfg, timeout):
        read.append(count)
        raise ScopeError("Prometheus was asked")

    monkeypatch.setattr(select_mod, "client_from_config", telemetry)
    defaults = dataclasses.replace(config_module.get_config().defaults, max_running_jobs=limit)
    return _cfg(defaults=defaults), read


def _everyone():
    return Request(mode=RUNNING, all_users=True, user=None)


RUNNING_PATHS = {
    "summary": lambda cfg: resolve(_everyone(), cfg, None, 1, None),
    "rendered series": lambda cfg: emit_timeseries(
        _everyone(), cfg, None, 1, list(dcgm.catalog().default_specs), None,
        RenderOptions(view="all", combined=True)),
    "typed series": lambda cfg: measure_timeseries(
        _everyone(), cfg, None, 1, list(dcgm.catalog().default_specs), None,
        window=None, host_specs=None),
}


@pytest.mark.parametrize("path", sorted(RUNNING_PATHS))
@pytest.mark.parametrize("count,refused", [(5, False), (6, True)])
def test_every_running_path_refuses_a_selection_past_the_limit_before_any_telemetry(
        monkeypatch, path, count, refused):
    cfg, read = _selecting(monkeypatch, count)
    with pytest.raises(ScopeError) as exc:
        RUNNING_PATHS[path](cfg)
    if refused:
        assert "6 running jobs" in str(exc.value) and "limit 5" in str(exc.value)
        assert read == [], "telemetry was read for a refused selection"
    else:
        assert str(exc.value) == "Prometheus was asked"
        assert read == [5]


SPREAD_JOBS = {raw: {"jobid": str(raw), "user": "alice", "node": node, "name": "train",
                     "start_epoch": 1000, "elapsed_seconds": 600}
               for raw, node in ((7, "node01,node02"), (8, "node02"), (9, "node01"))}

SPREAD_CARDS = {"U0": Gpu("U0", 7, "node01", 0, "GPU 0"),
                "U1": Gpu("U1", 7, "node01", 1, "GPU 1"),
                "U2": Gpu("U2", 7, "node02", 0, "GPU 0"),
                "U3": Gpu("U3", 8, "node02", 1, "GPU 1")}

SM_ACTIVE = {"U0": 0.1, "U1": 0.3, "U2": 0.9, "U3": 0.5}

SPREAD_HOSTS = {7: {"node01": {"cpus": 2, "total_time": 120},
                    "node02": {"cpus": 2, "total_time": 960}},
                9: {"node01": {"cpus": 1, "total_time": 60}}}


class _PerCard:
    sampling_period = 60

    def __init__(self):
        self.asked = set()

    def query(self, query, at, timeout=None):
        cards = sorted(set(re.findall(r"U\d", query)))
        self.asked.update(cards)
        return [{"metric": {"uuid": u, "UUID": u}, "value": [at, str(SM_ACTIVE[u])]}
                for u in cards]


def _spread(monkeypatch, nodename=None, gpu_ids=()):
    client = _PerCard()
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, t: dict(SPREAD_JOBS))
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: client)
    monkeypatch.setattr(select_mod, "discover_gpus", lambda c, jobs, t: {
        uuid: gpu for uuid, gpu in SPREAD_CARDS.items() if gpu.jobid in jobs})
    monkeypatch.setattr(select_mod, "host_stats_for", lambda jobs, c, t, failed=None: {
        raw: dict(SPREAD_HOSTS[raw]) for raw in jobs if raw in SPREAD_HOSTS})
    sacct = _sacct_calls(monkeypatch)
    return client, sacct, lambda: resolve(
        Request(mode=RUNNING, user="alice", average=True), _cfg(), None, 1,
        [dcgm.spec_named("smact")], nodename=nodename, gpu_ids=gpu_ids)


def _summarized(resolved):
    (ids, records, data), = list(resolved.chunks)
    return ids, records, {jid: data[jid].overall.get("SM_ACT%") for jid in ids}


def test_an_unfiltered_running_summary_measures_every_card(monkeypatch):
    client, _sacct, run = _spread(monkeypatch)
    ids, records, active = _summarized(run())
    assert ids == ["7", "8", "9"]
    assert active["7"] == pytest.approx(130 / 3)
    assert (records["7"].nodes, records["7"].gpus) == ("2", 3)
    assert client.asked == {"U0", "U1", "U2", "U3"}


def test_a_running_summary_narrowed_to_a_node_measures_only_that_node(monkeypatch):
    client, sacct, run = _spread(monkeypatch, nodename="node01")
    resolved = run()
    ids, records, active = _summarized(resolved)
    assert ids == ["7", "9"], "a job off the node stayed in the summary"
    assert client.asked == {"U0", "U1"}, "cards on other nodes were measured"
    assert active["7"] == pytest.approx(20.0)
    assert (records["7"].nodes, records["7"].gpus) == ("1", 2)
    assert (records["9"].nodes, records["9"].gpus) == ("1", 0)
    assert set(records["7"].stats["nodes"]) == {"node01"}
    assert jobstats_metrics(records["7"].stats, 2).value("CPU%") == 10
    assert sacct == [], "the whole job's accounting was read for one node"
    assert ("GPUs", "2 across 2 job(s)") in resolved.context
    assert ("Node", "node01 only") in resolved.context


def test_a_running_summary_narrowed_to_gpu_ids_measures_only_those_cards(monkeypatch):
    client, _sacct, run = _spread(monkeypatch, gpu_ids=("0",))
    resolved = run()
    ids, records, active = _summarized(resolved)
    assert ids == ["7"]
    assert client.asked == {"U0", "U2"}
    assert active["7"] == pytest.approx(50.0)
    assert (records["7"].nodes, records["7"].gpus) == ("2", 2)
    assert set(records["7"].stats["nodes"]) == {"node01", "node02"}
    assert ("GPUs", "2 across 1 job(s), ids 0 only (per node)") in resolved.context


def test_a_running_summary_narrowed_to_a_node_and_a_card(monkeypatch):
    client, _sacct, run = _spread(monkeypatch, nodename="node02", gpu_ids=("1",))
    ids, records, active = _summarized(run())
    assert ids == ["8"]
    assert client.asked == {"U3"}
    assert active["8"] == pytest.approx(50.0)
    assert (records["8"].nodes, records["8"].gpus) == ("1", 1)


@pytest.mark.parametrize("nodename,gpu_ids,message", [
    ("node09", (), "no rows for node 'node09' in this selection; it ran on: node01, node02"),
    (None, ("5",), "no rows for GPU '5' in this selection; it used: 0, 1"),
    ("node01", ("1", "7"), "no rows for GPU '7' in this selection; it used: 0, 1"),
])
def test_a_running_filter_that_matches_nothing_is_refused_unmeasured(monkeypatch, nodename,
                                                                     gpu_ids, message):
    client, _sacct, run = _spread(monkeypatch, nodename=nodename, gpu_ids=gpu_ids)
    with pytest.raises(ScopeError) as exc:
        run()
    assert str(exc.value) == message
    assert client.asked == set()


def _host(cpus, used):
    return {"cpus": cpus, "total_time": used, "used_memory": 1, "total_memory": 8}


SPLIT = {"total_time": 600, "nodes": {"node01": _host(2, 600), "node02": _host(2, 0)}}


def _ended(jobid, stats, nodelist, gpus=0):
    return JobRecord(jobid=jobid, state="COMPLETED", name="j", runtime="00:10:00", nodes="2",
                     gpus=gpus, stats=stats, start=0, end=600, duration=600, jobid_raw=jobid,
                     cluster="c", user="alice", nodelist=nodelist)


def _two_chunks():
    return [(["100", "101", "102"],
             {"100": _ended("100", dict(SPLIT), "node[01-02]"),
              "101": _ended("101", {"total_time": 600, "nodes": {"node02": _host(2, 600)}},
                            "node02"),
              "102": _ended("102", {}, "node01")}),
            (["103"], {"103": _ended("103", {}, "node03")})]


def test_a_finished_summary_narrowed_to_a_node_leaves_out_jobs_not_on_it(monkeypatch):
    sacct = _sacct_calls(monkeypatch)
    got = list(select_mod._enrich(iter(_two_chunks()), _cfg(), None, 1, None,
                                  nodename="node01"))
    assert [ids for ids, _records, _data in got] == [["100", "102"]]
    (_ids, records, _data), = got
    assert set(records["100"].stats["nodes"]) == {"node01"}
    assert jobstats_metrics(records["100"].stats).value("CPU%") == 50
    assert (records["100"].nodes, records["102"].nodes) == ("1", "1")
    assert sacct == [], "the whole job's accounting was read for one node"

    whole = list(select_mod._enrich(iter(_two_chunks()), _cfg(), None, 1, None))
    assert [ids for ids, _records, _data in whole] == [["100", "101", "102"], ["103"]]
    assert sacct == [["102"], ["103"]]


def test_a_node_narrowed_finished_summary_keeps_only_that_nodes_refilled_series(monkeypatch):
    _sacct_calls(monkeypatch)
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())

    def fill(records, jobids, client, timeout, workers, force, average, failed=None):
        for jid in jobids:
            records[jid].stats = dict(SPLIT)

    monkeypatch.setattr(select_mod, "fill_running", fill)
    (_ids, records, _data), = list(select_mod._enrich(
        iter([(["100"], {"100": _ended("100", dict(SPLIT), "node01,node02")})]), _cfg(),
        None, 1, None, no_jobstats=True, nodename="node02"))
    assert set(records["100"].stats["nodes"]) == {"node02"}
    assert jobstats_metrics(records["100"].stats).value("CPU%") == 0


def test_a_node_filter_is_judged_over_the_whole_finished_selection(monkeypatch):
    _sacct_calls(monkeypatch)
    later = list(select_mod._enrich(iter(_two_chunks()[::-1]), _cfg(), None, 1, None,
                                    nodename="node01"))
    assert [ids for ids, _records, _data in later] == [["100", "102"]]

    with pytest.raises(ScopeError) as exc:
        list(select_mod._enrich(iter(_two_chunks()), _cfg(), None, 1, None,
                                nodename="node09"))
    assert str(exc.value) == ("no data for node 'node09' in this selection; it ran on: "
                              "node01, node02, node03")


def _cards(*minors):
    node = dict(_host(2, 300), gpu_utilization={m: 50.0 for m in minors},
                gpu_used_memory={m: 1 for m in minors}, gpu_total_memory={m: 8 for m in minors})
    return {"total_time": 600, "nodes": {"node01": node}}


def _held():
    return {"100": _ended("100", _cards("0", "1"), "node01", gpus=2),
            "101": _ended("101", _cards("2"), "node01", gpus=1),
            "102": _ended("102", {"total_time": 600, "nodes": {"node01": _host(2, 300)}},
                          "node01")}


def test_a_finished_summary_narrowed_to_gpu_ids_leaves_out_jobs_holding_none(monkeypatch):
    _sacct_calls(monkeypatch)
    (ids, records, _data), = list(select_mod._enrich(
        iter([(["100", "101", "102"], _held())]), _cfg(), None, 1, None, gpu_ids=("0",)))
    assert ids == ["100"], "a job without card 0 stayed in the summary"
    assert records["100"].gpus == 1

    with pytest.raises(ScopeError) as exc:
        list(select_mod._enrich(iter([(["101", "102"], _held())]), _cfg(), None, 1, None,
                                gpu_ids=("0",)))
    assert str(exc.value) == "no data for GPU '0' in this selection; it used: 2"


def test_a_gpu_id_is_judged_over_the_whole_finished_selection(monkeypatch):
    _sacct_calls(monkeypatch)
    held = _held()
    chunks = [(["101"], {"101": held["101"]}), (["100"], {"100": held["100"]})]
    got = list(select_mod._enrich(iter(chunks), _cfg(), None, 1, None, gpu_ids=("0",)))
    assert [ids for ids, _records, _data in got] == [["100"]]


def _gpu_maps(*busy):
    return {"gpu_utilization": dict(zip(("0", "1"), busy)),
            "gpu_used_memory": {"0": 1, "1": 1}, "gpu_total_memory": {"0": 8, "1": 8}}


@pytest.mark.parametrize("nodename,gpu_ids,cards,busy", [
    ("node01", (), 2, 70),
    (None, ("1",), 2, 35),
    ("node02", ("0",), 1, 10),
])
def test_a_narrowed_still_running_job_gets_the_gpu_figures_of_its_kept_cards(
        monkeypatch, nodename, gpu_ids, cards, busy):
    from sgpu.scope import job_ave_stats
    _sacct_calls(monkeypatch)
    measured = []
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    monkeypatch.setattr(select_mod, "compute_dcgm",
                        lambda records, ids, *a, **k: measured.extend(ids) or {})
    monkeypatch.setattr(job_ave_stats, "host_stats", lambda *a, **k: {
        "node01": _host(2, 300), "node02": _host(2, 300)})
    monkeypatch.setattr(job_ave_stats, "per_gpu_stats", lambda *a, **k: {
        "node01": _gpu_maps(80.0, 60.0), "node02": _gpu_maps(10.0, 10.0)})
    live = JobRecord(jobid="7", state="RUNNING", name="j", runtime="00:10:00", nodes="2",
                     gpus=4, stats={}, start=0, end=600, duration=600, jobid_raw="7",
                     cluster="c", user="alice", nodelist="node01,node02")

    (ids, records, _data), = list(select_mod._enrich(
        iter([(["7"], {"7": live})]), _cfg(), None, 1, [dcgm.spec_named("smact")],
        nodename=nodename, gpu_ids=gpu_ids))
    assert ids == ["7"] and measured == ["7"], "the job's GPU series were never read"
    assert records["7"].gpus == cards
    assert jobstats_metrics(records["7"].stats, cards).value("GPU%") == busy
