import dataclasses
import math

import pytest

from sgpu.scope import dcgm
from sgpu.scope import timeseries as ts
from sgpu.scope.dcgm import spec_named
from sgpu.scope.errors import ScopeError

CARD = {"uuid": "GPU-a", "node": "node01", "minor": "0", "model": "NVIDIA H200"}


class RangeClient:
    """Answers every range query with ``found``, and a timestamp() query with a scrape at
    each sample's own stamp."""

    sampling_period = 60

    def __init__(self, found=()):
        self.found = list(found)
        self.asked = []

    def query_range(self, query, start, end, step, timeout=None):
        self.asked.append(query)
        if query.startswith("timestamp("):
            return [dict(one, values=[[at, str(at)] for at, _value in one["values"]])
                    for one in self.found]
        return self.found


def _job(raw, node, **overrides):
    job = {"jobid": str(raw), "user": "alice", "node": node, "start_epoch": 1000,
           "elapsed_seconds": 600}
    job.update(overrides)
    return job


def _per_node_series(raw, divisors, start, end, step, period, client, timeout, specs=None,
                     failed=None):
    return {node: {start: {"CPU%": 50.0}} for node in divisors}


def test_a_named_node_limits_the_host_series_to_that_node():
    nodes = {"n1": {"cpus": 4}, "n2": {"cpus": 8}, "n3": {}}
    assert ts.cgroup_hosts(nodes, None) == (nodes, ["n1", "n2"])
    assert ts.cgroup_hosts(nodes, "n2") == ({"n2": {"cpus": 8}}, ["n2"])
    assert ts.cgroup_hosts(nodes, "n3") == (nodes, [])
    assert ts.cgroup_hosts(nodes, "n9") == (nodes, [])


@pytest.mark.parametrize("name,raw,expected", [("memtemp", 0, None), ("memtemp", 61, 61),
                                             ("nvlink", 1000, 1048.576),
                                             ("temp", 0, 0)])
def test_gpu_series_metric_units_and_zero_readings(name, raw, expected):
    spec = spec_named(name)
    client = RangeClient([{"metric": {"UUID": "GPU-a"}, "values": [[1000, str(raw)]]}])
    series = ts._gpu_samples(client, [spec], ["GPU-a"], 1000, 1000, 60, None)[0]
    value = series["GPU-a"][1000][spec.header]
    if expected is None:
        assert math.isnan(value)
    else:
        assert value == pytest.approx(expected)


def test_two_columns_on_one_series_cost_one_query_and_a_bad_point_is_unknown():
    client = RangeClient([
        {"metric": {"UUID": "GPU-a"}, "values": [[1000, "250"], [1060, "n/a"], [1120, "260"]]},
        {"metric": {"UUID": "GPU-z"}, "values": [[1000, "1"]]},
    ])
    series, instanced = ts._gpu_samples(client, [spec_named("power"), spec_named("pwrmax")],
                                        ["GPU-a"], 1000, 1120, 60, None)[:2]
    assert len(client.asked) == 1
    assert " and " not in client.asked[0]
    assert sorted(series["GPU-a"]) == [1000, 1060, 1120]
    assert series["GPU-a"][1000] == {"POWER_W": 250.0}
    assert math.isnan(series["GPU-a"][1060]["POWER_W"])
    assert series["GPU-a"][1120] == {"POWER_W": 260.0}
    assert instanced == frozenset()


def test_a_sample_time_the_platform_cannot_show_is_no_sample():
    client = RangeClient([{"metric": {"UUID": "GPU-a"},
                           "values": [[1e20, "250"], [-1, "251"], [float("inf"), "252"],
                                      [10 ** 400, "253"], [1000, "260"]]}])
    series, _instanced = ts._gpu_samples(client, [spec_named("power")], ["GPU-a"], 1000, 1000,
                                         60, None)[:2]
    assert series == {"GPU-a": {1000: {"POWER_W": 260.0}}}


def test_a_series_that_names_a_gpu_instance_marks_its_card():
    client = RangeClient([
        {"metric": {"UUID": "GPU-a", "GPU_I_ID": "3"}, "values": [[1000, "250"]]},
        {"metric": {"UUID": "GPU-b", "GPU_I_ID": ""}, "values": [[1000, "100"]]},
    ])
    series, instanced = ts._gpu_samples(client, [spec_named("power")], ["GPU-a", "GPU-b"],
                                        1000, 1000, 60, None)[:2]
    assert instanced == frozenset({"GPU-a"})
    assert series["GPU-b"] == {1000: {"POWER_W": 100.0}}


def _reported_twice(first, second):
    return RangeClient([
        {"metric": {"UUID": "GPU-a", "instance": "a"}, "values": [[1000, first], [1060, "5"]]},
        {"metric": {"UUID": "GPU-a", "instance": "b"}, "values": [[1000, second], [1060, "5"]]},
    ])


@pytest.mark.parametrize("first,second", [("99", "0"), ("0", "99"), ("NaN", "0"), ("0", "NaN"),
                                          ("n/a", "0"), ("0", "n/a"), (False, "0"), ("0", False),
                                          (True, "1"), ("1", True), (None, "0"), ("0", None),
                                          ([1], "1"), ("1", [1]), ({"v": 1}, "1"),
                                          ("1", {"v": 1})])
def test_a_fresh_fetch_reads_two_different_readings_of_one_card_as_unknown(first, second):
    series, _instanced = ts._gpu_samples(_reported_twice(first, second), [spec_named("power")],
                                         ["GPU-a"], 1000, 1060, 60, None, fresh=True)[:2]
    assert math.isnan(series["GPU-a"][1000]["POWER_W"])
    assert series["GPU-a"][1060] == {"POWER_W": 5.0}


def test_a_fresh_fetch_takes_equal_readings_of_one_card_as_one():
    series, _instanced = ts._gpu_samples(_reported_twice("0", "0"), [spec_named("power")],
                                         ["GPU-a"], 1000, 1060, 60, None, fresh=True)[:2]
    assert series == {"GPU-a": {1000: {"POWER_W": 0.0}, 1060: {"POWER_W": 5.0}}}


def test_an_unbounded_fetch_still_lets_the_later_series_win():
    series, _instanced = ts._gpu_samples(_reported_twice("99", "0"), [spec_named("power")],
                                         ["GPU-a"], 1000, 1060, 60, None)[:2]
    assert series == {"GPU-a": {1000: {"POWER_W": 0.0}, 1060: {"POWER_W": 5.0}}}


@pytest.mark.parametrize("first,second", [("n/a", "0"), ("0", "n/a"), ("NaN", "0"),
                                          ("0", "+Inf"), (None, "0"), ("0", [1])])
def test_an_unbounded_fetch_lets_a_number_win_over_a_reading_that_is_not_one(first, second):
    series, _instanced = ts._gpu_samples(_reported_twice(first, second), [spec_named("power")],
                                         ["GPU-a"], 1000, 1060, 60, None)[:2]
    assert series == {"GPU-a": {1000: {"POWER_W": 0.0}, 1060: {"POWER_W": 5.0}}}


@pytest.mark.parametrize("first,second", [("NaN", "n/a"), ("+Inf", "-Inf"), ("n/a", None)])
def test_an_unbounded_fetch_keeps_a_stamp_no_series_gave_a_number_for_as_unknown(first,
                                                                                 second):
    series, _instanced = ts._gpu_samples(_reported_twice(first, second), [spec_named("power")],
                                         ["GPU-a"], 1000, 1060, 60, None)[:2]
    assert math.isnan(series["GPU-a"][1000]["POWER_W"])
    assert series["GPU-a"][1060] == {"POWER_W": 5.0}


@pytest.mark.parametrize("fresh", [False, True])
def test_a_sample_without_a_usable_stamp_is_skipped(fresh):
    client = RangeClient([{"metric": {"UUID": "GPU-a"}, "values": [[1000, "5"], ["x", "6"]]}])
    series, _instanced = ts._gpu_samples(client, [spec_named("power")], ["GPU-a"], 1000, 1060,
                                         60, None, fresh=fresh)[:2]
    assert series == {"GPU-a": {1000: {"POWER_W": 5.0}}}


def test_a_fresh_fetch_asks_the_metric_and_the_job_join_for_a_scrape_within_each_step():
    client = RangeClient([{"metric": {"UUID": "GPU-a"}, "values": [[1000, "5"]]}])
    ts._gpu_samples(client, [spec_named("power")], ["GPU-a"], 1000, 1120, 60, None,
                    raw_jobid="100", fresh=True)
    metric = 'DCGM_FI_DEV_POWER_USAGE{UUID=~"^(GPU-a)$"}'
    joined = 'nvidia_gpu_jobId{uuid=~"^(GPU-a)$"}'
    assert client.asked == [
        '(%s and timestamp(%s) > time() - 60) and on(UUID) label_replace((%s and '
        'timestamp(%s) > time() - 60) == 100, "UUID", "$1", "uuid", "(.*)")'
        % (metric, metric, joined, joined),
        "timestamp(%s)" % metric]


class ScrapeClient:
    """Answers a query for values of a series in ``scrapes``, by metric name, with a sample at
    each stamp its raw scrape times give, and timestamp() of it with those times, whether or
    not they are within the step."""

    sampling_period = 60

    def __init__(self, scrapes):
        self.scrapes = scrapes
        self.asked = []

    def query_range(self, query, start, end, step, timeout=None):
        self.asked.append(query)
        timed = query.startswith("timestamp(")
        labels, times = self.scrapes[query.removeprefix("timestamp(").lstrip("(").split("{")[0]]
        return [{"metric": labels,
                 "values": [[at, str(when) if timed else "5"] for at, when in times.items()]}]


EVERY_STEP = {1000: 999, 1060: 1059, 1120: 1119}

JOINED = 'nvidia_gpu_jobId{uuid=~"^(GPU-a)$"}'


def _owned(join, labeled=None):
    scrapes = {"DCGM_FI_DEV_POWER_USAGE": ({"UUID": "GPU-a"}, EVERY_STEP),
               "DCGM_FI_DEV_GPU_UTIL": ({"UUID": "GPU-a"}, EVERY_STEP),
               "nvidia_gpu_jobId": ({"uuid": "GPU-a", "instance": "a"}, join)}
    if labeled is not None:
        scrapes["DCGM_FI_PROF_SM_ACTIVE"] = ({"UUID": "GPU-a", "hpc_job": "100"}, labeled)
    return ScrapeClient(scrapes)


def _fresh_breaks(client, names=("power",), raw_jobid="100"):
    breaks = {}
    ts._gpu_samples(client, [spec_named(name) for name in names], ["GPU-a"], 1000, 1120, 60,
                    None, raw_jobid=raw_jobid, fresh=True, breaks=breaks)
    return breaks


@pytest.mark.parametrize("join,broken", [
    ({1000: 941, 1060: 1001, 1120: 1061}, []),
    ({1000: 941, 1060: 1031, 1120: 1119}, []),
    ({1000: 941, 1060: 1001, 1120: 1119}, [1120]),
    ({1000: 941, 1060: 1000, 1120: 1061}, [1060, 1120]),
], ids=["own-cadence", "a-step-and-a-half-apart", "further-apart", "time-unknown"])
def test_a_card_whose_job_join_scrapes_do_not_continue_breaks_its_run(join, broken):
    breaks = _fresh_breaks(_owned(join))
    assert breaks == ({"GPU-a": {stamp: {"POWER_W"} for stamp in broken}} if broken else {})


def test_a_fresh_fetch_asks_the_job_join_for_its_own_scrapes_once_per_job():
    client = _owned({1000: 941, 1060: 1001, 1120: 1061})
    _fresh_breaks(client, ("power", "duty_dcgm"))
    assert [query for query in client.asked if JOINED in query and "on(UUID)" not in query] == [
        "(%s and timestamp(%s) > time() - 60) == 100" % (JOINED, JOINED),
        "timestamp(%s)" % JOINED]


def test_a_fetch_without_a_job_to_own_the_card_asks_the_job_join_nothing():
    client = _owned({1000: 941, 1060: 1001, 1120: 1119})
    assert _fresh_breaks(client, raw_jobid=None) == {}
    assert not any(JOINED in query for query in client.asked)


@pytest.mark.parametrize("join,labeled,broken", [
    ({1000: 941, 1060: 1001, 1120: 1119}, {1060: 1059, 1120: 1119}, []),
    ({}, {1000: 941, 1060: 1001, 1120: 1119}, [1120]),
], ids=["label-between-join-scrapes", "label-alone"])
def test_the_job_label_series_and_the_job_join_own_a_card_as_one(monkeypatch, join, labeled,
                                                                  broken):
    monkeypatch.setattr(dcgm.config, "gpu_job_label", lambda: "hpc_job")
    client = _owned(join, labeled)
    breaks = _fresh_breaks(client)
    assert breaks == ({"GPU-a": {stamp: {"POWER_W"} for stamp in broken}} if broken else {})
    assert 'timestamp(DCGM_FI_PROF_SM_ACTIVE{hpc_job="100",UUID=~"^(GPU-a)$"})' in client.asked


class HandoverClient:
    """Answers for one card from a series per instance label in ``scrapes``, which gives each
    one's raw scrape time by stamp, every reading idle."""

    sampling_period = 60

    def __init__(self, scrapes):
        self.scrapes = scrapes

    def query_range(self, query, start, end, step, timeout=None):
        timed = query.startswith("timestamp(")
        return [{"metric": {"UUID": "GPU-a", "instance": name},
                 "values": [[at, str(when) if timed else "0"] for at, when in times.items()]}
                for name, times in self.scrapes.items()]


@pytest.mark.parametrize("new,broken", [
    ({1120: 1120}, [1120]),
    ({1120: 1061}, []),
    ({1060: 1059, 1120: 1119}, []),
], ids=["gap", "continuous", "overlap"])
def test_a_card_whose_series_is_replaced_breaks_its_run_only_across_a_gap(new, broken):
    """The old series' last scrape is at 1001, behind its sample at 1060; the new series takes
    over at 1120, its first scrape 119 or 60 seconds later, or it overlaps the old one."""
    client = HandoverClient({"old": {1000: 941, 1060: 1001}, "new": new})
    breaks = _fresh_breaks(client, raw_jobid=None)
    assert breaks == ({"GPU-a": {stamp: {"POWER_W"} for stamp in broken}} if broken else {})


def test_a_finished_fetch_asks_for_fresh_scrapes_only_when_told(monkeypatch, gpu_record):
    monkeypatch.setattr(ts, "discover_gpus", lambda record, client, timeout, strict=False: [CARD])
    client = RangeClient()
    for fresh in (False, True):
        list(ts.finished_gpu(["100"], {"100": gpu_record}, [spec_named("power")], client,
                             None, fresh=fresh))
    assert [query.count("> time() - ") for query in client.asked] == [0, 2]


def _discovered(monkeypatch, *cards):
    monkeypatch.setattr(ts, "discover_gpus",
                        lambda record, client, timeout, strict=False: list(cards))


def test_a_card_discovery_places_twice_refuses_the_verdict_fetch(monkeypatch, gpu_record):
    _discovered(monkeypatch, dict(CARD, minor="0"), dict(CARD, minor="1"))
    with pytest.raises(ScopeError, match="job 100: discovery places card GPU-a at node01:0 "
                                         "and node01:1"):
        list(ts.finished_gpu(["100"], {"100": gpu_record}, [spec_named("power")],
                             RangeClient(), None, fresh=True))


def test_other_fetches_still_keep_one_place_for_a_card_discovery_places_twice(monkeypatch,
                                                                            gpu_record):
    _discovered(monkeypatch, dict(CARD, minor="0"), dict(CARD, minor="1"))
    got = list(ts.finished_gpu(["100"], {"100": gpu_record}, [spec_named("power")],
                               RangeClient(), None))
    assert got[0].gpus == {"GPU-a": ("node01", "1", "NVIDIA H200")}


def test_one_place_spelled_two_ways_is_one_card(monkeypatch, gpu_record):
    _discovered(monkeypatch, dict(CARD, node="node01.cluster.example"), dict(CARD, minor=0))
    got = list(ts.finished_gpu(["100"], {"100": gpu_record}, [spec_named("power")],
                               RangeClient(), None, fresh=True))
    assert len(got) == 1


def test_a_finished_job_without_gpu_samples_is_warned_about_and_skipped(monkeypatch, capsys,
                                                                     gpu_record):
    monkeypatch.setattr(ts, "discover_gpus", lambda record, client, timeout: [])
    got = list(ts.finished_gpu(["100", "404"], {"100": gpu_record}, [spec_named("smact")],
                               RangeClient(), None))
    assert got == []
    err = capsys.readouterr().err
    assert "warn: job 100 has no GPU samples" in err
    assert "warn: job 404 has no GPU samples" in err


class _Refusing(RangeClient):
    """Refuses every range query for ``metric``, as Prometheus does when one times out."""

    def __init__(self, metric, found=()):
        super().__init__(found)
        self.metric = metric

    def query_range(self, query, start, end, step, timeout=None):
        if self.metric in query:
            self.asked.append(query)
            raise RuntimeError("query timed out")
        return super().query_range(query, start, end, step, timeout)


def test_a_view_warns_that_a_metric_whose_query_failed_is_unknown_not_absent(monkeypatch, capsys,
                                                                            gpu_record):
    monkeypatch.setattr(ts, "discover_gpus", lambda record, client, timeout: [CARD])
    client = _Refusing("DCGM_FI_PROF_SM_ACTIVE",
                       [{"metric": {"UUID": "GPU-a"}, "values": [[1000, "250"]]}])
    got, = ts.finished_gpu(["100"], {"100": gpu_record}, [spec_named("smact"),
                                                          spec_named("power")], client, None)
    assert got.gpu == {"GPU-a": {1000: {"POWER_W": 250.0}}}
    assert got.failed == {"SM_ACT%": "the SM_ACT% range query failed: RuntimeError: query timed out"}
    assert capsys.readouterr().err == (
        "warn: job 100: the SM_ACT% range query failed: RuntimeError: query timed out; its "
        "readings are unknown, not absent\n")


def test_a_job_without_cpu_records_still_yields_its_gpu_series(monkeypatch, gpu_record):
    monkeypatch.setattr(ts, "discover_gpus", lambda record, client, timeout: [CARD])
    monkeypatch.setattr(ts, "host_stats", lambda *args, **kwargs: {})
    client = RangeClient([{"metric": {"UUID": "GPU-a"}, "values": [[1000, "0.5"]]}])
    got = list(ts.finished_gpu(["100"], {"100": dataclasses.replace(gpu_record, stats={})},
                               [spec_named("smact")], client, None, with_host=True))
    assert len(got) == 1
    assert got[0].host == {}
    assert got[0].gpus == {"GPU-a": ("node01", "0", "NVIDIA H200")}
    assert got[0].gpu == {"GPU-a": {1000: {"SM_ACT%": 50.0}}}


def test_finished_host_series_follow_the_node_filter(monkeypatch, gpu_record, cpu_record):
    monkeypatch.setattr(ts, "host_series", _per_node_series)
    records = {"100": gpu_record, "200": cpu_record}
    match = ts.UnitFilter("node01")
    got = list(ts.finished_host(["100", "200"], records, RangeClient(), None, match=match))
    assert [(s.jobid, s.hosts) for s in got] == [("100", ("node01",))]
    assert set(got[0].host) == {"node01"}
    match.check()

    elsewhere = ts.UnitFilter("node09")
    assert list(ts.finished_host(["100", "200"], records, RangeClient(), None,
                                 match=elsewhere)) == []
    with pytest.raises(ScopeError) as exc:
        elsewhere.check()
    assert "it ran on: node01, node02" in str(exc.value)


def test_running_host_series_skip_unknown_runtimes_and_follow_the_node_filter(monkeypatch,
                                                                            capsys):
    monkeypatch.setattr(ts, "host_stats_many", lambda elapsed_by_job, at, client, timeout, failed: {
        1: {"n1": {"cpus": 4}}, 2: {"n2": {"cpus": 4}}})
    monkeypatch.setattr(ts, "host_series", _per_node_series)
    jobs = {1: _job(1, "n1"), 2: _job(2, "n2"), 3: _job(3, "n3", start_epoch=None)}
    match = ts.UnitFilter("n2")
    got = ts.running_host(jobs, RangeClient(), None, 2, match=match)
    assert list(got) == [2]
    assert got[2].hosts == ("n2",) and got[2].jobid == "2"
    assert "skipping CPU/MEM series for job 3: unknown runtime" in capsys.readouterr().err
    match.check()


def test_running_host_series_can_skip_unknown_runtimes_quietly(monkeypatch, capsys):
    monkeypatch.setattr(ts, "host_stats_many", lambda *args: {1: {"n1": {"cpus": 4}}})
    monkeypatch.setattr(ts, "host_series", _per_node_series)
    jobs = {1: _job(1, "n1"), 3: _job(3, "n3", elapsed_seconds=None)}
    got = ts.running_host(jobs, RangeClient(), None, 2, warn=False)
    assert list(got) == [1]
    assert capsys.readouterr().err == ""
