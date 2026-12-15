import math

import pytest

from sgpu.scope import cpu, models
from sgpu.scope.cpu import RATE_LOOKBACK_SCRAPES, host_series, spec_named, specs_named
from sgpu.scope.jobstats import jobstats_metrics


class FakeClient:
    def __init__(self, values=None, sampling_period=60):
        self.values = values or {}
        self.sampling_period = sampling_period
        self.calls = []

    def query_range(self, query, start, end, step, timeout=None):
        self.calls.append(query)
        timed = query.startswith("timestamp(")
        for metric, by_host in self.values.items():
            if metric in query:
                return [{"metric": {"host": "%s:9100" % host},
                         "values": [[ts, str(ts if timed else v)] for ts, v in pts]}
                        for host, pts in by_host.items()]
        return []


CPU_SECS = "cgroup_cpu_total_seconds"
RSS = "cgroup_memory_rss_bytes"


class _HostSummaryDown:
    """Answers every host summary query but the core count's, which times out."""

    sampling_period = 60

    def query(self, query, at, timeout=None):
        if "cgroup_cpus" in query:
            raise RuntimeError("query timed out")
        return [{"metric": {"jobid": "7", "host": "n1"}, "value": [at, "100"]}]


def test_a_host_summary_query_that_failed_leaves_its_figures_unknown_not_absent():
    lost: dict = {}
    found = cpu.host_stats_many({7: 600}, 1000, _HostSummaryDown(), None, lost)
    assert "cpus" not in found[7]["n1"]
    assert lost == {"cpus": "the cgroup_cpus query failed: RuntimeError: query timed out"}
    assert cpu.summary_failures(lost) == {
        "CPU%": "the cgroup_cpus query failed: RuntimeError: query timed out, so CPU% is unknown"}


def test_catalog_keys_and_headers_are_unique():
    keys = [spec.key for spec in cpu.catalog().metrics]
    headers = [spec.header for spec in cpu.catalog().metrics]
    assert len(keys) == len(set(keys))
    assert len(headers) == len(set(headers))


def test_default_specs_are_the_two_the_summary_has_always_shown():
    assert [spec.header for spec in cpu.catalog().default_specs] == ["CPU%", "MEM%"]
    assert all(spec.group == "default" for spec in cpu.catalog().default_specs)


def test_every_spec_names_a_denominator_that_is_a_jobstats_summary_field():
    assert {spec.denom for spec in cpu.catalog().metrics} == {"cpus", "total_memory"}


def test_spec_named_resolves_by_key_and_by_header():
    assert spec_named("cpu") is cpu.catalog().spec_by_key["cpu"]
    assert spec_named("CPU%") is cpu.catalog().spec_by_key["cpu"]
    assert spec_named("cpu%") is cpu.catalog().spec_by_key["cpu"]
    assert spec_named("nonesuch") is None


def test_specs_named_returns_catalog_order_and_drops_duplicates():
    specs = specs_named(["mem", "cpu", "MEM%", "nonesuch"])
    assert [spec.key for spec in specs] == ["cpu", "mem"]


def test_a_counter_gets_a_rate_window_wider_than_the_display_step():
    spec = cpu.catalog().spec_by_key["cpu"]
    assert spec.query("12345", step=60, sampling_period=60) == (
        "rate(cgroup_cpu_total_seconds{jobid='12345',step='',task=''}[240s])")
    assert "[240s]" in spec.query("12345", step=30, sampling_period=60)
    assert "[1000s]" in spec.query("12345", step=1000, sampling_period=60)


def test_the_rate_window_is_the_documented_multiple_of_the_scrape():
    spec = cpu.catalog().spec_by_key["cpu"]
    assert "[%ds]" % (RATE_LOOKBACK_SCRAPES * 60) in spec.query("1", 60, 60)


def test_a_gauge_is_read_directly_with_no_rate():
    assert cpu.catalog().spec_by_key["mem"].query("12345", step=60, sampling_period=60) == (
        "cgroup_memory_rss_bytes{jobid='12345',step='',task=''}")


@pytest.mark.parametrize("key,reading", [
    ("cpu", "rate(cgroup_cpu_total_seconds{jobid='12345',step='',task=''}[240s])"),
    ("mem", "cgroup_memory_rss_bytes{jobid='12345',step='',task=''}"),
])
def test_a_verdict_fetch_asks_for_a_scrape_of_the_metric_within_each_step(key, reading):
    spec = cpu.catalog().spec_by_key[key]
    assert spec.query("12345", step=60, sampling_period=60, fresh=True) == (
        "%s and timestamp(%s{jobid='12345',step='',task=''}) > time() - 60"
        % (reading, spec.metric))


def test_a_verdict_fetch_bounds_every_host_query_by_its_own_step():
    client = FakeClient({CPU_SECS: {"nodeA": [(1000, 1.0)]}})
    host_series("12345", {"nodeA": {"cpus": 4, "total_memory": 8e9}}, 1000, 1060, 30, 60,
                client, None, specs=list(cpu.catalog().metrics), fresh=True)
    asked = [query for query in client.calls if not query.startswith("timestamp(")]
    assert len(asked) == len(cpu.catalog().metrics)
    assert all(query.endswith(") > time() - 30") and " and timestamp(" in query
               for query in asked)
    assert [query for query in client.calls if query.startswith("timestamp(")] == [
        "timestamp(%s{jobid='12345',step='',task=''})" % CPU_SECS]


@pytest.mark.parametrize("spec", cpu.catalog().metrics, ids=lambda s: s.key)
def test_every_query_pins_the_job_level_cgroup(spec):
    query = spec.query("12345", step=60, sampling_period=60)
    assert "jobid='12345',step='',task=''" in query
    assert spec.metric in query


def test_host_series_divides_each_sample_by_its_hosts_own_divisor():
    client = FakeClient({
        CPU_SECS: {"nodeA": [(1000, 0.5), (1060, 1.0)]},
        RSS: {"nodeA": [(1000, 4e9), (1060, 8e9)]},
    })
    series = host_series("12345", {"nodeA": {"cpus": 4, "total_memory": 8e9}},
                         start=1000, end=1060, step=60, sampling_period=60,
                         client=client, timeout=None)
    assert series["nodeA"][1000] == {"CPU%": 12.5, "MEM%": 50.0}
    assert series["nodeA"][1060] == {"CPU%": 25.0, "MEM%": 100.0}


def test_host_series_defaults_to_the_default_group_only():
    client = FakeClient({CPU_SECS: {"nodeA": [(1000, 1.0)]}})
    host_series("12345", {"nodeA": {"cpus": 4}}, 1000, 1060, 60, 60, client, None)
    assert len(client.calls) == len(cpu.catalog().default_specs)


def test_host_series_honours_a_widened_spec_list():
    client = FakeClient({
        CPU_SECS: {"nodeA": [(1000, 2.0)]},
        "cgroup_cpu_user_seconds": {"nodeA": [(1000, 1.5)]},
        "cgroup_cpu_system_seconds": {"nodeA": [(1000, 0.5)]},
    })
    specs = specs_named(["cpu", "cpu_user", "cpu_sys"])
    series = host_series("12345", {"nodeA": {"cpus": 4}}, 1000, 1060, 60, 60,
                         client, None, specs)
    assert series["nodeA"][1000] == {"CPU%": 50.0, "CPU_USER%": 37.5, "CPU_SYS%": 12.5}


def test_a_missing_denominator_skips_only_that_metric():
    client = FakeClient({
        CPU_SECS: {"nodeA": [(1000, 1.0)]},
        RSS: {"nodeA": [(1000, 4e9)]},
    })
    series = host_series("12345", {"nodeA": {"cpus": 4}},
                         1000, 1060, 60, 60, client, None)
    assert series["nodeA"][1000] == {"CPU%": 25.0}


def test_host_series_skips_a_host_with_no_resolved_divisor():
    client = FakeClient({CPU_SECS: {"nodeA": [(1000, 1.0)], "nodeB": [(1000, 1.0)]}})
    series = host_series("12345", {"nodeA": {"cpus": 4}}, 1000, 1060, 60, 60,
                         client, None)
    assert "nodeA" in series and "nodeB" not in series


def test_a_zero_divisor_is_skipped_not_divided_by():
    client = FakeClient({CPU_SECS: {"nodeA": [(1000, 1.0)]}})
    series = host_series("12345", {"nodeA": {"cpus": 0}}, 1000, 1060, 60, 60,
                         client, None)
    assert series == {}


@pytest.mark.parametrize("divisor", [math.inf, -math.inf, math.nan, 0, -4],
                         ids=["inf", "-inf", "nan", "zero", "negative"])
def test_a_divisor_that_is_not_a_finite_number_above_zero_never_gives_a_percentage(divisor):
    values = {CPU_SECS: {"nodeA": [(1000, 0.5), (1060, 1.0)]},
              RSS: {"nodeA": [(1000, 4e9), (1060, 8e9)]}}
    divisors = {"nodeA": {"cpus": divisor, "total_memory": divisor}}
    fresh = host_series("12345", divisors, 1000, 1060, 60, 60, FakeClient(values), None,
                        fresh=True)
    assert sorted(fresh["nodeA"]) == [1000, 1060]
    assert all(set(cells) == {"CPU%", "MEM%"} and all(math.isnan(v) for v in cells.values())
               for cells in fresh["nodeA"].values())
    assert host_series("12345", divisors, 1000, 1060, 60, 60, FakeClient(values), None) == {}


class _HostFields:
    """Prometheus answering every host summary query for job 12345 on nodeA with ``answer``."""

    sampling_period = 60

    def __init__(self, answer):
        self.answer = answer

    def query(self, query, at, timeout=None):
        return [{"metric": {"host": "nodeA:9306", "jobid": "12345"}, "value": [at, self.answer]}]


@pytest.mark.parametrize("answer", ["NaN", "+Inf", "-Inf", False, True, "junk"])
def test_a_host_field_from_prometheus_that_is_not_finite_is_unknown_not_an_error(answer):
    client = _HostFields(answer)
    for nodes in (cpu.host_stats("12345", 3600, 1000, client),
                  cpu.host_stats_many({12345: 3600}, 1000, client)[12345]):
        assert sorted(nodes["nodeA"]) == ["cpus", "total_memory", "total_time", "used_memory"]
        assert not any(math.isfinite(value) for value in nodes["nodeA"].values())
        got = jobstats_metrics({"total_time": 3600, "nodes": nodes}, gpus=0)
        assert got.state("CPU%") == got.state("MEM%") == models.UNKNOWN


def test_host_series_strips_the_port_from_the_host_label():
    client = FakeClient({CPU_SECS: {"nodeA": [(1000, 1.0)]}})
    series = host_series("12345", {"nodeA": {"cpus": 4}}, 1000, 1060, 60, 60,
                         client, None)
    assert "nodeA" in series and "nodeA:9100" not in series


def test_host_series_tolerates_a_query_failure():
    class Boom(FakeClient):
        def query_range(self, *a, **kw):
            raise RuntimeError("prometheus is down")

    series = host_series("12345", {"nodeA": {"cpus": 4, "total_memory": 8e9}},
                         1000, 1060, 60, 60, Boom(), None)
    assert series == {}


def test_one_failing_metric_leaves_the_others_populated():
    class HalfDown(FakeClient):
        def query_range(self, query, *a, **kw):
            if RSS in query:
                raise RuntimeError("prometheus is down")
            return super().query_range(query, *a, **kw)

    client = HalfDown({CPU_SECS: {"nodeA": [(1000, 1.0)]}})
    series = host_series("12345", {"nodeA": {"cpus": 4, "total_memory": 8e9}},
                         1000, 1060, 60, 60, client, None)
    assert series["nodeA"][1000] == {"CPU%": 25.0}


def _two_series(first, second):
    """CPU% for nodeA at one stamp from two series, answered in this order."""
    class TwoSeries(FakeClient):
        def query_range(self, query, start, end, step, timeout=None):
            if CPU_SECS not in query:
                return []
            timed = query.startswith("timestamp(")
            return [{"metric": {"host": "nodeA:9100", "instance": name},
                     "values": [[1000, "1000" if timed else reading]]}
                    for name, reading in (("a", first), ("b", second))]

    return TwoSeries()


def _cpu_at_1000(client, fresh):
    series = host_series("12345", {"nodeA": {"cpus": 4}}, 1000, 1060, 60, 60, client, None,
                         fresh=fresh)
    return series["nodeA"][1000]["CPU%"]


@pytest.mark.parametrize("first,second", [
    ("3.2", "0"), ("0", "3.2"), ("NaN", "0"), ("0", "NaN"), ("-1", "0"), ("0", "-1"),
    ("busy", "0"), ("0", "busy"), (False, "0"), ("0", False), (True, "1"), ("1", True),
    (None, "0"), ("0", None), ([1], "1"), ("1", [1]), ({"v": 1}, "1"), ("1", {"v": 1}),
])
def test_a_verdict_fetch_leaves_a_sample_two_series_disagree_on_unknown(first, second):
    assert math.isnan(_cpu_at_1000(_two_series(first, second), fresh=True))


def test_a_verdict_fetch_keeps_a_reading_two_series_agree_on():
    assert _cpu_at_1000(_two_series("0.4", "0.4"), fresh=True) == 10.0


class _LateScrape(FakeClient):
    """CPU for nodeA at 1000 and 1060 from raw scrapes 118 seconds apart, the later one busy."""

    def query_range(self, query, start, end, step, timeout=None):
        if CPU_SECS not in query:
            return []
        timed = query.startswith("timestamp(")
        return [{"metric": {"host": "nodeA:9100"},
                 "values": [[1000, "941" if timed else "0.4"],
                            [1060, "1059" if timed else "3.2"]]}]


def test_a_verdict_fetch_keeps_a_late_scrape_and_names_its_break():
    breaks: dict = {}
    series = host_series("12345", {"nodeA": {"cpus": 4}}, 1000, 1060, 60, 60, _LateScrape(),
                         None, fresh=True, breaks=breaks)
    assert series == {"nodeA": {1000: {"CPU%": 10.0}, 1060: {"CPU%": 80.0}}}
    assert breaks == {"nodeA": {1060: {"CPU%"}}}


class _Handover(FakeClient):
    """CPU for nodeA from a series per instance label in ``scrapes``, which gives each one's
    raw scrape time by stamp, every reading the same."""

    def __init__(self, scrapes):
        super().__init__()
        self.scrapes = scrapes

    def query_range(self, query, start, end, step, timeout=None):
        if CPU_SECS not in query:
            return []
        timed = query.startswith("timestamp(")
        return [{"metric": {"host": "nodeA:9100", "instance": name},
                 "values": [[at, str(when) if timed else "0.4"] for at, when in times.items()]}
                for name, times in self.scrapes.items()]


@pytest.mark.parametrize("new,broken", [
    ({1120: 1120}, [1120]),
    ({1120: 1061}, []),
    ({1060: 1059, 1120: 1119}, []),
], ids=["gap", "continuous", "overlap"])
def test_a_host_whose_cpu_series_is_replaced_breaks_its_run_only_across_a_gap(new, broken):
    """The old series' last scrape is at 1001, behind its sample at 1060; the new series takes
    over at 1120, its first scrape 119 or 60 seconds later, or it overlaps the old one."""
    breaks: dict = {}
    series = host_series("12345", {"nodeA": {"cpus": 4}}, 1000, 1120, 60, 60,
                         _Handover({"old": {1000: 941, 1060: 1001}, "new": new}), None,
                         fresh=True, breaks=breaks)
    assert sorted(series["nodeA"]) == [1000, 1060, 1120]
    assert breaks == ({"nodeA": {stamp: {"CPU%"} for stamp in broken}} if broken else {})


def test_a_verdict_fetch_keeps_an_unreadable_sample_as_unknown_not_dropped():
    client = FakeClient({CPU_SECS: {"nodeA": [(1000, "busy")]}})
    assert math.isnan(_cpu_at_1000(client, fresh=True))


def test_outside_a_verdict_fetch_the_later_series_still_wins():
    assert _cpu_at_1000(_two_series("3.2", "0"), fresh=False) == 0.0
