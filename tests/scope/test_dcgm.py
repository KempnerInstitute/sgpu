import dataclasses
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import textwrap

import pytest

from sgpu.scope import dcgm, limits, source
from sgpu.scope.dcgm import (
    MODEL_KEY,
    NAME_LABEL,
    JobGpuData,
    columns_for,
    compute_dcgm,
    dcgm_for_job,
    discover_gpus,
    format_by_header,
    format_value,
    gpu_minor_key,
    group_key,
    grouped_window_query,
    pool_and_derive,
    pool_uuids,
    spec_named,
    window_query,
)
from sgpu.scope.errors import ScopeError
from sgpu.scope.jobstats import GIB, jobstats_metrics
from sgpu.scope.slurm import JobRecord
from tests import child_env
from tests.digits import isdigit_spellings


class FakeClient:
    def __init__(self, gpus, values, sampling_period=60, range_values=None,
                 support_grouping=True):
        self.gpus = gpus
        self.values = values
        self.range_values = range_values or {}
        self.sampling_period = sampling_period
        self.support_grouping = support_grouping
        self.queries = []
        self.grouped = 0

    def _grouped_names(self, query):
        if NAME_LABEL not in query:
            return None
        found = re.search(r'__name__=~"\^\(([^)]*)\)\$"', query)
        return found.group(1).split("|") if found else []

    def query(self, query, at, timeout=None):
        self.queries.append(query)
        names = self._grouped_names(query)
        if names is not None:
            if not self.support_grouping:
                return []
            self.grouped += 1
            return [{"metric": {NAME_LABEL: name, "UUID": u}, "value": [at, str(v)]}
                    for name in names for u, v in self.values.get(name, {}).items()]
        for name, per in self.values.items():
            if name in query:
                return [{"metric": {"UUID": u}, "value": [at, str(v)]} for u, v in per.items()]
        if "nvidia_gpu_jobId" in query and " and " not in query:
            return [{"metric": {"uuid": u, "host": node + ":9400", "minor_number": minor}}
                    for u, node, minor in self.gpus]
        return []

    def query_range(self, query, start, end, step, timeout=None):
        self.queries.append(query)
        for name, per in self.range_values.items():
            if name in query:
                return [{"metric": {"UUID": u}, "values": [[ts, str(v)] for ts, v in pts]}
                        for u, pts in per.items()]
        return []


def test_catalog_shape():
    assert len(dcgm.catalog().all_specs) == 31
    assert len(dcgm.catalog().default_specs) == 7
    assert len(dcgm.catalog().gpu_summary_specs) == 4
    assert dcgm.catalog().headers == ("SM_ACT%", "TENSOR%", "DRAM%", "POWER_W")
    headers = [spec.header for spec in dcgm.catalog().all_specs]
    assert len(headers) == len(set(headers))
    assert set(dcgm.catalog().spec_by_header) == set(headers)
    assert len(dcgm.catalog().metrics) > len(dcgm.catalog().all_specs)
    assert any(spec.column == "GPU%" for spec in dcgm.catalog().default_specs)


def test_key_specs_is_the_curated_ts_default():
    assert [spec.header for spec in dcgm.catalog().key_specs] == \
        ["GPU%", "SM_ACT%", "TENSOR%", "DRAM%", "POWER_W"]
    assert set(dcgm.catalog().key_specs) <= set(dcgm.catalog().default_specs)
    active = dcgm.catalog()
    assert all(spec.key not in active.jobstats_backed_keys
               for spec in active.gpu_summary_specs)


def test_dcgm_and_live_columns_are_identical():
    from sgpu.scope.running import build_columns, default_running_specs
    assert columns_for(dcgm.catalog().default_specs) == build_columns(default_running_specs())
    assert [h for _k, h, _d in columns_for(dcgm.catalog().default_specs)] == [
        "GPU%", "SM_ACT%", "TENSOR%", "DRAM%", "POWER_W", "GMEM_GB", "GMEM%"]


def test_hidden_total_memory_is_queried_but_not_a_column():
    assert any(s.header == "GMEM_TOTAL_GB" for s in dcgm.catalog().default_specs)
    assert "GMEM_TOTAL_GB" not in [h for _k, h, _d in columns_for(dcgm.catalog().default_specs)]


def test_gpu_memory_comes_from_the_jobstats_summary_for_a_finished_job(gpu_record):
    overall, per_gpu, _nodes = dcgm_for_job(gpu_record, dcgm.catalog().default_specs, _client(), None)[:3]
    assert per_gpu[("node01", "0")]["GMEM_GB"] == 48.0
    assert per_gpu[("node01", "0")]["GMEM%"] == 60.0
    assert per_gpu[("node01", "1")]["GMEM%"] == 40.0
    assert overall["GMEM%"] == 50.0
    assert overall["GMEM%"] == jobstats_metrics(gpu_record.stats, gpu_record.gpus).value("GMEM%")


def test_format_value():
    assert format_value(dcgm.catalog().spec_by_header["SM_ACT%"], 60.0) == "60.0"
    assert format_value(dcgm.catalog().spec_by_header["POWER_W"], 400.6) == "401"
    assert format_value(dcgm.catalog().spec_by_header["POWER_W"], None) == "-"
    assert format_by_header("SM_ACT%", None) == "-"


def test_nvlink_scaling_and_format():
    value = dcgm.scaled(spec_named("nvlink"), 1000)
    assert value == pytest.approx(1048.576)
    assert format_by_header("NVLINK_MBs", value) == "1048.6"
    assert "received plus sent, in MB/s" in dcgm.DESCRIPTIONS["NVLINK_MBs"]


def test_memory_temperature_zero_is_missing_but_core_temperature_zero_is_not():
    memtemp = spec_named("memtemp")
    assert dcgm.scaled(memtemp, None) is None
    assert dcgm.scaled(memtemp, 0) is None
    assert dcgm.scaled(memtemp, 61) == 61
    assert dcgm.scaled(spec_named("temp"), 0) == 0
    assert format_value(memtemp, dcgm.scaled(memtemp, 0)) == "-"


def test_memory_temperature_override_keeps_zero_missing():
    builtin = spec_named("memtemp")
    override = dcgm.MetricSpec("memtemp", "MEMTEMP_C", "site_memory_temp", 0.1, 0, "default")
    inherited = dcgm._inherit(builtin, override)
    assert inherited.zero_missing is True
    assert dcgm.scaled(inherited, 0) is None
    assert dcgm.scaled(inherited, 610) == 61


def test_memory_temperature_pool_excludes_a_card_without_a_sensor():
    memtemp = spec_named("memtemp")
    per_uuid = {"a": {}, "b": {}}
    for uuid, raw in (("a", 0), ("b", 60)):
        dcgm._store_value(per_uuid, memtemp, {"metric": {"UUID": uuid}, "value": [0, str(raw)]})
    assert per_uuid == {"a": {}, "b": {"MEMTEMP_C": 60}}
    assert pool_uuids(per_uuid, [memtemp], ["a", "b"]) == {"MEMTEMP_C": 60}


def test_gpu_minor_key():
    ids = ["10", "0.1", "?", "2", 0, "MIG-x", "0.0"]
    assert sorted(ids, key=gpu_minor_key) == [0, "0.0", "0.1", "2", "10", "?", "MIG-x"]


@pytest.mark.parametrize("minor", isdigit_spellings("3") + isdigit_spellings("0.1"), ids=ascii)
def test_a_gpu_id_in_digits_other_than_ascii_sorts_by_its_text(minor):
    assert gpu_minor_key(minor) == (1, (), minor)


def test_window_query_reducers():
    assert window_query(dcgm.catalog().spec_by_header["SM_ACT%"], ["U1", "U2"], 100) == \
        'avg_over_time((DCGM_FI_PROF_SM_ACTIVE{UUID=~"^(U1|U2)$"})[100s:])'
    assert window_query(dcgm.catalog().spec_by_header["PWRmax_W"], ["U1"], 100) == \
        'max_over_time((DCGM_FI_DEV_POWER_USAGE{UUID=~"^(U1)$"})[100s:])'
    assert window_query(dcgm.catalog().spec_by_header["ENERGY_kWh"], ["U1"], 100) == \
        ('(max_over_time((DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION{UUID=~"^(U1)$"})[100s:]) - '
         'min_over_time((DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION{UUID=~"^(U1)$"})[100s:]))')


@pytest.mark.parametrize("key,metric,label", [
    ("tempmax", "DCGM_FI_DEV_GPU_TEMP", "UUID"),
    ("tempmax_nvml", "nvidia_gpu_temperature_celsius", "uuid"),
])
def test_peak_temperature_query_and_pool(key, metric, label):
    spec = spec_named(key)
    assert spec is not None
    assert window_query(spec, ["U1"], 100) == (
        'max_over_time((%s{%s=~"^(U1)$"})[100s:])' % (metric, label))
    assert pool_uuids({"a": {"TEMPmax_C": 61}, "b": {"TEMPmax_C": 74}},
                      [spec], ["a", "b"]) == {"TEMPmax_C": 74}


def test_peak_temperature_follows_mean_source_preference():
    from sgpu.scope import source
    for family in ("dcgm", "nvml"):
        dcgm.set_preference(source.parse_preference(family))
        specs = dcgm.catalog().spec_by_header
        assert "TEMPmax_C" in specs
        assert specs["TEMPmax_C"].family == specs["TEMP_C"].family == family


def test_instant_drops_the_reducer_for_an_unfinished_job():
    assert window_query(dcgm.catalog().spec_by_header["SM_ACT%"], ["U1", "U2"], 100, instant=True) == \
        'DCGM_FI_PROF_SM_ACTIVE{UUID=~"^(U1|U2)$"}'
    assert window_query(dcgm.catalog().spec_by_header["PWRmax_W"], ["U1"], 100, instant=True) == \
        'DCGM_FI_DEV_POWER_USAGE{UUID=~"^(U1)$"}'


def test_instant_does_not_apply_to_a_counter_difference():
    windowed = window_query(dcgm.catalog().spec_by_header["ENERGY_kWh"], ["U1"], 100)
    assert window_query(dcgm.catalog().spec_by_header["ENERGY_kWh"], ["U1"], 100, instant=True) == windowed


def _queries_for(record, **kw):
    asked = []

    class Recorder(FakeClient):
        def query(self, query, at, timeout=None):
            asked.append(query)
            return super().query(query, at, timeout)

    client = Recorder(gpus=[("UUID-A", "node01", "0")], values={})
    dcgm_for_job(record, dcgm.catalog().default_specs, client, None, **kw)
    return [q for q in asked if q != dcgm._jobid_query(record)]


def test_a_finished_job_is_folded_over_its_runtime(gpu_record):
    assert all("_over_time" in q for q in _queries_for(gpu_record))


def test_an_unfinished_job_takes_the_newest_scrape(gpu_record):
    running = dataclasses.replace(gpu_record, state="RUNNING", stats={})
    queries = _queries_for(running)
    assert queries and not any("_over_time" in q for q in queries)


def test_avg_folds_an_unfinished_job_after_all(gpu_record):
    running = dataclasses.replace(gpu_record, state="RUNNING", stats={})
    assert all("_over_time" in q for q in _queries_for(running, average=True))


@pytest.mark.parametrize("state", ["RUNNING", "PENDING", "SUSPENDED", "REQUEUED",
                                   "CANCELLED by 64336", "COMPLETED", "TIMEOUT"])
def test_unfinished_is_decided_by_the_state_not_the_selection(gpu_record, state):
    record = dataclasses.replace(gpu_record, state=state)
    folded = all("_over_time" in q for q in _queries_for(record))
    assert folded is not record.unfinished


def test_grouped_query_stays_demultiplexable_when_instant():
    q = grouped_window_query("avg", "UUID", ["A", "B"], ["U1"], 100, instant=True)
    assert "_over_time" not in q
    assert NAME_LABEL in q


def _client():
    return FakeClient(
        gpus=[("UUID-A", "node01", "0"), ("UUID-B", "node01", "1")],
        values={"DCGM_FI_PROF_SM_ACTIVE": {"UUID-A": 0.80, "UUID-B": 0.40},
                "DCGM_FI_DEV_POWER_USAGE": {"UUID-A": 300.0, "UUID-B": 500.0}})


class _JoinRangeClient:
    sampling_period = 60

    def __init__(self, samples):
        self.samples = samples
        self.ranges = []
        self.instants = []

    def query_range(self, query, start, end, step, timeout=None):
        self.ranges.append((query, start, end))
        by_card = {}
        for uuid, node, minor, stamp, value in self.samples:
            if start <= stamp <= end:
                by_card.setdefault((uuid, node, minor), []).append([stamp, str(value)])
        return [{"metric": {"uuid": u, "host": n, "minor_number": m}, "values": v}
                for (u, n, m), v in by_card.items()]

    def query(self, query, at, timeout=None):
        self.instants.append(query)
        return []


def _rec(jobid, start, duration, raw=None):
    return dataclasses.replace(
        _RECORD, jobid=jobid, jobid_raw=raw or jobid,
        start=start, end=start + duration, duration=duration)


_RECORD = JobRecord(jobid="1", state="COMPLETED", name="t", runtime="00:10:00",
                    nodes="1", gpus=1, stats={}, start=0, end=600, duration=600,
                    jobid_raw="1", cluster="odyssey", user="alice")


def test_batched_discovery_asks_once_per_bucket_not_once_per_job():
    records = {str(i): _rec(str(i), 1000 + i * 60, 300) for i in range(50)}
    client = _JoinRangeClient([("U%d" % i, "node01", str(i), 1000 + i * 60 + 10, i)
                               for i in range(50)])
    found = dcgm.discover_gpus_batch(records, list(records), client, None)
    assert len(client.ranges) == 1
    assert not client.instants
    assert found["7"] == [{"uuid": "U7", "node": "node01", "minor": "7", "model": ""}]


def test_batched_discovery_skips_a_long_gap_between_jobs():
    records = {"1": _rec("1", 0, 60), "2": _rec("2", 3 * 3600 - 60, 60)}
    client = _JoinRangeClient([("U1", "node01", "0", 30, 1),
                               ("U2", "node01", "1", 3 * 3600 - 30, 2)])
    found = dcgm.discover_gpus_batch(records, ["1", "2"], client, None)
    assert [(start, end) for _q, start, end in client.ranges] == [
        (0, 60), (3 * 3600 - 60, 3 * 3600)]
    assert set(found) == {"1", "2"}


def test_batched_discovery_splits_one_long_job_into_hourly_buckets():
    records = {"1": _rec("1", 0, 3 * 3600)}
    client = _JoinRangeClient([])
    dcgm.discover_gpus_batch(records, ["1"], client, None)
    assert [(start, end) for _q, start, end in client.ranges] == [
        (0, 3600), (3600, 7200), (7200, 10800)]
    assert all(end - start <= dcgm.DISCOVERY_BUCKET_SECONDS
               for _q, start, end in client.ranges)


def test_batched_discovery_merges_nearby_jobs_into_one_bucket():
    records = {"1": _rec("1", 0, 60), "2": _rec("2", 120, 60)}
    client = _JoinRangeClient([("U1", "node01", "0", 30, 1),
                               ("U2", "node01", "1", 150, 2)])
    found = dcgm.discover_gpus_batch(records, ["1", "2"], client, None)
    assert [(start, end) for _q, start, end in client.ranges] == [(0, 180)]
    assert set(found) == {"1", "2"}


def test_batch_discovery_pays_for_many_overlapping_jobs():
    records = {str(i): _rec(str(i), 1000 + i * 60, 300) for i in range(50)}
    assert dcgm.batch_discovery_pays(records, list(records))


def test_batch_discovery_does_not_pay_for_one_two_day_job():
    records = {"1": _rec("1", 0, 2 * 24 * 3600)}
    assert not dcgm.batch_discovery_pays(records, ["1"])


def test_batch_discovery_does_not_pay_for_distant_short_jobs():
    records = {"1": _rec("1", 0, 60), "2": _rec("2", 20 * 24 * 3600, 60)}
    assert not dcgm.batch_discovery_pays(records, ["1", "2"])


def test_batch_discovery_does_not_pay_without_gpu_jobs():
    records = {"1": dataclasses.replace(_rec("1", 0, 300), gpus=0)}
    assert not dcgm.batch_discovery_pays(records, ["1"])


def test_batch_discovery_cost_leaves_out_an_unreadable_raw_id():
    records = {"1": _rec("1", 0, 300), "2": _rec("2", 0, 300, raw="2.batch")}
    assert not dcgm.batch_discovery_pays(records, ["1", "2"])


def test_a_card_goes_only_to_the_job_that_held_it_at_that_moment():
    records = {"1": _rec("1", 0, 300), "2": _rec("2", 600, 300)}
    client = _JoinRangeClient([("U1", "node01", "0", 100, 1),
                               ("U1", "node01", "0", 700, 2)])
    found = dcgm.discover_gpus_batch(records, ["1", "2"], client, None)
    assert [g["uuid"] for g in found["1"]] == ["U1"]
    assert [g["uuid"] for g in found["2"]] == ["U1"]


def test_a_job_id_rendered_as_a_float_still_matches():
    records = {"38185846": _rec("38185846", 1000, 300)}
    client = _JoinRangeClient([("U1", "node01", "0", 1100, 3.8185846e07)])
    found = dcgm.discover_gpus_batch(records, ["38185846"], client, None)
    assert [g["uuid"] for g in found["38185846"]] == ["U1"]


@pytest.mark.parametrize("value", ["+Inf", "NaN", "123.5", "-123", "1e30", "junk", "12_3"])
def test_a_malformed_join_sample_claims_no_job_and_the_batch_goes_on(value, capsys):
    records = {"123": _rec("123", 1000, 300)}
    client = _JoinRangeClient([("U1", "node01", "0", 1100, 123),
                               ("U2", "node01", "1", 1100, value),
                               ("U2", "node01", "1", 1160, value),
                               ("U3", "node02", "0", 1100, value)])
    found = dcgm.discover_gpus_batch(records, ["123"], client, None)
    assert [g["uuid"] for g in found["123"]] == ["U1"]
    err = capsys.readouterr().err
    assert err.count("named no valid Slurm job id") == 1
    assert "2 GPU card(s) named no valid Slurm job id in nvidia_gpu_jobId, such as U2" in err


def test_an_idle_card_s_zero_sample_is_no_claim_and_no_note(capsys):
    records = {"1": _rec("1", 1000, 300)}
    client = _JoinRangeClient([("U1", "node01", "0", 1100, 1), ("U2", "node01", "1", 1100, 0)])
    found = dcgm.discover_gpus_batch(records, ["1"], client, None)
    assert [g["uuid"] for g in found["1"]] == ["U1"]
    assert capsys.readouterr().err == ""


def test_a_job_the_batch_cannot_answer_for_is_simply_absent():
    records = {"1": _rec("1", 0, 300), "2": _rec("2", 600, 300)}
    client = _JoinRangeClient([("U1", "node01", "0", 100, 1)])
    found = dcgm.discover_gpus_batch(records, ["1", "2"], client, None)
    assert "1" in found and "2" not in found


def test_compute_dcgm_falls_back_per_job_for_what_the_batch_missed(monkeypatch):
    records = {"1": _rec("1", 0, 300), "2": _rec("2", 600, 300)}
    monkeypatch.setattr(dcgm, "discover_gpus_batch",
                        lambda r, ids, c, t: {"1": [{"uuid": "U1", "node": "node01",
                                                     "minor": "0", "model": ""}]})
    asked = []

    def fake_discover(record, client, timeout):
        asked.append(record.jobid)
        return [{"uuid": "U2", "node": "node01", "minor": "1", "model": ""}]

    monkeypatch.setattr(dcgm, "discover_gpus", fake_discover)
    monkeypatch.setattr(dcgm, "collect_window", lambda *a, **k: None)
    dcgm.compute_dcgm(records, ["1", "2"], [], _client(), None, workers=1)
    assert asked == ["2"]


def test_compute_dcgm_discovers_one_long_job_by_itself(monkeypatch):
    records = {"1": _rec("1", 1000, 2 * 3600)}
    asked = []

    def no_batch(*args):
        raise AssertionError("one job needs no hourly scan")

    def fake_discover(record, client, timeout):
        asked.append(record.jobid)
        return [{"uuid": "U1", "node": "node01", "minor": "0", "model": ""}]

    monkeypatch.setattr(dcgm, "discover_gpus_batch", no_batch)
    monkeypatch.setattr(dcgm, "discover_gpus", fake_discover)
    monkeypatch.setattr(dcgm, "collect_window", lambda *a, **k: None)
    found = dcgm.compute_dcgm(records, ["1"], [], _client(), None, workers=1)
    assert asked == ["1"]
    assert set(found["1"].per_gpu) == {("node01", "0")}


def test_batched_discovery_is_empty_without_gpu_jobs():
    records = {"1": dataclasses.replace(_rec("1", 0, 300), gpus=0)}
    client = _JoinRangeClient([])
    assert dcgm.discover_gpus_batch(records, ["1"], client, None) == {}
    assert not client.ranges


@pytest.mark.parametrize("site, selector", [
    ("", "nvidia_gpu_jobId{slurm_cluster='odyssey'}"),
    ('cluster_label = "cluster"\n', "nvidia_gpu_jobId{cluster='odyssey'}"),
    ('cluster_label = ""\n', "nvidia_gpu_jobId{}"),
], ids=["default", "renamed", "single-cluster"])
def test_every_join_selector_takes_the_cluster_label_the_site_names(tmp_path, site, selector):
    path = tmp_path / "scope.toml"
    path.write_text("[site]\n" + site)
    dcgm.config.set_config(dcgm.config.load_config(str(path)))
    record = _rec("7", 1000, 600)
    client = _JoinRangeClient([])
    dcgm.discover_gpus_batch({"7": record}, ["7"], client, None)
    dcgm.discover_gpus(record, client, None)
    dcgm._held_at(record, record.start, client, None)
    asked = [query for query, _start, _end in client.ranges] + client.instants
    assert asked == [selector, "max_over_time(timestamp(%s == 7)[600s:])" % selector,
                     "%s == 7" % selector], asked


def _every_join_query(record, client):
    dcgm.discover_gpus_batch({record.jobid: record}, [record.jobid], client, None)
    dcgm.discover_gpus(record, client, None)
    dcgm._held_at(record, record.start, client, None)
    return [query for query, _start, _end in client.ranges] + client.instants


def test_a_quote_or_backslash_in_the_cluster_name_is_escaped_in_every_selector():
    cluster = "o'dy\\ss\"ey"
    record = dataclasses.replace(_rec("7", 1000, 600), cluster=cluster)
    asked = _every_join_query(record, _JoinRangeClient([]))
    literal = "'o\\'dy\\\\ss\"ey'"
    selector = "nvidia_gpu_jobId{slurm_cluster=%s}" % literal
    assert asked == [selector, "max_over_time(timestamp(%s == 7)[600s:])" % selector,
                     "%s == 7" % selector], asked
    assert re.fullmatch(r"'(?:[^'\\]|\\['\\])*'", literal)
    assert re.sub(r"\\(.)", r"\1", literal[1:-1]) == cluster


@pytest.mark.parametrize("cluster", ["ody\nssey", "ody\x00ssey", "ody\x7fssey", "ody\x85ssey"])
def test_a_cluster_name_with_a_control_character_is_refused(cluster):
    record = dataclasses.replace(_rec("7", 1000, 600), cluster=cluster, nodelist="node01")
    client = _JoinRangeClient([])
    for ask in (lambda: dcgm.discover_gpus_batch({"7": record}, ["7"], client, None),
                lambda: dcgm.discover_gpus(record, client, None),
                lambda: dcgm._held_at(record, record.start, client, None),
                lambda: dcgm.cluster_mismatch(record, client, None)):
        with pytest.raises(ScopeError, match="control character.*cluster_label"):
            ask()
    assert not client.ranges and not client.instants


def test_a_single_cluster_site_puts_no_cluster_name_in_a_selector(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text('[site]\ncluster_label = ""\n')
    dcgm.config.set_config(dcgm.config.load_config(str(path)))
    record = dataclasses.replace(_rec("7", 1000, 600), cluster="ody\nssey")
    assert _every_join_query(record, _JoinRangeClient([])) == [
        "nvidia_gpu_jobId{}", "max_over_time(timestamp(nvidia_gpu_jobId{} == 7)[600s:])",
        "nvidia_gpu_jobId{} == 7"]


class _HiddenJoinClient(_JoinRangeClient):
    """A join whose series carry no cluster label: only a query without the matcher finds them."""

    def __init__(self, samples, hidden):
        super().__init__(samples)
        self.hidden = hidden

    def query(self, query, at, timeout=None):
        self.instants.append(query)
        if "nvidia_gpu_jobId{}" not in query:
            return []
        raw = query.split(" == ")[1].split(")")[0]
        return [{"metric": {"uuid": uuid, "host": "node01", "minor_number": "0"},
                 "value": [at, str(at)]} for uuid, held in self.hidden if held == raw]


def _on_node(jobid, start, **kw):
    return dataclasses.replace(_rec(jobid, start, 300), nodelist="node01", **kw)


def _unfiltered(client):
    return [query for query in client.instants if "nvidia_gpu_jobId{}" in query]


@pytest.mark.parametrize("workers", [1, 2])
def test_a_report_names_the_cluster_label_when_it_hid_a_finished_jobs_cards(capsys, workers):
    records = {"1": _on_node("1", 0), "2": _on_node("2", 600)}
    client = _HiddenJoinClient([], hidden=[("U1", "1"), ("U2", "2")])
    found = dcgm.compute_dcgm(records, ["1", "2"], [], client, None, workers=workers)
    assert not any(data.per_gpu for data in found.values())
    assert _unfiltered(client) == ["max_over_time(timestamp(nvidia_gpu_jobId{} == 1)[300s:])"]
    err = capsys.readouterr().err
    assert err.count("note:") == 1
    assert "no GPU card was found for 2 finished job(s)" in err
    assert ("For job 1, the GPU join names it on 1 card(s) of its nodes, none with "
            "slurm_cluster='odyssey'") in err
    assert "[site] cluster_label" in err


def test_the_cluster_check_asks_only_about_finished_jobs_that_found_no_card(capsys):
    records = {"1": _on_node("1", 0), "2": _on_node("2", 600),
               "3": _on_node("3", 1200, state="RUNNING")}
    client = _HiddenJoinClient([("U1", "node01", "0", 100, 1)], hidden=[])
    found = dcgm.compute_dcgm(records, ["1", "2", "3"], [], client, None, workers=1)
    assert found["1"].per_gpu and not found["2"].per_gpu and not found["3"].per_gpu
    assert _unfiltered(client) == ["max_over_time(timestamp(nvidia_gpu_jobId{} == 2)[300s:])"]
    assert "note:" not in capsys.readouterr().err


def test_a_narrowed_report_asks_nothing_about_the_cluster_label(capsys):
    records = {"1": _on_node("1", 0)}
    client = _HiddenJoinClient([], hidden=[("U1", "1")])
    dcgm.compute_dcgm(records, ["1"], [], client, None, workers=1, nodename="node02")
    assert _unfiltered(client) == []
    assert "note:" not in capsys.readouterr().err


def test_discover_gpus_sorted(gpu_record):
    gpus = discover_gpus(gpu_record, _client(), None)
    assert [g["minor"] for g in gpus] == ["0", "1"]
    assert gpus[0] == {"uuid": "UUID-A", "node": "node01", "minor": "0", "model": ""}


def test_dcgm_for_job_scales_and_aggregates(gpu_record):
    overall, per_gpu, _nodes = dcgm_for_job(gpu_record, dcgm.catalog().default_specs, _client(), None)[:3]
    assert overall["SM_ACT%"] == 60.0
    assert overall["POWER_W"] == 400.0
    assert per_gpu[("node01", "0")]["SM_ACT%"] == 80.0
    assert per_gpu[("node01", "1")]["POWER_W"] == 500.0


def test_utilization_comes_from_the_jobstats_summary_not_a_recomputation(gpu_record):
    overall, per_gpu, _nodes = dcgm_for_job(gpu_record, dcgm.catalog().default_specs, _client(), None)[:3]
    assert per_gpu[("node01", "0")]["GPU%"] == 90.0
    assert per_gpu[("node01", "1")]["GPU%"] == 50.0
    assert overall["GPU%"] == 70.0
    assert overall["GPU%"] == jobstats_metrics(gpu_record.stats, gpu_record.gpus).value("GPU%")


def test_running_job_keeps_the_prometheus_utilization(gpu_record):
    running = dataclasses.replace(gpu_record, state="RUNNING", stats={})
    overall, per_gpu, _nodes = dcgm_for_job(running, dcgm.catalog().default_specs, _client(), None)[:3]
    assert "GPU%" not in overall
    assert "GPU%" not in per_gpu[("node01", "0")]


def test_dcgm_for_job_cpu_only(cpu_record):
    assert dcgm_for_job(cpu_record, dcgm.catalog().default_specs, _client(), None) == JobGpuData()


def test_compute_dcgm_serial(gpu_record):
    results = compute_dcgm({"100": gpu_record}, ["100"], dcgm.catalog().default_specs,
                           _client(), None, workers=1)
    assert set(results) == {"100"}
    assert results["100"][0]["SM_ACT%"] == 60.0


def test_compute_dcgm_threaded(gpu_record, cpu_record):
    records = {"100": gpu_record, "101": gpu_record, "200": cpu_record}
    results = compute_dcgm(records, ["100", "101", "200"], dcgm.catalog().default_specs,
                           _client(), None, workers=4)
    assert set(results) == {"100", "101"}
    assert results["101"][0]["POWER_W"] == 400.0


class _RaisingClient:
    sampling_period = 60

    def query(self, *a, **k):
        raise RuntimeError("prometheus down")


class _DiscoveryOnlyClient:
    sampling_period = 60

    def query(self, query, at, timeout=None):
        if "nvidia_gpu_jobId" in query:
            return [{"metric": {"uuid": "U0", "host": "node01:9400", "minor_number": "0"}}]
        raise RuntimeError("metric down")


def test_dcgm_for_job_prometheus_down(gpu_record):
    assert dcgm_for_job(gpu_record, dcgm.catalog().default_specs, _RaisingClient(), None) == JobGpuData()


def test_discover_gpus_prometheus_down(gpu_record):
    assert discover_gpus(gpu_record, _RaisingClient(), None) == []


def test_strict_discovery_says_a_failed_query_found_no_card(gpu_record):
    with pytest.raises(dcgm.DiscoveryFailed, match="^prometheus down$"):
        discover_gpus(gpu_record, _RaisingClient(), None, strict=True)


class _AnswersNothing:
    sampling_period = 60

    def query(self, query, at, timeout=None):
        return []


def test_strict_discovery_of_no_card_after_answered_queries_is_none(gpu_record):
    assert discover_gpus(gpu_record, _AnswersNothing(), None, strict=True) == []


class _Answered:
    def __init__(self, data):
        self.data = data

    def json(self):
        return {"status": "success", "data": self.data}


def _served(monkeypatch, data):
    """The real client, every query answered with ``data``."""
    from sgpu.scope.prometheus import PrometheusClient

    client = PrometheusClient("http://prometheus.invalid", 60, 5)
    monkeypatch.setattr(client, "_get", lambda path, params, timeout: _Answered(data))
    return client


@pytest.mark.parametrize("result", [{}, "up", [{"value": [1, "2"]}]],
                         ids=["object", "string", "series-without-labels"])
def test_a_malformed_join_answer_leaves_the_cards_unknown_not_none(monkeypatch, gpu_record,
                                                                   result):
    client = _served(monkeypatch, {"resultType": "vector", "result": result})
    with pytest.raises(dcgm.DiscoveryFailed, match="^malformed answer: "):
        discover_gpus(gpu_record, client, None, strict=True)
    assert client.failures == 1
    assert discover_gpus(gpu_record, client, None) == []
    assert client.failures == 2


class _Hung:
    sampling_period = 60

    def __init__(self):
        self.asked = []

    def query(self, query, at, timeout=None):
        self.asked.append(query)
        raise TimeoutError("timed out")


def test_a_hung_prometheus_costs_one_timeout_per_job_figure(gpu_record):
    client = _Hung()
    dcgm_for_job(gpu_record, dcgm.catalog().default_specs, client, None,
                 gpus_found=[{"uuid": "U0", "node": "node01", "minor": "0",
                              "model": "NVIDIA H200"}])
    assert len(client.asked) == 1, "the job asked Prometheus again after a query was lost"


def test_an_empty_join_answer_is_still_no_card_and_no_failure(monkeypatch, gpu_record):
    client = _served(monkeypatch, {"resultType": "vector", "result": []})
    assert discover_gpus(gpu_record, client, None, strict=True) == []
    assert client.failures == 0


class _OneQueryDown:
    """The job-label query answers ``labelled``; every query that holds ``down`` raises."""

    sampling_period = 60

    def __init__(self, down, labelled=()):
        self.down, self.labelled = down, list(labelled)

    def query(self, query, at, timeout=None):
        if self.down in query:
            raise RuntimeError("%s is down" % self.down)
        return self.labelled if "slurm_job" in query else []


def test_strict_discovery_takes_the_labelled_cards_when_the_join_fails(monkeypatch, gpu_record):
    monkeypatch.setattr(dcgm.config, "gpu_job_label", lambda: "slurm_job")
    client = _OneQueryDown("nvidia_gpu_jobId", [{"metric": {"UUID": "GPU-a", "gpu": "0"}}])
    found = discover_gpus(gpu_record, client, None, strict=True)
    assert [g["uuid"] for g in found] == ["GPU-a"]


def test_strict_discovery_fails_when_the_label_query_fails_after_an_empty_join(monkeypatch,
                                                                             gpu_record):
    monkeypatch.setattr(dcgm.config, "gpu_job_label", lambda: "slurm_job")
    with pytest.raises(dcgm.DiscoveryFailed, match="slurm_job is down"):
        discover_gpus(gpu_record, _OneQueryDown("slurm_job"), None, strict=True)
    assert discover_gpus(gpu_record, _OneQueryDown("slurm_job"), None) == []


def test_dcgm_for_job_no_uuids(gpu_record):
    client = FakeClient(gpus=[], values={})
    assert dcgm_for_job(gpu_record, dcgm.catalog().default_specs, client, None) == JobGpuData()


def test_dcgm_for_job_metric_error_keeps_gpu(gpu_record):
    overall, per_gpu, _nodes = dcgm_for_job(gpu_record, dcgm.catalog().default_specs,
                                            _DiscoveryOnlyClient(), None)[:3]
    assert set(overall) == {"GPU%", "GMEM_GB", "GMEM_TOTAL_GB", "GMEM%"}
    assert set(per_gpu) == {("node01", "0")}
    assert set(per_gpu[("node01", "0")]) == {"GPU%", "GMEM_GB", "GMEM_TOTAL_GB", "GMEM%",
                                             MODEL_KEY}


@pytest.mark.parametrize("reading", ["NaN", "+Inf", "-Inf"])
@pytest.mark.parametrize("grouping", [True, False], ids=["grouped", "per-metric"])
def test_a_reading_that_is_not_finite_is_unknown_not_a_measurement(gpu_record, reading,
                                                                    grouping):
    client = FakeClient(
        gpus=[("UUID-A", "node01", "0"), ("UUID-B", "node01", "1")],
        values={"DCGM_FI_PROF_SM_ACTIVE": {"UUID-A": reading, "UUID-B": 0.40},
                "DCGM_FI_DEV_POWER_USAGE": {"UUID-A": reading, "UUID-B": reading}},
        support_grouping=grouping)
    overall, per_gpu, nodes = dcgm_for_job(gpu_record, dcgm.catalog().default_specs, client,
                                           None)[:3]
    assert "SM_ACT%" not in per_gpu[("node01", "0")]
    assert overall["SM_ACT%"] == nodes["node01"]["SM_ACT%"] == 40.0
    assert "POWER_W" not in overall and "POWER_W" not in nodes["node01"]


@pytest.mark.parametrize("reading", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
def test_a_stored_gpu_figure_that_is_not_finite_is_left_out(gpu_record, reading):
    node = dict(gpu_record.stats["nodes"]["node01"], gpu_utilization={"0": reading, "1": 50})
    record = dataclasses.replace(gpu_record, stats=dict(gpu_record.stats,
                                                        nodes={"node01": node}))
    assert dcgm.stored_per_gpu(record, "gpu_utilization") == {("node01", "1"): 50.0}
    overall, per_gpu, _nodes = dcgm_for_job(record, dcgm.catalog().default_specs, _client(),
                                            None)[:3]
    assert "GPU%" not in per_gpu[("node01", "0")]
    assert overall["GPU%"] == per_gpu[("node01", "1")]["GPU%"] == 50.0


class _SummaryDown:
    """Finds the job's card, and refuses every query of its figures."""

    sampling_period = 60

    def query(self, query, at, timeout=None):
        if query.startswith("max_over_time(timestamp("):
            return [{"metric": {"uuid": "U0", "host": "node01:9400", "minor_number": "0"}}]
        raise RuntimeError("query timed out")


def test_a_summary_query_that_failed_is_named_and_warned_about(gpu_record, capsys):
    running = dataclasses.replace(gpu_record, state="RUNNING", stats={})
    found = compute_dcgm({"100": running}, ["100"], [spec_named("smact"), spec_named("power")],
                         _SummaryDown(), None, 1)
    assert found["100"].failed == {
        "SM_ACT%": "the SM_ACT% summary query failed: RuntimeError: query timed out",
        "POWER_W": "the POWER_W summary query failed: RuntimeError: query timed out"}
    err = capsys.readouterr().err
    assert ("warn: job 100: the SM_ACT% summary query failed: RuntimeError: query timed out; "
            "its readings are unknown, not absent") in err


def test_dcgm_for_job_metric_error_on_a_running_job_yields_nothing(gpu_record):
    running = dataclasses.replace(gpu_record, state="RUNNING", stats={})
    overall, per_gpu, _nodes = dcgm_for_job(running, dcgm.catalog().default_specs,
                                            _DiscoveryOnlyClient(), None)[:3]
    assert overall == {}
    assert per_gpu == {("node01", "0"): {MODEL_KEY: ""}}


@pytest.mark.parametrize("name,header", [
    ("gpu", "GPU%"), ("GPU", "GPU%"), ("GPU%", "GPU%"), ("duty", "GPU%"),
    ("sm_act", "SM_ACT%"), ("smact", "SM_ACT%"),
    ("power", "POWER_W"), ("power_w", "POWER_W"),
    ("energy", "ENERGY_kWh"), ("temp", "TEMP_C"),
])
def test_a_metric_answers_to_its_key_and_its_header(name, header):
    from sgpu.scope.dcgm import spec_named
    assert spec_named(name).header == header


def test_an_unknown_name_resolves_to_nothing():
    from sgpu.scope.dcgm import spec_named
    assert spec_named("gpuu") is None and spec_named("") is None


def test_every_offered_name_actually_resolves():
    from sgpu.scope.dcgm import spec_named
    assert all(spec_named(n) is not None for n in dcgm.catalog().names)
    assert len(dcgm.catalog().names) == len(dcgm.catalog().all_specs)


def test_specs_named_sorts_by_catalog_position():
    from sgpu.scope.dcgm import specs_named
    assert [s.header for s in specs_named(["power", "gpu", "dram"])] == \
        ["GPU%", "DRAM%", "POWER_W"]


def test_specs_named_drops_duplicate_spellings_of_one_metric():
    from sgpu.scope.dcgm import specs_named
    assert [s.header for s in specs_named(["gpu", "GPU%", "duty"])] == ["GPU%"]


def test_specs_named_skips_unknown_names():
    from sgpu.scope.dcgm import specs_named
    assert [s.header for s in specs_named(["gpu", "nonsense"])] == ["GPU%"]


def test_the_live_view_drops_counter_deltas():
    from sgpu.scope.dcgm import specs_named
    assert [s.header for s in specs_named(["gpu", "energy"])] == ["GPU%", "ENERGY_kWh"]
    assert [s.header for s in specs_named(["gpu", "energy"], running=True)] == ["GPU%"]


def test_the_built_in_lists_are_reproducible_by_name():
    from sgpu.scope.dcgm import specs_named
    assert [s.header for s in specs_named(["gpu", "sm_act", "tensor", "dram", "power"])] \
        == [s.header for s in dcgm.catalog().key_specs]


def test_grouped_query_names_every_metric_and_preserves_the_name_label():
    q = grouped_window_query("avg", "UUID",
                             ["DCGM_FI_PROF_SM_ACTIVE", "DCGM_FI_PROF_DRAM_ACTIVE"],
                             ["U1", "U2"], 100)
    assert q == (
        'avg_over_time((label_replace({__name__=~"^(DCGM_FI_PROF_DRAM_ACTIVE|'
        'DCGM_FI_PROF_SM_ACTIVE)$",UUID=~"^(U1|U2)$"},'
        '"jsname","$1","__name__","(.*)"))[100s:])')


def test_the_delta_reducer_label_replaces_inside_both_halves():
    q = grouped_window_query("delta", "UUID", ["A", "B"], ["U1"], 100)
    assert q.count("label_replace") == 2
    assert q.startswith("(max_over_time(") and " - min_over_time(" in q


def test_group_key_splits_on_reducer_and_on_uuid_label():
    assert group_key(dcgm.catalog().spec_by_header["SM_ACT%"]) == ("avg", "UUID")
    assert group_key(spec_named("duty")) == ("avg", "uuid")
    assert group_key(spec_named("duty_dcgm")) == ("avg", "UUID")
    assert group_key(dcgm.catalog().spec_by_header["PWRmax_W"]) == ("max", "UUID")
    assert group_key(dcgm.catalog().spec_by_header["ENERGY_kWh"]) == ("delta", "UUID")


def test_grouping_cuts_the_query_count(gpu_record):
    client = _client()
    dcgm_for_job(gpu_record, dcgm.catalog().default_specs, client, None)
    assert client.grouped == 2
    assert len(client.queries) < 1 + len(dcgm.catalog().default_specs)


def test_grouped_and_per_spec_produce_identical_values(gpu_record):
    grouped = dcgm_for_job(gpu_record, dcgm.catalog().default_specs, _client(), None)
    per_spec = dcgm_for_job(gpu_record, dcgm.catalog().default_specs,
                            FakeClient(gpus=[("UUID-A", "node01", "0"),
                                             ("UUID-B", "node01", "1")],
                                       values=_client().values,
                                       support_grouping=False), None)
    assert grouped == per_spec


def test_a_server_without_label_replace_falls_back_per_metric(gpu_record):
    client = FakeClient(gpus=[("UUID-A", "node01", "0"), ("UUID-B", "node01", "1")],
                        values={"DCGM_FI_PROF_SM_ACTIVE": {"UUID-A": 0.80, "UUID-B": 0.40}},
                        support_grouping=False)
    overall, per_gpu, _nodes = dcgm_for_job(gpu_record, dcgm.catalog().default_specs, client, None)[:3]
    assert overall["SM_ACT%"] == 60.0
    assert per_gpu[("node01", "0")]["SM_ACT%"] == 80.0


def test_one_series_backing_two_specs_is_not_lost(gpu_record):
    client = _client()
    overall, _pg, _nodes = dcgm_for_job(gpu_record, dcgm.catalog().all_specs, client, None)[:3]
    assert overall["POWER_W"] == 400.0
    assert overall["PWRmax_W"] == 500.0


def _two_mapping_client(join_rows, labelled_rows, label="hpc_job"):
    class Client:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            if label in query:
                return [{"metric": {"UUID": u, "gpu": str(g), "host": h,
                                    "modelName": "NVIDIA H200"}, "value": [at, "1"]}
                        for h, u, g in labelled_rows]
            return [{"metric": {"host": h, "uuid": u, "minor_number": str(m),
                                "name": "NVIDIA H200"}, "value": [at, "1"]}
                    for h, u, m in join_rows]

    return Client()


@pytest.fixture
def hpc_job(monkeypatch):
    monkeypatch.setattr("sgpu.scope.config.gpu_job_label", lambda: "hpc_job")
    monkeypatch.setattr("sgpu.scope.config.gpu_job_label_series",
                        lambda: "DCGM_FI_PROF_SM_ACTIVE")


def test_the_label_mapping_is_not_queried_when_unconfigured(gpu_record):
    asked = []

    class Client:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            asked.append(query)
            return []

    discover_gpus(gpu_record, Client(), None)
    assert len(asked) == 1 and "hpc_job" not in asked[0]


@pytest.mark.usefixtures("hpc_job")
def test_a_finished_job_the_join_missed_falls_back_to_the_label(gpu_record):
    gpus = discover_gpus(gpu_record, _two_mapping_client([], [("n1", "GPU-a", 2)]), None)
    assert [g["uuid"] for g in gpus] == ["GPU-a"]
    assert gpus[0]["minor"] == "2" and gpus[0]["node"] == "n1"


@pytest.mark.usefixtures("hpc_job")
def test_the_join_s_answer_is_not_second_guessed(gpu_record):
    gpus = discover_gpus(gpu_record,
                         _two_mapping_client([("n1", "GPU-join", 0)],
                                             [("n1", "GPU-label", 0)]), None)
    assert [g["uuid"] for g in gpus] == ["GPU-join"]


@pytest.mark.usefixtures("hpc_job")
def test_the_fallback_query_is_windowed_and_anchored_at_the_job_s_end(gpu_record):
    seen = {}

    class Client:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            seen.setdefault("query", query if "hpc_job" in query else None)
            if "hpc_job" in query:
                seen["at"] = at
                seen["query"] = query
            return []

    discover_gpus(gpu_record, Client(), None)
    assert seen["at"] == gpu_record.end
    assert "max_over_time" in seen["query"]
    assert "[%ds:]" % gpu_record.duration in seen["query"]
    assert 'hpc_job="%s"' % gpu_record.jobid_raw in seen["query"]


def _spec(header, agg="mean"):
    return next(s for s in dcgm.catalog().all_specs if s.header == header and s.agg == agg)


def test_pool_uuids_uses_each_spec_s_own_agg():
    smact, power = _spec("SM_ACT%"), _spec("POWER_W")
    energy = _spec("ENERGY_kWh", agg="sum")
    pwrmax = _spec("PWRmax_W", agg="max")
    per_uuid = {"a": {"SM_ACT%": 10.0, "POWER_W": 100.0, "ENERGY_kWh": 1.0, "PWRmax_W": 300.0},
                "b": {"SM_ACT%": 30.0, "POWER_W": 200.0, "ENERGY_kWh": 2.0, "PWRmax_W": 400.0}}
    got = pool_uuids(per_uuid, [smact, power, energy, pwrmax], ["a", "b"])
    assert got["SM_ACT%"] == 20.0
    assert got["POWER_W"] == 150.0
    assert got["ENERGY_kWh"] == 3.0
    assert got["PWRmax_W"] == 400.0


def test_pool_uuids_counts_mig_siblings_separately():
    smact = _spec("SM_ACT%")
    per_uuid = {"MIG-a": {"SM_ACT%": 10.0}, "MIG-b": {"SM_ACT%": 30.0}}
    assert pool_uuids(per_uuid, [smact], ["MIG-a", "MIG-b"])["SM_ACT%"] == 20.0


def test_pool_uuids_ignores_uuids_it_has_no_values_for():
    smact = _spec("SM_ACT%")
    got = pool_uuids({"a": {"SM_ACT%": 40.0}}, [smact], ["a", "missing"])
    assert got["SM_ACT%"] == 40.0


def test_pool_and_derive_takes_the_ratio_of_the_pooled_halves():
    used, total = _spec("GMEM_GB", agg="sum"), _spec("GMEM_TOTAL_GB", agg="sum")
    specs = [used, total]
    per_uuid = {"a": {"GMEM_GB": 10.0, "GMEM_TOTAL_GB": 100.0},
                "b": {"GMEM_GB": 70.0, "GMEM_TOTAL_GB": 80.0}}
    got = pool_and_derive(per_uuid, specs, ["a", "b"])
    assert got["GMEM%"] == pytest.approx(80 / 180 * 100)
    assert got["GMEM%"] != pytest.approx((10 / 100 + 70 / 80) / 2 * 100)


def test_dcgm_for_job_returns_a_figure_per_node(gpu_record):
    overall, per_gpu, per_node = dcgm_for_job(gpu_record, dcgm.catalog().default_specs, _client(), None)[:3]
    assert list(per_node) == ["node01"]
    assert set(per_node["node01"]) & set(overall), "the same headers at both levels"


def _measured(gpus):
    """Prometheus readings of the summary's columns that differ from the summary's own."""
    reading = {"DCGM_FI_DEV_GPU_UTIL": 10.0, "nvidia_gpu_memory_used_bytes": 1.0 * GIB,
               "nvidia_gpu_memory_total_bytes": 4.0 * GIB, "DCGM_FI_PROF_SM_ACTIVE": 0.5}
    return FakeClient(gpus=gpus, values={name: {uuid: value for uuid, _node, _minor in gpus}
                                         for name, value in reading.items()})


def test_the_node_figure_equals_the_job_figure_on_a_single_node_job(gpu_record):
    client = _measured([("UUID-A", "node01", "0"), ("UUID-B", "node01", "1")])
    overall, _per_gpu, per_node = dcgm_for_job(gpu_record, dcgm.catalog().default_specs, client,
                                               None)[:3]
    assert {"GPU%", "GMEM_GB", "GMEM%", "SM_ACT%"} <= set(per_node["node01"])
    compared = [header for header, value in per_node["node01"].items()
                if isinstance(value, float) and header in overall]
    assert {"GPU%", "GMEM%", "SM_ACT%"} <= set(compared), (overall, per_node)
    for header in compared:
        assert overall[header] == pytest.approx(per_node["node01"][header]), header


_TWO_NODES = {
    "total_time": 100,
    "nodes": {
        "node01": {"gpu_utilization": {"0": 90, "1": 50},
                   "gpu_used_memory": {"0": 48 * GIB, "1": 32 * GIB},
                   "gpu_total_memory": {"0": 80 * GIB, "1": 80 * GIB}},
        "node02": {"gpu_utilization": {"0": 20},
                   "gpu_used_memory": {"0": 8 * GIB},
                   "gpu_total_memory": {"0": 40 * GIB}},
    },
}


def test_a_node_takes_its_figures_from_the_source_its_cards_take_them_from(gpu_record):
    record = dataclasses.replace(gpu_record, gpus=3, nodes="2", stats=_TWO_NODES)
    client = _measured([("UUID-A", "node01", "0"), ("UUID-B", "node01", "1"),
                        ("UUID-C", "node02", "0")])
    _overall, per_gpu, per_node = dcgm_for_job(record, dcgm.catalog().default_specs, client,
                                               None)[:3]
    assert per_gpu[("node02", "0")]["GPU%"] == 20.0
    assert per_node["node01"]["GPU%"] == 70.0
    assert per_node["node02"]["GPU%"] == 20.0
    assert per_node["node01"]["GMEM_GB"] == 80.0
    assert per_node["node01"]["GMEM%"] == pytest.approx(50.0)
    assert per_node["node02"]["GMEM%"] == pytest.approx(20.0)
    assert per_node["node01"]["SM_ACT%"] == 50.0, "a column the summary lacks stays measured"


@pytest.mark.parametrize("header", ["GPU%", "GMEM_GB", "GMEM_TOTAL_GB", "GMEM%"])
def test_a_job_figure_means_the_same_whichever_source_served_it(gpu_record, header):
    """The summary's cards measured by the exporter instead must pool to the same job figure."""
    stored, _per_gpu, _per_node = dcgm_for_job(gpu_record, dcgm.catalog().default_specs,
                                               _client(), None)[:3]
    dcgm.set_preference(source.parse_preference("nvml"))
    measured = FakeClient(
        gpus=[("UUID-A", "node01", "0"), ("UUID-B", "node01", "1")],
        values={"nvidia_gpu_duty_cycle": {"UUID-A": 90.0, "UUID-B": 50.0},
                "nvidia_gpu_memory_used_bytes": {"UUID-A": 48.0 * GIB, "UUID-B": 32.0 * GIB},
                "nvidia_gpu_memory_total_bytes": {"UUID-A": 80.0 * GIB, "UUID-B": 80.0 * GIB}})
    exported, _per_gpu, _per_node = dcgm_for_job(gpu_record, dcgm.catalog().default_specs,
                                                 measured, None)[:3]
    assert not dcgm.catalog().resolved.from_jobstats
    assert exported[header] == pytest.approx(stored[header])


@pytest.mark.usefixtures("hpc_job")
def test_the_label_fallback_reaches_the_report_path_too(gpu_record):
    client = _two_mapping_client([], [("n1", "GPU-a", 2)])
    assert [g["uuid"] for g in discover_gpus(gpu_record, client, None)] == ["GPU-a"]
    overall, per_gpu, per_node = dcgm_for_job(gpu_record, dcgm.catalog().default_specs, client, None)[:3]
    assert per_gpu, "the report path resolved no cards through the fallback"
    assert list(per_node) == ["n1"]


_NVML = [s for s in dcgm.catalog().metrics if s.family == "nvml" and s.header == "GPU%"]


def test_an_nvml_selector_is_clipped_to_the_job_that_owned_the_card(gpu_record):
    client = _client()
    dcgm_for_job(gpu_record, _NVML, client, None)
    metric_queries = [q for q in client.queries if "nvidia_gpu_duty_cycle" in q]
    assert metric_queries
    for q in metric_queries:
        assert 'nvidia_gpu_jobId{uuid=~"^(UUID-A|UUID-B)$"} == 100' in q, q


def test_a_dcgm_selector_is_clipped_on_the_card_alone(gpu_record):
    client = _client()
    dcgm_for_job(gpu_record, [s for s in dcgm.catalog().default_specs if s.uuid_label == "UUID"],
                 client, None)
    dcgm_queries = [q for q in client.queries if "DCGM_FI_" in q]
    assert dcgm_queries
    for q in dcgm_queries:
        assert ('and on(UUID) label_replace('
                'nvidia_gpu_jobId{uuid=~"^(UUID-A|UUID-B)$"} == 100, "UUID", "$1", '
                '"uuid", "(.*)")') in q, q


def test_the_clip_sits_inside_the_label_replace():
    q = dcgm.grouped_window_query("avg", "uuid",
                                  ["nvidia_gpu_duty_cycle", "nvidia_gpu_power_usage_milliwatts"],
                                  ["UUID-A"], 100, clip="nvidia_gpu_jobId == 100")
    assert q.index("nvidia_gpu_jobId") < q.index(dcgm.NAME_LABEL), q
    assert q.count("label_replace") == 1
    assert dcgm.grouped_window_query("avg", "uuid", ["a", "b"], ["UUID-A"], 100) == \
        dcgm.grouped_window_query("avg", "uuid", ["a", "b"], ["UUID-A"], 100, clip=None)


def test_ownership_clip_needs_a_known_card_label_and_a_job():
    assert dcgm.ownership_clip("uuid", "100") == "nvidia_gpu_jobId == 100"
    assert dcgm.ownership_clip("UUID", "100") == (
        'on(UUID) label_replace(nvidia_gpu_jobId == 100, "UUID", "$1", "uuid", "(.*)")')
    assert dcgm.ownership_clip("gpu", "100") is None
    assert dcgm.ownership_clip("uuid", None) is None
    assert dcgm.ownership_clip("UUID", "") is None


def test_the_clip_is_narrowed_to_the_cards_being_read():
    assert dcgm.ownership_clip("uuid", "100", ["GPU-a", "GPU-b"]) == \
        'nvidia_gpu_jobId{uuid=~"^(GPU-a|GPU-b)$"} == 100'
    assert dcgm.ownership_clip("UUID", "100", ["GPU-a"]) == (
        'on(UUID) label_replace(nvidia_gpu_jobId{uuid=~"^(GPU-a)$"} == 100, '
        '"UUID", "$1", "uuid", "(.*)")')


def test_the_job_label_half_of_the_clip_is_narrowed_too(monkeypatch):
    monkeypatch.setattr(dcgm.config, "gpu_job_label", lambda: "hpc_job")
    assert dcgm.ownership_clip("UUID", "100", ["GPU-a"]).endswith(
        ' or DCGM_FI_PROF_SM_ACTIVE{hpc_job="100",UUID=~"^(GPU-a)$"})')


def test_a_dcgm_clip_also_accepts_cards_the_job_label_names(monkeypatch):
    monkeypatch.setattr(dcgm.config, "gpu_job_label", lambda: "hpc_job")
    clip = dcgm.ownership_clip("UUID", "100")
    assert clip.startswith("on(UUID) (label_replace(nvidia_gpu_jobId == 100")
    assert clip.endswith(' or DCGM_FI_PROF_SM_ACTIVE{hpc_job="100"})')


def test_a_scraped_selector_keeps_only_steps_with_a_scrape_of_their_own():
    selector = 'DCGM_FI_DEV_GPU_UTIL{UUID=~"^(GPU-a)$"}'
    assert dcgm.scraped(selector, None) == selector
    assert dcgm.scraped(selector, 60) == (
        '(DCGM_FI_DEV_GPU_UTIL{UUID=~"^(GPU-a)$"} and '
        'timestamp(DCGM_FI_DEV_GPU_UTIL{UUID=~"^(GPU-a)$"}) > time() - 60)')


def test_a_fresh_clip_asks_for_a_scrape_of_the_job_join_within_each_step():
    joined = 'nvidia_gpu_jobId{uuid=~"^(GPU-a)$"}'
    recent = "(%s and timestamp(%s) > time() - 60) == 100" % (joined, joined)
    assert dcgm.ownership_clip("uuid", "100", ["GPU-a"], fresh=60) == recent
    assert dcgm.ownership_clip("UUID", "100", ["GPU-a"], fresh=60) == (
        'on(UUID) label_replace(%s, "UUID", "$1", "uuid", "(.*)")' % recent)


def test_a_fresh_clip_asks_the_same_of_the_job_label_series(monkeypatch):
    monkeypatch.setattr(dcgm.config, "gpu_job_label", lambda: "hpc_job")
    labeled = 'DCGM_FI_PROF_SM_ACTIVE{hpc_job="100",UUID=~"^(GPU-a)$"}'
    assert dcgm.ownership_clip("UUID", "100", ["GPU-a"], fresh=60).endswith(
        " or (%s and timestamp(%s) > time() - 60))" % (labeled, labeled))


def test_the_ownership_series_are_the_ones_the_clip_reads(monkeypatch):
    monkeypatch.setattr(dcgm.config, "gpu_job_label", lambda: "hpc_job")
    joined = ("uuid", 'nvidia_gpu_jobId{uuid=~"^(GPU-a)$"}', " == 100")
    labeled = ("UUID", 'DCGM_FI_PROF_SM_ACTIVE{hpc_job="100",UUID=~"^(GPU-a)$"}', "")
    assert dcgm.ownership_series("uuid", "100", ["GPU-a"]) == [joined]
    assert dcgm.ownership_series("UUID", "100", ["GPU-a"]) == [joined, labeled]
    assert dcgm.ownership_series("gpu", "100", ["GPU-a"]) == []
    assert dcgm.ownership_series("UUID", "", ["GPU-a"]) == []


def test_a_card_from_an_earlier_placement_is_not_discovered(gpu_record):
    client = FakeClient(gpus=[("UUID-OLD", "oldnode", "3"), ("UUID-NEW", "newnode", "2")],
                        values={})
    requeued = dataclasses.replace(gpu_record, nodelist="newnode")
    assert [g["uuid"] for g in discover_gpus(requeued, client, None)] == ["UUID-NEW"]


def test_a_record_without_a_nodelist_keeps_every_card(gpu_record):
    client = FakeClient(gpus=[("UUID-OLD", "oldnode", "3"), ("UUID-NEW", "newnode", "2")],
                        values={})
    assert len(discover_gpus(gpu_record, client, None)) == 2


def test_the_batch_discovery_drops_an_earlier_placement_too(gpu_record):
    class Range:
        sampling_period = 60

        def query_range(self, query, start, end, step, timeout=None):
            return [{"metric": {"uuid": u, "host": n + ":9400", "minor_number": "0"},
                     "values": [[end, "100"]]}
                    for u, n in (("UUID-OLD", "oldnode"), ("UUID-NEW", "newnode"))]

    record = dataclasses.replace(gpu_record, nodelist="newnode")
    found = dcgm.discover_gpus_batch({"100": record}, ["100"], Range(), None)
    assert [g["uuid"] for g in found["100"]] == ["UUID-NEW"]


def test_a_value_less_row_is_skipped_not_raised():
    per_uuid = {"UUID-A": {}}
    spec = _NVML[0]
    assert dcgm._store_value(per_uuid, spec, {"metric": {"uuid": "UUID-A"}}) is False
    assert dcgm._store_value(per_uuid, spec, {"metric": {"uuid": "UUID-A"},
                                              "value": [0, "x"]}) is False
    assert per_uuid["UUID-A"] == {}
    assert dcgm._store_value(per_uuid, spec, {"metric": {"uuid": "UUID-A"},
                                              "value": [0, "42"]}) is True
    assert per_uuid["UUID-A"]["GPU%"] == 42.0


@pytest.mark.parametrize("reading", [False, True, None, [1], {"v": 1}], ids=repr)
def test_a_reading_that_is_no_number_is_not_stored(reading):
    per_uuid: dict[str, dict] = {"UUID-A": {}}
    assert dcgm._store_value(per_uuid, _NVML[0], {"metric": {"uuid": "UUID-A"},
                                                   "value": [0, reading]}) is False
    assert per_uuid["UUID-A"] == {}


class _MultiOwnerClient(FakeClient):
    def __init__(self, gpus, values, mine, theirs):
        super().__init__(gpus, values)
        self.mine, self.theirs = mine, theirs

    def query(self, query, at, timeout=None):
        if "nvidia_gpu_duty_cycle" in query:
            self.queries.append(query)
            uuid = self.gpus[0][0]
            rows = [{"metric": {"uuid": uuid, "jobid": "100"},
                     "value": [at, str(self.mine)]}]
            if "nvidia_gpu_jobId" not in query:
                rows.append({"metric": {"uuid": uuid, "jobid": "99"},
                             "value": [at, str(self.theirs)]})
            return rows
        return super().query(query, at, timeout)


def test_a_previous_owners_samples_do_not_reach_the_column(gpu_record):
    client = _MultiOwnerClient([("UUID-A", "node01", "0")], {}, mine=73.0, theirs=0.0)
    record = dataclasses.replace(gpu_record, stats={})
    overall, per_gpu, _per_node = dcgm_for_job(record, _NVML, client, None)[:3]
    assert overall["GPU%"] == pytest.approx(73.0)
    assert per_gpu[("node01", "0")]["GPU%"] == pytest.approx(73.0)
    metric_queries = [q for q in client.queries if "nvidia_gpu_duty_cycle" in q]
    assert metric_queries
    assert all('and nvidia_gpu_jobId{uuid=~"^(UUID-A)$"} == 100' in q for q in metric_queries), \
        metric_queries


def test_the_grouped_query_is_clipped_too(gpu_record):
    nvml_avg = [s for s in dcgm.catalog().metrics
                if s.uuid_label == "uuid" and s.reducer == "avg"
                and s.header in ("GPU%", "POWER_W", "TEMP_C")]
    assert len(nvml_avg) >= 2, "need a real group, or this measures the per-spec path"
    client = _client()
    dcgm_for_job(gpu_record, nvml_avg, client, None)
    grouped = [q for q in client.queries if "label_replace" in q]
    assert grouped, client.queries
    for q in grouped:
        assert 'and nvidia_gpu_jobId{uuid=~"^(UUID-A|UUID-B)$"} == 100' in q, q
        assert q.index("nvidia_gpu_jobId") < q.index(NAME_LABEL), q


class _RestartClient:
    sampling_period = 60

    def __init__(self, last_claims, held_at_start):
        self.last_claims, self.held = last_claims, held_at_start
        self.queries = []

    def query(self, query, at, timeout=None):
        self.queries.append(query)
        if query.startswith("max_over_time(timestamp("):
            return [{"metric": {"uuid": u, "host": "node01:9400", "minor_number": m},
                     "value": [at, str(last)]} for u, m, last in self.last_claims]
        if "nvidia_gpu_jobId" in query:
            return [{"metric": {"uuid": u, "host": "node01:9400", "minor_number": "0"},
                     "value": [at, "100"]} for u in self.held]
        return []


def _restarted(gpu_record, minutes):
    start = 1_000_000
    return dataclasses.replace(gpu_record, start=start, end=start + minutes * 60,
                               duration=minutes * 60, nodelist="node01")


def test_the_previous_runs_card_on_the_same_node_is_dropped(gpu_record):
    record = _restarted(gpu_record, 600)
    client = _RestartClient([("UUID-OLD", "0", record.start + 120),
                             ("UUID-NEW", "2", record.end)], held_at_start=["UUID-OLD"])
    assert [g["uuid"] for g in discover_gpus(record, client, None)] == ["UUID-NEW"]


def test_a_card_that_goes_quiet_early_but_was_not_held_at_the_start_stays(gpu_record):
    record = _restarted(gpu_record, 600)
    client = _RestartClient([("UUID-A", "0", record.start + 120),
                             ("UUID-B", "1", record.end)], held_at_start=[])
    assert [g["uuid"] for g in discover_gpus(record, client, None)] == ["UUID-A", "UUID-B"]


def test_a_run_shorter_than_the_lookback_keeps_every_card(gpu_record):
    record = _restarted(gpu_record, 3)
    client = _RestartClient([("UUID-OLD", "0", record.start + 60),
                             ("UUID-NEW", "2", record.end)], held_at_start=["UUID-OLD"])
    assert len(discover_gpus(record, client, None)) == 2


def test_the_held_check_is_only_asked_when_a_card_ends_early(gpu_record):
    record = _restarted(gpu_record, 600)
    client = _RestartClient([("UUID-A", "0", record.end), ("UUID-B", "1", record.end)],
                            held_at_start=["UUID-A"])
    assert len(discover_gpus(record, client, None)) == 2
    assert len(client.queries) == 1


def test_the_batch_discovery_drops_a_same_node_carryover_too(gpu_record):
    record = _restarted(gpu_record, 600)

    class Range(_RestartClient):
        def query_range(self, query, start, end, step, timeout=None):
            old = [[t, "100"] for t in range(record.start, record.start + 300, 60)]
            new = [[t, "100"] for t in range(record.start + 60, record.end + 1, 60)]
            return [{"metric": {"uuid": u, "host": "node01:9400", "minor_number": m},
                     "values": v} for u, m, v in (("UUID-OLD", "0", old),
                                                  ("UUID-NEW", "2", new))]

    found = dcgm.discover_gpus_batch({"100": record}, ["100"],
                                     Range([], held_at_start=["UUID-OLD"]), None)
    assert [g["uuid"] for g in found["100"]] == ["UUID-NEW"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_value_prints_as_missing(value):
    assert dcgm.format_number(value, 0) == "-" and dcgm.format_number(value, 1) == "-"


@pytest.mark.parametrize("value,decimals,rounded", [
    (2.4, 0, "2"),
    (-0.1, 0, "0"),
    (2.04, 1, "2.0"),
    (140737488355328.0, 0, "140737488355328"),
])
def test_a_number_is_rounded_to_its_decimals(value, decimals, rounded):
    assert dcgm.format_number(value, decimals) == rounded


_DISCOVERY_PAST_A_HUNG_SCONTROL = textwrap.dedent("""
    import json
    import sys
    import time

    from sgpu.scope import config, dcgm, slurm
    from sgpu.scope.slurm import JobRecord

    assert slurm._expand_ranges(sys.argv[1]) is None
    config.set_config(config.Config(
        prometheus_url=None, sampling_period=60, sampling_period_explicit=False,
        site_prom_config_path=None, thresholds=config.Thresholds(),
        defaults=config.Defaults(workers=1, timeout=1.0)))
    CARD = {"host": "n1", "uuid": "GPU-a", "minor_number": "0"}


    class Client:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            return [{"metric": CARD, "value": [at, "1"]}]

        def query_range(self, query, start, end, step, timeout=None):
            return [{"metric": CARD, "values": [[start + 10, "100"]]}]


    record = JobRecord(jobid="100", state="RUNNING", name="t", runtime="-", nodes="2",
                       gpus=1, stats={}, start=1000, end=1300, duration=300,
                       jobid_raw="100", cluster="", user="alice", nodelist=sys.argv[1])
    started = time.monotonic()
    if sys.argv[2] == "batch":
        found = dcgm.discover_gpus_batch({"100": record}, ["100"], Client(), 1.0)["100"]
    else:
        found = dcgm.discover_gpus(record, Client(), 1.0)
    print(json.dumps({"uuids": [g["uuid"] for g in found],
                      "took": time.monotonic() - started}))
""")


@pytest.mark.parametrize("caller", ["single", "batch"])
def test_discovery_stops_waiting_on_a_hung_scontrol_at_the_request_timeout(tmp_path, caller):
    """A node list only scontrol can expand, an scontrol that hangs, and a 1 s timeout.

    It runs in a child process, as the test guards refuse any scontrol in this one. The 20 s
    limit on the child is the deadline that does not depend on the code under test.
    """
    found = tmp_path / "bin"
    found.mkdir()
    fake = found / "scontrol"
    fake.write_text("#!/bin/sh\nexec sleep 60\n")
    fake.chmod(0o755)
    src = str(pathlib.Path(dcgm.__file__).resolve().parents[2])
    env = child_env.environment(first=[found], PYTHONPATH=os.pathsep.join(
        [src] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])))
    done = subprocess.run([sys.executable, "-c", _DISCOVERY_PAST_A_HUNG_SCONTROL,
                           "n[1-2]x[3-4]", caller],
                          capture_output=True, text=True, timeout=20, env=env)
    assert done.returncode == 0, done.stderr
    answer = json.loads(done.stdout)
    assert answer["uuids"] == ["GPU-a"]
    assert answer["took"] < 10


def test_an_expired_limit_cuts_every_gpu_job_without_measuring_it(monkeypatch, gpu_record):
    now = [0.0]
    limit = limits.TimeLimit(1, clock=lambda: now[0])
    now[0] = 2.0
    monkeypatch.setattr(limits, "_LIMIT", limit)
    monkeypatch.setattr(dcgm, "batch_discovery_pays", lambda *args: False)
    calls = []

    def measure(record, *args, **kwargs):
        calls.append(record.jobid)
        return JobGpuData()

    monkeypatch.setattr(dcgm, "dcgm_for_job", measure)
    records = {"100": gpu_record, "101": dataclasses.replace(gpu_record, jobid="101")}
    dcgm.compute_dcgm(records, ["100", "101"], [], object(), None, 1, nodename="node01")
    assert calls == []
    assert limit.cut == {"100", "101"}


def test_a_job_that_finishes_past_the_limit_is_cut_and_the_one_before_is_not(monkeypatch,
                                                                             gpu_record):
    now = [0.0]
    limit = limits.TimeLimit(1, clock=lambda: now[0])
    monkeypatch.setattr(limits, "_LIMIT", limit)
    monkeypatch.setattr(dcgm, "batch_discovery_pays", lambda *args: False)
    calls = []

    def measure(record, *args, **kwargs):
        calls.append(record.jobid)
        if record.jobid == "101":
            now[0] = 2.0
        return JobGpuData()

    monkeypatch.setattr(dcgm, "dcgm_for_job", measure)
    records = {"100": gpu_record, "101": dataclasses.replace(gpu_record, jobid="101")}
    dcgm.compute_dcgm(records, ["100", "101"], [], object(), None, 1, nodename="node01")
    assert calls == ["100", "101"]
    assert limit.cut == {"101"}
