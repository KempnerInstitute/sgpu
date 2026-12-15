import dataclasses

import pytest

from sgpu.scope import config as config_module
from sgpu.scope import dcgm, source
from sgpu.scope.dcgm import (
    NAME_LABEL,
    JobGpuData,
    collect_window,
    compute_dcgm,
    dcgm_for_job,
    discover_gpus,
    spec_named,
)
from sgpu.scope.slurm import JobRecord

RECORD = JobRecord(jobid="1", state="COMPLETED", name="t", runtime="00:10:00", nodes="1",
                   gpus=1, stats={}, start=0, end=600, duration=600, jobid_raw="1",
                   cluster="odyssey", user="alice")

CARDS = [{"uuid": "UUID-A", "node": "node01", "minor": "0", "model": "NVIDIA H100"},
         {"uuid": "UUID-B", "node": "node02", "minor": "1", "model": "NVIDIA H100"}]


class Client:
    sampling_period = 60

    def __init__(self, answer=None):
        self.answer = answer or (lambda query: [])
        self.queries = []

    def query(self, query, at, timeout=None):
        self.queries.append(query)
        found = self.answer(query)
        if isinstance(found, Exception):
            raise found
        return found


class RangeClient:
    sampling_period = 60

    def __init__(self, series=(), fail=False):
        self.series = list(series)
        self.fail = fail
        self.ranges = []

    def query_range(self, query, start, end, step, timeout=None):
        self.ranges.append((start, end))
        if self.fail:
            raise RuntimeError("timeout")
        return self.series

    def query(self, query, at, timeout=None):
        return []


def _rec(jobid, start, duration, raw=None):
    return dataclasses.replace(RECORD, jobid=jobid, jobid_raw=raw or jobid, start=start,
                               end=start + duration, duration=duration)


def _values(by_metric):
    def answer(query):
        if NAME_LABEL in query:
            return RuntimeError("label_replace is not supported")
        for metric, per_uuid in by_metric.items():
            if metric in query:
                return [{"metric": {"UUID": uuid}, "value": [0, str(value)]}
                        for uuid, value in per_uuid.items()]
        return []
    return answer


@pytest.mark.parametrize("grouped", [False, True])
def test_nvlink_units_and_missing_memory_temperature(grouped):
    per_uuid = {"UUID-A": {}, "UUID-B": {}}
    values = {
        "DCGM_FI_DEV_NVLINK_BANDWIDTH_TOTAL": {"UUID-A": 1000},
        "DCGM_FI_DEV_MEMORY_TEMP": {"UUID-A": 0, "UUID-B": 60},
    }

    def answer(query):
        if grouped and NAME_LABEL in query:
            return [{"metric": {NAME_LABEL: metric, "UUID": uuid}, "value": [0, str(value)]}
                    for metric, cards in values.items() for uuid, value in cards.items()]
        return _values(values)(query)

    client = Client(answer)
    collect_window(per_uuid, [spec_named("nvlink"), spec_named("memtemp")],
                   ["UUID-A", "UUID-B"], 600, 600, client, None)
    assert per_uuid["UUID-A"] == {"NVLINK_MBs": pytest.approx(1048.576)}
    assert per_uuid["UUID-B"] == {"MEMTEMP_C": 60}


def test_a_value_for_a_card_that_was_not_asked_about_is_ignored():
    per_uuid = {"UUID-A": {}}
    client = Client(_values({"DCGM_FI_PROF_SM_ACTIVE": {"UUID-A": 0.8, "UUID-Z": 0.1}}))
    collect_window(per_uuid, [spec_named("smact")], ["UUID-A"], 600, 600, client, None)
    assert per_uuid == {"UUID-A": {"SM_ACT%": 80.0}}


def test_a_metric_whose_own_query_fails_is_left_out_and_the_rest_are_read():
    per_uuid = {"UUID-A": {}}

    def answer(query):
        if "DCGM_FI_PROF_SM_ACTIVE" in query:
            return RuntimeError("timeout")
        return [{"metric": {"UUID": "UUID-A"}, "value": [0, "310"]}]

    collect_window(per_uuid, [spec_named("smact"), spec_named("pwrmax")], ["UUID-A"], 600,
                   600, Client(answer), None)
    assert per_uuid == {"UUID-A": {"PWRmax_W": 310.0}}


def test_a_rejected_grouped_query_is_retried_one_metric_at_a_time():
    per_uuid = {"UUID-A": {}}
    client = Client(_values({"DCGM_FI_PROF_SM_ACTIVE": {"UUID-A": 0.5},
                             "DCGM_FI_DEV_POWER_USAGE": {"UUID-A": 250}}))
    collect_window(per_uuid, [spec_named("smact"), spec_named("power")], ["UUID-A"], 600,
                   600, client, None)
    assert per_uuid == {"UUID-A": {"SM_ACT%": 50.0, "POWER_W": 250.0}}
    assert sum(1 for query in client.queries if NAME_LABEL in query) == 1


def test_batch_discovery_skips_runs_whose_raw_id_is_not_a_number():
    client = RangeClient()
    records = {"1": _rec("1", 0, 300, raw="1.batch")}
    assert dcgm.discover_gpus_batch(records, ["1"], client, None) == {}
    assert client.ranges == []


def test_batch_discovery_ignores_rows_it_cannot_tie_to_a_card_and_a_run():
    records = {"1": _rec("1", 0, 300), "2": _rec("2", 600, 300, raw="2.extern")}
    series = [
        {"metric": {"uuid": "U1", "host": "node01", "minor_number": "0"},
         "values": [[100, "1"], [150, "nan?"], [200, "9"], [700, "1"]]},
        {"metric": {"host": "node01", "minor_number": "1"}, "values": [[100, "1"]]},
        {"metric": {"uuid": "U3", "host": "node01", "minor_number": "3"},
         "values": [[800, "1"]]},
    ]
    found = dcgm.discover_gpus_batch(records, ["1", "2"], RangeClient(series), None)
    assert found == {"1": [{"uuid": "U1", "node": "node01", "minor": "0", "model": ""}]}


def test_batch_discovery_survives_a_failing_range_query():
    client = RangeClient(fail=True)
    assert dcgm.discover_gpus_batch({"1": _rec("1", 0, 300)}, ["1"], client, None) == {}
    assert client.ranges == [(0, 300)]


def test_a_job_with_no_gpus_is_not_looked_up():
    client = Client()
    assert discover_gpus(dataclasses.replace(RECORD, gpus=0), client, None) == []
    assert client.queries == []


def test_a_failing_label_fallback_finds_no_cards(monkeypatch):
    monkeypatch.setattr("sgpu.scope.config.gpu_job_label", lambda: "hpc_job")

    def answer(query):
        if "hpc_job" in query:
            return RuntimeError("timeout")
        return []

    assert discover_gpus(RECORD, Client(answer), None) == []


def test_a_failing_held_at_start_check_keeps_every_card():
    record = dataclasses.replace(RECORD, start=1_000_000, end=1_036_000, duration=36_000,
                                 nodelist="node01")

    def answer(query):
        if query.startswith("max_over_time(timestamp("):
            return [{"metric": {"uuid": "UUID-OLD", "host": "node01", "minor_number": "0"},
                     "value": [0, str(record.start + 120)]},
                    {"metric": {"uuid": "UUID-NEW", "host": "node01", "minor_number": "2"},
                     "value": [0, str(record.end)]}]
        return RuntimeError("timeout")

    found = discover_gpus(record, Client(answer), None)
    assert [g["uuid"] for g in found] == ["UUID-OLD", "UUID-NEW"]


def test_a_job_figure_can_be_narrowed_to_one_node_or_one_card():
    client = Client(_values({"DCGM_FI_PROF_SM_ACTIVE": {"UUID-A": 0.8, "UUID-B": 0.2}}))
    smact = [spec_named("smact")]
    on_node = dcgm_for_job(RECORD, smact, client, None, gpus_found=CARDS, nodename="node02")
    assert set(on_node.per_gpu) == {("node02", "1")}
    assert on_node.overall == {"SM_ACT%": 20.0}
    on_card = dcgm_for_job(RECORD, smact, client, None, gpus_found=CARDS, gpu_ids=[0])
    assert set(on_card.per_gpu) == {("node01", "0")}
    assert on_card.overall == {"SM_ACT%": 80.0}


def test_without_jobstats_in_the_preference_the_measured_utilization_stands(gpu_record):
    config_module.build_catalogs({}, ("dcgm", "nvml"), source.DEFAULT_HOST_PREFERENCE)
    util = next(s for s in dcgm.catalog().default_specs if s.column == "GPU%")
    client = Client(_values({util.metric: {"UUID-A": 33}}))
    data = dcgm_for_job(gpu_record, [util], client, None, gpus_found=CARDS[:1])
    assert data.overall == {"GPU%": 33.0}


def test_a_stored_figure_that_is_not_a_number_leaves_the_measured_value(gpu_record):
    record = dataclasses.replace(gpu_record, stats={"nodes": {"node01": {
        "gpu_utilization": {"0": "n/a", "1": 50}}}})
    util = next(s for s in dcgm.catalog().default_specs if s.column == "GPU%")
    cards = [{"uuid": "UUID-A", "node": "node01", "minor": "0", "model": ""},
             {"uuid": "UUID-B", "node": "node01", "minor": "1", "model": ""}]
    client = Client(_values({util.metric: {"UUID-A": 33, "UUID-B": 44}}))
    data = dcgm_for_job(record, [util], client, None, gpus_found=cards)
    assert data.per_gpu[("node01", "0")]["GPU%"] == 33.0
    assert data.per_gpu[("node01", "1")]["GPU%"] == 50.0


def test_compute_dcgm_has_nothing_to_do_without_a_gpu_job(cpu_record):
    client = Client()
    assert compute_dcgm({"200": cpu_record}, ["200", "404"], [spec_named("smact")], client,
                        None, 4) == {}
    assert client.queries == []


def test_one_job_failing_in_a_worker_thread_does_not_lose_the_others(monkeypatch):
    records = {"1": _rec("1", 0, 300), "2": _rec("2", 600, 300)}

    def per_job(record, specs, client, timeout, gpus_found=None, **narrow):
        if record.jobid == "2":
            raise RuntimeError("unexpected payload")
        return JobGpuData({"SM_ACT%": 1.0})

    monkeypatch.setattr(dcgm, "discover_gpus_batch", lambda *args: {})
    monkeypatch.setattr(dcgm, "dcgm_for_job", per_job)
    got = compute_dcgm(records, ["1", "2"], [spec_named("smact")], Client(), None, workers=2)
    assert got == {"1": JobGpuData({"SM_ACT%": 1.0}), "2": JobGpuData()}
