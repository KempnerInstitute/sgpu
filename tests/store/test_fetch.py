import math

import pytest

from sgpu.store import collect as sc

START = 1_787_477_443
STEP = 60
END = START + 5 * STEP


class _Spec:
    def __init__(self, key, header):
        self.key, self.header = key, header


class _Rec:
    def __init__(self, jobid="41", raw=41, start=START, end=END):
        self.jobid, self.jobid_raw = jobid, raw
        self.start, self.end, self.duration = start, end, end - start
        self.state, self.partition, self.user = "COMPLETED", "kempner", "alice"
        self.account, self.gpu_model = "lab", "NVIDIA H200"
        self.gpus, self.nodes, self.stats = 1, "1", {}
        self.cluster, self.nodelist = "", "n1"


GPU_SPECS = [_Spec("smact", "SM_ACT%"), _Spec("power", "POWER_W")]
HOST_SPECS = [_Spec("cpu", "CPU%"), _Spec("mem", "MEM%")]


def test_every_header_scope_reports_maps_back_to_a_catalog_key():
    got = sc.header_keys(GPU_SPECS, HOST_SPECS, derived=[_Spec("gmempct", "GMEM%")])
    assert got["SM_ACT%"] == "smact"
    assert got["CPU%"] == "cpu"
    assert got["GMEM%"] == "gmempct"


def test_a_missing_scrape_becomes_a_gap_not_a_shorter_series():
    samples = {"GPU-a": {START: {"SM_ACT%": 10.0},
                         START + 2 * STEP: {"SM_ACT%": 30.0}}}
    frags = sc.fragments_from_series(samples, "gpu", 41, START, START, STEP, END,
                                    {"SM_ACT%": "smact"})
    assert len(frags) == 1
    values = list(frags[0].values)
    assert len(values) == 6, "the padded span, not the two stamps that arrived"
    assert values[0] == 10.0 and values[2] == 30.0
    assert math.isnan(values[1]) and math.isnan(values[5])


def test_an_unknown_reading_is_a_gap_and_a_metric_without_another_reading_has_no_series():
    samples = {"GPU-a": {START: {"SM_ACT%": 10.0, "POWER_W": math.nan},
                         START + STEP: {"SM_ACT%": math.nan, "POWER_W": math.nan}}}
    frags = sc.fragments_from_series(samples, "gpu", 41, START, START, STEP, END,
                                     {"SM_ACT%": "smact", "POWER_W": "power"})
    assert [f.metric for f in frags] == ["smact"]
    assert frags[0].values[0] == 10.0
    assert all(math.isnan(value) for value in frags[0].values[1:])


def test_a_fragment_keeps_the_runs_own_unaligned_start():
    samples = {"GPU-a": {START: {"SM_ACT%": 1.0}}}
    frags = sc.fragments_from_series(samples, "gpu", 41, START, START, STEP, END,
                                    {"SM_ACT%": "smact"})
    assert frags[0].first_stamp == START
    assert START % STEP != 0, "the fixture has to be off-grid for this to prove anything"


def test_a_header_with_no_key_is_dropped_rather_than_stored_under_its_label():
    samples = {"GPU-a": {START: {"SM_ACT%": 1.0, "MYSTERY%": 2.0}}}
    frags = sc.fragments_from_series(samples, "gpu", 41, START, START, STEP, END,
                                     {"SM_ACT%": "smact"})
    assert {f.metric for f in frags} == {"smact"}


def test_host_samples_become_host_fragments_keyed_by_node():
    samples = {"holygpu01": {START: {"CPU%": 50.0}}}
    frags = sc.fragments_from_series(samples, "host", 41, START, START, STEP, END,
                                     {"CPU%": "cpu"})
    assert frags[0].level == "host" and frags[0].unit == "holygpu01"


def test_the_four_figure_levels_scope_reports_are_kept_apart():
    got = sc.figures_from_summary(
        overall={"SM_ACT%": 40.0},
        per_gpu={("n1", "0"): {"SM_ACT%": 40.0}},
        per_node={"n1": {"SM_ACT%": 40.0}},
        host={"n1": {"cpu": 12.0}},
        by_header={"SM_ACT%": "smact"})
    got = {(f.level, f.unit, f.metric): f.value for f in got}
    assert got[("job", "", "smact")] == pytest.approx(40.0)
    assert got[("gpu", "n1/0", "smact")] == pytest.approx(40.0)
    assert got[("node", "n1", "smact")] == pytest.approx(40.0)
    assert got[("host", "n1", "cpu")] == pytest.approx(12.0)


def test_a_gpu_figure_is_keyed_by_the_pair_scope_keys_it_by():
    got = sc.figures_from_summary({}, {("holygpu8a03501", "0"): {"SM_ACT%": 1.0}}, {}, {},
                                  {"SM_ACT%": "smact"})
    assert [f.unit for f in got] == ["holygpu8a03501/0"]


def test_capacity_rows_carry_what_host_stats_returned():
    got = sc.node_allocs(41, START, {"n1": {"cpus": 4, "total_memory": 512,
                                            "total_time": 99.5, "used_memory": 128}})
    assert len(got) == 1
    assert got[0].cpus == 4 and got[0].total_memory == 512


NOT_FINITE = pytest.mark.parametrize("reading", [math.nan, math.inf, -math.inf],
                                     ids=["nan", "inf", "-inf"])


@NOT_FINITE
def test_a_capacity_that_is_not_finite_is_stored_as_one_never_reported(reading):
    got = sc.node_allocs(41, START, {"n1": {"cpus": reading, "total_memory": reading,
                                            "total_time": 99.5}})
    assert [(n.node, n.cpus, n.total_memory) for n in got] == [("n1", 0, 0)]


@NOT_FINITE
def test_a_figure_that_is_not_finite_is_stored_as_null(reading):
    got = sc.figures_from_summary({"SM_ACT%": reading}, {("n1", "0"): {"SM_ACT%": reading}},
                                  {"n1": {"SM_ACT%": reading}},
                                  {"n1": {"cpus": reading, "total_time": 99.5}},
                                  {"SM_ACT%": "smact"})
    assert [(f.level, f.unit, f.metric, f.value) for f in got] == [
        ("job", "", "smact", None), ("gpu", "n1/0", "smact", None),
        ("node", "n1", "smact", None), ("host", "n1", "cpus", None),
        ("host", "n1", "total_time", 99.5)]


class _NoClient:
    sampling_period = STEP
    failures = 0
    last_failure = ""

    def failed(self, why):
        self.failures += 1
        self.last_failure = why

    def query_range(self, *a, **k):
        raise AssertionError("the collector queried Prometheus directly")

    def query(self, *a, **k):
        raise AssertionError("the collector queried Prometheus directly")


def _wire(monkeypatch, series=None, summary=None, host=None, seen=None):
    from sgpu.scope import cpu, dcgm, timeseries

    def finished_gpu(jobids, records, specs, client, timeout, **kw):
        if seen is not None:
            seen["with_host"] = kw.get("with_host")
            seen["step"] = kw.get("step")
        if series is None:
            return iter(())
        return iter([series])

    def dcgm_for_job(record, specs, client, timeout, gpus_found=None, **kw):
        if seen is not None:
            seen["gpus_found"] = gpus_found
        return summary or dcgm.JobGpuData({}, {}, {})

    monkeypatch.setattr(timeseries, "finished_gpu", finished_gpu)
    monkeypatch.setattr(dcgm, "dcgm_for_job", dcgm_for_job)
    monkeypatch.setattr(cpu, "host_stats", lambda *a, **k: host or {})


def _series(gpu=None, hostseries=None):
    from sgpu.scope.timeseries import JobSeries
    return JobSeries(jobid="41", user="alice",
                     gpus={"GPU-a": ("n1", "0", "NVIDIA H200")},
                     gpu=gpu if gpu is not None else {"GPU-a": {START: {"SM_ACT%": 40.0}}},
                     host=hostseries or {})


class _Prometheus:
    """The run's card: its SM_ACT% series, by name, as ``smact`` gives them, and its POWER_W at
    every step."""

    sampling_period = STEP
    failures = 0
    last_failure = ""

    def __init__(self, smact):
        self.smact = smact

    def query_range(self, query, start, end, step, timeout=None):
        if "DCGM_FI_PROF_SM_ACTIVE" in query:
            return [{"metric": {"UUID": "GPU-a", "instance": name}, "values": values}
                    for name, values in self.smact.items()]
        if "DCGM_FI_DEV_POWER_USAGE" in query:
            return [{"metric": {"UUID": "GPU-a"},
                     "values": [[START + index * STEP, "300"] for index in range(6)]}]
        return []

    def query(self, *a, **k):
        raise AssertionError("discovery and the summary are faked")


def _archived(monkeypatch, smact):
    """The run's GPU rows as the archive stores them, fetched through the series collection."""
    from sgpu.scope import cpu, dcgm, store, timeseries

    monkeypatch.setattr(timeseries, "discover_gpus", lambda record, client, timeout: [
        {"uuid": "GPU-a", "node": "n1", "minor": "0", "model": "NVIDIA H200"}])
    monkeypatch.setattr(timeseries, "host_stats", lambda *a, **k: {})
    monkeypatch.setattr(dcgm, "dcgm_for_job", lambda *a, **k: dcgm.JobGpuData({}, {}, {}))
    monkeypatch.setattr(cpu, "host_stats", lambda *a, **k: {})
    found = sc.fetch_run(_Prometheus(smact), _Rec(), [dcgm.spec_named("smact"),
                                                      dcgm.spec_named("power")], [], None, STEP)
    return [(f.level, f.unit, f.metric, f.first_stamp) + store.encode(f.values, wide=f.wide)
            for f in found.fragments]


def test_readings_that_are_not_numbers_leave_the_archived_rows_as_if_they_never_arrived(
        monkeypatch):
    late = START + 3 * STEP
    mixed = {"a": [[START, "0.5"], [START + STEP, "NaN"], [START + 2 * STEP, "+Inf"],
                   [late, "n/a"]],
             "b": [[START + STEP, "text"], [late, "0.25"]]}
    clean = {"a": [[START, "0.5"]], "b": [[late, "0.25"]]}
    archived = _archived(monkeypatch, mixed)
    assert archived == _archived(monkeypatch, clean)
    assert [row[2] for row in archived] == ["power", "smact"]
    never = {"a": [[START + index * STEP, "NaN"] for index in range(6)]}
    assert _archived(monkeypatch, never) == _archived(monkeypatch, {})
    assert [row[2] for row in _archived(monkeypatch, never)] == ["power"]


def test_a_run_with_no_gpu_samples_is_not_stored(monkeypatch):
    _wire(monkeypatch, series=None)
    assert sc.fetch_run(_NoClient(), _Rec(), GPU_SPECS, HOST_SPECS, None, STEP) is None


def test_a_discovery_that_failed_raises_rather_than_reading_as_no_samples(monkeypatch):
    from sgpu.scope import timeseries
    from sgpu.scope.errors import ScopeError

    def outage(jobids, records, specs, client, timeout, **kw):
        client.failed("ConnectionError: connection refused")
        return iter(())

    _wire(monkeypatch, series=None)
    monkeypatch.setattr(timeseries, "finished_gpu", outage)
    with pytest.raises(ScopeError) as caught:
        sc.fetch_run(_NoClient(), _Rec(), GPU_SPECS, HOST_SPECS, None, STEP)
    assert "job 41 not collected: 1 Prometheus request(s) failed" in str(caught.value)
    assert "ConnectionError: connection refused" in str(caught.value)
    assert "stays due" in str(caught.value)


def test_a_figure_query_refused_after_the_series_arrived_fails_the_run_too(monkeypatch):
    from sgpu.scope import dcgm
    from sgpu.scope.errors import ScopeError

    def refused(record, specs, client, timeout, gpus_found=None, **kw):
        client.failed("query processing would load too many samples into memory")
        return dcgm.JobGpuData({}, {}, {})

    _wire(monkeypatch, series=_series())
    monkeypatch.setattr(dcgm, "dcgm_for_job", refused)
    with pytest.raises(ScopeError, match="too many samples"):
        sc.fetch_run(_NoClient(), _Rec(), GPU_SPECS, HOST_SPECS, None, STEP)


def test_a_failure_before_this_run_is_not_charged_to_it(monkeypatch):
    client = _NoClient()
    client.failed("an earlier run's error")
    _wire(monkeypatch, series=_series())
    assert sc.fetch_run(client, _Rec(), GPU_SPECS, HOST_SPECS, None, STEP) is not None


def test_a_credential_in_the_failure_is_not_repeated(monkeypatch):
    from sgpu.scope import timeseries
    from sgpu.scope.errors import ScopeError

    def outage(jobids, records, specs, client, timeout, **kw):
        client.failed("InvalidURL: https://alice:hunter2@prom.example.org/api")
        return iter(())

    _wire(monkeypatch, series=None)
    monkeypatch.setattr(timeseries, "finished_gpu", outage)
    with pytest.raises(ScopeError) as caught:
        sc.fetch_run(_NoClient(), _Rec(), GPU_SPECS, HOST_SPECS, None, STEP)
    assert "hunter2" not in str(caught.value)


class _JoinClient(_NoClient):
    def __init__(self, rows):
        self.rows, self.asked = rows, []

    def query(self, query, at, timeout=None):
        self.asked.append(query)
        return self.rows


def _on_cluster(monkeypatch, tmp_path):
    """A run sacct places on cluster "cannon", under the built-in [site] labels."""
    from sgpu.scope import config
    path = tmp_path / "scope.toml"
    path.write_text('[prometheus]\nurl = "https://prometheus.example.org"\n')
    monkeypatch.setattr(config, "_active", config.load_config(str(path)))
    record = _Rec()
    record.cluster = "cannon"
    return record


def _claim(uuid, host):
    return {"metric": {"uuid": uuid, "host": host, "minor_number": "0"}, "value": [END, str(END)]}


def test_a_run_the_cluster_label_hid_fails_instead_of_being_stored_without_samples(
        monkeypatch, tmp_path):
    from sgpu.scope.errors import ScopeError
    record = _on_cluster(monkeypatch, tmp_path)
    _wire(monkeypatch, series=None)
    client = _JoinClient([_claim("GPU-a", "n1")])
    with pytest.raises(ScopeError) as caught:
        sc.fetch_run(client, record, GPU_SPECS, HOST_SPECS, None, STEP)
    assert client.asked == ["max_over_time(timestamp(nvidia_gpu_jobId{} == 41)[300s:])"]
    message = str(caught.value)
    assert "job 41 not collected" in message and "none with slurm_cluster='cannon'" in message
    assert "[site] cluster_label" in message and "stays due" in message


def test_a_run_the_join_names_on_none_of_its_nodes_is_still_one_without_samples(
        monkeypatch, tmp_path):
    record = _on_cluster(monkeypatch, tmp_path)
    _wire(monkeypatch, series=None)
    for rows in ([], [_claim("GPU-z", "z9")]):
        client = _JoinClient(rows)
        assert sc.fetch_run(client, record, GPU_SPECS, HOST_SPECS, None, STEP) is None
        assert len(client.asked) == 1
    record.nodelist = ""
    client = _JoinClient([_claim("GPU-a", "n1")])
    assert sc.fetch_run(client, record, GPU_SPECS, HOST_SPECS, None, STEP) is None
    assert client.asked == [], "a run with no node to compare against is not called hidden"


def test_the_fetch_reuses_the_cards_scope_already_discovered(monkeypatch):
    seen = {}
    _wire(monkeypatch, series=_series(), seen=seen)
    sc.fetch_run(_NoClient(), _Rec(), GPU_SPECS, HOST_SPECS, None, STEP)
    assert seen["gpus_found"], "discovery was repeated instead of reused"
    assert seen["gpus_found"][0]["uuid"] == "GPU-a"
    assert seen["gpus_found"][0]["node"] == "n1"


def test_the_fetch_asks_for_the_host_half_in_the_same_call(monkeypatch):
    seen = {}
    _wire(monkeypatch, series=_series(), seen=seen)
    sc.fetch_run(_NoClient(), _Rec(), GPU_SPECS, HOST_SPECS, None, STEP)
    assert seen["with_host"] is True


def test_the_stored_figures_are_the_ones_scope_returned(monkeypatch):
    from sgpu.scope.dcgm import JobGpuData
    _wire(monkeypatch, series=_series(),
          summary=JobGpuData({"SM_ACT%": 77.5}, {("n1", "0"): {"SM_ACT%": 77.5}}, {}))
    got = sc.fetch_run(_NoClient(), _Rec(), GPU_SPECS, HOST_SPECS, None, STEP)
    figures = {(f.level, f.unit): f.value for f in got.figures if f.metric == "smact"}
    assert figures[("job", "")] == pytest.approx(77.5)
    assert figures[("gpu", "n1/0")] == pytest.approx(77.5)


def test_the_run_carries_its_cards_and_capacities(monkeypatch):
    _wire(monkeypatch, series=_series(),
          host={"n1": {"cpus": 4, "total_memory": 512, "total_time": 9.5}})
    got = sc.fetch_run(_NoClient(), _Rec(), GPU_SPECS, HOST_SPECS, None, STEP)
    assert [c.uuid for c in got.cards] == ["GPU-a"]
    assert got.cards[0].model == "NVIDIA H200"
    assert [(n.node, n.cpus) for n in got.nodes] == [("n1", 4)]
    assert got.step == STEP


def test_a_mig_card_is_recorded_as_one(monkeypatch):
    _wire(monkeypatch, series=_series(gpu={"GPU-m": {START: {"SM_ACT%": 1.0}}}))
    from sgpu.scope.timeseries import JobSeries

    def one(jobids, records, specs, client, timeout, **kw):
        return iter([JobSeries(jobid="41", user="alice",
                               gpus={"GPU-m": ("n1", "3.1", "NVIDIA A100")},
                               gpu={"GPU-m": {START: {"SM_ACT%": 1.0}}}, host={})])

    from sgpu.scope import timeseries
    monkeypatch.setattr(timeseries, "finished_gpu", one)
    got = sc.fetch_run(_NoClient(), _Rec(), GPU_SPECS, HOST_SPECS, None, STEP)
    assert got.cards[0].mig is True and got.cards[0].minor == "3.1"


def test_the_run_is_fetched_and_stored_at_the_archives_step_not_the_scrape_interval(
        monkeypatch):
    seen = {}
    _wire(monkeypatch, seen=seen, series=_series(gpu={"GPU-a": {
        START: {"SM_ACT%": 10.0}, START + 60: {"SM_ACT%": 15.0},
        START + 120: {"SM_ACT%": 20.0}}}))
    got = sc.fetch_run(_NoClient(), _Rec(), GPU_SPECS, HOST_SPECS, None, 120)
    assert seen["step"] == 120, "the samples were asked for at the scrape interval"
    assert got.step == 120
    [frag] = got.fragments
    assert frag.first_stamp == START
    assert frag.values[:2] == [10.0, 20.0] and len(frag.values) == 3, frag.values


def test_a_run_longer_than_ten_thousand_steps_is_stored_at_a_coarser_step(monkeypatch):
    seen = {}
    _wire(monkeypatch, seen=seen, series=_series())
    long_run = _Rec(end=START + 1_000_000)
    got = sc.fetch_run(_NoClient(), long_run, GPU_SPECS, HOST_SPECS, None, STEP)
    assert seen["step"] == got.step == 1_000_000 // 10_000 + 1
    assert sc.run_grid(long_run, STEP) == (START, got.step)


class _Asked:
    """A client that answers its instant queries from ``answers`` in turn and records them."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def query(self, query, at, timeout=None):
        self.asked.append((query, at))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


SAMPLE_AT_START = [{"metric": {}, "value": [START, "8"]}]


def test_a_run_is_held_when_its_clusters_join_has_a_sample_at_its_start():
    from sgpu.scope import config
    record = _Rec()
    record.cluster = "odyssey"
    client = _Asked(SAMPLE_AT_START)
    assert sc.window_held(client, record, None) is True
    assert client.asked == [("count(%s{%s})" % (config.gpu_join(),
                                                 config.cluster_matcher("odyssey")), START)]


def test_a_run_is_not_held_when_its_join_has_no_sample_at_its_start():
    assert sc.window_held(_Asked([]), _Rec(), None) is False


def test_the_job_label_series_shows_a_run_held_too(monkeypatch):
    from sgpu.scope import config
    monkeypatch.setattr(config, "gpu_job_label", lambda: "hpc_job")
    client = _Asked([], SAMPLE_AT_START)
    assert sc.window_held(client, _Rec(), None) is True
    assert [query for query, _at in client.asked] == [
        "count(%s{})" % config.gpu_join(), "count(%s)" % config.gpu_job_label_series()]


def test_a_failed_retention_check_raises_so_the_run_stays_due():
    from sgpu.scope.errors import ScopeError
    with pytest.raises(ScopeError) as caught:
        sc.window_held(_Asked(ConnectionRefusedError("refused")), _Rec(), None)
    assert "job 41 not collected" in str(caught.value) and "stays due" in str(caught.value)
