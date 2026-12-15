import io
import re

import pytest

from sgpu.scope import config as config_module
from sgpu.scope import dcgm, probe
from sgpu.scope.config import redact_url
from sgpu.scope.slurm import JobRecord
from tests.digits import isdigit_spellings


def test_nvml_and_dcgm_are_split_by_which_uuid_label_they_use():
    assert probe.family_of("nvidia_gpu_duty_cycle") == "nvml"
    assert probe.family_of("DCGM_FI_DEV_GPU_UTIL") == "dcgm"
    assert probe.catalog()["nvidia_gpu_duty_cycle"][0] == "nvml"
    assert probe.catalog()["DCGM_FI_PROF_SM_ACTIVE"][0] == "dcgm"


def test_redact_url_strips_an_embedded_credential():
    assert redact_url("https://123456:glc_secrettoken@prom.grafana.net/api/prom") == (
        "https://***@prom.grafana.net/api/prom")


def test_redact_url_keeps_host_and_path_because_that_is_the_diagnostic():
    out = redact_url("https://user:pw@example.org:9090/api/v1/prom")
    assert "example.org:9090" in out and "/api/v1/prom" in out and "pw" not in out


@pytest.mark.parametrize("url", [
    "http://localhost:9090",
    "https://prom.internal/api/prom",
    "not-a-url",
    "",
])
def test_redact_url_leaves_a_credential_free_url_alone(url):
    assert redact_url(url) == url


@pytest.mark.parametrize("url,shown", [
    ("https://alice:part/sgpu-sentinel@prom.example.org/api/prom",
     "https://***@prom.example.org/api/prom"),
    ("https://alice:p@sgpu-sentinel@prom.example.org", "https://***@prom.example.org"),
    ("https://alice:sgpu-sentinel%2F%40%3A%25@prom.example.org", "https://***@prom.example.org"),
    ("alice:part/sgpu-sentinel@prom.example.org/api", "***@prom.example.org/api"),
    ("sgpu-sentinel@prom.example.org", "***@prom.example.org"),
])
def test_redact_url_hides_a_credential_with_reserved_characters_whole(url, shown):
    assert redact_url(url) == shown


def test_an_unreachable_endpoint_does_not_print_the_credential(monkeypatch):
    secret = "glc_sentinelprobetoken"

    class FailingClient:
        url = "https://123456:%s@prom.grafana.net/api/prom" % secret
        sampling_period = 60

        def query(self, query, at, timeout=None):
            raise RuntimeError("401 Client Error: Unauthorized for url: %s/api/v1/query"
                               % self.url)

    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: FailingClient())
    out = io.StringIO()
    probe.check_prometheus(out, object(), 30)
    assert secret not in out.getvalue()
    assert "unreachable" in out.getvalue()


def test_the_endpoint_is_redacted_in_the_report(monkeypatch):
    secret = "glc_averysecrettoken"

    class FakeClient:
        url = "https://123456:%s@prom.grafana.net/api/prom" % secret
        sampling_period = 60

        def query(self, query, at, timeout=None):
            return [{"metric": {}, "value": [at, "1"]}]

    monkeypatch.setattr(probe, "_flavor", lambda client, timeout: "Grafana Mimir")
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: FakeClient())
    out = io.StringIO()
    probe.check_prometheus(out, object(), 30)
    assert secret not in out.getvalue()
    assert "***@prom.grafana.net/api/prom" in out.getvalue()


class LadderClient:
    url = "http://prom"
    sampling_period = 60

    def __init__(self, depth_days, gaps=(), now=1_700_000_000):
        self.depth_days = depth_days
        self.gaps = set(gaps)
        self.now = now
        self.asked = []

    def query(self, query, at, timeout=None):
        age = round((self.now - at) / 86400)
        self.asked.append(age)
        if age in self.gaps or age > self.depth_days:
            return []
        return [{"metric": {}, "value": [at, "1"]}]


def test_probe_retention_reports_the_deepest_age_that_answered(monkeypatch):
    client = LadderClient(depth_days=200)
    monkeypatch.setattr(probe.time, "time", lambda: client.now)
    assert probe.probe_retention(client, None) == probe.Retention(180)


def test_probe_retention_stops_at_the_first_hit(monkeypatch):
    client = LadderClient(depth_days=200)
    monkeypatch.setattr(probe.time, "time", lambda: client.now)
    probe.probe_retention(client, None)
    assert client.asked == [730, 365, 180]


def test_a_gap_yields_a_conservative_answer_not_a_wrong_one(monkeypatch):
    client = LadderClient(depth_days=200, gaps={180})
    monkeypatch.setattr(probe.time, "time", lambda: client.now)
    assert probe.probe_retention(client, None) == probe.Retention(90)


def test_probe_retention_returns_none_when_nothing_answers(monkeypatch):
    client = LadderClient(depth_days=-1)
    monkeypatch.setattr(probe.time, "time", lambda: client.now)
    assert probe.probe_retention(client, None) == probe.Retention(None)


class _Boom(LadderClient):
    def __init__(self, depth_days, failing):
        super().__init__(depth_days)
        self.failing = set(failing)

    def query(self, query, at, timeout=None):
        if round((self.now - at) / 86400) in self.failing:
            raise RuntimeError("upstream timeout")
        return super().query(query, at, timeout)


def test_a_failed_retention_query_leaves_the_older_ages_unknown_not_empty(monkeypatch):
    client = _Boom(200, failing={365})
    monkeypatch.setattr(probe.time, "time", lambda: client.now)
    found = probe.probe_retention(client, None)
    assert found == probe.Retention(180, probe.Unanswered("upstream timeout", "365d retention"))
    assert probe._reach(found) == ("data found as far back as 180d; older data unknown, "
                                   "because the 365d retention query failed (upstream timeout)")


def test_a_retention_whose_queries_all_failed_is_unknown_not_under_a_day(monkeypatch):
    client = _Boom(200, failing=probe.RETENTION_LADDER_DAYS)
    monkeypatch.setattr(probe.time, "time", lambda: client.now)
    reach = probe._reach(probe.probe_retention(client, None))
    assert reach == ("how far back data goes is unknown, because the 730d retention query "
                     "failed (upstream timeout)")
    assert "nothing older than 1d" not in reach


SAMPLE = [
    ("101", "cpu=8,mem=64G", ""),
    ("102", "cpu=8,gres/gpu:nvidia_h200=1,gres/gpu=1,mem=64G", "JS1:abc"),
    ("103", "cpu=4,gres/gpu=2", "JS1:def"),
]


def test_check_jobstats_counts_the_summaries_present():
    out = io.StringIO()
    assert probe.check_jobstats(out, SAMPLE) is True
    assert "2 of 3" in out.getvalue()


def test_check_jobstats_says_so_when_a_site_has_none():
    out = io.StringIO()
    assert probe.check_jobstats(out, [("101", "cpu=8", "")]) is False
    text = out.getvalue()
    assert probe.ABSENT in text and "Prometheus" in text


def test_check_jobstats_distinguishes_sacct_failing_from_a_quiet_cluster():
    unavailable, quiet = io.StringIO(), io.StringIO()
    probe.check_jobstats(unavailable, None)
    probe.check_jobstats(quiet, [])
    assert "could not query sacct" in unavailable.getvalue()
    assert "no finished jobs" in quiet.getvalue()


class TomlClient:
    url = "http://prom"
    sampling_period = 60

    def __init__(self, by_family):
        self.by_family = by_family

    def query(self, query, at, timeout=None):
        if "jobId" in query:
            return [{"metric": {"uuid": "GPU-1", "host": "n1:9400",
                                "minor_number": "0", "name": "NVIDIA A100"}}]
        for family, key in (("cgroup", "jobid="), ("nvml", "uuid=~"), ("dcgm", "UUID=~")):
            if key in query:
                return [{"metric": {"__name__": s}, "value": [at, "1"]}
                        for s in self.by_family.get(family, ())]
        return []


def _emit(by_family, record):
    out, notes = io.StringIO(), io.StringIO()
    probe.emit_toml(out, TomlClient(by_family), record.jobid, None,
                    [(record.jobid, "gres/gpu=1", "JS1:x")], notes=notes)
    return out.getvalue(), notes.getvalue()


def _emit_none():
    out, notes = io.StringIO(), io.StringIO()
    assert probe.emit_toml(out, TomlClient({}), None, None, [], notes=notes) == 1
    return out.getvalue(), notes.getvalue()


def test_a_builtin_is_named_on_stderr_and_not_written(gpu_record, monkeypatch):
    monkeypatch.setattr("sgpu.scope.slurm.fetch", lambda ids, t: {gpu_record.jobid: gpu_record})
    text, notes = _emit({"dcgm": ["DCGM_FI_PROF_SM_ACTIVE"]}, gpu_record)
    assert "[metrics.dcgm.sm_act]" not in text
    assert "dcgm: already named, so not written: dcgm-sm_act" in notes
    assert "nothing to write" in notes


def test_an_uncatalogued_series_is_emitted_live(gpu_record, monkeypatch):
    monkeypatch.setattr("sgpu.scope.slurm.fetch", lambda ids, t: {gpu_record.jobid: gpu_record})
    text, _notes = _emit({"dcgm": ["DCGM_FI_DEV_XID_ERRORS"]}, gpu_record)
    assert text.startswith("[metrics.dcgm.xid_errors]\n")
    assert 'query  = "DCGM_FI_DEV_XID_ERRORS"' in text


def test_the_table_key_is_the_short_name_without_the_family(gpu_record, monkeypatch):
    monkeypatch.setattr("sgpu.scope.slurm.fetch", lambda ids, t: {gpu_record.jobid: gpu_record})
    text, _notes = _emit({"dcgm": ["DCGM_FI_DEV_XID_ERRORS"]}, gpu_record)
    assert "[metrics.dcgm.xid_errors]" in text and "[metrics.dcgm.dcgm-xid_errors]" not in text


def test_a_cgroup_count_is_not_given_an_invented_denominator(gpu_record, monkeypatch):
    monkeypatch.setattr("sgpu.scope.slurm.fetch", lambda ids, t: {gpu_record.jobid: gpu_record})
    text, notes = _emit({"cgroup": ["cgroup_memory_fail_count"]}, gpu_record)
    assert "cgroup_memory_fail_count: not written" in notes and "a count has none" in notes
    assert text == ""


@pytest.mark.parametrize("raw,kind,denom", [
    ("cgroup_cpu_user_seconds", "rate", "cpus"),
    ("cgroup_memsw_used_bytes", "gauge", "total_memory"),
])
def test_a_cgroup_shape_is_inferred_from_the_suffix(raw, kind, denom):
    assert probe._cgroup_fields(raw) == (kind, denom)


def test_a_cgroup_count_has_no_shape():
    assert probe._cgroup_fields("cgroup_memory_fail_count") is None


@pytest.mark.parametrize("raw,scale", [
    ("DCGM_FI_PROF_SM_ACTIVE", 100),
    ("DCGM_FI_DEV_GPU_UTIL", 1),
])
def test_a_gpu_scale_is_inferred_where_it_is_reliable(raw, scale):
    assert probe._gpu_scale(raw)[0] == scale


def test_an_unfamiliar_gpu_metric_says_to_check_its_units(gpu_record, monkeypatch):
    assert probe._gpu_scale("DCGM_FI_DEV_ROW_REMAP_FAILURE") == (1, True)
    monkeypatch.setattr("sgpu.scope.slurm.fetch", lambda ids, t: {gpu_record.jobid: gpu_record})
    text, notes = _emit({"dcgm": ["DCGM_FI_DEV_XID_ERRORS"]}, gpu_record)
    assert "scale  = 1\n" in text
    assert "DCGM_FI_DEV_XID_ERRORS: scale = 1 is a guess; check its raw units" in notes


def test_structural_series_are_listed_but_not_offered_as_metrics(gpu_record, monkeypatch):
    monkeypatch.setattr("sgpu.scope.slurm.fetch", lambda ids, t: {gpu_record.jobid: gpu_record})
    text, notes = _emit({"cgroup": ["cgroup_cpus", "cgroup_memory_rss_bytes"]}, gpu_record)
    assert "cgroup_cpus: not a metric (denominator for the CPU percentages)" in notes
    assert "[metrics.cgroup.cpus]" not in text


def test_the_other_sources_are_reference_only(gpu_record, monkeypatch):
    monkeypatch.setattr("sgpu.scope.slurm.fetch", lambda ids, t: {gpu_record.jobid: gpu_record})
    text, notes = _emit({"cgroup": ["cgroup_memory_rss_bytes"]}, gpu_record)
    assert "slurm-* and jobstats-*" in notes and "docs/scope/admin.md" in notes
    assert "[metrics.slurm" not in text


@pytest.mark.usefixtures("hermetic_config")
def test_the_output_is_a_loadable_config(gpu_record, monkeypatch, tmp_path):
    monkeypatch.setattr("sgpu.scope.slurm.fetch", lambda ids, t: {gpu_record.jobid: gpu_record})
    text, _notes = _emit({"cgroup": ["cgroup_memory_rss_bytes", "cgroup_memsw_used_bytes"],
                          "dcgm": ["DCGM_FI_PROF_SM_ACTIVE", "DCGM_FI_DEV_XID_ERRORS"]},
                         gpu_record)
    path = tmp_path / "generated.toml"
    path.write_text(text)
    config_module.set_config(config_module.load_config(str(path)))
    assert dcgm.spec_named("xid_errors").metric == "DCGM_FI_DEV_XID_ERRORS"
    from sgpu.scope import cpu
    assert cpu.spec_named("memsw_used_bytes").denom == "total_memory"
    assert len([s for s in dcgm.catalog().metrics if s.key == "smact"]) == 1


def test_no_job_to_probe_names_the_form_that_takes_one_on_stderr():
    text, notes = _emit_none()
    assert text == ""
    assert "sgpu scope probe --toml JOBID" in notes


class _RawSampleClient:
    sampling_period = 60

    def query(self, query, at, timeout=None):
        if not query.endswith("[10m]"):
            return []
        return [{"metric": {}, "values": [[1000 + 30 * i, "1"] for i in range(20)]}]

    def query_range(self, query, start, end, step, timeout=None):
        return [{"metric": {}, "values": [[start + step * i, "1"] for i in range(20)]}]


def test_detect_scrape_reads_raw_samples_not_the_step():
    assert probe.detect_scrape(_RawSampleClient(), 30) == 30


def test_detect_scrape_ignores_a_long_gap_from_a_restart():
    class Client(_RawSampleClient):
        def query(self, query, at, timeout=None):
            if not query.endswith("[10m]"):
                return []
            stamps = [0, 60, 120, 900, 960, 1020, 1080]
            return [{"metric": {}, "values": [[t, "1"] for t in stamps]}]

    assert probe.detect_scrape(Client(), 30) == 60


def test_detect_scrape_returns_none_when_nothing_answers():
    class Silent:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            return []

    assert probe.detect_scrape(Silent(), 30) is None


def _floor_client(idle, busy):
    class Client:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            wanted = idle if "0.9" in query else busy
            return [{"metric": {"modelName": m}, "value": [at, str(v)]}
                    for m, v in wanted.items()]
    return Client()


def test_power_floors_put_the_floor_between_the_two_populations():
    floors = probe.measure_power_floors(_floor_client({"H200": 114.0}, {"H200": 253.0}), 30)
    value, why = floors["H200"]
    assert value == 180
    assert "idle p90 114 W, busy p10 253 W" in why


def test_power_floors_omit_a_model_whose_populations_overlap():
    floors = probe.measure_power_floors(_floor_client({"A100": 97.0}, {"A100": 96.0}), 30)
    value, why = floors["A100"]
    assert value is None
    assert "overlap" in why and "97 W" in why and "96 W" in why


def test_power_floors_fall_back_to_a_margin_above_idle_when_nothing_was_busy():
    floors = probe.measure_power_floors(_floor_client({"V100": 31.0}, {}), 30)
    value, why = floors["V100"]
    assert value == 40
    assert "no busy samples" in why


class _InitClient:
    url = "http://prom:9090/api/v1"
    sampling_period = 60

    def query(self, query, at, timeout=None):
        if query.endswith("[10m]"):
            return [{"metric": {}, "values": [[t, "1"] for t in range(0, 600, 30)]}]
        if "quantile" in query:
            watts = 40.0 if "0.9" in query else 200.0
            return [{"metric": {"modelName": "Tesla V100"}, "value": [at, str(watts)]}]
        if "count by" in query:
            label = query.split("(", 1)[1].split(")", 1)[0]
            return [{"metric": {label: "n1"}, "value": [at, "1"]}]
        return [{"metric": {}, "value": [at, "1"]}]


def _init_output(monkeypatch, client=None):
    monkeypatch.setattr(probe, "_scontrol_config", lambda t: {"ClusterName": "testbed"})
    monkeypatch.setattr(probe, "probe_series", lambda *a, **k: None)
    out, notes = io.StringIO(), io.StringIO()
    probe.emit_config(out, client or _InitClient(), config_module.get_config(), 30,
                      notes=notes)
    return out.getvalue(), notes.getvalue()


def _init_text(monkeypatch):
    return _init_output(monkeypatch)[0]


@pytest.mark.usefixtures("hermetic_config")
def test_init_emits_only_detected_values(monkeypatch):
    text, notes = _init_output(monkeypatch)
    assert "[thresholds" not in text
    assert "sampling_period = 30" in text
    assert 'host_label   = "host"' in text
    assert "testbed" in notes and "testbed" not in text


@pytest.mark.usefixtures("hermetic_config")
def test_init_never_writes_the_endpoint(monkeypatch):
    text = _init_text(monkeypatch)
    assert "prom:9090" not in text
    assert "url" not in config_module._toml.loads(text)["prometheus"]


@pytest.mark.usefixtures("hermetic_config")
def test_init_parses_as_toml(monkeypatch):
    data = config_module._toml.loads(_init_text(monkeypatch))
    assert set(data) == {"prometheus", "site", "metrics", "eff"}
    assert data["eff"]["floor"]["power"]["Tesla V100"] == 120


class _SingleClusterClient(_InitClient):
    """The join series answer, but none carries a slurm_cluster label."""

    def query(self, query, at, timeout=None):
        if query == "count by (slurm_cluster) (nvidia_gpu_jobId)":
            return [{"metric": {}, "value": [at, "8"]}]
        return super().query(query, at, timeout)


class _FailingClusterClient(_InitClient):
    def query(self, query, at, timeout=None):
        if query.startswith("count by (slurm_cluster)"):
            raise RuntimeError("timeout")
        return super().query(query, at, timeout)


@pytest.mark.usefixtures("hermetic_config")
def test_init_writes_the_cluster_label_the_join_carries(monkeypatch):
    text, notes = _init_output(monkeypatch)
    assert config_module._toml.loads(text)["site"]["cluster_label"] == "slurm_cluster"
    assert "cluster_label" not in notes


@pytest.mark.usefixtures("hermetic_config")
def test_init_drops_the_cluster_filter_when_the_join_carries_no_cluster_label(monkeypatch):
    text, notes = _init_output(monkeypatch, _SingleClusterClient())
    assert config_module._toml.loads(text)["site"]["cluster_label"] == ""
    assert ('[site] cluster_label = "": the nvidia_gpu_jobId series carry no slurm_cluster '
            "label") in notes


@pytest.mark.usefixtures("hermetic_config")
@pytest.mark.parametrize("kind, why", [
    ("query-failed", "the query for a slurm_cluster label on nvidia_gpu_jobId failed"),
    ("no-join", "the job-to-GPU join did not answer"),
])
def test_init_leaves_the_cluster_label_out_when_nothing_was_measured(monkeypatch, kind, why):
    client = {"query-failed": _FailingClusterClient, "no-join": _SilentClient}[kind]()
    text, notes = _init_output(monkeypatch, client)
    assert "cluster_label" not in text
    assert "[site] cluster_label: not measured, because %s" % why in notes


@pytest.mark.usefixtures("hermetic_config")
def test_init_gives_the_evidence_for_a_floor_on_stderr(monkeypatch):
    text, notes = _init_output(monkeypatch)
    assert '"Tesla V100" = 120' in text
    assert '[eff.floor.power] "Tesla V100" = 120: idle p90 40 W, busy p10 200 W' in notes


class _SilentClient:
    url = "http://prom:9090/api/v1"
    sampling_period = 60

    def query(self, query, at, timeout=None):
        return []

    def query_range(self, query, start, end, step, timeout=None):
        return []


def _generated_configuration(monkeypatch, gpu_record):
    """Every configuration text sgpu scope generates, by name, from fakes that cover each branch."""
    monkeypatch.setattr("sgpu.scope.slurm.fetch", lambda ids, t: {gpu_record.jobid: gpu_record})
    tables, _notes = _emit({"cgroup": ["cgroup_cpus", "cgroup_memory_fail_count",
                                       "cgroup_memsw_used_bytes"],
                            "dcgm": ["DCGM_FI_PROF_SM_ACTIVE", "DCGM_FI_DEV_XID_ERRORS",
                                     "DCGM_FI_PROF_PIPE_FP64_ACTIVE"]}, gpu_record)
    none, _notes = _emit_none()
    detected, _notes = _init_output(monkeypatch)
    undetected, _notes = _init_output(monkeypatch, _SilentClient())
    guide = io.StringIO()
    probe._print_config_guide(guide)
    return {"probe --init": detected, "probe --init, nothing detected": undetected,
            "probe --toml": tables, "probe --toml, no job": none,
            "config --example": config_module.example_config_text(),
            "probe --metrics guide": guide.getvalue()}


@pytest.mark.usefixtures("hermetic_config")
def test_no_generated_configuration_carries_a_comment(monkeypatch, gpu_record):
    from tests.release_tools import load
    check_comments = load("check_comments")
    generated = _generated_configuration(monkeypatch, gpu_record)
    for name, text in generated.items():
        lines = list(enumerate(text.splitlines(), 1))
        assert check_comments.hash_comments(lines) == [], name
        if name != "probe --metrics guide":
            config_module._toml.loads(text)
    assert "[metrics.dcgm.xid_errors]" in generated["probe --toml"]
    assert generated["probe --toml, no job"] == ""


@pytest.mark.usefixtures("hermetic_config")
def test_init_refuses_to_overwrite_an_existing_config(tmp_path,
                                                     monkeypatch):
    monkeypatch.setattr(probe, "_scontrol_config", lambda t: {})
    monkeypatch.setattr(probe, "probe_series", lambda *a, **k: None)
    path = tmp_path / "c.toml"
    path.write_text("# hand-tuned, do not lose\n")

    out, notes = io.StringIO(), io.StringIO()
    status = probe.write_config(out, notes, _InitClient(), config_module.get_config(),
                                str(path), 30, None, None)
    assert status == 0
    assert path.read_text() == "# hand-tuned, do not lose\n"
    assert "already exists" in notes.getvalue()
    assert "[site]" in out.getvalue()


@pytest.mark.usefixtures("hermetic_config")
def test_init_writes_when_nothing_is_there(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "_scontrol_config", lambda t: {})
    monkeypatch.setattr(probe, "probe_series", lambda *a, **k: None)
    path = tmp_path / "sub" / "c.toml"
    out, notes = io.StringIO(), io.StringIO()
    status = probe.write_config(out, notes, _InitClient(), config_module.get_config(),
                               str(path), 30, None, None)
    assert status == 0 and out.getvalue() == ""
    assert "[site]" in path.read_text()
    assert "wrote" in notes.getvalue()
    assert config_module.load_config(str(path)).site.host_label == "host"


@pytest.mark.parametrize("state,up", [
    ("idle", True), ("mixed", True), ("allocated", True), ("completing", True),
    ("down", False), ("down*", False), ("drained", False), ("drng", False),
    ("maint", False), ("fail", False), ("unknown", False),
])
def test_only_nodes_that_could_report_are_counted(state, up):
    assert probe._is_up(state) is up


def test_every_source_is_reported_not_just_the_winner():
    by_family = probe._coverage_series()
    assert set(by_family) >= {"cgroup", "nvml", "dcgm"}
    gpu_families = {f for f, rows in by_family.items()
                    if any(col == "GPU%" for _s, col, _serving in rows)}
    assert gpu_families == {"nvml", "dcgm"}
    assert "slurm" not in by_family
    assert all(series for rows in by_family.values() for series, _c, _s in rows)


def test_exactly_one_source_is_marked_serving_per_column():
    by_family = probe._coverage_series()
    serving = {}
    for family, rows in by_family.items():
        for _series, column, is_serving in rows:
            if is_serving:
                serving.setdefault(column, []).append(family)
    assert serving, "nothing marked serving"
    for column, families in serving.items():
        assert len(families) == 1, (column, families)
    assert serving["CPU%"] == ["cgroup"]


def _coverage_report(monkeypatch, sinfo_lines, hosts_by_series, join=None):
    monkeypatch.setattr(probe, "run_capture",
                        lambda *a, **k: "\n".join(sinfo_lines) + "\n")
    if join is None:
        join = {h: [1] for h in hosts_by_series.get("nvidia_gpu", ())}

    class Client:
        def query(self, query, at, timeout=None):
            if "jobId" in query:
                return [{"metric": {"host": h}, "value": [at, str(j)]}
                        for h, jobs in join.items() for j in jobs]
            for series, hosts in hosts_by_series.items():
                if series in query:
                    return [{"metric": {"host": h}} for h in hosts]
            return []

    out = io.StringIO()
    probe.report_column_coverage(out, Client(), None, "somepart")
    return out.getvalue()


def test_a_node_up_and_missing_a_series_is_named_with_its_state(monkeypatch):
    text = _coverage_report(
        monkeypatch,
        ["good mixed gpu:a100:4", "bad mixed gpu:a100:4", "dead down* gpu:a100:4"],
        {"DCGM_FI": ["good"], "nvidia_gpu": ["good", "bad"],
         "cgroup_": ["good", "bad"]})
    assert "bad" in text and "(mixed)" in text
    assert "no dcgm" in text
    assert "dead" not in text
    assert "1 down/drained, not counted" in text


def test_gpu_columns_are_not_reported_missing_on_cpu_only_nodes(monkeypatch):
    text = _coverage_report(
        monkeypatch, ["c1 mixed (null)", "c2 idle (null)"],
        {"cgroup_": ["c1", "c2"]})
    assert "no GPU nodes" in text
    assert "every serving series covers every node that is up" in text


@pytest.mark.parametrize("gres,is_mig", [
    ("gpu:nvidia_a100_3g.20gb:8", True),
    ("gpu:nvidia_a100_1g.5gb:56", True),
    ("gpu:nvidia_a100-sxm4-40gb:4", False),
    ("gpu:nvidia_h100_80gb_hbm3:4", False),
    ("(null)", False),
])
def test_mig_is_recognised_from_the_gres_profile(gres, is_mig):
    assert bool(probe._MIG_GRES.search(gres)) is is_mig


def test_mig_excuses_only_the_whole_device_column(monkeypatch):
    only_gpu = _coverage_report(
        monkeypatch, ["m1 mixed gpu:nvidia_a100_3g.20gb:8"],
        {"DCGM_FI_PROF": ["m1"], "DCGM_FI_DEV_POWER": ["m1"],
         "nvidia_gpu_memory": ["m1"], "cgroup_": ["m1"]})
    assert "nothing unexplained" in only_gpu
    assert "have no GPU%: MIG partitions the card" in only_gpu

    also_profiling = _coverage_report(
        monkeypatch, ["m1 mixed gpu:nvidia_a100_3g.20gb:8"],
        {"nvidia_gpu_memory": ["m1"], "cgroup_": ["m1"]})
    assert "1 node(s) with an unexplained gap" in also_profiling
    assert "SM_ACT%" in also_profiling


def test_each_gap_is_explained_on_its_own_terms(monkeypatch):
    text = _coverage_report(
        monkeypatch, ["m1 idle gpu:nvidia_a100_3g.20gb:8"],
        {"DCGM_FI_PROF": ["m1"], "DCGM_FI_DEV_POWER": ["m1"],
         "nvidia_gpu_memory": ["m1"]})
    assert "nothing unexplained" in text
    assert "have no GPU%: MIG partitions the card" in text
    assert "no job is running" in text


@pytest.mark.parametrize("state", ["idle", "reserved", "planned"])
def test_a_node_with_no_job_is_not_faulted_for_missing_cgroup(monkeypatch, state):
    text = _coverage_report(monkeypatch, ["n1 %s gpu:a100:4" % state],
                            {"DCGM_FI": ["n1"], "nvidia_gpu": ["n1"]})
    assert "no job is running, and cgroup series exist per running job" in text
    assert "nothing unexplained" in text


@pytest.mark.parametrize("state", ["mixed", "allocated", "completing"])
def test_a_node_running_jobs_is_faulted_for_missing_cgroup(monkeypatch, state):
    text = _coverage_report(monkeypatch, ["n1 %s gpu:a100:4" % state],
                            {"DCGM_FI": ["n1"], "nvidia_gpu": ["n1"]})
    assert "1 node(s) with an unexplained gap" in text
    assert "no job is running" not in text


def test_a_real_fault_is_not_buried_by_explained_absences(monkeypatch):
    text = _coverage_report(
        monkeypatch,
        ["bad mixed gpu:a100:4"] + ["r%d reserved gpu:a100:4" % i for i in range(6)],
        {"nvidia_gpu": ["bad"] + ["r%d" % i for i in range(6)],
         "DCGM_FI": ["r%d" % i for i in range(6)],
         "cgroup_": ["bad"]})
    fault_line = text.index("no dcgm")
    assert fault_line < text.index("no job is running")
    assert "1 node(s) with an unexplained gap" in text


def _coverage_with_a_failure(monkeypatch, sinfo_lines, hosts_by_series, failing):
    monkeypatch.setattr(probe, "run_capture",
                        lambda *a, **k: "\n".join(sinfo_lines) + "\n")

    class Client:
        def query(self, query, at, timeout=None):
            if query in (failing, "count by (host) (%s)" % failing):
                raise RuntimeError("timeout")
            if "jobId" in query:
                return [{"metric": {"host": h}, "value": [at, "1"]}
                        for h in hosts_by_series.get("nvidia_gpu", ())]
            for series, hosts in hosts_by_series.items():
                if series in query:
                    return [{"metric": {"host": h}} for h in hosts]
            return []

    out = io.StringIO()
    status = probe.report_column_coverage(out, Client(), None, "somepart")
    return status, out.getvalue()


def _coverage_rows(serving: bool) -> list[str]:
    return [series for rows in probe._coverage_series().values()
            for series, _column, is_serving in rows if is_serving is serving]


def test_a_failed_serving_query_leaves_partition_coverage_incomplete(monkeypatch):
    assert "DCGM_FI_PROF_SM_ACTIVE" in _coverage_rows(serving=True)
    status, text = _coverage_with_a_failure(
        monkeypatch, ["n1 mixed gpu:a100:4"],
        {"DCGM_FI": ["n1"], "nvidia_gpu": ["n1"], "cgroup_": ["n1"]},
        "DCGM_FI_PROF_SM_ACTIVE")
    assert "every serving series covers every node that is up" not in text
    assert status == 1
    assert "missing     nothing unexplained among the series that answered" in text
    assert "unknown     coverage is incomplete: 1 required series did not answer" in text
    assert "SM_ACT%        the DCGM_FI_PROF_SM_ACTIVE query failed (timeout)" in text


def test_a_failed_serving_query_does_not_hide_a_gap_the_others_found(monkeypatch):
    status, text = _coverage_with_a_failure(
        monkeypatch, ["good mixed gpu:a100:4", "bad mixed gpu:a100:4"],
        {"DCGM_FI": ["good"], "nvidia_gpu": ["good", "bad"], "cgroup_": ["good", "bad"]},
        "DCGM_FI_PROF_SM_ACTIVE")
    assert status == 1
    assert "1 node(s) with an unexplained gap" in text
    assert "coverage is incomplete: 1 required series did not answer" in text
    assert text.index("unexplained gap") < text.index("coverage is incomplete")


def test_a_failed_query_of_a_series_serving_no_column_keeps_the_all_clear(monkeypatch):
    status, text = _coverage_with_a_failure(
        monkeypatch, ["n1 mixed gpu:a100:4"],
        {"DCGM_FI": ["n1"], "nvidia_gpu": ["n1"], "cgroup_": ["n1"]},
        _coverage_rows(serving=False)[0])
    assert status == 0
    assert "query failed" in text
    assert "every serving series covers every node that is up" in text
    assert "coverage is incomplete" not in text


ALL_UP = {"DCGM_FI": ["n1"], "nvidia_gpu": ["n1"], "cgroup_": ["n1"]}


def test_a_failed_join_query_leaves_partition_coverage_incomplete(monkeypatch):
    status, text = _coverage_with_a_failure(monkeypatch, ["n1 mixed gpu:a100:4"], ALL_UP,
                                            "nvidia_gpu_jobId")
    assert "every serving series covers every node that is up" not in text
    assert status == 1
    assert "FAIL nvidia_gpu_jobId" in text and "could not be queried" in text
    assert "job->card join the nvidia_gpu_jobId query failed (timeout)" in text


@pytest.fixture
def hpc_job_label(monkeypatch):
    monkeypatch.setattr("sgpu.scope.config.gpu_job_label", lambda: "hpc_job")
    monkeypatch.setattr("sgpu.scope.config.gpu_job_label_series",
                        lambda: "DCGM_FI_PROF_SM_ACTIVE")


@pytest.mark.usefixtures("hpc_job_label")
def test_an_unanswered_configured_job_label_leaves_coverage_incomplete(monkeypatch):
    status, text = _coverage_with_a_failure(monkeypatch, ["n1 mixed gpu:a100:4"], ALL_UP,
                                            'DCGM_FI_PROF_SM_ACTIVE{hpc_job!=""}')
    assert "every serving series covers every node that is up" not in text
    assert status == 1
    assert ("2nd job join   configured ([site] gpu_job_label); unknown, because the hpc_job "
            "label query failed (timeout)") in text
    assert "2nd job join   the hpc_job label query failed (timeout)" in text


@pytest.mark.usefixtures("hpc_job_label")
def test_an_answered_configured_job_label_shows_the_hosts_it_covers(monkeypatch):
    status, text = _coverage_with_a_failure(monkeypatch, ["n1 mixed gpu:a100:4"], ALL_UP,
                                            "nothing fails")
    assert "2nd job join   1/1, configured ([site] gpu_job_label)" in text
    assert "every serving series covers every node that is up" in text
    assert status == 0


def _join_and_label(join, label_hosts):
    class Client:
        def query(self, query, at, timeout=None):
            if query == "nvidia_gpu_jobId":
                if isinstance(join, Exception):
                    raise join
                return join
            return [{"metric": {"host": h}} for h in label_hosts]

    return Client()


@pytest.mark.usefixtures("hpc_job_label")
def test_an_empty_join_names_the_configured_label_as_the_remaining_mapping():
    out = io.StringIO()
    assert probe.check_gpu_join(out, _join_and_label([], ["n1"]), None, {"n1", "n2"}) == []
    text = out.getvalue()
    assert ("no series at all; the hpc_job label is the remaining job-to-card mapping"
            in text)
    assert "2nd job join   1/2, configured ([site] gpu_job_label)\n" in text
    assert "every GPU column will be blank" not in text


@pytest.mark.usefixtures("hpc_job_label")
def test_an_unreadable_join_names_the_configured_label_as_the_remaining_mapping():
    out = io.StringIO()
    unanswered = probe.check_gpu_join(out, _join_and_label(RuntimeError("timeout"), ["n1"]),
                                      None, {"n1"})
    assert [name for name, _why in unanswered] == ["job->card join"]
    text = out.getvalue()
    assert ("could not be queried; the hpc_job label is the remaining job-to-card mapping"
            in text)
    assert "no job resolves to a card without it" not in text
    assert "2nd job join   1/1, configured ([site] gpu_job_label)\n" in text


@pytest.mark.usefixtures("hpc_job_label")
def test_a_remaining_label_on_no_host_says_every_gpu_column_will_be_blank():
    out = io.StringIO()
    probe.check_gpu_join(out, _join_and_label([], []), None, {"n1", "n2"})
    assert ("FAIL %-34s %-14s 0/2, configured ([site] gpu_job_label); every GPU column will "
            "be blank" % ("DCGM_FI_PROF_SM_ACTI{hpc_job}", "2nd job join")) in out.getvalue()


@pytest.mark.usefixtures("hpc_job_label")
def test_a_stale_join_points_at_the_configured_label_not_at_no_mapping(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 100)], ["500|n1|gres/gpu:1"])
    assert ("jobs newer than that reach their cards only through the hpc_job label; see its "
            "row above") in text
    assert "no other job-to-card mapping" not in text


def test_without_a_label_an_empty_join_still_blanks_every_gpu_column():
    out = io.StringIO()
    probe.check_gpu_join(out, _join_and_label([], []), None, None)
    assert "no series at all; every GPU column will be blank" in out.getvalue()


def test_an_unconfigured_label_probe_that_fails_is_advice_and_keeps_the_all_clear(monkeypatch):
    status, text = _coverage_with_a_failure(monkeypatch, ["n1 mixed gpu:a100:4"], ALL_UP,
                                            'count(DCGM_FI_PROF_SM_ACTIVE{hpc_job!=""})')
    assert "2nd job join   unknown, because the hpc_job label query failed (timeout)" in text
    assert "every serving series covers every node that is up" in text
    assert status == 0


def test_an_unknown_partition_says_how_to_list_them(monkeypatch):
    monkeypatch.setattr(probe, "run_capture", lambda *a, **k: "")
    with pytest.raises(probe.ScopeError) as exc:
        probe.report_column_coverage(io.StringIO(), object(), None, "nope")
    assert "sinfo -o %R" in str(exc.value)


def _join_check(monkeypatch, join_rows, squeue_lines, scope=None, full=False,
                sacct="COMPLETED|2026-08-04T14:37:04"):
    def capture(cmd, timeout=None, what="", soft=False):
        if cmd[0] == "sacct":
            return (sacct + "\n") if sacct is not None else None
        return ("\n".join(squeue_lines) + "\n") if squeue_lines is not None else None

    monkeypatch.setattr(probe, "run_capture", capture)
    monkeypatch.setattr(probe, "expand_nodelist",
                        lambda text, timeout=None: tuple(
                            t for t in str(text).replace("[", "").replace("]", "").split(",") if t))

    class Client:
        def query(self, query, at, timeout=None):
            return [{"metric": {"host": h}, "value": [at, str(j)]} for h, j in join_rows]

    out = io.StringIO()
    probe.check_gpu_join(out, Client(), None, scope, full=full)
    return out.getvalue()


def test_the_join_series_now_appears_in_the_coverage_table(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 100)], ["100|n1|gres/gpu:1"])
    assert re.search(r"^ +nvidia_gpu_jobId +job->card join +1$", text, re.M), text


def test_a_frozen_mapping_is_reported_with_both_job_ids(monkeypatch):
    text = _join_check(monkeypatch,
                       [("n1", 100), ("n2", 101)],
                       ["500|n1|gres/gpu:1", "501|n2|gres/gpu:1"])
    assert "101" in text and "501" in text
    assert "the mapping" in text
    assert "2 of 2 host(s)" in text


def test_a_healthy_mapping_says_so_and_does_not_cry_wolf(monkeypatch):
    text = _join_check(monkeypatch,
                       [("n1", 500), ("n2", 501)],
                       ["500|n1|gres/gpu:1", "501|n2|gres/gpu:1"])
    assert "every host running a GPU job is named by one of its own cards" in text
    assert "frozen" not in text and "FAIL" not in text


@pytest.mark.parametrize("value", ["+Inf", "NaN", "-501", "1e30", "junk"])
def test_a_malformed_join_value_on_another_host_does_not_stop_the_check(monkeypatch, value):
    text = _join_check(monkeypatch,
                       [("n1", 500), ("n2", 501), ("n3", value)],
                       ["500|n1|gres/gpu:1", "501|n2|gres/gpu:1"])
    assert "every host running a GPU job is named by one of its own cards" in text
    assert "warn 1 series name no valid Slurm job id, such as n3" in text


def test_a_fractional_join_value_is_not_rounded_to_the_running_job(monkeypatch):
    text = _join_check(monkeypatch, [("n1", "500.5")], ["500|n1|gres/gpu:1"])
    assert "FAIL" in text and "1 series, none carrying a job id" in text
    assert "warn 1 series name no valid Slurm job id" in text
    assert "every host running a GPU job" not in text


def test_a_host_with_no_running_gpu_job_is_not_a_fault(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 100)], ["500|n2|gres/gpu:1"])
    assert "FAIL" not in text
    assert "nothing to be checked against" in text


def test_a_cpu_only_job_is_not_counted_as_an_absence(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 100)], ["500|n1|N/A"])
    assert "FAIL" not in text


def test_partial_coverage_is_reported_separately_from_blind(monkeypatch):
    text = _join_check(monkeypatch,
                       [("n1", 500)],
                       ["500|n1|gres/gpu:1", "501|n1|gres/gpu:1"])
    assert "name some of their jobs but not all" in text


def test_presence_without_squeue_does_not_claim_freshness(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 100)], None)
    assert "presence is not freshness" in text
    assert "frozen" not in text


def test_a_series_carrying_no_job_id_is_not_reported_as_absent(monkeypatch):
    class Client:
        def query(self, query, at, timeout=None):
            return [{"metric": {"host": "n1"}}]

    out = io.StringIO()
    probe.check_gpu_join(out, Client(), None, None)
    text = out.getvalue()
    assert "none carrying a job id" in text
    assert "no series at all" not in text


def test_an_unreadable_join_series_is_a_hard_failure(monkeypatch):
    class Client:
        def query(self, query, at, timeout=None):
            raise RuntimeError("boom")

    out = io.StringIO()
    probe.check_gpu_join(out, Client(), None, None)
    assert "could not be queried" in out.getvalue()


def test_the_join_row_is_scoped_to_the_partition(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 500), ("other", 9)],
                       ["500|n1|gres/gpu:1"], scope={"n1", "n2"})
    assert "1/2" in text


def test_the_frozen_mapping_is_dated_not_just_numbered(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 100)], ["500|n1|gres/gpu:1"])
    assert "which ended 2026-08-04T14:37:04" in text
    assert "stopped taking new jobs then" in text


def test_a_still_running_newest_claim_is_not_dated(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 100)], ["500|n1|gres/gpu:1"],
                       sacct="RUNNING|Unknown")
    assert "which ended" not in text
    assert "looks frozen" in text


def test_an_unavailable_sacct_still_reports_the_freeze(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 100)], ["500|n1|gres/gpu:1"], sacct=None)
    assert "looks frozen" in text
    assert "which ended" not in text


def test_without_full_the_host_list_is_replaced_by_a_pointer(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 100)], ["500|n1|gres/gpu:1"])
    assert "--full lists the affected hosts" in text
    assert "cards claim" not in text


def test_full_lists_each_affected_host_with_both_sets(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 100)], ["500|n1|gres/gpu:1"], full=True)
    assert "n1" in text and "runs 500" in text and "cards claim 100" in text


def test_full_splits_the_claims_by_kind(monkeypatch):
    text = _join_check(monkeypatch,
                       [("n1", 500), ("n1", 501), ("n1", 900)],
                       ["500|n1|gres/gpu:1", "501|n2|gres/gpu:1"], full=True)
    assert "3 claim(s)" in text
    assert "33% correct" in text
    assert "33% name a finished job" in text
    assert "33% name a job on another host" in text


def test_a_live_cpu_only_job_counts_as_misplaced_not_finished(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 700)],
                       ["500|n1|gres/gpu:1", "700|n2|N/A"], full=True)
    assert "name a job on another host" in text
    assert "0% name a finished job" in text


def test_an_idle_card_s_zero_is_not_counted_as_naming_a_finished_job(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 500), ("n1", 0), ("n2", 0)],
                       ["500|n1|gres/gpu:1"], full=True)
    assert ("1 claim(s): 100% correct, 0% name a finished job, 0% name a job on another host"
            in text)
    assert "mostly" not in text


def test_a_host_whose_cards_report_only_zero_claims_nothing(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 0)], ["500|n1|gres/gpu:1"], full=True)
    assert "cards claim (nothing)" in text
    assert "claim(s):" not in text


def test_a_host_whose_cards_are_all_idle_still_publishes_the_join(monkeypatch):
    text = _join_check(monkeypatch, [("n1", 0), ("n2", 0)], ["500|n3|gres/gpu:1"],
                       scope={"n1", "n2"})
    assert "job->card join 2/2" in text
    assert "FAIL" not in text


def test_classify_claims_counts_per_claim_not_per_host():
    correct, finished, misplaced = probe._classify_claims(
        {"n1": {1, 2, 3}}, {"n1": {1}}, {1, 2})
    assert (correct, finished, misplaced) == (1, 1, 1)


def _label_mapping(monkeypatch, label="", published=0):
    monkeypatch.setattr("sgpu.scope.config.gpu_job_label", lambda: label)
    monkeypatch.setattr("sgpu.scope.config.gpu_job_label_series",
                        lambda: "DCGM_FI_PROF_SM_ACTIVE")

    class Client:
        def query(self, query, at, timeout=None):
            assert "hpc_job" not in query or query.startswith("count"), query
            return [{"metric": {}, "value": [at, str(published)]}] if "hpc_job" in query else []

    out = io.StringIO()
    probe.report_label_mapping(out, Client(), None)
    return out.getvalue()


def test_a_failed_second_mapping_query_is_unknown_not_silent(monkeypatch):
    monkeypatch.setattr("sgpu.scope.config.gpu_job_label", lambda: "")
    monkeypatch.setattr("sgpu.scope.config.gpu_job_label_series",
                        lambda: "DCGM_FI_PROF_SM_ACTIVE")

    class Client:
        def query(self, query, at, timeout=None):
            raise RuntimeError("timeout")

    out = io.StringIO()
    probe.report_label_mapping(out, Client(), None)
    text = out.getvalue()
    assert "2nd job join   unknown, because the hpc_job label query failed (timeout)" in text
    assert "none;" not in text and "hpc_job' label" not in text


@pytest.mark.parametrize("published", ["+Inf", "NaN", "12.5", "-5", "junk"])
def test_a_label_count_that_is_no_count_is_unknown_not_a_number(monkeypatch, published):
    text = _label_mapping(monkeypatch, published=published)
    assert ("2nd job join   unknown, because the hpc_job label query failed (answered %r, "
            "which is no count)" % published) in text
    assert "series carry an 'hpc_job' label" not in text and "none;" not in text


def test_a_configured_second_mapping_is_reported(monkeypatch):
    text = _label_mapping(monkeypatch, label="hpc_job")
    assert "2nd job join   1, configured ([site] gpu_job_label)" in text


def test_no_second_mapping_says_the_join_is_a_single_point_of_failure(monkeypatch):
    text = _label_mapping(monkeypatch, label="")
    assert "single point of failure" in text
    assert "nvidia_gpu_jobId" in text


def test_an_unused_hpc_job_label_is_pointed_out(monkeypatch):
    text = _label_mapping(monkeypatch, label="", published=12)
    assert "12 series carry an 'hpc_job' label" in text
    assert 'gpu_job_label = "hpc_job"' in text
    assert "single point of failure" not in text


def test_the_cross_check_normalises_host_names_like_the_report_does(monkeypatch):
    text = _join_check(monkeypatch,
                       [("n1.cluster.example.edu", 500)],
                       ["500|n1|gres/gpu:1"])
    assert "every host running a GPU job is named by one of its own cards" in text
    assert "nothing to be checked against" not in text


def test_a_multi_gpu_job_is_still_offered_when_there_is_no_single_one():
    sample = [("102", "cpu=8,gres/gpu=4", "JS1:a")]
    assert probe._gpu_job_candidates(sample) == ["102"]


@pytest.mark.parametrize("jobid", isdigit_spellings("102"), ids=ascii)
def test_a_job_id_in_digits_other_than_ascii_is_no_candidate_and_no_running_job(monkeypatch,
                                                                                jobid):
    assert probe._gpu_job_candidates([(jobid, "cpu=8,gres/gpu=1", "JS1:a")]) == []
    monkeypatch.setattr(probe, "run_capture", lambda *a, **k: "%s|n1|gpu:1\n" % jobid)
    assert probe.running_gpu_hosts(None) == ({}, set())


def test_a_sampled_value_shows_the_count_only_when_there_is_more_than_one():
    assert probe._sampled(("1410", 1)) == "1410"
    assert probe._sampled(("1410", 4)) == "1410  (first of 4)"
    assert probe._sampled(3) == ""


def test_samples_are_raw_as_the_server_returned_them():
    class Client:
        def query(self, query, at, timeout=None):
            return [{"metric": {"__name__": "nvidia_gpu_memory_total_bytes"},
                     "value": [at, "85899345920"]}]

    got = probe._samples_for(Client(), "{}", 0, None)
    assert got["nvidia_gpu_memory_total_bytes"] == ("85899345920", 1)


def test_each_family_lists_only_its_own_series(monkeypatch):
    monkeypatch.setattr(probe, "run_capture", lambda *a, **k: None)

    class Client:
        def query(self, query, at, timeout=None):
            return [{"metric": {"__name__": "cgroup_cpu_total_seconds"}, "value": [at, "5"]},
                    {"metric": {"__name__": "nvidia_gpu_duty_cycle"}, "value": [at, "99"]}]

    record = JobRecord(jobid="1", state="COMPLETED", name="j", runtime="1:00", nodes="1",
                       gpus=1, stats={}, start=0, end=100, duration=100, jobid_raw="1",
                       cluster="c", user="u")
    monkeypatch.setattr("sgpu.scope.slurm.fetch", lambda ids, t: {"1": record})
    monkeypatch.setattr("sgpu.scope.dcgm.discover_gpus",
                        lambda _rec, _c, _t, strict=False: [
                            {"uuid": "GPU-a", "node": "n1", "minor": "0", "model": "H200"}])
    _rec, families = probe.probe_series(Client(), "1", None, samples=True)
    by_family = dict(families)
    assert list(by_family["cgroup"]) == ["cgroup_cpu_total_seconds"]
    assert list(by_family["nvml"]) == ["nvidia_gpu_duty_cycle"]
