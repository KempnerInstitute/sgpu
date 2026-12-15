import io
import re

import pytest

from sgpu.scope import config as config_module
from sgpu.scope import dcgm, probe
from sgpu.scope.errors import ScopeError
from sgpu.scope.slurm import JobRecord

CARD = {"uuid": "GPU-a", "node": "n1", "minor": "0", "model": "NVIDIA H100"}

SELECTORS = {"cgroup": "{jobid=", "nvml": "{uuid=~", "dcgm": "{UUID=~"}


def _record(jobid, gpus=1):
    return JobRecord(jobid=jobid, state="COMPLETED", name="train", runtime="00:10:00",
                     nodes="1", gpus=gpus, stats={}, start=1000, end=1600, duration=600,
                     jobid_raw=jobid, cluster="odyssey", user="alice")


class Prom:
    url = "http://prom.example.org:9090"
    sampling_period = 60

    def __init__(self, respond=None):
        self.respond = respond or (lambda query: [])
        self.asked = []

    def query(self, query, at, timeout=None):
        self.asked.append((query, at))
        answer = self.respond(query)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _carries(by_family, samples=None):
    def respond(query):
        for family, selector in SELECTORS.items():
            if query.startswith("count by (__name__) (" + selector):
                return [{"metric": {"__name__": name}, "value": [0, "1"]}
                        for name in by_family.get(family, ())]
            if samples is not None and query.startswith(selector):
                return [{"metric": {"__name__": name}, "value": [0, value]}
                        for name, value in samples.get(family, ())]
        return []

    return respond


def _jobs(monkeypatch, records, cards=None):
    cards = cards or {}
    monkeypatch.setattr("sgpu.scope.slurm.fetch",
                        lambda ids, timeout: {i: records[i] for i in ids if i in records})
    monkeypatch.setattr("sgpu.scope.dcgm.discover_gpus",
                        lambda record, client, timeout, strict=False: list(
                            cards.get(record.jobid, ())))


def _listing(text):
    rows = {}
    for line in text.splitlines():
        parts = line.split()
        if (line.startswith("  ") and len(parts) >= 2
                and parts[1].startswith(("cgroup_", "nvidia_", "DCGM_"))):
            rows[parts[1]] = (parts[0], " ".join(parts[2:]))
    return rows


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def no_scheduler(cmd, timeout, what, soft=False):
        raise AssertionError("probe reached the real scheduler: %s" % " ".join(cmd[:3]))

    monkeypatch.setattr(probe, "run_capture", no_scheduler)


def test_only_cataloged_series_have_a_config_name():
    assert probe.catalog_name("DCGM_FI_PROF_SM_ACTIVE") == "dcgm-sm_act"
    assert probe.catalog_name("cgroup_cpu_total_seconds") == "cgroup-cpu"
    assert probe.catalog_name("DCGM_FI_DEV_XID_ERRORS") is None


def test_a_named_job_that_sacct_does_not_know_is_an_error(monkeypatch):
    _jobs(monkeypatch, {})
    with pytest.raises(ScopeError) as exc:
        probe.probe_series(Prom(), "999", 5)
    assert "no such job: 999" in str(exc.value)


def test_the_first_sampled_job_with_gpu_series_is_the_one_probed(monkeypatch):
    _jobs(monkeypatch, {"101": _record("101"), "102": _record("102", gpus=4)},
          cards={"102": [CARD]})
    sample = [("101", "cpu=8,gres/gpu=1", ""), ("102", "cpu=8,gres/gpu=4", "")]
    client = Prom(_carries({"dcgm": ["DCGM_FI_PROF_SM_ACTIVE"]}))
    record, families = probe.probe_series(client, None, 5, sample)
    assert record.jobid == "102"
    assert [family for family, _found in families] == ["cgroup", "nvml", "dcgm"]
    assert dict(families)["dcgm"] == {"DCGM_FI_PROF_SM_ACTIVE": 1}


def test_a_sampled_job_sacct_cannot_return_is_passed_over(monkeypatch):
    _jobs(monkeypatch, {"102": _record("102")}, cards={"102": [CARD]})
    sample = [("101", "gres/gpu=1", ""), ("102", "gres/gpu=1", "")]
    record, _families = probe.probe_series(Prom(), None, 5, sample)
    assert record.jobid == "102"


def test_without_gpu_series_anywhere_the_last_candidate_is_probed_for_host_series(
        monkeypatch):
    _jobs(monkeypatch, {"101": _record("101"), "102": _record("102")})
    sample = [("101", "gres/gpu=1", ""), ("102", "gres/gpu=1", "")]
    client = Prom(_carries({"cgroup": ["cgroup_cpus"]}))
    record, families = probe.probe_series(client, None, 5, sample)
    assert record.jobid == "102"
    assert families == [("cgroup", {"cgroup_cpus": 1})]


def test_there_is_nothing_to_probe_when_sacct_returns_no_candidate(monkeypatch):
    _jobs(monkeypatch, {})
    assert probe.probe_series(Prom(), None, 5, [("101", "gres/gpu=1", "")]) is None


def _dcgm_fails(carried):
    """A server that carries ``carried`` and times out on every DCGM series query."""
    answers = _carries(carried)

    def respond(query):
        if SELECTORS["dcgm"] in query:
            return RuntimeError("timeout")
        return answers(query)

    return respond


def test_a_family_whose_query_fails_is_unanswered_not_empty(monkeypatch):
    _jobs(monkeypatch, {"100": _record("100")}, cards={"100": [CARD]})
    client = Prom(_dcgm_fails({"nvml": ["nvidia_gpu_duty_cycle"]}))
    _record_, families = probe.probe_series(client, "100", 5)
    assert dict(families) == {"cgroup": {}, "nvml": {"nvidia_gpu_duty_cycle": 1},
                              "dcgm": probe.Unanswered("timeout")}


@pytest.mark.parametrize("value", ["+Inf", "NaN", "2.5", "-1"])
def test_a_series_count_that_is_no_count_leaves_its_family_unknown(monkeypatch, value):
    _jobs(monkeypatch, {"100": _record("100")}, cards={"100": [CARD]})

    def respond(query):
        if query.startswith("count by (__name__) (" + SELECTORS["dcgm"]):
            return [{"metric": {"__name__": "DCGM_FI_PROF_SM_ACTIVE"}, "value": [0, value]}]
        return []

    _record_, families = probe.probe_series(Prom(respond), "100", 5)
    assert dict(families)["dcgm"] == probe.Unanswered("answered %r, which is no count" % value)


def test_a_failed_query_reason_keeps_no_credential_and_no_second_line(monkeypatch):
    _jobs(monkeypatch, {"100": _record("100")}, cards={"100": [CARD]})
    failure = RuntimeError("GET https://user:secret@prom.example.org/api failed\ntraceback")
    _record_, families = probe.probe_series(Prom(lambda q: failure), "100", 5)
    reason = dict(families)["cgroup"].reason
    assert "secret" not in reason and "\n" not in reason and "prom.example.org" in reason


def test_the_listing_says_a_family_whose_query_failed_is_unknown_not_absent(monkeypatch):
    _jobs(monkeypatch, {"100": _record("100")}, cards={"100": [CARD]})
    out = io.StringIO()
    probe.discover_metrics(out, Prom(_dcgm_fails({"nvml": ["nvidia_gpu_duty_cycle"]})), "100", 5)
    text = out.getvalue()
    assert "dcgm: unknown, because the series query failed (timeout)" in text
    assert not [raw for raw in _listing(text) if raw.startswith("DCGM_")]
    assert _listing(text)["nvidia_gpu_duty_cycle"] == ("nvml-gpu", "")


def test_toml_names_a_family_whose_query_failed_rather_than_calling_it_complete(monkeypatch):
    _jobs(monkeypatch, {"100": _record("100")}, cards={"100": [CARD]})
    out, notes = io.StringIO(), io.StringIO()
    assert probe.emit_toml(out, Prom(_dcgm_fails({})), "100", 5, notes=notes) == 0
    said = notes.getvalue()
    assert "dcgm: not written, because the series query failed (timeout)" in said
    assert "already names every series this job carries" not in said
    assert "nothing to write from the families that answered" in said


def test_a_finished_job_is_probed_at_its_end_time_not_now(monkeypatch):
    _jobs(monkeypatch, {"100": _record("100")}, cards={"100": [CARD]})
    client = Prom()
    probe.probe_series(client, "100", 5)
    stamps = {at for query, at in client.asked if query.startswith("count by (__name__)")}
    assert stamps == {1600}


def test_the_listing_names_cataloged_series_and_flags_new_and_absent_ones(monkeypatch):
    _jobs(monkeypatch, {"100": _record("100")}, cards={"100": [CARD]})
    client = Prom(_carries({"cgroup": ["cgroup_cpu_total_seconds"],
                            "dcgm": ["DCGM_FI_PROF_SM_ACTIVE", "DCGM_FI_DEV_XID_ERRORS"]}))
    out = io.StringIO()
    assert probe.discover_metrics(out, client, "100", 5) == 0
    text = out.getvalue()
    assert "metrics carried for job 100 (COMPLETED, 1 GPU(s), ran 00:10:00)" in text
    rows = _listing(text)
    assert rows["DCGM_FI_PROF_SM_ACTIVE"] == ("dcgm-sm_act", "")
    assert rows["DCGM_FI_DEV_XID_ERRORS"] == (probe.NEW, "")
    assert rows["DCGM_FI_PROF_PIPE_TENSOR_ACTIVE"][1] == "absent here"
    assert rows["cgroup_cpu_total_seconds"] == ("cgroup-cpu", "")
    assert re.search(r"dcgm: \d+ cataloged, 1 present, 1 not in sgpu scope's catalog", text)
    assert "Mapping this to" in text


def test_a_gpu_job_without_discovered_cards_is_flagged(monkeypatch):
    _jobs(monkeypatch, {"100": _record("100", gpus=2)})
    out = io.StringIO()
    assert probe.discover_metrics(out, Prom(), "100", 5) == 0
    assert "(no GPUs discovered: CPU-only job, or no samples in its window)" in (
        out.getvalue())


def test_full_shows_each_series_first_value_and_how_many_shared_it(monkeypatch):
    _jobs(monkeypatch, {"100": _record("100")}, cards={"100": [CARD]})
    samples = {"nvml": [("nvidia_gpu_memory_total_bytes", "85899345920"),
                        ("nvidia_gpu_memory_total_bytes", "85899345920"),
                        ("nvidia_gpu_duty_cycle", "97")]}
    out = io.StringIO()
    probe.discover_metrics(out, Prom(_carries({}, samples)), "100", 5, full=True)
    rows = _listing(out.getvalue())
    assert rows["nvidia_gpu_memory_total_bytes"][1] == "85899345920 (first of 2)"
    assert rows["nvidia_gpu_duty_cycle"][1] == "97"


def test_with_no_job_to_probe_the_listing_asks_for_one():
    out = io.StringIO()
    assert probe.discover_metrics(out, Prom(), None, 5, sample=[]) == 1
    assert "sgpu scope probe --metrics JOBID" in out.getvalue()


def test_a_failing_sample_query_is_unanswered_not_no_samples(monkeypatch):
    _jobs(monkeypatch, {"100": _record("100")}, cards={"100": [CARD]})
    client = Prom(lambda q: RuntimeError("timeout"))
    _record_, families = probe.probe_series(client, "100", 5, samples=True)
    assert dict(families) == dict.fromkeys(("cgroup", "nvml", "dcgm"),
                                           probe.Unanswered("timeout"))


def test_samples_without_a_value_are_skipped_and_repeats_are_counted():
    rows = [{"metric": {"__name__": "a"}, "value": [0, "1"]},
            {"metric": {"__name__": "a"}, "value": [0, "2"]},
            {"metric": {"__name__": "b"}},
            {"metric": {"__name__": "c"}, "value": None}]
    assert probe._samples_for(Prom(lambda q: rows), "{}", 0, 5) == {"a": ("1", 2)}


@pytest.mark.parametrize("failing", ["(0.9,", "(0.1,"])
def test_a_failed_quantile_query_raises_rather_than_reading_as_no_samples(failing):
    def respond(query):
        if failing in query:
            return RuntimeError("timeout")
        return [{"metric": {"modelName": "NVIDIA H100"}, "value": [0, "60"]}]

    with pytest.raises(RuntimeError, match="timeout"):
        probe.measure_power_floors(Prom(respond), 5)


def test_init_says_the_power_query_failed_rather_than_that_no_series_were_found(monkeypatch):
    monkeypatch.setattr(probe, "run_capture", lambda cmd, timeout, what, soft=False: "")

    def respond(query):
        if query.startswith("quantile"):
            return RuntimeError("timeout")
        return []

    out, notes = io.StringIO(), io.StringIO()
    probe.emit_config(out, Prom(respond), config_module.get_config(), 5, notes=notes)
    said = notes.getvalue()
    assert ("[eff.floor.power]: no per-model floor, because the power query failed (timeout)"
            in said)
    assert "series were not found" not in said
    assert config_module._toml.loads(out.getvalue())["eff"]["floor"]["power"] == {
        "default": 100}


def test_series_without_a_model_or_a_number_produce_no_floor():
    def respond(query):
        if "(0.9," in query:
            return [{"metric": {"modelName": "NVIDIA H100"}, "value": [0, "60"]},
                    {"metric": {}, "value": [0, "50"]},
                    {"metric": {"modelName": "NVIDIA A100"}, "value": [0, "n/a"]}]
        return [{"metric": {"modelName": "NVIDIA H100"}, "value": [0, "300"]},
                {"metric": {"modelName": "NVIDIA A100"}}]

    floors = probe.measure_power_floors(Prom(respond), 5)
    assert floors == {"NVIDIA H100": (180, "idle p90 60 W, busy p10 300 W")}


def test_a_model_seen_only_busy_gets_no_floor_and_the_window_is_named():
    client = Prom(lambda q: [] if "(0.9," in q else [
        {"metric": {"modelName": "NVIDIA L40S"}, "value": [0, "150"]}])
    floors = probe.measure_power_floors(client, 5, window="6h")
    assert floors == {"NVIDIA L40S": (None, "no idle samples in the last 6h")}
    assert all("[6h:5m]" in query for query, _at in client.asked)


def test_scrape_spacing_falls_back_to_the_next_series_when_one_fails():
    def respond(query):
        if query.startswith("nvidia_gpu_duty_cycle"):
            return RuntimeError("timeout")
        if query == "cgroup_cpus[10m]":
            return [{"metric": {}, "values": [[t, "1"] for t in range(0, 600, 30)]}]
        return []

    assert probe.detect_scrape(Prom(respond), 5) == 30


def test_a_server_that_answers_nothing_gets_placeholders_not_invented_values(monkeypatch):
    def broken(cmd, timeout, what, soft=False):
        raise RuntimeError("scontrol crashed")

    monkeypatch.setattr(probe, "run_capture", broken)
    out, notes = io.StringIO(), io.StringIO()
    probe.emit_config(out, Prom(), config_module.get_config(), 5, notes=notes)
    text, said = out.getvalue(), notes.getvalue()
    assert "detected values for this cluster only" in said
    assert "sampling_period: not measured, so the built-in 60 applies" in said
    for field in ("host_label", "jobid_label", "gpu_job_join"):
        assert "[site] %s: nothing answered, so it is left out" % field in said
    assert "[metrics]: not narrowed" in said
    assert "sgpu scope probe --init --metrics JOBID" in said
    assert "[eff.floor.power]: no per-model floor" in said
    data = config_module._toml.loads(text)
    assert "prometheus" not in data and "site" not in data
    assert data["eff"]["floor"]["power"] == {"default": 100}


def test_the_views_are_narrowed_to_what_the_probed_job_carries(monkeypatch):
    monkeypatch.setattr(probe, "run_capture",
                        lambda cmd, timeout, what, soft=False: "ClusterName = odyssey\n")
    _jobs(monkeypatch, {"100": _record("100")}, cards={"100": [CARD]})
    client = Prom(_carries({"nvml": ["nvidia_gpu_memory_used_bytes",
                                     "nvidia_gpu_memory_total_bytes"],
                            "dcgm": ["DCGM_FI_DEV_GPU_UTIL", "DCGM_FI_PROF_SM_ACTIVE",
                                     "DCGM_FI_DEV_POWER_USAGE", "DCGM_FI_DEV_GPU_TEMP"]}))
    out, notes = io.StringIO(), io.StringIO()
    probe.emit_config(out, client, config_module.get_config(), 5, jobid="100", notes=notes)
    text, said = out.getvalue(), notes.getvalue()
    data = config_module._toml.loads(text)
    assert "detected values for odyssey only" in said
    assert {"temp", "tempmax"} <= set(data["metrics"]["summary"])
    assert "not narrowed" not in said
    for view in ("summary", "timeseries"):
        assert "smact" in data["metrics"][view]
        assert "tensor" not in data["metrics"][view] and "dram" not in data["metrics"][view]
        assert ("[metrics] %s: dropped tensor, dram, which this server does not carry"
                % view) in said


def test_the_summary_drops_the_temperatures_a_probed_job_does_not_carry(monkeypatch):
    monkeypatch.setattr(probe, "run_capture",
                        lambda cmd, timeout, what, soft=False: "ClusterName = odyssey\n")
    _jobs(monkeypatch, {"100": _record("100")}, cards={"100": [CARD]})
    client = Prom(_carries({"nvml": ["nvidia_gpu_memory_used_bytes",
                                     "nvidia_gpu_memory_total_bytes"],
                            "dcgm": ["DCGM_FI_DEV_GPU_UTIL", "DCGM_FI_PROF_SM_ACTIVE",
                                     "DCGM_FI_DEV_POWER_USAGE"]}))
    out, notes = io.StringIO(), io.StringIO()
    probe.emit_config(out, client, config_module.get_config(), 5, jobid="100", notes=notes)
    data = config_module._toml.loads(out.getvalue())
    assert not {"temp", "tempmax"} & set(data["metrics"]["summary"])
    assert "temp" in notes.getvalue() and "which this server does not carry" in notes.getvalue()


def test_power_floors_are_written_per_model_or_explained_when_they_overlap(monkeypatch):
    monkeypatch.setattr(probe, "run_capture", lambda cmd, timeout, what, soft=False: "")

    def respond(query):
        if query.startswith("quantile"):
            idle = "(0.9," in query
            return [{"metric": {"modelName": "NVIDIA H100"},
                     "value": [0, "60" if idle else "300"]},
                    {"metric": {"modelName": "NVIDIA A100"},
                     "value": [0, "97" if idle else "96"]}]
        return []

    out, notes = io.StringIO(), io.StringIO()
    probe.emit_config(out, Prom(respond), config_module.get_config(), 5, notes=notes)
    text = out.getvalue()
    data = config_module._toml.loads(text)
    assert data["eff"]["floor"]["power"] == {"default": 100, "NVIDIA H100": 180}
    assert "NVIDIA A100" not in text
    overlap = next(line for line in notes.getvalue().splitlines() if "NVIDIA A100" in line)
    assert '"NVIDIA A100": left out' in overlap and "overlap" in overlap


def test_a_bare_file_name_is_written_in_the_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(probe, "run_capture", lambda cmd, timeout, what, soft=False: "")
    out, notes = io.StringIO(), io.StringIO()
    status = probe.write_config(out, notes, Prom(), config_module.get_config(),
                                "scope.toml", 5, None, None)
    assert status == 0 and out.getvalue() == ""
    assert (tmp_path / "scope.toml").read_text().startswith("[metrics]\n")
    assert "wrote scope.toml" in notes.getvalue()
    assert "sgpu scope config --example" in notes.getvalue()


def test_an_unwritable_target_prints_the_config_instead_and_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(probe, "run_capture", lambda cmd, timeout, what, soft=False: "")
    blocker = tmp_path / "blocker"
    blocker.write_text("")
    target = blocker / "scope.toml"
    out, notes = io.StringIO(), io.StringIO()
    status = probe.write_config(out, notes, Prom(), config_module.get_config(),
                                str(target), 5, None, None)
    assert status == 1
    assert "cannot write %s" % target in notes.getvalue()
    assert "here it is instead" in notes.getvalue()
    assert out.getvalue().startswith("[metrics]\n")
    assert not target.exists()


NVML_ONLY = ["nvidia_gpu_duty_cycle", "nvidia_gpu_memory_used_bytes",
             "nvidia_gpu_memory_total_bytes", "nvidia_gpu_power_usage_milliwatts",
             "nvidia_gpu_temperature_celsius"]


def _write_probed(monkeypatch, tmp_path, carried):
    """``write_config`` for job 100 on a server that carries ``carried``: (status, file, notes)."""
    monkeypatch.setattr(probe, "run_capture",
                        lambda cmd, timeout, what, soft=False: "ClusterName = odyssey\n")
    _jobs(monkeypatch, {"100": _record("100")}, cards={"100": [CARD]})
    target = tmp_path / "scope.toml"
    out, notes = io.StringIO(), io.StringIO()
    status = probe.write_config(out, notes, Prom(_carries(carried)),
                                config_module.get_config(), str(target), 5, "100", None)
    assert "wrote %s" % target in notes.getvalue()
    return status, target, notes.getvalue()


def test_an_nvml_only_site_gets_an_nvml_source_and_nvml_views_that_load(monkeypatch, tmp_path):
    status, target, said = _write_probed(monkeypatch, tmp_path, {"nvml": NVML_ONLY})
    assert status == 0
    data = config_module._toml.loads(target.read_text())
    assert data["gpu"]["source"] == ["jobstats", "nvml", "dcgm"]
    assert data["metrics"]["timeseries"] == ["duty", "power_nvml"]
    assert ('[gpu] source = ["jobstats", "nvml", "dcgm"]: this server carries NVML series and '
            "no DCGM series") in said
    assert "[metrics] summary: dropped" not in said and "[metrics] timeseries:" not in said
    loaded = config_module.load_config(str(target))
    assert loaded.gpu.source == ("jobstats", "nvml", "dcgm")
    assert {(s.family, s.column) for s in loaded.metrics.timeseries} == {
        ("nvml", "GPU%"), ("nvml", "POWER_W")}
    assert {s.family for s in loaded.metrics.summary} == {"nvml"}


def test_a_failed_dcgm_query_changes_neither_the_source_nor_the_dcgm_metrics(monkeypatch,
                                                                            tmp_path):
    monkeypatch.setattr(probe, "run_capture",
                        lambda cmd, timeout, what, soft=False: "ClusterName = odyssey\n")
    _jobs(monkeypatch, {"100": _record("100")}, cards={"100": [CARD]})
    target = tmp_path / "scope.toml"
    out, notes = io.StringIO(), io.StringIO()
    status = probe.write_config(out, notes, Prom(_dcgm_fails({"nvml": NVML_ONLY})),
                                config_module.get_config(), str(target), 5, "100", None)
    said = notes.getvalue()
    assert status == 0 and "wrote %s" % target in said
    data = config_module._toml.loads(target.read_text())
    assert "gpu" not in data
    assert config_module.load_config(str(target)).gpu.source == ("jobstats", "dcgm", "nvml")
    builtin = config_module.get_config().metrics
    for view in ("summary", "timeseries"):
        dcgm_metrics = [probe._config_name(s) for s in getattr(builtin, view)
                        if s.family == "dcgm"]
        assert dcgm_metrics and set(dcgm_metrics) <= set(data["metrics"][view])
        assert "[metrics] %s: dropped" % view not in said
    assert "[metrics] dcgm: not measured, because the series query failed (timeout)" in said
    assert ("[gpu] source: not measured, because nothing is known of the dcgm series, so it "
            "is left out and the built-in order applies") in said
    assert "this server carries NVML series and no DCGM series" not in said


def test_a_failed_nvml_query_drops_no_nvml_metric_from_a_view(monkeypatch):
    monkeypatch.setattr(probe, "run_capture", lambda cmd, timeout, what, soft=False: "")
    _jobs(monkeypatch, {"100": _record("100")}, cards={"100": [CARD]})
    builtin = config_module.get_config().metrics.summary
    answers = _carries({"dcgm": [s.metric for s in builtin if s.family == "dcgm"]})

    def respond(query):
        return RuntimeError("timeout") if SELECTORS["nvml"] in query else answers(query)

    out, notes = io.StringIO(), io.StringIO()
    probe.emit_config(out, Prom(respond), config_module.get_config(), 5, jobid="100",
                      notes=notes)
    summary = config_module._toml.loads(out.getvalue())["metrics"]["summary"]
    assert summary == [probe._config_name(s) for s in builtin]
    assert {"gmem_gb", "memtot"} <= set(summary)
    said = notes.getvalue()
    assert "[metrics] summary: dropped" not in said
    assert "[gpu] source: not measured, because nothing is known of the nvml series" in said


def _discovery(monkeypatch, failing):
    """A server that carries no series for job 100, found by the real GPU discovery, whose
    discovery query times out when ``failing``."""
    monkeypatch.setattr(probe, "run_capture", lambda cmd, timeout, what, soft=False: "")
    monkeypatch.setattr("sgpu.scope.slurm.fetch", lambda ids, timeout: {"100": _record("100")})

    def respond(query):
        if failing and query.startswith("max_over_time("):
            return RuntimeError("timeout")
        return []

    return Prom(respond)


def test_a_failed_gpu_discovery_leaves_the_gpu_families_unknown_in_the_listing(monkeypatch):
    out = io.StringIO()
    assert probe.discover_metrics(out, _discovery(monkeypatch, True), "100", 5) == 0
    text = out.getvalue()
    for family in ("nvml", "dcgm"):
        assert ("%s: unknown, because the GPU discovery query failed (timeout)" % family) in text
    assert "no GPUs discovered" not in text


def test_a_discovery_that_answered_no_card_is_still_listed_as_none(monkeypatch):
    out = io.StringIO()
    assert probe.discover_metrics(out, _discovery(monkeypatch, False), "100", 5) == 0
    text = out.getvalue()
    assert "(no GPUs discovered: CPU-only job, or no samples in its window)" in text
    assert "unknown, because" not in text


def test_a_failed_gpu_discovery_drops_no_gpu_metric_and_sets_no_source(monkeypatch, tmp_path):
    target = tmp_path / "scope.toml"
    out, notes = io.StringIO(), io.StringIO()
    status = probe.write_config(out, notes, _discovery(monkeypatch, True),
                                config_module.get_config(), str(target), 5, "100", None)
    said = notes.getvalue()
    assert status == 0 and "wrote %s" % target in said
    data = config_module._toml.loads(target.read_text())
    assert "gpu" not in data
    builtin = config_module.get_config().metrics
    for view in ("summary", "timeseries"):
        assert data["metrics"][view] == [probe._config_name(s) for s in getattr(builtin, view)]
    for family in ("nvml", "dcgm"):
        assert ("[metrics] %s: not measured, because the GPU discovery query failed (timeout)"
                % family) in said
    assert ("[gpu] source: not measured, because nothing is known of the dcgm and nvml "
            "series") in said
    assert "carries none of" not in said


def test_a_discovery_that_answered_no_card_narrows_the_views_as_before(monkeypatch, tmp_path):
    target = tmp_path / "scope.toml"
    out, notes = io.StringIO(), io.StringIO()
    status = probe.write_config(out, notes, _discovery(monkeypatch, False),
                                config_module.get_config(), str(target), 5, "100", None)
    said = notes.getvalue()
    assert status == 0 and "wrote %s" % target in said
    data = config_module._toml.loads(target.read_text())
    assert "gpu" not in data and "metrics" not in data
    for view in ("summary", "timeseries"):
        assert "[metrics] %s: left out, because this server carries none of" % view in said
    assert "GPU discovery" not in said and "[gpu] source" not in said


@pytest.mark.parametrize("later, unknown", [([], True), ([CARD], False)])
def test_a_failed_discovery_of_one_candidate_counts_only_when_no_card_is_found(
        monkeypatch, later, unknown):
    records = {"101": _record("101"), "102": _record("102")}
    monkeypatch.setattr("sgpu.scope.slurm.fetch",
                        lambda ids, timeout: {i: records[i] for i in ids})

    def discover(record, client, timeout, strict=False):
        if record.jobid == "101":
            raise dcgm.DiscoveryFailed("timeout")
        return list(later)

    monkeypatch.setattr("sgpu.scope.dcgm.discover_gpus", discover)
    sample = [("101", "gres/gpu=1", ""), ("102", "gres/gpu=1", "")]
    record, families = probe.probe_series(Prom(), None, 5, sample)
    assert record.jobid == "102"
    lost = probe.Unanswered("timeout", "GPU discovery")
    assert (dict(families).get("dcgm") == lost) is unknown
    assert (dict(families).get("nvml") == lost) is unknown


def test_a_view_the_server_carries_nothing_of_is_left_out_and_the_rest_loads(monkeypatch,
                                                                             tmp_path):
    status, target, said = _write_probed(monkeypatch, tmp_path, {"cgroup": ["cgroup_cpus"]})
    assert status == 0
    data = config_module._toml.loads(target.read_text())
    assert "gpu" not in data and "timeseries" not in data.get("metrics", {})
    assert "[metrics] timeseries: left out, because this server carries none of" in said
    assert "'sgpu scope probe --metrics' lists what it carries" in said
    assert config_module.load_config(str(target)).metrics.timeseries


@pytest.mark.parametrize("existing", [False, True])
def test_a_generated_configuration_the_loader_refuses_is_not_written(monkeypatch, tmp_path,
                                                                     existing):
    unloadable = "[metrics]\ntimeseries = []\n"
    monkeypatch.setattr(probe, "emit_config", lambda out, *a, **k: out.write(unloadable))
    target = tmp_path / "scope.toml"
    if existing:
        target.write_text("[site]\n")
    out, notes = io.StringIO(), io.StringIO()
    status = probe.write_config(out, notes, Prom(), config_module.get_config(),
                                str(target), 5, None, None)
    assert status == 1
    assert ("not writing %s, because the configuration generated for it does not load: "
            "[metrics] timeseries is empty" % target) in notes.getvalue()
    assert out.getvalue() == unloadable
    assert (target.read_text() if target.exists() else None) == ("[site]\n" if existing
                                                                 else None)
