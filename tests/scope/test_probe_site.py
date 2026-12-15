import io

import pytest
import requests

from sgpu.scope import config as config_module
from sgpu.scope import probe, source
from sgpu.scope.errors import ScopeError

SCONTROL_CONFIG = """\
Configuration data as of 2026-11-06T10:00:00
AccountingStorageTRES   = cpu,mem,energy,node,billing,gres/gpu,gres/gpumem,gres/gpuutil
AcctGatherEnergyType    = acct_gather_energy/ipmi
ClusterName             = odyssey
JobAcctGatherType       = jobacct_gather/cgroup
"""

SAMPLE_ROWS = "101|cpu=8,mem=64G|\n102|cpu=8,gres/gpu=1|JS1:abc\n"


def _row(value=1, **labels):
    return {"metric": labels, "value": [0, str(value)]}


class Prom:
    url = "https://alice:s3cret@prom.example.org/api/prom"
    sampling_period = 60

    def __init__(self, answers=None, respond=None, buildinfo=None):
        self.answers = dict(answers or {})
        self.respond = respond
        self.buildinfo = buildinfo
        self.asked = []
        self.fetched = []

    def get_json(self, path, timeout=None):
        self.fetched.append((path, timeout))
        if isinstance(self.buildinfo, Exception):
            raise self.buildinfo
        return self.buildinfo

    def query(self, query, at, timeout=None):
        self.asked.append(query)
        if query in self.answers:
            answer = self.answers[query]
        elif self.respond is not None:
            answer = self.respond(query)
        else:
            answer = []
        if isinstance(answer, Exception):
            raise answer
        return answer


HEALTHY = {
    "up": [_row(1)],
    "count(cgroup_cpus)": [_row(40)],
    "count by (host) (cgroup_cpus)": [_row(1, host="n1")],
    "count by (jobid) (cgroup_cpus)": [_row(1, jobid="100")],
    "count by (uuid) (nvidia_gpu_jobId)": [_row(1, uuid="GPU-a")],
    "count(count by (host) (cgroup_cpu_total_seconds))": [_row(40)],
    "count(count by (host) (nvidia_gpu_duty_cycle))": [_row(40)],
    "count(count by (host) (DCGM_FI_PROF_SM_ACTIVE))": [_row(38)],
}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def no_scheduler(cmd, timeout, what, soft=False):
        raise AssertionError("probe reached the real scheduler: %s" % " ".join(cmd[:3]))

    def no_network(*args, **kwargs):
        raise AssertionError("probe reached the network")

    monkeypatch.setattr(probe, "run_capture", no_scheduler)
    monkeypatch.setattr(requests, "get", no_network)


def _slurm(monkeypatch, on_path=("sacct", "squeue"), conf=SCONTROL_CONFIG, windows=None,
           squeue="", sinfo=""):
    windows = {} if windows is None else windows

    def capture(cmd, timeout, what, soft=False):
        if cmd[1:] == ["--version"]:
            if cmd[0] not in on_path:
                raise ScopeError("command not found: %s" % cmd[0])
            return "slurm 24.05.4\n"
        if cmd[:3] == ["scontrol", "show", "config"]:
            if isinstance(conf, Exception):
                raise conf
            return conf
        if cmd[0] == "sacct" and "-S" in cmd:
            return windows.get(cmd[cmd.index("-S") + 1], "")
        if cmd[0] == "squeue":
            return squeue
        if cmd[0] == "sinfo":
            return sinfo
        raise AssertionError("unexpected command: %s" % cmd)

    monkeypatch.setattr(probe, "run_capture", capture)


def _labels(text):
    return [line.split()[0] for line in text.splitlines() if line and not line.startswith(" ")]


def test_a_fully_accounted_cluster_reports_every_capability(monkeypatch):
    _slurm(monkeypatch)
    out = io.StringIO()
    caps = probe.check_slurm(out, 5)
    assert caps == {"sacct": True, "squeue": True, "acct_cpu": True,
                    "gpuutil": True, "gpumem": True, "energy": True}
    text = out.getvalue()
    assert "sacct ok, squeue ok" in text
    assert "jobacct_gather/cgroup -> TotalCPU, MaxRSS ok" in text
    assert "accounted -> slurm-gpuutil, slurm-gpumem" in text
    assert "acct_gather_energy/ipmi -> slurm-energy ok" in text


def test_a_missing_squeue_costs_the_running_views(monkeypatch):
    _slurm(monkeypatch, on_path=("sacct",), conf=None)
    out = io.StringIO()
    caps = probe.check_slurm(out, 5)
    assert caps["sacct"] and not caps["squeue"]
    text = out.getvalue()
    assert "FAIL: squeue not on PATH; running views unavailable" in text
    assert "scontrol show config unavailable; accounting capabilities unknown" in text


def test_a_missing_sacct_costs_the_finished_views(monkeypatch):
    _slurm(monkeypatch, on_path=("squeue",))
    out = io.StringIO()
    probe.check_slurm(out, 5)
    assert "FAIL: sacct not on PATH; finished views unavailable" in out.getvalue()


def test_a_host_without_slurm_reports_none_found(monkeypatch):
    _slurm(monkeypatch, on_path=(), conf=ScopeError("command not found: scontrol"))
    out = io.StringIO()
    caps = probe.check_slurm(out, 5)
    assert not any(caps.values())
    text = out.getvalue()
    assert "slurm       none found" in text
    assert "sacct, squeue not on PATH" in text


def test_accounting_that_gathers_nothing_is_reported_absent(monkeypatch):
    _slurm(monkeypatch, conf="JobAcctGatherType = jobacct_gather/none\n"
                              "AccountingStorageTRES = cpu,mem\n"
                              "AcctGatherEnergyType = (null)\n")
    out = io.StringIO()
    caps = probe.check_slurm(out, 5)
    assert not (caps["acct_cpu"] or caps["gpuutil"] or caps["gpumem"] or caps["energy"])
    text = out.getvalue()
    assert "jobacct_gather/none -> TotalCPU, MaxRSS absent" in text
    assert "absent; Slurm has no GPU utilization to cross-check against" in text
    assert "AcctGatherEnergyType (null) -> slurm-energy absent" in text


def test_unset_accounting_keys_are_named_as_unset(monkeypatch):
    _slurm(monkeypatch, conf="ClusterName = odyssey\n")
    out = io.StringIO()
    probe.check_slurm(out, 5)
    text = out.getvalue()
    assert "JobAcctGatherType unset -> TotalCPU, MaxRSS absent" in text
    assert "AcctGatherEnergyType unset -> slurm-energy absent" in text


def test_one_accounted_gpu_tres_is_listed_alone(monkeypatch):
    _slurm(monkeypatch, conf="AccountingStorageTRES = cpu,gres/gpuutil\n")
    out = io.StringIO()
    caps = probe.check_slurm(out, 5)
    assert caps["gpuutil"] and not caps["gpumem"]
    assert "accounted -> slurm-gpuutil\n" in out.getvalue()


def test_scontrol_config_is_read_as_key_value_pairs_without_the_banner(monkeypatch):
    _slurm(monkeypatch)
    conf = probe._scontrol_config(5)
    assert conf["ClusterName"] == "odyssey"
    assert conf["JobAcctGatherType"] == "jobacct_gather/cgroup"
    assert not any(key.startswith("Configuration") for key in conf)


def test_the_sample_comes_from_the_last_two_hours_when_jobs_finished_then(monkeypatch):
    _slurm(monkeypatch, windows={"now-2hours": SAMPLE_ROWS, "now-2days": "999|cpu=1|\n"})
    assert probe.sample_jobs(5) == [("101", "cpu=8,mem=64G", ""),
                                    ("102", "cpu=8,gres/gpu=1", "JS1:abc")]


def test_a_quiet_two_hours_widens_the_sample_to_two_days(monkeypatch):
    _slurm(monkeypatch, windows={"now-2hours": "", "now-2days": "999|cpu=1|\n"})
    assert probe.sample_jobs(5) == [("999", "cpu=1", "")]


def test_a_cluster_with_no_finished_jobs_samples_nothing(monkeypatch):
    _slurm(monkeypatch)
    assert probe.sample_jobs(5) == []


def test_malformed_sacct_lines_are_left_out_and_a_piped_comment_is_kept_whole(monkeypatch):
    _slurm(monkeypatch, windows={"now-2hours": "\n101|cpu=8\n   \n102|cpu=4|JS1:x|y\n"})
    assert probe.sample_jobs(5) == [("102", "cpu=4", "JS1:x|y")]


@pytest.mark.parametrize("failure", [None, ScopeError("command not found: sacct")])
def test_an_unusable_sacct_yields_no_sample_rather_than_an_empty_one(monkeypatch, failure):
    def capture(cmd, timeout, what, soft=False):
        if isinstance(failure, Exception):
            raise failure
        return failure

    monkeypatch.setattr(probe, "run_capture", capture)
    assert probe.sample_jobs(5) is None


def test_a_missing_config_file_means_built_in_defaults(tmp_path):
    out = io.StringIO()
    probe.check_config(out, str(tmp_path / "absent.toml"))
    assert "absent.toml (not present; built-in defaults in use)" in out.getvalue()


def test_a_config_that_fails_to_load_is_reported_with_the_reason(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text("[defaults]\nworst_jobs = 0\n")
    out = io.StringIO()
    probe.check_config(out, str(path))
    text = out.getvalue()
    assert text.startswith("config      FAIL %s:" % path)
    assert "worst_jobs must be at least 1" in text


def test_a_config_that_sets_the_endpoint_is_credited_with_a_prometheus_section(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text('[prometheus]\nurl = "http://prom.example.org:9090"\n')
    out = io.StringIO()
    probe.check_config(out, str(path))
    line = out.getvalue().rstrip()
    assert line.startswith("config      %s  " % path)
    assert line.endswith("[prometheus]")


def test_a_config_without_an_endpoint_is_not_credited_with_one(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text("[defaults]\nworkers = 4\n")
    out = io.StringIO()
    probe.check_config(out, str(path))
    assert "[prometheus]" not in out.getvalue()


def test_the_server_flavor_comes_from_its_build_info():
    client = Prom(buildinfo={"status": "success", "data": {"application": "Grafana Mimir"}})
    assert probe._flavor(client, None) == "Grafana Mimir"
    assert client.fetched == [("/api/v1/status/buildinfo", None)]


@pytest.mark.parametrize("payload", [{"data": {"version": "2.53.0"}}, {"data": None}, None])
def test_build_info_that_names_no_application_is_plain_prometheus(payload):
    assert probe._flavor(Prom(buildinfo=payload), 5) == "Prometheus"


def test_an_unanswered_build_info_is_an_unknown_server_kind_not_a_blank(monkeypatch):
    client = Prom(HEALTHY, buildinfo=requests.ConnectionError(
        "https://alice:s3cret@prom.example.org refused the connection"))
    with pytest.raises(requests.ConnectionError):
        probe._flavor(client, 5)
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: client)
    out = io.StringIO()
    assert probe.check_prometheus(out, object(), 5) is client
    text = out.getvalue()
    assert ("reachable, server kind unknown, because the build info query failed "
            "(https://***@prom.example.org refused the connection)") in text
    assert "s3cret" not in text


def test_a_server_whose_retention_queries_fail_is_not_said_to_hold_under_a_day(monkeypatch):
    answers = dict(HEALTHY)
    answers["count(cgroup_cpus)"] = RuntimeError("timeout")
    client = Prom(answers, buildinfo={"data": {"application": "Prometheus"}})
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: client)
    out = io.StringIO()
    assert probe.check_prometheus(out, object(), 5) is client
    text = out.getvalue()
    assert ("scrape 60s; how far back data goes is unknown, because the 730d retention query "
            "failed (timeout)") in text
    assert "nothing older than 1d" not in text and "no-data, not 0%" not in text


def test_an_unconfigured_endpoint_fails_with_every_line_of_the_reason(monkeypatch):
    def unconfigured(cfg, timeout):
        raise ScopeError("no Prometheus endpoint configured\nFix any one of:\n"
                         "  - set SGPU_SCOPE_PROM_URL")

    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config", unconfigured)
    out = io.StringIO()
    assert probe.check_prometheus(out, object(), 5) is None
    lines = out.getvalue().splitlines()
    assert lines[0] == "prometheus  FAIL no Prometheus endpoint configured"
    assert lines[1].strip() == "Fix any one of:"
    assert lines[2].strip() == "- set SGPU_SCOPE_PROM_URL"


def test_an_unreachable_endpoint_fails_without_showing_its_credential(monkeypatch):
    client = Prom({"up": RuntimeError("connection refused")})
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: client)
    out = io.StringIO()
    assert probe.check_prometheus(out, object(), 5) is None
    text = out.getvalue()
    assert "FAIL https://***@prom.example.org/api/prom unreachable: connection refused" in text
    assert "s3cret" not in text


def test_a_reachable_server_reports_how_far_back_its_data_goes(monkeypatch):
    client = Prom(HEALTHY)
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: client)
    out = io.StringIO()
    assert probe.check_prometheus(out, object(), 5) is client
    text = out.getvalue()
    assert "scrape 60s; data found as far back as 730d" in text
    assert "they report no-data, not 0%" in text


def test_a_server_with_under_a_day_of_history_is_warned_about(monkeypatch):
    client = Prom({"up": [_row(1)]})
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: client)
    out = io.StringIO()
    assert probe.check_prometheus(out, object(), 5) is client
    text = out.getvalue()
    assert "data found as far back as warn nothing older than 1d" in text
    assert "no-data, not 0%" not in text


def test_labels_that_answer_as_configured_are_all_ok():
    out = io.StringIO()
    working = probe.check_labels(out, Prom(HEALTHY), 5)
    assert working == {"host_label": "host", "jobid_label": "jobid",
                       "gpu_job_join": "nvidia_gpu_jobId"}
    assert "labels      host ok;  jobid ok;  uuid ok" in out.getvalue()


def test_a_label_the_server_spells_differently_names_the_setting_to_change():
    answers = dict(HEALTHY)
    answers["count by (host) (cgroup_cpus)"] = []
    answers["count by (instance) (cgroup_cpus)"] = [_row(1, instance="n1:9100")]
    out = io.StringIO()
    working = probe.check_labels(out, Prom(answers), 5)
    assert working["host_label"] == "instance"
    assert "host absent (this server uses 'instance'; set [site] host_label)" in out.getvalue()


def test_a_label_nothing_answers_for_is_absent_without_a_suggestion():
    answers = dict(HEALTHY)
    answers["count by (jobid) (cgroup_cpus)"] = []
    answers["count by (uuid) (nvidia_gpu_jobId)"] = []
    out = io.StringIO()
    working = probe.check_labels(out, Prom(answers), 5)
    assert working["jobid_label"] is None and working["gpu_job_join"] is None
    text = out.getvalue()
    assert "jobid absent;" in text and "uuid absent" in text
    assert "this server uses" not in text


def _configured_label_fails():
    """HEALTHY, with the configured host label's query timing out and another label answering."""
    answers = dict(HEALTHY)
    answers["count by (host) (cgroup_cpus)"] = RuntimeError("timeout")
    answers["count by (instance) (cgroup_cpus)"] = [_row(1, instance="n1:9100")]
    return answers


def test_a_failed_label_query_is_unknown_and_no_other_label_takes_its_place():
    out = io.StringIO()
    working = probe.check_labels(out, Prom(_configured_label_fails()), 5)
    assert working["host_label"] == probe.Unanswered("timeout", "host label")
    text = out.getvalue()
    assert "host unknown: the host label query failed (timeout);" in text
    assert "instance" not in text and "host absent" not in text


def test_a_failed_candidate_query_stops_the_search_before_a_later_candidate():
    answers = dict(HEALTHY)
    answers["count by (jobid) (cgroup_cpus)"] = []
    answers["count by (slurm_job_id) (cgroup_cpus)"] = RuntimeError("timeout")
    answers["count by (job_id) (cgroup_cpus)"] = [_row(1, job_id="100")]
    working = probe.detect_labels(Prom(answers), 5)
    assert working["jobid_label"] == probe.Unanswered("timeout", "slurm_job_id label")


def test_a_failed_join_query_is_unknown_not_absent():
    answers = dict(HEALTHY)
    answers["count by (uuid) (nvidia_gpu_jobId)"] = RuntimeError("timeout")
    out = io.StringIO()
    working = probe.check_labels(out, Prom(answers), 5)
    assert working["gpu_job_join"] == probe.Unanswered("timeout", "uuid label")
    assert "uuid unknown: the uuid label query failed (timeout)" in out.getvalue()


def test_init_writes_no_other_label_when_the_configured_one_failed(monkeypatch):
    monkeypatch.setattr(probe, "run_capture", lambda cmd, timeout, what, soft=False: "")
    answers = _configured_label_fails()
    answers["count by (uuid) (nvidia_gpu_jobId)"] = RuntimeError("timeout")
    out, notes = io.StringIO(), io.StringIO()
    probe.emit_config(out, Prom(answers), config_module.get_config(), 5, notes=notes)
    site = config_module._toml.loads(out.getvalue())["site"]
    assert site == {"jobid_label": "jobid"}
    said = notes.getvalue()
    assert ("[site] host_label: not measured, because the host label query failed (timeout), "
            "so it is left out rather than replaced by another label") in said
    assert "[site] gpu_job_join: not measured, because the uuid label query failed" in said
    assert ("[site] cluster_label: not measured, because the job-to-GPU join was not measured"
            in said)
    assert "nothing answered" not in said


def test_a_series_that_lacks_the_label_does_not_count_as_carrying_it():
    answers = dict(HEALTHY)
    answers["count by (host) (cgroup_cpus)"] = [_row(1)]
    assert probe.detect_labels(Prom(answers), 5)["host_label"] is None


def test_host_coverage_counts_hosts_per_exporter_and_marks_failures_unknown():
    answers = dict(HEALTHY)
    answers["count(count by (host) (DCGM_FI_PROF_SM_ACTIVE))"] = RuntimeError("timeout")
    answers["count(count by (host) (nvidia_gpu_duty_cycle))"] = []
    assert probe.host_coverage(Prom(answers), 5) == {
        "cgroup": 40, "nvml": 0,
        "dcgm": probe.Unanswered("timeout", "DCGM_FI_PROF_SM_ACTIVE host count")}


@pytest.mark.parametrize("value", ["+Inf", "NaN", "12.5", "-3", "1e30", "junk"])
def test_a_host_count_that_is_no_count_is_unknown_and_the_probe_goes_on(value):
    answers = dict(HEALTHY)
    answers["count(count by (host) (DCGM_FI_PROF_SM_ACTIVE))"] = [_row(value)]
    out = io.StringIO()
    probe.check_labels(out, Prom(answers), 5)
    text = out.getvalue()
    assert "cgroup on 40 host(s);  nvml on 40 host(s);  dcgm on ? host(s)" in text
    assert ("dcgm host count unknown, because the DCGM_FI_PROF_SM_ACTIVE host count query "
            "failed (answered %r, which is no count)" % value) in text
    assert "sources     preference" in text


def test_an_unknown_host_count_is_shown_as_a_question_mark():
    answers = dict(HEALTHY)
    answers["count(count by (host) (DCGM_FI_PROF_SM_ACTIVE))"] = RuntimeError("timeout")
    out = io.StringIO()
    probe.check_labels(out, Prom(answers), 5)
    assert "dcgm on ? host(s)" in out.getvalue()


def test_a_thinly_covered_exporter_is_called_out_with_the_columns_it_costs():
    answers = dict(HEALTHY)
    answers["count(count by (host) (DCGM_FI_PROF_SM_ACTIVE))"] = [_row(2)]
    out = io.StringIO()
    probe.check_labels(out, Prom(answers), 5)
    text = out.getvalue()
    assert "cgroup on 40 host(s);  nvml on 40 host(s);  dcgm on 2 host(s)" in text
    assert 'dcgm is thin (2 of 40): SM_ACT%/TENSOR%/DRAM% will read "-"\n' in text
    assert "nvml is thin" not in text and "cgroup is thin" not in text


def test_thin_cgroup_coverage_points_at_the_jobstats_summary():
    answers = dict(HEALTHY)
    answers["count(count by (host) (cgroup_cpu_total_seconds))"] = [_row(3)]
    out = io.StringIO()
    probe.check_labels(out, Prom(answers), 5)
    assert ('cgroup is thin (3 of 40): running CPU%/MEM% will read "-"; '
            "the JS1: summary covers finished jobs") in out.getvalue()


def test_the_sources_section_names_the_preference_and_the_required_join():
    out = io.StringIO()
    probe.check_labels(out, Prom(HEALTHY), 5)
    text = out.getvalue()
    assert "sources     preference jobstats, dcgm, nvml" in text
    assert "jobstats serves GPU% GMEM_GB GMEM_TOTAL_GB" in text
    assert "the nvidia_gpu_jobId join is required whatever the preference" in text


def test_the_sources_section_names_a_configured_label_as_a_second_mapping(monkeypatch):
    monkeypatch.setattr("sgpu.scope.config.gpu_job_label", lambda: "hpc_job")
    out = io.StringIO()
    probe.check_labels(out, Prom(HEALTHY), 5)
    text = out.getvalue()
    assert ("the job-to-card mappings are the nvidia_gpu_jobId join and the hpc_job label on "
            "DCGM_FI_PROF_SM_ACTIVE; every GPU column needs one of them") in text
    assert "it is the only job-to-card mapping" not in text


def test_a_partition_glob_expands_against_what_sinfo_lists(monkeypatch):
    _slurm(monkeypatch, sinfo="gpu\ngpu_test\nkempner\n")
    assert probe._expand_partitions("kempner,gpu*", 5) == ["kempner", "gpu", "gpu_test"]


def test_a_partition_named_twice_is_listed_once(monkeypatch):
    _slurm(monkeypatch, sinfo="gpu\ngpu_test\n")
    assert probe._expand_partitions("gpu,gpu*", 5) == ["gpu", "gpu_test"]


def test_plain_partition_names_are_trimmed_and_kept_in_order(monkeypatch):
    _slurm(monkeypatch)
    assert probe._expand_partitions(" kempner , gpu ,", 5) == ["kempner", "gpu"]


def test_a_glob_that_matches_nothing_suggests_partitions_sharing_its_prefix(monkeypatch):
    _slurm(monkeypatch, sinfo="kempner\nkempner_h100\ngpu\n")
    with pytest.raises(ScopeError) as exc:
        probe._expand_partitions("kempnr*", 5)
    assert "no partition matches 'kempnr*'. Did you mean: kempner, kempner_h100?" in str(
        exc.value)


def test_a_glob_with_no_near_miss_says_how_to_list_partitions(monkeypatch):
    _slurm(monkeypatch, sinfo="gpu\n")
    with pytest.raises(ScopeError) as exc:
        probe._expand_partitions("zz*", 5)
    assert "'sinfo -o %R' lists them" in str(exc.value)


def test_sinfo_lines_without_a_state_are_ignored(monkeypatch):
    _slurm(monkeypatch, sinfo="n1 idle gpu:a100:4\nbroken\nn2 mixed\n")
    assert probe._partition_nodes("gpu", 5) == {"n1": ("idle", True, False),
                                               "n2": ("mixed", False, False)}


def _coverage_client(hosts_by_series, failing=(), join=()):
    def respond(query):
        if any(series in query for series in failing):
            return RuntimeError("timeout")
        if query == "nvidia_gpu_jobId":
            return [{"metric": {"host": host}, "value": [0, str(jobid)]} for host, jobid in join]
        if query.startswith("count by (host) ("):
            series = query[len("count by (host) ("):-1]
            return [{"metric": {"host": host}} for host in hosts_by_series.get(series, ())]
        return []

    return Prom(respond=respond)


def _line_for(text, series):
    return next(line for line in text.splitlines() if series in line).rstrip()


def test_cluster_wide_coverage_counts_hosts_per_series_without_judging_nodes(monkeypatch):
    _slurm(monkeypatch)
    client = _coverage_client({"cgroup_cpu_total_seconds": ["n1", "n2", "n3"],
                               "nvidia_gpu_duty_cycle": ["n1", "n2"]}, join=[("n1", 7)])
    out = io.StringIO()
    assert probe.report_column_coverage(out, client, 5) == 0
    text = out.getvalue()
    assert "coverage    cluster-wide (name a partition to see which nodes are missing)" in text
    assert _line_for(text, "cgroup_cpu_total_seconds").endswith("CPU%           3")
    assert _line_for(text, "nvidia_gpu_duty_cycle").endswith("GPU%           2")
    assert _line_for(text, "DCGM_FI_PROF_SM_ACTIVE").endswith("SM_ACT%        0")
    assert text.rstrip().endswith("sgpu scope probe --coverage PARTITION")
    assert _labels(text) == ["coverage", "cgroup", "nvml", "dcgm"]


def test_a_series_whose_query_fails_is_marked_rather_than_counted(monkeypatch):
    _slurm(monkeypatch)
    client = _coverage_client({"cgroup_cpu_total_seconds": ["n1"]},
                              failing=("DCGM_FI_PROF_SM_ACTIVE",))
    out = io.StringIO()
    probe.report_column_coverage(out, client, 5)
    assert _line_for(out.getvalue(), "DCGM_FI_PROF_SM_ACTIVE").endswith("query failed")


def test_a_failed_serving_query_makes_cluster_wide_coverage_incomplete(monkeypatch):
    _slurm(monkeypatch)
    client = _coverage_client({"cgroup_cpu_total_seconds": ["n1"]},
                              failing=("DCGM_FI_PROF_SM_ACTIVE",))
    out = io.StringIO()
    assert probe.report_column_coverage(out, client, 5) == 1
    text = out.getvalue()
    assert "unknown     coverage is incomplete: 1 required series did not answer" in text
    assert "the DCGM_FI_PROF_SM_ACTIVE query failed (timeout)" in text


def test_a_failed_join_query_makes_cluster_wide_coverage_incomplete(monkeypatch):
    _slurm(monkeypatch)
    client = _coverage_client({"cgroup_cpu_total_seconds": ["n1"]},
                              failing=("nvidia_gpu_jobId",))
    out = io.StringIO()
    assert probe.report_column_coverage(out, client, 5) == 1
    text = out.getvalue()
    assert "unknown     coverage is incomplete: 1 required series did not answer" in text
    assert "job->card join the nvidia_gpu_jobId query failed (timeout)" in text


def test_the_report_says_which_columns_jobstats_serves_for_finished_jobs(monkeypatch):
    _slurm(monkeypatch)
    out = io.StringIO()
    probe.report_column_coverage(out, _coverage_client({}), 5)
    assert "jobstats also serves GMEM_GB, GMEM_TOTAL_GB, GPU% for a finished job" in (
        out.getvalue())


def test_preferring_nvml_moves_the_columns_it_can_serve_and_drops_jobstats(monkeypatch):
    config_module.build_catalogs({}, ("nvml",), source.DEFAULT_HOST_PREFERENCE)
    serving = {(family, column) for family, rows in probe._coverage_series().items()
               for _series, column, is_serving in rows if is_serving}
    assert ("nvml", "GPU%") in serving and ("dcgm", "GPU%") not in serving
    assert ("dcgm", "SM_ACT%") in serving
    _slurm(monkeypatch)
    out = io.StringIO()
    probe.report_column_coverage(out, _coverage_client({}), 5)
    text = out.getvalue()
    assert "jobstats also serves" not in text
    assert _line_for(text, "nvidia_gpu_duty_cycle").lstrip().startswith("*")
    assert not _line_for(text, "DCGM_FI_DEV_GPU_UTIL").lstrip().startswith("*")


def test_the_end_time_comes_from_the_first_record_that_has_one(monkeypatch):
    monkeypatch.setattr(probe, "run_capture", lambda cmd, timeout, what, soft=False: (
        "COMPLETED|Unknown\nCOMPLETED|\nCOMPLETED|2026-08-04T14:37:04\n"))
    assert probe.job_ended(100, 5) == "2026-08-04T14:37:04"


def test_full_on_a_healthy_mapping_counts_every_claim_as_correct(monkeypatch):
    _slurm(monkeypatch, squeue="500|n1|gres/gpu:1\n501|n2|gres/gpu:1\n")
    client = Prom({"nvidia_gpu_jobId": [{"metric": {"host": "n1"}, "value": [0, "500"]},
                                        {"metric": {"host": "n2"}, "value": [0, "501"]}]})
    out = io.StringIO()
    probe.check_gpu_join(out, client, 5, full=True)
    text = out.getvalue()
    assert "every host running a GPU job is named by one of its own cards" in text
    assert "2 claim(s): 100% correct, 0% name a finished job, 0% name a job on another host" in text
    assert "mostly" not in text and "--full splits" not in text


def _site(monkeypatch, flavor="Prometheus"):
    _slurm(monkeypatch, windows={"now-2hours": SAMPLE_ROWS})
    client = Prom(HEALTHY, buildinfo={"data": {"application": flavor}})
    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config",
                        lambda cfg, timeout: client)
    return client


def test_a_healthy_site_reports_each_check_in_order_then_the_next_steps(monkeypatch, tmp_path):
    _site(monkeypatch, flavor="VictoriaMetrics")
    out = io.StringIO()
    status = probe.run(out, config_module.get_config(), str(tmp_path / "absent.toml"), 5)
    text = out.getvalue()
    assert status == 0
    assert _labels(text) == ["slurm", "jobstats", "config", "prometheus", "labels",
                             "coverage", "sources", "Next:"]
    assert "JS1: on 1 of 2 recent jobs" in text
    assert "https://***@prom.example.org/api/prom  reachable, VictoriaMetrics" in text
    assert "sgpu scope probe --coverage   per-column host coverage" in text


def test_without_an_endpoint_the_report_stops_after_the_slurm_checks(monkeypatch, tmp_path):
    _slurm(monkeypatch, windows={"now-2hours": SAMPLE_ROWS})

    def unconfigured(cfg, timeout):
        raise ScopeError("no Prometheus endpoint configured")

    monkeypatch.setattr("sgpu.scope.prometheus.client_from_config", unconfigured)
    out = io.StringIO()
    assert probe.run(out, config_module.get_config(), str(tmp_path / "absent.toml"), 5) == 1
    text = out.getvalue()
    assert _labels(text) == ["slurm", "jobstats", "config", "prometheus", "The"]
    assert "The Slurm sections above are unaffected" in text


def test_coverage_mode_ends_with_the_coverage_table_instead_of_next_steps(monkeypatch,
                                                                         tmp_path):
    client = _site(monkeypatch)
    client.respond = lambda query: ([{"metric": {"host": "n1"}}]
                                    if query.startswith("count by (host) (") else [])
    out = io.StringIO()
    status = probe.run(out, config_module.get_config(), str(tmp_path / "absent.toml"), 5,
                       coverage="")
    text = out.getvalue()
    assert status == 0
    assert "cluster-wide (name a partition" in text and "Next:" not in text
    assert _line_for(text, "cgroup_cpu_total_seconds").endswith("CPU%           1")


def test_init_mode_writes_the_config_and_keeps_its_notes_on_stderr(monkeypatch, tmp_path,
                                                                  capsys):
    _site(monkeypatch)
    monkeypatch.setattr("sgpu.scope.slurm.fetch", lambda ids, timeout: {})
    target = tmp_path / "site.toml"
    out = io.StringIO()
    status = probe.run(out, config_module.get_config(), str(target), 5, init=True)
    assert status == 0 and out.getvalue() == ""
    written = target.read_text()
    assert "#" not in written
    assert config_module.load_config(str(target)).site.jobid_label == "jobid"
    err = capsys.readouterr().err
    assert "detected values for odyssey only" in err
    assert "wrote %s" % target in err
    assert "labels      host ok" in err


def test_toml_mode_without_a_gpu_job_says_how_to_name_one(monkeypatch, tmp_path, capsys):
    _site(monkeypatch)
    monkeypatch.setattr("sgpu.scope.slurm.fetch", lambda ids, timeout: {})
    out = io.StringIO()
    status = probe.run(out, config_module.get_config(), str(tmp_path / "a.toml"), 5,
                       toml=True)
    assert status == 1
    assert out.getvalue() == ""
    err = capsys.readouterr().err
    assert "no recently finished GPU job to probe with" in err
    assert "sgpu scope probe --toml JOBID" in err and "prometheus" in err


def test_metrics_mode_lists_the_series_the_named_job_carries(monkeypatch, tmp_path,
                                                            gpu_record):
    client = _site(monkeypatch)
    client.respond = lambda query: ([_row(1, __name__="DCGM_FI_PROF_SM_ACTIVE")]
                                    if query.startswith("count by (__name__) ({UUID")
                                    else [])
    monkeypatch.setattr("sgpu.scope.slurm.fetch",
                        lambda ids, timeout: {gpu_record.jobid: gpu_record})
    monkeypatch.setattr("sgpu.scope.dcgm.discover_gpus",
                        lambda record, client, timeout, strict=False: [
                            {"uuid": "GPU-a", "node": "n1", "minor": "0", "model": "H100"}])
    out = io.StringIO()
    status = probe.run(out, config_module.get_config(), str(tmp_path / "a.toml"), 5,
                       metrics=True, jobid="100")
    text = out.getvalue()
    assert status == 0
    assert "metrics carried for job 100 (COMPLETED, 2 GPU(s), ran 01:00:00)" in text
    assert "Next:" not in text


def test_a_config_is_credited_with_exactly_the_sections_it_sets(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text("[defaults]\nworkers = 4\n\n[thresholds]\n")
    out = io.StringIO()
    probe.check_config(out, str(path))
    assert out.getvalue().rstrip().endswith("[defaults] [thresholds]")


def test_an_empty_config_file_reports_the_built_in_defaults(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text("")
    out = io.StringIO()
    probe.check_config(out, str(path))
    assert out.getvalue().rstrip().endswith("(defaults)")
