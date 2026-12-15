import dataclasses

import pytest

from sgpu.scope import dcgm, source
from sgpu.scope.errors import ScopeError


def test_naming_one_source_promotes_it_and_keeps_the_rest():
    assert source.parse_preference("dcgm") == ("dcgm", "jobstats", "nvml")
    assert source.parse_preference("nvml") == ("nvml", "jobstats", "dcgm")
    assert set(source.parse_preference("dcgm")) == set(source.SOURCES)


def test_an_order_may_be_given_in_full_or_comma_separated():
    assert source.parse_preference("jobstats,nvml") == ("jobstats", "nvml", "dcgm")
    assert source.parse_preference(["nvml", "dcgm"]) == ("nvml", "dcgm", "jobstats")


def test_a_repeated_name_is_not_repeated_in_the_order():
    assert source.parse_preference("dcgm,dcgm,jobstats") == ("dcgm", "jobstats", "nvml")


@pytest.mark.parametrize("bad", ["dgcm", "prometheus", "", [], 7, "dcgm,nvml,oops"])
def test_an_unknown_source_is_named_not_ignored(bad):
    with pytest.raises(ScopeError):
        source.parse_preference(bad)


def test_the_default_order_reproduces_the_old_hardcoded_jobstats_list():
    dcgm.set_preference(source.DEFAULT_PREFERENCE)
    assert dcgm.catalog().resolved.from_jobstats == {"GPU%", "GMEM_GB", "GMEM_TOTAL_GB"}
    assert dcgm.catalog().headers == ("SM_ACT%", "TENSOR%", "DRAM%", "POWER_W")


def test_exactly_one_provider_wins_each_column():
    for spec in (dcgm.catalog().all_specs):
        assert len([s for s in dcgm.catalog().all_specs if s.column == spec.column]) == 1


def test_naming_an_exporter_takes_the_column_off_jobstats():
    dcgm.set_preference(source.parse_preference("dcgm"))
    assert "GPU%" not in dcgm.catalog().resolved.from_jobstats
    assert dcgm.catalog().resolved.source_of("GPU%") == "dcgm"


def test_a_column_only_one_source_publishes_is_unaffected_by_the_order():
    dcgm.set_preference(source.parse_preference("nvml"))
    assert dcgm.catalog().resolved.source_of("SM_ACT%") == "dcgm"
    dcgm.set_preference(source.parse_preference("dcgm"))
    assert dcgm.catalog().resolved.source_of("SM_ACT%") == "dcgm"


def test_without_a_jobstats_summary_the_column_falls_through_to_an_exporter():
    resolution = source.resolve(dcgm.catalog().metrics, source.DEFAULT_PREFERENCE, jobstats_columns=())
    assert resolution.from_jobstats == frozenset()
    assert resolution.source_of("GPU%") in ("dcgm", "nvml")


def test_the_leading_exporter_skips_jobstats():
    assert source.resolve(dcgm.catalog().metrics, ("jobstats", "dcgm", "nvml")).leading_exporter() == "dcgm"
    assert source.resolve(dcgm.catalog().metrics, ("jobstats", "nvml", "dcgm")).leading_exporter() == "nvml"


def test_each_source_has_its_own_default_view():
    dcgm.set_preference(source.parse_preference("dcgm"))
    assert [s.column for s in dcgm.default_view("summary")] == [
        "GPU%", "SM_ACT%", "TENSOR%", "DRAM%", "POWER_W", "TEMP_C", "TEMPmax_C"]
    dcgm.set_preference(source.parse_preference("nvml"))
    nvml_view = [s.column for s in dcgm.default_view("summary")]
    assert "SM_ACT%" not in nvml_view and "GPU%" in nvml_view
    assert "GMEM_GB" in nvml_view
    assert {"TEMP_C", "TEMPmax_C"} <= set(nvml_view)
    assert {s.family for s in dcgm.default_view("summary")} == {"nvml"}


def test_all_metrics_is_scoped_to_the_active_source():
    dcgm.set_preference(source.parse_preference("nvml"))
    families = {s.family for s in dcgm.default_view("extended")}
    assert families == {"nvml"}


def test_provenance_groups_columns_by_source_in_preference_order():
    dcgm.set_preference(source.DEFAULT_PREFERENCE)
    groups = dcgm.catalog().resolved.by_source()
    assert [name for name, _ in groups] == ["jobstats", "dcgm"]
    jobstats_columns = dict(groups)["jobstats"]
    assert jobstats_columns == ("GPU%", "GMEM_GB", "GMEM_TOTAL_GB")


def test_the_running_view_does_not_credit_a_jobstats_summary_it_cannot_have():
    from sgpu.scope.report import gpu_source_line
    dcgm.set_preference(source.DEFAULT_PREFERENCE)
    specs = dcgm.catalog().default_specs
    assert "jobstats" in gpu_source_line(specs, have_jobstats=True)
    assert "jobstats" not in gpu_source_line(specs, have_jobstats=False)


def test_no_gpu_specs_means_no_provenance_line():
    from sgpu.scope.report import gpu_source_line, source_pair
    assert gpu_source_line(None) == ""
    assert source_pair(None) == []


def test_a_finished_selection_says_the_numbers_are_folded():
    from sgpu.scope.report import sampled_pair
    (_label, text), = sampled_pair(dcgm.catalog().default_specs, unfinished=False, average=False)
    assert text == "GPU metrics averaged over each job's whole runtime"


def test_an_unfinished_selection_says_scrape_and_names_the_alternative():
    from sgpu.scope.report import sampled_pair
    (_label, text), = sampled_pair(dcgm.catalog().default_specs, unfinished=True, average=False)
    assert "most recent scrape" in text and "not averaged" in text
    assert "--runtime-avg" in text


def test_avg_makes_an_unfinished_selection_read_as_folded():
    from sgpu.scope.report import sampled_pair
    (_label, text), = sampled_pair(dcgm.catalog().default_specs, unfinished=True, average=True)
    assert text == "GPU metrics averaged over each job's whole runtime"
    assert "scrape" not in text


def test_the_host_caveat_appears_only_where_it_could_mislead():
    from sgpu.scope import cpu
    from sgpu.scope.report import sampled_pair
    (_l, with_host), = sampled_pair(dcgm.catalog().default_specs, True, False,
                                    host_specs=cpu.catalog().default_specs)
    (_l, gpu_only), = sampled_pair(dcgm.catalog().default_specs, True, False)
    assert "CPU%/MEM%" in with_host and "CPU%/MEM%" not in gpu_only
    (_l, folded), = sampled_pair(dcgm.catalog().default_specs, False, False,
                                 host_specs=cpu.catalog().default_specs)
    assert "CPU%/MEM%" not in folded


def test_no_gpu_specs_means_no_sampled_line():
    from sgpu.scope.report import sampled_pair
    assert sampled_pair(None, unfinished=True, average=False) == []
    assert sampled_pair([], unfinished=False, average=False) == []


def test_host_columns_have_their_own_axis():
    from sgpu.scope import cpu
    assert source.parse_preference("cgroup", "[host] source",
                                   source.HOST_SOURCES) == ("cgroup", "jobstats", "slurm")
    with pytest.raises(ScopeError):
        source.parse_preference("dcgm", "[host] source", source.HOST_SOURCES)
    assert cpu.catalog().resolved.source_of("CPU%") == "jobstats"


def test_the_host_preference_moves_cpu_and_mem():
    from sgpu.scope import cpu
    cpu.set_preference(("cgroup", "jobstats"))
    assert cpu.catalog().resolved.source_of("CPU%") == "cgroup"
    assert cpu.catalog().resolved.from_jobstats == frozenset()


def test_the_source_line_names_the_host_columns_first():
    from sgpu.scope import cpu
    from sgpu.scope.report import gpu_source_line
    line = gpu_source_line(dcgm.catalog().default_specs, host_specs=cpu.catalog().default_specs)
    assert line.index("CPU%") < line.index("GPU%")
    assert "MEM%" in line


def test_a_name_claimed_by_both_catalogs_is_rejected_not_guessed():
    from sgpu.scope import config as config_module
    from sgpu.scope import cpu
    assert dcgm.spec_named("mem").header == "GMEM_GB"
    assert cpu.spec_named("mem").header == "MEM%"
    with pytest.raises(ScopeError) as exc:
        config_module._metrics({"summary": ["cpu", "mem"]})
    assert "gmem_gb" in str(exc.value) and "mem%" in str(exc.value)


def _slurm_record(state, duration=3480):
    from sgpu.scope.slurm import JobRecord
    return JobRecord(jobid="1", state=state, name="t", runtime="00:58:00", nodes="1",
                     gpus=1, stats={}, start=0, end=duration, duration=duration,
                     jobid_raw="1", cluster="", user="u")


def _slurm_metrics(total_cpu_s, duration=3480, cores=16):
    from sgpu.scope.extra_metric import SlurmMetrics
    return SlurmMetrics(jobid="1", gpus=1, total_cpu_s=total_cpu_s,
                        cpu_time_s=duration * cores,
                        used_mem_bytes=8e9, req_mem_bytes=16e9)


@pytest.mark.parametrize("state", ["RUNNING", "COMPLETED"])
def test_zero_cpu_seconds_is_not_gathered_rather_than_idle(state):
    from sgpu.scope.job_ave_stats import accounted
    assert accounted(_slurm_metrics(0.0), _slurm_record(state)) is False
    assert accounted(_slurm_metrics(30000.0), _slurm_record(state)) is True


def test_slurm_figures_are_job_totals_under_one_entry():
    from sgpu.scope.job_ave_stats import SLURM_NODE, slurm_host_map
    from sgpu.scope.jobstats import jobstats_metrics
    nodes = slurm_host_map(_slurm_metrics(30000.0), 3480)
    assert list(nodes) == [SLURM_NODE]
    assert jobstats_metrics({"total_time": 3480, "nodes": nodes}, 1).known() == {
        "CPU%": 54, "MEM%": 50}


def test_naming_slurm_replaces_the_jobstats_summary_rather_than_filling_gaps():
    from sgpu.scope.job_ave_stats import apply_slurm_host
    record = _slurm_record("COMPLETED")
    record.stats = {"total_time": 3480,
                    "nodes": {"node01": {"total_time": 999.0, "cpus": 8,
                                         "used_memory": 1e9, "total_memory": 2e9,
                                         "gpu_utilization": {"0": 90}}}}
    apply_slurm_host({"1": record}, ["1"], None, override=True)
    node = record.stats["nodes"]["node01"]
    assert "total_time" not in node and "cpus" not in node
    assert node["gpu_utilization"] == {"0": 90}


def test_a_node_holding_only_its_memory_allocation_gets_no_slurm_totals_beside_it(
        monkeypatch):
    from sgpu.scope import extra_metric, models
    from sgpu.scope.job_ave_stats import SLURM_NODE, apply_slurm_host
    from sgpu.scope.jobstats import jobstats_capacity, jobstats_metrics
    record = _slurm_record("COMPLETED")
    record.stats = {"total_time": 3480, "nodes": {"node01": {
        "total_memory": 16e9, "gpu_utilization": {"0": 90}}}}
    monkeypatch.setattr(extra_metric, "collect",
                        lambda jobids, timeout, **_kw: {"1": _slurm_metrics(30000.0)})
    assert apply_slurm_host({"1": record}, ["1"]) == 0
    assert list(record.stats["nodes"]) == ["node01"]
    assert SLURM_NODE not in record.stats["nodes"]
    assert jobstats_capacity(record.stats) == (0, 16e9)
    got = jobstats_metrics(record.stats, record.gpus)
    assert got.state("CPU%") == got.state("MEM%") == models.UNKNOWN
    assert "for node01" in got.by_header["CPU%"].reason
    assert "for node01" in got.by_header["MEM%"].reason
    assert got.known() == {"GPU%": 90}


def test_a_blank_running_cpu_says_why(capsys):
    from sgpu.scope.job_ave_stats import note_missing_host_series
    running, finished = _slurm_record("RUNNING"), _slurm_record("COMPLETED")
    note_missing_host_series({"1": running}, ["1"])
    assert "no cgroup_* series covers them" in capsys.readouterr().err
    note_missing_host_series({"1": finished}, ["1"])
    running.stats = {"total_time": 60, "nodes": {"n1": {"total_time": 30.0, "cpus": 1}}}
    note_missing_host_series({"1": running}, ["1"])
    assert capsys.readouterr().err == ""


def test_every_resolved_spec_agrees_with_its_uuid_label():
    from sgpu.scope.dcgm import MetricSpec
    with pytest.raises(ValueError):
        MetricSpec("x", "X%", "nvidia_gpu_x", 1, 0, "all", family="nvml")


def test_the_catalog_exports_no_resolved_view_to_import_by_value():
    from sgpu.scope import cpu, dcgm
    for module, declaration in ((dcgm, "METRICS"), (cpu, "CGROUP_METRICS")):
        exported = {n for n in vars(module)
                    if n.isupper() and not n.startswith("_") and n != declaration}
        views = {f.name.upper() for f in dataclasses.fields(module.catalog())}
        assert not exported & views, (
            "%s exports a resolved view as a module global again: %s"
            % (module.__name__, ", ".join(sorted(exported & views))))
        assert declaration in vars(module)


def test_a_held_catalog_is_a_consistent_snapshot_not_a_torn_one():
    from sgpu.scope import dcgm
    before = dcgm.catalog()
    dcgm.set_preference(("dcgm", "jobstats", "nvml"))
    after = dcgm.catalog()
    assert after is not before
    assert "GPU%" not in after.resolved.from_jobstats
    assert "GPU%" in before.resolved.from_jobstats
    for held in (before, after):
        summary = {s.column for s in held.gpu_summary_specs}
        assert not summary & held.resolved.from_jobstats
        assert set(held.headers) == {s.header for s in held.gpu_summary_specs}
