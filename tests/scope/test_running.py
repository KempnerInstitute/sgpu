import io
import os
import time

import pytest

from sgpu.scope import dcgm, running, slurm
from sgpu.scope import timeseries as ts
from sgpu.scope.cpu import host_stats_many
from sgpu.scope.dcgm import spec_named, window_query
from sgpu.scope.errors import ScopeError
from sgpu.scope.job_ave_stats import synthesize_stats
from sgpu.scope.jobstats import GIB, jobstats_metrics
from sgpu.scope.report import (
    RenderOptions,
    running_combined_timeseries,
    running_cpu_timeseries,
    running_timeseries,
)
from sgpu.scope.running import (
    SQUEUE_FIELD_COUNT,
    SQUEUE_FORMAT,
    Gpu,
    RunningSelection,
    build_columns,
    clip_to_job,
    collect_instant,
    default_running_specs,
    discover_gpus,
    extended_running_specs,
    fetch_jobs,
    filter_by_elapsed,
    format_duration,
    gpu_labels,
    job_sort_key,
    note_missing_gpu_join,
    parse_duration,
    parse_squeue,
    parse_start_time,
    per_node_pooled,
    range_window,
    requested_gpus,
    timeseries_step,
)
from sgpu.scope.slurm import JobRecord, run_capture
from tests.digits import year_spelled


def _render_running_cpu(jobs, client, options, out, workers=1):
    match = ts.UnitFilter(options.nodename)
    collected = ts.running_host(jobs, client, None, workers=workers,
                                window=options.window,
                                host_specs=options.cgroup_specs, match=match)
    running_cpu_timeseries(collected, ts.running_host_order(jobs, collected),
                           options, out=out)
    match.check()

def squeue_line(raw="1", disp="1", user="alice", node="node01", group="g", name="n",
                gres="gpu:1", cpus="8", start="2026-07-24T09:00:00",
                account="kempner_lab", partition="gpu") -> str:
    fields = [raw, disp, user, node, group, gres, cpus, start, account, partition, name]
    assert len(fields) == SQUEUE_FIELD_COUNT, (
        "this helper builds %d fields; SQUEUE_FORMAT asks for %d"
        % (len(fields), SQUEUE_FIELD_COUNT))
    return "|".join(fields)


ARRAY_LINE = squeue_line("34843629", "34843528_6", "alice", "holygpu01", "kempner",
                         "train", "gpu:1", "16", "2026-07-24T09:00:00")
PLAIN_LINE = squeue_line("34622920", "34622920", "bob", "holygpu02", "kempner",
                         "infer", "gpu:2", "8", "2026-07-24T10:00:00")


def test_parse_squeue_keys_on_the_raw_id_for_array_elements():
    jobs = parse_squeue(ARRAY_LINE)
    assert list(jobs) == [34843629]
    assert jobs[34843629]["jobid"] == "34843528_6"
    assert jobs[34843629]["user"] == "alice"


def test_parse_squeue_raw_and_display_agree_for_plain_jobs():
    jobs = parse_squeue(PLAIN_LINE)
    assert list(jobs) == [34622920]
    assert jobs[34622920]["jobid"] == "34622920"


def test_parse_squeue_skips_headers_short_and_unparseable_lines():
    text = "\n".join(["JOBID|...", "", "too|few|fields",
                     squeue_line(raw="notanid"), PLAIN_LINE])
    assert list(parse_squeue(text)) == [34622920]


def test_squeue_format_asks_for_gres_not_the_group_id():
    assert "%b" in SQUEUE_FORMAT and "%G" not in SQUEUE_FORMAT


def test_parse_squeue_reads_the_account_and_partition():
    job = parse_squeue(squeue_line(account="kempner_demo_lab",
                                   partition="kempner_h100"))[1]
    assert job["account"] == "kempner_demo_lab"
    assert job["partition"] == "kempner_h100"


def test_the_squeue_format_and_the_parser_agree_on_how_many_fields():
    assert SQUEUE_FIELD_COUNT == len(SQUEUE_FORMAT.split("|"))
    assert SQUEUE_FORMAT.endswith("|%a|%P|%j")
    assert list(parse_squeue(squeue_line(raw="7", disp="7"))) == [7]


def test_parse_squeue_records_the_gres_request():
    assert parse_squeue(ARRAY_LINE)[34843629]["gres"] == "gpu:1"


def test_parse_squeue_keeps_the_whole_nodelist():
    line = squeue_line(node="holygpu8a[10402,10404]", gres="gpu:2")
    assert parse_squeue(line)[1]["node"] == "holygpu8a[10402,10404]"


def test_parse_squeue_tolerates_a_missing_start_time():
    line = squeue_line(start="N/A")
    job = parse_squeue(line)[1]
    assert job["start_epoch"] is None and job["elapsed_seconds"] is None


def test_parse_start_time_rejects_non_timestamps():
    assert parse_start_time("Unknown") == (None, None)
    epoch, elapsed = parse_start_time("2026-07-24T09:00:00")
    assert epoch is not None and elapsed is not None


@pytest.mark.parametrize("start", year_spelled("2026-07-24T09:00:00"), ids=ascii)
def test_a_start_time_in_digits_other_than_ascii_is_no_start(start):
    assert parse_start_time(start) == (None, None)


def test_filter_by_elapsed_drops_short_and_startless_jobs(capsys):
    jobs = {1: {"jobid": "1", "elapsed_seconds": 7200},
            2: {"jobid": "2", "elapsed_seconds": 60},
            3: {"jobid": "3", "elapsed_seconds": None}}
    assert list(filter_by_elapsed(jobs, 3600)) == [1]
    assert "no usable start time for job 3" in capsys.readouterr().err


def test_job_sort_key_groups_array_elements_numerically():
    ids = ["34843528_10", "34622920", "34843528_2", "34843527"]
    jobs = [{"jobid": j} for j in ids]
    ordered = [j["jobid"] for j in sorted(jobs, key=job_sort_key)]
    assert ordered == ["34622920", "34843527", "34843528_2", "34843528_10"]


def test_job_sort_key_puts_a_plain_job_before_its_own_array_elements():
    assert job_sort_key({"jobid": "100"}) < job_sort_key({"jobid": "100_0"})


def test_job_sort_key_survives_a_non_numeric_id():
    assert job_sort_key({"jobid": "weird"})[0] > 0


def test_gpu_labels_names_whole_cards_by_minor():
    found = [("GPU-aaa", 1, "node01", 0), ("GPU-bbb", 1, "node01", 3)]
    assert gpu_labels(found) == {"GPU-aaa": "GPU 0", "GPU-bbb": "GPU 3"}


def test_gpu_labels_enumerates_mig_siblings_sharing_a_minor():
    found = [("MIG-zzz", 1, "node01", 0), ("MIG-aaa", 1, "node01", 0)]
    labels = gpu_labels(found)
    assert labels == {"MIG-aaa": "MIG 0.0", "MIG-zzz": "MIG 0.1"}


def test_gpu_labels_leaves_a_lone_slice_unnumbered():
    assert gpu_labels([("MIG-aaa", 1, "node01", 0)]) == {"MIG-aaa": "MIG 0"}


def test_gpu_labels_keeps_the_same_minor_on_two_hosts_distinct():
    found = [("GPU-aaa", 1, "node01", 0), ("GPU-bbb", 1, "node02", 0)]
    labels = gpu_labels(found)
    assert len(labels) == 2 and set(labels.values()) == {"GPU 0"}


def test_csv_id_is_the_bare_minor_for_a_card_and_dotted_for_a_slice():
    assert Gpu("u", 1, "n", 2, "GPU 2").csv_id == "2"
    assert Gpu("u", 1, "n", 2, "MIG 2.1").csv_id == "2.1"


@pytest.mark.parametrize("text,seconds", [
    ("30s", 30), ("5m", 300), ("2h", 7200), ("7d", 604800), ("0s", 0)])
def test_parse_duration(text, seconds):
    assert parse_duration(text) == seconds


@pytest.mark.parametrize("bad", ["5", "m", "1w", "-5m", "5 m", ""])
def test_parse_duration_rejects_junk(bad):
    with pytest.raises(ScopeError):
        parse_duration(bad)


def test_format_duration_round_trips_whole_units():
    for text in ("30s", "5m", "2h", "7d"):
        assert format_duration(parse_duration(text)) == text


def test_timeseries_step_never_finer_than_the_scrape_interval():
    assert timeseries_step(600, 60) == 60
    assert timeseries_step(600, 60, requested=5) == 5
    assert timeseries_step(10_000_000, 60) > 60


def test_a_window_is_the_end_of_the_run_not_the_start():
    start, end = 1000, 1000 + 86400
    assert range_window(start, end, 3600, 60)[0] == end - 3600
    assert range_window(start, end, None, 60)[0] == start
    assert range_window(start, end, 0, 60)[0] == start
    assert range_window(start, end, 999_999, 60)[0] == start


def test_a_windowed_query_keeps_its_resolution():
    week = 7 * 86400
    assert timeseries_step(week, 60) > 60
    assert timeseries_step(3600, 60) == 60
    assert range_window(0, week, 3600, 60)[1] == 60


def test_a_window_lands_on_the_runs_own_sample_grid():
    start, step = 1785521696, 60
    for end in range(start + 86400, start + 86400 + step):
        begin, span = range_window(start, end, 3600, step)
        assert span == step
        assert (begin - start) % step == 0
        assert 3600 <= end - begin < 3600 + step


def test_live_catalog_column_order_and_membership():
    assert [h for _k, h, _d in build_columns(default_running_specs())] == [
        "GPU%", "SM_ACT%", "TENSOR%", "DRAM%", "POWER_W", "GMEM_GB", "GMEM%"]


def test_gpu_utilization_is_always_present_in_the_live_view():
    assert "GPU%" in [h for _k, h, _d in build_columns(default_running_specs())]
    assert "GPU%" in [h for _k, h, _d in build_columns(extended_running_specs())]


def test_total_memory_is_queried_but_not_shown():
    assert any(s.header == "GMEM_TOTAL_GB" for s in default_running_specs())
    assert "GMEM_TOTAL_GB" not in [h for _k, h, _d in build_columns(default_running_specs())]


def test_extended_catalog_excludes_delta_reduced_counters():
    assert all(s.reducer != "delta" for s in extended_running_specs())
    assert any(s.reducer == "delta" for s in dcgm.catalog().all_specs), "fixture assumes one exists"


def test_live_and_dcgm_render_identical_columns():
    from sgpu.scope.dcgm import columns_for
    assert build_columns(default_running_specs()) == columns_for(dcgm.catalog().default_specs)


def test_gmem_percent_is_per_gpu_and_handles_a_missing_total():
    from sgpu.scope.dcgm import DERIVED_COLUMNS
    mem_pct = DERIVED_COLUMNS[0].fn
    assert mem_pct({"mem": 20.0, "memtot": 80.0}) == 25.0
    assert mem_pct({"mem": 20.0, "memtot": 0}) is None
    assert mem_pct({"mem": None, "memtot": 80.0}) is None


def test_clip_applies_to_both_card_labels():
    duty, smact = spec_named("duty"), dcgm.catalog().spec_by_header["SM_ACT%"]
    assert clip_to_job(duty, 42) == "nvidia_gpu_jobId == 42"
    assert clip_to_job(smact, 42).startswith("on(UUID) label_replace(nvidia_gpu_jobId == 42")


def test_the_screens_clip_names_only_the_jobs_cards():
    smact = dcgm.catalog().spec_by_header["SM_ACT%"]
    assert 'nvidia_gpu_jobId{uuid=~"^(GPU-a)$"} == 42' in clip_to_job(smact, 42, ["GPU-a"])


def test_clipped_window_query_is_well_formed():
    duty = spec_named("duty")
    query = window_query(duty, ["GPU-a"], 900, clip=clip_to_job(duty, 42))
    assert query == ('avg_over_time((nvidia_gpu_duty_cycle{uuid=~"^(GPU-a)$"} '
                     'and nvidia_gpu_jobId == 42)[900s:])')


def test_unclipped_window_query_is_unchanged():
    smact = dcgm.catalog().spec_by_header["SM_ACT%"]
    assert window_query(smact, ["GPU-a"], 900) == window_query(
        smact, ["GPU-a"], 900, clip=None)


def test_selection_describe_mentions_the_runtime_floor():
    assert "1h" in RunningSelection(min_elapsed=3600).describe()
    assert RunningSelection(jobids=["1", "2"]).describe() == "2 job ID(s)"


def test_describe_omits_user_and_partition_but_describe_filters_names_them():
    sel = RunningSelection(partition="kempner", user="alice", min_elapsed=600)
    assert sel.describe() == "running, longer than 10m"
    assert sel.describe_filters() == (
        "user alice, partition kempner, running, longer than 10m")


def test_describe_filters_says_all_users_when_unfiltered():
    sel = RunningSelection(partition="kempner", user=None, min_elapsed=600)
    assert sel.describe_filters().startswith("all users, partition kempner")


def _squeue_cmd(monkeypatch, selection, stdout=""):
    seen = []

    def capture(cmd, *_a, **_kw):
        seen.append(cmd)
        return stdout

    monkeypatch.setattr(running, "run_capture", capture)
    fetch_jobs(selection, None)
    return seen[-1]


def test_every_filter_reaches_squeue(monkeypatch):
    cmd = _squeue_cmd(monkeypatch, RunningSelection(
        user="alice", account="kempner_dev", partition="kempner_h100"))
    assert cmd[cmd.index("-A") + 1] == "kempner_dev"
    assert cmd[cmd.index("-p") + 1] == "kempner_h100"
    assert cmd[cmd.index("-u") + 1] == "alice"


def test_an_unset_filter_reaches_squeue_as_nothing(monkeypatch):
    cmd = _squeue_cmd(monkeypatch, RunningSelection(user="alice"))
    assert "-A" not in cmd and "-p" not in cmd


def test_an_inherited_slurm_time_format_does_not_hide_a_running_job(monkeypatch):
    monkeypatch.setenv("SLURM_TIME_FORMAT", "relative")
    began = time.localtime(time.time() - 3600)
    printed = {"standard": time.strftime("%Y-%m-%dT%H:%M:%S", began),
               "relative": time.strftime("%H:%M:%S", began)}

    class Squeue:
        returncode = 0

        def __init__(self, cmd, **kwargs):
            wanted = (kwargs.get("env") or os.environ).get("SLURM_TIME_FORMAT", "standard")
            self.out = squeue_line(start=printed[wanted]) + "\n"

        def communicate(self, timeout=None):
            return self.out, ""

    monkeypatch.setattr(running, "run_capture", run_capture)
    monkeypatch.setattr(slurm.subprocess, "Popen", Squeue)
    jobs = fetch_jobs(RunningSelection(min_elapsed=0), None)
    assert list(jobs) == [1]
    assert 3500 < jobs[1]["elapsed_seconds"] < 3700


def test_explicit_job_ids_bypass_the_account_filter(monkeypatch):
    cmd = _squeue_cmd(monkeypatch,
                      RunningSelection(jobids=["1"], account="kempner_dev"),
                      stdout=squeue_line(raw="1", disp="1"))
    assert "-A" not in cmd and "-j" in cmd


def test_describe_filters_names_the_account_too():
    sel = RunningSelection(account="kempner_dev", partition="kempner",
                           user="alice", min_elapsed=600)
    assert sel.describe_filters() == (
        "user alice, account kempner_dev, partition kempner, running, longer than 10m")


def test_widening_hints_cover_only_the_active_filters():
    assert RunningSelection(user="alice", partition="p", min_elapsed=600).widening_hints() == [
        "set --min-elapsed 0s to include jobs that just started",
        "drop -p to search every partition"]
    assert RunningSelection(user="alice", account="a", partition="p",
                            min_elapsed=600).widening_hints() == [
        "set --min-elapsed 0s to include jobs that just started",
        "drop -A to search every account",
        "drop -p to search every partition"]
    assert RunningSelection(user=None, partition=None, min_elapsed=0).widening_hints() == []


def test_the_user_filter_is_never_widened_by_a_hint():
    for selection in (RunningSelection(user="alice", partition="p", min_elapsed=600),
                      RunningSelection(user="alice", partition=None, min_elapsed=0)):
        assert not [hint for hint in selection.widening_hints() if "-a" in hint]
    assert RunningSelection(user="alice", partition=None, min_elapsed=0).widening_hints() == []


def test_explicit_job_ids_keep_the_plain_description():
    sel = RunningSelection(jobids=["1"], user="alice", account="a", partition="p")
    assert sel.describe_filters() == "1 job ID(s)"


class JobstatsClient:
    def __init__(self, host="node01", minor="0", gpu_series=True):
        self.host, self.minor, self.gpu_series = host, minor, gpu_series
        self.queries = []
        self.sampling_period = 60

    def query(self, query, at, timeout=None):
        self.queries.append(query)
        host_values = {
            "cgroup_cpus": 2,
            "cgroup_cpu_total_seconds": 150,
            "cgroup_memory_rss_bytes": 8 * GIB,
            "cgroup_memory_total_bytes": 16 * GIB,
        }
        for name, value in host_values.items():
            if name in query:
                return [{"metric": {"host": self.host + ":9306"}, "value": [at, str(value)]}]
        if not self.gpu_series:
            return []
        gpu_values = {
            "nvidia_gpu_duty_cycle": 70,
            "nvidia_gpu_memory_used_bytes": 40 * GIB,
            "nvidia_gpu_memory_total_bytes": 80 * GIB,
        }
        for name, value in gpu_values.items():
            if name in query:
                return [{"metric": {"host": self.host, "minor_number": self.minor},
                         "value": [at, str(value)]}]
        return []


def _running(**kw):
    base = dict(jobid="100_6", state="RUNNING", name="train", runtime="00:01:40", nodes="1",
                gpus=1, stats={}, start=1000, end=1100, duration=100, jobid_raw="12345",
                cluster="odyssey", user="alice")
    base.update(kw)
    return JobRecord(**base)


def test_synthesize_stats_feeds_jobstats_metrics():
    stats = synthesize_stats(_running(), JobstatsClient())
    assert jobstats_metrics(stats, gpus=1).known() == {"CPU%": 75, "MEM%": 50,
                                                "GPU%": 70, "GMEM%": 50}


def test_synthesize_stats_queries_the_raw_job_id():
    client = JobstatsClient()
    synthesize_stats(_running(), client)
    assert all("12345" in q for q in client.queries)
    assert not any("100_6" in q for q in client.queries)


def test_synthesize_stats_shapes_gpu_maps_by_minor_string():
    stats = synthesize_stats(_running(), JobstatsClient(minor="3"))
    node = stats["nodes"]["node01"]
    assert node["gpu_utilization"] == {"3": 70.0}
    assert node["gpu_used_memory"] == {"3": 40 * GIB}


def test_synthesize_stats_rounds_like_the_stored_summary():
    stats = synthesize_stats(_running(), JobstatsClient())
    node = stats["nodes"]["node01"]
    assert isinstance(node["cpus"], int)
    assert isinstance(node["used_memory"], int)
    assert node["gpu_utilization"]["0"] == round(node["gpu_utilization"]["0"], 1)


def test_synthesize_stats_skips_gpu_queries_for_a_cpu_only_job():
    client = JobstatsClient()
    stats = synthesize_stats(_running(gpus=0), client)
    assert not any("nvidia_gpu" in q for q in client.queries)
    got = jobstats_metrics(stats, gpus=0)
    assert got.value("GPU%") is None and got.value("GMEM%") is None


def test_synthesize_stats_returns_empty_without_a_usable_window():
    assert synthesize_stats(_running(duration=None), JobstatsClient()) == {}
    assert synthesize_stats(_running(jobid_raw=""), JobstatsClient()) == {}


def test_synthesize_stats_degrades_instead_of_raising():
    class Broken:
        sampling_period = 60

        def query(self, *a, **kw):
            raise RuntimeError("prometheus is down")

    assert synthesize_stats(_running(), Broken()) == {}


def test_fill_running_leaves_a_finished_job_alone():
    from sgpu.scope.job_ave_stats import fill_running
    stored = {"total_time": 1, "nodes": {}}
    records = {"1": _running(state="COMPLETED", stats=stored)}
    assert fill_running(records, ["1"], JobstatsClient()) == 0
    assert records["1"].stats is stored


def test_fill_running_fills_only_unsummarised_running_jobs():
    from sgpu.scope.job_ave_stats import fill_running
    records = {"1": _running(), "2": _running(state="COMPLETED")}
    assert fill_running(records, ["1", "2"], JobstatsClient()) == 1
    assert records["1"].stats and not records["2"].stats


def test_live_timeseries_uses_the_schema_plot_reads():
    jobs = {1: {"jobid": "100_6", "user": "alice", "node": "node01", "name": "train"}}
    gpus = {"GPU-a": Gpu("GPU-a", 1, "node01", 3, "GPU 3")}
    samples = {"GPU-a": {1000: {"duty": 90.0, "mem": 10.0, "memtot": 80.0}}}
    out = io.StringIO()
    running_timeseries(jobs, samples, gpus, default_running_specs(), RenderOptions(), out=out)
    lines = out.getvalue().splitlines()
    assert lines[0].startswith("JOBID,USER,EPOCH,TIME,NODE,GPU,")
    assert lines[1].startswith("100_6,alice,1000,")
    assert lines[1].endswith("12.5")


def test_live_cpu_timeseries_uses_the_schema_plot_reads():
    class Client:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            if "cgroup_cpus" in query:
                return [{"metric": {"jobid": "100", "host": "node01:9100"}, "value": [at, "4"]}]
            if "cgroup_memory_total_bytes" in query:
                return [{"metric": {"jobid": "100", "host": "node01:9100"},
                         "value": [at, str(8 * GIB)]}]
            return []

        def query_range(self, query, start, end, step, timeout=None):
            if "cgroup_cpu_total_seconds" in query:
                return [{"metric": {"host": "node01:9100"}, "values": [[1000, "3"]]}]
            if "cgroup_memory_rss_bytes" in query:
                return [{"metric": {"host": "node01:9100"}, "values": [[1000, str(2 * GIB)]]}]
            return []

    jobs = {100: {"jobid": "100_6", "user": "alice", "start_epoch": 940, "elapsed_seconds": 60}}
    out = io.StringIO()
    _render_running_cpu(jobs, Client(), RenderOptions(), out)
    lines = out.getvalue().splitlines()
    assert lines[0] == "JOBID,USER,EPOCH,TIME,NODE,GPU,MODEL,CPU%,MEM%"
    assert lines[1].startswith("100_6,alice,1000,")
    assert lines[1].split(",")[-2:] == ["75", "25"]


def test_live_host_series_warn_of_a_query_that_failed(capsys):
    class Client:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            if "cgroup_cpus" in query:
                return [{"metric": {"jobid": "100", "host": "node01:9100"}, "value": [at, "4"]}]
            return []

        def query_range(self, query, start, end, step, timeout=None):
            raise RuntimeError("query timed out")

    jobs = {100: {"jobid": "100_6", "user": "alice", "start_epoch": 940, "elapsed_seconds": 60}}
    collected = ts.running_host(jobs, Client(), None, workers=1)
    assert collected[100].host == {}
    assert capsys.readouterr().err == "".join(
        "warn: job 100_6: the %s range query failed: RuntimeError: query timed out; its "
        "readings are unknown, not absent\n" % header for header in ("CPU%", "MEM%"))


def test_live_cpu_timeseries_names_a_core_count_query_that_failed(capsys):
    class Client:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            raise RuntimeError("query timed out")

        def query_range(self, query, start, end, step, timeout=None):
            return []

    jobs = {100: {"jobid": "100", "user": "alice", "start_epoch": 940, "elapsed_seconds": 60}}
    out = io.StringIO()
    _render_running_cpu(jobs, Client(), RenderOptions(), out)
    err = capsys.readouterr().err
    assert ("warn: job 100: the cgroup_cpus query failed: RuntimeError: query timed out, so CPU% "
            "is unknown; its readings are unknown, not absent") in err
    assert "no CPU/memory records" not in err


def test_live_cpu_timeseries_warns_and_skips_a_job_with_no_divisor():
    class Client:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            return []

        def query_range(self, query, start, end, step, timeout=None):
            return []

    jobs = {100: {"jobid": "100", "user": "alice", "start_epoch": 940, "elapsed_seconds": 60}}
    out, err = io.StringIO(), io.StringIO()
    import sys as _sys
    old_stderr, _sys.stderr = _sys.stderr, err
    try:
        _render_running_cpu(jobs, Client(), RenderOptions(), out)
    finally:
        _sys.stderr = old_stderr
    assert out.getvalue() == ""
    assert "no CPU/memory records" in err.getvalue()


def test_live_combined_timeseries_uses_the_schema_plot_reads():
    class Client:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            if "cgroup_cpus" in query:
                return [{"metric": {"jobid": "1", "host": "node01:9100"}, "value": [at, "4"]}]
            if "cgroup_memory_total_bytes" in query:
                return [{"metric": {"jobid": "1", "host": "node01:9100"},
                         "value": [at, str(8 * GIB)]}]
            return []

        def query_range(self, query, start, end, step, timeout=None):
            if "cgroup_cpu_total_seconds" in query:
                return [{"metric": {"host": "node01:9100"}, "values": [[1000, "3"]]}]
            if "cgroup_memory_rss_bytes" in query:
                return [{"metric": {"host": "node01:9100"}, "values": [[1000, str(2 * GIB)]]}]
            return []

    jobs = {1: {"jobid": "100_6", "user": "alice", "node": "node01", "name": "train",
               "start_epoch": 940, "elapsed_seconds": 60}}
    gpus = {"GPU-a": Gpu("GPU-a", 1, "node01", 3, "GPU 3")}
    samples = {"GPU-a": {1000: {"duty": 90.0, "mem": 10.0, "memtot": 80.0}}}
    out = io.StringIO()
    options = RenderOptions()
    collected = ts.running_host(jobs, Client(), None, workers=1,
                                host_specs=options.cgroup_specs, warn=False)
    running_combined_timeseries(jobs, samples, gpus, default_running_specs(), collected,
                                options, out=out)
    lines = out.getvalue().splitlines()
    assert lines[0].startswith("JOBID,USER,EPOCH,TIME,NODE,GPU,")
    assert lines[0].endswith("CPU%,MEM%")
    assert lines[1].startswith("100_6,alice,1000,")
    assert lines[1].split(",")[-2:] == ["75", "25"]


def test_a_view_of_running_jobs_rounds_where_the_typed_rows_keep_every_digit():
    jobs = {1: {"jobid": "100", "user": "a", "node": "node01", "name": "n"}}
    gpus = {"GPU-a": Gpu("GPU-a", 1, "node01", 0, "GPU 0")}
    samples = {"GPU-a": {1000: {"duty_dcgm": 2.4}}}
    out = io.StringIO()
    running_combined_timeseries(jobs, samples, gpus, default_running_specs(), {},
                                RenderOptions(), out=out)
    header, row = (line.split(",") for line in out.getvalue().splitlines()[:2])
    assert dict(zip(header, row))["GPU%"] == "2"
    typed = ts.running_combined_table(jobs, samples, gpus, default_running_specs(), {}, None)
    assert [r["GPU%"] for r in typed.records()] == [2.4]


def test_live_timeseries_keeps_mig_slices_distinct():
    jobs = {1: {"jobid": "100", "user": "a", "node": "node01", "name": "n"}}
    gpus = {"MIG-a": Gpu("MIG-a", 1, "node01", 0, "MIG 0.0"),
            "MIG-b": Gpu("MIG-b", 1, "node01", 0, "MIG 0.1")}
    samples = {"MIG-a": {1000: {"mem": 1.0}}, "MIG-b": {1000: {"mem": 2.0}}}
    out = io.StringIO()
    running_timeseries(jobs, samples, gpus, default_running_specs(), RenderOptions(), out=out)
    gpu_column = [row.split(",")[5] for row in out.getvalue().splitlines()[1:]]
    assert gpu_column == ["0.0", "0.1"]


def test_collect_instant_stores_by_uuid_and_derives_mem_percent():
    class Client:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            if "nvidia_gpu_memory_used_bytes" in query:
                return [{"metric": {"uuid": "GPU-a"}, "value": [at, str(20 * GIB)]}]
            if "nvidia_gpu_memory_total_bytes" in query:
                return [{"metric": {"uuid": "GPU-a"}, "value": [at, str(80 * GIB)]}]
            return []

    gpus = {"GPU-a": Gpu("GPU-a", 7, "node01", 0, "GPU 0")}
    metrics = collect_instant(Client(), gpus, default_running_specs(), None)
    values = metrics[7]["GPU-a"]
    assert values["mem"] == 20.0 and values["memtot"] == 80.0
    assert values["gmempct"] == 25.0


def test_host_stats_are_batched_across_jobs():
    class Counting:
        sampling_period = 60

        def __init__(self):
            self.queries = []

        def query(self, query, at, timeout=None):
            self.queries.append(query)
            return [{"metric": {"host": "node%02d:9306" % j, "jobid": str(j)},
                     "value": [at, "1"]} for j in (1, 2, 3)]

    client = Counting()
    out = host_stats_many({1: 100, 2: 200, 3: 300}, 1000, client)
    assert len(client.queries) == 4
    assert set(out) == {1, 2, 3}
    assert all("[300s]" in q for q in client.queries)


@pytest.mark.parametrize("label", ["1_2", "12.5", "+Inf", "-12"])
def test_host_stats_many_gives_no_job_a_malformed_job_label(label):
    class Odd:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            return [{"metric": {"host": "node01:9306", "jobid": label}, "value": [at, "1"]}]

    assert host_stats_many({12: 100}, 1000, Odd()) == {}


def test_host_stats_many_ignores_unrequested_jobs():
    class Noisy:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            return [{"metric": {"host": "node01:9306", "jobid": "999"},
                     "value": [at, "1"]}]

    assert host_stats_many({1: 100}, 1000, Noisy()) == {}


def test_host_stats_many_is_empty_without_jobs():
    class Boom:
        def query(self, *a, **kw):
            raise AssertionError("no jobs means no queries")

    assert host_stats_many({}, 1000, Boom()) == {}


def _squeue_job(raw, gres):
    return {"jobid": str(raw), "user": "alice", "node": "n1", "group": "g",
            "name": "j", "gres": gres, "cpus": "4", "start_time": "now",
            "start_epoch": 1000, "elapsed_seconds": 600}


def test_a_gpu_job_no_card_reports_is_explained_not_left_blank(capsys):
    jobs = {1: _squeue_job(1, "gres/gpu:4"), 2: _squeue_job(2, "gres/gpu:1")}
    note_missing_gpu_join(jobs, {})
    err = capsys.readouterr().err
    assert "2 running job(s) hold GPUs that no card reports" in err
    assert "nvidia_gpu_jobId" in err
    assert "not an idle job" in err


def test_a_cpu_only_job_gets_no_gpu_note(capsys):
    note_missing_gpu_join({1: _squeue_job(1, "N/A")}, {})
    assert capsys.readouterr().err == ""


def test_no_note_when_every_gpu_job_is_served(capsys):
    jobs = {1: _squeue_job(1, "gres/gpu:1")}
    note_missing_gpu_join(jobs, {"GPU-a": Gpu("GPU-a", 1, "n1", 0, "GPU 0")})
    assert capsys.readouterr().err == ""


@pytest.mark.usefixtures("hpc_job")
def test_with_a_configured_label_the_join_is_not_called_the_only_mapping(capsys):
    note_missing_gpu_join({1: _squeue_job(1, "gres/gpu:1")}, {})
    err = capsys.readouterr().err
    assert "Neither nvidia_gpu_jobId nor the hpc_job label names these jobs." in err
    assert "only job-to-card mapping" not in err


def test_only_the_unserved_jobs_are_counted(capsys):
    jobs = {1: _squeue_job(1, "gres/gpu:1"), 2: _squeue_job(2, "gres/gpu:1"),
            3: _squeue_job(3, "N/A")}
    note_missing_gpu_join(jobs, {"GPU-a": Gpu("GPU-a", 1, "n1", 0, "GPU 0")})
    assert "1 running job(s) hold GPUs" in capsys.readouterr().err


def test_requested_gpus_reads_the_allocation_not_prometheus():
    assert requested_gpus({"gres": "gres/gpu:4"})
    assert requested_gpus({"gres": "gpu:nvidia_h200:2"})
    assert not requested_gpus({"gres": "N/A"})
    assert not requested_gpus({"gres": ""})
    assert not requested_gpus({})


def _join_client(rows):
    class Client:
        def query(self, query, at, timeout=None):
            return [{"metric": {"host": h, "uuid": u, "minor_number": str(m),
                                "name": "NVIDIA H200"},
                     "value": [at, str(j)]} for h, j, u, m in rows]
    return Client()


def test_a_card_on_a_node_the_job_does_not_hold_is_dropped(capsys):
    jobs = {1: dict(_squeue_job(1, "gres/gpu:1"), node="n1")}
    got = discover_gpus(_join_client([("n2", 1, "GPU-a", 0)]), jobs, None)
    assert got == {}
    err = capsys.readouterr().err
    assert "ignored 1 GPU(s)" in err
    assert "another job's work" in err


def test_a_card_on_the_job_s_own_node_is_kept(capsys):
    jobs = {1: dict(_squeue_job(1, "gres/gpu:1"), node="n1")}
    got = discover_gpus(_join_client([("n1", 1, "GPU-a", 0)]), jobs, None)
    assert list(got) == ["GPU-a"]
    assert capsys.readouterr().err == ""


def test_a_multi_node_job_keeps_a_card_on_either_node(monkeypatch, capsys):
    monkeypatch.setattr("sgpu.scope.running.expand_nodelist",
                        lambda text, timeout=None: ("n1", "n2"))
    jobs = {1: dict(_squeue_job(1, "gres/gpu:2"), node="n[1-2]")}
    got = discover_gpus(_join_client([("n1", 1, "GPU-a", 0), ("n2", 1, "GPU-b", 0)]),
                        jobs, None)
    assert sorted(got) == ["GPU-a", "GPU-b"]
    assert capsys.readouterr().err == ""


def test_an_unknown_node_list_keeps_the_card(capsys):
    jobs = {1: dict(_squeue_job(1, "gres/gpu:1"), node="")}
    got = discover_gpus(_join_client([("n2", 1, "GPU-a", 0)]), jobs, None)
    assert list(got) == ["GPU-a"]
    assert capsys.readouterr().err == ""


def test_an_unexpandable_node_list_keeps_the_card(monkeypatch, capsys):
    monkeypatch.setattr("sgpu.scope.running.expand_nodelist",
                        lambda text, timeout=None: ())
    jobs = {1: dict(_squeue_job(1, "gres/gpu:1"), node="weird[")}
    assert list(discover_gpus(_join_client([("n2", 1, "GPU-a", 0)]), jobs, None)) == ["GPU-a"]
    assert capsys.readouterr().err == ""


def test_a_fully_qualified_host_label_still_matches(capsys):
    jobs = {1: dict(_squeue_job(1, "gres/gpu:1"), node="n1")}
    got = discover_gpus(_join_client([("n1.cluster.example.edu", 1, "GPU-a", 0)]),
                        jobs, None)
    assert list(got) == ["GPU-a"]
    assert capsys.readouterr().err == ""


def test_the_dropped_count_is_the_cards_not_the_jobs(capsys):
    jobs = {1: dict(_squeue_job(1, "gres/gpu:2"), node="n1")}
    discover_gpus(_join_client([("n2", 1, "GPU-a", 0), ("n3", 1, "GPU-b", 1)]),
                  jobs, None)
    assert "ignored 2 GPU(s)" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["+Inf", "NaN", "123.5", "-123", "1e30", "junk", "12_3"])
def test_a_malformed_join_value_claims_no_job_and_the_selection_goes_on(value, capsys):
    jobs = {123: dict(_squeue_job(123, "gres/gpu:1"), node="n1")}
    got = discover_gpus(_join_client([("n1", 123, "GPU-a", 0), ("n1", value, "GPU-b", 1),
                                      ("n2", value, "GPU-c", 0)]), jobs, None)
    assert list(got) == ["GPU-a"]
    err = capsys.readouterr().err
    assert err.count("named no valid Slurm job id") == 1
    assert "2 GPU card(s) named no valid Slurm job id in nvidia_gpu_jobId, such as GPU-b" in err


def test_an_idle_card_s_zero_is_no_claim_and_no_note(capsys):
    jobs = {1: dict(_squeue_job(1, "gres/gpu:1"), node="n1")}
    got = discover_gpus(_join_client([("n1", 1, "GPU-a", 0), ("n1", 0, "GPU-b", 1)]), jobs, None)
    assert list(got) == ["GPU-a"]
    assert capsys.readouterr().err == ""


def _labelled_client(join_rows, labelled_rows, label="hpc_job", boom=False):
    class Client:
        def query(self, query, at, timeout=None):
            if label in query:
                if boom:
                    raise RuntimeError("fallback query failed")
                return [{"metric": {"UUID": u, "gpu": str(g), "host": h,
                                    "modelName": "NVIDIA H200", label: str(j)},
                         "value": [at, "1"]} for h, j, u, g in labelled_rows]
            return [{"metric": {"host": h, "uuid": u, "minor_number": str(m),
                                "name": "NVIDIA H200"}, "value": [at, str(j)]}
                    for h, j, u, m in join_rows]
    return Client()


@pytest.fixture
def hpc_job(monkeypatch):
    monkeypatch.setattr("sgpu.scope.config.gpu_job_label", lambda: "hpc_job")
    monkeypatch.setattr("sgpu.scope.config.gpu_job_label_series",
                        lambda: "DCGM_FI_PROF_SM_ACTIVE")


def test_without_the_label_configured_nothing_extra_is_queried(capsys):
    asked = []

    class Client:
        def query(self, query, at, timeout=None):
            asked.append(query)
            return []

    jobs = {1: dict(_squeue_job(1, "gres/gpu:1"), node="n1")}
    discover_gpus(Client(), jobs, None)
    assert asked == ["nvidia_gpu_jobId"]
    assert capsys.readouterr().err == ""


@pytest.mark.usefixtures("hpc_job")
def test_a_job_the_join_missed_is_recovered_through_the_label(capsys):
    jobs = {1: dict(_squeue_job(1, "gres/gpu:1"), node="n1")}
    got = discover_gpus(_labelled_client([], [("n1", 1, "GPU-a", 0)]), jobs, None)
    assert list(got) == ["GPU-a"]
    assert got["GPU-a"].host == "n1" and got["GPU-a"].model == "NVIDIA H200"
    err = capsys.readouterr().err
    assert "1 job(s) resolved through the hpc_job label" in err


@pytest.mark.usefixtures("hpc_job")
def test_the_fallback_is_not_consulted_for_jobs_the_join_answered(capsys):
    jobs = {1: dict(_squeue_job(1, "gres/gpu:1"), node="n1")}
    got = discover_gpus(_labelled_client([("n1", 1, "GPU-join", 0)],
                                         [("n1", 1, "GPU-label", 0)]), jobs, None)
    assert list(got) == ["GPU-join"]
    assert capsys.readouterr().err == ""


@pytest.mark.usefixtures("hpc_job")
def test_the_fallback_is_per_job_not_wholesale(capsys):
    jobs = {1: dict(_squeue_job(1, "gres/gpu:1"), node="n1"),
            2: dict(_squeue_job(2, "gres/gpu:1"), node="n2")}
    got = discover_gpus(
        _labelled_client([("n1", 1, "GPU-a", 0)],
                         [("n1", 1, "GPU-dupe", 0), ("n2", 2, "GPU-b", 0)]), jobs, None)
    assert sorted(got) == ["GPU-a", "GPU-b"]
    assert "1 job(s) resolved" in capsys.readouterr().err


@pytest.mark.usefixtures("hpc_job")
@pytest.mark.parametrize("value", ["123.5", "+Inf", "12_3", "-123"])
def test_a_malformed_job_label_recovers_no_job(value, capsys):
    jobs = {123: dict(_squeue_job(123, "gres/gpu:1"), node="n1")}
    got = discover_gpus(_labelled_client([], [("n1", value, "GPU-a", 0)]), jobs, None)
    assert got == {}
    err = capsys.readouterr().err
    assert "1 GPU card(s) named no valid Slurm job id in the hpc_job label, such as GPU-a" in err
    assert "resolved through" not in err


@pytest.mark.usefixtures("hpc_job")
def test_a_fallback_card_on_the_wrong_node_is_still_dropped(capsys):
    jobs = {1: dict(_squeue_job(1, "gres/gpu:1"), node="n1")}
    got = discover_gpus(_labelled_client([], [("n2", 1, "GPU-a", 0)]), jobs, None)
    assert got == {}
    assert "resolved through" not in capsys.readouterr().err


@pytest.mark.usefixtures("hpc_job")
def test_dcgm_label_names_are_read_not_nvml_s():
    from sgpu.scope.dcgm import gpu_from_series
    got = gpu_from_series({"UUID": "GPU-a", "gpu": "3", "host": "n1",
                                    "modelName": "NVIDIA H200"})
    assert got == {"uuid": "GPU-a", "node": "n1", "minor": "3", "model": "NVIDIA H200"}
    assert gpu_from_series({"gpu": "0"}) is None


def test_per_node_pooled_reduces_across_uuids_on_one_host():
    smact = next(s for s in dcgm.catalog().default_specs if s.header == "SM_ACT%")
    gpus = {"GPU-a": Gpu("GPU-a", 1, "n1", 0, "GPU 0", "H200"),
            "GPU-b": Gpu("GPU-b", 1, "n1", 1, "GPU 1", "H200"),
            "GPU-c": Gpu("GPU-c", 1, "n2", 0, "GPU 0", "H200")}
    metrics = {1: {"GPU-a": {smact.key: 10.0}, "GPU-b": {smact.key: 30.0},
                   "GPU-c": {smact.key: 90.0}}}
    got = per_node_pooled(metrics, gpus, [smact])
    assert got[1]["n1"]["SM_ACT%"] == 20.0
    assert got[1]["n2"]["SM_ACT%"] == 90.0


def test_per_node_pooled_keeps_mig_siblings_apart():
    smact = next(s for s in dcgm.catalog().default_specs if s.header == "SM_ACT%")
    gpus = {"MIG-a": Gpu("MIG-a", 1, "n1", 0, "MIG 0.0", "A100"),
            "MIG-b": Gpu("MIG-b", 1, "n1", 0, "MIG 0.1", "A100")}
    metrics = {1: {"MIG-a": {smact.key: 10.0}, "MIG-b": {smact.key: 30.0}}}
    assert per_node_pooled(metrics, gpus, [smact])[1]["n1"]["SM_ACT%"] == 20.0


def test_a_mixed_model_node_reports_no_model_so_the_power_floor_is_global():
    from sgpu.scope.dcgm import MODEL_KEY
    smact = next(s for s in dcgm.catalog().default_specs if s.header == "SM_ACT%")
    same = {"a": Gpu("a", 1, "n1", 0, "GPU 0", "H200"),
            "b": Gpu("b", 1, "n1", 1, "GPU 1", "H200")}
    mixed = {"a": Gpu("a", 1, "n1", 0, "GPU 0", "H200"),
             "b": Gpu("b", 1, "n1", 1, "GPU 1", "V100")}
    metrics = {1: {"a": {smact.key: 1.0}, "b": {smact.key: 1.0}}}
    assert per_node_pooled(metrics, same, [smact])[1]["n1"][MODEL_KEY] == "H200"
    assert per_node_pooled(metrics, mixed, [smact])[1]["n1"][MODEL_KEY] == ""


def test_a_bar_in_a_job_name_cannot_shift_the_fields_after_it():
    job = parse_squeue(squeue_line(name="a|b|kempner_x|other", account="lab",
                                   partition="gpu"))[1]
    assert (job["name"], job["account"], job["partition"]) == ("a|b|kempner_x|other",
                                                               "lab", "gpu")
