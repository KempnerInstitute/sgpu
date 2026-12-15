import dataclasses
import io
import itertools
import math
import re

import pytest

from sgpu.scope import dcgm as dcgm_mod
from sgpu.scope import job_eff, models, plot, policy, report
from sgpu.scope.dcgm import catalog as gpu_catalog
from sgpu.scope.errors import ScopeError
from sgpu.scope.jobstats import GIB, decode_admin_comment, jobstats_metrics
from sgpu.scope.report import (
    SUMMARY_COLUMNS,
    RenderOptions,
    cols_for,
    context_pairs,
    detail,
    fmt_context,
    short_gpu_model,
    summarize,
)
from sgpu.scope.rows import build_context, build_rows
from sgpu.scope.slurm import JobRecord, Selection

from .conftest import FakeTty, make_jobstats

CTX = [("User", "alice"), ("Select", "x")]


def _render(func, jobids, records, dcgm_data, *rest):
    out = io.StringIO()
    func(build_rows(jobids, records, dcgm_data), *rest, out=out)
    return out.getvalue()


def _render_ts(kind, jobids, records, client, options, specs=None, step=None):
    from sgpu.scope import timeseries as ts

    out = io.StringIO()
    match = ts.UnitFilter(options.nodename)
    common = dict(window=options.window, step=step,
                  host_specs=options.cgroup_specs, match=match)
    if kind == "cpu":
        report.cpu_timeseries(
            ts.finished_host(jobids, records, client, None, **common), options, out=out)
    elif kind == "combined":
        report.combined_timeseries(
            ts.finished_gpu(jobids, records, specs, client, None,
                            with_host=True, **common), specs, options, out=out)
    else:
        report.dcgm_timeseries(
            ts.finished_gpu(jobids, records, specs, client, None, **common),
            specs, options, out=out)
    match.check()
    return out.getvalue()


def test_fmt_context():
    assert fmt_context("User", "alice") == "  " + "User:".ljust(11) + "alice"


def test_cols_for_views():
    everything = [c.header for c in cols_for(SUMMARY_COLUMNS, "all", dcgm=True)]
    assert "CPU%" in everything and "GPU%" in everything and "SM_ACT%" in everything
    cpu = [c.header for c in cols_for(SUMMARY_COLUMNS, "cpu")]
    assert "CPU%" in cpu and "GPU%" not in cpu and "SM_ACT%" not in cpu
    gpu = [c.header for c in cols_for(SUMMARY_COLUMNS, "gpu", dcgm=True)]
    assert "GPU%" in gpu and "SM_ACT%" in gpu and "CPU%" not in gpu
    assert all("NODE" in cols and "JOBID" in cols for cols in (everything, cpu, gpu))


def test_partition_and_gpu_type_are_the_last_two_columns():
    headers = [c.header for c in cols_for(SUMMARY_COLUMNS, "all", dcgm=True)]
    assert headers[-2:] == ["PARTITION", "GPU_TYPE"]
    assert headers[-3] == "RUNTIME"


def test_the_cpu_view_drops_gpu_type_but_keeps_partition():
    cpu = [c.header for c in cols_for(SUMMARY_COLUMNS, "cpu")]
    assert "PARTITION" in cpu and "GPU_TYPE" not in cpu
    gpu = [c.header for c in cols_for(SUMMARY_COLUMNS, "gpu", dcgm=True)]
    assert "PARTITION" in gpu and "GPU_TYPE" in gpu


def test_the_profiling_block_does_not_push_past_the_last_two(gpu_record):
    wide = [c.header for c in report.summary_columns(list(gpu_catalog().all_specs))]
    assert wide[-2:] == ["PARTITION", "GPU_TYPE"]
    assert "TENSOR%" in wide


def _headers(show=(), specs=None):
    return [c.header for c in report.summary_columns(specs, show)]


def test_show_adds_nothing_by_default():
    assert _headers() == [c.header for c in SUMMARY_COLUMNS]


def test_show_splices_after_user():
    headers = _headers(("account", "cluster"))
    assert headers[:4] == ["JOBID", "USER", "ACCOUNT", "CLUSTER"]
    assert headers[4] == "STATE"


def test_show_order_is_fixed_not_typing_order():
    assert _headers(("cluster", "account")) == _headers(("account", "cluster"))


def test_partition_is_no_longer_a_show_keyword():
    assert "partition" not in report.SHOW_KEYWORDS
    assert "partition" not in report.SHOW_ALL_KEYWORDS
    assert _headers(("all",)).count("PARTITION") == 1


def test_show_all_leaves_out_the_job_name():
    assert _headers(("all",)) == _headers(("account", "qos", "cluster", "wait"))
    assert "NAME" not in _headers(("all",))
    assert "NAME" in _headers(("name",))
    assert "NAME" in _headers(("all", "name"))


def test_show_survives_all_metrics(gpu_record):
    from sgpu.scope.dcgm import catalog
    wide = _headers(("account", "cluster"), list(catalog().all_specs))
    assert wide[:4] == ["JOBID", "USER", "ACCOUNT", "CLUSTER"]
    assert "TENSOR%" in wide and len(wide) > len(_headers(("account", "cluster")))


def test_show_columns_survive_a_narrowed_view():
    for view in ("all", "cpu", "gpu"):
        headers = [c.header
                   for c in cols_for(report.summary_columns(None, ("account",)), view)]
        assert "ACCOUNT" in headers, view


def test_extra_cells_read_the_row_and_dash_when_empty():
    from sgpu.scope.models import JobRow
    job = JobRow(jobid="1", account="kempner_lab", name="", cluster="odyssey")
    cells = report.extra_id_cells(job, ("account", "name", "cluster"))
    assert cells == {"ACCOUNT": "kempner_lab", "NAME": "-", "CLUSTER": "odyssey"}


def test_the_row_prefers_the_model_slurm_recorded():
    record = _record("1", account="a", partition="p")
    row = build_rows(["1"], {"1": dataclasses.replace(
        record, gpu_model="nvidia_h100_80gb_hbm3")}, {})[0]
    assert row.gpu_model == "nvidia_h100_80gb_hbm3"


def test_the_row_falls_back_to_the_exporters_model_for_a_running_job():
    per_gpu = {("n1", 0): {dcgm_mod.MODEL_KEY: "NVIDIA H200"}}
    row = build_rows(["1"], {"1": _record("1")}, {"1": ({}, per_gpu)})[0]
    assert row.gpu_model == "NVIDIA H200"
    assert short_gpu_model(row.gpu_model) == "H200"


def test_a_job_with_neither_source_has_no_model():
    assert build_rows(["1"], {"1": _record("1")}, {})[0].gpu_model == ""

def test_short_gpu_model_shortens_the_slurm_spelling():
    assert short_gpu_model("nvidia_a100-sxm4-40gb") == "A100"
    assert short_gpu_model("nvidia_h100_80gb_hbm3") == "H100"
    assert short_gpu_model("nvidia_h200") == "H200"
    assert short_gpu_model("nvidia_rtx_pro_6000_blackwell_server_edition") == "RTX6K"


def test_short_gpu_model_shortens_the_dcgm_spelling_to_the_same_thing():
    assert short_gpu_model("NVIDIA A100-SXM4-40GB") == "A100"
    assert short_gpu_model("NVIDIA H100 80GB HBM3") == "H100"
    assert short_gpu_model("NVIDIA H200") == "H200"
    assert short_gpu_model("NVIDIA RTX PRO 6000 Blackwell Server Edition") == "RTX6K"


def test_short_gpu_model_handles_cards_this_cluster_does_not_have():
    assert short_gpu_model("Tesla V100-SXM2-32GB") == "V100"
    assert short_gpu_model("NVIDIA L40S") == "L40S"
    assert short_gpu_model("NVIDIA A40") == "A40"


def test_short_gpu_model_never_invents_a_name_for_nothing():
    assert short_gpu_model("") == ""
    assert short_gpu_model(None) == ""


def test_short_gpu_model_falls_back_rather_than_going_blank():
    assert short_gpu_model("some_future_card") == "SOME_FUTURE"


def test_context_pairs_explicit_ids(gpu_record):
    pairs = context_pairs(build_context(Selection(user="alice", jobids=["100"]),
                                        "1 job ID(s)", {"100": gpu_record}))
    assert pairs == [("User", "alice"), ("Select", "1 job ID(s)")]


def test_no_gpu_specs_still_credits_the_columns_the_summary_serves():
    line = report.gpu_source_line(specs=[], host_specs=None)
    assert "<- jobstats" in line
    for column in ("GPU%", "GMEM_GB", "GMEM_TOTAL_GB"):
        assert column in line
    assert "dcgm" not in line and "nvml" not in line


def test_no_gpu_columns_at_all_credits_nothing():
    assert report.gpu_source_line(specs=None, host_specs=None) == ""


def test_a_running_job_gets_no_summary_credit_without_specs():
    assert "jobstats" not in report.gpu_source_line(specs=[], have_jobstats=False,
                                                    host_specs=None)


def test_the_window_line_names_the_dates_behind_a_day_count():
    from sgpu.scope.select import FINISHED, Request, sacct_selection
    selection = sacct_selection(Request(mode=FINISHED, days=1, user="alice"))
    pairs = dict(context_pairs(build_context(selection, "last 1 day, completed", {})))
    assert pairs["Select"] == "last 1 day, completed"
    window = pairs["Window"]
    assert " .. " in window and "now" not in window
    start, end = window.split(" .. ")
    assert start < end
    assert len(start) == len("2026-07-30 11:25")


def test_a_bare_lastn_also_reports_its_window():
    from sgpu.scope.select import FINISHED, Request, sacct_selection
    selection = sacct_selection(Request(mode=FINISHED, lastn=3, user="alice"))
    pairs = dict(context_pairs(build_context(selection, "last 3 jobs, completed", {})))
    assert " .. " in pairs["Window"]


def test_an_explicit_window_is_not_repeated():
    from sgpu.scope.select import FINISHED, Request, sacct_selection
    selection = sacct_selection(Request(mode=FINISHED, starttime="2026-07-15",
                                        endtime="2026-07-20", user="alice"))
    pairs = dict(context_pairs(build_context(selection, "2026-07-15 00:00 .. 2026-07-20 00:00", {})))
    assert "Window" not in pairs


def test_explicit_job_ids_have_no_window():
    from sgpu.scope.slurm import Selection
    pairs = dict(context_pairs(build_context(Selection(user="alice", jobids=["1"]), "1 job ID(s)", {})))
    assert "Window" not in pairs


def test_context_pairs_selection():
    pairs = context_pairs(build_context(
        Selection(user="bob", account="kempner", partition="gpu"), "last 1 day", {}))
    assert [p[0] for p in pairs] == ["User", "Account", "Partition", "Select"]


def _identity(pairs):
    return {k: v for k, v in pairs if k in ("User", "Account", "Partition")}


def _record(jid, user="alice", account="", partition=""):
    return JobRecord(jobid=jid, state="COMPLETED", name="j", runtime="01:00:00",
                     nodes="1", gpus=0, stats=None, start=1000, end=1100, duration=100,
                     jobid_raw=jid, cluster="odyssey", user=user,
                     account=account, partition=partition)


def test_an_unfiltered_selection_says_it_spans_everything():
    pairs = context_pairs(build_context(Selection(user="bob"), "last 1 day", {}))
    assert _identity(pairs) == {"User": "bob",
                                "Account": "(all accounts)",
                                "Partition": "(all partitions)"}


def test_a_narrowed_axis_names_the_filter_and_the_others_still_speak():
    pairs = context_pairs(build_context(
        Selection(user="bob", partition="kempner_h100"), "last 1 day", {}))
    assert _identity(pairs) == {"User": "bob",
                                "Account": "(all accounts)",
                                "Partition": "kempner_h100"}


def test_explicit_job_ids_read_the_account_and_partition_off_the_records():
    record = _record("1", account="kempner_dev", partition="kempner_h100")
    pairs = context_pairs(build_context(
        Selection(user="alice", jobids=["1"]), "1 job ID(s)", {"1": record}))
    assert _identity(pairs) == {"User": "alice",
                                "Account": "kempner_dev",
                                "Partition": "kempner_h100"}


def test_job_ids_spanning_two_accounts_name_both():
    records = {"1": _record("1", user="alice", account="kempner_dev",
                            partition="kempner_h100"),
               "2": _record("2", user="bob", account="other_lab",
                            partition="kempner_h100")}
    pairs = context_pairs(build_context(
        Selection(user="alice", jobids=["1", "2"]), "2 job ID(s)", records))
    assert _identity(pairs) == {"User": "alice, bob",
                                "Account": "kempner_dev, other_lab",
                                "Partition": "kempner_h100"}


def test_a_job_id_with_no_record_claims_no_account_or_partition():
    pairs = context_pairs(build_context(
        Selection(user="alice", jobids=["999"]), "1 job ID(s)", {}))
    assert _identity(pairs) == {"User": "(explicit job IDs)"}


def test_summarize_gpu_text(gpu_record):
    overall = {"SM_ACT%": 60.0, "OCC%": 20.0, "TENSOR%": 5.0, "DRAM%": 10.0, "POWER_W": 400.0}
    options = RenderOptions(view="all", show_dcgm=True, csv=False, header=True)
    text = _render(summarize, ["100"], {"100": gpu_record}, {"100": (overall, {})}, CTX, options)
    assert "User:" in text
    assert "SM_ACT%" in text and "60.0" in text and "400" in text
    assert "100" in text and "alice" in text and "COMPLETED" in text
    assert "CPU%" in text and "#GPU" in text


@pytest.mark.parametrize("reading", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
@pytest.mark.parametrize("csv", [False, True], ids=["text", "csv"])
@pytest.mark.parametrize("jobids", [["100"], ["100", "101"]], ids=["alone", "pooled"])
def test_a_summary_renders_a_reading_that_is_not_finite_as_no_reading(gpu_record, reading,
                                                                      csv, jobids):
    records = {"100": gpu_record,
               "101": dataclasses.replace(gpu_record, jobid="101", jobid_raw="101")}
    busy = {"SM_ACT%": 1.0, "TENSOR%": 0.5, "DRAM%": 1.0, "POWER_W": 50.0}

    def summary(readings):
        return _render(summarize, jobids, records,
                       {"100": ({"TENSOR%": 5.0, "DRAM%": 10.0, **readings}, {}),
                        "101": (busy, {})},
                       CTX, RenderOptions(view="all", show_dcgm=True, csv=csv, header=True))

    text = summary({"SM_ACT%": reading, "POWER_W": reading})
    assert text == summary({})
    assert "SM_ACT%" in text and "POWER_W" in text


@pytest.mark.parametrize("reading", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
def test_a_stored_summary_value_that_is_not_finite_renders_as_unknown(gpu_record, reading):
    node = dict(gpu_record.stats["nodes"]["node01"], total_time=reading,
                gpu_utilization={"0": reading, "1": 50})
    stored = dataclasses.replace(gpu_record, stats=decode_admin_comment(make_jobstats(
        dict(gpu_record.stats, nodes={"node01": node}))))
    records = {"100": stored,
               "101": dataclasses.replace(gpu_record, jobid="101", jobid_raw="101")}

    def rendered(view, csv):
        return _render(view, list(records), records, {}, CTX,
                       RenderOptions(view="all", show_dcgm=False, csv=csv, header=True))

    assert "Used/GPU:" in rendered(summarize, False)
    _, rows = plot.parse_csv(io.StringIO(rendered(summarize, True)))
    assert [(r["JOBID"], r["CPU%"], r["MEM%"], r["GPU%"], r["GMEM%"]) for r in rows] == [
        ("100", "-", "50", "-", "50"), ("101", "75", "50", "70", "50")]
    assert "Job 100" in rendered(detail, False)
    _, units = plot.parse_csv(io.StringIO(rendered(detail, True)))
    assert [(r["JOBID"], r["CPU%"], r["GPU%"]) for r in units] == [
        ("100", "-", "-"), ("100", "-", "50%"), ("101", "75.0%", "90%"), ("101", "75.0%", "50%")]


def test_summary_csv_roundtrips(gpu_record):
    options = RenderOptions(view="all", show_dcgm=False, csv=True, header=True)
    text = _render(summarize, ["100"], {"100": gpu_record}, {}, CTX, options)
    columns, rows = plot.parse_csv(io.StringIO(text))
    assert columns[0] == "JOBID"
    assert len(rows) == 1
    assert rows[0]["CPU%"] == "75" and rows[0]["GPU%"] == "70"


def test_summary_footer_row_and_csv_drop(gpu_record, cpu_record):
    records = {"100": gpu_record, "200": cpu_record}
    text = _render(summarize, ["100", "200"], records, {},
                   CTX, RenderOptions(view="all", show_dcgm=False, csv=False, header=True))
    assert "Used/GPU:" in text
    csv_text = _render(summarize, ["100", "200"], records, {},
                       CTX, RenderOptions(view="all", show_dcgm=False, csv=True, header=True))
    _, rows = plot.parse_csv(io.StringIO(csv_text))
    assert len(rows) == 2


def test_summarize_no_jobs():
    text = _render(summarize, [], {}, {}, CTX,
                   RenderOptions(view="all", show_dcgm=True, csv=False, header=True))
    assert "(no GPU jobs" in text


def test_detail_text_and_csv(gpu_record):
    options = RenderOptions(view="all", show_dcgm=False, csv=False, header=True)
    text = _render(detail, ["100"], {"100": gpu_record}, {}, CTX, options)
    assert "Job 100" in text and "node01" in text and "NODE" in text
    csv_options = RenderOptions(view="all", show_dcgm=False, csv=True, header=True)
    csv_text = _render(detail, ["100"], {"100": gpu_record}, {}, CTX, csv_options)
    columns, rows = plot.parse_csv(io.StringIO(csv_text))
    assert columns[0] == "JOBID"
    assert len(rows) == 2 and rows[0]["NODE"] == "node01"


class _TimeseriesClient:
    sampling_period = 60

    def query(self, query, at, timeout=None):
        return [{"metric": {"uuid": "U0", "host": "node01:9400", "minor_number": "0"}}]

    def query_range(self, query, start, end, step, timeout=None):
        if "DCGM_FI_PROF_SM_ACTIVE" in query:
            return [{"metric": {"UUID": "U0"}, "values": [[1000, "0.8"], [1060, "0.6"]]}]
        return []


def test_dcgm_timeseries_csv(gpu_record):
    options = RenderOptions(view="all", show_dcgm=True, csv=True, header=True)
    text = _render_ts("dcgm", ["100"], {"100": gpu_record}, _TimeseriesClient(),
                      options, specs=gpu_catalog().default_specs)
    columns, rows = plot.parse_csv(io.StringIO(text))
    assert columns[:6] == ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU"]
    assert [r["SM_ACT%"] for r in rows] == ["80.0", "60.0"]
    assert rows[0]["EPOCH"] == "1000"


class _CpuTimeseriesClient:
    sampling_period = 60

    def query_range(self, query, start, end, step, timeout=None):
        if "cgroup_cpu_total_seconds" in query:
            return [{"metric": {"host": "node02:9100"}, "values": [[1000, "0.5"], [1060, "1.0"]]}]
        if "cgroup_memory_rss_bytes" in query:
            return [{"metric": {"host": "node02:9100"},
                     "values": [[1000, str(2 * GIB)], [1060, str(4 * GIB)]]}]
        return []


def test_cpu_timeseries_csv(cpu_record):
    options = RenderOptions(view="cpu", header=True, csv=True)
    text = _render_ts("cpu", ["200"], {"200": cpu_record}, _CpuTimeseriesClient(),
                      options)
    columns, rows = plot.parse_csv(io.StringIO(text))
    assert columns == ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "MODEL", "CPU%", "MEM%"]
    assert rows[0]["NODE"] == "node02" and rows[0]["GPU"] == "" and rows[0]["MODEL"] == ""
    assert [r["CPU%"] for r in rows] == ["50", "100"]
    assert [r["MEM%"] for r in rows] == ["25", "50"]


def test_cpu_timeseries_falls_back_to_prometheus_for_a_still_running_job():
    class _Client(_CpuTimeseriesClient):
        def query(self, query, at, timeout=None):
            return [{"metric": {"host": "node02:9100"}, "value": [at, "1"]}] if "cpus" in query \
                else [{"metric": {"host": "node02:9100"}, "value": [at, str(8 * GIB)]}]

    record = JobRecord(
        jobid="300", state="RUNNING", name="live", runtime="00:30:00", nodes="1", gpus=0,
        stats={}, start=2000, end=2100, duration=100, jobid_raw="300", cluster="odyssey",
        user="carol")
    options = RenderOptions(view="cpu", header=True, csv=True)
    text = _render_ts("cpu", ["300"], {"300": record}, _Client(), options)
    columns, rows = plot.parse_csv(io.StringIO(text))
    assert rows and [r["CPU%"] for r in rows] == ["50", "100"]


def test_cpu_timeseries_warns_and_skips_a_job_with_no_cpu_records():
    import sys as _sys

    class _Client(_CpuTimeseriesClient):
        def query(self, query, at, timeout=None):
            return []

    record = JobRecord(jobid="400", state="COMPLETED", name="old", runtime="00:01:00",
                       nodes="1", gpus=0, stats={}, start=1, end=2, duration=1,
                       jobid_raw="400", cluster="odyssey", user="dave")
    options = RenderOptions(view="cpu", header=True, csv=True)
    err = io.StringIO()
    old_stderr, _sys.stderr = _sys.stderr, err
    try:
        text = _render_ts("cpu", ["400"], {"400": record}, _Client(), options)
    finally:
        _sys.stderr = old_stderr
    assert text == ""
    assert "no CPU/memory records" in err.getvalue()


class _CombinedTimeseriesClient(_TimeseriesClient):
    def query_range(self, query, start, end, step, timeout=None):
        if "cgroup_cpu_total_seconds" in query:
            return [{"metric": {"host": "node01:9100"}, "values": [[1000, "1.0"], [1060, "1.5"]]}]
        if "cgroup_memory_rss_bytes" in query:
            return [{"metric": {"host": "node01:9100"},
                     "values": [[1000, str(4 * GIB)], [1060, str(8 * GIB)]]}]
        return super().query_range(query, start, end, step, timeout)


def test_combined_timeseries_csv(gpu_record):
    options = RenderOptions(view="all", show_dcgm=True, csv=True, header=True, combined=True)
    text = _render_ts("combined", ["100"], {"100": gpu_record},
                      _CombinedTimeseriesClient(), options, specs=gpu_catalog().default_specs)
    columns, rows = plot.parse_csv(io.StringIO(text))
    assert columns[:6] == ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU"]
    assert columns[-2:] == ["CPU%", "MEM%"]
    assert [r["SM_ACT%"] for r in rows] == ["80.0", "60.0"]
    assert [r["CPU%"] for r in rows] == ["50", "75"]
    assert [r["MEM%"] for r in rows] == ["25", "50"]
    assert "UUID" not in columns, "the UUID column is written only when asked for"


class _InstancedClient(_CombinedTimeseriesClient):
    def query_range(self, query, start, end, step, timeout=None):
        if "DCGM_FI_PROF_SM_ACTIVE" in query:
            return [{"metric": {"UUID": "U0", "GPU_I_ID": "3"},
                     "values": [[1000, "0.8"], [1060, "0.6"]]}]
        return super().query_range(query, start, end, step, timeout)


@pytest.mark.parametrize("client,uuid", [(_CombinedTimeseriesClient(), "U0"),
                                         (_InstancedClient(), "MIG-U0")],
                         ids=["whole-card", "dcgm-gpu-instance"])
def test_the_verify_csv_names_each_card_by_its_uuid(gpu_record, client, uuid):
    options = RenderOptions(view="all", show_dcgm=True, csv=True, header=True, combined=True,
                            uuids=True)
    text = _render_ts("combined", ["100"], {"100": gpu_record}, client, options,
                      specs=gpu_catalog().default_specs)
    columns, rows = plot.parse_csv(io.StringIO(text))
    assert columns[:8] == ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "MODEL", "UUID"]
    assert [r["UUID"] for r in rows] == [uuid, uuid]
    assert [r["SM_ACT%"] for r in rows] == ["80.0", "60.0"]
    assert "UUID" not in plot.metric_cols(columns)


@pytest.mark.parametrize("uuid,instanced,written", [
    ("GPU-a", frozenset(), "GPU-a"),
    ("GPU-a", frozenset({"GPU-a"}), "MIG-GPU-a"),
    ("MIG-b", frozenset({"MIG-b"}), "MIG-b"),
])
def test_a_card_reported_by_gpu_instance_is_written_as_a_mig_device(uuid, instanced, written):
    from sgpu.scope import timeseries as ts
    assert ts.card_uuid(uuid, instanced) == written


def test_a_uuid_column_keeps_two_cards_at_one_minor_apart():
    rows = [{"JOBID": "1", "NODE": "n1", "GPU": "0", "UUID": uuid, "EPOCH": "1000",
             "GPU%": "0"} for uuid in ("GPU-a", "GPU-b")]
    assert sorted(policy.stamped_samples(rows, ["GPU%"])) == [("1", "n1", "0", "GPU-a"),
                                                              ("1", "n1", "0", "GPU-b")]
    plain = [{k: v for k, v in row.items() if k != "UUID"} for row in rows]
    assert list(policy.stamped_samples(plain, ["GPU%"])) == [("1", "n1", "0")]


def _render_stream(renderer_cls, context, options, chunks, **kw):
    out = io.StringIO()
    renderer = renderer_cls(context, options, out, **kw)
    for jobids, records, dcgm_data in chunks:
        renderer.add(build_rows(jobids, records, dcgm_data))
    renderer.finish()
    return out.getvalue()


def _two_gpu_chunks(gpu_record):
    rec2 = dataclasses.replace(gpu_record, jobid="101", name="eval")
    records = {"100": gpu_record, "101": rec2}
    dcgm = {"100": ({"SM_ACT%": 60.0, "OCC%": 20.0, "TENSOR%": 5.0, "DRAM%": 10.0,
                     "POWER_W": 400.0}, {}),
            "101": ({"SM_ACT%": 30.0, "OCC%": 10.0, "TENSOR%": 2.0, "DRAM%": 5.0,
                     "POWER_W": 200.0}, {})}
    chunks = [(["100"], records, {"100": dcgm["100"]}),
              (["101"], records, {"101": dcgm["101"]})]
    return ["100", "101"], records, dcgm, chunks


def test_summary_renderer_two_adds_equals_summarize_text(gpu_record):
    jobids, records, dcgm, chunks = _two_gpu_chunks(gpu_record)
    options = RenderOptions(view="gpu", show_dcgm=True, csv=False, header=True)
    single = _render(summarize, jobids, records, dcgm, CTX, options)
    streamed = _render_stream(report.SummaryRenderer, CTX, options, chunks)
    assert streamed == single
    assert streamed.count("Used/GPU:") == 1


def test_summary_renderer_two_adds_equals_summarize_csv(gpu_record):
    jobids, records, dcgm, chunks = _two_gpu_chunks(gpu_record)
    options = RenderOptions(view="all", show_dcgm=True, csv=True, header=True)
    single = _render(summarize, jobids, records, dcgm, CTX, options)
    streamed = _render_stream(report.SummaryRenderer, CTX, options, chunks)
    assert streamed == single
    _, rows = plot.parse_csv(io.StringIO(streamed))
    assert len(rows) == 2


def test_a_single_job_gets_the_metric_table_but_not_the_rest(gpu_record, cpu_record):
    options = RenderOptions(view="gpu", show_dcgm=False, csv=False, header=True)
    streamed = _render_stream(report.SummaryRenderer, CTX, options,
                              [(["100"], {"100": gpu_record}, {}),
                               (["200"], {"200": cpu_record}, {})])
    assert "100" in streamed
    assert "METRIC" in streamed and "GPU%" in streamed
    assert "GOOD above 20%" in streamed
    for label in ("Used/", "Wasteful", "Jobs:"):
        assert label not in streamed


def test_a_single_job_lands_in_exactly_one_band_per_metric():
    records = {"1": _gpu_job("1", {"0": 90.0})}
    rows = _stat_rows(records)
    assert _counts(rows["GPU%"]) == (1, 0, 0)
    assert _counts(rows["MEM%"]) == (1, 0, 0)
    assert rows["GPU%"]["USED"].endswith("(90%)")


def test_a_single_job_still_emits_its_stat_rows_in_csv():
    records = {"1": _gpu_job("1", {"0": 90.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="gpu", csv=True, header=True), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    labels = [ln.split(",")[0] for ln in out.getvalue().splitlines()]
    assert "StatGPU%" in labels
    assert not any(la.startswith(("UsedPer", "Worst", "Jobs")) for la in labels)
    _, parsed = plot.parse_csv(io.StringIO(out.getvalue()))
    assert [r["JOBID"] for r in parsed] == ["1"]


def test_sub_tenth_amounts_are_not_printed_as_zero():
    records = {"1": _timed_job("1", 60, gpu_util=78.0)}
    assert _stat_rows(records, view="gpu", time_weighted=True)["GPU%"]["USED"] == "<0.1h (78%)"


def test_summary_renderer_all_filtered_empty_message(cpu_record):
    options = RenderOptions(view="gpu", show_dcgm=False, csv=False, header=True)
    streamed = _render_stream(report.SummaryRenderer, CTX, options,
                              [(["200"], {"200": cpu_record}, {})])
    assert "(no GPU jobs" in streamed
    csv_options = RenderOptions(view="gpu", show_dcgm=False, csv=True, header=True)
    streamed_csv = _render_stream(report.SummaryRenderer, CTX, csv_options,
                                  [(["200"], {"200": cpu_record}, {})])
    assert "(no GPU jobs" not in streamed_csv


def test_detail_renderer_two_adds_equals_detail(gpu_record):
    jobids, records, dcgm, chunks = _two_gpu_chunks(gpu_record)
    for csv_mode in (False, True):
        options = RenderOptions(view="cgpu", show_dcgm=False, csv=csv_mode, header=True)
        single = _render(detail, jobids, records, {}, CTX, options)
        streamed = _render_stream(report.DetailRenderer, CTX, options,
                                  [(ids, recs, {}) for ids, recs, _ in chunks],
                                  total=len(jobids))
        assert streamed == single


def test_detail_renderer_empty_message_ignores_header_flag(cpu_record):
    options = RenderOptions(view="gpu", show_dcgm=False, csv=False, header=False)
    streamed = _render_stream(report.DetailRenderer, CTX, options,
                              [(["200"], {"200": cpu_record}, {})])
    assert "(no GPU jobs in this selection)" in streamed


def test_the_footer_reports_the_two_job_counts(gpu_record, cpu_record):
    pooled, counts = _pooled_row({"100": gpu_record, "200": cpu_record}, show_dcgm=True,
                                 dcgm_data={"100": ({"SM_ACT%": 60.0}, {})})
    assert pooled["CPU%"]
    assert counts == {"cpu-jobs": 2, "gpu-jobs": 1, "gpus": 2}


def test_footer_rows_are_not_parsed_as_jobs(gpu_record, cpu_record):
    records = {"100": gpu_record, "200": cpu_record}
    text = _render(summarize, ["100", "200"], records, {}, CTX,
                   RenderOptions(view="all", show_dcgm=False, csv=True, header=True))
    _, rows = plot.parse_csv(io.StringIO(text))
    assert len(rows) == 2
    assert {r["JOBID"] for r in rows} == {"100", "200"}


def test_a_single_row_gets_no_footers(gpu_record):
    text = _render(summarize, ["100"], {"100": gpu_record}, {}, CTX,
                   RenderOptions(view="all", show_dcgm=False, csv=False, header=True))
    assert "Mean:" not in text and "Jobs:" not in text


def _gpu_job(jid, utils, allocated=None):
    node = {"total_time": 100, "cpus": 2, "used_memory": 8 * GIB, "total_memory": 16 * GIB}
    if utils is not None:
        node["gpu_utilization"] = utils
        node["gpu_used_memory"] = {k: 40 * GIB for k in utils}
        node["gpu_total_memory"] = {k: 80 * GIB for k in utils}
    return JobRecord(jobid=jid, state="COMPLETED", name="j", runtime="00:10:00", nodes="1",
                     gpus=allocated if allocated is not None else len(utils or {}),
                     stats={"total_time": 100, "nodes": {"n1": node}},
                     start=1000, end=1100, duration=100, jobid_raw=jid,
                     cluster="c", user="alice")


def _pooled_row(records, show_dcgm=False, dcgm_data=None):
    text = _render(summarize, list(records), records, dcgm_data or {}, CTX,
                   RenderOptions(view="all", show_dcgm=show_dcgm, csv=True, header=True))
    rows = {r.split(",")[0]: r.split(",") for r in text.splitlines()}
    pooled = next(cells for label, cells in rows.items() if label.startswith("UsedPer"))
    counts = dict(cell.split("=") for cell in rows["Jobs"][1:] if "=" in cell)
    return dict(zip(rows["JOBID"], pooled)), {k: int(v) for k, v in counts.items()}


def test_a_job_with_no_gpu_is_left_out_of_the_gpu_figure():
    records = {"1": _gpu_job("1", None), "2": _gpu_job("2", {"0": 80.0})}
    pooled, counts = _pooled_row(records)
    assert pooled["GPU%"] == "80"
    assert counts == {"cpu-jobs": 2, "gpu-jobs": 1, "gpus": 1}


def test_an_idle_gpu_job_is_counted_as_zero():
    records = {"1": _gpu_job("1", {"0": 0.0}), "2": _gpu_job("2", {"0": 100.0})}
    pooled, counts = _pooled_row(records)
    assert pooled["GPU%"] == "50"
    assert counts["gpu-jobs"] == 2


def test_a_jobs_own_gpu_mean_spans_its_gpus():
    records = {"1": _gpu_job("1", {"0": 100.0, "1": 100.0, "2": 100.0, "3": 0.0})}
    text = _render(summarize, ["1"], records, {}, CTX,
                   RenderOptions(view="all", show_dcgm=False, csv=True, header=True))
    _, rows = plot.parse_csv(io.StringIO(text))
    assert rows[0]["GPU%"] == "75"


def test_allocated_gpus_that_reported_nothing_are_not_assumed_idle():
    records = {"1": _gpu_job("1", {"0": 100.0, "1": 100.0}, allocated=4)}
    text = _render(summarize, ["1"], records, {}, CTX,
                   RenderOptions(view="all", show_dcgm=False, csv=True, header=True))
    _, rows = plot.parse_csv(io.StringIO(text))
    assert rows[0]["GPU%"] == "100" and rows[0]["#GPU"] == "4"


def test_a_gpu_job_with_no_samples_shows_a_dash_and_is_excluded():
    records = {"1": _gpu_job("1", None, allocated=2), "2": _gpu_job("2", {"0": 60.0})}
    pooled, counts = _pooled_row(records)
    assert pooled["GPU%"] == "60"
    assert counts == {"cpu-jobs": 2, "gpu-jobs": 1, "gpus": 1}


def test_the_pooled_figure_is_per_gpu_not_per_job():
    records = {"1": _gpu_job("1", {str(i): 100.0 for i in range(4)}),
               "2": _gpu_job("2", {"0": 0.0})}
    pooled, counts = _pooled_row(records)
    assert pooled["GPU%"] == "80"
    assert counts["gpu-jobs"] == 2


def _footers(records, show_dcgm=False, dcgm_data=None, specs=None, **kw):
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view=kw.get("view", "all"), show_dcgm=show_dcgm,
                           csv=True, header=True,
                           time_weighted=kw.get("time_weighted", False)),
        out, specs=specs)
    renderer.add(build_rows(list(records), records, dcgm_data or {}))
    renderer.finish()
    rows = {r.split(",")[0]: r.split(",") for r in out.getvalue().splitlines()}
    header = rows["JOBID"]
    return {label: dict(zip(header, cells)) for label, cells in rows.items()}


def test_the_pooled_row_is_always_printed():
    records = {"1": _gpu_job("1", {"0": 20.0}), "2": _gpu_job("2", {"0": 60.0})}
    footers = _footers(records)
    assert "Mean" not in footers
    assert footers["UsedPerGPU"]["GPU%"] == "40"


def test_the_pooled_row_covers_the_host_columns_too():
    records = {"1": _gpu_job("1", {"0": 0.0}),
               "2": _gpu_job("2", {"0": 100.0, "1": 100.0})}
    pooled = _footers(records)["UsedPerGPU"]
    assert pooled["GPU%"] == "67"
    assert pooled["CPU%"] == "50"


def test_a_job_with_no_gpu_does_not_reach_the_pooled_gpu_figure():
    records = {"1": _gpu_job("1", None),
               "2": _gpu_job("2", {"0": 50.0}),
               "3": _gpu_job("3", {"0": 100.0, "1": 100.0})}
    footers = _footers(records)
    assert footers["UsedPerGPU"]["GPU%"] == "83"
    assert footers["Jobs"]["STATE"] == "gpu-jobs=2"


def test_sum_and_max_metrics_fall_back_to_the_plain_mean():
    records = {"1": _gpu_job("1", {"0": 0.0}),
               "2": _gpu_job("2", {"0": 100.0, "1": 100.0})}
    dcgm = {"1": ({"SM_ACT%": 10.0, "ENERGY_kWh": 1.0, "PWRmax_W": 300.0}, {}),
            "2": ({"SM_ACT%": 90.0, "ENERGY_kWh": 8.0, "PWRmax_W": 500.0}, {})}
    pooled = _footers(records, show_dcgm=True, dcgm_data=dcgm, specs=gpu_catalog().all_specs)["UsedPerGPU"]
    assert pooled["SM_ACT%"] == "63.3"
    assert pooled["ENERGY_kWh"] == "4.500"
    assert pooled["PWRmax_W"] == "400"


def _temperature_report(readings, specs=None, gpu_counts=None, **options):
    records = {jid: _gpu_job(jid, {"0": 90.0}, allocated=(gpu_counts or {}).get(jid))
               for jid in readings}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        [], RenderOptions(view="all", show_dcgm=True, **options), out,
        specs=gpu_catalog().all_specs if specs is None else specs)
    renderer.add(build_rows(list(records), records, {jid: (v, {}) for jid, v in readings.items()}))
    renderer.finish()
    return renderer, out.getvalue()


@pytest.mark.parametrize("readings,expected", [
    ({"1": {"TEMP_C": 63, "TEMPmax_C": 71}}, "mean 63 C, max 71 C"),
    ({"1": {"TEMP_C": 63}}, "mean 63 C, max -"),
    ({"1": {"TEMP_C": 60}, "2": {}, "3": {"TEMP_C": 66}},
     "mean 63 C, max -, over 2 jobs"),
    ({"1": {"TEMP_C": 60}, "2": {"TEMPmax_C": 90}, "3": {"TEMP_C": 66}},
     "mean 63 C, max 90 C (job 2), over 2 jobs"),
])
def test_temperature_ends_metrics_section(readings, expected):
    _, text = _temperature_report(readings)
    assert _numbered(text, "Summary by metric")[-1] == "GPU temperature: " + expected
    assert "\n\nGPU temperature: " + expected in text


@pytest.mark.parametrize("agg,mean", [("mean", "68"), ("max", "63")])
def test_temperature_uses_pooled_mean_and_first_hottest_job(agg, mean):
    specs = [dataclasses.replace(spec, agg=agg) if spec.header == "TEMP_C" else spec
             for spec in dcgm_mod.specs_named(["temp", "tempmax"])]
    renderer, text = _temperature_report({
        "1": {"TEMP_C": 50, "TEMPmax_C": 71},
        "2": {"TEMP_C": 60, "TEMPmax_C": 84},
        "3": {"TEMP_C": 79, "TEMPmax_C": 84},
    }, specs=specs, gpu_counts={"1": 1, "2": 2, "3": 3})
    assert renderer.pooled_row()["TEMP_C"] == mean
    assert _numbered(text, "Summary by metric")[-1] == (
        "GPU temperature: mean %s C, max 84 C (job 2), over 3 jobs"
        % renderer.pooled_row()["TEMP_C"])


@pytest.mark.parametrize("count", [1, 3])
def test_temperature_csv(count):
    readings = {str(i): {"TEMP_C": 63, "TEMPmax_C": 71} for i in range(count)}
    _, text = _temperature_report(readings, csv=True)
    cells = next(line.split(",") for line in text.splitlines() if line.startswith("StatTEMP_C,"))
    assert cells[:6] == [
        "StatTEMP_C", "metric=TEMP_C", "mean=63", "max=71", "max-job=0", "jobs=%d" % count]
    lines = text.splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith("StatTEMP_C,"))
    assert all(not line.startswith("Stat") for line in lines[index + 1:])


def test_temperature_csv_without_max():
    _, text = _temperature_report({"1": {"TEMP_C": 63}}, csv=True)
    assert "StatTEMP_C,metric=TEMP_C,mean=63,max=,max-job=,jobs=1" in text


@pytest.mark.parametrize("csv", [False, True])
def test_temperature_requires_column_and_value(csv):
    for specs, readings in [
        (dcgm_mod.specs_named(["tempmax"]), {"1": {"TEMP_C": 63, "TEMPmax_C": 71}}),
        (gpu_catalog().all_specs, {"1": {"TEMPmax_C": 71}}),
    ]:
        _, text = _temperature_report(readings, specs=specs, csv=csv)
        assert "GPU temperature:" not in text
        assert "StatTEMP_C," not in text


def test_temperature_respects_sections():
    _, text = _temperature_report({"1": {"TEMP_C": 63}}, sections=("efficiency",))
    assert "GPU temperature:" not in text


def test_temperature_without_usage_stats():
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        [], RenderOptions(view="all", show_dcgm=True), out, specs=dcgm_mod.specs_named(["temp"]))
    renderer.add([models.JobRow("1", measured={"TEMP_C": 63}, gpus=1, found=True)])
    renderer.finish()
    assert _numbered(out.getvalue(), "Summary by metric") == [
        "GPU temperature: mean 63 C, max -"]


def test_temperature_mean_falls_back_to_the_plain_mean_without_weights():
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        [], RenderOptions(view="all", show_dcgm=True, time_weighted=True), out,
        specs=dcgm_mod.specs_named(["temp"]))
    renderer.add([models.JobRow(jid, measured={"TEMP_C": value}, gpus=1, found=True)
                  for jid, value in (("1", 60), ("2", 66))])
    assert renderer.pooled_row()["TEMP_C"] == "-"
    renderer.finish()
    assert _numbered(out.getvalue(), "Summary by metric")[-1] == (
        "GPU temperature: mean 63 C, max -, over 2 jobs")


def test_temperature_excludes_filtered_hottest_job():
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        [], RenderOptions(view="all", show_dcgm=True, categories=frozenset({report.NO_DATA})),
        out, specs=gpu_catalog().all_specs)
    renderer.add(build_rows(["hot"], {"hot": _gpu_job("hot", {"0": 90.0})},
                            {"hot": ({"TEMP_C": 80, "TEMPmax_C": 99}, {})}))
    renderer.add([models.JobRow("cool", measured={"TEMP_C": 63, "TEMPmax_C": 71},
                               gpus=1, found=True)])
    renderer.finish()
    assert renderer.count == 1
    assert "GPU temperature: mean 63 C, max 71 C" in out.getvalue()


def test_the_bands_are_plain_job_counts():
    records = {"idle": _gpu_job("idle", {str(i): 0.0 for i in range(16)})}
    records.update({str(i): _gpu_job(str(i), {"0": 90.0}) for i in range(4)})
    row = _stat_rows(records)["GPU%"]
    assert _counts(row) == (4, 0, 1)
    assert row["USED"] == "3.6 (18%)"


def _stat_rows(records, **kw):
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view=kw.get("view", "all"), csv=False, header=True,
                           show_dcgm=kw.get("show_dcgm", False),
                           color=kw.get("color", False),
                           time_weighted=kw.get("time_weighted", False)),
        out, specs=kw.get("specs"))
    renderer.add(build_rows(list(records), records, kw.get("dcgm_data") or {}))
    renderer.finish()
    lines = out.getvalue().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("METRIC"))
    rows = {}
    for line in lines[start + 1:]:
        if not line or line.startswith(("Wasteful", "Jobs")):
            break
        if line[:1].isspace():
            continue
        cells = re.split(r"\s{2,}", line.strip())
        rows[cells[0]] = dict(zip(report.SummaryRenderer.STAT_HEADERS[1:], cells[1:]))
    return rows


def _counts(row):
    return tuple(int(row[h]) for h in ("GOOD", "OK", "BAD"))


def _eff_bars(records, **kw):
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view=kw.get("view", "all"), header=kw.get("header", True),
                           csv=kw.get("csv", False),
                           plot_avgeff=kw.get("plot_avgeff", True),
                           color=kw.get("color", False),
                           thresholds=kw.get("thresholds"),
                           show_dcgm=kw.get("show_dcgm", False),
                           time_weighted=kw.get("time_weighted", False)),
        out, specs=kw.get("specs"))
    renderer.add(build_rows(list(records), records, kw.get("dcgm_data") or {}))
    renderer.finish()
    bars = {}
    for line in out.getvalue().splitlines():
        if "\u2588" not in line and "\u2591" not in line:
            continue
        head, _, tail = line.strip().partition("  ")
        value_text, _, bar_part = tail.strip().partition("  ")
        if not re.fullmatch(r"\d+%", value_text.strip()):
            continue
        bars[head] = (bar_part.count("\u2588"), int(value_text.rstrip("%")))
    return bars


def _parse_sections(text):
    found, current = [], None
    for line in text.splitlines():
        head = re.match(r"^(\d+)\. (.*)$", line)
        if head:
            current = (int(head.group(1)), head.group(2), [])
            found.append(current)
        elif current is not None and not set(line) <= {"-", ""}:
            current[2].append(line)
    return found


def _sections(records, **kw):
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view=kw.get("view", "all"), header=kw.get("header", True),
                           csv=kw.get("csv", False),
                           plot_avgeff=kw.get("plot_avgeff", True),
                           time_weighted=kw.get("time_weighted", False)),
        out, specs=kw.get("specs"))
    renderer.add(build_rows(list(records), records, kw.get("dcgm_data") or {}))
    renderer.finish()
    return _parse_sections(out.getvalue())


def _numbered(text, title):
    return _named(_parse_sections(text), title)[2]


def _named(sections, title):
    for one in sections:
        if one[1].startswith(title):
            return one
    raise AssertionError("no %r section in %r" % (title, [s[1] for s in sections]))


def test_rows_reach_the_screen_before_the_summary(capsys):
    out = io.StringIO()
    renderer = report.SummaryRenderer(CTX, RenderOptions(view="all", header=True), out)
    renderer.add(build_rows(["1"], {"1": _gpu_job("1", {"0": 90.0})}, {}))
    after_first = out.getvalue()
    assert any(ln.startswith("1 ") or ln.startswith("1\t") or ln.split()[:1] == ["1"]
               for ln in after_first.splitlines() if ln.strip()), after_first
    assert "Summary by metric" not in after_first
    assert "\u2588" not in after_first

    renderer.add(build_rows(["2"], {"2": _gpu_job("2", {"0": 10.0})}, {}))
    renderer.finish()
    whole = out.getvalue()
    assert whole.startswith(after_first), "an earlier row must not be rewritten"
    assert "Summary by metric" in whole and "\u2588" in whole


def test_each_add_flushes_so_a_pipe_sees_the_rows(monkeypatch):
    flushes = []

    class Watched(io.StringIO):
        def flush(self):
            flushes.append(len(self.getvalue()))

    out = Watched()
    renderer = report.SummaryRenderer(CTX, RenderOptions(view="all", header=True), out)
    renderer.add(build_rows(["1"], {"1": _gpu_job("1", {"0": 90.0})}, {}))
    first = len(out.getvalue())
    renderer.add(build_rows(["2"], {"2": _gpu_job("2", {"0": 10.0})}, {}))
    assert 0 < first < len(out.getvalue())
    assert first in flushes, "the rows of the first add were not flushed"
    assert flushes[-1] == len(out.getvalue()), "the rows of the second add were not flushed"


def test_the_report_is_three_numbered_sections():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 5.0})}
    got = [(n, t) for n, t, _lines in _sections(records)]
    assert got == [(1, "Problem jobs"),
                   (2, "Summary by metric"),
                   (3, "Average efficiency  (filled = used, gray = idle)")]


def test_the_sections_hold_what_their_titles_say():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 1.0})}
    sections = _sections(records)
    one = _named(sections, "Summary by metric")
    two = _named(sections, "Average efficiency")
    three = _named(sections, "Problem jobs")
    assert any(ln.startswith("METRIC") for ln in one[2])
    assert not any(ln.startswith("Used/") for ln in one[2]), one[2][:2]
    bars, note = [], []
    for line in two[2]:
        (bars if ("\u2588" in line or "\u2591" in line) else note).append(line)
    assert bars
    assert " ".join(line.strip() for line in note).startswith(
        "bars are the USED share above")
    assert any(ln.startswith(("CPU only", "GPU only", "Wasteful CPU and GPU"))
               for ln in three[2])
    assert any(ln.startswith("Jobs:") for ln in three[2])


def test_numbering_is_sequential_over_the_sections_actually_printed():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 5.0})}
    without = [(n, t) for n, t, _l in _sections(records, plot_avgeff=False)]
    assert without == [(1, "Problem jobs"), (2, "Summary by metric")]


def test_a_single_job_gets_the_first_two_sections_only():
    got = [(n, t) for n, t, _l in _sections({"1": _gpu_job("1", {"0": 90.0})})]
    assert [n for n, _t in got] == [1, 2]
    assert "Problem jobs" not in [t for _n, t in got]


def test_each_rule_spans_its_own_sections_widest_visible_line():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 5.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="gpu", header=True, color=True,
                           thresholds=_thresholds()), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    lines = out.getvalue().splitlines()
    headings = [i for i, line in enumerate(lines) if re.match(r"^\d+\. ", line)]
    assert headings, lines
    for i in headings:
        line = lines[i]
        rule = lines[i + 1]
        assert set(rule) == {"-"}
        body = []
        for ln in lines[i + 2:]:
            if not ln or re.match(r"^\d+\. ", ln):
                break
            body.append(len(report._ESC_RE.sub("", ln)))
        assert len(rule) == max(body + [len(line)])


def test_noheader_drops_the_section_furniture_but_keeps_the_data():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 1.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=False), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    text = out.getvalue()
    assert "1. Summary by metric" not in text and "---" not in text
    assert "\u2588" in text and "GPU only" in text


def test_csv_gets_no_section_furniture():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 5.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True, csv=True), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    text = out.getvalue()
    for furniture in ("1. ", "2. ", "3. ", "\u2588", "\u2591", "---"):
        assert furniture not in text
    _, parsed = plot.parse_csv(io.StringIO(text))
    assert [r["JOBID"] for r in parsed] == ["1", "2"]


def test_the_bars_show_the_used_column():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 30.0})}
    bars = _eff_bars(records)
    rows = _stat_rows(records)
    assert set(bars) == set(rows)
    assert bars["GPU%"][1] == 60
    for metric, (_blocks, pct) in bars.items():
        used = int(rows[metric]["USED"].rsplit("(", 1)[1].rstrip("%)"))
        assert pct == used, (metric, pct, used)


def test_the_bars_follow_the_tables_metric_set():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    assert list(_eff_bars(records)) == ["CPU%", "MEM%", "GPU%", "GMEM%"]
    assert list(_eff_bars(records, view="cpu")) == ["CPU%", "MEM%"]
    assert list(_eff_bars(records, view="gpu")) == ["GPU%", "GMEM%"]


def test_power_gets_a_table_row_but_no_bar():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    dcgm = {j: ({"POWER_W": 300.0, "SM_ACT%": 40.0}, {}) for j in records}
    bars = _eff_bars(records, show_dcgm=True, dcgm_data=dcgm, specs=gpu_catalog().default_specs)
    assert "SM_ACT%" in bars and "POWER_W" not in bars
    assert "POWER_W" in _power_stats(300.0)


def test_a_nonzero_bar_is_never_drawn_empty():
    records = {"1": _gpu_job("1", {"0": 1.0}), "2": _gpu_job("2", {"0": 1.0})}
    blocks, pct = _eff_bars(records)["GPU%"]
    assert pct == 1 and blocks == 1


def test_the_bars_are_tinted_by_band_and_only_when_colour_is_on():
    records = {"1": _gpu_job("1", {"0": 95.0}), "2": _gpu_job("2", {"0": 95.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="gpu", header=True, plot_avgeff=True, color=True,
                           thresholds=_thresholds()), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    bar = [ln for ln in out.getvalue().splitlines()
           if "\u2588" in ln and "%" in ln and "GLYPH" not in ln][-1]
    assert report._SGR["green"] in bar
    assert "\033" not in "".join(_eff_bars(records, view="gpu"))


def test_no_bars_in_csv_or_under_no_plot():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    assert _eff_bars(records, csv=True) == {}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True, plot_avgeff=False), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    assert "\u2588" not in out.getvalue()

    shown = io.StringIO()
    default = report.SummaryRenderer(CTX, RenderOptions(view="all", header=True), shown)
    default.add(build_rows(list(records), records, {}))
    default.finish()
    assert "\u2588" in shown.getvalue()


def test_a_single_job_gets_bars_too():
    records = {"1": _gpu_job("1", {"0": 90.0})}
    assert _eff_bars(records)["GPU%"] == (31, 90)


def _finish(records, view="all", **kw):
    out = io.StringIO()
    dcgm_data = kw.pop("dcgm_data", None)
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view=view, header=kw.pop("header", True), **kw), out)
    renderer.add(build_rows(list(records), records, dcgm_data or {}))
    renderer.finish()
    return out.getvalue()


def test_single_job_efficiency_is_combined_when_cpu_and_gpu_both_present():
    records = {"1": _gpu_job("1", {"0": 90.0})}
    text = _finish(records, view="all")
    assert "Efficiency: good (>40%)" in text


def test_single_job_efficiency_falls_back_to_plain_gpu_for_a_gpu_view():
    records = {"1": _gpu_job("1", {"0": 0.5})}
    text = _finish(records, view="gpu")
    assert "Efficiency: wasteful (<2%)" in text


def test_single_job_efficiency_uses_cpu_alone_for_a_cpu_view():
    records = {"1": _gpu_job("1", None)}
    text = _finish(records, view="cpu")
    assert "Efficiency: good (>40%)" in text


def test_single_job_efficiency_is_not_skewed_by_power_w_wattage():
    records = {"1": _gpu_job("1", {"0": 31.0})}
    dcgm_data = {"1": ({"SM_ACT%": 20.0, "TENSOR%": 3.0, "DRAM%": 19.0, "POWER_W": 219.0}, {})}
    text = _finish(records, view="all", show_dcgm=True, dcgm_data=dcgm_data)
    assert "Efficiency: average (20-40%)" in text


SM_ACT_FAILED = {"SM_ACT%": "the SM_ACT% summary query failed: query timed out"}

IDLE_GPU = {"SM_ACT%": 0.0, "TENSOR%": 0.0, "DRAM%": 0.0, "POWER_W": 219.0}


def test_a_single_job_whose_voting_metric_failed_is_not_graded_on_the_others():
    records = {"1": _gpu_job("1", {"0": 0.5})}
    answered = {h: v for h, v in IDLE_GPU.items() if h != "SM_ACT%"}
    graded = _finish(records, view="all", show_dcgm=True, dcgm_data={"1": (answered, {})})
    assert "Efficiency: inefficient" in graded
    text = _finish(records, view="all", show_dcgm=True,
                   dcgm_data={"1": (answered, {}, {}, SM_ACT_FAILED)})
    assert ("Efficiency: unknown: the SM_ACT% summary query failed: query timed out. A metric "
            "whose query failed is unknown, not absent, so no grade is given without it.") in text
    assert "Efficiency: inefficient" not in text


def test_a_job_whose_voting_metric_failed_is_left_off_the_problem_lists_and_counted():
    records = {"1": _gpu_job("1", {"0": 0.5}), "2": _gpu_job("2", {"0": 0.5})}
    answered = {h: v for h, v in IDLE_GPU.items() if h != "SM_ACT%"}
    text = _finish(records, view="all", show_dcgm=True,
                   dcgm_data={"1": (IDLE_GPU, {}), "2": (answered, {}, {}, SM_ACT_FAILED)})
    assert "GPU only (1)" in text
    assert "query-failed=1" in text


def test_a_failed_query_a_stored_figure_stands_in_for_leaves_the_grade_as_it_was():
    records = {"1": _gpu_job("1", {"0": 0.5})}
    text = _finish(records, view="all", show_dcgm=True,
                   dcgm_data={"1": (IDLE_GPU, {}, {}, SM_ACT_FAILED)})
    assert "Efficiency: inefficient" in text


def test_single_job_efficiency_describes_the_voting_metrics():
    records = {"1": _gpu_job("1", {"0": 90.0})}
    dcgm_data = {"1": ({"SM_ACT%": 20.0, "TENSOR%": 3.0, "DRAM%": 19.0, "POWER_W": 219.0}, {})}
    text = _finish(records, view="all", show_dcgm=True, dcgm_data=dcgm_data,
                  thresholds=_thresholds())
    assert "Graded by best of GPU%" in text
    assert "POWER_W lowers it below the floor" in text
    assert "CPU% can vote no higher than inefficient" in text


@pytest.mark.usefixtures("hermetic_config")
def test_efficiency_description_names_a_site_configured_ceiling(tmp_path):
    from sgpu.scope.config import load_config
    from sgpu.scope.job_eff import classify_description

    path = tmp_path / "c.toml"
    path.write_text('[eff]\nvote = ["gpu", "sm_act", "cpu"]\n'
                    '[eff.ceiling]\nsm_act = "average"\n')
    thresholds = load_config(str(path)).thresholds
    text = classify_description(["GPU%", "SM_ACT%", "CPU%"], [], thresholds)
    assert "SM_ACT% can vote no higher than average" in text
    assert "CPU% can vote no higher than inefficient" in text
    assert "GPU% can vote" not in text


def test_single_job_efficiency_description_omits_cpu_for_a_gpu_view():
    records = {"1": _gpu_job("1", {"0": 90.0})}
    text = _finish(records, view="gpu")
    assert "Graded by best of GPU%" in text
    assert "CPU% splits the worst band" not in text


def test_single_job_efficiency_description_for_a_cpu_view():
    records = {"1": _gpu_job("1", None)}
    text = _finish(records, view="cpu")
    assert "Graded by best of CPU%" in text


def test_single_job_with_no_jobstats_gets_no_efficiency_line():
    record = JobRecord(jobid="1", state="COMPLETED", name="j", runtime="00:10:00",
                       nodes="1", gpus=0, stats={}, start=1000, end=1100, duration=100,
                       jobid_raw="1", cluster="c", user="alice")
    text = _finish({"1": record})
    assert "Efficiency:" not in text


def test_a_multi_job_selection_gets_no_efficiency_line():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 5.0})}
    text = _finish(records)
    assert "Efficiency:" not in text


def test_the_bar_title_obeys_noheader():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="gpu", header=False, plot_avgeff=True), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    text = out.getvalue()
    assert "Avg efficiency" not in text and "\u2588" in text


def test_the_stat_table_carries_a_legend():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(CTX, RenderOptions(legend="full", view="all", header=True), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    text = out.getvalue()
    assert "GOOD above 20%, OK above 10%, BAD otherwise" in text
    assert "POWER_W is GOOD above 100 W and BAD below" in text
    assert "GOOD/OK/BAD sum to it" in text
    assert "USED measures it" in text and "no BAD jobs" in text
    lines = text.splitlines()
    legend = renderer._legend(["GPU%", "CPU%"])
    header = lines.index(next(ln for ln in lines if ln.startswith("METRIC")))
    first = next(i for i in range(header + 1, len(lines)) if lines[i][:1].isspace())
    assert all(not lines[i][:1].isspace() for i in range(header + 1, first)), \
        "something other than a data row sits between the header and the legend"
    assert ([ln.strip() for ln in lines[first:first + len(legend)]]
            == [ln.strip() for ln in legend]), "the legend is not directly under the rows"
    assert all(len(ln) <= 132 for ln in renderer._legend(["GPU%", "CPU%"]))


_AVERAGING_OPENERS = ("Averaged over time:", "Not averaged over time:")


def _averaging_line(text):
    lines = [ln.strip() for ln in text.splitlines()]
    start = next(i for i, ln in enumerate(lines) if ln.startswith(_AVERAGING_OPENERS))
    end = next(i for i, ln in enumerate(lines[start:], start)
               if ln.startswith("JOBS is how many"))
    return " ".join(lines[start:end])


@pytest.mark.parametrize("folded,expected,absent", [
    (False, ("Not averaged over time", "most recent scrape",
             "cores/GB/GPUs each holds now", "--runtime-avg"),
     ("whole runtime", "resource-time")),
    (True, ("Averaged over time", "mean over its whole runtime",
            "Pooled across jobs by resource-time", "10-hour job weighs ten times"),
     ("most recent scrape", "--runtime-avg")),
])
def test_the_summary_says_how_it_averaged(folded, expected, absent):
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(legend="full", view="all", header=True, time_weighted=folded), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    line = _averaging_line(out.getvalue())
    for phrase in expected:
        assert phrase in line, phrase
    for phrase in absent:
        assert phrase not in line, phrase


def test_the_note_and_the_used_label_cannot_disagree():
    for folded, unit in ((True, "Used/GPU-hr:"), (False, "Used/GPU:")):
        out = io.StringIO()
        renderer = report.SummaryRenderer(
            CTX, RenderOptions(view="all", header=True, time_weighted=folded), out)
        renderer.add(build_rows(["1", "2"], {"1": _gpu_job("1", {"0": 90.0}),
                                  "2": _gpu_job("2", {"0": 10.0})}, {}))
        renderer.finish()
        text = out.getvalue()
        assert unit in text
        assert ("most recent scrape" in text) is not folded, text


def test_a_single_job_is_not_described_as_pooled():
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(legend="full", view="all", header=True, time_weighted=True), out)
    renderer.add(build_rows(["1"], {"1": _gpu_job("1", {"0": 90.0})}, {}))
    renderer.finish()
    text = out.getvalue()
    line = _averaging_line(text)
    assert "this job's mean over its whole runtime" in line
    assert "Pooled" not in line and "weighs ten times" not in line
    flat = " ".join(ln.strip() for ln in text.splitlines())
    assert "bars are the USED share above, averaged over the job's whole runtime" in flat
    assert "pooled by" not in flat


@pytest.mark.parametrize("folded,names_flag", [(False, True), (True, False)])
def test_the_bars_note_names_the_flag_only_when_there_is_another_answer(folded, names_flag):
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    two = _named(_sections(records, time_weighted=folded), "Average efficiency")
    note = " ".join(ln.strip() for ln in two[2] if "\u2588" not in ln and "\u2591" not in ln)
    assert note.startswith("bars are the USED share above"), note
    assert ("--runtime-avg" in note) is names_flag, note


@pytest.mark.parametrize("folded,caveated", [(False, True), (True, False)])
def test_a_single_job_verdict_says_what_it_graded(folded, caveated):
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True, time_weighted=folded), out)
    renderer.add(build_rows(["1"], {"1": _gpu_job("1", {"0": 90.0})}, {}))
    renderer.finish()
    text = out.getvalue()
    assert "Efficiency:" in text and "Graded by" in text
    assert ("Graded on the most recent scrape" in text) is caveated, text
    assert ("--runtime-avg to grade the runtime mean" in text) is caveated, text


def test_the_bars_note_never_widens_its_section():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    two = _named(_sections(records), "Average efficiency")
    widest = max(len(ln) for ln in two[2] if "█" in ln or "░" in ln)
    assert all(len(ln) <= widest for ln in two[2])


def test_noheader_drops_both_averaging_notes():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=False), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    text = out.getvalue()
    assert not any(o in text for o in _AVERAGING_OPENERS)
    assert "bars are the USED share above" not in text
    assert "█" in text


def test_the_legend_names_each_metrics_cutoffs_once_they_differ():
    from sgpu.scope.config import Thresholds
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(legend="full", view="all", header=True,
                          thresholds=Thresholds(by_metric={"CPU%": {"inefficient": 15.0}})),
        out)
    lines = renderer._legend(["CPU%", "GPU%"])
    text = " ".join(ln.strip() for ln in lines)
    assert "each metric's own OK/GOOD edges" in text
    assert "CPU% 15/20" in text and "GPU% 10/20" in text
    assert "POWER_W is GOOD above 100 W" in text
    assert all(len(ln) <= 132 for ln in lines)


def test_the_short_legend_holds_while_the_columns_divide_at_the_same_edges():
    from sgpu.scope.config import Thresholds
    out = io.StringIO()

    renderer = report.SummaryRenderer(CTX, RenderOptions(legend="full", view="all", header=True), out)
    text = " ".join(renderer._legend(["CPU%", "GPU%", "SM_ACT%"]))
    assert "GOOD above 20%, OK above 10%, BAD otherwise" in text
    assert "own OK/GOOD edges" not in text

    differs = RenderOptions(legend="full", view="all", header=True,
                            thresholds=Thresholds(by_metric={"CPU%": {"improvement": 30.0}}))
    text = " ".join(report.SummaryRenderer(CTX, differs, out)._legend(
        ["CPU%", "GPU%", "SM_ACT%"]))
    assert "own OK/GOOD edges" in text and "CPU% 10/30" in text


def test_a_long_per_metric_legend_wraps_rather_than_running_off():
    from sgpu.scope.config import Thresholds
    headers = ["GPU%", "CPU%", "MEM%", "GMEM%", "SM_ACT%", "TENSOR%", "DRAM%",
               "OCC%", "ENGINE%", "FP16%", "FP32%", "FP64%", "MEMCP%"]
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(legend="full", view="all", header=True,
                          thresholds=Thresholds(by_metric={"CPU%": {"improvement": 30.0}})),
        out)
    lines = renderer._legend(headers)
    assert len(lines) > len(report.SummaryRenderer.STAT_LEGEND)
    assert all(len(ln) <= 132 for ln in lines)
    assert "MEMCP% 10/20" in " ".join(ln.strip() for ln in lines)


def test_the_legend_is_suppressed_with_noheader_and_in_csv():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    for options in (RenderOptions(view="all", header=False),
                    RenderOptions(view="all", header=True, csv=True)):
        out = io.StringIO()
        renderer = report.SummaryRenderer(CTX, options, out)
        renderer.add(build_rows(list(records), records, {}))
        renderer.finish()
        assert "RED<" not in out.getvalue()


def test_a_selection_can_be_half_idle_with_no_red_job():
    records = {str(i): _timed_job(str(i), 3600, cores=4, cpu_seconds=0.5 * 4 * 3600)
               for i in range(6)}
    row = _stat_rows(records, view="cpu", time_weighted=True)["CPU%"]
    assert row["BAD"] == "0"
    assert row["USED"] == "12h (50%)"
    assert row["GOOD"] == "6"


def test_the_default_view_reports_both_resources():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}

    def lines(view):
        out = io.StringIO()
        renderer = report.SummaryRenderer(
            CTX, RenderOptions(view=view, header=True), out)
        renderer.add(build_rows(list(records), records, {}))
        renderer.finish()
        return out.getvalue()

    assert list(_stat_rows(records)) == ["CPU%", "MEM%", "GPU%", "GMEM%"]
    assert "Used/GPU:" in lines("all")
    assert list(_stat_rows(records, view="gpu")) == ["GPU%", "GMEM%"]
    assert list(_stat_rows(records, view="cpu")) == ["CPU%", "MEM%"]


def test_the_totals_line_reconciles_with_its_own_percentage():
    records = {"a": _gpu_job("a", {"0": 90.0}), "b": _gpu_job("b", {"0": 80.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(CTX, RenderOptions(view="gpu", header=True), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    assert _stat_rows(records, view="gpu")["GPU%"]["USED"] == "1.7 (85%)"


def test_the_used_cell_is_the_share_that_did_work():
    records = {"idle": _gpu_job("idle", {str(i): 0.0 for i in range(3)}),
               "busy": _gpu_job("busy", {"0": 100.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(CTX, RenderOptions(view="all", header=True), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    assert _stat_rows(records)["GPU%"]["USED"] == "1 (25%)"


def test_every_graded_column_gets_a_row_in_column_order():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    dcgm = {j: ({"SM_ACT%": 50.0, "OCC%": 20.0, "TENSOR%": 1.0, "DRAM%": 8.0,
                 "ENGINE%": 30.0}, {})
            for j in records}
    rows = _stat_rows(records, show_dcgm=True, dcgm_data=dcgm, specs=gpu_catalog().default_specs)
    assert list(rows) == ["CPU%", "MEM%", "GPU%", "GMEM%",
                          "SM_ACT%", "TENSOR%", "DRAM%"]
    wide = _stat_rows(records, show_dcgm=True, dcgm_data=dcgm, specs=gpu_catalog().all_specs)
    assert list(wide)[:7] == list(rows)
    assert "ENGINE%" in wide and "ENGINE%" not in rows
    assert "OCC%" in wide and "OCC%" not in rows


def test_a_job_with_no_stored_summary_votes_in_no_tally():
    good = _gpu_job("good", {"0": 90.0})
    blank = dataclasses.replace(_gpu_job("blank", {"0": 5.0}), stats={})
    records = {"good": good, "blank": blank}
    dcgm = {j: ({"SM_ACT%": 5.0}, {}) for j in records}
    rows = _stat_rows(records, show_dcgm=True, dcgm_data=dcgm, specs=gpu_catalog().default_specs)
    for metric in ("GPU%", "SM_ACT%"):
        good, ok, bad = _counts(rows[metric])
        assert good + ok + bad == 1, (metric, rows[metric])
        assert rows[metric]["JOBS"] == "1", rows[metric]
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True, show_dcgm=True), out,
        specs=gpu_catalog().default_specs)
    renderer.add(build_rows(list(records), records, dcgm))
    renderer.finish()
    text = out.getvalue()
    assert "blank" in text and "no-jobstats=1" in text


def test_a_job_with_no_stored_summary_but_slurm_host_figures_votes(monkeypatch):
    from sgpu.scope import cpu, extra_metric
    from sgpu.scope.job_ave_stats import apply_slurm_host
    assert "slurm" in cpu.catalog().preference
    good = _gpu_job("good", {"0": 90.0})
    filled = dataclasses.replace(_gpu_job("filled", {"0": 5.0}), stats={})
    records = {"good": good, "filled": filled}
    monkeypatch.setattr(extra_metric, "collect", lambda jobids, timeout, **_kw: {
        "filled": extra_metric.SlurmMetrics(jobid="filled", gpus=1, total_cpu_s=60.0,
                                            cpu_time_s=200.0, used_mem_bytes=8 * GIB,
                                            req_mem_bytes=16 * GIB)})
    assert apply_slurm_host(records, ["filled"]) == 1
    row, = build_rows(["filled"], records, {})
    assert row.has_summary and row.metrics.known() == {"CPU%": 30, "MEM%": 50}
    dcgm = {j: ({"SM_ACT%": 5.0}, {}) for j in records}
    specs = gpu_catalog().default_specs
    rows = _stat_rows(records, show_dcgm=True, dcgm_data=dcgm, specs=specs)
    assert [rows[metric]["JOBS"] for metric in ("CPU%", "MEM%", "SM_ACT%", "GPU%")] == [
        "2", "2", "2", "1"]
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True, show_dcgm=True), out, specs=specs)
    renderer.add(build_rows(list(records), records, dcgm))
    renderer.finish()
    assert "no-jobstats" not in out.getvalue()


def test_the_metrics_guide_says_slurm_figures_fill_a_missing_summary_and_vote():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[2]
    text = " ".join((root / "docs" / "scope" / "metrics.md").read_text().split())
    assert "| finished, summary absent or `JS1:Short` | blank | Prometheus |" not in text
    assert "A job with no stored summary is left out of every tally" not in text
    assert ("| finished, summary absent or `JS1:Short` | Slurm accounting; blank when it has "
            "no figures | blank | Prometheus |") in text
    assert "So `no-jobstats` counts the jobs missing all summary data" in text
    reference = " ".join((root / "docs" / "scope" / "reference.md").read_text().split())
    assert "`no-jobstats` counts jobs with no stored summary" not in reference
    assert ("`no-jobstats` counts the jobs missing all summary data: no jobstats summary and "
            "no `CPU%` or `MEM%` from Slurm accounting") in reference


def test_a_jobstats_summary_without_gpu_data_still_votes():
    records = {"cpu_only": _gpu_job("cpu_only", None),
               "gpu": _gpu_job("gpu", {"0": 90.0})}
    rows = _stat_rows(records)
    cpu_red, cpu_yellow, cpu_green = _counts(rows["CPU%"])[::-1]
    assert cpu_red + cpu_yellow + cpu_green == 2
    gpu_red, gpu_yellow, gpu_green = _counts(rows["GPU%"])[::-1]
    assert gpu_red + gpu_yellow + gpu_green == 1


def test_a_metric_no_job_reported_is_omitted():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    dcgm = {j: ({"SM_ACT%": 50.0}, {}) for j in records}
    rows = _stat_rows(records, show_dcgm=True, dcgm_data=dcgm, specs=gpu_catalog().default_specs)
    assert "SM_ACT%" in rows
    assert "OCC%" not in rows and "TENSOR%" not in rows and "DRAM%" not in rows


def test_each_metric_is_weighted_by_the_resource_it_measures():
    records = {j: _timed_job(j, 3600, gpu_util=50.0, gpus=2, cores=4,
                             cpu_seconds=3600 * 4 * 0.5, total_gb=16)
               for j in ("a", "b")}
    rows = _stat_rows(records, time_weighted=True)
    assert rows["CPU%"]["USED"] == "4h (50%)"
    assert rows["MEM%"]["USED"] == "16GBh (50%)"
    assert rows["GPU%"]["USED"] == "2h (50%)"
    assert rows["GMEM%"]["USED"] == "2h (50%)"


def test_byte_amounts_promote_to_terabytes_consistently_within_a_row():
    records = {j: _timed_job(j, 3600, gpu_util=50.0, total_gb=20000, used_gb=1000)
               for j in ("a", "b")}
    row = _stat_rows(records, time_weighted=True)["MEM%"]
    assert "TBh" in row["USED"], row


def test_the_band_cells_are_tinted_and_idle_takes_the_pooled_grade():
    records = {"1": _gpu_job("1", {"0": 2.0}), "2": _gpu_job("2", {"0": 4.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="gpu", header=True, color=True,
                           thresholds=_thresholds()), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    line = [ln for ln in out.getvalue().splitlines() if ln.startswith("GPU%")][0]
    assert line.count(report._SGR["red"]) == 3
    assert report._ESC_RE.sub("", line).split()[-1] == "\u2588\u2588"
    assert report._SGR["yellow"] in line and report._SGR["green"] in line
    assert not line.startswith("\033")


def test_the_table_is_plain_in_csv_mode_and_when_color_is_off():
    records = {"1": _gpu_job("1", {"0": 2.0}), "2": _gpu_job("2", {"0": 90.0})}
    for options in (RenderOptions(view="gpu", header=True, color=False),
                    RenderOptions(view="gpu", header=True, color=True, csv=True)):
        out = io.StringIO()
        renderer = report.SummaryRenderer(CTX, options, out)
        renderer.add(build_rows(list(records), records, {}))
        renderer.finish()
        assert "\033" not in out.getvalue()


def test_worst_ranks_by_wasted_resource_not_by_size():
    records = {"big": _timed_job("big", 100 * 3600, gpu_util=1.0),
               "small": _timed_job("small", 10 * 3600, gpu_util=0.0)}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True, time_weighted=True), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    block = _wasteful_blocks(out.getvalue())["GPU only"]
    assert block.index("big") < block.index("small")


CATEGORIES = ("CPU only", "GPU only", "Wasteful CPU and GPU")


def _wasteful_blocks(text):
    blocks = {}
    label = None
    for ln in text.splitlines():
        head = ln.split("(")[0].strip()
        if head in CATEGORIES:
            label, blocks[label] = head, []
        elif ln.startswith("Jobs:") or not ln.strip():
            label = None
        elif label is not None and not ln.split()[:1] == ["USER"]:
            blocks[label].append(ln)
    return {label: "\n".join(rows) for label, rows in blocks.items()}


def test_wasteful_headings_state_their_own_criteria():
    records = {
        "gpuhog": _timed_job("gpuhog", 3600, gpu_util=0.0, gpus=10, cores=2,
                             cpu_seconds=6480),
        "cpuhog": _timed_job("cpuhog", 3600, gpu_util=95.0, gpus=1, cores=100,
                             cpu_seconds=0),
        "both": _timed_job("both", 3600, gpu_util=0.0, gpus=4, cores=40,
                           cpu_seconds=0),
    }
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True, time_weighted=True), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    text = out.getvalue()
    assert "GPU only (" in text and "GPU < 2%" in text
    assert "CPU only (" in text and "CPU < 2%" in text
    assert "Wasteful CPU and GPU (" in text
    assert "CPU < 2% and GPU < 2% and SM < 2%" in text


def test_a_custom_wasteful_cutoff_changes_membership_and_the_heading():
    from sgpu.scope.config import Thresholds
    records = {"1": _timed_job("1", 3600, gpu_util=0.0, gpus=1, cores=10,
                               cpu_seconds=int(0.06 * 3600 * 10)),
               "2": _timed_job("2", 3600, gpu_util=90.0, gpus=1, cores=1,
                               cpu_seconds=int(0.9 * 3600))}

    def worst(thresholds):
        out = io.StringIO()
        renderer = report.SummaryRenderer(
            CTX, RenderOptions(view="all", header=True, time_weighted=True,
                              thresholds=thresholds), out)
        renderer.add(build_rows(list(records), records, {}))
        renderer.finish()
        return out.getvalue()

    default = worst(Thresholds())
    assert "Wasteful CPU and GPU (0)" in default, "an empty category still names itself"
    assert "CPU only (0)" in default

    widened = worst(Thresholds(defaults={"wasteful": 8}))
    assert "Wasteful CPU and GPU" in widened and "CPU < 8% and GPU < 8%" in widened

    cpu_only = worst(Thresholds(by_metric={"CPU%": {"wasteful": 8.0}}))
    assert "CPU < 8%" in cpu_only
    assert "Wasteful CPU and GPU" in cpu_only and "GPU < 2%" in cpu_only


def test_the_power_heading_states_watts_not_percent():
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True, show_dcgm=True, time_weighted=True),
        out, specs=gpu_catalog().default_specs)
    assert renderer._criteria(("POWER_W",)) == "POWER < 100W"
    assert renderer._criteria(("GPU%",)) == "GPU < 2%"
    assert renderer._criteria(("GPU%", "POWER_W"), join=" and ") == \
        "GPU < 2% and POWER < 100W"


def _power_job(jid, seconds, watts, gpu_util=50.0, gpus=1, cores=2, cpu_seconds=None):
    return _timed_job(jid, seconds, gpu_util=gpu_util, gpus=gpus, cores=cores,
                      cpu_seconds=cpu_seconds)


def _worst_with_power(records, watts, **kw):
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view=kw.get("view", "all"), header=True, show_dcgm=True,
                           time_weighted=kw.get("time_weighted", True)),
        out, specs=gpu_catalog().default_specs)
    dcgm = {j: ({"POWER_W": watts[j], "SM_ACT%": kw.get("sm", {}).get(j, 50.0)}, {})
            for j in records}
    renderer.add(build_rows(list(records), records, dcgm))
    renderer.finish()
    return _wasteful_blocks(out.getvalue())


def test_power_waste_is_gpu_hours_below_the_floor():
    records = {"long_idle": _power_job("long_idle", 10 * 3600, None, gpu_util=0.0),
               "short_idle": _power_job("short_idle", 3600, None, gpu_util=0.0),
               "busy": _power_job("busy", 50 * 3600, None, gpu_util=90.0)}
    rows = _worst_with_power(records, {"long_idle": 73.0, "short_idle": 73.0,
                                      "busy": 300.0},
                             sm={"long_idle": 0.0, "short_idle": 0.0, "busy": 90.0})
    power = rows["GPU only"]
    assert power.index("long_idle") < power.index("short_idle")
    assert "busy" not in power
    assert "73" in power and "10:00:00" in power


def _owned(jid, user, seconds, gpu_util, gpus=1):
    return dataclasses.replace(
        _timed_job(jid, seconds, gpu_util=gpu_util, gpus=gpus, cpu_seconds=0),
        user=user)


def _worst_block(records, **kw):
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view=kw.get("view", "gpu"), header=True,
                           time_weighted=True, color=kw.get("color", False),
                           thresholds=kw.get("thresholds"),
                           worst_jobs=kw.get("worst_jobs", report.DEFAULT_WORST_JOBS),
                           long_running=kw.get("long_running",
                                               report.LONG_RUNNING)), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    return _numbered(out.getvalue(), "Problem jobs")


def test_every_wasteful_entry_is_red_and_the_long_ones_brighter():
    records = {"long": _owned("long", "u1", 3 * 3600 + 1, 0.0),
               "brief": _owned("brief", "u1", 3 * 3600 - 1, 0.0)}
    block = "".join(_worst_block(records, color=True, thresholds=_thresholds()))
    assert report._SGR["long_running"] + "long" in block
    assert report._SGR["wasteful"] + "brief" in block
    assert report._SGR["long_running"] != report._SGR["wasteful"]
    assert report._SGR["long_running"] + "brief" not in block
    assert report.LONG_RUNNING == 3 * 3600
    assert "\033" not in "".join(_worst_block(records))


def _power_stats(watts):
    records = {"a": _power_job("a", 3600, None), "b": _power_job("b", 7200, None)}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True, show_dcgm=True, time_weighted=True),
        out, specs=gpu_catalog().default_specs)
    renderer.add(build_rows(list(records), records,
                 {j: ({"POWER_W": watts, "SM_ACT%": 40.0}, {}) for j in records}))
    renderer.finish()
    lines = out.getvalue().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("METRIC"))
    table = itertools.takewhile(bool, lines[start + 1:])
    return {ln.split()[0]: ln for ln in table
            if not ln.startswith(("Wasteful", "Jobs"))}


def _power_rows(watts):
    header = report.SummaryRenderer.STAT_HEADERS[1:]
    return {metric: dict(zip(header, re.split(r"\s{2,}", line.strip())[1:]))
            for metric, line in _power_stats(watts).items()}


def test_power_gets_a_stats_table_row():
    under = _power_stats(73.0)
    assert "POWER_W" in under and "SM_ACT%" in under
    assert "(0% >100W)" in under["POWER_W"]
    assert under["POWER_W"].split()[1] == "0h"

    over = _power_stats(300.0)
    assert "(100% >100W)" in over["POWER_W"]
    assert over["POWER_W"].split()[1] == "3h"


def _power_used(watts):
    return _power_rows(watts)["POWER_W"]["USED"]


def test_powers_used_is_all_or_nothing_not_proportional():
    assert _power_used(50.0) == _power_used(99.0) == "0h (0% >100W)"
    assert _power_used(101.0) == _power_used(500.0) == "3h (100% >100W)"


def test_a_metric_with_no_red_job_prints_no_worst_row():
    records = {"a": _power_job("a", 3600, None, gpu_util=90.0),
               "b": _power_job("b", 7200, None, gpu_util=80.0)}
    rows = _worst_with_power(records, {"a": 400.0, "b": 500.0}, sm={"a": 60.0, "b": 70.0})
    assert "Wasteful GPU" not in rows and "Wasteful POWER" not in rows
    assert rows == {}


def test_no_worst_line_when_nothing_is_red():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 80.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(CTX, RenderOptions(view="all", header=True), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    assert "Wasteful" not in out.getvalue()


def test_the_block_follows_the_cpu_view_to_cores():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(CTX, RenderOptions(view="cpu", header=True), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    text = out.getvalue()
    assert list(_stat_rows(records, view="cpu")) == ["CPU%", "MEM%"]
    assert "Used/cpu:" in text
    jobs = [ln for ln in text.splitlines() if ln.startswith("Jobs:")][0]
    assert "gpu-jobs" not in jobs and "gpus=" not in jobs


def _timed_job(jid, seconds, gpu_util=None, gpus=1, cores=2, cpu_seconds=None,
               used_gb=8, total_gb=16):
    if cpu_seconds is None:
        cpu_seconds = 0.5 * seconds * cores
    node = {"total_time": cpu_seconds, "cpus": cores,
            "used_memory": used_gb * GIB, "total_memory": total_gb * GIB}
    if gpu_util is not None:
        node["gpu_utilization"] = {str(i): gpu_util for i in range(gpus)}
        node["gpu_used_memory"] = {str(i): 40 * GIB for i in range(gpus)}
        node["gpu_total_memory"] = {str(i): 80 * GIB for i in range(gpus)}
    return JobRecord(jobid=jid, state="COMPLETED", name="j",
                     runtime="%d:%02d:%02d" % (seconds // 3600,
                                               seconds // 60 % 60, seconds % 60),
                     nodes="1",
                     gpus=gpus if gpu_util is not None else 0,
                     stats={"total_time": seconds, "nodes": {"n1": node}},
                     start=1000, end=1000 + seconds, duration=seconds,
                     jobid_raw=jid, cluster="c", user="alice")


def _tw_footers(records, **kw):
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", csv=True, header=True, time_weighted=True,
                           show_dcgm=kw.get("show_dcgm", False)),
        out, specs=kw.get("specs"))
    renderer.add(build_rows(list(records), records, kw.get("dcgm_data") or {}))
    renderer.finish()
    rows = {r.split(",")[0]: r.split(",") for r in out.getvalue().splitlines()}
    return {label: dict(zip(rows["JOBID"], cells)) for label, cells in rows.items()}


def test_short_jobs_do_not_outvote_one_long_job():
    records = {"long": _timed_job("long", 2 * 86400, gpu_util=100.0)}
    records.update({str(i): _timed_job(str(i), 300, gpu_util=0.0) for i in range(100)})
    footers = _tw_footers(records)
    assert footers["UsedPerGPUHour"]["GPU%"] == "85"
    assert "allocated=56.3h" in footers["StatGPU%"].values()
    assert "red=100" in footers["StatGPU%"].values()


def test_time_weighting_changes_the_answer_when_only_runtimes_differ():
    records = {"a": _timed_job("a", 36000, gpu_util=90.0),
               "b": _timed_job("b", 360, gpu_util=0.0)}
    assert _footers(records)["UsedPerGPU"]["GPU%"] == "45"
    assert _tw_footers(records)["UsedPerGPUHour"]["GPU%"] == "89"


def test_the_time_weighted_cpu_mean_is_the_pooled_utilization():
    records = {"a": _timed_job("a", 7200, cores=4, cpu_seconds=28800),
               "b": _timed_job("b", 300, cores=8, cpu_seconds=240)}
    footers = _tw_footers(records)
    pooled = 100 * (28800 + 240) / (7200 * 4 + 300 * 8)
    assert footers["UsedPerCPUHour"]["CPU%"] == str(round(pooled))
    assert _footers(records)["UsedPerCPU"]["CPU%"] == "40"


def test_a_job_with_no_runtime_is_excluded_and_reported():
    good = _timed_job("a", 3600, gpu_util=100.0)
    bad = dataclasses.replace(_timed_job("b", 3600, gpu_util=0.0), duration=None)
    footers = _tw_footers({"a": good, "b": bad})
    assert footers["UsedPerGPUHour"]["GPU%"] == "100"
    assert "no-runtime=1" in footers["Jobs"].values()


def test_instantaneous_running_values_are_not_time_weighted():
    records = {"a": _timed_job("a", 2 * 86400, gpu_util=100.0),
               "b": _timed_job("b", 300, gpu_util=0.0, gpus=3)}
    assert "UsedPerGPUHour" not in _footers(records)
    assert _footers(records)["UsedPerGPU"]["GPU%"] == "25"


def test_plot_skips_the_time_weighted_footer():
    records = {"a": _timed_job("a", 7200, gpu_util=100.0),
               "b": _timed_job("b", 300, gpu_util=0.0)}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", csv=True, header=True, time_weighted=True), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    _, rows = plot.parse_csv(io.StringIO(out.getvalue()))
    assert {r["JOBID"] for r in rows} == {"a", "b"}


def test_plot_skips_the_weighted_footer_too():
    records = {"1": _gpu_job("1", {"0": 0.0}),
               "2": _gpu_job("2", {"0": 100.0, "1": 100.0})}
    text = _render(summarize, list(records), records, {}, CTX,
                   RenderOptions(view="all", show_dcgm=False, csv=True, header=True))
    _, rows = plot.parse_csv(io.StringIO(text))
    assert {r["JOBID"] for r in rows} == {"1", "2"}


_ESC = re.compile(r"\033\[[0-9;]*m")

_TINTED = re.compile(r"\033\[3[0-9]m(\S+)")


def _tinted(row: str) -> list:
    """The text of each cell of ``row`` that a color opens, in order."""
    return _TINTED.findall(row)


def _thresholds():
    from sgpu.scope.config import Thresholds
    return Thresholds()


def _render_colored(records, color=True, csv=False, dcgm_data=None, show_dcgm=False):
    options = RenderOptions(view="all", show_dcgm=show_dcgm, csv=csv, header=True,
                            color=color, thresholds=_thresholds())
    return _render(summarize, list(records), records, dcgm_data or {}, CTX, options)


def test_no_color_by_default(gpu_record):
    text = _render(summarize, ["100"], {"100": gpu_record}, {}, CTX,
                   RenderOptions(view="all", show_dcgm=False, header=True))
    assert "\033[" not in text


def test_low_utilization_is_red_and_high_is_green():
    records = {"1": _gpu_job("1", {"0": 5.0}), "2": _gpu_job("2", {"0": 95.0})}
    lines = {r.split()[0]: r for r in _render_colored(records).splitlines()
             if r and r.split()[0] in ("1", "2")}
    assert "\033[31m5" in lines["1"]
    assert "\033[32m95" in lines["2"]


def test_the_middle_band_is_yellow():
    records = {"1": _gpu_job("1", {"0": 15.0}), "2": _gpu_job("2", {"0": 95.0})}
    row = [r for r in _render_colored(records).splitlines() if r.startswith("1 ")][0]
    assert "\033[33m15" in row


def test_color_does_not_shift_the_columns():
    records = {"1": _gpu_job("1", {"0": 5.0}), "2": _gpu_job("2", {"0": 95.0})}
    assert _ESC.sub("", _render_colored(records)) == _render_colored(records, color=False)


def _render_detail(records, color=True, dcgm_data=None):
    options = RenderOptions(view="all", show_dcgm=bool(dcgm_data), csv=False,
                            header=True, color=color, thresholds=_thresholds())
    return _render(detail, list(records), records, dcgm_data or {}, CTX, options)


def _multinode_job(jid="1"):
    def node(cpu_seconds, utils):
        return {"total_time": cpu_seconds, "cpus": 4,
                "used_memory": 8 * GIB, "total_memory": 16 * GIB,
                "gpu_utilization": utils,
                "gpu_used_memory": {k: 40 * GIB for k in utils},
                "gpu_total_memory": {k: 80 * GIB for k in utils}}
    return JobRecord(
        jobid=jid, state="COMPLETED", name="j", runtime="01:00:00", nodes="2", gpus=4,
        stats={"total_time": 100,
               "nodes": {"nodeA": node(200, {"0": 90.0, "1": 80.0}),
                         "nodeB": node(100, {"0": 10.0, "1": 20.0})}},
        start=0, end=100, duration=100, jobid_raw=jid, cluster="c", user="alice")


_RESET_T = "\033[0m"
_BAR_RE = re.compile(r"(\S+)\s+(<?\d+)%\s+[\u2588\u2591]+")


def _charts(records, **kw):
    options = RenderOptions(view=kw.get("view", "all"), show_dcgm=False,
                            csv=kw.get("csv", False), header=True,
                            color=kw.get("color", False), thresholds=_thresholds(),
                            nodename=kw.get("nodename"),
                            plot_avgeff=kw.get("plot_avgeff", True))
    text = _render(detail, list(records), records, {}, CTX, options)
    charts, row_units = {}, []
    for line in text.splitlines():
        plain = _ESC.sub("", line)
        bars = _BAR_RE.findall(plain)
        if bars:
            for (metric, pct), unit in zip(bars, row_units):
                charts[unit][metric] = int(pct.lstrip("<"))
        elif plain.startswith("    ") and plain.strip() and "Efficiency" not in plain:
            row_units = re.split(r"\s{3,}", plain.strip())
            for unit in row_units:
                charts.setdefault(unit, {})
    return charts, text


def test_in_columns_packs_blocks_side_by_side_in_reading_order():
    from sgpu.scope.report import in_columns
    blocks = [["a1", "a2"], ["b1", "b2"], ["c1", "c2"]]
    out = in_columns(blocks, columns=2, gap=2)
    assert out == ["a1  b1", "a2  b2", "c1", "c2"]


def test_the_column_count_follows_the_available_width():
    from sgpu.scope.report import MAX_CHART_COLUMNS, in_columns
    blocks = [["x" * 55] for _ in range(4)]
    assert len(in_columns(blocks, available=80)) == 4
    assert len(in_columns(blocks, available=132)) == 2
    assert len(in_columns(blocks, available=240)) == 1
    many = [["x" * 10] for _ in range(12)]
    widest = in_columns(many, available=10_000)
    assert len(widest) == len(many) / MAX_CHART_COLUMNS


def test_a_non_terminal_gets_a_fixed_width():
    from sgpu.scope.report import PIPED_CHART_WIDTH, terminal_width
    assert terminal_width(io.StringIO()) == PIPED_CHART_WIDTH


def test_a_terminal_that_reports_no_width_gets_the_default_too(monkeypatch):
    import os
    import shutil as _shutil

    from sgpu.scope.report import terminal_width

    monkeypatch.setattr(_shutil, "get_terminal_size",
                        lambda fallback=(80, 24): os.terminal_size((0, 0)))
    assert terminal_width(FakeTty(), default=116) == 116
    monkeypatch.setattr(_shutil, "get_terminal_size",
                        lambda fallback=(80, 24): os.terminal_size((90, 24)))
    assert terminal_width(FakeTty(), default=116) == 90


def _strip(values, cells=20, header="GPU%", step=60, options=None):
    from sgpu.scope import job_eff
    start = 1_000_000
    stamped = [(start + i * step, v) for i, v in enumerate(values) if v is not None]
    end = start + (len(values) - 1) * step
    bands = _thresholds()
    return report.level_strip(
        job_eff.bucket(stamped, start, end, cells),
        job_eff.bucket(stamped, start, end, cells, reduce=max),
        job_eff.cutoff(bands, header), job_eff.full_scale(bands, header),
        options=options, header=header)


def test_a_card_that_never_ran_draws_flat_however_much_it_jittered():
    from sgpu.scope.plot import braille_spark
    jitter = [0.4, 0.6] * 60
    assert set(_strip(jitter)) == {"."}
    assert len(set(braille_spark(jitter, 20)[0])) >= 1
    assert braille_spark(jitter, 20)[0] != _strip(jitter)


def test_a_fixed_axis_keeps_two_flat_series_apart():
    assert set(_strip([0.5] * 120)) == {"."}
    assert set(_strip([50.0] * 120)) == {"▅"}
    assert set(_strip([95.0] * 120)) == {"█"}


def test_a_cell_holding_one_busy_sample_is_not_drawn_idle():
    assert "." not in _strip([100, 0, 0] * 40, cells=40)
    assert set(_strip([0, 0, 0] * 40, cells=40)) == {"."}


def test_a_bucket_nothing_was_measured_in_draws_as_a_gap():
    from sgpu.scope import job_eff
    strip = report.level_strip([1.0, None, 1.0], [1.0, None, 1.0], 2.0, 100.0)
    assert strip == "%s %s" % (report.STRIP_IDLE, report.STRIP_IDLE)
    assert job_eff.bucket([], 0, 60, 3) == [None, None, None]


def test_the_strip_is_one_character_per_bucket():
    for cells in (1, 7, 20, 103):
        assert len(_strip([50.0] * 120, cells=cells)) == cells


def test_a_strip_is_never_drawn_finer_than_the_scrape_interval():
    assert report.strip_cells(116, 10, span=2400, step=60) == 41
    assert report.strip_cells(116, 10, span=86400, step=60) == 104
    assert report.strip_cells(30, 10, span=86400, step=60) == report.MIN_STRIP_CELLS


def test_the_axis_labels_sit_under_their_own_cells():
    from sgpu.scope import job_eff
    edges = job_eff.bucket_edges(1_000_000, 1_000_000 + 240 * 60, 80)
    rule, labels = report.strip_axis(edges, indent=2)
    assert len(rule) == 80 + 2
    ticks = [i for i, ch in enumerate(rule) if ch == "┬"]
    assert ticks and all(b - a >= 10 for a, b in zip(ticks, ticks[1:]))
    for i in ticks:
        assert labels[i:i + 5].strip(), "no label under the tick at %d" % i


def test_the_strip_carries_no_escapes_without_colour():
    plain = _strip([50.0] * 120, options=RenderOptions(thresholds=_thresholds()))
    assert "\033" not in plain


def test_tinting_the_strip_does_not_change_what_it_measures():
    options = RenderOptions(thresholds=_thresholds(), color=True)
    painted = _strip(([90.0] * 60) + ([0.5] * 60), options=options)
    plain = _strip(([90.0] * 60) + ([0.5] * 60))
    assert "\033" in painted
    assert report._ESC_RE.sub("", painted) == plain


def test_in_columns_pads_a_short_block():
    from sgpu.scope.report import in_columns
    out = in_columns([["a1", "a2", "a3"], ["b1"]], columns=2, gap=1)
    assert out == ["a1 b1", "a2", "a3"]


def test_in_columns_measures_width_without_the_escapes():
    from sgpu.scope.report import in_columns
    colored = report._SGR["red"] + "ab" + _RESET_T
    out = in_columns([[colored], ["cd"]], columns=2, gap=1)
    assert _ESC.sub("", out[0]) == "ab cd"


def test_the_per_gpu_charts_are_two_columns():
    charts, text = _charts({"1": _multinode_job()})
    chart = text[text.index("Efficiency by"):].splitlines()
    heading = [ln for ln in chart if "nodeA" in ln][0]
    assert "nodeB" in heading
    bar = [ln for ln in chart if ln.count("GPU%") == 2][0]
    assert bar.count("%") >= 3


def test_a_single_group_is_not_columnised():
    records = {"1": _gpu_job("1", {"0": 90.0})}
    _c, text = _charts(records)
    chart = text[text.index("Efficiency by"):]
    for line in chart.splitlines():
        assert line.count("GPU%") <= 1


def test_per_gpu_charts_one_group_per_node():
    charts, text = _charts({"1": _multinode_job()})
    assert "Efficiency by node" in text
    assert list(charts) == ["nodeA", "nodeB"]


def test_a_nodes_value_is_the_mean_of_its_gpus():
    charts, _text = _charts({"1": _multinode_job()})
    assert charts["nodeA"]["GPU%"] == 85
    assert charts["nodeB"]["GPU%"] == 15


def test_per_node_cpu_survives_the_averaging_unchanged():
    charts, _text = _charts({"1": _multinode_job()})
    assert charts["nodeA"]["CPU%"] == 50 and charts["nodeB"]["CPU%"] == 25


def test_one_node_charts_each_gpu_instead():
    records = {"1": _gpu_job("1", {"0": 90.0, "1": 10.0})}
    charts, text = _charts(records)
    assert "Efficiency by GPU on n1" in text
    assert list(charts) == ["GPU 0", "GPU 1"]
    assert charts["GPU 0"]["GPU%"] == 90 and charts["GPU 1"]["GPU%"] == 10


def test_nodename_filters_the_rows_and_switches_to_per_gpu():
    charts, text = _charts({"1": _multinode_job()}, nodename="nodeB")
    assert "nodeA" not in text
    assert "Efficiency by GPU on nodeB" in text
    assert list(charts) == ["GPU 0", "GPU 1"]


def test_an_unmatched_nodename_names_the_nodes_that_were_there():
    with pytest.raises(ScopeError, match="nodeA, nodeB"):
        _charts({"1": _multinode_job()}, nodename="typo")


def test_the_chart_metrics_follow_the_view():
    charts, _text = _charts({"1": _multinode_job()}, view="cpu")
    assert list(charts["nodeA"]) == ["CPU%"]


def test_power_gets_no_bar_in_the_per_gpu_chart():
    records = {"1": _gpu_job("1", {"0": 90.0})}
    options = RenderOptions(view="all", show_dcgm=True, header=True,
                            thresholds=_thresholds())
    text = _render(detail, ["1"], records, {"1": ({}, {("n1", "0"): {
        "SM_ACT%": 40.0, "POWER_W": 300.0}})}, CTX, options)
    chart = text[text.index("Efficiency by"):]
    assert "SM_ACT%" in chart and "POWER_W" not in chart


def test_no_per_gpu_charts_in_csv_or_under_no_plot():
    records = {"1": _multinode_job()}
    for kw in ({"csv": True}, {"plot_avgeff": False}):
        _charts_out, text = _charts(records, **kw)
        assert "\u2588" not in text and "Efficiency" not in text


def test_the_per_gpu_charts_are_tinted_and_alignment_holds():
    records = {"1": _gpu_job("1", {"0": 5.0, "1": 95.0})}
    _c, colored = _charts(records, color=True)
    assert report._SGR["red"] in colored and report._SGR["green"] in colored
    _c2, plain = _charts(records, color=False)
    assert _ESC.sub("", colored) == plain


def test_per_gpu_grades_its_cells_like_the_per_job_table():
    records = {"1": _gpu_job("1", {"0": 5.0, "1": 95.0})}
    text = _render_detail(records)
    assert report._SGR["red"] in text and report._SGR["green"] in text


def test_per_gpu_grades_percent_suffixed_cells():
    from sgpu.scope.report import cell_band
    options = RenderOptions(color=True, thresholds=_thresholds())
    assert cell_band(options, "CPU%", "5%") == "red"
    assert cell_band(options, "CPU%", "50%") == "green"
    assert cell_band(options, "GPU%", 95.0) == "green"
    for cell in ("-", "", "holygpu8a10302", "76.1GB/1400GB", "short"):
        assert cell_band(options, "CPU-MEM", cell) == ""


def test_per_gpu_leaves_the_identity_and_paired_columns_plain():
    records = {"1": _gpu_job("1", {"0": 5.0})}
    rows = [line for line in _render_detail(records).splitlines() if line.startswith("  n1 ")]
    assert len(rows) == 1, _render_detail(records)
    assert _ESC.sub("", rows[0]).split() == ["n1", "0", "50.0%", "8GB/16GB", "5%", "40GB/80GB",
                                             "50.0%", "00:10:00"]
    assert _tinted(rows[0]) == ["50.0%", "5%", "50.0%"]


def test_color_does_not_shift_the_per_gpu_columns():
    records = {"1": _gpu_job("1", {"0": 5.0, "1": 95.0})}
    assert _ESC.sub("", _render_detail(records)) == _render_detail(records, color=False)


def test_per_gpu_csv_is_never_tinted():
    records = {"1": _gpu_job("1", {"0": 5.0})}
    options = RenderOptions(view="all", csv=True, header=True, color=True,
                            thresholds=_thresholds())
    assert "\033" not in _render(detail, ["1"], records, {}, CTX, options)


def test_the_header_and_rules_stay_plain():
    records = {"1": _gpu_job("1", {"0": 5.0}), "2": _gpu_job("2", {"0": 95.0})}
    lines = _render_colored(records).splitlines()
    headers = [line for line in lines if line.startswith("JOBID")]
    rules = [line for line in lines if set(line.strip()) == {"-"}]
    assert headers and rules, lines
    for line in headers + rules:
        assert "\033[" not in line, line


def test_the_footers_are_tinted_too():
    records = {"1": _gpu_job("1", {"0": 2.0}), "2": _gpu_job("2", {"0": 4.0})}
    pooled = [r for r in _render_colored(records).splitlines()
              if r.startswith("Used/")][0]
    assert "\033[31m" in pooled


def test_power_is_tinted_but_runtime_and_ids_are_not(gpu_record):
    records = {"1": _gpu_job("1", {"0": 5.0}), "2": _gpu_job("2", {"0": 95.0})}
    dcgm = {"1": ({"POWER_W": 90.0}, {}), "2": ({"POWER_W": 600.0}, {})}
    text = _render_colored(records, dcgm_data=dcgm, show_dcgm=True)
    assert "\033[31m90" in text and "\033[32m600" in text
    for plain in ("00:10:00", "alice", "COMPLETED"):
        assert "\033[31m" + plain not in text and "\033[32m" + plain not in text


def test_csv_is_never_tinted():
    records = {"1": _gpu_job("1", {"0": 5.0}), "2": _gpu_job("2", {"0": 95.0})}
    assert "\033[" not in _render_colored(records, csv=True)


def test_missing_values_are_not_tinted():
    records = {"1": _gpu_job("1", None), "2": _gpu_job("2", {"0": 95.0})}
    rows = {row.split()[0]: row for row in _render_colored(records).splitlines()
            if row[:2] in ("1 ", "2 ")}
    assert _ESC.sub("", rows["1"]).split()[6:9] == ["-", "-", "-"], rows["1"]
    assert _tinted(rows["2"]) == ["50", "50", "95", "50"]
    assert _tinted(rows["1"]) == ["50", "50"]


def test_the_table_and_the_charts_grade_alike():
    from sgpu.scope import plot
    thresholds = _thresholds()

    for header in ("GPU%", "GMEM%", "CPU%", "SM_ACT%"):
        for value in (0, 10, 24, 25, 40, 49, 50, 99):
            assert (thresholds.grade(header, value) or "white") == \
                plot.grade(header, value, thresholds)


class _TwoNodeTimeseriesClient(_TimeseriesClient):
    def query(self, query, at, timeout=None):
        return [{"metric": {"uuid": "U0", "host": "node01:9400", "minor_number": "0"}},
                {"metric": {"uuid": "U1", "host": "node02:9400", "minor_number": "1"}}]

    def query_range(self, query, start, end, step, timeout=None):
        if "DCGM_FI_PROF_SM_ACTIVE" not in query:
            return []
        return [{"metric": {"UUID": "U0"}, "values": [[1000, "0.8"]]},
                {"metric": {"UUID": "U1"}, "values": [[1000, "0.4"]]}]


def _ts_nodes(nodename, gpu_record):
    options = RenderOptions(view="all", show_dcgm=True, csv=True, header=True,
                            nodename=nodename)
    text = _render_ts("dcgm", ["100"], {"100": gpu_record}, _TwoNodeTimeseriesClient(),
                      options, specs=gpu_catalog().default_specs)
    _cols, rows = plot.parse_csv(io.StringIO(text))
    return [r["NODE"] for r in rows]


def test_the_timeseries_takes_the_nodename_filter(gpu_record):
    assert _ts_nodes(None, gpu_record) == ["node01", "node02"]
    assert _ts_nodes("node01", gpu_record) == ["node01"]


def test_an_unmatched_nodename_fails_the_timeseries(gpu_record):
    with pytest.raises(ScopeError) as exc:
        _ts_nodes("node99", gpu_record)
    assert "node01" in str(exc.value) and "node02" in str(exc.value)


def test_a_failed_timeseries_filter_writes_no_header(gpu_record):
    out = io.StringIO()
    options = RenderOptions(view="all", show_dcgm=True, csv=True, header=True,
                            nodename="node99")
    from sgpu.scope import timeseries as ts
    match = ts.UnitFilter(options.nodename)
    report.dcgm_timeseries(
        ts.finished_gpu(["100"], {"100": gpu_record}, gpu_catalog().default_specs,
                        _TwoNodeTimeseriesClient(), None, match=match),
        gpu_catalog().default_specs, options, out=out)
    assert out.getvalue() == ""
    with pytest.raises(ScopeError):
        match.check()


def test_the_timeseries_header_is_unchanged_by_the_filter(gpu_record):
    def header(nodename):
        options = RenderOptions(view="all", show_dcgm=True, csv=True, header=True,
                                nodename=nodename)
        text = _render_ts("dcgm", ["100"], {"100": gpu_record},
                          _TwoNodeTimeseriesClient(), options, specs=gpu_catalog().default_specs)
        return text.splitlines()[0]

    assert header("node01") == header(None)


def _ts_stats(rows, metrics=("GPU%", "POWER_W"), level="gpu", **kw):
    out = io.StringIO()
    report.timeseries_stats(rows, list(metrics),
                            RenderOptions(view="all", header=True, **kw),
                            out=out, level=level)
    return out.getvalue()


def _sample(node, gpu, **values):
    row = {"NODE": node, "GPU": gpu}
    row.update({k: str(v) for k, v in values.items()})
    return row


def test_the_window_summary_is_min_mean_max_last():
    rows = [_sample("n1", "0", **{"GPU%": v, "POWER_W": 100}) for v in (10, 20, 60)]
    line = [ln for ln in _ts_stats(rows).splitlines() if "GPU%" in ln][0].split()
    assert line[2:] == ["3", "10.0", "30.0", "60.0", "60.0"]


def test_the_summary_matches_the_series_it_summarizes():
    values = [1.0, 2.5, 99.0, 4.0]
    rows = [_sample("n1", "0", **{"GPU%": v}) for v in values]
    line = [ln for ln in _ts_stats(rows, metrics=["GPU%"]).splitlines() if "GPU%" in ln][0]
    assert "%.1f" % (sum(values) / len(values)) in line


def test_each_gpu_is_summarized_separately_in_gpu_order():
    rows = ([_sample("n1", "2", **{"GPU%": 10})] + [_sample("n1", "0", **{"GPU%": 90})])
    labels = [ln.split()[0] for ln in _ts_stats(rows, metrics=["GPU%"]).splitlines()[1:]]
    assert labels == ["n1:0", "n1:2"]


def test_blank_samples_do_not_count_toward_the_mean():
    rows = [_sample("n1", "0", **{"GPU%": 10}), _sample("n1", "0", **{"GPU%": ""}),
            _sample("n1", "0", **{"GPU%": 30})]
    line = [ln for ln in _ts_stats(rows, metrics=["GPU%"]).splitlines() if "GPU%" in ln][0]
    assert line.split()[2:5] == ["2", "10.0", "20.0"]


def test_a_metric_with_no_samples_at_all_is_omitted():
    rows = [_sample("n1", "0", **{"GPU%": 10, "POWER_W": ""})]
    assert "POWER_W" not in _ts_stats(rows)


def test_the_summary_has_a_csv_form():
    rows = [_sample("n1", "0", **{"GPU%": 10}), _sample("n1", "0", **{"GPU%": 30})]
    text = _ts_stats(rows, metrics=["GPU%"], csv=True)
    columns, parsed = [ln.split(",") for ln in text.strip().splitlines()]
    assert columns == ["NODE:GPU"] + list(report.TS_STAT_TAIL)
    assert parsed == ["n1:0", "GPU%", "2", "10.0", "20.0", "30.0", "30.0"]


def test_the_mean_is_tinted_by_its_band():
    rows = [_sample("n1", "0", **{"GPU%": 2})]
    text = _ts_stats(rows, metrics=["GPU%"], color=True, thresholds=_thresholds())
    assert "\033[31m" in text


def _two_node_rows():
    return [_sample(node, gpu, **{"GPU%": value, "JOBID": "100"})
            for node, gpu, value in (("n1", "0", 10), ("n1", "0", 20),
                                     ("n1", "1", 30), ("n1", "1", 40),
                                     ("n2", "0", 50), ("n2", "0", 60),
                                     ("n2", "1", 70), ("n2", "1", 80))]


def test_per_node_pools_a_jobs_gpus_on_one_host():
    text = _ts_stats(_two_node_rows(), metrics=["GPU%"], level="node")
    rows = {ln.split()[0]: ln.split() for ln in text.splitlines()[1:]}
    assert rows["n1"][1:] == ["2", "GPU%", "4", "10.0", "25.0", "40.0", "40.0"]
    assert rows["n2"][1:] == ["2", "GPU%", "4", "50.0", "65.0", "80.0", "80.0"]


def test_per_job_pools_every_node_and_gpu():
    text = _ts_stats(_two_node_rows(), metrics=["GPU%"], level="job")
    row = text.splitlines()[1].split()
    assert row == ["100", "2", "4", "GPU%", "8", "10.0", "45.0", "80.0", "80.0"]


def test_each_level_says_what_it_pooled():
    rows = _two_node_rows()
    assert _ts_stats(rows, metrics=["GPU%"]).splitlines()[0].split()[0] == "NODE:GPU"
    assert _ts_stats(rows, metrics=["GPU%"], level="node").splitlines()[0].split()[:2] \
        == ["NODE", "GPUS"]
    assert _ts_stats(rows, metrics=["GPU%"], level="job").splitlines()[0].split()[:3] \
        == ["JOBID", "NODES", "GPUS"]


def test_pooling_weights_by_samples_not_by_gpu():
    rows = ([_sample("n1", "0", **{"GPU%": 0, "JOBID": "100"})] * 9
            + [_sample("n1", "1", **{"GPU%": 100, "JOBID": "100"})])
    row = _ts_stats(rows, metrics=["GPU%"], level="node").splitlines()[1].split()
    assert row[3] == "10"
    assert row[5] == "10.0"


def test_the_jobid_leads_only_when_several_jobs_are_present():
    one = _ts_stats(_two_node_rows(), metrics=["GPU%"], level="node")
    assert one.splitlines()[0].split()[0] == "NODE"
    two = _ts_stats(_two_node_rows()
                    + [_sample("n3", "0", **{"GPU%": 5, "JOBID": "101"})],
                    metrics=["GPU%"], level="node")
    assert two.splitlines()[0].split()[:2] == ["JOBID", "NODE"]


@pytest.mark.parametrize("best,category", [
    (0.0, "wasteful"), (1.9, "wasteful"),
    (2.0, "inefficient"), (10.0, "inefficient"),
    (10.1, "needs improvement"), (20.0, "needs improvement"),
    (20.1, "average"), (40.0, "average"),
    (40.1, "good"), (100.0, "good"),
])
def test_the_category_edges(best, category):
    assert _thresholds().tier("GPU%", best) == category


def test_the_best_metric_is_the_best_band_not_the_biggest_number():
    from sgpu.scope.config import Thresholds
    t = Thresholds(by_metric={"CPU%": {"wasteful": 5.0}})
    assert job_eff.classify({"GPU%": 4.0, "CPU%": 4.5}, t) == "inefficient"
    assert job_eff.classify({"CPU%": 4.5}, t) == "wasteful"


def test_an_empty_ballot_yields_no_verdict_rather_than_wasteful():
    assert job_eff.classify({}, _thresholds()) is None
def test_a_cpu_only_job_in_a_combined_sweep_is_still_judged_on_cpu():
    assert job_eff.classify({"CPU%": 0.5}, _thresholds()) == "wasteful"
    assert job_eff.classify({"CPU%": 55.0}, _thresholds()) == "good"


def test_the_category_is_the_best_metric_not_the_worst():
    t = _thresholds()
    assert job_eff.classify({"GPU%": 0.0, "SM_ACT%": 0.0, "DRAM%": 45.0}, t) == "good"
    assert job_eff.classify({"GPU%": 0.0, "SM_ACT%": 0.0, "DRAM%": 0.0}, t) == "wasteful"


def _with_floor(thresholds, watts):
    from sgpu.scope.config import power_floors
    return dataclasses.replace(thresholds, floors=power_floors(watts))


def test_no_floor_reading_means_no_cap():
    t = _thresholds()
    assert job_eff.classify({"GPU%": 45.0}, t) == "good"
    assert job_eff.classify({"GPU%": 45.0}, t, {"POWER_W": None}) == "good"
    assert job_eff.classify({"GPU%": 45.0}, dataclasses.replace(t, floors={}),
                            {"POWER_W": 50.0}) == "good"


@pytest.mark.parametrize("verdict,best", [
    ("good", 45.0), ("average", 25.0), ("needs improvement", 15.0),
])
def test_a_floor_caps_a_healthy_verdict_at_inefficient(verdict, best):
    t = _thresholds()
    assert job_eff.classify({"GPU%": best}, t) == verdict
    assert job_eff.classify({"GPU%": best}, _with_floor(t, 100.0),
                            {"POWER_W": 67.0}) == "inefficient"


def test_a_floor_never_upgrades_an_already_worse_verdict():
    assert job_eff.classify({"GPU%": 1.0}, _with_floor(_thresholds(), 100.0),
                            {"POWER_W": 67.0}) == "wasteful"


def test_a_reading_at_or_above_the_floor_does_not_cap():
    t = _with_floor(_thresholds(), 100.0)
    assert job_eff.classify({"GPU%": 45.0}, t, {"POWER_W": 100.0}) == "good"
    assert job_eff.classify({"GPU%": 45.0}, t, {"POWER_W": 219.5}) == "good"


def test_any_one_low_floor_is_enough_to_cap():
    from sgpu.scope.config import Thresholds
    t = dataclasses.replace(_thresholds(),
                            floors={"POWER_W": {"": 100.0}, "SMCLK_MHz": {"": 500.0}})
    assert isinstance(t, Thresholds)
    assert job_eff.classify({"GPU%": 45.0}, t,
                            {"POWER_W": 300.0, "SMCLK_MHz": 200.0}) == "inefficient"
    assert job_eff.classify({"GPU%": 45.0}, t,
                            {"POWER_W": 300.0, "SMCLK_MHz": 900.0}) == "good"


def test_cpu_votes_but_is_capped_at_inefficient_on_a_gpu_job():
    t = _thresholds()
    assert job_eff.classify({"GPU%": 0.5, "CPU%": 1.0}, t) == "wasteful"
    assert job_eff.classify({"GPU%": 0.5, "CPU%": 36.0}, t) == "inefficient"
    assert job_eff.classify({"GPU%": 0.5, "CPU%": 95.0}, t) == "inefficient"


def test_cpu_cannot_drag_a_healthy_gpu_job_down_either():
    t = _thresholds()
    for cpu in (0.0, 1.0, 50.0, 95.0):
        assert job_eff.classify({"GPU%": 45.0, "CPU%": cpu}, t) == "good"
        assert job_eff.classify({"GPU%": 25.0, "CPU%": cpu}, t) == "average"


def test_a_cpu_only_ballot_votes_freely():
    t = _thresholds()
    assert job_eff.classify({"CPU%": 50.0}, t) == "good"
    assert job_eff.classify({"CPU%": 1.0}, t) == "wasteful"


def test_the_ceiling_binds_on_the_columns_not_the_readings():
    t = _thresholds()
    assert job_eff.classify({"CPU%": 50.0}, t, columns=["CPU%"]) == "good"
    assert job_eff.classify({"CPU%": 50.0}, t,
                            columns=["GPU%", "CPU%"]) == "inefficient"


def test_a_floor_still_applies_with_cpu_in_the_ballot():
    assert job_eff.classify({"GPU%": 45.0, "CPU%": 95.0},
                            _with_floor(_thresholds(), 100.0),
                            {"POWER_W": 50.0}) == "inefficient"


def test_gmem_takes_no_part_in_the_verdict():
    assert "GMEM%" not in report.classify_metrics(
        ["JOBID", "GPU%", "GMEM%", "SM_ACT%", "POWER_W", "GMEM_GB"])
    assert report.classify_metrics(["GPU%", "GMEM%", "SM_ACT%"]) == ["GPU%", "SM_ACT%"]


def test_host_mem_takes_no_part_in_the_verdict_either():
    assert "MEM%" not in report.classify_metrics(["JOBID", "CPU%", "MEM%"])
    assert report.classify_metrics(["CPU%", "MEM%"]) == ["CPU%"]


def _ts_eff_rows(jobs):
    rows = []
    for jobid, spec in jobs.items():
        for _ in range(2):
            row = {"JOBID": jobid, "USER": spec.get("USER", "u"), "NODE": "n1", "GPU": "0"}
            row.update({k: str(v) for k, v in spec.items() if k != "USER"})
            rows.append(row)
    return rows


def _ts_eff(jobs, columns=("GPU%", "SM_ACT%", "GMEM%", "POWER_W"), **kw):
    out = io.StringIO()
    show_all = kw.pop("show_all", False)
    runtimes = kw.pop("runtimes", None)
    report.timeseries_eff(
        _ts_eff_rows(jobs), list(columns),
        RenderOptions(view="all", header=True, thresholds=_thresholds(), **kw),
        out=out, level="job", show_all=show_all, runtimes=runtimes)
    return out.getvalue()


def test_the_report_names_the_metrics_it_judged_on():
    text = _ts_eff({"1": {"GPU%": 50, "SM_ACT%": 40, "GMEM%": 90, "POWER_W": 300}})
    assert "by best of GPU%, SM_ACT%" in text and "GMEM%" not in text.splitlines()[0]


def test_good_collapses_unless_asked_for():
    jobs = {"1": {"GPU%": 90, "SM_ACT%": 80, "GMEM%": 50, "POWER_W": 400}}
    assert "--eff all" in _ts_eff(jobs)
    assert "1 " in _ts_eff(jobs, show_all=True).split("good")[1]


def test_the_categories_are_listed_worst_first():
    jobs = {"1": {"GPU%": 90, "SM_ACT%": 90, "GMEM%": 1, "POWER_W": 400},
            "2": {"GPU%": 0.5, "SM_ACT%": 0.1, "GMEM%": 1, "POWER_W": 70},
            "3": {"GPU%": 15, "SM_ACT%": 12, "GMEM%": 1, "POWER_W": 300}}
    text = _ts_eff(jobs)
    order = [ln.strip().split(" (")[0] for ln in text.splitlines()
             if ln.startswith("  ") and not ln.startswith("    ") and ln.endswith("jobs")]
    assert order == ["wasteful", "needs improvement", "good"]


def test_every_tier_heading_enumerates_its_own_metrics_and_range():
    jobs = {"1": {"GPU%": 90, "SM_ACT%": 80, "GMEM%": 1, "POWER_W": 400},
            "2": {"GPU%": 0.5, "SM_ACT%": 0.1, "GMEM%": 1, "POWER_W": 70},
            "3": {"GPU%": 15, "SM_ACT%": 12, "GMEM%": 1, "POWER_W": 300}}
    text = _ts_eff(jobs, show_all=True)
    assert "wasteful (GPU% <2%, SM_ACT% <2%)" in text
    assert "needs improvement (best of GPU%, SM_ACT%: 10-20%)" in text
    assert "good (best of GPU%, SM_ACT%: >40%)" in text


def test_cpu_in_a_combined_series_lifts_a_gpu_idle_unit_off_wasteful():
    jobs = {"1": {"GPU%": 90, "CPU%": 80},
            "2": {"GPU%": 0.5, "CPU%": 1.0},
            "3": {"GPU%": 0.5, "CPU%": 90.0},
            "4": {"GPU%": 15, "CPU%": 1.0}}
    text = _ts_eff(jobs, columns=("GPU%", "CPU%"))
    order = [ln.strip().split(" (")[0] for ln in text.splitlines()
             if ln.startswith("  ") and not ln.startswith("    ") and ln.endswith("jobs")]
    assert order == ["wasteful", "inefficient", "needs improvement", "good"]
    header = text.splitlines()[0]
    assert "by best of GPU%, CPU%" in header
    assert "CPU% can vote no higher than inefficient" in header
def test_a_combined_series_ranks_by_gpu_percent_not_cpu():
    jobs = {"9": {"GPU%": 1.5, "CPU%": 90.0}, "1": {"GPU%": 0.2, "CPU%": 90.0}}
    text = _ts_eff(jobs, columns=("GPU%", "CPU%"), show_all=True)
    rows = [ln for ln in text.splitlines() if ln.strip().startswith(("9", "1"))]
    assert [r.split()[0] for r in rows] == ["1", "9"]


def test_a_combined_series_shows_cpu_percent_but_it_does_not_vote():
    jobs = {"1": {"GPU%": 50, "CPU%": 3}}
    text = _ts_eff(jobs, columns=("GPU%", "CPU%"), show_all=True)
    assert "good" in text and "CPU%" in text
    assert "by best of GPU%" in text


def test_a_cpu_only_series_still_uses_the_plain_categories():
    jobs = {"1": {"CPU%": 0.5}}
    text = _ts_eff(jobs, columns=("CPU%",))
    assert "wasteful-cpu-gpu" not in text and "wasteful-gpu" not in text
    order = [ln.strip().split(" (")[0] for ln in text.splitlines()
             if ln.startswith("  ") and not ln.startswith("    ") and ln.endswith("jobs")]
    assert order == ["wasteful"]


def test_the_csv_is_jobid_user_metrics_label():
    jobs = {"1": {"GPU%": 0.4, "SM_ACT%": 0.0, "GMEM%": 90, "POWER_W": 73,
                  "USER": "alice"}}
    text = _ts_eff(jobs, csv=True)
    header, row = [ln.split(",") for ln in text.strip().splitlines()]
    assert header == ["JOBID", "USER", "GPU%", "SM_ACT%", "GMEM%", "POWER_W", "LABEL"]
    assert row == ["1", "alice", "0.4", "0.0", "90.0", "73.0", "wasteful"]


def test_the_csv_reports_metrics_the_verdict_did_not_use():
    jobs = {"1": {"GPU%": 50, "SM_ACT%": 40, "GMEM%": 88, "POWER_W": 300}}
    header = _ts_eff(jobs, csv=True).splitlines()[0].split(",")
    assert "GMEM%" in header and "POWER_W" in header
    assert "GMEM%" not in report.classify_metrics(list(header))


def test_a_series_with_no_percentages_cannot_be_classified():
    with pytest.raises(ScopeError, match="no %-metrics"):
        _ts_eff({"1": {"POWER_W": 300}}, columns=("POWER_W",))


_FLOORS = {"NVIDIA RTX PRO 6000 Blackwell Server Edition": 330,
           "NVIDIA H100 80GB HBM3": 130,
           "Tesla V100-PCIE-32GB": 45}


def _per_model_thresholds():
    from sgpu.scope.config import Thresholds, power_floors
    return Thresholds(floors=power_floors(100, _FLOORS))


def _per_model_options(**kw):
    return RenderOptions(view="all", color=True, thresholds=_per_model_thresholds(), **kw)


RTX = "NVIDIA RTX PRO 6000 Blackwell Server Edition"


@pytest.mark.parametrize("model,watts,band", [
    (RTX, 165, "red"),
    (RTX, 450, "green"),
    (RTX, 700, "green"),
    ("NVIDIA H100 80GB HBM3", 118, "red"),
    ("NVIDIA H100 80GB HBM3", 300, "green"),
    ("Tesla V100-PCIE-32GB", 30, "red"),
    ("Tesla V100-PCIE-32GB", 60, "green"),
])
def test_power_is_graded_against_its_own_card(model, watts, band):
    assert report.cell_band(_per_model_options(), "POWER_W", watts, model) == band


def test_eff_caps_using_the_per_model_floor():
    rows = [
        {"JOBID": "1", "USER": "alice", "NODE": "n1", "GPU": "0", "MODEL": RTX,
         "GPU%": "45", "POWER_W": "165"},
        {"JOBID": "2", "USER": "bob", "NODE": "n2", "GPU": "0",
         "MODEL": "Tesla V100-PCIE-32GB", "GPU%": "45", "POWER_W": "165"},
    ]
    out = io.StringIO()
    report.timeseries_eff(
        rows, ["JOBID", "USER", "NODE", "GPU", "MODEL", "GPU%", "POWER_W"],
        _per_model_options(csv=True), out=out, level="job", show_all=True)
    verdicts = {row.split(",")[0]: row.split(",")[-1]
                for row in out.getvalue().strip().splitlines()[1:]}
    assert verdicts["1"] == "inefficient"
    assert verdicts["2"] == "good"


def test_only_a_sustained_low_mean_caps_not_a_momentary_dip():
    brief_dip = [{"JOBID": "1", "USER": "u", "NODE": "n1", "GPU": "0",
                 "GPU%": "33", "POWER_W": p} for p in ("67", "220", "220", "220", "220")]
    sustained_idle = [{"JOBID": "2", "USER": "u", "NODE": "n1", "GPU": "0",
                       "GPU%": "33", "POWER_W": p} for p in ("67", "70", "68", "72", "69")]
    out = io.StringIO()
    report.timeseries_eff(
        brief_dip + sustained_idle, ["JOBID", "USER", "NODE", "GPU", "GPU%", "POWER_W"],
        RenderOptions(view="all", csv=True, thresholds=_thresholds()),
        out=out, level="job", show_all=True)
    verdicts = {row.split(",")[0]: row.split(",")[-1]
                for row in out.getvalue().strip().splitlines()[1:]}
    assert verdicts["1"] == "average"
    assert verdicts["2"] == "inefficient"


def test_the_same_reading_bands_differently_per_card():
    options = _per_model_options()
    assert report.cell_band(options, "POWER_W", 165, RTX) == "red"
    assert report.cell_band(options, "POWER_W", 165, "Tesla V100-PCIE-32GB") == "green"


def test_an_unknown_model_uses_the_global_floor():
    options = _per_model_options()
    assert report.cell_band(options, "POWER_W", 118, "") == "green"
    assert report.cell_band(options, "POWER_W", 118, "NVIDIA H100 80GB HBM3") == "red"


def test_only_power_is_judged_per_model():
    options = _per_model_options()
    for model in ("Tesla V100-PCIE-32GB", "NVIDIA H100 80GB HBM3", ""):
        assert report.cell_band(options, "GPU%", 50, model) == "green"
        assert report.cell_band(options, "GPU%", 5, model) == "red"


def test_a_jobs_model_is_its_cards_when_they_agree():
    same = {("n1", "0"): {report.MODEL_KEY: "NVIDIA A40"},
            ("n1", "1"): {report.MODEL_KEY: "NVIDIA A40"}}
    assert report.job_model(same) == "NVIDIA A40"


def test_a_job_spanning_models_falls_back_to_the_global_floor():
    mixed = {("n1", "0"): {report.MODEL_KEY: "NVIDIA A40"},
             ("n2", "0"): {report.MODEL_KEY: "Tesla V100-PCIE-32GB"}}
    assert report.job_model(mixed) == ""
    assert report.job_model({("n1", "0"): {}}) == ""


def test_the_power_tally_judges_each_job_on_its_own_hardware():
    tally = report.EfficiencyTally("POWER_W", _per_model_thresholds(),
                                   "GPU-hours", "h", 3600.0, absolute=True,
                                   value_unit="W")
    tally.add("1", "alice", 165.0, 3600.0, model=RTX)
    tally.add("2", "bob", 165.0, 3600.0, model="Tesla V100-PCIE-32GB")
    assert tally.bands["red"][0] == 1 and tally.bands["green"][0] == 1
    assert tally.waste_of(165.0, 3600.0, "Tesla V100-PCIE-32GB") == 0.0
    assert tally.waste_of(165.0, 3600.0, RTX) == 3600.0


def test_every_power_grading_path_uses_the_same_floor():
    t = _per_model_thresholds()
    options = RenderOptions(view="all", color=True, thresholds=t)
    tally = report.EfficiencyTally("POWER_W", t, "GPU-hours", "h", 3600.0,
                                   absolute=True, value_unit="W")
    for model, expected in ((RTX, "red"), ("Tesla V100-PCIE-32GB", "green"), ("", "green")):
        assert report.cell_band(options, "POWER_W", 165, model) == expected, model
        assert tally.band_of(165.0, model) == expected, model
        wasted = tally.waste_of(165.0, 1.0, model)
        assert (wasted == 1.0) is (expected == "red"), model
        assert tally.cutoff(model) == t.floor_for(model), model


def test_for_model_returns_itself_when_nothing_is_configured():
    t = _per_model_thresholds()
    assert t.for_model("") is t and t.for_model("NVIDIA A40") is t
    assert t.for_model(RTX) is not t and t.for_model(RTX).power_w == 330


def test_the_ts_eff_rows_are_aligned_columns_under_a_header():
    jobs = {"1": {"GPU%": 0.4, "SM_ACT%": 0.0, "GMEM%": 9, "POWER_W": 73, "USER": "al"},
            "2": {"GPU%": 0.1, "SM_ACT%": 0.0, "GMEM%": 9, "POWER_W": 70,
                  "USER": "a-very-long-username"}}
    lines = [ln for ln in _ts_eff(jobs).splitlines() if ln.startswith("    ")]
    header, *body = lines
    assert header.split() == ["JOBID", "NODES", "GPUS", "USER", "GPU%", "SM_ACT%",
                              "POWER_W"]
    assert "GPU% 0.4" not in "".join(body)
    assert len({len(ln.rstrip()) for ln in body}) <= 2
    assert all(len(ln.split()) == 7 for ln in body)


def test_eff_names_the_unit_it_judged():
    rows = [{"JOBID": "1", "USER": "u", "NODE": n, "GPU": "0", "GPU%": "50"}
            for n in ("nodeA", "nodeB") for _ in range(2)]
    out = io.StringIO()
    report.timeseries_eff(rows, ["GPU%"],
                               RenderOptions(view="all", header=True,
                                             thresholds=_thresholds()),
                               out=out, level="node", show_all=True)
    text = out.getvalue()
    assert "NODE" in text and "nodeA" in text and "nodeB" in text


def _eff_rows(jobid, value="0.5", n=90):
    return [{"JOBID": jobid, "USER": "alice", "NODE": "n1", "GPU": "0",
             "MODEL": "NVIDIA H200", "GPU%": value} for _ in range(n)]


def _eff_verdicts(rows, window=None, runtimes=None):
    out = io.StringIO()
    report.timeseries_eff(
        rows, ["JOBID", "USER", "NODE", "GPU", "MODEL", "GPU%"],
        RenderOptions(view="all", csv=True, window=window, thresholds=_thresholds()),
        out=out, level="job", show_all=True, runtimes=runtimes)
    return {row.split(",")[0]: row.split(",")[-1]
            for row in out.getvalue().strip().splitlines()[1:]}


def test_eff_does_not_grade_a_job_younger_than_the_window():
    got = _eff_verdicts(_eff_rows("1") + _eff_rows("2"), window=10800,
                        runtimes={"1": job_eff.JobRuntime(5400, True),
                                  "2": job_eff.JobRuntime(5400, False)})
    assert got["1"] == "no-data"
    assert got["2"] == "wasteful"


def test_eff_grades_as_before_when_no_runtimes_are_named():
    got = _eff_verdicts(_eff_rows("1"), window=10800)
    assert got["1"] == "wasteful"


def _eff_text(rows, columns=None, window=None, runtimes=None):
    out = io.StringIO()
    report.timeseries_eff(
        rows, columns or ["JOBID", "USER", "NODE", "GPU", "MODEL", "GPU%"],
        RenderOptions(view="all", header=True, window=window, thresholds=_thresholds()),
        out=out, level="job", show_all=True, runtimes=runtimes)
    return out.getvalue()


def test_eff_lists_ungraded_units_rather_than_raising():
    rows = (_eff_rows("1", "50", n=5) + _eff_rows("2", "", n=5))
    got = _eff_text(rows)
    assert "no-data" in got and "not measured" in got
    assert "\n    2 " in got


def test_eff_says_how_many_were_withheld_for_age():
    got = _eff_text(_eff_rows("1") + _eff_rows("2", ""), window=10800,
                    runtimes={"1": job_eff.JobRuntime(5400, True)})
    assert "younger than the window" in got
    assert "no-data" in got


def test_eff_says_which_kind_of_no_data_it_found():
    found = report.classify_units(
        _eff_rows("1") + _eff_rows("2"),
        ["JOBID", "USER", "NODE", "GPU", "MODEL", "GPU%"],
        RenderOptions(view="all", window=10800, thresholds=_thresholds()),
        level="job", runtimes={"1": job_eff.JobRuntime(5400, True)})
    by_job = {v.key[0]: v for v in found.verdicts}
    assert by_job["1"].withheld == job_eff.YOUNG
    assert by_job["2"].withheld == ""


def test_the_identity_columns_and_their_values_stay_in_step():
    found = {"nodes": {"n1", "n2"}, "gpus": {("n1", "0"), ("n2", "0")}, "user": "u"}
    for level, key in (("job", ("1",)), ("node", ("1", "n1")), ("gpu", ("1", "n1", "0"))):
        for multi in (False, True):
            assert len(report.unit_headers(level, multi)) == \
                len(report.unit_values(level, multi, key, found)), (level, multi)


def test_a_configured_palette_changes_the_tint():
    from sgpu.scope.config import Palette
    try:
        report.set_palette(Palette(colors={"inefficient": "magenta"}))
        assert report.tint("x", "red") == "\033[35mx\033[0m"
        assert report.tint("x", "inefficient") == "\033[35mx\033[0m"
    finally:
        report.set_palette(Palette())


def test_the_band_keys_and_the_csv_schema_do_not_follow_the_palette():
    from sgpu.scope.config import Palette
    records = {"1": _gpu_job("1", {"0": 5.0}), "2": _gpu_job("2", {"0": 90.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", csv=True, header=True,
                          thresholds=_thresholds()), out)
    try:
        report.set_palette(Palette(colors={"wasteful": "cyan", "inefficient": "cyan",
                                          "average": "magenta", "good": "magenta"}))
        renderer.add(build_rows(list(records), records, {}))
        renderer.finish()
    finally:
        report.set_palette(Palette())
    text = out.getvalue()
    assert "red=" in text and "yellow=" in text and "green=" in text
    assert "cyan=" not in text and "magenta=" not in text
    assert report.SummaryRenderer.STAT_HEADERS[2:6] == ("JOBS", "GOOD", "OK", "BAD")


def test_an_unknown_role_leaves_the_text_alone():
    assert report.tint("x", "nonsense") == "x"
    assert report.tint("x", "") == "x"


def test_the_long_running_highlight_is_its_own_role():
    from sgpu.scope.config import Palette
    records = {"long": _owned("long", "u1", 4 * 3600, 0.0),
               "brief": _owned("brief", "u1", 60, 0.0)}
    try:
        report.set_palette(Palette(colors={"long_running": "magenta"}))
        block = "".join(_worst_block(records, color=True, thresholds=_thresholds()))
    finally:
        report.set_palette(Palette())
    assert "\033[35mlong" in block
    assert "\033[35mbrief:" not in block


def test_long_running_decides_which_entries_are_highlighted():
    records = {"long": _owned("long", "u1", 3600, 0.0),
               "other": _owned("other", "u2", 3600, 1.0)}
    plain = "".join(_worst_block(records, color=True, thresholds=_thresholds(),
                                 long_running=2 * 3600))
    lit = "".join(_worst_block(records, color=True, thresholds=_thresholds(),
                              long_running=600))
    assert report._SGR["long_running"] + "long" not in plain
    assert report._SGR["long_running"] + "long" in lit


def test_the_summary_profiling_block_follows_the_configured_metrics():
    from sgpu.scope.dcgm import specs_named
    records = {"1": _gpu_job("1", {"0": 50.0})}
    dcgm = {"1": ({"SM_ACT%": 40.0, "TENSOR%": 5.0, "DRAM%": 9.0, "POWER_W": 200.0}, {})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", show_dcgm=True, header=True), out,
        specs=specs_named(["gpu", "sm_act", "power", "mem", "memtot"]))
    renderer.add(build_rows(list(records), records, dcgm))
    renderer.finish()
    header = next(ln for ln in out.getvalue().splitlines() if ln.startswith("JOBID"))
    assert "SM_ACT%" in header and "POWER_W" in header
    assert "TENSOR%" not in header and "DRAM%" not in header
    assert "GPU%" in header and "GMEM%" in header


def test_the_detail_view_keeps_its_fixed_columns_whatever_metrics_say():
    records = {"1": _gpu_job("1", {"0": 50.0})}
    out = io.StringIO()
    renderer = report.DetailRenderer(
        CTX, RenderOptions(view="all", show_dcgm=True, header=True))
    renderer.out = out
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    text = out.getvalue()
    for header in ("SM_ACT%", "TENSOR%", "DRAM%", "POWER_W"):
        assert header in text, header


_PROFILING_VALUES = {"GPU%": 11.0, "SM_ACT%": 22.0, "TENSOR%": 33.0, "DRAM%": 44.0,
                     "POWER_W": 555.0, "GMEM_GB": 66.0, "GMEM_TOTAL_GB": 77.0}


@pytest.fixture
def preference():
    from sgpu.scope import dcgm, source
    return lambda name: dcgm.set_preference(source.parse_preference(name))


def _detail_cells(name, preference, csv=False, color=False):
    preference(name)
    records = {"1": _gpu_job("1", {"0": 50.0})}
    options = RenderOptions(view="all", show_dcgm=True, header=True, csv=csv,
                            color=color, thresholds=_thresholds())
    out = io.StringIO()
    renderer = report.DetailRenderer(CTX, options, out)
    renderer.add(build_rows(["1"], records, {"1": ({}, {("n1", "0"): dict(_PROFILING_VALUES)})}))
    renderer.finish()
    return renderer.columns, out.getvalue()


@pytest.mark.parametrize("name", ["jobstats", "dcgm", "nvml"])
def test_every_detail_cell_lands_under_its_own_header(name, preference):
    columns, text = _detail_cells(name, preference)
    cells = _by_header(text)
    block = [c for c in columns if c.group == "dcgm"]
    assert block, "%s: no profiling columns at all" % name
    for col in block:
        expected = report.format_by_header(col.header, _PROFILING_VALUES[col.header])
        assert cells[col.header] == expected, (
            "%s: %s column shows %r, want %r" % (name, col.header, cells[col.header],
                                                 expected))


@pytest.mark.parametrize("name", ["jobstats", "dcgm", "nvml"])
def test_the_profiling_block_is_the_same_four_under_every_preference(name, preference):
    columns, _text = _detail_cells(name, preference)
    assert [c.header for c in columns if c.group == "dcgm"] == [
        "SM_ACT%", "TENSOR%", "DRAM%", "POWER_W"]


def _by_header(text):
    lines = text.splitlines()
    header = next(ln for ln in lines if "SM_ACT%" in ln or "GMEM%" in ln)
    row = next(ln for ln in lines if ln.strip().startswith("n1"))
    return dict(zip(header.split(), row.split()))


def _cell(columns, text, header):
    return _by_header(text)[header]


def test_the_prefix_keeps_the_stored_value_while_the_summary_wins_it(preference):
    columns, text = _detail_cells("jobstats", preference)
    assert _cell(columns, text, "GPU%") == "50%"


@pytest.mark.parametrize("name", ["dcgm", "nvml"])
def test_naming_an_exporter_moves_the_fixed_gpu_cell_to_it(name, preference):
    columns, text = _detail_cells(name, preference)
    assert _cell(columns, text, "GPU%") == "11%"


def test_the_memory_pair_and_its_ratio_move_together(preference):
    columns, text = _detail_cells("nvml", preference)
    assert _cell(columns, text, "GPU-MEM") == "66GB/77GB"
    assert _cell(columns, text, "GMEM%") == "85.7%"


def test_the_memory_pair_stays_with_the_summary_under_dcgm(preference):
    columns, text = _detail_cells("dcgm", preference)
    assert _cell(columns, text, "GPU-MEM") == "40GB/80GB"
    assert _cell(columns, text, "GMEM%") == "50.0%"


def test_an_empty_query_leaves_the_stored_cell_rather_than_blanking_it(preference):
    preference("dcgm")
    records = {"1": _gpu_job("1", {"0": 50.0})}
    out = io.StringIO()
    renderer = report.DetailRenderer(
        CTX, RenderOptions(view="all", show_dcgm=True, header=True), out)
    renderer.add(build_rows(["1"], records, {"1": ({}, {("n1", "0"): {"SM_ACT%": 22.0}})}))
    renderer.finish()
    assert _cell(renderer.columns, out.getvalue(), "GPU%") == "50%"


def test_the_overwritten_cell_keeps_the_summary_spelling(preference):
    for name in ("jobstats", "dcgm", "nvml"):
        columns, text = _detail_cells(name, preference)
        assert _cell(columns, text, "GPU%").endswith("%")
        assert re.fullmatch(r"[\d.]+GB/[\d.]+GB", _cell(columns, text, "GPU-MEM"))
        assert _cell(columns, text, "GMEM%").endswith("%")


@pytest.mark.parametrize("name", ["dcgm", "nvml"])
def test_an_exporter_value_does_not_overflow_its_column(name, preference):
    def lines(pref):
        columns, text = _detail_cells(pref, preference)
        row = next(ln for ln in text.splitlines() if ln.strip().startswith("n1"))
        header = next(ln for ln in text.splitlines() if "SM_ACT%" in ln)
        return len(row), len(header)

    assert lines(name) == lines("jobstats"), (
        "%s: row/header width changed, so a cell overflowed its column" % name)


def test_a_long_float_duty_cycle_is_rounded_to_the_column(preference):
    preference("dcgm")
    records = {"1": _gpu_job("1", {"0": 50.0})}
    out = io.StringIO()
    renderer = report.DetailRenderer(
        CTX, RenderOptions(view="all", show_dcgm=True, header=True), out)
    renderer.add(build_rows(["1"], records,
                 {"1": ({}, {("n1", "0"): {"GPU%": 57.888888888}})}))
    renderer.finish()
    assert _cell(renderer.columns, out.getvalue(), "GPU%") == "58%"


@pytest.mark.parametrize("name", ["jobstats", "dcgm", "nvml"])
def test_the_last_profiling_column_is_not_dropped(name, preference):
    _columns, text = _detail_cells(name, preference)
    assert "POWER_W" in text
    assert "555" in text, "%s: POWER_W's value never rendered" % name


@pytest.mark.parametrize("name", ["jobstats", "dcgm", "nvml"])
def test_no_column_is_offered_twice_or_addressed_past_the_row(name, preference):
    columns, _text = _detail_cells(name, preference)
    headers = [c.header for c in columns]
    assert len(headers) == len(set(headers)), headers
    row = report.detail_row_cells(models.UnitRow("n1", "0"),
                                   {("n1", "0"): dict(_PROFILING_VALUES)})
    assert max(c.index for c in columns) < len(row)


@pytest.mark.parametrize("name", ["jobstats", "dcgm", "nvml"])
def test_the_detail_csv_carries_each_value_under_its_own_name(name, preference):
    import csv as csv_module

    _columns, text = _detail_cells(name, preference, csv=True)
    rows = [r for r in csv_module.reader(io.StringIO(text)) if len(r) > 2]
    header = next(r for r in rows if r[0] == "JOBID")
    body = [r for r in rows if r is not header]
    assert body, "%s: no data rows" % name
    compared = 0
    for row in body:
        assert len(row) == len(header), "%s: %r vs header %r" % (name, row, header)
        cells = dict(zip(header, row))
        for column, value in _PROFILING_VALUES.items():
            if column in cells and column not in report.FIXED_POSITION_HEADERS:
                assert cells[column] == report.format_by_header(column, value), (
                    "%s: CSV %s = %r" % (name, column, cells[column]))
                compared += 1
    assert compared, "%s: no profiling column of %s in %s" % (name, sorted(_PROFILING_VALUES),
                                                             header)


def test_a_dram_reading_is_never_graded_against_the_power_floor(preference):
    from sgpu.scope.report import cell_band

    columns, _text = _detail_cells("dcgm", preference, color=True)
    power = next(c for c in columns if c.header == "POWER_W")
    options = RenderOptions(color=True, thresholds=_thresholds())
    cell = report.format_by_header("POWER_W", _PROFILING_VALUES["POWER_W"])
    assert cell_band(options, power.header, cell) == "green"
    assert cell_band(options, "POWER_W",
                     report.format_by_header("DRAM%", 44.0)) == "red"


def _summary_under(name, preference, records, dcgm_data, **kw):
    preference(name)
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", show_dcgm=True, header=True,
                           thresholds=_thresholds(), **kw), out)
    renderer.add(build_rows(list(records), records, dcgm_data))
    renderer.finish()
    text = out.getvalue()
    header = next(ln.split() for ln in text.splitlines() if ln.split()[:1] == ["JOBID"])
    cells = {ln.split()[0]: dict(zip(header, ln.split())) for ln in text.splitlines()
             if ln.split()[:1] and ln.split()[0] in records}
    return text, cells


@pytest.mark.parametrize("name,shown,verdict", [
    ("dcgm", "90", "Efficiency: good"),
    ("jobstats", "0", "Efficiency: inefficient"),
])
def test_the_selected_gpu_value_is_the_one_efficiency_grades(name, shown, verdict,
                                                              preference):
    records = {"1": _gpu_job("1", {"0": 0.0})}
    text, cells = _summary_under(name, preference, records, {"1": ({"GPU%": 90.0}, {})})
    assert cells["1"]["GPU%"] == shown
    assert re.search(r"^ +GPU% +" + shown + "% ", text, re.M), text
    assert verdict in text


def test_the_selected_gpu_value_is_the_one_waste_lists(preference):
    records = {jid: _timed_job(jid, 3600, gpu_util=0.0) for jid in ("1", "2")}
    idle = {"SM_ACT%": 0.0, "TENSOR%": 0.0, "DRAM%": 0.0}
    dcgm_data = {"1": (dict(idle, **{"GPU%": 90.0}), {}),
                 "2": (dict(idle, **{"GPU%": 0.0}), {})}
    text, cells = _summary_under("dcgm", preference, records, dcgm_data,
                                 time_weighted=True)
    assert (cells["1"]["GPU%"], cells["2"]["GPU%"]) == ("90", "0")
    listed = {ln.split()[1] for ln in _wasteful_blocks(text).get("GPU only", "").splitlines()}
    assert listed == {"2"}, text


def test_the_default_preference_renders_exactly_what_it_did_before(preference):
    _columns, text = _detail_cells("jobstats", preference)
    header = next(ln for ln in text.splitlines() if "SM_ACT%" in ln)
    assert header.strip().endswith(
        "GPU%    GPU-MEM          GMEM%   SM_ACT%  TENSOR%  DRAM%   POWER_W  RUNTIME")


def test_a_unit_with_no_gpu_samples_reads_no_data_not_wasteful():
    text = _ts_eff({"1": {"CPU%": 50.0}}, columns=("GPU%", "SM_ACT%", "CPU%"),
                     csv=True)
    _, rows = plot.parse_csv(io.StringIO(text))
    assert rows[0]["LABEL"] == report.NO_DATA


def test_no_data_does_not_fall_through_to_the_cpu_ballot():
    text = _ts_eff({"1": {"CPU%": 95.0}}, columns=("GPU%", "SM_ACT%", "CPU%"),
                     csv=True)
    _, rows = plot.parse_csv(io.StringIO(text))
    assert rows[0]["LABEL"] == report.NO_DATA


def test_a_measured_unit_is_unaffected_by_the_no_data_path():
    text = _ts_eff({"1": {"GPU%": 90.0, "SM_ACT%": 80.0, "CPU%": 50.0}},
                     columns=("GPU%", "SM_ACT%", "CPU%"), csv=True)
    _, rows = plot.parse_csv(io.StringIO(text))
    assert rows[0]["LABEL"] == "good"


def test_no_data_units_sort_after_the_real_findings():
    text = _ts_eff({"idle": {"GPU%": 0.5, "SM_ACT%": 0.1, "CPU%": 1.0},
                      "blank": {"CPU%": 50.0}},
                     columns=("GPU%", "SM_ACT%", "CPU%"), csv=True)
    _, rows = plot.parse_csv(io.StringIO(text))
    assert [r["JOBID"] for r in rows] == ["idle", "blank"]
    assert rows[1]["LABEL"] == report.NO_DATA


def test_a_cpu_only_series_is_judged_on_cpu_not_called_no_data():
    text = _ts_eff({"1": {"CPU%": 0.5}}, columns=("CPU%",), csv=True)
    _, rows = plot.parse_csv(io.StringIO(text))
    assert rows[0]["LABEL"] == "wasteful"


def test_report_sections_reorder_and_renumber():
    records = {str(i): _gpu_job(str(i), {"0": 1.0}) for i in range(1, 4)}

    default = _finish(records)
    assert re.findall(r"^\d\. .*", default, re.M) == [
        "1. Problem jobs",
        "2. Summary by metric",
        "3. Average efficiency  (filled = used, gray = idle)"]

    flipped = _finish(records, sections=("metrics", "efficiency", "problems"))
    assert re.findall(r"^\d\. .*", flipped, re.M) == [
        "1. Summary by metric",
        "2. Average efficiency  (filled = used, gray = idle)",
        "3. Problem jobs"]

    two = _finish(records, sections=("problems", "metrics"))
    assert re.findall(r"^\d\. .*", two, re.M) == [
        "1. Problem jobs",
        "2. Summary by metric"]


def test_no_plot_still_drops_the_bars_when_they_are_configured_on():
    records = {str(i): _gpu_job(str(i), {"0": 1.0}) for i in range(1, 4)}
    text = _finish(records, sections=("efficiency", "metrics"), plot_avgeff=False)
    assert "Average efficiency" not in text
    assert "1. Summary by metric" in text


def _four_gpu_record():
    return dataclasses.replace(_gpu_job("100", {str(i): 50.0 for i in range(4)}),
                               start=900, end=1100, duration=200, jobid_raw="100")


class _FourGpuClient(_TimeseriesClient):
    def query(self, query, at, timeout=None):
        return [{"metric": {"uuid": "U%d" % i, "minor_number": str(i),
                            "host": "node0%d:9400" % (1 if i < 2 else 2)}}
                for i in range(4)]

    def query_range(self, query, start, end, step, timeout=None):
        if "DCGM_FI_PROF_SM_ACTIVE" not in query:
            return []
        asked = re.search(r'UUID=~"\^\(([^)]*)\)\$"', query)
        wanted = set(asked.group(1).split("|")) if asked else set()
        return [{"metric": {"UUID": u}, "values": [[1000, "0.5"]]}
                for u in sorted(wanted)]


def _gpuid_rows(gpu_ids, nodename=None):
    from sgpu.scope import timeseries as ts

    options = RenderOptions(view="all", show_dcgm=True, csv=True, header=True,
                            nodename=nodename, gpu_ids=gpu_ids)
    out = io.StringIO()
    match = ts.UnitFilter(nodename, gpu_ids)
    report.dcgm_timeseries(
        ts.finished_gpu(["100"], {"100": _four_gpu_record()}, gpu_catalog().default_specs,
                        _FourGpuClient(), None, match=match),
        gpu_catalog().default_specs, options, out=out)
    match.check()
    _cols, rows = plot.parse_csv(io.StringIO(out.getvalue()))
    return sorted({r["GPU"] for r in rows})


def test_gpuid_narrows_the_series_to_the_named_cards():
    assert _gpuid_rows(()) == ["0", "1", "2", "3"]
    assert _gpuid_rows(("0", "1")) == ["0", "1"]
    assert _gpuid_rows(("2",)) == ["2"]


def test_gpuid_names_every_id_that_matched_nothing():
    with pytest.raises(ScopeError) as excinfo:
        _gpuid_rows(("0", "9"))
    assert "'9'" in str(excinfo.value) and "0, 1, 2, 3" in str(excinfo.value)

    with pytest.raises(ScopeError) as excinfo:
        _gpuid_rows(("7", "9"))
    assert "'7', '9'" in str(excinfo.value)


def test_gpuid_composes_with_nodename():
    assert _gpuid_rows(("0",), nodename="node01") == ["0"]
    with pytest.raises(ScopeError) as excinfo:
        _gpuid_rows(("2",), nodename="node01")
    assert "'2'" in str(excinfo.value) and "0, 1" in str(excinfo.value)


def _node_stats(nodes):
    out = {}
    for name, n in nodes.items():
        node = {"total_time": n["cpu_seconds"], "cpus": 4,
                "used_memory": 8 * GIB, "total_memory": 16 * GIB}
        if n.get("utils"):
            node["gpu_utilization"] = n["utils"]
            node["gpu_used_memory"] = {k: v * GIB for k, v in n["used"].items()}
            node["gpu_total_memory"] = {k: v * GIB for k, v in n["total"].items()}
        out[name] = node
    return {"total_time": 100, "nodes": out}


def _per_node_rows(stats, dcgm_data=None, csv=False, level="node", runtime="01:00:00"):
    record = JobRecord(jobid="1", state="COMPLETED", name="j", runtime=runtime,
                       nodes="2", gpus=4, stats=stats, start=1000, end=1100,
                       duration=100, jobid_raw="1", cluster="c", user="alice")
    options = RenderOptions(view="all", show_dcgm=bool(dcgm_data), csv=csv, header=True,
                            thresholds=_thresholds())
    out = io.StringIO()
    renderer = report.DetailRenderer(CTX, options, out, level=level)
    renderer.add(build_rows(["1"], {"1": record}, dcgm_data or {}))
    renderer.finish()
    text = out.getvalue()
    if csv:
        import csv as csv_mod
        rows = [r for r in csv_mod.reader(io.StringIO(text)) if len(r) > 2]
        header = next(r for r in rows if r[0] == "JOBID")
        return [dict(zip(header, r)) for r in rows if r is not header]
    lines = text.splitlines()
    head = next(ln for ln in lines if "CPU-MEM" in ln)
    return [dict(zip(head.split(), ln.split()))
            for ln in lines if ln.startswith("  ") and "GB/" in ln and "CPU-MEM" not in ln]


def test_one_row_per_node_with_the_cards_pooled():
    rows = _per_node_rows(_node_stats({
        "n1": {"cpu_seconds": 200, "utils": {"0": 90, "1": 70},
               "used": {"0": 40, "1": 20}, "total": {"0": 80, "1": 80}},
        "n2": {"cpu_seconds": 100, "utils": {"0": 10, "1": 30},
               "used": {"0": 8, "1": 4}, "total": {"0": 80, "1": 80}}}))
    assert len(rows) == 2
    by_node = {r["NODE"]: r for r in rows}
    assert by_node["n1"]["#GPU"] == "2" and by_node["n2"]["#GPU"] == "2"
    assert by_node["n1"]["GPU%"] == "80%"
    assert by_node["n2"]["GPU%"] == "20%"
    assert by_node["n1"]["GPU-MEM"] == "60GB/160GB"
    assert by_node["n2"]["GPU-MEM"] == "12GB/160GB"


def test_gmem_is_the_ratio_of_sums_not_the_mean_of_ratios():
    rows = _per_node_rows(_node_stats({
        "n1": {"cpu_seconds": 100, "utils": {"0": 50, "1": 50},
               "used": {"0": 10, "1": 70}, "total": {"0": 100, "1": 80}}}))
    assert rows[0]["GMEM%"] == "44.4%"
    assert rows[0]["GPU-MEM"] == "80GB/180GB"


def test_a_single_node_job_pools_to_its_own_per_job_figures():
    stats = _node_stats({"n1": {"cpu_seconds": 100, "utils": {"0": 90, "1": 50},
                                "used": {"0": 48, "1": 16},
                                "total": {"0": 80, "1": 80}}})
    node = _per_node_rows(stats)[0]
    assert node["GPU%"] == "70%"
    assert node["GMEM%"] == "40.0%"
    assert jobstats_metrics(stats).value("GPU%") == 70
    assert jobstats_metrics(stats).value("GMEM%") == 40


def test_a_cpu_only_node_reports_zero_cards_and_dashes():
    rows = _per_node_rows(_node_stats({"n1": {"cpu_seconds": 100}}))
    assert rows[0]["#GPU"] == "0"
    for column in ("GPU%", "GPU-MEM", "GMEM%"):
        assert rows[0][column] == "-", column


def test_elapsed_is_present_at_both_detail_levels():
    stats = _node_stats({"n1": {"cpu_seconds": 100, "utils": {"0": 90},
                                "used": {"0": 40}, "total": {"0": 80}}})
    for level in ("node", "gpu"):
        assert _per_node_rows(stats, level=level)[0]["RUNTIME"] == "01:00:00", level


def test_elapsed_reaches_the_csv_which_carries_nothing_else_per_job():
    stats = _node_stats({"n1": {"cpu_seconds": 100, "utils": {"0": 90},
                                "used": {"0": 40}, "total": {"0": 80}}})
    for level in ("node", "gpu"):
        row = _per_node_rows(stats, csv=True, level=level)[0]
        assert row["RUNTIME"] == "01:00:00", level


def test_elapsed_survives_a_view_with_no_profiling_block():
    stats = _node_stats({"n1": {"cpu_seconds": 100, "utils": {"0": 90},
                                "used": {"0": 40}, "total": {"0": 80}}})
    record = JobRecord(jobid="1", state="COMPLETED", name="j", runtime="01:00:00",
                       nodes="1", gpus=1, stats=stats, start=1000, end=1100,
                       duration=100, jobid_raw="1", cluster="c", user="alice")
    out = io.StringIO()
    renderer = report.DetailRenderer(
        CTX, RenderOptions(view="cpu", show_dcgm=False, header=True), out, level="node")
    renderer.add(build_rows(["1"], {"1": record}, {}))
    renderer.finish()
    text = out.getvalue()
    assert "RUNTIME" in text and "01:00:00" in text
    assert "SM_ACT%" not in text


def test_the_node_row_uses_the_node_s_pooled_dcgm_figures_not_the_job_s():
    stats = _node_stats({
        "n1": {"cpu_seconds": 100, "utils": {"0": 90}, "used": {"0": 40},
               "total": {"0": 80}},
        "n2": {"cpu_seconds": 100, "utils": {"0": 10}, "used": {"0": 8},
               "total": {"0": 80}}})
    dcgm_data = {"1": ({"SM_ACT%": 50.0},
                       {},
                       {"n1": {"SM_ACT%": 90.0}, "n2": {"SM_ACT%": 10.0}})}
    rows = {r["NODE"]: r for r in _per_node_rows(stats, dcgm_data=dcgm_data)}
    assert rows["n1"]["SM_ACT%"] == "90.0"
    assert rows["n2"]["SM_ACT%"] == "10.0"
    assert "50.0" not in (rows["n1"]["SM_ACT%"], rows["n2"]["SM_ACT%"])


def test_the_gpu_row_still_reads_the_per_gpu_map():
    stats = _node_stats({"n1": {"cpu_seconds": 100, "utils": {"0": 90, "1": 50},
                                "used": {"0": 40, "1": 20},
                                "total": {"0": 80, "1": 80}}})
    dcgm_data = {"1": ({"SM_ACT%": 99.0},
                       {("n1", "0"): {"SM_ACT%": 11.0}, ("n1", "1"): {"SM_ACT%": 22.0}},
                       {"n1": {"SM_ACT%": 99.0}})}
    rows = _per_node_rows(stats, dcgm_data=dcgm_data, level="gpu")
    assert [r["SM_ACT%"] for r in rows] == ["11.0", "22.0"]


def test_a_single_node_at_node_level_charts_by_node_not_by_card():
    stats = _node_stats({"n1": {"cpu_seconds": 100, "utils": {"0": 90, "1": 50},
                                "used": {"0": 40, "1": 20},
                                "total": {"0": 80, "1": 80}}})
    record = JobRecord(jobid="1", state="COMPLETED", name="j", runtime="01:00:00",
                       nodes="1", gpus=2, stats=stats, start=1000, end=1100,
                       duration=100, jobid_raw="1", cluster="c", user="alice")

    def charts(level):
        out = io.StringIO()
        r = report.DetailRenderer(
            CTX, RenderOptions(view="all", header=True, plot_avgeff=True,
                               thresholds=_thresholds()), out, level=level)
        r.add(build_rows(["1"], {"1": record}, {}))
        r.finish()
        return out.getvalue()

    assert "GPU 2" not in charts("node")
    assert "by node" in charts("node")
    assert "GPU 0" in charts("gpu")


def _series(values, step=60, start=1_000_000, metric="GPU%", node="n1", gpu="0"):
    return [{"JOBID": "1", "USER": "alice", "EPOCH": str(start + i * step),
             "NODE": node, "GPU": gpu, "MODEL": "NVIDIA H200", metric: "" if v is None
             else str(v)}
            for i, v in enumerate(values)]


def _verify(rows, metrics=("GPU%",), windows=(("2h", 7200), ("30m", 1800)), window=None,
            detail=True, runtimes=None):
    out = io.StringIO()
    report.verify_report(rows, list(metrics),
                         RenderOptions(thresholds=_thresholds(), window=window,
                                       verify_full=detail),
                         out, windows=windows, runtimes=runtimes)
    return out.getvalue()


def _ladder_header(text):
    return next(ln for ln in text.splitlines() if ln.startswith("NODE"))


def _row(text, metric="GPU%"):
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("NODE"))
    fields = lines[start].split()
    for line in lines[start + 1:]:
        if not line.strip():
            break
        if not line.startswith("-") and metric in line.split():
            return dict(zip(fields, line.split()))
    raise AssertionError("no %s row in the ladder:\n%s" % (metric, text))


def test_a_bursty_job_is_not_reported_as_idle():
    values = ([100, 0] * 90) + ([0] * 30)
    text = _verify(_series(values))
    got = _row(text)
    assert got["MAX"] == "100.0"
    assert got["SHAPE"] != "flat-idle"
    assert got["SHAPE"] in ("declining", "bursty")


def test_a_series_that_never_ran_is_flat_idle():
    assert _row(_verify(_series([0.5] * 200)))["SHAPE"] == "flat-idle"


def test_a_job_that_stopped_an_hour_ago_reads_declining():
    values = ([90] * 150) + ([1] * 60)
    got = _row(_verify(_series(values)))
    assert got["SHAPE"] == "declining"
    assert float(got["run"]) > float(got["30m"])


def test_a_steadily_busy_job_reads_steady():
    got = _row(_verify(_series([90] * 200)))
    assert got["SHAPE"] == "steady"
    assert got["BELOW"] == "0%"


def test_a_rung_at_least_as_long_as_the_run_is_dropped():
    short = _ladder_header(_verify(_series([50] * 20))).split()
    assert "2h" not in short and "30m" not in short and "run" in short
    long = _ladder_header(_verify(_series([50] * 300))).split()
    assert "2h" in long and "30m" in long


def test_slicing_a_rung_equals_a_narrowed_fetch():
    values = [10] * 150 + [90] * 30
    whole = _row(_verify(_series(values)))
    narrowed = _row(_verify(_series(values)[-30:], windows=()))
    assert whole["30m"] == narrowed["run"]


def test_a_gap_does_not_lengthen_the_idle_stretch():
    unbroken = _row(_verify(_series([0] * 10 + [90] * 100)))
    broken = _row(_verify(_series([0] * 4 + [None] * 2 + [0] * 4 + [90] * 100)))
    assert unbroken["IDLEMAX"] == "10m"
    assert broken["IDLEMAX"] == "4m", "a gap has to break the run, not bridge it"


def test_the_gap_count_is_reported_rather_than_absorbed():
    text = _verify(_series([0] * 4 + [None] * 3 + [90] * 100))
    assert "scrape(s) missing" in text


def test_below_is_a_share_of_measured_samples_not_of_elapsed_time():
    text = _verify(_series([0] * 50 + [None] * 50 + [90] * 50))
    assert _row(text)["BELOW"] == "50%"


def test_power_answers_to_its_per_model_floor_not_a_percentage_edge():
    rows = _series([120] * 100, metric="POWER_W")
    got = _row(_verify(rows, metrics=("POWER_W",)), metric="POWER_W")
    assert got["BELOW"] == "0%"
    low = _row(_verify(_series([80] * 100, metric="POWER_W"), metrics=("POWER_W",)),
               metric="POWER_W")
    assert low["BELOW"] == "100%"


def test_power_has_a_shape_rather_than_always_reading_steady():
    never_ran = _series([74] * 200, metric="POWER_W")
    assert _row(_verify(never_ran, metrics=("POWER_W",)), "POWER_W")["SHAPE"] == "flat-idle"
    stopped = _series(([500] * 150) + ([80] * 60), metric="POWER_W")
    assert _row(_verify(stopped, metrics=("POWER_W",)), "POWER_W")["SHAPE"] == "declining"
    dipped = _series(([500] * 150) + ([120] * 60), metric="POWER_W")
    assert _row(_verify(dipped, metrics=("POWER_W",)), "POWER_W")["SHAPE"] == "steady"


def test_memory_has_no_idle_line_to_be_below():
    text = _verify(_series([1.0] * 200, metric="MEM%"), metrics=("MEM%",))
    got = _row(text, "MEM%")
    assert (got["BELOW"], got["IDLEMAX"]) == ("-", "-")
    assert _row(_verify(_series([1.0] * 200)))["BELOW"] == "100%"


def test_a_dead_exporter_is_counted_as_missing_rather_than_as_a_short_series():
    rows = _series([50] * 60, gpu="0") + _series([50] * 120, gpu="1")
    assert "60 scrape(s) missing" in _verify(rows)


def test_a_windowed_fetch_names_the_window_rather_than_the_run():
    windowed = _ladder_header(_verify(_series([50] * 121), window=7200)).split()
    assert "2h" in windowed and "run" not in windowed
    assert windowed.count("2h") == 1
    assert "run" in _ladder_header(_verify(_series([50] * 121))).split()
    assert "run" in _ladder_header(_verify(_series([50] * 20), window=14400)).split()


def test_a_host_metric_is_reported_once_per_node_not_once_per_card():
    rows = []
    for i in range(60):
        for gpu in ("0", "1", "2", "3"):
            rows.append({"JOBID": "1", "USER": "alice", "EPOCH": str(1_000_000 + i * 60),
                         "NODE": "n1", "GPU": gpu, "MODEL": "NVIDIA H200",
                         "GPU%": "50", "CPU%": "7.5"})
    data = report.verify_figures(rows, ["GPU%", "CPU%"],
                                 RenderOptions(thresholds=_thresholds()))
    host = [f for f in data.figures if f.metric == "CPU%"]
    assert len(host) == 1
    assert len(host[0].values) == 60
    assert host[0].unit == ("n1",)
    assert len([f for f in data.figures if f.metric == "GPU%"]) == 4


def test_each_node_is_measured_at_its_own_scrape_interval():
    minute = [{"JOBID": "1", "USER": "a", "EPOCH": str(1_000_000 + i * 60), "NODE": "n1",
               "GPU": "0", "MODEL": "NVIDIA H200", "GPU%": "1"} for i in range(100)]
    five = [{"JOBID": "1", "USER": "a", "EPOCH": str(1_000_000 + i * 300), "NODE": "n2",
             "GPU": "0", "MODEL": "NVIDIA H200", "GPU%": "1"} for i in range(20)]
    data = report.verify_figures(minute + five, ["GPU%"],
                                 RenderOptions(thresholds=_thresholds()))
    by_node = {f.unit[0]: f for f in data.figures}
    assert by_node["n1:0"].step == 60 and by_node["n2:0"].step == 300
    assert by_node["n2:0"].idlemax == 20 * 300


def test_the_query_step_judges_a_slower_node_at_that_step():
    minute = [{"JOBID": "1", "USER": "a", "EPOCH": str(1_000_000 + i * 60), "NODE": "n1",
               "GPU": "0", "MODEL": "NVIDIA H200", "GPU%": "1"} for i in range(100)]
    five = [{"JOBID": "1", "USER": "a", "EPOCH": str(1_000_000 + i * 300), "NODE": "n2",
             "GPU": "0", "MODEL": "NVIDIA H200", "GPU%": "1"} for i in range(20)]
    data = report.verify_figures(minute + five, ["GPU%"],
                                 RenderOptions(thresholds=_thresholds()), step=60)
    slow = {f.unit[0]: f for f in data.figures}["n2:0"]
    assert slow.step == 60 and slow.missing == 80
    assert job_eff.SPARSE in slow.flags


def test_blank_cells_are_unknown_stamps_and_still_set_the_cadence():
    rows = _series([None if i % 2 else 0.5 for i in range(241)])
    one = report.verify_figures(rows, ["GPU%"], RenderOptions(thresholds=_thresholds())).figures[0]
    assert one.step == 60 and one.missing == 120
    assert one.unknown == frozenset(1_000_000 + i * 60 for i in range(1, 241, 2))


def test_a_row_with_no_reading_of_the_card_leaves_the_card_no_stamp():
    newest = 1_000_000 + 240 * 60
    rows = [{"JOBID": "1", "USER": "alice", "EPOCH": 1_000_000 + i * 60, "NODE": "n1",
             "GPU": "0", "MODEL": "NVIDIA H200",
             "GPU%": None if i in (120, 240) else 0.5, "SM_ACT%": None if i == 240 else 0.1,
             "CPU%": 4.0} for i in range(241)]
    data = report.verify_figures(rows, ["GPU%", "SM_ACT%", "CPU%"],
                                 RenderOptions(thresholds=_thresholds()), step=60)
    by_metric = {f.metric: f for f in data.figures}
    assert by_metric["GPU%"].unknown == frozenset({1_000_000 + 120 * 60})
    assert by_metric["SM_ACT%"].unknown == frozenset()
    assert max(s for s, _v in by_metric["GPU%"].pairs) == newest - 60
    assert max(s for s, _v in by_metric["CPU%"].pairs) == data.newest == newest


def test_without_the_query_step_a_lost_row_reads_as_a_slower_scrape():
    rows = [row for i, row in enumerate(_series([0.5] * 241)) if i % 2 == 0]
    options = RenderOptions(thresholds=_thresholds())
    assert report.verify_figures(rows, ["GPU%"], options).figures[0].step == 120
    fetched = report.verify_figures(rows, ["GPU%"], options, step=60).figures[0]
    assert (fetched.step, fetched.expected, fetched.missing) == (60, 241, 120)


def test_the_last_reading_is_the_newest_whatever_order_the_rows_arrive_in():
    out = io.StringIO()
    report.timeseries_stats(list(reversed(_series([10, 20, 30]))), ["GPU%"],
                            RenderOptions(csv=True, header=True), out=out, level="gpu")
    assert out.getvalue().splitlines()[1].split(",")[-1] == "30.0"


def test_a_view_rounds_where_the_typed_rows_keep_every_digit():
    from sgpu.scope import timeseries as ts
    from sgpu.scope.dcgm import spec_named
    from sgpu.scope.timeseries import JobSeries

    def job():
        return JobSeries(jobid="1", user="alice", gpus={"GPU-a": ("n1", "0", "NVIDIA H200")},
                         gpu={"GPU-a": {1000: {"GPU%": 2.4}}},
                         host={"n1": {1000: {"CPU%": 7.25}}})

    out = io.StringIO()
    report.combined_timeseries([job()], [spec_named("duty_dcgm")], RenderOptions(), out=out)
    header, row = (line.split(",") for line in out.getvalue().splitlines()[:2])
    assert (dict(zip(header, row))["GPU%"], dict(zip(header, row))["CPU%"]) == ("2", "7")
    typed = ts.combined_table([job()], [spec_named("duty_dcgm")], None, uuids=False)
    assert [(r["GPU%"], r["CPU%"]) for r in typed.records()] == [(2.4, 7.25)]


@pytest.mark.parametrize("stamps", [[0, 60, 180, 240, 360], [0, 120, 180, 300, 360]])
def test_a_tie_between_two_spacings_reads_as_the_shorter(stamps):
    assert policy.sampling_step(stamps) == 60


@pytest.mark.parametrize("age,step,stale", [
    (300, None, False),
    (301, None, True),
    (240, 60, False),
    (241, 60, True),
])
def test_a_fetched_sample_is_judged_stale_as_if_scraped_a_step_before_its_stamp(age, step,
                                                                              stale):
    newest = 1_000_000 + 59 * 60
    data = report.verify_figures(_series([0.5] * 60), ["GPU%"],
                                 RenderOptions(thresholds=_thresholds()),
                                 window_end=newest + age, runtimes=_runtimes(100_000),
                                 step=step)
    assert (job_eff.STALE in data.figures[0].flags) is stale


def test_the_last_window_is_counted_back_from_the_newest_stamp():
    rows = _series([0.5] * 241)
    kept = policy.last_window(rows, 10800)
    assert [int(row["EPOCH"]) for row in kept] == [1_000_000 + i * 60 for i in range(60, 241)]
    assert policy.last_window(rows, None) == rows
    odd = dict(rows[0], EPOCH="?")
    assert odd in policy.last_window(rows + [odd], 3600)


def _windowed(rows):
    return policy.verify_window(rows, ["GPU%"], RenderOptions(thresholds=_thresholds(),
                                                              window=10800))


def test_a_fetch_longer_than_the_window_is_judged_on_the_window_with_the_rest_as_history():
    data = _windowed(_series([90.0] * 60 + [0.5] * 181))
    one = data.figures[0]
    assert (len(one.values), one.expected, one.mean, data.span) == (181, 181, 0.5, 10860)
    assert len(data.history.figures[0].values) == 241
    assert data.history.history is None


def test_a_fetch_within_the_window_has_no_history():
    data = _windowed(_series([0.5] * 181))
    assert data.history is None and len(data.figures[0].values) == 181


def test_a_window_without_a_believable_sample_has_no_figures_at_all():
    assert _windowed(_series([0.5] * 60 + [None] * 181)) is None


def test_rows_that_carry_no_value_for_the_metric_say_so_rather_than_raising():
    blank = [dict(row, **{"GPU%": ""}) for row in _series([50] * 50)]
    assert _verify(blank).strip() == "no samples to verify"
    assert _verify(_series([50] * 50), metrics=("NOSUCH%",)).strip() == "no samples to verify"


def test_the_table_names_which_source_served_each_column():
    text = _verify(_series([50] * 100))
    assert "GPU% <-" in text


def _block(rows, metrics=("GPU%",), window=None, color=False, windows=(("2h", 7200),),
           runtimes=None):
    return _verify(rows, metrics, windows=windows, window=window, detail=False,
                   runtimes=runtimes)


def _runtimes(elapsed, unfinished=True, jobid="1"):
    return {jobid: job_eff.JobRuntime(elapsed=elapsed, unfinished=unfinished)}


def test_the_default_output_concludes_rather_than_tabulating():
    text = _block(_series([0.5] * 200))
    assert "Verdict:" in text
    assert "NODE:GPU" not in text
    assert "SWING" not in text


def test_verify_full_adds_the_ladder_under_the_verdict():
    text = _verify(_series([0.5] * 200))
    assert "Verdict:" in text and "NODE:GPU" in text and "SWING" in text
    assert text.index("NODE:GPU") < text.index("Verdict:")


def test_the_verdict_is_the_one_the_rest_of_the_report_reaches():
    for values, expected in (([85] * 120, "good"), ([0.5] * 120, "wasteful"),
                             ([15] * 120, "needs improvement")):
        rows = _series(values)
        block = _block(rows)
        out = io.StringIO()
        report.timeseries_eff(rows, ["JOBID", "USER", "EPOCH", "NODE", "GPU", "MODEL",
                                     "GPU%"],
                              RenderOptions(thresholds=_thresholds()), out, level="job")
        assert "Verdict: %s" % expected in block
        assert expected in out.getvalue()


def test_a_job_that_stopped_says_when_it_stopped():
    text = _block(_series(([90] * 150) + ([0.5] * 60)))
    assert "ran, then stopped" in text
    assert "idle at every scrape since (1h00m" in text


def test_a_card_that_never_ran_is_named_as_such_and_counted():
    rows = _series([90] * 120, gpu="0")
    for gpu in ("1", "2", "3"):
        rows += _series([0.2] * 120, gpu=gpu)
    text = _block(rows)
    assert text.count("never ran") == 3
    assert "3 of 4 units never cleared 2" in text


def _busy_over_dark_sm(gpu=100, sm=0.0, n=120):
    return [dict(a, **b) for a, b in zip(_series([gpu] * n),
                                         _series([sm] * n, metric="SM_ACT%"))]


def test_gpu_util_over_no_sm_activity_is_called_out():
    t = _thresholds()
    said = job_eff.uncorroborated({"GPU%": 100.0, "SM_ACT%": 0.0}, t)
    assert len(said) == 1 and "GPU% 100.0 is not borne out by SM_ACT% 0.0" in said[0]
    assert job_eff.uncorroborated({"GPU%": 100.0, "SM_ACT%": 0.5}, t) == []
    assert job_eff.uncorroborated({"GPU%": 1.0, "SM_ACT%": 0.0}, t) == [], \
        "an idle GPU% agrees with an idle SM_ACT%"


def test_a_job_without_sm_activity_measured_raises_no_doubt():
    assert job_eff.uncorroborated({"GPU%": 100.0}, _thresholds()) == []


def test_the_doubt_is_reported_and_the_verdict_left_alone():
    text = " ".join(_verify(_busy_over_dark_sm(), metrics=("GPU%", "SM_ACT%")).split())
    assert "Verdict: good" in text, "dark profiling counters read the same, so GPU% stands"
    assert "note: GPU% 100.0 is not borne out by SM_ACT% 0.0" in text
    assert "stuck reporting itself busy" in text


def test_a_corroborated_job_carries_no_note():
    assert "not borne out" not in _verify(_busy_over_dark_sm(sm=60.0),
                                          metrics=("GPU%", "SM_ACT%"))


def test_units_idle_at_different_times_were_never_idle_together():
    rows = (_series(([0.5] * 60) + ([90] * 60), gpu="0")
            + _series(([90] * 60) + ([0.5] * 60), gpu="1"))
    assert "every unit idle at the same scrape for 0s" in _verify(rows, detail=True)


def test_a_window_too_short_to_grade_withholds_the_verdict():
    text = _block(_series([50, 0, 97, 80, 60, 40]))
    assert "No verdict:" in text and "fewer than 30" in text
    assert "Verdict:" not in text.replace("No verdict:", "")
    assert "The metrics the verdict was taken over" in text


def test_a_job_younger_than_the_window_withholds_the_verdict():
    text = _block(_series([0.5] * 90), window=10800, runtimes=_runtimes(5400))
    assert "No verdict:" in text
    assert "1h30m" in text and "3h00m" in text
    assert "Verdict:" not in text.replace("No verdict:", "")
    assert "The metrics the verdict was taken over" in text


def test_a_finished_job_shorter_than_the_window_is_still_graded():
    text = _block(_series([0.5] * 90), window=10800,
                  runtimes=_runtimes(5400, unfinished=False))
    assert "Verdict: wasteful" in text


def test_a_job_that_has_covered_the_window_is_graded():
    text = _block(_series([0.5] * 90), window=5400, runtimes=_runtimes(5400))
    assert "Verdict: wasteful" in text


def test_a_caller_that_names_no_runtimes_grades_exactly_as_before():
    text = _block(_series([0.5] * 90), window=10800)
    assert "Verdict: wasteful" in text


def test_a_finished_jobs_last_scrape_is_the_end_of_its_window():
    data = report.verify_figures(
        _series([50] * 60), ["GPU%"], RenderOptions(thresholds=_thresholds()),
        window_end=1_000_000 + 3600 + 100_000,
        runtimes={"1": job_eff.JobRuntime(3600, False)})
    assert job_eff.STALE not in data.figures[0].flags


def test_a_running_job_that_went_quiet_is_still_flagged_stale():
    data = report.verify_figures(
        _series([50] * 60), ["GPU%"], RenderOptions(thresholds=_thresholds()),
        window_end=1_000_000 + 3600 + 100_000,
        runtimes={"1": job_eff.JobRuntime(103_600, True)})
    assert job_eff.STALE in data.figures[0].flags


def test_half_a_window_measured_withholds_the_verdict():
    rows = _series([90] * 100, gpu="0") + _series([90] * 240, gpu="1")
    text = _block(rows)
    assert "No verdict:" in text and "less than half a window" in text


def test_an_unreproducible_mean_qualifies_the_verdict_without_withholding_it():
    text = _block(_series([100 if i % 2 else 0 for i in range(151)]))
    assert "Verdict:" in text
    assert "on a mean that is not reproducible" in text
    assert "flapping" in text


def test_the_timeline_shows_where_the_job_collapsed():
    text = _verify(_series(([90] * 100) + ([0.5] * 100)), detail=True)
    strip = next(ln for ln in text.splitlines() if ln.strip().startswith("n1:0")
                 and report.STRIP_IDLE in ln)
    assert strip.rstrip().endswith(report.STRIP_IDLE)
    worked = min(strip.index(ch) for ch in report.STRIP_BLOCKS if ch in strip)
    assert worked < strip.index(report.STRIP_IDLE)


def test_the_bands_block_agrees_with_the_verdict_it_sits_under():
    busy = _verify(_series([85] * 200), detail=True)
    assert "100% good" in busy and "nothing measured in any other band" in busy
    mixed = _verify(_series(([85] * 100) + ([0.5] * 100)), detail=True)
    assert "Time by band, per metric" in mixed
    wasteful = next(ln for ln in mixed.splitlines() if "wasteful" in ln)
    good = next(ln for ln in mixed.splitlines() if ln.strip().startswith("good"))
    assert "50%" in wasteful and "1h40m" in wasteful
    assert "50%" in good and "1h40m" in good


def _multi(gpu_values, sm_values, mem_values=None, gpu="0"):
    rows = []
    for i, value in enumerate(gpu_values):
        row = {"JOBID": "1", "USER": "alice", "EPOCH": str(1_000_000 + i * 60),
               "NODE": "n1", "GPU": gpu, "MODEL": "NVIDIA H200",
               "GPU%": str(value), "SM_ACT%": str(sm_values[i])}
        if mem_values is not None:
            row["MEM%"] = str(mem_values[i])
        rows.append(row)
    return rows


def test_the_default_block_reports_every_metric_the_verdict_used():
    rows = _multi([98] * 120, [1.0] * 120)
    text = _verify(rows, metrics=("GPU%", "SM_ACT%"), detail=False)
    assert "The metrics the verdict was taken over" in text
    assert next(ln for ln in text.splitlines() if ln.strip().startswith("GPU%"))
    line = next(ln for ln in text.splitlines() if ln.strip().startswith("SM_ACT%")
                and "flat-idle" in ln)
    assert "1.0" in line
    assert "drawn against" not in text and "Time by band, per metric" not in text
    full = _verify(rows, metrics=("GPU%", "SM_ACT%"), detail=True)
    assert "Time by band, per metric" in full and "SM_ACT%  100% wasteful" in full
    assert full.count("drawn against") == 2


def test_a_metric_that_neither_votes_nor_floors_is_left_to_the_ladder():
    rows = _multi([98] * 120, [50] * 120, mem_values=[40] * 120)
    data = report.verify_figures(rows, ["GPU%", "SM_ACT%", "MEM%"],
                                 RenderOptions(thresholds=_thresholds()))
    assert "MEM%" not in data.judged
    assert data.judged[0] == "GPU%" and "SM_ACT%" in data.judged


def test_full_draws_a_timeline_for_every_voting_metric():
    rows = _multi([98] * 120, [1.0] * 120)
    full = _verify(rows, metrics=("GPU%", "SM_ACT%"), detail=True)
    assert full.count("drawn against") == 2
    assert "GPU%  (idle below" in full and "SM_ACT%  (idle below" in full
    assert "NODE:GPU" in full and "SWING" in full


def test_a_pooled_row_reports_its_most_actionable_shape():
    from sgpu.scope.report import worst_shape

    class Fake:
        def __init__(self, shape):
            self.shape = shape
    assert worst_shape([Fake("steady"), Fake("flat-idle")]) == "flat-idle"
    assert worst_shape([Fake("steady"), Fake("bursty")]) == "bursty"
    assert worst_shape([Fake("declining"), Fake("bursty")]) == "declining"
    assert worst_shape([Fake("steady"), Fake("steady")]) == "steady"


def test_csv_carries_every_figure_the_block_computed():
    import csv as csv_module
    rows = _series(([90] * 100) + ([0.5] * 60), gpu="0") + _series([0.2] * 160, gpu="1")
    out = io.StringIO()
    report.verify_report(rows, ["GPU%"],
                         RenderOptions(thresholds=_thresholds(), csv=True,
                                       verify_full=False),
                         out, windows=(("30m", 1800),))
    got = list(csv_module.reader(io.StringIO(out.getvalue())))
    header, body = got[0], got[1:]
    assert header[:6] == ["JOBID", "USER", "NODE", "GPU", "METRIC", "MODEL"]
    assert len(body) == 2
    by_gpu = {row[3]: dict(zip(header, row)) for row in body}
    assert by_gpu["1"]["IDLE_S"] == str(160 * 60)
    assert by_gpu["1"]["SHAPE"] == "flat-idle"
    assert len({row["VERDICT"] for row in by_gpu.values()}) == 1


def test_the_block_does_not_reshape_with_the_terminal_when_redirected():
    import os
    import shutil
    real = shutil.get_terminal_size
    try:
        shutil.get_terminal_size = lambda fallback=(80, 24): os.terminal_size((400, 24))
        wide = _block(_series([50] * 200))
        shutil.get_terminal_size = lambda fallback=(80, 24): os.terminal_size((40, 24))
        narrow = _block(_series([50] * 200))
    finally:
        shutil.get_terminal_size = real
    assert wide == narrow


def test_every_row_has_a_cell_under_every_header():
    text = _verify(_series([50] * 200))
    header = next(ln for ln in text.splitlines() if ln.startswith("NODE"))
    body = [ln for ln in text.splitlines()
            if ln.startswith("n1") or ln.startswith("holygpu")]
    assert body
    for row in body:
        assert len(row.split()) == len(header.split()), row


def test_swing_separates_an_aliased_signal_from_a_steady_one():
    flapping = _row(_verify(_series([92 if i % 2 else 0 for i in range(200)])))
    steady = _row(_verify(_series([90] * 200)))
    assert float(flapping["SWING"]) > 80
    assert float(steady["SWING"]) == 0.0
    assert flapping["MAX"] == "92.0" and steady["MAX"] == "90.0"


def test_swing_is_a_median_so_one_transition_does_not_speak_for_the_run():
    values = [90] * 100 + [0] + [90] * 99
    assert float(_row(_verify(_series(values)))["SWING"]) == 0.0


def test_swing_does_not_count_a_jump_across_a_gap():
    values = ([50, 50, 50] + [None] * 4 + [100] + [None] * 6 + [0]
              + [None] * 8 + [100])
    assert float(_row(_verify(_series(values)))["SWING"]) == 0.0


def test_a_single_sample_has_no_swing_to_report():
    assert _row(_verify(_series([50])))["SWING"] == "-"


def test_the_legend_says_what_a_large_swing_means_for_the_means():
    text = _verify(_series([92 if i % 2 else 0 for i in range(120)]))
    assert "SWING = median change between consecutive scrapes" in text
    assert "no mean of it is reproducible" in text


def test_swing_sits_with_min_and_max_not_with_the_quality_figures():
    header = next(ln for ln in _verify(_series([50] * 120)).splitlines()
                  if ln.startswith("NODE")).split()
    assert header[header.index("MAX") + 1] == "SWING"
    assert header.index("SWING") < header.index("run")


def _detail_out(records, total, level=report.NODE_LEVEL, **kw):
    out = io.StringIO()
    renderer = report.DetailRenderer(
        CTX, RenderOptions(view="all", header=True, show_dcgm=kw.get("show_dcgm", False),
                           csv=kw.get("csv", False)),
        out, level=level, specs=kw.get("specs"), total=total)
    renderer.add(build_rows(list(records), records, kw.get("dcgm_data") or {}))
    renderer.finish()
    return out.getvalue()


def test_one_job_keeps_its_per_unit_charts():
    records = {"1": _gpu_job("1", {"0": 90.0, "1": 10.0})}
    text = _detail_out(records, total=1)
    assert "Efficiency by node" in text
    assert "Summary by metric" not in text


def test_a_multi_job_listing_ends_in_one_aggregate_not_a_chart_per_job():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    text = _detail_out(records, total=2)
    assert "Efficiency by node" not in text
    assert "Summary by metric" in text and "Average efficiency" in text
    assert "█" in text
    assert "NODE" in text and "Job 1" in text and "Job 2" in text


def test_the_aggregate_equals_the_per_job_views_summary():
    records = {"1": _gpu_job("1", {"0": 90.0, "1": 20.0}),
               "2": _gpu_job("2", {"0": 10.0})}
    detail = _detail_out(records, total=2)

    out = io.StringIO()
    per_job = report.SummaryRenderer(CTX, RenderOptions(view="all", header=True), out)
    per_job.add(build_rows(list(records), records, {}))
    per_job.finish()

    def sections(text):
        return text[re.search(r"^\d+\. ", text, re.M).start():]

    assert sections(detail) == sections(out.getvalue())


def test_the_aggregate_stays_out_of_the_csv():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 10.0})}
    text = _detail_out(records, total=2, csv=True)
    for prefix in ("Stat", "Worst", "Jobs"):
        assert not any(ln.startswith(prefix) for ln in text.splitlines()), (prefix, text)


def test_the_summary_csv_header_row_is_fixed():
    records = {"1": _gpu_job("1", {"0": 90.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", show_dcgm=True, csv=True, header=True), out)
    renderer.add(build_rows(list(records), records, {"1": ({"SM_ACT%": 40.0}, {})}))
    renderer.finish()
    columns, _rows = plot.parse_csv(io.StringIO(out.getvalue()))
    assert columns == ["JOBID", "USER", "STATE", "NODE", "CPU%", "MEM%", "#GPU", "GPU%",
                       "GMEM%", "SM_ACT%", "TENSOR%", "DRAM%", "POWER_W", "RUNTIME",
                       "PARTITION", "GPU_TYPE"]


@pytest.mark.parametrize("level, unit", [("gpu", "GPU"), ("node", "#GPU")])
def test_the_detail_csv_header_row_is_fixed(level, unit):
    record = _gpu_job("1", {"0": 90.0, "1": 50.0})
    out = io.StringIO()
    renderer = report.DetailRenderer(
        CTX, RenderOptions(view="all", show_dcgm=True, csv=True, header=True),
        out, level=level)
    renderer.add(build_rows(["1"], {"1": record},
                 {"1": ({}, {("n1", "0"): dict(_PROFILING_VALUES),
                             ("n1", "1"): dict(_PROFILING_VALUES)})}))
    renderer.finish()
    columns, _rows = plot.parse_csv(io.StringIO(out.getvalue()))
    assert columns == ["JOBID", "NODE", unit, "CPU%", "CPU-MEM", "GPU%", "GPU-MEM",
                       "GMEM%", "SM_ACT%", "TENSOR%", "DRAM%", "POWER_W", "RUNTIME"]


@pytest.mark.parametrize("name", ["jobstats", "dcgm", "nvml"])
def test_the_detail_csv_header_row_survives_every_source_order(name, preference):
    _columns, text = _detail_cells(name, preference, csv=True)
    columns, rows = plot.parse_csv(io.StringIO(text))
    assert columns == ["JOBID", "NODE", "GPU", "CPU%", "CPU-MEM", "GPU%", "GPU-MEM",
                       "GMEM%", "SM_ACT%", "TENSOR%", "DRAM%", "POWER_W", "RUNTIME"]
    assert len(rows) == 1


def test_the_detail_prefix_follows_the_per_unit_header_list():
    from sgpu.scope.jobstats import UNIT_HEADERS
    prefix = report.detail_prefix("gpu")
    assert [c.header for c in prefix] == ["NODE", "GPU"] + list(UNIT_HEADERS)
    assert [c.index for c in prefix] == list(range(len(prefix)))
    assert report._RUNTIME_INDEX == len(prefix)


def test_the_two_detail_levels_differ_in_exactly_one_column():
    gpu = report.detail_prefix("gpu")
    node = report.detail_prefix("node")
    differ = [(a.header, b.header) for a, b in zip(gpu, node) if a != b]
    assert differ == [("GPU", "#GPU")]


def test_the_source_line_names_the_backend_beside_the_exporter():
    from sgpu.scope import dcgm
    specs = dcgm.catalog().default_specs
    plain = report.gpu_source_line(specs, host_specs=None)
    stored = report.gpu_source_line(specs, host_specs=None, via="store")
    assert "<- dcgm" in plain and "(store)" not in plain
    assert "<- dcgm (store)" in stored
    assert "<- store" not in stored, "the backend was rendered as if it were an exporter"


def test_no_via_leaves_the_source_line_exactly_as_it_was():
    from sgpu.scope import dcgm
    specs = dcgm.catalog().default_specs
    assert (report.gpu_source_line(specs, host_specs=None, via="")
            == report.gpu_source_line(specs, host_specs=None))


def test_a_wholly_archived_report_says_so():
    assert report.store_note(served=24, live=0, path="/site/sgpu-store") == (
        "Store: all 24 GPU job(s) from the archive sgpu-store")


def test_a_mixed_report_states_the_split_rather_than_claiming_the_archive():
    got = report.store_note(served=18, live=6, path="/site/store")
    assert "18 of 24" in got and "6 measured online" in got


def test_a_report_the_archive_could_not_help_with_still_says_it_was_asked():
    got = report.store_note(served=0, live=24, path="/site/store")
    assert "nothing" in got and "24" in got


def test_the_count_says_GPU_jobs_because_that_is_what_was_asked_about():
    for got in (report.store_note(7, 0, "/s"), report.store_note(3, 4, "/s"),
                report.store_note(0, 7, "/s"), report.store_note(0, 7, "/s", why="wedged")):
        assert "GPU job(s)" in got


def test_an_unusable_archive_names_the_reason():
    got = report.store_note(served=0, live=24, path="/site/store",
                            why="no answer within 5s")
    assert "unavailable" in got and "no answer within 5s" in got
    assert "--no-store" in got, "the escape hatch is named in the message"


def test_no_note_at_all_when_no_archive_is_configured():
    assert report.store_note(served=0, live=5, path="") == ""


def test_the_summary_source_line_never_gains_a_store_suffix():
    from sgpu.scope import dcgm
    line = report.gpu_source_line(dcgm.catalog().default_specs, host_specs=None)
    assert "(store)" not in line


def test_the_archive_is_named_rather_than_pathed():
    got = report.store_note(3, 0, "/n/holylfs06/LABS/kempner_shared/Everyone/x/sgpu-store")
    assert got.endswith("sgpu-store")
    assert "holylfs06" not in got


def test_a_trailing_slash_does_not_leave_the_name_empty():
    assert report.store_note(3, 0, "/a/b/sgpu-store/").endswith("sgpu-store")


def test_several_archives_are_all_named():
    got = report.store_note(3, 1, ["/home/me/.local/share/sgpu/store",
                                   "/n/holylfs06/x/sgpu-store"])
    assert "store" in got and "sgpu-store" in got
    assert "holylfs06" not in got and ".local" not in got


def test_one_name_is_not_printed_twice():
    got = report.store_note(3, 0, ["/a/sgpu-store", "/b/sgpu-store"])
    assert got.count("sgpu-store") == 1


def test_a_path_given_as_a_bare_string_still_works():
    assert report.store_note(1, 0, "/a/b/arch").endswith("arch")


def test_qos_is_a_show_keyword_and_part_of_all():
    assert "qos" in report.SHOW_KEYWORDS
    assert "qos" in report.SHOW_ALL_KEYWORDS
    assert "qos" in report.EXTRA_ID_COLUMNS


def test_every_show_column_reads_an_attribute_a_JobRow_actually_has():
    from sgpu.scope.models import JobRow
    for key, (_column, attribute, _form) in report.EXTRA_ID_COLUMNS.items():
        assert attribute in JobRow.__dataclass_fields__, (
            "--show %s reads JobRow.%s, which does not exist" % (key, attribute))


def test_show_order_is_canonical_however_it_was_typed():
    assert report.resolve_show(["qos", "account"]) == report.resolve_show(["account", "qos"])


def test_all_metrics_shows_the_scheduling_columns_but_not_cluster():
    assert set(report.ALL_METRICS_IDS) == {"account", "qos", "wait"}
    assert "cluster" not in report.ALL_METRICS_IDS
    assert set(report.ALL_METRICS_IDS) <= set(report.SHOW_KEYWORDS)


def test_the_qos_column_fits_the_values_this_cluster_actually_uses():
    column, _attribute, _form = report.EXTRA_ID_COLUMNS["qos"]
    assert column.fmt == "{:<15}", "a narrower QOS column overflows most rows on this cluster"


def test_wait_is_a_show_keyword_and_part_of_all_metrics():
    assert "wait" in report.SHOW_KEYWORDS
    assert "wait" in report.SHOW_ALL_KEYWORDS
    assert "wait" in report.ALL_METRICS_IDS


def test_the_wait_cell_is_formatted_rather_than_a_second_count():
    from sgpu.scope.models import JobRow
    cells = report.extra_id_cells(JobRow(jobid="1", queue_wait=7500), ("wait",))
    assert cells == {"WAIT": "2h05m"}


def test_a_job_that_waited_nothing_shows_zero_not_a_dash():
    from sgpu.scope.models import JobRow
    assert report.extra_id_cells(JobRow(jobid="1", queue_wait=0), ("wait",)) == {"WAIT": "0s"}


def test_an_unknown_wait_is_a_dash():
    from sgpu.scope.models import JobRow
    assert report.extra_id_cells(JobRow(jobid="1"), ("wait",)) == {"WAIT": "-"}


def test_a_text_column_still_dashes_on_empty():
    from sgpu.scope.models import JobRow
    cells = report.extra_id_cells(JobRow(jobid="1", account="", qos="normal"),
                                  ("account", "qos"))
    assert cells == {"ACCOUNT": "-", "QOS": "normal"}


def test_the_wait_reaches_the_row_from_the_record():
    record = _record("1", account="a", partition="p")
    row = build_rows(["1"], {"1": dataclasses.replace(
        record, start=10_000, eligible=8_200)}, {})[0]
    assert row.queue_wait == 1800
    assert report.extra_id_cells(row, ("wait",)) == {"WAIT": "30m"}


def _band_bar_of(records, metric="GPU%", **kw):
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view=kw.pop("view", "gpu"), header=True, plot_avgeff=True,
                           thresholds=_thresholds(), **kw), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    line = [ln for ln in out.getvalue().splitlines() if ln.startswith(metric)][0]
    return report._ESC_RE.sub("", line).split()[-1]


def test_the_bar_has_one_cell_per_job_while_they_fit():
    records = {str(n): _gpu_job(str(n), {"0": 95.0}) for n in range(6)}
    assert _band_bar_of(records) == report.BAND_GLYPH["green"] * 6


def test_the_bar_is_ordered_and_coloured_as_the_count_columns_are():
    records = {"1": _gpu_job("1", {"0": 95.0}),
               "2": _gpu_job("2", {"0": 15.0}),
               "3": _gpu_job("3", {"0": 2.0})}
    bar = _band_bar_of(records)
    assert bar == (report.BAND_GLYPH["green"] + report.BAND_GLYPH["yellow"]
                   + report.BAND_GLYPH["red"])
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="gpu", header=True, plot_avgeff=True, color=True,
                           thresholds=_thresholds()), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    line = [ln for ln in out.getvalue().splitlines() if ln.startswith("GPU%")][0]
    for band in ("green", "yellow", "red"):
        assert report._SGR[band] in line, band


def test_the_glyphs_differ_in_shape_and_not_only_in_colour():
    assert len(set(report.BAND_GLYPH.values())) == 3
    records = {"1": _gpu_job("1", {"0": 95.0}), "2": _gpu_job("2", {"0": 2.0})}
    bar = _band_bar_of(records)
    assert bar == report.BAND_GLYPH["green"] + report.BAND_GLYPH["red"]
    assert "\033" not in bar


def test_a_band_with_any_jobs_at_all_keeps_a_cell():
    tally = report.EfficiencyTally.__new__(report.EfficiencyTally)
    tally.bands = {"green": [999, 0.0], "yellow": [0, 0.0], "red": [1, 0.0]}
    tally.graded = lambda: 1000
    segments = dict(tally.band_segments(width=34))
    assert segments["red"] == 1, segments
    assert sum(segments.values()) == 34, "the cells must fill the bar exactly"
    assert "yellow" not in segments, "an empty band draws nothing"


def test_a_scaled_bar_fills_its_width_exactly():
    tally = report.EfficiencyTally.__new__(report.EfficiencyTally)
    for counts in ([250, 150, 100], [1, 1, 998], [333, 333, 334], [7, 0, 993]):
        tally.bands = dict(zip(("green", "yellow", "red"),
                               ([n, 0.0] for n in counts)))
        tally.graded = lambda c=counts: sum(c)
        assert sum(n for _b, n in tally.band_segments(width=34)) == 34, counts


def test_no_graded_jobs_draws_no_bar():
    tally = report.EfficiencyTally.__new__(report.EfficiencyTally)
    tally.bands = {"green": [0, 0.0], "yellow": [0, 0.0], "red": [0, 0.0]}
    tally.graded = lambda: 0
    assert tally.band_segments() == []


def test_no_plot_drops_the_band_column_with_the_other_bars():
    records = {"1": _gpu_job("1", {"0": 95.0}), "2": _gpu_job("2", {"0": 2.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="gpu", header=True, plot_avgeff=False,
                           thresholds=_thresholds()), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    text = out.getvalue()
    assert "BANDS" not in text
    assert report.BAND_GLYPH["red"] not in text and report.BAND_GLYPH["green"] not in text
    assert "GOOD" in text and "BAD" in text


def test_the_legend_names_which_glyph_is_which():
    records = {"1": _gpu_job("1", {"0": 95.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(legend="full", view="gpu", header=True, plot_avgeff=True,
                           thresholds=_thresholds()), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    text = out.getvalue()
    for band in ("GREEN", "YELLOW", "RED"):
        assert band in text, band
    legend = [ln for ln in text.splitlines() if "GREEN" in ln][0]
    assert "\033" not in legend


def _eff_table_header(text):
    return next(ln for ln in text.splitlines() if ln.strip().startswith("JOBID"))


def _eff_table_rows(text):
    return [ln for ln in text.splitlines()
            if ln.startswith("    ") and not ln.strip().startswith("JOBID")]


def test_the_eff_table_reports_each_jobs_runtime(monkeypatch):
    from sgpu.scope.job_eff import JobRuntime
    jobs = {"1": {"GPU%": 0.4, "SM_ACT%": 0.0, "GMEM%": 9, "POWER_W": 73, "USER": "al"},
            "2": {"GPU%": 0.1, "SM_ACT%": 0.0, "GMEM%": 9, "POWER_W": 70, "USER": "bo"}}
    text = _ts_eff(jobs, runtimes={"1": JobRuntime(99379, True),
                                   "2": JobRuntime(14628, True)})
    header = _eff_table_header(text).split()
    assert header[:5] == ["JOBID", "NODES", "GPUS", "USER", "RUNTIME"], header
    assert "1-03:36:19" in text
    assert "04:03:48" in text


def test_a_job_whose_start_time_is_unknown_shows_a_dash():
    from sgpu.scope.job_eff import JobRuntime
    jobs = {"1": {"GPU%": 0.4, "SM_ACT%": 0.0, "GMEM%": 9, "POWER_W": 73, "USER": "al"}}
    text = _ts_eff(jobs, runtimes={"1": JobRuntime(None, True)})
    assert "RUNTIME" in _eff_table_header(text)
    assert _eff_table_rows(text)[0].split()[4] == "-"


def test_the_column_is_absent_when_the_caller_holds_no_runtimes():
    jobs = {"1": {"GPU%": 0.4, "SM_ACT%": 0.0, "GMEM%": 9, "POWER_W": 73, "USER": "al"}}
    header = _eff_table_header(_ts_eff(jobs)).split()
    assert "RUNTIME" not in header
    assert header[:4] == ["JOBID", "NODES", "GPUS", "USER"]


def test_the_withheld_block_now_shows_how_young_the_job_is():
    from sgpu.scope.job_eff import JobRuntime
    jobs = {"1": {"GPU%": 0.4, "SM_ACT%": 0.0, "GMEM%": 9, "POWER_W": 73, "USER": "al"}}
    text = _ts_eff(jobs, window=10800, runtimes={"1": JobRuntime(3108, True)})
    assert "younger than the window" in text
    assert "00:51:48" in text, text


def test_the_metrics_still_right_align_after_the_runtime_column():
    from sgpu.scope.job_eff import JobRuntime
    jobs = {"1": {"GPU%": 0.4, "SM_ACT%": 0.0, "GMEM%": 9, "POWER_W": 7, "USER": "al"},
            "2": {"GPU%": 100.0, "SM_ACT%": 0.0, "GMEM%": 9, "POWER_W": 400,
                  "USER": "a-very-long-username"}}
    text = _ts_eff(jobs, show_all=True,
                   runtimes={"1": JobRuntime(60, True), "2": JobRuntime(999999, True)})
    header = _eff_table_header(text)
    end = header.index("POWER_W") + len("POWER_W")
    for row in _eff_table_rows(text):
        assert row[:end].rstrip().endswith(row.split()[-1]), row
    at = header.index("RUNTIME")
    for row in _eff_table_rows(text):
        assert row[at] != " ", row


def test_the_runtimes_do_not_reach_the_eff_csv():
    from sgpu.scope.job_eff import JobRuntime
    jobs = {"1": {"GPU%": 0.4, "SM_ACT%": 0.0, "GMEM%": 9, "POWER_W": 73, "USER": "al"},
            "2": {"GPU%": 90.0, "SM_ACT%": 80.0, "GMEM%": 50, "POWER_W": 400,
                  "USER": "bo"}}
    plain = _ts_eff(jobs, csv=True)
    with_runtimes = _ts_eff(jobs, csv=True,
                            runtimes={"1": JobRuntime(99379, True),
                                      "2": JobRuntime(14628, True)})
    assert plain == with_runtimes
    assert "RUNTIME" not in plain


def test_the_ts_csv_schema_is_untouched():
    assert report.TS_ID_COLUMNS == ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU",
                                    "MODEL"]


def _fetch_line(text, label):
    return next((ln for ln in text.splitlines() if ln.strip().startswith(label)), "")


def test_the_verify_header_reports_the_runtime_beside_the_window():
    from sgpu.scope.job_eff import JobRuntime
    text = _verify(_series([90.0] * 61), runtimes={"1": JobRuntime(99379, True)})
    line = _fetch_line(text, "Runtime:")
    assert "1-03:36:19" in line, text.splitlines()[:4]
    labels = [ln.split()[0] for ln in text.splitlines()
              if ln.strip().startswith(("Job:", "Runtime:", "Window:"))]
    assert labels == ["Job:", "Runtime:", "Window:"]


def test_the_verify_runtime_claims_coverage_only_when_it_is_true():
    from sgpu.scope.job_eff import JobRuntime
    older = _verify(_series([90.0] * 61), runtimes={"1": JobRuntime(99379, True)})
    assert "window covers the last" in _fetch_line(older, "Runtime:")
    younger = _verify(_series([90.0] * 61), runtimes={"1": JobRuntime(600, True)})
    assert "00:10:00" in _fetch_line(younger, "Runtime:")
    assert "window covers the last" not in _fetch_line(younger, "Runtime:")


def test_the_verify_runtime_names_each_job_when_several_were_asked_for():
    from sgpu.scope.job_eff import JobRuntime
    rows = _series([90.0] * 61)
    for row in _series([90.0] * 61):
        rows.append(dict(row, JOBID="2"))
    text = _verify(rows, runtimes={"1": JobRuntime(99379, True),
                                   "2": JobRuntime(600, True)})
    line = _fetch_line(text, "Runtime:")
    assert "1 1-03:36:19" in line and "2 00:10:00" in line, line


def test_the_verify_header_omits_the_runtime_when_none_is_known():
    text = _verify(_series([90.0] * 61))
    assert _fetch_line(text, "Runtime:") == ""
    assert _fetch_line(text, "Window:"), "the rest of the header went with it"


def test_the_store_line_sits_between_the_table_and_the_sections():
    records = {"1": _gpu_job("1", {"0": 90.0}), "2": _gpu_job("2", {"0": 5.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True), out,
        provenance=lambda: "Store: 30 of 39 GPU job(s) from the archive x; 9 online")
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    lines = out.getvalue().splitlines()
    store = next(i for i, ln in enumerate(lines) if ln.startswith("Store:"))
    header = next(i for i, ln in enumerate(lines) if ln.startswith("JOBID"))
    first = next(i for i, ln in enumerate(lines) if re.match(r"^\d\. ", ln))
    assert header < store < first, [lines[header], lines[store], lines[first]]


def test_an_empty_provenance_line_prints_nothing():
    records = {"1": _gpu_job("1", {"0": 90.0})}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True), out, provenance=lambda: "")
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    assert "Store:" not in out.getvalue()
    assert "\n\n\n" not in out.getvalue(), "an empty note left a blank line behind"


def test_a_group_child_does_not_repeat_the_provenance_line():
    records = {"1": _gpu_job("1", {"0": 90.0})}
    out = io.StringIO()
    child = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True), out, footer_only=True,
        provenance=lambda: "Store: should not appear")
    child.add(build_rows(list(records), records, {}))
    child.finish()
    assert "Store:" not in out.getvalue()


def test_the_detail_view_prints_the_provenance_once_before_its_summary():
    records = {"1": _gpu_job("1", {"0": 90.0, "1": 20.0}),
               "2": _gpu_job("2", {"0": 5.0})}
    out = io.StringIO()
    renderer = report.DetailRenderer(
        CTX, RenderOptions(view="all", header=True), out, level=report.GPU_LEVEL,
        total=2, provenance=lambda: "Store: 1 of 2 GPU job(s) from the archive x")
    renderer.add(build_rows(list(records), records, {}, report.GPU_LEVEL))
    renderer.finish()
    assert out.getvalue().count("Store:") == 1, out.getvalue()


def test_the_provenance_is_evaluated_at_finish_not_at_construction():
    records = {"1": _gpu_job("1", {"0": 90.0})}
    seen = []

    def note():
        seen.append(len(records))
        return "Store: counted %d" % len(records)

    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True), out, provenance=note)
    assert seen == [], "the note was evaluated before any row was added"
    renderer.add(build_rows(list(records), records, {}))
    assert seen == [], "the note was evaluated during add()"
    renderer.finish()
    assert seen == [1]


def test_every_wasteful_job_lands_in_exactly_one_category():
    records = {"cpuidle": _timed_job("cpuidle", 3600, gpu_util=95.0, cpu_seconds=0),
               "gpuhog": _timed_job("gpuhog", 3600, gpu_util=1.0, gpus=10),
               "both": _timed_job("both", 3600, gpu_util=0.0, gpus=4, cpu_seconds=0),
               "fine": _timed_job("fine", 3600, gpu_util=90.0)}
    blocks = _wasteful_blocks(_finish(records, time_weighted=True))
    assert "cpuidle" in blocks["CPU only"]
    assert "gpuhog" in blocks["GPU only"]
    assert "both" in blocks["Wasteful CPU and GPU"]
    for jid, home in (("cpuidle", "CPU only"), ("gpuhog", "GPU only"),
                      ("both", "Wasteful CPU and GPU")):
        for label, text in blocks.items():
            assert (jid in text) == (label == home), (jid, label)
    assert not any("fine" in text for text in blocks.values())


def test_the_heading_count_is_the_number_of_lines_beneath_it():
    records = {"j%d" % i: _timed_job("j%d" % i, 3600, gpu_util=0.0, cpu_seconds=0)
               for i in range(7)}
    text = _finish(records, time_weighted=True)
    heading = next(ln for ln in text.splitlines()
                   if ln.startswith("Wasteful CPU and GPU"))
    count = int(heading.split("(")[1].split(")")[0])
    rows = _wasteful_blocks(text)["Wasteful CPU and GPU"].splitlines()
    assert count == len(rows) == 7, (count, len(rows))


def test_an_empty_category_names_itself_with_a_zero():
    """An empty group still prints its heading."""
    records = {"cpuidle": _timed_job("cpuidle", 3600, gpu_util=95.0, cpu_seconds=0),
               "fine": _timed_job("fine", 3600, gpu_util=90.0)}
    text = _finish(records, time_weighted=True)
    assert "CPU only (1)" in text
    assert "GPU only (0)" in text and "Wasteful CPU and GPU (0)" in text


def test_a_job_with_no_gpu_is_cpu_only_since_it_can_waste_nothing_else():
    records = {"hostonly": _timed_job("hostonly", 3600, gpu_util=None, cpu_seconds=0),
               "fine": _timed_job("fine", 3600, gpu_util=90.0)}
    blocks = _wasteful_blocks(_finish(records, time_weighted=True))
    assert "hostonly" in blocks.get("CPU only", "")
    assert blocks.get("GPU only", "") == "", "named, and empty -- it can waste no GPU"


def test_the_username_is_never_tinted():
    records = {"idle": _timed_job("idle", 3600, gpu_util=0.0, cpu_seconds=0)}
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True, color=True, time_weighted=True), out)
    renderer.add(build_rows(list(records), records, {}))
    renderer.finish()
    text = out.getvalue()
    for role in ("wasteful", "long_running"):
        assert report._SGR[role] + "alice" not in text


def test_the_csv_carries_one_row_per_job_not_a_packed_list():
    records = {"cpuidle": _timed_job("cpuidle", 3600, gpu_util=95.0, cpu_seconds=0),
               "gpuhog": _timed_job("gpuhog", 3600, gpu_util=1.0, gpus=10)}
    rows = [ln.split(",") for ln in _finish(records, csv=True, time_weighted=True
                                            ).splitlines()
            if ln.startswith(("CpuOnly", "GpuOnly", "WastefulAll"))]
    assert [r[0] for r in rows] == ["CpuOnly", "GpuOnly"]
    assert [r[1] for r in rows] == ["alice", "alice"]
    assert [r[2] for r in rows] == ["cpuidle", "gpuhog"]


def test_the_retired_csv_row_names_are_still_skipped_by_the_reader():
    from sgpu._csvtable import FOOTER_ROWS
    for retired in ("WorstGPU", "WorstCPU", "WorstSM", "WorstPOWER", "WorstAll",
                    "WorstBoth", "WorstGpu-cpu", "Worst"):
        assert retired in FOOTER_ROWS, retired
    for current in ("CpuOnly", "GpuOnly", "WastefulAll"):
        assert current in FOOTER_ROWS, current


def test_the_printed_power_cutoff_is_the_one_that_was_applied():
    """The quoted rule must be the per-model floor the rows were judged with."""
    from sgpu.scope.config import Thresholds

    bands = Thresholds(floors={"POWER_W": {"": 100.0, "NVIDIA H200": 160.0}})
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True, show_dcgm=True, time_weighted=True,
                           thresholds=bands),
        out, specs=gpu_catalog().default_specs)

    assert renderer._criteria(("POWER_W",), models=["NVIDIA H200"]) == "POWER < 160W"
    assert renderer._criteria(("POWER_W",), models=[""]) == "POWER < 100W"


def test_a_mixed_fleet_says_per_model_rather_than_quoting_one_number():
    from sgpu.scope.config import Thresholds

    bands = Thresholds(floors={"POWER_W": {"": 100.0, "NVIDIA H200": 160.0,
                                           "Tesla V100S-PCIE-32GB": 30.0}})
    out = io.StringIO()
    renderer = report.SummaryRenderer(
        CTX, RenderOptions(view="all", header=True, show_dcgm=True, time_weighted=True,
                           thresholds=bands),
        out, specs=gpu_catalog().default_specs)
    said = renderer._criteria(("POWER_W",),
                              models=["NVIDIA H200", "Tesla V100S-PCIE-32GB"])
    assert said == "POWER < its model's floor"
    assert "160" not in said and "30" not in said, (
        "one model's cutoff must not be quoted at another model's rows")


def test_power_does_not_decide_the_gpu_side():
    """POWER_W is a floor, not a vote."""
    assert "POWER_W" not in report.SummaryRenderer.GPU_VOTES
    assert "POWER_W" in report.SummaryRenderer.GPU_SIDE, "still shown as a column"
    assert "CPU%" not in report.SummaryRenderer.GPU_VOTES


def _graded_jobs():
    return {"idle": _gpu_job("idle", {"0": 0.5}),
            "middling": _gpu_job("middling", {"0": 15.0}),
            "busy": _gpu_job("busy", {"0": 95.0})}


def _filtered(records, categories=None, csv=True):
    extra = {} if categories is None else {"categories": frozenset(categories)}
    return _render(summarize, list(records), records, {}, CTX,
                   RenderOptions(view="all", show_dcgm=False, csv=csv, header=True, **extra))


def _job_ids(text, records):
    return [line.split(",")[0] for line in text.splitlines() if line.split(",")[0] in records]


def test_a_category_keeps_only_its_jobs_and_counts_the_rest_as_left_out():
    records = _graded_jobs()
    text = _filtered(records, {"inefficient", "good"})
    assert _job_ids(text, records) == ["idle", "busy"]
    assert "left-out=1" in next(line for line in text.splitlines() if line.startswith("Jobs,"))


def test_a_category_pools_the_kept_jobs_alone():
    records = _graded_jobs()
    kept = {name: records[name] for name in ("idle", "middling")}
    filtered = _filtered(records, {"inefficient", "needs improvement"})
    alone = _filtered(kept)
    assert _job_ids(filtered, records) == ["idle", "middling"]
    assert [line for line in filtered.splitlines() if line.startswith("UsedPer")] == \
        [line for line in alone.splitlines() if line.startswith("UsedPer")]


def test_without_a_category_every_job_is_listed_and_none_left_out():
    records = _graded_jobs()
    text = _filtered(records)
    assert sorted(_job_ids(text, records)) == sorted(records)
    assert "left-out" not in text


def test_a_category_that_leaves_out_every_job_says_so():
    text = _filtered(_graded_jobs(), {"no-data"}, csv=False)
    assert "(no job in this selection is graded no-data; 3 left out)" in text


def test_a_job_with_no_stored_summary_is_no_data():
    records = {"nostats": dataclasses.replace(_gpu_job("nostats", {"0": 0.5}), stats={})}
    assert _job_ids(_filtered(records, {"no-data"}), records) == ["nostats"]
    assert _job_ids(_filtered(records, {"wasteful", "inefficient"}), records) == []
