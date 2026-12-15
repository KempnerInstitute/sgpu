"""The sweep's typed measurement against the CSV it used to read: the same verdicts and figures.

Until the sweep measured as numbers, both of its stages rendered the combined series as CSV
with every digit and parsed it back. ``_rendered`` does that again through the scope view and
the CSV parser, and each test compares what the policy makes of those rows with what the
sweep now decides from the same fake telemetry.
"""
import ast
import csv
import dataclasses
import inspect
import io
import math
import time

import pytest

from sgpu.scope import config as jconfig
from sgpu.scope import dcgm, plot, policy, report, select, timeseries
from sgpu.scope.config import Thresholds
from sgpu.scope.report import RenderOptions
from sgpu.scope.running import Gpu
from sgpu.scope.slurm import JobRecord
from sgpu.scope.timeseries import JobSeries
from sgpu.sweep import sweep

from .test_idle_fetch import GPU_UTIL, STEP, UUID, _Prometheus

NOW = 1_790_000_040

H100 = "NVIDIA H100 80GB HBM3"

A100 = "NVIDIA A100-SXM4-80GB"

FRACTIONAL = Thresholds(by_metric={"GPU%": {"wasteful": 2.25}})

STAMPS = range(NOW - 10800 - 40, NOW - 40 + 1, STEP)

JOBS = {raw: {"jobid": jobid, "user": user, "elapsed_seconds": elapsed}
        for raw, jobid, user, elapsed in ((1, "101", "alice", 20000), (2, "102", "bob", 20000),
                                          (3, "103_4", "carol", 20000), (4, "104", "dave", 3000),
                                          (5, "105", "erin", 20000), (6, "106", "frank", 20000))}

GPUS = {"GPU-1a": Gpu("GPU-1a", 1, "n1", 0, "GPU 0", H100),
        "GPU-1b": Gpu("GPU-1b", 1, "n1", 1, "GPU 1", H100),
        "GPU-2a": Gpu("GPU-2a", 2, "n1", 2, "GPU 2", H100),
        "GPU-3a": Gpu("GPU-3a", 3, "n2", 0, "GPU 0", A100),
        "GPU-4a": Gpu("GPU-4a", 4, "n2", 1, "GPU 1", A100),
        "GPU-5a": Gpu("GPU-5a", 5, "n3", 0, "GPU 0", "")}

UNBELIEVABLE = (math.nan, -0.1, 2.0 ** 47, None, 0.0, math.inf, 1001.0, 0.5)


def _reading(uuid, index, key):
    odd = index % 2
    if uuid == "GPU-2a":
        found = {"duty_dcgm": 88.123, "smact": 45.6, "power": 300.5, "mem": 40.2}
    elif uuid == "GPU-3a":
        found = {"duty_dcgm": 1.9999999 if odd else 2.4, "smact": 0.04, "power": 99.99}
    elif uuid == "GPU-5a":
        found = {"duty_dcgm": UNBELIEVABLE[index % len(UNBELIEVABLE)],
                 "smact": None if odd else 0.2, "power": 2.0 ** 47 if index == 3 else 55.0}
    else:
        found = {"duty_dcgm": 0.0, "smact": 0.05 * (index % 3), "power": 61.37 + 0.01 * odd}
    return found.get(key, {"tensor": 0.0, "dram": 0.31, "mem": 1.5, "memtot": 80.0}.get(key))


def _samples(specs):
    return {uuid: {stamp: {spec.key: _reading(uuid, index, spec.key) for spec in specs}
                   for index, stamp in enumerate(STAMPS)} for uuid in GPUS}


def _hosts():
    cpu = {1: 1.25, 2: 90.5, 3: 4.99, 4: 0.1}
    return {raw: JobSeries(jobid=JOBS[raw]["jobid"], user=JOBS[raw]["user"], hosts=(node,),
                           host={node: {stamp: {"CPU%": cpu[raw] + (0.5 if index % 7 == 0 else 0),
                                                "MEM%": 3.5}
                                        for index, stamp in enumerate(STAMPS) if index % 11}})
            for raw, node in ((1, "n1"), (2, "n1"), (3, "n2"), (4, "n2"))}


@pytest.fixture
def running(monkeypatch):
    monkeypatch.setattr(select, "fetch_jobs", lambda selection, timeout: dict(JOBS))
    monkeypatch.setattr(select, "client_from_config", lambda cfg, timeout=None: object())
    monkeypatch.setattr(select, "discover_gpus", lambda client, jobs, timeout: dict(GPUS))
    monkeypatch.setattr(select, "collect_timeseries",
                        lambda client, jobs, gpus, specs, *args, **kwargs: _samples(specs))
    monkeypatch.setattr(select.timeseries, "running_host", lambda *args, **kwargs: _hosts())


class _Args:
    dry_run = False
    no_write = False


def _cfg(bands=None, url=None):
    cfg = jconfig.Config(prometheus_url=url, sampling_period=STEP,
                         sampling_period_explicit=bool(url), site_prom_config_path=None,
                         thresholds=Thresholds(),
                         defaults=jconfig.Defaults(workers=1, timeout=5.0))
    return cfg if bands is None else dataclasses.replace(cfg, timeslice_thresholds=bands)


def _plan(cfg):
    return sweep.plan_for(sweep.Settings(partitions=("gpu",), window="180m"), _Args(), cfg)


def _every_digit(value, decimals, missing="-"):
    """``value`` with every digit, and a number that is not finite as Python spells it, so the
    rows parsed back keep an invalid reading apart from a missing one, as typed rows do."""
    return missing if value is None else repr(value)


def _rendered(monkeypatch, request, cfg, specs, step, stage, window, fresh):
    """The columns, rows and runtimes the sweep read before: the combined view, parsed back."""
    out = io.StringIO()
    with monkeypatch.context() as patch:
        patch.setattr(report, "format_number", _every_digit)
        runtimes = select.emit_timeseries(
            request, cfg, 5.0, 1, specs, step,
            RenderOptions(combined=True, window=window, cgroup_specs=stage.host_specs,
                          uuids=stage.uuids, fresh_scrapes=fresh), out=out)
    columns, rows = plot.parse_csv(io.StringIO(out.getvalue()))
    return columns, rows, runtimes


def _first_stage(monkeypatch, bands, extra=()):
    cfg = _cfg(bands)
    plan = _plan(cfg)
    specs = list(plan.specs) + [dcgm.spec_named(name) for name in extra]
    request = select.Request(mode=select.RUNNING, partition="gpu", all_users=True, user=None,
                             min_elapsed=plan.min_elapsed, average=True)
    columns, rows, runtimes = _rendered(monkeypatch, request, cfg, specs, None,
                                        plan.sweep_options, plan.sweep_options.window, False)
    before = policy.classify_units(rows, columns, plan.sweep_options, level="job",
                                   runtimes=runtimes).verdicts
    return before, sweep.sweep_partition("gpu", cfg, specs, plan.sweep_options, 1, 5.0,
                                         plan.min_elapsed)


@pytest.mark.usefixtures("running")
@pytest.mark.parametrize("extra", [(), ("mem", "memtot")], ids=["summary", "derived"])
@pytest.mark.parametrize("bands,cards", [
    (None, ["wasteful", "good", "inefficient", "no-data", "wasteful"]),
    (FRACTIONAL, ["wasteful", "good", "wasteful", "no-data", "wasteful"]),
], ids=["default", "fractional"])
def test_the_first_stage_labels_every_job_as_the_csv_did(monkeypatch, extra, bands, cards):
    before, now = _first_stage(monkeypatch, bands, extra)
    assert now == before
    assert [unit.key[0] for unit in now] == ["101", "102", "103_4", "104", "105"]
    assert [unit.gpu_label for unit in now] == cards
    assert [unit.label for unit in now] == ["wasteful", "good", "inefficient", "no-data",
                                            "wasteful"]
    assert now[3].withheld == "young"
    assert now[2].means["GPU%"] == sum(2.4 if index % 2 == 0 else 1.9999999
                                       for index in range(len(STAMPS))) / len(STAMPS)


def test_a_job_whose_query_failed_is_no_candidate_for_verification(monkeypatch, running):
    def collect(client, jobs, gpus, specs, *args, failed=None, **kwargs):
        failed.setdefault(1, {})["SM_ACT%"] = "the SM_ACT% range query failed: query timed out"
        found = _samples(specs)
        for uuid in ("GPU-1a", "GPU-1b"):
            for cells in found[uuid].values():
                cells.pop("smact")
        return found

    monkeypatch.setattr(select, "collect_timeseries", collect)
    cfg = _cfg()
    plan = _plan(cfg)
    units = sweep.sweep_partition("gpu", cfg, plan.specs, plan.sweep_options, 1, 5.0,
                                  plan.min_elapsed)
    assert [(unit.key[0], unit.label, unit.gpu_label, unit.withheld) for unit in units][0] == (
        "101", "no-data", "no-data", policy.UNANSWERED)
    assert [unit.key[0] for unit in units
            if sweep.WASTEFUL in (unit.label, unit.gpu_label)] == ["105"]


@pytest.mark.parametrize("smact,label,withheld", [
    (2.0 ** 47, "no-data", "no valid reading"),
    (-0.1, "no-data", "no valid reading"),
    (None, "wasteful", ""),
], ids=["sentinel", "negative", "absent"])
def test_a_job_whose_voting_metric_has_no_valid_reading_is_no_candidate_for_verification(
        monkeypatch, running, smact, label, withheld):
    def collect(client, jobs, gpus, specs, *args, **kwargs):
        found = _samples(specs)
        for uuid in ("GPU-1a", "GPU-1b"):
            for cells in found[uuid].values():
                cells["smact"] = smact
        return found

    monkeypatch.setattr(select, "collect_timeseries", collect)
    cfg = _cfg()
    plan = _plan(cfg)
    units = sweep.sweep_partition("gpu", cfg, plan.specs, plan.sweep_options, 1, 5.0,
                                  plan.min_elapsed)
    assert [(unit.key[0], unit.label, unit.gpu_label, unit.withheld) for unit in units][0] == (
        "101", label, label, withheld)


CASES = {
    "idle": ({}, "wasteful", 183 * STEP),
    "stopped": ({"kept": lambda ago: ago > 280}, "wasteful", 179 * STEP),
    "gap": ({"kept": lambda ago: not 5160 < ago < 5400}, "wasteful", 85 * STEP),
    "busy-shadow": ({"shadow": ("99", lambda ago: True)}, "no-data", None),
    "short-busy-shadow": ({"shadow": ("99", lambda ago: 5160 < ago < 5400)}, "wasteful",
                          86 * STEP),
    "over-a-fractional-cutoff": ({"readings": {GPU_UTIL: "2.4"}, "bands": FRACTIONAL},
                                 "inefficient", 0),
    "under-a-fractional-cutoff": ({"readings": {GPU_UTIL: "2.2"}, "bands": FRACTIONAL},
                                  "wasteful", 183 * STEP),
    "negative": ({"readings": {GPU_UTIL: "-0.1"}}, "no-data", None),
}


def _remeasurement(monkeypatch, case):
    monkeypatch.setattr(time, "time", lambda: float(NOW))
    start = NOW - 4 * 3600
    record = JobRecord(jobid="100", state="RUNNING", name="train", runtime="-", nodes="1",
                       gpus=1, stats={}, start=start, end=NOW, duration=NOW - start,
                       jobid_raw="100", cluster="", user="alice", account="lab",
                       partition="gpu", gpu_model="h100", nodelist="n1")
    monkeypatch.setattr(select, "select_jobs", lambda selection, timeout: (["100"], "fake"))
    monkeypatch.setattr(select, "fetch", lambda jobids, timeout, **_kw: {"100": record})
    monkeypatch.setattr(timeseries, "discover_gpus",
                        lambda found, client, timeout, strict=False: [
        {"uuid": UUID, "node": "n1", "minor": "0", "model": H100}])
    kept = case.get("kept", lambda ago: True)
    scrapes = [(stamp, "scraped") for stamp in range(start - 583, NOW + 1, STEP)
               if kept(NOW - stamp)]
    shadow = case.get("shadow")
    client = _Prometheus(scrapes, scrapes,
                         None if shadow is None else (shadow[0], lambda at: shadow[1](NOW - at)),
                         readings=case.get("readings"))
    monkeypatch.setattr(select, "client_from_config", lambda cfg, timeout=None: client)
    cfg = _cfg(case.get("bands"), url="http://prometheus.invalid:9090")
    monkeypatch.setattr(jconfig, "_active", cfg)
    return cfg, _plan(cfg), record


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_second_stage_judges_a_job_as_the_csv_did(monkeypatch, name):
    case, verdict_name, idle = CASES[name]
    cfg, plan, record = _remeasurement(monkeypatch, case)
    stage = plan.verify_options
    request = select.Request(mode=select.JOBIDS, jobids=["100"], average=True)
    columns, rows, runtimes = _rendered(monkeypatch, request, cfg, plan.specs, STEP, stage,
                                        stage.window + 3 * STEP, True)
    before = policy.verify_window(rows, plot.metric_cols(columns), stage,
                                  windows=cfg.report.verify_windows, window_end=NOW,
                                  runtimes=runtimes, step=STEP)
    verdict, lines, data = sweep.verdict_for("100", cfg, plan.specs, stage, 1, 5.0, 10800)
    assert data == before
    assert verdict == policy.job_verdict(before) and verdict.name == verdict_name
    assert lines == report.verdict_lines(before)
    assert sweep.idle_evidence(data, record) == sweep.idle_evidence(before, record)
    assert sweep.idle_evidence(data, record).seconds == idle


def _refuse(*args, **kwargs):
    raise AssertionError("the sweep wrote or read CSV to reach a decision")


@pytest.fixture
def no_csv(monkeypatch):
    for module, name in ((csv, "writer"), (csv, "reader"), (plot, "parse_csv"),
                         (select, "emit_timeseries"), (select, "combined_timeseries"),
                         (select, "running_combined_timeseries"),
                         (report, "combined_timeseries"), (report, "running_combined_timeseries")):
        monkeypatch.setattr(module, name, _refuse)


@pytest.mark.usefixtures("running", "no_csv")
def test_the_first_stage_decides_without_rendering_or_parsing_csv():
    cfg = _cfg()
    plan = _plan(cfg)
    units = sweep.sweep_partition("gpu", cfg, plan.specs, plan.sweep_options, 1, 5.0,
                                  plan.min_elapsed)
    assert [unit.label for unit in units] == ["wasteful", "good", "inefficient", "no-data",
                                              "wasteful"]


@pytest.mark.usefixtures("no_csv")
def test_the_second_stage_decides_without_rendering_or_parsing_csv(monkeypatch):
    cfg, plan, record = _remeasurement(monkeypatch, {})
    verdict, _lines, data = sweep.verdict_for("100", cfg, plan.specs, plan.verify_options, 1,
                                              5.0, 10800)
    assert verdict.name == "wasteful"
    assert sweep.idle_evidence(data, record).seconds == 183 * STEP


def test_the_sweep_imports_neither_the_csv_parser_nor_the_csv_view():
    imported = {alias.name for node in ast.walk(ast.parse(inspect.getsource(sweep)))
                if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
    assert not imported & {"io", "plot", "emit_timeseries", "parse_csv"}
