"""A job's verification and re-measurement when two CPU series answer for one node.

The fake Prometheus answers every step of a range query, each from a scrape at the step's own
stamp, which a timestamp() query gives. The job join names its card by ``uuid``, as the join
does. Every GPU reading is idle, so only CPU% decides between wasteful and gpu-wasteful. The
node has 4 CPUs, so a CPU series that answers 3.2 CPU-seconds a second reads 80%. ``cpu``
lists the CPU series in the order the fake answers them, each with one reading at every step.
The job reaches verification as the sweep screens it when the idle series is the one it
keeps: as ordinary wasteful.
"""
import re
import time

import pytest

from sgpu.scope import config as jconfig
from sgpu.scope import select, timeseries
from sgpu.scope.config import Thresholds
from sgpu.scope.policy import UnitVerdict
from sgpu.scope.slurm import JobRecord
from sgpu.sweep import allocation, sweep
from sgpu.sweep.scheduler import JobNow

STEP = 60

UUID = "GPU-a"


class _Prometheus:
    sampling_period = STEP

    def __init__(self, cpu):
        self.cpu = cpu

    def query(self, query, at, timeout=None):
        if query.startswith("max_over_time(cgroup_cpus{"):
            return [{"metric": {"host": "n1", "jobid": "100"}, "value": [at, "4"]}]
        return []

    def query_range(self, query, start, end, step, timeout=None):
        stamps = range(start, end + 1, step)
        timed = query.startswith("timestamp(")
        if query.startswith(("rate(cgroup_cpu_total_seconds{",
                             "timestamp(cgroup_cpu_total_seconds{")):
            return [{"metric": {"host": "n1:9100", "instance": "exporter-%d" % index},
                     "values": [[at, str(at) if timed else reading] for at in stamps]}
                    for index, reading in enumerate(self.cpu)]
        name = re.match(r"\(*(?:timestamp\()?(\w+)\{", query).group(1)
        if name.startswith("cgroup_"):
            return []
        reading = "70" if "POWER" in name else "0"
        return [{"metric": {"uuid" if name == jconfig.gpu_join() else "UUID": UUID,
                            "instance": "a"},
                 "values": [[at, str(at) if timed else reading] for at in stamps]}]


class _Args:
    dry_run = False
    no_write = False


@pytest.fixture
def measure(monkeypatch, tmp_path):
    cfg = jconfig.Config(prometheus_url="http://prometheus.invalid:9090", sampling_period=STEP,
                         sampling_period_explicit=True, site_prom_config_path=None,
                         thresholds=Thresholds(),
                         defaults=jconfig.Defaults(workers=1, timeout=5.0))
    monkeypatch.setattr(jconfig, "_active", cfg)
    now = int(time.time())
    start = now - 4 * 3600
    record = JobRecord(jobid="100", state="RUNNING", name="train", runtime="-", nodes="1",
                       gpus=1, stats={}, start=start, end=now, duration=now - start,
                       jobid_raw="100", cluster="", user="alice", account="lab",
                       partition="gpu", gpu_model="h100", nodelist="n1")
    monkeypatch.setattr(select, "select_jobs", lambda selection, timeout: (["100"], "fake"))
    monkeypatch.setattr(select, "fetch", lambda jobids, timeout, **_kw: {"100": record})
    monkeypatch.setattr(sweep.slurm, "fetch", lambda jobids, timeout: {"100": record})
    monkeypatch.setattr(allocation, "live_jobs", lambda jobids, timeout: {
        "100": JobNow(jobid="100", states=("RUNNING",), nodelist="n1",
                      gres_detail=("gpu:h100:1(IDX:0)",))})
    monkeypatch.setattr(allocation, "configured_gpus", lambda hosts, timeout: {"n1": 1})
    monkeypatch.setattr(timeseries, "discover_gpus",
                        lambda found, client, timeout, strict=False: [
        {"uuid": UUID, "node": "n1", "minor": "0", "model": "NVIDIA H100 80GB HBM3"}])
    plan = sweep.plan_for(sweep.Settings(partitions=("gpu",), window="180m",
                                         out_dir=str(tmp_path)), _Args(), cfg)
    screened = UnitVerdict(label=sweep.WASTEFUL, key=("100",),
                           found={"user": "alice", "nodes": ["n1"]}, means={},
                           best_gpu=0.0, gpu_label=sweep.WASTEFUL)

    def run(*cpu):
        client = _Prometheus(cpu)
        monkeypatch.setattr(select, "client_from_config", lambda cfg, timeout=None: client)
        verified = sweep.verify_all([screened], "gpu", plan, {})[0]
        found = sweep.recheck({"jobid": "100", "start_s": start, "min_idle_s": 10800},
                              [sweep.WASTEFUL], plan)
        return verified, (found if isinstance(found, str) else None)

    return run


def test_one_idle_cpu_series_lets_the_job_qualify(measure):
    verified, refused = measure("0")
    assert verified["verdict"] == "wasteful" and verified["qualified"] is True
    assert refused is None


def test_one_busy_cpu_series_keeps_the_job_off_wasteful(measure):
    verified, refused = measure("3.2")
    assert verified["verdict"] != "wasteful" and verified["qualified"] is False
    assert verified["gpu_qualified"] is True
    assert "not wasteful" in refused


def test_two_cpu_series_that_agree_still_qualify(measure):
    verified, refused = measure("0", "0")
    assert verified["qualified"] is True
    assert refused is None


@pytest.mark.parametrize("cpu", [
    ("3.2", "0"), ("0", "3.2"), ("NaN", "0"), ("0", "NaN"), ("-1", "0"), ("0", "-1"),
], ids=["busy-then-idle", "idle-then-busy", "nan-then-idle", "idle-then-nan",
        "negative-then-idle", "idle-then-negative"])
def test_cpu_series_that_disagree_never_qualify_as_ordinary_wasteful(measure, cpu):
    verified, refused = measure(*cpu)
    assert verified["qualified"] is False and verified["gpu_qualified"] is True
    assert (verified["verdict"], verified["gpu_verdict"]) == ("no-data", "wasteful")
    assert verified["summary"].startswith("No verdict: every CPU% reading is invalid. ")
    assert refused == ("re-measured, its verdict is unconfirmed, every CPU% reading is invalid, "
                       "not wasteful")
