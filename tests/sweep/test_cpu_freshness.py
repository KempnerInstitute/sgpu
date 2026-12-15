"""A job's verification and re-measurement when its CPU exporter stopped or lost scrapes.

Range queries are answered by the rules of :mod:`tests.sweep.fake_ranges`, the rules a stopped
exporter exposes, with windows open at their start unless a test closes them. Every reading
is idle: the GPU at 0% and 70 W, the CPU counter flat, so only the CPU series decides between
wasteful and gpu-wasteful. The GPU and its job join, which names the card by ``uuid``, are
scraped 43 seconds before every step up to now; the CPU counter only until ``stopped`` seconds
ago, or only at ``cpu_ages``.
"""
import time

import pytest

from sgpu.scope import config as jconfig
from sgpu.scope import cpu, select, timeseries
from sgpu.scope.config import Thresholds
from sgpu.scope.policy import UnitVerdict
from sgpu.scope.slurm import JobRecord
from sgpu.sweep import allocation, sweep
from sgpu.sweep.scheduler import JobNow
from tests.sweep.fake_ranges import Ranges

STEP = 60

UUID = "GPU-a"

WINDOWS = pytest.mark.parametrize("closed", [False, True], ids=["open", "closed"])


class _Prometheus:
    sampling_period = STEP

    def __init__(self, gpu, cpu_scrapes, closed=False):
        self.gpu = [(stamp, "scraped") for stamp in gpu]
        self.cpu = [(stamp, "scraped") for stamp in cpu_scrapes]
        self.ranges = Ranges(self._raw, closed)

    def _raw(self, name):
        return self.cpu if name.startswith("cgroup_") else self.gpu

    def query(self, query, at, timeout=None):
        if query.startswith("max_over_time(cgroup_cpus{"):
            return [{"metric": {"host": "n1", "jobid": "100"}, "value": [at, "4"]}]
        return []

    def query_range(self, query, start, end, step, timeout=None):
        name = self.ranges.name(query)
        if name.startswith("cgroup_"):
            labels = {"host": "n1:9100", "instance": "exporter"}
            reading = "0"
        else:
            labels = {"uuid" if name == jconfig.gpu_join() else "UUID": UUID, "instance": "a"}
            reading = "70" if "POWER" in name else "0"
        if self.ranges.asks_scrape_time(query):
            values = [[at, str(when)] for at in range(start, end + 1, step)
                      if (when := self.ranges.scrape_time(query, at)) is not None]
        else:
            values = [[at, reading] for at in range(start, end + 1, step)
                      if self.ranges.answers(query, at)]
        return [{"metric": labels, "values": values}] if values else []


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
    scrapes = range(start - 600 + 17, now + 1, STEP)

    def run(stopped=0, cpu_ages=None, closed=False):
        counter = ([stamp for stamp in scrapes if now - stamp > stopped] if cpu_ages is None
                   else sorted(now - ago for ago in cpu_ages))
        client = _Prometheus(list(scrapes), counter, closed)
        monkeypatch.setattr(select, "client_from_config", lambda cfg, timeout=None: client)
        verified = sweep.verify_all([screened], "gpu", plan, {})[0]
        observed = {"jobid": "100", "start_s": start, "min_idle_s": 10800}
        found = sweep.recheck(observed, [sweep.WASTEFUL], plan)

        def newest_cpu(fresh):
            query = cpu.catalog().spec_by_key["cpu"].query("100", STEP, STEP, fresh)
            return now - max(at for at, _v in client.query_range(query, start, now, STEP)[0]
                             ["values"])

        def scraped_ago(labels):
            return now - sweep.recheck(observed, labels, plan).scraped

        return verified, (found if isinstance(found, str) else None), newest_cpu, scraped_ago

    return run


def test_a_cpu_exporter_scraped_up_to_now_lets_the_job_qualify(measure):
    verified, refused, _newest_cpu, _scraped_ago = measure(stopped=0)
    assert verified["verdict"] == "wasteful" and verified["qualified"] is True
    assert refused is None


def test_re_measured_evidence_goes_stale_with_the_cpu_series_unless_gpu_wasteful_is_acted_on(
        measure):
    verified, refused, _newest_cpu, scraped_ago = measure(stopped=2 * STEP)
    assert verified["qualified"] is True and refused is None
    assert (scraped_ago([sweep.WASTEFUL]), scraped_ago([sweep.GPU_WASTEFUL])) == (
        3 * STEP, STEP)


def test_a_rate_still_answering_after_its_counter_stopped_is_not_fresh_cpu_evidence(measure):
    verified, refused, newest_cpu, _scraped_ago = measure(stopped=300)
    assert verified["qualified"] is False and verified["gpu_qualified"] is True
    assert "CPU% not measured on every node of the job" in verified["summary"]
    assert refused == ("re-measured, its verdict is unconfirmed, CPU% not measured on every "
                       "node, not wasteful")
    assert (newest_cpu(False), newest_cpu(True)) == (180, 300)


def _cpu_row(verified):
    return next(row for row in verified["verdict_metrics"] if row["metric"] == "CPU%")


@WINDOWS
def test_a_cpu_scrape_on_a_step_boundary_counts_as_one_sample(measure, closed):
    verified, refused, _newest, _ago = measure(cpu_ages=range(0, 11000, 2 * STEP), closed=closed)
    row = _cpu_row(verified)
    assert (row["n"], row["expected"]) == (91, 181)
    assert verified["qualified"] is True and refused is None


@WINDOWS
def test_a_cpu_exporter_scraped_every_third_step_cannot_rule_out_busy_cpus(measure, closed):
    verified, refused, _newest, _ago = measure(cpu_ages=range(0, 11000, 3 * STEP), closed=closed)
    assert (_cpu_row(verified)["n"], verified["qualified"], verified["gpu_qualified"]) == (
        61, False, True)
    assert "CPU% not measured on every node of the job" in verified["summary"]
    assert refused == ("re-measured, its verdict is unconfirmed, CPU% not measured on every "
                       "node, not wasteful")
