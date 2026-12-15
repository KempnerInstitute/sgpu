"""A whole re-measurement against a fake Prometheus that keeps Prometheus's own rules.

Range queries are answered by the rules of :mod:`tests.sweep.fake_ranges`, with windows open
at their start unless a test closes them. Every card belongs to the job. The job join names
its card by ``uuid``, as the join does, and is scraped at the times of the GPU series unless
a test gives it times of its own. A busy scrape reads 99 GPU%, every other one idle. A shadow
is a second series for the same card's GPU%, scraped at the same times and answered ahead of
the first one, or after it when a test says so. A replacement is a second series for each GPU
metric of the card, under another instance label, scraped at times of its own and read as the
test's readings say.
Claims answer discovery's job query with the cards the job join names, by UUID, host and
minor number. A host, when a test gives one, is node n1's cgroup series for the job, scraped
at its own times and read as the test says from the time of each scrape, and the answers
it gives the job's host summary queries.
"""
import dataclasses
import io
import math
import pathlib
import time

import pytest

from sgpu.scope import config as jconfig
from sgpu.scope import dcgm, policy, select, timeseries
from sgpu.scope.config import Thresholds
from sgpu.scope.errors import ScopeError
from sgpu.scope.prometheus import PrometheusClient
from sgpu.scope.report import RenderOptions
from sgpu.scope.slurm import JobRecord
from sgpu.sweep import allocation, disruption, kill_jobs, records, sweep, vocabulary
from sgpu.sweep.scheduler import Cancelled, JobNow
from tests.sweep.fake_ranges import STALE, Ranges

STEP = 60

UUID = "GPU-a"

GPU_UTIL = "DCGM_FI_DEV_GPU_UTIL"

SHADOWED = GPU_UTIL

WINDOWS = pytest.mark.parametrize("closed", [False, True], ids=["open", "closed"])

SHADOW_ORDER = pytest.mark.parametrize("shadow_last", [False, True],
                                       ids=["shadow-first", "shadow-last"])


class _Prometheus:
    sampling_period = STEP

    def __init__(self, scrapes, join, shadow=None, claims=(), readings=None, closed=False,
                 busy=frozenset(), shadow_last=False, host=None, replaced=None):
        self.scrapes, self.join, self.shadow, self.claims = scrapes, join, shadow, claims
        self.readings, self.busy, self.shadow_last = readings or {}, busy, shadow_last
        self.host, self.replaced = host, replaced
        self.ranges = Ranges(self._raw, closed)
        self.later = Ranges(self._replacing, closed)
        self.asked = []

    def query(self, query, at, timeout=None):
        if self.host is not None:
            for name, answer in self.host[2].items():
                if "(%s{" % name in query:
                    return [{"metric": {"host": "n1", "jobid": "100"}, "value": [at, answer]}]
        if "timestamp(" not in query:
            return []
        return [{"metric": {"uuid": uuid, "host": host, "minor_number": minor,
                            "modelName": "NVIDIA H100 80GB HBM3"},
                 "value": [at, str(at)]} for uuid, host, minor in self.claims]

    def _on_host(self, name):
        return self.host is not None and name.startswith("cgroup_")

    def _raw(self, name):
        if self._on_host(name):
            return self.host[0]
        return self.join if name == jconfig.gpu_join() else self.scrapes

    def _replacing(self, name):
        return self.join if name == jconfig.gpu_join() else self.replaced

    def _reading(self, name, at):
        if self._on_host(name):
            return self.host[1](self.ranges.newest(name, at))
        if name == GPU_UTIL and self.ranges.newest(name, at) in self.busy:
            return "99"
        return self.readings.get(name, "70" if "POWER" in name else "0")

    def _answer(self, ranges, query, name, start, end, step):
        timed = ranges.asks_scrape_time(query)
        answer = {}
        for at in range(start, end + 1, step):
            if timed:
                when = ranges.scrape_time(query, at)
                if when is not None:
                    answer[at] = str(when)
            elif ranges.answers(query, at):
                answer[at] = self._reading(name, at)
        return answer

    def query_range(self, query, start, end, step, timeout=None):
        self.asked.append(query)
        name = self.ranges.name(query)
        timed = self.ranges.asks_scrape_time(query)
        answer = self._answer(self.ranges, query, name, start, end, step)
        if self._on_host(name):
            labels = {"host": "n1", "jobid": "100"}
        elif name == jconfig.gpu_join():
            labels = {"uuid": UUID, "instance": "a"}
        else:
            labels = {"UUID": UUID, "instance": "a"}
        found = [{"metric": labels, "values": [[at, value] for at, value in answer.items()]}]
        if self.shadow is not None and name == SHADOWED:
            reading, when = self.shadow
            found.insert(len(found) if self.shadow_last else 0,
                         {"metric": {"UUID": UUID, "instance": "b"},
                          "values": [[at, value if timed else reading]
                                     for at, value in answer.items() if when(at)]})
        if self.replaced is not None and "UUID" in labels:
            later = self._answer(self.later, query, name, start, end, step)
            found.append({"metric": {"UUID": UUID, "instance": "b"},
                          "values": [[at, value] for at, value in later.items()]})
        return [one for one in found if one["values"]]


class _Answer:
    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


class _Served(PrometheusClient):
    """The real client, ``fake`` its Prometheus behind it, but for the queries that begin with a
    key of ``answers``, which are answered with its payload, or raise it when it is an
    exception. Every query is noted in ``fake.asked``."""

    def __init__(self, fake, answers):
        super().__init__("http://prometheus.invalid:9090", STEP, 5.0)
        self.fake, self.answers = fake, answers

    def _get(self, path, params, timeout):
        query = params["query"]
        for start, payload in self.answers.items():
            if query.startswith(start):
                self.fake.asked.append(query)
                if isinstance(payload, Exception):
                    raise payload
                return _Answer(payload)
        if path.endswith("/query_range"):
            found = self.fake.query_range(query, params["start"], params["end"], params["step"])
            return _Answer({"status": "success",
                            "data": {"resultType": "matrix", "result": found}})
        found = self.fake.query(query, params["time"])
        return _Answer({"status": "success", "data": {"resultType": "vector", "result": found}})


class _Args:
    dry_run = False
    no_write = False


@dataclasses.dataclass(frozen=True)
class _Job:
    cfg: jconfig.Config
    plan: sweep.Plan
    record: JobRecord
    now: int


@pytest.fixture
def job(monkeypatch, tmp_path):
    """Job 100, running for four hours up to ``now`` on the one card of node n1, with Slurm
    faked."""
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
    return _Job(cfg, plan, record, now)


@pytest.fixture
def remeasure(monkeypatch, tmp_path, job):
    cfg, plan, record, now = job.cfg, job.plan, job.record, job.now
    start = record.start
    scrapes = range(start - 600 + 17, now + 1, STEP)

    def raw(keep, marker, stamps):
        out = []
        for stamp in stamps:
            if keep(now - stamp):
                out.append((stamp, "scraped"))
            elif marker:
                out.append((stamp, STALE))
        return out

    def run(kept=lambda ago: True, joined=None, marker=False, shadow=None, claims=(),
            index="0", readings=None, bands=None, ages=None, min_idle=10800, closed=False,
            busy=(), shadow_last=False, cpu=None, cpus=1, answered=None,
            labels=("gpu-wasteful",), join_ages=None, replaced=None, answers=None):
        shadowed = None if shadow is None else (shadow[0], lambda at: shadow[1](now - at))
        stamps = scrapes if ages is None else sorted(now - ago for ago in ages)
        join_stamps = stamps if join_ages is None else sorted(now - ago for ago in join_ages)
        host = None if cpu is None else (raw(lambda ago: True, False, stamps),
                                         lambda scraped: cpu(now - scraped),
                                         {} if answered is None else {"cgroup_cpus": answered})
        later = (None if replaced is None
                 else raw(lambda ago: True, False, sorted(now - ago for ago in replaced)))
        client = _Prometheus(raw(kept, marker, stamps), raw(joined or kept, marker, join_stamps),
                             shadowed, claims, readings, closed,
                             frozenset(now - ago for ago in busy), shadow_last, host, later)
        if cpu is not None and answered is None:
            measured = dataclasses.replace(record, stats={"nodes": {"n1": {"cpus": cpus}}})
            monkeypatch.setattr(select, "fetch", lambda jobids, timeout, **_kw: {"100": measured})
        judged = plan if bands is None else sweep.plan_for(
            sweep.Settings(partitions=("gpu",), window="180m", out_dir=str(tmp_path)), _Args(),
            dataclasses.replace(cfg, timeslice_thresholds=bands))
        served = client if answers is None else _Served(client, answers)
        monkeypatch.setattr(select, "client_from_config", lambda cfg, timeout=None: served)
        if claims:
            monkeypatch.setattr(timeseries, "discover_gpus", dcgm.discover_gpus)
        monkeypatch.setattr(allocation, "live_jobs", lambda jobids, timeout: {
            "100": JobNow(jobid="100", states=("RUNNING",), nodelist="n1",
                          gres_detail=("gpu:h100:1(IDX:%s)" % index,))})
        try:
            _verdict, _lines, data = sweep.verdict_for("100", cfg, judged.specs,
                                                       judged.verify_options, 1, 5.0, min_idle)
        except ScopeError:
            data = None
        found = sweep.recheck({"jobid": "100", "start_s": start, "min_idle_s": min_idle},
                              list(labels), judged)
        refused = found if isinstance(found, str) else None
        return sweep.idle_evidence(data, record), refused, client

    return run


def test_a_job_idle_at_every_scrape_still_qualifies(remeasure):
    evidence, refused, _client = remeasure()
    assert evidence.seconds == 183 * STEP
    assert refused is None


def test_a_job_whose_newest_scrape_has_not_arrived_yet_still_qualifies(remeasure):
    evidence, refused, _client = remeasure(kept=lambda ago: ago > STEP)
    assert evidence.seconds == 182 * STEP
    assert refused is None


def test_a_cpu_scrape_newer_than_every_gpu_scrape_counts_against_the_job(remeasure):
    evidence, refused, _client = remeasure(
        kept=lambda ago: ago > STEP, cpu=lambda ago: "0.25" if ago < STEP else "0.049",
        labels=["wasteful"])
    assert evidence.seconds == 182 * STEP
    assert refused == "re-measured, its verdict is inefficient, not wasteful"


def test_a_cpu_scrape_newer_than_every_gpu_scrape_leaves_the_gpu_idle_run_as_it_was(
        remeasure):
    evidence, refused, _client = remeasure(kept=lambda ago: ago > STEP,
                                           cpu=lambda ago: "0.019", labels=["wasteful"])
    assert evidence.seconds == 182 * STEP
    assert refused is None


UNDIVIDED = ("re-measured, its verdict is unconfirmed, CPU% not measured on every node, "
             "not wasteful")

UNREADABLE = ("re-measured, its verdict is unconfirmed, every CPU% reading is invalid, "
              "not wasteful")


@pytest.mark.parametrize("cpus,said", [(math.inf, UNREADABLE), (-math.inf, UNREADABLE),
                                       (math.nan, UNREADABLE), (0, UNDIVIDED)],
                         ids=["inf", "-inf", "nan", "zero"])
def test_a_stored_core_count_that_cannot_divide_never_reads_as_idle_cpus(remeasure, cpus,
                                                                          said):
    evidence, refused, _client = remeasure(cpu=lambda ago: "0.049", cpus=cpus,
                                           labels=["wasteful"])
    assert evidence.seconds == 183 * STEP
    assert refused == said


def test_a_core_count_from_prometheus_divides_the_cpu_readings(remeasure):
    evidence, refused, _client = remeasure(cpu=lambda ago: "0.019", answered="1",
                                           labels=["wasteful"])
    assert evidence.seconds == 183 * STEP
    assert refused is None


@pytest.mark.parametrize("answered,said", [("+Inf", UNREADABLE), ("-Inf", UNREADABLE),
                                           ("NaN", UNREADABLE), ("0", UNDIVIDED)])
def test_a_core_count_from_prometheus_that_cannot_divide_never_reads_as_idle_cpus(remeasure,
                                                                                 answered,
                                                                                 said):
    evidence, refused, _client = remeasure(cpu=lambda ago: "0.049", answered=answered,
                                           labels=["wasteful"])
    assert evidence.seconds == 183 * STEP
    assert refused == said


def _jittered(samples):
    """Idle scrapes on the step of the first sample, then a second before each later step."""
    return [(samples - 1) * STEP] + list(range((samples - 2) * STEP + 1, 0, -STEP))


@pytest.mark.parametrize("samples,min_idle,qualifies", [
    (182, 10800, False),
    (182, 10859, False),
    (183, 10859, True),
])
def test_scrapes_just_before_their_steps_prove_only_their_stamps_less_a_step(
        remeasure, samples, min_idle, qualifies):
    ages = _jittered(samples)
    evidence, refused, _client = remeasure(ages=ages, min_idle=min_idle)
    assert (len(ages), max(ages) - min(ages)) == (samples, (samples - 1) * STEP - 1)
    assert evidence.seconds == (samples - 1) * STEP
    assert evidence.exceeds(min_idle) is qualifies
    assert (refused is None) is qualifies


@WINDOWS
@pytest.mark.parametrize("samples,qualifies", [(181, False), (182, False), (183, True)])
def test_scrapes_on_their_steps_qualify_only_past_the_boundary(remeasure, samples, qualifies,
                                                                closed):
    evidence, refused, _client = remeasure(ages=[STEP * i for i in range(samples)],
                                           closed=closed)
    assert evidence.seconds == (samples - 1) * STEP
    assert evidence.exceeds(10800) is qualifies
    assert (refused is None) is qualifies


@WINDOWS
def test_every_other_scrape_missing_on_the_step_boundaries_never_qualifies(remeasure, closed):
    evidence, refused, _client = remeasure(ages=range(0, 183 * STEP, 2 * STEP), closed=closed)
    assert evidence.seconds == 0
    assert refused is not None


@WINDOWS
def test_a_job_join_missing_every_other_scrape_on_the_boundaries_never_qualifies(remeasure,
                                                                                closed):
    evidence, refused, _client = remeasure(ages=range(0, 184 * STEP, STEP), closed=closed,
                                           joined=lambda ago: ago % (2 * STEP) == 0)
    assert evidence.seconds == 0
    assert refused is not None


def _uneven(early):
    """A scrape a second before each step's stamp, every other one ``early`` seconds earlier
    still, so neighbors are a step and ``early`` seconds apart, then a step less ``early``."""
    return [STEP * i + 1 + (early if i % 2 else 0) for i in range(184)]


@WINDOWS
@pytest.mark.parametrize("early,qualifies", [(30, True), (31, False), (STEP - 2, False)])
def test_a_scrape_counts_only_within_a_step_and_a_half_of_the_one_before(remeasure, early,
                                                                         qualifies, closed):
    evidence, refused, _client = remeasure(ages=_uneven(early), closed=closed)
    assert evidence.seconds == (183 * STEP if qualifies else 0)
    assert (refused is None) is qualifies


def _after_a_gap(after):
    """Scrapes a second after each step up to one that never arrived, then ``after`` scrapes a
    second before each step up to now: the scrapes either side of the gap are 118 seconds
    apart, and the later one is the only scrape of its step."""
    return ([STEP * i + 1 for i in range(after)]
            + [STEP * (after + i) + STEP - 1 for i in range(184 - after)])


@WINDOWS
@pytest.mark.parametrize("after,busy,seconds", [(1, True, 0), (1, False, 0), (10, False, 9 * STEP)],
                         ids=["busy-now", "idle-now", "idle-since"])
def test_a_scrape_after_a_gap_keeps_its_reading_and_starts_a_new_run(remeasure, after, busy,
                                                                    seconds, closed):
    ages = _after_a_gap(after)
    evidence, refused, _client = remeasure(ages=ages, busy=ages[:1] if busy else (),
                                           closed=closed)
    assert (len(ages), max(ages)) == (184, 183 * STEP + STEP - 1)
    assert evidence.seconds == seconds
    assert refused is not None


def _before_each_step(seconds, samples=184):
    """A scrape ``seconds`` before each of the newest ``samples`` stamps of the fetch."""
    return [STEP * i + seconds for i in range(samples)]


def _handed_over(first):
    """Scrapes of the card's GPU series 59 seconds before each of the oldest 92 stamps of the
    fetch, and of the series that replaced it ``first`` seconds before each of the newest 92."""
    return ([STEP * i + STEP - 1 for i in range(92, 184)],
            [STEP * i + first for i in range(92)])


@WINDOWS
@pytest.mark.parametrize("first,gap,seconds,said", [
    (0, 119, 91 * STEP, "re-measured, it is not idle for more than 3h00m: idle 1h31m"),
    (STEP - 1, 60, 183 * STEP, None),
], ids=["gap", "continuous"])
def test_a_series_replaced_under_another_label_breaks_the_run_only_across_a_gap(
        remeasure, first, gap, seconds, said, closed):
    """The replacement's first scrape is ``gap`` seconds after the old series' last one; each
    series alone never misses a scrape."""
    old, new = _handed_over(first)
    evidence, refused, _client = remeasure(ages=old, replaced=new,
                                           join_ages=_before_each_step(1), closed=closed)
    assert (len(old) + len(new), min(old) - max(new)) == (184, gap)
    assert evidence.seconds == seconds
    assert refused == said


@WINDOWS
@pytest.mark.parametrize("metric,join", [(1, STEP - 1), (STEP - 1, 1), (0, 30), (43, 0)])
def test_a_job_join_scraped_on_a_cadence_of_its_own_still_qualifies(remeasure, metric, join,
                                                                    closed):
    evidence, refused, _client = remeasure(ages=_before_each_step(metric),
                                           join_ages=_before_each_step(join), closed=closed)
    assert evidence.seconds == 183 * STEP
    assert refused is None


@WINDOWS
@pytest.mark.parametrize("samples,qualifies", [(182, False), (183, True)])
def test_a_job_join_on_a_cadence_of_its_own_still_takes_183_samples(remeasure, samples,
                                                                    qualifies, closed):
    evidence, refused, _client = remeasure(ages=_before_each_step(1, samples),
                                           join_ages=_before_each_step(STEP - 1), closed=closed)
    assert evidence.seconds == (samples - 1) * STEP
    assert evidence.exceeds(10800) is qualifies
    assert (refused is None) is qualifies


@WINDOWS
@pytest.mark.parametrize("early,qualifies", [(30, True), (31, False)])
def test_a_job_join_scrape_counts_only_within_a_step_and_a_half_of_the_one_before(
        remeasure, early, qualifies, closed):
    evidence, refused, _client = remeasure(ages=_before_each_step(STEP - 1),
                                           join_ages=_uneven(early), closed=closed)
    assert evidence.seconds == (183 * STEP if qualifies else 0)
    assert (refused is None) is qualifies


@WINDOWS
@pytest.mark.parametrize("after,seconds", [(1, 0), (10, 9 * STEP)], ids=["now", "since"])
def test_a_job_join_scrape_after_a_gap_starts_a_new_run(remeasure, after, seconds, closed):
    """The GPU is scraped a second before each step, and the job join a second after each step
    up to one scrape that never arrived and a second before each step from then on: at two
    consecutive steps both pass every bound, yet the join's scrapes are 118 seconds apart."""
    join = _after_a_gap(after)
    evidence, refused, _client = remeasure(ages=_before_each_step(1), join_ages=join,
                                           closed=closed)
    assert join[after] - join[after - 1] == 2 * STEP - 2
    assert evidence.seconds == seconds
    assert refused is not None


def test_every_query_asks_the_metric_and_the_job_join_for_a_scrape_of_their_own(remeasure):
    _evidence, _refused, client = remeasure()
    values = [query for query in client.asked if not query.startswith("timestamp(")]
    times = [query for query in client.asked if query.startswith("timestamp(")]
    joined = [query for query in values if query.startswith("(%s{" % jconfig.gpu_join())]
    metrics = [query for query in values if query not in joined]
    fetches = [query for query in metrics if query.startswith("(%s{" % GPU_UTIL)]
    assert values and len(times) == len(values)
    assert fetches and len(joined) == len(fetches) < len(metrics)
    assert all(query.endswith(" > time() - 60) == 100") for query in joined)
    assert all(query.count("> time() - 60)") == 2 for query in metrics)
    assert sorted(times) == sorted("timestamp(%s)" % query[1:query.index(" and ")]
                                   for query in values)


@pytest.mark.parametrize("marker", [False, True])
def test_telemetry_that_stopped_minutes_ago_is_not_idle_up_to_now(remeasure, marker):
    evidence, refused, _client = remeasure(kept=lambda ago: ago > 280, marker=marker)
    assert not evidence.exceeds(10800)
    assert refused is not None


@pytest.mark.parametrize("marker", [False, True])
def test_a_gap_of_a_few_minutes_breaks_the_idle_run(remeasure, marker):
    evidence, refused, _client = remeasure(kept=lambda ago: not 5160 < ago < 5400,
                                           marker=marker)
    assert evidence.seconds < 5400
    assert refused is not None


def _gpu_by_age(job, fresh):
    """GPU% of job 100 by step age, as scope's fetch reads it, or as the sweep's does if fresh."""
    request = select.Request(mode=select.JOBIDS, jobids=["100"], average=True)
    found = select.measure_timeseries(request, job.cfg, 5.0, 1, job.plan.specs, STEP,
                                      window=4 * 3600, host_specs=None, fresh=fresh)
    return {job.now - int(row["EPOCH"]): row["GPU%"] for row in found.rows}


@pytest.mark.parametrize("marker", [False, True], ids=["no-marker", "marker"])
def test_the_ordinary_series_reads_idle_across_the_gap_the_sweep_breaks_at(remeasure, job,
                                                                            marker):
    """What `sgpu scope --verify` reads is a diagnostic, not the sweep's evidence."""
    evidence, refused, _client = remeasure(kept=lambda ago: not 5160 < ago < 5400,
                                           marker=marker)
    assert evidence.seconds < 5400 and refused is not None
    assert RenderOptions().fresh_scrapes is False
    carried = [reading for age, reading in _gpu_by_age(job, fresh=False).items()
               if 5160 < age < 5400]
    if marker:
        assert carried == []
    else:
        assert carried and all(reading == 0 for reading in carried)
    assert not any(5160 < age < 5400 for age in _gpu_by_age(job, fresh=True))


def test_the_ordinary_series_repeats_a_reading_for_five_minutes_and_no_longer(remeasure, job):
    remeasure(kept=lambda ago: not 4800 < ago < 5400)
    ages = _gpu_by_age(job, fresh=False)
    assert any(5100 < age < 5400 for age in ages)
    assert not any(4800 < age <= 5100 for age in ages)


def test_the_admin_guide_calls_scope_verify_a_diagnostic_and_names_the_rehearsal():
    root = pathlib.Path(__file__).resolve().parents[2]
    text = " ".join((root / "docs" / "sweep" / "admin.md").read_text().split())
    assert "prints the same evidence" not in text
    passage = text.split("`sgpu scope JOBID --verify --full`", 1)[1].split("### ", 1)[0]
    assert "It is a diagnostic, not the evidence that the sweep confirms a job on" in passage
    assert "no staleness marker ended the series" in passage
    assert "a missing scrape can read as an idle sample" in passage
    assert "`sgpu sweep run --sweep PARTITION --no-write`" in passage


def test_the_scope_reference_says_when_a_missing_scrape_is_a_space():
    root = pathlib.Path(__file__).resolve().parents[2]
    text = " ".join((root / "docs" / "scope" / "reference.md").read_text().split())
    assert "A space is a scrape that never arrived" not in text
    assert "A space is a cell with no sample in it" in text
    assert "so a cell whose scrapes all failed is a space" in text
    assert "repeats the last reading for up to five minutes instead" in text


def test_a_job_join_that_stopped_reporting_for_a_few_minutes_breaks_the_run(remeasure):
    evidence, refused, _client = remeasure(joined=lambda ago: not 5160 < ago < 5400)
    assert evidence.seconds < 5400
    assert refused is not None


def test_a_busy_series_beside_an_idle_one_for_the_same_card_is_never_idle(remeasure):
    evidence, refused, _client = remeasure(shadow=("99", lambda ago: True))
    assert evidence.seconds is None
    assert evidence.problem == "GPU% has no valid sample, so SM_ACT% cannot stand in for it"
    assert refused is not None


def test_a_busy_series_for_a_few_minutes_breaks_the_idle_run(remeasure):
    evidence, refused, _client = remeasure(shadow=("99", lambda ago: 5160 < ago < 5400))
    assert evidence.seconds < 5400
    assert refused is not None


@SHADOW_ORDER
def test_an_unreadable_newest_reading_beside_an_idle_one_leaves_idle_time_unknown(
        remeasure, shadow_last):
    evidence, refused, _client = remeasure(shadow=("n/a", lambda ago: ago < STEP),
                                           shadow_last=shadow_last)
    assert evidence.seconds is None
    assert evidence.problem == "the newest GPU% sample on n1:0 is not a valid reading"
    assert refused is not None


@SHADOW_ORDER
def test_an_unreadable_reading_for_a_few_minutes_breaks_the_idle_run(remeasure, shadow_last):
    evidence, refused, _client = remeasure(shadow=("n/a", lambda ago: 5160 < ago < 5400),
                                           shadow_last=shadow_last)
    assert evidence.seconds < 5400
    assert refused is not None


def test_two_series_that_agree_on_every_reading_still_qualify(remeasure):
    evidence, refused, _client = remeasure(shadow=("0", lambda ago: True))
    assert evidence.seconds == 183 * STEP
    assert refused is None


def test_a_card_the_job_join_names_once_qualifies_from_discovery_on(remeasure):
    evidence, refused, _client = remeasure(claims=[(UUID, "n1", "0")])
    assert evidence.seconds == 183 * STEP
    assert refused is None


def test_a_card_discovery_places_on_two_minors_leaves_the_job_unattributed(remeasure):
    evidence, refused, _client = remeasure(claims=[(UUID, "n1", "0"), (UUID, "n1", "1")],
                                           index="1")
    assert evidence.seconds is None
    assert refused == ("re-measuring the job before canceling failed: job 100: discovery "
                       "places card GPU-a at n1:0 and n1:1, so the job's cards cannot be "
                       "attributed")


FRACTIONAL = Thresholds(by_metric={"GPU%": {"wasteful": 2.25}})


def test_a_reading_just_over_a_fractional_cutoff_is_busy_not_rounded_under_it(remeasure):
    evidence, refused, _client = remeasure(readings={GPU_UTIL: "2.4"}, bands=FRACTIONAL)
    assert evidence.seconds == 0
    assert refused is not None


def test_a_reading_just_under_a_fractional_cutoff_is_still_idle(remeasure):
    evidence, refused, _client = remeasure(readings={GPU_UTIL: "2.2"}, bands=FRACTIONAL)
    assert evidence.seconds == 183 * STEP
    assert refused is None


def test_a_small_negative_percentage_is_unknown_not_rounded_to_a_valid_zero(remeasure):
    evidence, refused, _client = remeasure(readings={GPU_UTIL: "-0.1"})
    assert evidence.seconds is None
    assert evidence.problem == "GPU% has no valid sample, so SM_ACT% cannot stand in for it"
    assert refused is not None


BOOLEANS = pytest.mark.parametrize("reading", [False, True], ids=["false", "true"])

NO_VALID_GPU_UTIL = ("re-measured, it is not idle for more than 3h00m: GPU% has no valid "
                     "sample, so SM_ACT% cannot stand in for it")


@BOOLEANS
def test_a_boolean_reading_is_unknown_not_a_percentage(remeasure, reading):
    evidence, refused, _client = remeasure(readings={GPU_UTIL: reading})
    assert evidence.seconds is None
    assert evidence.problem == "GPU% has no valid sample, so SM_ACT% cannot stand in for it"
    assert refused == NO_VALID_GPU_UTIL


SM_ACT = "DCGM_FI_PROF_SM_ACTIVE"

TIMED_OUT = {"status": "error", "errorType": "timeout", "error": "query timed out"}

NO_SERIES = {"status": "success", "data": {"resultType": "matrix", "result": []}}

SM_ACT_FAILS = pytest.mark.parametrize("asked,query", [
    ("(%s{" % SM_ACT, "range"),
    ("timestamp(%s{" % SM_ACT, "scrape-time"),
], ids=["range", "scrape-time"])


def _swept(job):
    """Job 100's observation as the sweep's verification writes it, from a fresh fetch."""
    plan = job.plan
    verdict, lines, data = sweep.verdict_for("100", job.cfg, plan.specs, plan.verify_options, 1,
                                             5.0, 10800)
    unit = policy.UnitVerdict(sweep.WASTEFUL, ("100",), {"user": "alice"}, {}, 0.0,
                              gpu_label=sweep.WASTEFUL)
    return sweep.build_record(unit, "gpu", "R1", verdict, lines, data, window="180m",
                              alloc=job.record, evidence=sweep.idle_evidence(data, job.record),
                              min_idle=plan.min_idle)


@SM_ACT_FAILS
def test_a_voting_metric_whose_query_timed_out_never_lets_the_lead_qualify_alone(
        remeasure, job, asked, query):
    evidence, refused, _client = remeasure(answers={asked: TIMED_OUT})
    unknown = ("the SM_ACT%% %s query failed: query timed out, so activity on the job's GPUs "
               "cannot be ruled out" % query)
    assert evidence == sweep.IdleEvidence(None, unknown)
    assert refused == "re-measured, it is not idle for more than 3h00m: %s" % unknown
    observed = _swept(job)
    assert (observed["qualified"], observed["gpu_qualified"]) == (False, False)
    assert (observed["gpu_verdict"], observed["idle_evidence"]) == ("no-data", unknown)
    assert observed["summary"].startswith(
        "No verdict: the SM_ACT%% %s query failed: query timed out. A metric whose query "
        "failed is unknown, not absent" % query)


def test_a_site_without_the_profiling_metrics_still_qualifies_on_gpu_util_alone(remeasure,
                                                                                job):
    evidence, refused, _client = remeasure(answers={"(DCGM_FI_PROF_": NO_SERIES})
    assert evidence.seconds == 183 * STEP
    assert refused is None
    observed = _swept(job)
    assert (observed["gpu_qualified"], observed["gpu_verdict"]) == (True, "wasteful")
    assert {row["metric"] for row in observed["verdict_metrics"]} == {"GPU%", "POWER_W"}


@pytest.mark.parametrize("reading", ["NaN", "+Inf", "-Inf", "n/a", "-0.001"])
def test_a_voting_metric_answered_with_no_valid_reading_never_lets_the_lead_qualify_alone(
        remeasure, job, reading):
    evidence, refused, _client = remeasure(readings={SM_ACT: reading})
    unknown = ("every SM_ACT% reading is invalid, so activity on the job's GPUs cannot be "
               "ruled out")
    assert evidence == sweep.IdleEvidence(None, unknown)
    assert refused == "re-measured, it is not idle for more than 3h00m: %s" % unknown
    observed = _swept(job)
    assert (observed["qualified"], observed["gpu_qualified"]) == (False, False)
    assert (observed["verdict"], observed["gpu_verdict"]) == ("no-data", "no-data")
    assert observed["idle_evidence"] == unknown
    assert observed["summary"].startswith(
        "No verdict: every SM_ACT% reading is invalid. A metric whose query failed is unknown, "
        "not absent, as is one with no valid reading")


@SM_ACT_FAILS
def test_a_failed_query_asks_nothing_an_answered_one_does_not(remeasure, asked, query):
    _evidence, _refused, answered = remeasure()
    _evidence, _refused, failed = remeasure(answers={asked: TIMED_OUT})
    skipped = {"range": {"timestamp(%s{" % SM_ACT}, "scrape-time": set()}[query]
    assert sorted(failed.asked) == sorted(one for one in answered.asked
                                          if not one.startswith(tuple(skipped)))


def test_a_hung_prometheus_costs_one_timeout_per_measurement(remeasure):
    evidence, refused, client = remeasure(answers={"(%s{" % GPU_UTIL: TimeoutError("timed out")})
    assert evidence.seconds is None
    assert refused.startswith(
        "re-measuring the job before canceling failed: job 100: no sample arrived to judge, and "
        "the GPU% range query failed: TimeoutError: timed out; the SM_ACT% range query failed: "
        "not asked after an earlier query was lost: TimeoutError: timed out;")
    assert [query.startswith("(%s{" % GPU_UTIL) for query in client.asked] == [True, True], (
        "a query was asked after an earlier one of its measurement was lost")


def test_a_view_fetch_hands_back_the_queries_that_failed_by_job(remeasure, job):
    remeasure(answers={"%s{" % SM_ACT: TIMED_OUT})
    failed: dict = {}
    select.emit_timeseries(select.Request(mode=select.JOBIDS, jobids=["100"], average=True),
                           job.cfg, 5.0, 1, job.plan.specs, None,
                           RenderOptions(combined=True, window=10800), out=io.StringIO(),
                           failed=failed)
    assert failed == {"100": {"SM_ACT%": "the SM_ACT% range query failed: query timed out"}}


def test_a_job_join_query_that_timed_out_leaves_idle_time_unknown(remeasure):
    evidence, refused, _client = remeasure(answers={"(%s{" % jconfig.gpu_join(): TIMED_OUT})
    unknown = ("the GPU% job join query failed: query timed out, so activity on the job's GPUs "
               "cannot be ruled out")
    assert evidence == sweep.IdleEvidence(None, unknown)
    assert refused == "re-measured, it is not idle for more than 3h00m: %s" % unknown


def test_a_discovery_query_that_timed_out_refuses_the_re_measurement(remeasure):
    evidence, refused, _client = remeasure(claims=[(UUID, "n1", "0")],
                                           answers={"max_over_time(timestamp(": TIMED_OUT})
    assert evidence.seconds is None
    assert refused == ("re-measuring the job before canceling failed: job 100: GPU discovery "
                       "failed: query timed out, so its cards are unknown")


@pytest.mark.parametrize("asked,unknown", [
    ("rate(cgroup_cpu_total_seconds{", "the CPU% range query failed: query timed out"),
    ("max_over_time(cgroup_cpus{",
     "the cgroup_cpus query failed: query timed out, so CPU% is unknown"),
], ids=["series", "core-count"])
def test_a_cpu_query_that_timed_out_leaves_only_the_gpu_verdict(remeasure, asked, unknown):
    evidence, refused, _client = remeasure(cpu=lambda ago: "0.049", labels=["wasteful"],
                                           answered={"cgroup_cpus": "1"},
                                           answers={asked: TIMED_OUT})
    assert evidence.seconds == 183 * STEP
    assert refused == "re-measured, its verdict is unconfirmed, %s, not wasteful" % unknown
    _evidence, refused, _client = remeasure(cpu=lambda ago: "0.049", answered={"cgroup_cpus": "1"},
                                            answers={asked: TIMED_OUT})
    assert refused is None


class _Slurm:
    """Slurm as the kill stage asks it: job 100 running as observed, its nodes healthy. The
    clock reads ``late`` seconds on when Slurm is asked again after the re-measurement."""

    def __init__(self, job, clock, late):
        self.job = JobNow(jobid="100", states=("RUNNING",), user="alice", account="lab",
                          partition="gpu", start=job.record.start, nodes=1, nodelist="n1",
                          gpus=1, gres_detail=("gpu:h100:1(IDX:0)",))
        self.clock, self.late = clock, late
        self.asked = 0
        self.cancelled = []

    def jobs(self, jobids):
        self.asked += 1
        if self.asked == 2:
            self.clock[0] += self.late
        return {"100": self.job}

    def cancel(self, job):
        self.cancelled.append(job.target)
        return Cancelled(vocabulary.CONFIRMED, "canceled %s" % job.target)


def _decided(job, monkeypatch, late, recheck):
    clock = [job.now]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    monkeypatch.setattr(kill_jobs.disruption, "node_states",
                        lambda *a, **k: disruption.NodeStates({}, frozenset({"n1"}), True))
    slurm = _Slurm(job, clock, late)
    observed = {"run_id": "R1", "partition": "gpu", "jobid": "100", "user": "alice",
                "account": "lab", "gpu_qualified": True, "start_s": job.record.start,
                "min_idle_s": 10800, "gpus_alloc": 1, "nodes": 1}
    decided, = kill_jobs.decide([observed], execute=True, spare=[], labels=["gpu-wasteful"],
                                scheduler=slurm, recheck=recheck)
    return decided, slurm.cancelled


@pytest.mark.usefixtures("cancels_jobs")
@pytest.mark.parametrize("late,canceled", [(4 * STEP, True), (4 * STEP + 1, False)])
def test_telemetry_that_goes_stale_during_the_final_checks_cancels_nothing(remeasure, job,
                                                                          monkeypatch, late,
                                                                          canceled):
    remeasure()
    decided, cancelled = _decided(job, monkeypatch, late,
                                  lambda record, labels: sweep.recheck(record, labels, job.plan))
    assert cancelled == (["100"] if canceled else [])
    if not canceled:
        assert (decided.status, decided.outcome) == ("skipped", "skipped")
        assert decided.detail == (
            "the re-measured telemetry went stale before the job could be canceled: its newest "
            "sample may have been scraped at %s, so it was fresh only until %s, and it is %s now"
            % (records.utcnow(job.now - STEP), records.utcnow(job.now + 4 * STEP),
               records.utcnow(job.now + late)))


@pytest.mark.usefixtures("cancels_jobs")
def test_a_re_measurement_that_gives_no_evidence_cancels_nothing(job, monkeypatch):
    decided, cancelled = _decided(job, monkeypatch, 0, lambda record, labels: None)
    assert cancelled == []
    assert (decided.status, decided.detail) == ("skipped", kill_jobs.NO_EVIDENCE)


@BOOLEANS
@pytest.mark.usefixtures("cancels_jobs")
def test_a_boolean_reading_cancels_nothing(remeasure, job, monkeypatch, reading):
    remeasure(readings={GPU_UTIL: reading})
    decided, cancelled = _decided(job, monkeypatch, 0,
                                  lambda record, labels: sweep.recheck(record, labels, job.plan))
    assert cancelled == []
    assert (decided.status, decided.outcome, decided.detail) == ("skipped", "skipped",
                                                                 NO_VALID_GPU_UTIL)
