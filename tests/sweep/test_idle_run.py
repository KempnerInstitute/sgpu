import math
import time

import pytest

from sgpu.scope import config as jconfig
from sgpu.scope import job_eff, report
from sgpu.scope.config import Thresholds
from sgpu.scope.report import RenderOptions
from sgpu.sweep import kill_jobs, sweep
from sgpu.sweep.scheduler import JobNow

from .conftest import measurement

STARTED = 1_790_000_000

STEP = 60


class _Figure:
    def __init__(self, values, gpu="0", unknown=(), expected=None, offset=0):
        self.pairs = [(STARTED + offset + i * STEP, v) for i, v in enumerate(values)]
        self.limit = 2.0
        self.step = STEP
        self.key = ("100", "n1", gpu, "GPU-%s" % gpu)
        self.unit = ("n1", gpu)
        self.flags = []
        self.expected = len(values) if expected is None else expected
        self.unknown = frozenset(unknown)
        self.breaks = frozenset()


class _Fetch:
    lead = "GPU%"

    thresholds = history = None
    failed: dict[str, str] = {}
    unread: dict[str, str] = {}

    def __init__(self, *figures, span=None, metrics=("GPU%",)):
        self.figures = figures
        self.metrics = list(metrics)
        self.shown = [self.lead]
        stamps = [s for f in figures for s, _v in f.pairs]
        self.oldest = min(stamps)
        self.newest = max(stamps) if span is None else self.oldest + span

    def on(self, metric):
        return list(self.figures)


class _Held:
    nodelist = "n1"
    gpu_model = "h100"
    gpu_types = ()

    def __init__(self, start=STARTED, gpus=1):
        self.start = start
        self.gpus = gpus


def _evidence(values, start=STARTED):
    return sweep.idle_evidence(_Fetch(_Figure(values)), _Held(start))


@pytest.mark.parametrize("samples,seconds,qualifies", [
    (181, 10800, False),
    (182, 10860, False),
    (183, 10920, True),
])
def test_a_job_idle_since_it_started_needs_more_than_the_minimum_between_samples(
        samples, seconds, qualifies):
    evidence = _evidence([0.0] * samples)
    assert evidence.seconds == seconds
    assert evidence.exceeds(10800) is qualifies


@pytest.mark.parametrize("samples,required,qualifies", [
    (182, 10799, True),
    (182, 10800, False),
    (182, 10859, False),
    (183, 10859, True),
    (183, 10860, False),
])
def test_samples_scraped_up_to_a_step_early_prove_their_idle_time_less_a_step(samples, required,
                                                                               qualifies):
    evidence = _evidence([0.0] * samples)
    assert evidence.seconds == (samples - 1) * STEP
    assert evidence.exceeds(required) is qualifies


def test_idle_time_is_capped_at_how_long_the_job_has_run():
    assert _evidence([0.0] * 182, start=STARTED + 30).seconds == 10830
    assert _evidence([0.0] * 181, start=STARTED + 30).seconds == 10770


def _together(*figures):
    return sweep.idle_evidence(_Fetch(*figures), _Held(gpus=len(figures)))


@pytest.mark.parametrize("first,seconds,qualifies", [(183, 10860, False), (184, 10920, True)])
def test_the_idle_time_is_the_time_every_gpu_was_idle_together(first, seconds, qualifies):
    evidence = _together(_Figure([0.0] * first, gpu="0"),
                         _Figure([0.0] * 183, gpu="1", offset=STEP))
    assert evidence.seconds == seconds
    assert evidence.exceeds(10800) is qualifies


def test_idle_runs_that_do_not_overlap_share_no_idle_time():
    early = _Figure([0.0] * 101, gpu="0")
    late = _Figure([90.0] * 101 + [0.0] * 100, gpu="1")
    assert _together(early, late).seconds == 0


def test_runs_that_end_together_share_the_shorter_one():
    evidence = _together(_Figure([0.0] * 200, gpu="0"),
                         _Figure([90.0] * 80 + [0.0] * 120, gpu="1"))
    assert evidence.seconds == 119 * STEP


def test_samples_from_before_the_job_started_show_no_idle_time():
    evidence = _evidence([0.0] * 30, start=STARTED + 3600)
    assert evidence.seconds == 0 and not evidence.exceeds(0)


def test_an_allocation_without_a_start_time_leaves_idle_time_unknown():
    evidence = _evidence([0.0] * 300, start=None)
    assert evidence.seconds is None
    assert "no start time" in evidence.problem


def test_a_figure_without_an_idle_cutoff_cannot_time_idleness():
    figure = _Figure([0.0] * 200)
    figure.limit = None
    evidence = sweep.idle_evidence(_Fetch(figure), _Held())
    assert evidence.seconds is None
    assert evidence.problem == "GPU% has no samples to time idleness from"


def test_an_invalid_newest_reading_leaves_idle_time_unknown():
    figure = _Figure([0.0] * 200, unknown={STARTED + 200 * STEP})
    evidence = sweep.idle_evidence(_Fetch(figure), _Held())
    assert evidence.seconds is None
    assert evidence.problem == "the newest GPU% sample on n1:0 is not a valid reading"


def test_an_unknown_reading_at_an_idle_stamp_ends_the_run():
    figure = _Figure([0.0] * 200, unknown={STARTED + 50 * STEP})
    assert sweep.idle_evidence(_Fetch(figure), _Held()).seconds == 148 * STEP


def test_an_unknown_reading_at_the_newest_idle_stamp_leaves_idle_time_unknown():
    figure = _Figure([0.0] * 200, unknown={STARTED + 199 * STEP})
    evidence = sweep.idle_evidence(_Fetch(figure), _Held())
    assert evidence.seconds is None
    assert evidence.problem == "the newest GPU% sample on n1:0 is not a valid reading"


def test_a_busy_reading_outranks_an_unknown_one_at_the_same_stamp():
    figure = _Figure([0.0] * 199 + [90.0], unknown={STARTED + 199 * STEP})
    assert sweep.idle_evidence(_Fetch(figure), _Held()).seconds == 0


def _led_by(lead, metrics):
    fetch = _Fetch(_Figure([0.0] * 200), metrics=metrics)
    fetch.lead, fetch.shown = lead, [lead]
    return sweep.idle_evidence(fetch, _Held())


def test_a_later_metric_cannot_stand_in_for_a_requested_one_without_a_valid_sample():
    evidence = _led_by("SM_ACT%", ("GPU%", "SM_ACT%"))
    assert evidence.seconds is None
    assert evidence.problem == "GPU% has no valid sample, so SM_ACT% cannot stand in for it"


@pytest.mark.parametrize("lead,metrics", [
    ("SM_ACT%", ("SM_ACT%",)),
    ("GPU%", ("GPU%", "SM_ACT%", "CPU%")),
])
def test_the_lead_stands_when_nothing_ahead_of_it_was_asked_for_and_lost(lead, metrics):
    assert _led_by(lead, metrics).seconds == 199 * STEP


def test_more_samples_than_the_cadence_has_room_for_are_refused():
    evidence = sweep.idle_evidence(_Fetch(_Figure([0.0] * 200, expected=150)), _Held())
    assert evidence.seconds is None
    assert "has 200 samples where its 60s cadence has room for 150" in evidence.problem


def test_a_run_longer_than_the_fetch_is_refused():
    evidence = sweep.idle_evidence(_Fetch(_Figure([0.0] * 200), span=600), _Held())
    assert evidence.seconds is None
    assert "reads 11940s idle in a 600s fetch" in evidence.problem


def _rows(cells):
    """CSV rows a step apart; ``None`` leaves no row at that stamp, as a lost scrape does."""
    rows = []
    for index, cell in enumerate(cells):
        if cell is not None:
            gpu, power = cell
            rows.append({"JOBID": "100", "USER": "alice", "EPOCH": str(STARTED + index * STEP),
                         "NODE": "n1", "GPU": "0", "MODEL": "NVIDIA H100 80GB HBM3",
                         "UUID": "GPU-0", "GPU%": gpu, "POWER_W": power})
    return rows


IDLE = ("0", "70")

INVALID = ("nan", "")


def _figures(cells, step=STEP):
    rows = _rows(cells)
    end = max(int(row["EPOCH"]) for row in rows) + 30
    return report.verify_figures(rows, ["GPU%", "POWER_W"],
                                 RenderOptions(thresholds=Thresholds(), window=10800),
                                 window_end=end, step=step)


@pytest.mark.parametrize("lost", [INVALID, None])
@pytest.mark.parametrize("phase", [0, 1])
def test_every_other_scrape_lost_never_reads_as_a_slower_scrape(lost, phase):
    data = _figures([lost if i % 2 == phase else IDLE for i in range(241)])
    figure = data.on("GPU%")[0]
    assert figure.step == STEP and figure.missing >= 119
    assert not sweep.idle_evidence(data, _Held()).exceeds(STEP)


@pytest.mark.parametrize("phase", [0, 1, 2])
def test_one_scrape_in_three_lost_never_reads_as_a_slower_scrape(phase):
    data = _figures([None if i % 3 == phase else IDLE for i in range(271)])
    figure = data.on("GPU%")[0]
    assert figure.step == STEP
    assert not sweep.idle_evidence(data, _Held()).exceeds(STEP)


@pytest.mark.parametrize("tail,reason", [
    (1, "not a valid reading"),
    (3, "not a valid reading"),
    (4, "stale"),
])
def test_invalid_newest_readings_leave_the_idle_time_unknown(tail, reason):
    data = _figures([IDLE] * (200 - tail) + [INVALID] * tail)
    evidence = sweep.idle_evidence(data, _Held())
    assert evidence.seconds is None and reason in evidence.problem


def test_a_whole_run_of_valid_readings_still_counts_in_full():
    data = _figures([IDLE] * 183)
    assert sweep.idle_evidence(data, _Held()).seconds == 182 * STEP


def _config(period=STEP):
    return jconfig.Config(prometheus_url=None, sampling_period=period,
                          sampling_period_explicit=False, site_prom_config_path=None,
                          thresholds=Thresholds(),
                          defaults=jconfig.Defaults(workers=1, timeout=5.0))


def _fetching(seen, stamps):
    def measure(request, cfg, timeout, workers, specs, step, *, window, **fetch):
        seen.update(jobids=request.jobids, step=step, window=window)
        return measurement([{"JOBID": "100", "USER": "alice", "EPOCH": stamp, "TIME": "t",
                             "NODE": "n1", "GPU": "0", "MODEL": "NVIDIA H100 80GB HBM3",
                             "GPU%": 0.0} for stamp in stamps],
                           {"100": job_eff.JobRuntime(4 * 3600, True)})

    return measure


@pytest.mark.parametrize("window,min_idle,fetched", [
    (10800, 10800, 10980),
    (10800, 7200, 10980),
    (7200, 10800, 10980),
    (3600, 0, 3780),
])
def test_the_verify_fetch_reaches_three_scrapes_past_the_idle_minimum(monkeypatch, window,
                                                                    min_idle, fetched):
    seen = {}
    monkeypatch.setattr(sweep, "measure_timeseries",
                        _fetching(seen, range(STARTED, STARTED + 3600, STEP)))
    monkeypatch.setattr(sweep.jconfig, "resolve_prometheus",
                        lambda cfg: ("http://prometheus.invalid:9090", STEP))
    found = sweep.verdict_for("100", _config(), [], sweep.Stage(window=window), 1, 5.0,
                              min_idle)
    assert seen == {"jobids": ["100"], "step": STEP, "window": fetched}
    assert found[2].window == window


def test_the_fetch_uses_the_interval_the_client_resolves(monkeypatch):
    seen = {}
    monkeypatch.setattr(sweep, "measure_timeseries", _fetching(seen, []))
    monkeypatch.setattr(sweep.jconfig, "resolve_prometheus",
                        lambda cfg: ("http://prometheus.invalid:9090", 30))
    sweep.verdict_for("100", _config(period=STEP), [], sweep.Stage(window=10800), 1, 5.0,
                      10800)
    assert (seen["step"], seen["window"]) == (30, 10890)


def test_without_an_endpoint_the_configured_interval_shapes_the_fetch(monkeypatch):
    seen = {}
    monkeypatch.setattr(sweep, "measure_timeseries", _fetching(seen, []))
    sweep.verdict_for("100", _config(period=45), [], sweep.Stage(window=10800), 1, 5.0,
                      10800)
    assert (seen["step"], seen["window"]) == (45, 10935)


def test_a_fetch_that_returns_nothing_is_no_verdict(monkeypatch):
    seen = {}
    monkeypatch.setattr(sweep, "measure_timeseries", _fetching(seen, []))
    monkeypatch.setattr(sweep.jconfig, "resolve_prometheus",
                        lambda cfg: ("http://prometheus.invalid:9090", STEP))
    assert sweep.verdict_for("100", _config(), [], sweep.Stage(window=10800), 1, 5.0,
                             10800) is None


@pytest.mark.parametrize("verify", [False, True])
def test_only_the_verifying_stage_tells_cards_apart_by_uuid(verify):
    stage = sweep._options(_config(), 10800, verify)
    assert (stage.window, stage.uuids) == (10800, verify)
    assert [spec.header for spec in stage.host_specs] == ["CPU%", "MEM%"]


DAY = 86400


def _a_day_idle_with_recent_cpu_work(seen, now):
    """A day and two scrapes of an idle GPU, its CPUs at 10% in only the last three hours."""
    def measure(request, cfg, timeout, workers, specs, step, *, window, **fetch):
        seen.update(window=window)
        newest = now - 30
        return measurement([{"JOBID": "100", "USER": "alice", "EPOCH": stamp, "TIME": "t",
                             "NODE": "n1", "GPU": "0", "MODEL": "NVIDIA H100 80GB HBM3",
                             "UUID": "GPU-0", "GPU%": 0.0,
                             "CPU%": 10.0 if stamp >= newest - 10800 else 0.0}
                            for stamp in range(newest - DAY - 2 * STEP, newest + 1, STEP)],
                           {"100": job_eff.JobRuntime(30 * 3600, True)})

    return measure


def _measuring(monkeypatch, now):
    seen = {}
    monkeypatch.setattr(sweep, "measure_timeseries",
                        _a_day_idle_with_recent_cpu_work(seen, now))
    monkeypatch.setattr(sweep.jconfig, "resolve_prometheus",
                        lambda cfg: ("http://prometheus.invalid:9090", STEP))
    return seen


def test_the_verdict_is_judged_on_the_window_and_the_idle_run_on_the_whole_fetch(monkeypatch):
    now = int(time.time())
    seen = _measuring(monkeypatch, now)
    verdict, _lines, data = sweep.verdict_for(
        "100", _config(), [], sweep.Stage(window=10800, thresholds=Thresholds()), 1, 5.0,
        DAY)
    assert seen["window"] == DAY + 3 * STEP
    assert verdict.judged["CPU%"] == 10.0
    assert verdict.name != "wasteful" and verdict.gpu_name == "wasteful"
    gpu = data.on("GPU%")[0]
    assert (len(gpu.pairs), gpu.expected, data.window) == (181, 181, 10800)
    assert len(data.history.on("GPU%")[0].pairs) == DAY // STEP + 3
    assert sweep.idle_evidence(data, _Held(start=now - 30 * 3600)).seconds == DAY + 2 * STEP


class _Args:
    dry_run = False
    no_write = False


def test_recent_cpu_work_keeps_a_day_idle_job_from_being_canceled_as_wasteful(monkeypatch,
                                                                            tmp_path):
    now = int(time.time())
    _measuring(monkeypatch, now)
    held = _Held(start=now - 30 * 3600)
    monkeypatch.setattr(sweep.slurm, "fetch", lambda jobids, timeout: {"100": held})
    monkeypatch.setattr(sweep.allocation, "live_jobs", lambda jobids, timeout: None)
    plan = sweep.plan_for(sweep.Settings(partitions=("gpu",), window="180m", min_idle="24h",
                                         out_dir=str(tmp_path)), _Args(), _config())
    reason = sweep.recheck({"jobid": "100", "start_s": held.start, "min_idle_s": DAY},
                           ["wasteful"], plan)
    assert reason.startswith("re-measured, its verdict is ")
    assert reason.endswith(", not wasteful")


VOTING_GPU = ("GPU%", "SM_ACT%", "TENSOR%", "DRAM%")

FOUR_CARDS = (("n1", "0"), ("n1", "1"), ("n1", "2"), ("n1", "3"))

TWO_NODES = (("n1", "0"), ("n2", "0"))


def _card_row(stamp, node, gpu, cells):
    return {"JOBID": "100", "USER": "alice", "EPOCH": stamp, "TIME": "t", "NODE": node,
            "GPU": gpu, "MODEL": "NVIDIA H100 80GB HBM3", "UUID": "GPU-%s-%s" % (node, gpu),
            **cells}


def _measured(now, reading, cards, cpu):
    """Job 100 on ``cards``, each a node and a GPU, 184 scrapes a step apart up to half a step
    ago. ``reading(metric, gpu, age)`` is each voting GPU metric's cell on card ``gpu`` at the
    scrape ``age`` steps before the newest, and ``cpu(node)`` each node's CPU%."""
    def measure(request, cfg, timeout, workers, specs, step, *, window, **fetch):
        newest = now - 30
        return measurement([_card_row(newest - age * STEP, node, gpu,
                                      {"CPU%": cpu(node),
                                       **{m: reading(m, gpu, age) for m in VOTING_GPU}})
                            for age in range(183, -1, -1) for node, gpu in cards],
                           {"100": job_eff.JobRuntime(4 * 3600, True)})

    return measure


def _judged(monkeypatch, tmp_path, reading, cards=FOUR_CARDS, cpu=lambda node: 0.0,
            labels=("wasteful",)):
    """The verdict and idle evidence of job 100 on ``cards``, as the sweep measures them, and
    what the kill stage's re-measurement for ``labels`` makes of it: why it refuses, or its
    Evidence."""
    now = int(time.time())
    nodes = sorted({node for node, _gpu in cards})
    placed = {node: [gpu for there, gpu in cards if there == node] for node in nodes}
    held = _Held(start=now - 4 * 3600, gpus=len(cards))
    held.nodelist = ",".join(nodes)
    held.gpus_by_node = {node: len(gpus) for node, gpus in placed.items()}
    monkeypatch.setattr(sweep, "measure_timeseries", _measured(now, reading, cards, cpu))
    monkeypatch.setattr(sweep.jconfig, "resolve_prometheus",
                        lambda cfg: ("http://prometheus.invalid:9090", STEP))
    monkeypatch.setattr(sweep, "allocations_for", lambda jobids, plan: {"100": held})
    monkeypatch.setattr(sweep.allocation, "live_jobs", lambda jobids, timeout: {
        "100": JobNow(jobid="100", states=("RUNNING",), nodelist=held.nodelist,
                      gres_detail=tuple("gpu:h100:%d(IDX:%s)" % (len(gpus), ",".join(gpus))
                                        for gpus in placed.values()))})
    monkeypatch.setattr(kill_jobs, "kill_settings", lambda partition="": (
        kill_jobs.KillSettings(gres_in_minor_order=nodes)))
    plan = sweep.plan_for(sweep.Settings(partitions=("gpu",), window="180m",
                                         out_dir=str(tmp_path)), _Args(), _config())
    verdict, _lines, data = sweep.verdict_for("100", plan.cfg, plan.specs, plan.verify_options,
                                              1, 5.0, 10800)
    rechecked = sweep.recheck({"jobid": "100", "start_s": held.start, "min_idle_s": 10800},
                              list(labels), plan)
    return verdict, sweep.idle_evidence(data, held), rechecked


def _only(metric, gpu, value, age=None):
    """Every cell idle but ``metric`` on card ``gpu``: ``value`` at every scrape, or only at the
    one ``age`` steps before the newest."""
    return lambda m, g, a: value if (m, g) == (metric, gpu) and age in (None, a) else 0.0


@pytest.mark.parametrize("metric", VOTING_GPU)
def test_one_card_busy_in_any_voting_metric_is_not_averaged_away(monkeypatch, tmp_path,
                                                                 metric):
    verdict, evidence, rechecked = _judged(monkeypatch, tmp_path, _only(metric, "3", 7.0))
    assert (verdict.name, verdict.gpu_name, verdict.judged[metric]) == (
        "wasteful", "wasteful", 1.75)
    assert evidence == sweep.IdleEvidence(0, skew=STEP)
    assert rechecked == "re-measured, it is not idle for more than 3h00m: idle 0s"


def test_a_job_idle_on_every_card_in_every_voting_metric_still_qualifies(monkeypatch,
                                                                        tmp_path):
    verdict, evidence, rechecked = _judged(monkeypatch, tmp_path, lambda m, g, a: 0.0)
    assert (verdict.name, verdict.gpu_name) == ("wasteful", "wasteful")
    assert evidence == sweep.IdleEvidence(183 * STEP, skew=STEP)
    assert isinstance(rechecked, sweep.Evidence)


def test_activity_in_a_later_voting_metric_on_one_card_restarts_the_idle_run(monkeypatch,
                                                                            tmp_path):
    _verdict, evidence, rechecked = _judged(monkeypatch, tmp_path,
                                            _only("SM_ACT%", "2", 7.0, age=100))
    assert evidence == sweep.IdleEvidence(99 * STEP, skew=STEP)
    assert rechecked == "re-measured, it is not idle for more than 3h00m: idle 1h39m"


def test_a_voting_metric_with_no_valid_sample_on_one_card_leaves_the_idle_time_unknown(
        monkeypatch, tmp_path):
    _verdict, evidence, _rechecked = _judged(monkeypatch, tmp_path,
                                             _only("SM_ACT%", "3", None))
    assert evidence == sweep.IdleEvidence(
        None, "SM_ACT% has no valid sample on n1:3, so activity there cannot be ruled out")


ONE_CARD = (("n1", "0"),)

CARD_COUNTS = pytest.mark.parametrize("cards", [ONE_CARD, FOUR_CARDS],
                                      ids=["one-card", "four-cards"])


def _invalid_or_absent(metric, invalid_on):
    """Every cell idle but ``metric``: NaN on the cards of ``invalid_on``, None on the rest."""
    return lambda m, g, a: (math.nan if g in invalid_on else None) if m == metric else 0.0


@CARD_COUNTS
@pytest.mark.parametrize("metric", VOTING_GPU[1:])
def test_a_later_voting_metric_with_no_valid_reading_on_any_card_leaves_the_idle_time_unknown(
        monkeypatch, tmp_path, metric, cards):
    verdict, evidence, rechecked = _judged(
        monkeypatch, tmp_path, _invalid_or_absent(metric, {gpu for _node, gpu in cards}),
        cards=cards)
    unknown = ("every %s reading is invalid, so activity on the job's GPUs cannot be ruled out"
               % metric)
    assert (verdict.name, verdict.gpu_name) == ("no-data", "no-data")
    assert verdict.failed == verdict.gpu_failed == ["every %s reading is invalid" % metric]
    assert evidence == sweep.IdleEvidence(None, unknown)
    assert rechecked == "re-measured, it is not idle for more than 3h00m: %s" % unknown


def test_a_voting_metric_invalid_on_one_card_and_absent_on_the_rest_is_unknown(monkeypatch,
                                                                               tmp_path):
    verdict, evidence, rechecked = _judged(monkeypatch, tmp_path,
                                           _invalid_or_absent("SM_ACT%", {"3"}))
    unknown = "every SM_ACT% reading is invalid, so activity on the job's GPUs cannot be ruled out"
    assert (verdict.name, verdict.gpu_name) == ("no-data", "no-data")
    assert evidence == sweep.IdleEvidence(None, unknown)
    assert rechecked == "re-measured, it is not idle for more than 3h00m: %s" % unknown


@CARD_COUNTS
@pytest.mark.parametrize("metric", VOTING_GPU[1:])
def test_a_later_voting_metric_absent_on_every_card_leaves_the_lead_to_judge_alone(
        monkeypatch, tmp_path, metric, cards):
    verdict, evidence, rechecked = _judged(monkeypatch, tmp_path,
                                           _invalid_or_absent(metric, set()), cards=cards)
    assert (verdict.name, verdict.gpu_name) == ("wasteful", "wasteful")
    assert evidence == sweep.IdleEvidence(183 * STEP, skew=STEP)
    assert isinstance(rechecked, sweep.Evidence)


def test_an_invalid_newest_reading_of_a_later_voting_metric_leaves_the_idle_time_unknown(
        monkeypatch, tmp_path):
    _verdict, evidence, _rechecked = _judged(monkeypatch, tmp_path,
                                             _only("TENSOR%", "1", "nan", age=0))
    assert evidence == sweep.IdleEvidence(
        None, "the newest TENSOR% sample on n1:1 is not a valid reading")


def _cpu_on_n2(node):
    return 8.0 if node == "n2" else 0.0


@pytest.mark.parametrize("cpu,labels,name,said", [
    (_cpu_on_n2, "wasteful", "inefficient",
     "re-measured, its verdict is inefficient, not wasteful"),
    (_cpu_on_n2, "gpu-wasteful", "inefficient", None),
    (lambda node: 0.0, "wasteful", "wasteful", None),
], ids=["busy-node-wasteful", "busy-node-gpu-wasteful", "idle-nodes"])
def test_one_node_of_two_with_busy_cpus_keeps_the_job_out_of_wasteful(monkeypatch, tmp_path,
                                                                      cpu, labels, name,
                                                                      said):
    """CPU% at 8 on one node and 0 on the other pools to 4, under the 5% edge."""
    verdict, evidence, rechecked = _judged(monkeypatch, tmp_path, lambda m, g, a: 0.0,
                                           cards=TWO_NODES, cpu=cpu, labels=(labels,))
    assert (verdict.name, verdict.gpu_name, verdict.judged["CPU%"]) == (
        name, "wasteful", max(cpu("n1"), cpu("n2")))
    assert evidence == sweep.IdleEvidence(183 * STEP, skew=STEP)
    assert (rechecked if isinstance(rechecked, str) else None) == said


def test_a_busy_card_leaves_the_idle_card_its_own_run():
    evidence = _together(_Figure([0.0] * 199 + [90.0], gpu="0"), _Figure([0.0] * 200, gpu="1"))
    assert evidence.seconds == 0
    assert [(c.unit, c.seconds) for c in evidence.cards] == [(("n1", "0"), 0),
                                                             (("n1", "1"), 199 * STEP)]
    assert evidence.idle_units(10800) == (("n1", "1"),)


def test_cards_idle_at_different_times_each_keep_their_own_run():
    evidence = _together(_Figure([0.0] * 150 + [90.0] * 50, gpu="0"),
                         _Figure([90.0] * 150 + [0.0] * 50, gpu="1"))
    assert evidence.seconds == 0
    assert [(c.unit, c.seconds, c.skew) for c in evidence.cards] == [
        (("n1", "0"), 0, STEP), (("n1", "1"), 49 * STEP, STEP)]


def test_an_unknown_newest_reading_on_one_card_leaves_that_card_unknown():
    evidence = _together(_Figure([0.0] * 200, gpu="0", unknown={STARTED + 199 * STEP}),
                         _Figure([0.0] * 200, gpu="1"))
    problem = "the newest GPU% sample on n1:0 is not a valid reading"
    assert evidence.seconds is None and evidence.problem == problem
    assert evidence.cards == (sweep.CardIdle(("n1", "0"), None, problem),
                              sweep.CardIdle(("n1", "1"), 199 * STEP, skew=STEP))
    assert evidence.idle_units(10800) == (("n1", "1"),)


class _TwoMetrics(_Fetch):
    def __init__(self, lead, other):
        super().__init__(lead, other, metrics=("GPU%", "SM_ACT%"))
        self.shown = ["GPU%", "SM_ACT%"]
        self.by = {"GPU%": [lead], "SM_ACT%": [other]}

    def on(self, metric):
        return self.by[metric]


def test_a_card_idle_in_two_metrics_runs_over_their_overlap():
    fetch = _TwoMetrics(_Figure([0.0] * 200), _Figure([90.0] * 120 + [0.0] * 80))
    evidence = sweep.idle_evidence(fetch, _Held())
    assert evidence.cards == (sweep.CardIdle(("n1", "0"), 79 * STEP, skew=STEP),)


def test_a_refusal_for_the_whole_job_names_no_card():
    stale = _Figure([0.0] * 200)
    stale.flags = [job_eff.STALE]
    assert sweep.idle_evidence(_Fetch(stale), _Held()).cards == ()
    mismatched = sweep.idle_evidence(_Fetch(_Figure([0.0] * 200, gpu="0"),
                                            _Figure([0.0] * 200, gpu="1")), _Held(gpus=1))
    assert mismatched.seconds is None and mismatched.cards == ()


def test_a_job_that_qualifies_names_every_card():
    evidence = _together(_Figure([0.0] * 200, gpu="0"), _Figure([0.0] * 200, gpu="1"))
    assert evidence.exceeds(10800)
    assert evidence.idle_units(10800) == (("n1", "0"), ("n1", "1"))
