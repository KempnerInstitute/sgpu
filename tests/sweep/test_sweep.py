import json
import pathlib
import time

import pytest

from sgpu.scope import config as jconfig
from sgpu.scope import job_eff, policy, report, select
from sgpu.scope.config import Thresholds
from sgpu.scope.errors import ScopeError
from sgpu.scope.report import RenderOptions
from sgpu.sweep import health_gate, kill_jobs, sweep
from sgpu.sweep.scheduler import JobNow

from .conftest import measurement


class _Verdict:
    gpu_name = ""

    def __init__(self, name, withheld=""):
        self.name = name
        self.withheld = withheld


class _Unit:
    gpu_label = ""

    def __init__(self, label, jobid="100", user="alice"):
        self.label = label
        self.key = (jobid,)
        self.found = {"user": user}
        self.means = {"GPU%": 0.0}


IDLE_3H = 3 * 3600 + 60


def _record(label, verdict_name, withheld="", identity=None, window="180m",
            idle=IDLE_3H, min_idle=None):
    return sweep.build_record(
        _Unit(label), "kempner_h100", "2026-08-12T00:00:00Z",
        _Verdict(verdict_name, withheld) if verdict_name is not None else None,
        [], None, identity, window=window, evidence=sweep.IdleEvidence(idle),
        min_idle=min_idle)


def test_both_stages_agreeing_qualifies_a_job():
    assert _record("wasteful", "wasteful")["qualified"] is True


@pytest.mark.parametrize("label,verdict", [
    ("wasteful", "inefficient"),
    ("inefficient", "wasteful"),
    ("wasteful", "no-data"),
    ("good", "good"),
])
def test_disagreement_does_not_qualify(label, verdict):
    assert _record(label, verdict)["qualified"] is False


def test_an_observation_keeps_the_raw_id_squeue_gives_beside_the_displayed_one(monkeypatch):
    monkeypatch.setattr(sweep.running, "fetch_jobs", lambda selection, timeout: {
        4242: {"jobid": "4200_7", "user": "alice"}, 4300: {"jobid": "4300", "user": "bob"}})
    identity = sweep.identity_for("gpu", 0, None)
    assert {jobid: job["jobid_raw"] for jobid, job in identity.items()} == {
        "4200_7": "4242", "4300": "4300"}
    record = sweep.build_record(
        _Unit("wasteful", jobid="4200_7"), "gpu", "2026-08-12T00:00:00Z",
        _Verdict("wasteful"), [], None, identity["4200_7"], window="180m",
        evidence=sweep.IdleEvidence(IDLE_3H))
    assert (record["jobid"], record["jobid_raw"]) == ("4200_7", "4242")
    assert _record("wasteful", "wasteful")["jobid_raw"] == "", "squeue did not say"


def test_a_withheld_verdict_never_qualifies():
    record = _record("wasteful", "wasteful", withheld="thin")
    assert record["withheld"] == "thin"
    assert record["qualified"] is False


def test_a_verdict_withheld_for_a_young_job_never_qualifies_either():
    record = _record("wasteful", "no-data", withheld=job_eff.YOUNG)
    assert record["withheld"] == "young"
    assert record["qualified"] is False
    assert sweep.csv_verdict(record) == "not-sure"


def test_a_job_with_no_series_at_all_never_qualifies():
    record = _record("wasteful", None)
    assert record["qualified"] is False
    assert record["withheld"]


def test_identity_comes_from_squeue_and_the_user_from_the_series():
    record = _record("wasteful", "wasteful",
                     identity={"name": "train", "account": "kempner_lab"})
    assert (record["name"], record["account"]) == ("train", "kempner_lab")
    assert record["user"] == "alice"


def test_missing_identity_leaves_blanks_rather_than_failing():
    record = _record("wasteful", "wasteful", identity=None)
    assert record["name"] == "" and record["account"] == ""
    assert record["qualified"] is True


def test_the_csv_columns_are_all_present_on_every_record():
    record = _record("wasteful", "wasteful")
    for column in sweep.CSV_COLUMNS:
        assert column in record, column


def test_the_csv_says_wasteful_only_when_both_stages_confirmed_it():
    assert sweep.csv_verdict(_record("wasteful", "wasteful")) == "wasteful"


@pytest.mark.parametrize("label,verdict,withheld", [
    ("wasteful", "inefficient", ""),
    ("wasteful", "wasteful", "thin"),
    ("wasteful", None, ""),
    ("inefficient", "wasteful", ""),
])
def test_everything_unconfirmed_reads_the_same_in_the_csv(label, verdict, withheld):
    assert sweep.csv_verdict(_record(label, verdict, withheld)) == "not-sure"


def test_an_unloaded_artifact_is_kept_rather_than_overwritten(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    stale = out / "idle_gpu.jsonl"
    stale.write_text('{"previous": "run"}\n')

    sweep.write_artifacts([_full_record()], str(out), "2026-08-12T09:00:00Z", "gpu")

    orphans = list(out.glob("idle_gpu.jsonl.orphan-*"))
    assert len(orphans) == 1, "the unloaded artifact was not preserved"
    assert orphans[0].read_text() == '{"previous": "run"}\n'
    assert (out / "idle_gpu.jsonl").exists()
    assert "never loaded" in capsys.readouterr().err


def test_an_unloaded_artifact_that_cannot_be_kept_is_left_and_nothing_is_written(tmp_path,
                                                                                 replace_fails):
    out = tmp_path / "out"
    out.mkdir()
    stale = out / "idle_gpu.jsonl"
    stale.write_text('{"previous": "run"}\n')
    replace_fails(stale)

    with pytest.raises(OSError, match="idle_gpu.jsonl was never loaded and could not be kept"):
        sweep.write_artifacts([_full_record()], str(out), "2026-08-12T09:00:00Z", "gpu")

    assert stale.read_text() == '{"previous": "run"}\n'
    assert [p.name for p in out.iterdir()] == [stale.name], "nothing written, no claim left"


def test_observations_that_cannot_be_looked_up_stop_the_step_and_nothing_is_written(
        tmp_path, stat_fails):
    out = tmp_path / "out"
    out.mkdir()
    stale = out / "idle_gpu.jsonl"
    stale.write_text('{"previous": "run"}\n')
    stat_fails(stale)

    with pytest.raises(sweep.NotKept, match="idle_gpu.jsonl could not be looked up "
                                            r"\(Input/output error\), so observations there"):
        sweep.write_artifacts([_full_record()], str(out), "2026-08-12T09:00:00Z", "gpu")

    assert stale.read_text() == '{"previous": "run"}\n'
    assert [p.name for p in out.iterdir()] == [stale.name], "nothing written, no claim left"


@pytest.mark.parametrize("occupant", ["file", "directory"])
def test_an_orphan_already_of_that_name_is_never_replaced(tmp_path, capsys, occupant):
    out = tmp_path / "out"
    out.mkdir()
    stale = out / "idle_gpu.jsonl"
    stale.write_text('{"previous": "run"}\n')
    taken = pathlib.Path(sweep.settings.orphan_of(str(stale), "2026-08-12T09:00:00Z"))
    if occupant == "file":
        taken.write_text('{"earlier": "orphan"}\n')
    else:
        taken.mkdir()

    sweep.write_artifacts([_full_record()], str(out), "2026-08-12T09:00:00Z", "gpu")

    kept = pathlib.Path("%s.1" % taken)
    assert kept.read_text() == '{"previous": "run"}\n'
    if occupant == "file":
        assert taken.read_text() == '{"earlier": "orphan"}\n'
    else:
        assert taken.is_dir() and not list(taken.iterdir())
    assert str(kept) in sweep.settings.Layout(str(out)).unloaded("gpu")
    assert "kept as %s" % kept.name in capsys.readouterr().err


def test_a_loaded_artifact_is_not_treated_as_an_orphan(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "idle_gpu.jsonl.last").write_text('{"loaded": "already"}\n')
    sweep.write_artifacts([_full_record()], str(out), "2026-08-12T09:00:00Z", "gpu")
    assert not list(out.glob("*.orphan-*"))


def _full_record():
    return {"run_id": "2026-08-12T09:00:00Z", "partition": "gpu", "jobid": "1",
            "name": "n", "user": "u", "account": "a", "label": "wasteful",
            "verdict": "wasteful", "window": "180m", "withheld": "", "qualified": True,
            "summary": "s",
            "observed_at": "2026-08-12T09:00:00Z", "sweep_metrics": {"GPU%": 0.0},
            "verdict_metrics": []}


class _Args:
    dry_run = False
    no_write = False


def _cfg():
    return jconfig.Config(
        prometheus_url=None, sampling_period=60, sampling_period_explicit=False,
        site_prom_config_path=None, thresholds=Thresholds(),
        defaults=jconfig.Defaults(workers=8, timeout=60.0))


def _plan(window="180m", min_elapsed="30m"):
    chosen = sweep.Settings(partitions=("gpu",), window=window,
                            min_elapsed=min_elapsed)
    return sweep.plan_for(chosen, _Args(), _cfg())


def test_the_runtime_floor_is_the_window_the_sweep_judges():
    assert _plan(window="180m", min_elapsed="30m").min_elapsed == 10800


def test_a_configured_floor_longer_than_the_window_still_wins():
    assert _plan(window="180m", min_elapsed="4h").min_elapsed == 14400


def _fake_series(monkeypatch, runtimes, jobid="7", n=90):
    rows = [{"JOBID": jobid, "USER": "alice", "EPOCH": 1_000_000 + 60 * i, "TIME": "t",
             "NODE": "n1", "GPU": "0", "GPU%": 0.5} for i in range(n)]

    def measure(request, cfg, timeout, workers, specs, step, **fetch):
        return measurement(rows, runtimes)
    monkeypatch.setattr(sweep, "measure_timeseries", measure)


def _options(window):
    return sweep.Stage(window=window, thresholds=Thresholds())


def test_the_first_stage_does_not_label_a_job_younger_than_the_window(monkeypatch):
    _fake_series(monkeypatch, {"7": job_eff.JobRuntime(5400, True)})
    got = sweep.sweep_partition("gpu", None, [], _options(10800), 1, None, 1800)
    assert [unit.label for unit in got] == ["no-data"]


def test_the_second_stage_withholds_a_verdict_on_the_same_rule(monkeypatch):
    _fake_series(monkeypatch, {"7": job_eff.JobRuntime(5400, True)})
    verdict, _lines, _data = sweep.verdict_for("7", _cfg(), [], _options(10800),
                                               1, None)
    assert verdict.withheld == job_eff.YOUNG
    assert verdict.name == job_eff.NO_DATA


def test_an_idle_partition_is_empty_not_a_failure(monkeypatch):
    monkeypatch.setattr(sweep, "measure_timeseries", lambda *a, **k: None)
    assert sweep.sweep_partition("gpu", None, [], _options(10800), 1, None, 1800) == []


UNMEASURED = "the sweep measured none of this partition's jobs: "

REFUSED = UNMEASURED + "6 running jobs is more than [defaults] max_running_jobs (5)"

UNANSWERED = (UNMEASURED + "could not read GPU ownership from Prometheus: prometheus is not "
              "answering")


class _Unanswered:
    sampling_period = 60

    def query(self, *args, **kwargs):
        raise ConnectionError("prometheus is not answering")


def _past_the_limit(monkeypatch, tmp_path, running, args=None):
    """A plan whose partition holds ``running`` jobs against a limit of 5, and a list of the
    telemetry reads, which fail."""
    jobs = {raw: {"jobid": str(raw), "user": "alice", "node": "n1",
                  "elapsed_seconds": 20000} for raw in range(1, running + 1)}
    read = []

    def telemetry(cfg, timeout):
        read.append(running)
        raise ScopeError("Prometheus was asked")

    monkeypatch.setattr(sweep, "identities_for", lambda partition, plan: (dict(jobs), True))
    monkeypatch.setattr(select, "fetch_jobs", lambda selection, timeout: dict(jobs))
    monkeypatch.setattr(select, "client_from_config", telemetry)
    cfg = jconfig.Config(
        prometheus_url=None, sampling_period=60, sampling_period_explicit=False,
        site_prom_config_path=None, thresholds=Thresholds(),
        defaults=jconfig.Defaults(workers=8, timeout=60.0, max_running_jobs=5))
    plan = sweep.plan_for(sweep.Settings(partitions=("gpu",), window="180m",
                                         out_dir=str(tmp_path / "out")), args or _Args(), cfg)
    return plan, read


@pytest.mark.parametrize("running,refused", [(5, False), (6, True)])
def test_a_partition_past_the_running_limit_is_refused_before_any_telemetry(
        monkeypatch, tmp_path, capsys, running, refused):
    plan, read = _past_the_limit(monkeypatch, tmp_path, running)
    out = tmp_path / "out"

    assert sweep.sweep_one_partition("gpu", plan) == 1
    err = capsys.readouterr().err
    if refused:
        assert read == []
        assert ("sweep: gpu refused: 6 running jobs is more than [defaults] "
                "max_running_jobs (5), so none was measured." in err), err
    else:
        assert read == [5]
        assert "sweep: gpu failed: Prometheus was asked" in err and "refused" not in err
    assert sorted(p.name for p in out.iterdir()) == ["idle_gpu.health.json"]


@pytest.mark.parametrize("running,unanswered,reason", [
    (6, False, REFUSED),
    (3, True, UNANSWERED),
    (3, False, UNMEASURED + "Prometheus was asked"),
], ids=["too-many-jobs", "prometheus-down", "scope-error"])
def test_an_unmeasured_partition_replaces_an_older_snapshot_with_an_unhealthy_one(
        monkeypatch, tmp_path, running, unanswered, reason):
    plan, _read = _past_the_limit(monkeypatch, tmp_path, running)
    if unanswered:
        monkeypatch.setattr(select, "client_from_config", lambda cfg, timeout: _Unanswered())
    snapshot = tmp_path / "out" / "idle_gpu.health.json"
    snapshot.parent.mkdir()
    older = sweep.health_snapshot("gpu", "2026-01-01T00:00:00Z", "180m", [], {}, True)
    snapshot.write_text(json.dumps(dict(older, healthy=True, reasons=[], notes=[])))

    assert sweep.sweep_one_partition("gpu", plan) == 1
    written = json.loads(snapshot.read_text())
    assert written["run_id"] == plan.run_id, "the older run's snapshot was left in place"
    assert (written["healthy"], written["reasons"]) == (False, [reason])
    assert (written["slurm_jobs"], written["classified_jobs"]) == (running, 0)

    judged = health_gate.gate(str(snapshot))
    assert (judged["run_id"], judged["healthy"], judged["reasons"]) == (
        plan.run_id, False, [reason])
    assert kill_jobs.health_block(judged, run_id=plan.run_id) == (
        "health gate refused: " + reason)


@pytest.mark.parametrize("running", [3, 6], ids=["failed", "refused"])
def test_an_unmeasured_dry_run_writes_nothing(monkeypatch, tmp_path, running):
    class DryRun(_Args):
        dry_run = True

    plan, _read = _past_the_limit(monkeypatch, tmp_path, running, DryRun())
    assert sweep.measure_partition("gpu", plan) == (1, None, None)
    assert sweep.sweep_one_partition("gpu", plan) == 1
    assert not (tmp_path / "out").exists()


def test_the_csv_verdict_is_not_the_raw_verdict():
    record = _record("wasteful", "wasteful", withheld="thin")
    assert record["verdict"] == "wasteful"
    assert sweep.csv_verdict(record) == "not-sure"


def test_the_window_that_produced_the_verdict_rides_on_the_record():
    assert _record("wasteful", "wasteful", window="45m")["window"] == "45m"


def test_the_csv_carries_the_window_next_to_the_verdict(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    record = _record("wasteful", "wasteful", window="45m")
    sweep.write_artifacts([record], str(out), "2026-08-12T09:00:00Z", "gpu")

    header, row = (out / "idle_gpu.csv").read_text().splitlines()[:2]
    columns = header.split(",")
    assert columns[columns.index("verdict") + 1] == "window"
    assert row.split(",")[columns.index("window")] == "45m"


class _GpuUnit(_Unit):
    def __init__(self, label, gpu_label, jobid="100", user="alice"):
        super().__init__(label, jobid, user)
        self.gpu_label = gpu_label


class _GpuVerdict(_Verdict):
    def __init__(self, name, gpu_name, withheld=""):
        super().__init__(name, withheld)
        self.gpu_name = gpu_name


def _gpu_record(label, verdict_name, gpu_label, gpu_name, withheld=""):
    return sweep.build_record(
        _GpuUnit(label, gpu_label), "kempner_h100", "2026-08-12T00:00:00Z",
        _GpuVerdict(verdict_name, gpu_name, withheld), [], None, None, window="180m",
        evidence=sweep.IdleEvidence(IDLE_3H))


def test_a_job_can_be_gpu_wasteful_without_being_wasteful_overall():
    record = _gpu_record("inefficient", "inefficient", "wasteful", "wasteful")
    assert record["qualified"] is False
    assert record["gpu_qualified"] is True


def test_the_gpu_flag_needs_both_stages_to_agree_just_as_the_other_does():
    assert _gpu_record("good", "good", "wasteful", "inefficient")["gpu_qualified"] is False
    assert _gpu_record("good", "good", "inefficient", "wasteful")["gpu_qualified"] is False


def test_a_withheld_verdict_suppresses_both_flags():
    record = _gpu_record("wasteful", "wasteful", "wasteful", "wasteful", withheld="young")
    assert record["qualified"] is False
    assert record["gpu_qualified"] is False


def test_a_unit_without_a_gpu_verdict_yields_a_false_gpu_flag():
    record = _record("wasteful", "wasteful")
    assert record["gpu_qualified"] is False
    assert record["gpu_label"] == "" and record["gpu_verdict"] == ""


def test_the_csv_carries_the_gpu_verdict():
    assert "gpu_verdict" in sweep.CSV_COLUMNS
    assert sweep.gpu_csv_verdict({"gpu_qualified": True}) == "gpu-wasteful"
    assert sweep.gpu_csv_verdict({"gpu_qualified": False}) == sweep.UNCONFIRMED
    assert sweep.gpu_csv_verdict({}) == sweep.UNCONFIRMED


class _Alloc:
    timelimit_s = 259200
    timelimit = "3-00:00:00"
    cpus = 48
    mem_bytes = 512 * 1024 ** 3
    gpus = 4
    nodes = "2"


def test_a_record_carries_what_slurm_granted_when_the_lookup_answered():
    record = sweep.build_record(
        _Unit("wasteful"), "gpu", "R1", _Verdict("wasteful"), [], None, None,
        window="180m", alloc=_Alloc())
    assert record["timelimit_s"] == 259200
    assert record["timelimit"] == "3-00:00:00"
    assert record["cpus_alloc"] == 48
    assert record["mem_alloc_bytes"] == 512 * 1024 ** 3
    assert record["gpus_alloc"] == 4
    assert record["nodes"] == 2, "sacct gives NNodes as text; the store keeps an integer"


def test_a_record_with_no_allocation_lookup_is_zeros_and_not_a_raise():
    record = _record("wasteful", "wasteful")
    assert record["timelimit_s"] is None
    assert record["timelimit"] == ""
    assert (record["cpus_alloc"], record["mem_alloc_bytes"],
            record["gpus_alloc"], record["nodes"]) == (0, 0, 0, 0)


def test_a_job_idle_less_than_the_window_up_to_now_does_not_qualify():
    record = _record("wasteful", "wasteful", idle=2 * 3600 + 47 * 60)
    assert record["qualified"] is False
    assert record["idle_short"] is True
    assert record["min_idle_s"] == 3 * 3600


def test_a_job_working_at_its_newest_scrape_never_qualifies():
    assert _record("wasteful", "wasteful", idle=0)["qualified"] is False


def test_unmeasured_idle_is_not_proof_of_idleness():
    record = _record("wasteful", "wasteful", idle=None)
    assert record["qualified"] is False and record["idle_short"] is True


def test_min_idle_unset_means_the_window():
    assert _record("wasteful", "wasteful", window="60m", idle=3660)["qualified"] is True
    assert _record("wasteful", "wasteful", window="60m", idle=3600)["qualified"] is False


def test_min_idle_set_overrides_the_window():
    assert _record("wasteful", "wasteful", idle=171 * 60, min_idle="170m")["qualified"]


def test_an_idle_shortfall_suppresses_the_gpu_flag_too():
    record = sweep.build_record(
        _GpuUnit("wasteful", "wasteful"), "kempner_h100", "R1",
        _GpuVerdict("wasteful", "wasteful"), [], None, None, window="180m",
        evidence=sweep.IdleEvidence(60))
    assert record["gpu_qualified"] is False


def test_the_shortfall_is_said_in_the_summary():
    record = sweep.build_record(
        _Unit("wasteful"), "kempner_h100", "R1", _Verdict("wasteful"), [], None, None,
        window="180m", evidence=sweep.IdleEvidence(2 * 3600 + 47 * 60))
    assert "idle 2h47m up to the newest scrape, more than 3h00m required" in record["summary"]


STARTED = 1_790_000_000


class _Figure:
    def __init__(self, values, limit=2.0, step=60, node="n1", gpu="0", flags=(),
                 start=STARTED, uuid=None):
        self.pairs = [(start + i * step, v) for i, v in enumerate(values)]
        self.limit = limit
        self.step = step
        card = "GPU-%s-%s" % (node, gpu) if uuid is None else uuid
        self.key = ("100", node, gpu) + ((card,) if card else ())
        self.unit = (node, gpu)
        self.flags = list(flags)
        self.expected = len(values)
        self.unknown = self.breaks = frozenset()


class _Fetch:
    history = None
    failed: dict[str, str] = {}
    unread: dict[str, str] = {}

    def __init__(self, *figures, lead="GPU%"):
        self.figures = figures
        self.lead = lead
        self.metrics = [lead] if lead else []
        self.shown, self.thresholds = list(self.metrics), None
        stamps = [s for f in figures for s, _v in f.pairs]
        self.newest, self.oldest = max(stamps, default=0), min(stamps, default=0)

    def on(self, metric):
        return list(self.figures)


class _Held:
    def __init__(self, gpus=1, nodelist="n1", gpu_model="h100", start=STARTED,
                 by_node=None, sharing=()):
        self.gpus = gpus
        self.nodelist = nodelist
        self.gpu_model = gpu_model
        self.start = start
        self.gpus_by_node = by_node
        self.gpu_sharing = sharing


def _idle_for(seconds, step=60, **kw):
    return _Figure([0.0] * (seconds // step), step=step, **kw)


def test_the_evidence_is_the_least_idle_gpu_of_the_job():
    data = _Fetch(_Figure([0.0] * 200, gpu="0"),
                  _Figure([0.0] * 100 + [90] + [0.0] * 30, gpu="1"))
    assert sweep.idle_evidence(data, _Held(gpus=2)) == sweep.IdleEvidence(29 * 60, skew=60)


def test_activity_on_one_gpu_is_not_averaged_away_by_idle_ones():
    busy = _Figure([0.0] * 300 + [95.0], gpu="3")
    data = _Fetch(*[_Figure([0.0] * 301, gpu=str(i)) for i in range(3)], busy)
    assert sweep.idle_evidence(data, _Held(gpus=4)).seconds == 0


def test_no_figures_is_unknown_and_never_zero():
    assert sweep.idle_evidence(None, _Held()).seconds is None
    assert sweep.idle_evidence(_Fetch(lead=None), _Held()).seconds is None


def test_an_idle_metric_that_is_not_on_the_gpu_is_not_evidence():
    evidence = sweep.idle_evidence(_Fetch(_idle_for(4 * 3600), lead="CPU%"), _Held())
    assert evidence.seconds is None and "not a GPU metric" in evidence.problem


def test_a_stale_series_is_unknown_even_when_every_sample_is_idle():
    evidence = sweep.idle_evidence(
        _Fetch(_idle_for(4 * 3600, flags=[job_eff.STALE])), _Held())
    assert evidence.seconds is None and "stale" in evidence.problem


def test_an_allocated_gpu_without_a_series_makes_the_job_unknown():
    evidence = sweep.idle_evidence(_Fetch(_idle_for(4 * 3600)), _Held(gpus=2))
    assert evidence.seconds is None
    assert "covers 1 GPU(s) and the job holds 2" in evidence.problem


def test_more_series_than_allocated_gpus_is_ambiguous_attribution():
    data = _Fetch(_idle_for(4 * 3600, gpu="0"), _idle_for(4 * 3600, gpu="1"))
    assert sweep.idle_evidence(data, _Held(gpus=1)).seconds is None


def test_a_series_from_a_node_outside_the_allocation_is_refused():
    evidence = sweep.idle_evidence(_Fetch(_idle_for(4 * 3600, node="old7")),
                                   _Held(nodelist="n1"))
    assert evidence.seconds is None and "outside the job's nodes" in evidence.problem


def test_an_unknown_allocation_is_unknown_evidence():
    assert sweep.idle_evidence(_Fetch(_idle_for(4 * 3600)), None).seconds is None
    assert sweep.idle_evidence(_Fetch(_idle_for(4 * 3600)), _Held(gpus=0)).seconds is None


def test_mig_slices_are_refused():
    evidence = sweep.idle_evidence(_Fetch(_idle_for(4 * 3600)),
                                   _Held(gpu_model="nvidia_h100_80gb_hbm3_1g.10gb"))
    assert evidence.seconds is None and "MIG" in evidence.problem


def test_a_mig_slice_among_several_gpu_types_is_refused_too():
    held = _Held(gpu_model="")
    held.gpu_types = ("a100", "nvidia_a100_1g.10gb")
    evidence = sweep.idle_evidence(_Fetch(_idle_for(4 * 3600)), held)
    assert evidence.seconds is None and "MIG" in evidence.problem


def _cards(*placed):
    return _Fetch(*[_idle_for(4 * 3600, node=node, gpu=gpu) for node, gpu in placed])


def test_two_series_on_one_node_do_not_cover_a_job_on_two():
    evidence = sweep.idle_evidence(_cards(("n1", "0"), ("n1", "1")),
                                   _Held(gpus=2, nodelist="n1,n2", by_node={"n1": 1, "n2": 1}))
    assert evidence.seconds is None
    assert evidence.problem == "GPU% covers 2 GPU(s) on n1, where Slurm placed 1 of the job's"


@pytest.mark.parametrize("gpus,nodelist,placed,covered", [
    (1, "n1", [("n1", "0")], True),
    (4, "n1", [("n1", "0"), ("n1", "1"), ("n1", "2"), ("n1", "3")], True),
    (4, "n1,n2", [("n1", "0"), ("n1", "1"), ("n2", "0"), ("n2", "1")], False),
    (4, "n1,n2", [("n1", "0"), ("n1", "1"), ("n1", "2"), ("n1", "3")], False),
    (3, "n1,n2", [("n1", "0"), ("n1", "1"), ("n2", "0")], False),
], ids=["one-card", "four-on-one-node", "two-and-two", "four-and-none", "three-and-one"])
def test_without_per_node_counts_only_a_job_on_one_node_is_covered(gpus, nodelist, placed,
                                                                   covered):
    evidence = sweep.idle_evidence(_cards(*placed), _Held(gpus=gpus, nodelist=nodelist))
    assert (evidence.seconds is not None) is covered, evidence.problem


def test_a_job_on_several_nodes_without_per_node_counts_says_why():
    evidence = sweep.idle_evidence(_cards(("n1", "0"), ("n1", "1"), ("n2", "0"), ("n2", "1")),
                                   _Held(gpus=4, nodelist="n1,n2"))
    assert evidence.problem == ("Slurm gave no GPU count per node for the job's 2 nodes "
                                "(gres_detail in squeue --json), so its series cannot be "
                                "matched to each node's GPUs")


@pytest.mark.parametrize("by_node,placed,covered", [
    ({"n1": 3, "n2": 1}, [("n1", "0"), ("n1", "1"), ("n1", "2"), ("n2", "0")], True),
    ({"n1": 3, "n2": 1}, [("n1", "0"), ("n1", "1"), ("n2", "0"), ("n2", "1")], False),
    ({"n1.cluster": 2, "n2": 2}, [("n1", "0"), ("n1", "1"), ("n2", "0"), ("n2", "1")], True),
    ({"n1": 4, "n2": 0}, [("n1", "0"), ("n1", "1"), ("n1", "2"), ("n1", "3")], True),
], ids=["three-and-one", "two-and-two-against-three-and-one", "qualified-names",
        "all-on-one-node"])
def test_slurms_per_node_counts_must_match_node_by_node(by_node, placed, covered):
    evidence = sweep.idle_evidence(_cards(*placed),
                                   _Held(gpus=4, nodelist="n1,n2", by_node=by_node))
    assert (evidence.seconds is not None) is covered, evidence.problem


def test_a_node_short_of_its_slurm_count_is_named():
    evidence = sweep.idle_evidence(_cards(("n1", "0"), ("n1", "1"), ("n2", "0"), ("n2", "1")),
                                   _Held(gpus=4, nodelist="n1,n2", by_node={"n1": 3, "n2": 1}))
    assert evidence.problem == "GPU% covers 2 GPU(s) on n1, where Slurm placed 3 of the job's"


@pytest.mark.parametrize("by_node,said", [
    ({"n1": 2, "n3": 2}, "Slurm places the job's GPUs on n3, outside its node list"),
    ({"n1": 1, "n2": 1}, "Slurm places 2 GPU(s) across the job's nodes, and accounting lists 4"),
])
def test_per_node_counts_that_disagree_with_accounting_are_refused(by_node, said):
    evidence = sweep.idle_evidence(_cards(("n1", "0"), ("n1", "1"), ("n2", "0"), ("n2", "1")),
                                   _Held(gpus=4, nodelist="n1,n2", by_node=by_node))
    assert evidence.seconds is None and evidence.problem == said


@pytest.mark.parametrize("figures,said", [
    ([_idle_for(4 * 3600, uuid="")], "GPU% on n1:0 names no card UUID"),
    ([_idle_for(4 * 3600, uuid="MIG-1a2b")], "GPU% comes from MIG device MIG-1a2b"),
    ([_idle_for(4 * 3600, uuid="MIG-GPU-1a2b")], "GPU% comes from MIG device MIG-GPU-1a2b"),
    ([_idle_for(4 * 3600, uuid="GPU-a"), _idle_for(4 * 3600, uuid="GPU-b")],
     "GPU% names card n1:0 by 2 UUIDs"),
    ([_idle_for(4 * 3600, uuid="GPU-a"), _idle_for(4 * 3600, gpu="1", uuid="GPU-a")],
     "GPU% reports card GPU-a from n1:0 and n1:1"),
], ids=["no-uuid", "mig-device", "mig-instance", "two-uuids-one-card", "one-uuid-two-cards"])
def test_series_that_do_not_tell_their_cards_apart_are_refused(figures, said):
    evidence = sweep.idle_evidence(_Fetch(*figures), _Held(gpus=len(figures)))
    assert evidence.seconds is None and evidence.problem.startswith(said)


@pytest.mark.parametrize("sharing", [("shard",), ("mps",), ("mps", "shard")])
def test_a_job_sharing_gpus_is_refused(sharing):
    evidence = sweep.idle_evidence(_Fetch(_idle_for(4 * 3600)), _Held(sharing=sharing))
    assert evidence.seconds is None
    assert evidence.problem.startswith("the job shares GPUs through gres/%s" % sharing[0])


def test_a_gap_in_the_series_stops_the_idle_run_rather_than_counting_toward_it():
    before, after = [0.0] * 120, [0.0] * 60
    figure = _Figure(before + after)
    figure.pairs = ([(STARTED + 60 * i, 0.0) for i in range(120)]
                    + [(STARTED + 60 * 120 + 600 + 60 * i, 0.0) for i in range(60)])
    assert sweep.idle_evidence(_Fetch(figure), _Held()).seconds == 59 * 60


@pytest.mark.parametrize("seconds,qualifies", [
    (10800 - 60, False),
    (10800, False),
    (10800 + 60, True),
])
def test_the_three_hour_policy_is_strictly_more_than_10800_seconds(seconds, qualifies):
    record = _record("wasteful", "wasteful", idle=seconds, min_idle="3h")
    assert record["min_idle_s"] == 10800
    assert record["qualified"] is qualifies


def test_the_boundary_holds_through_the_measured_series_too():
    for samples, qualifies in ((181, False), (182, False), (183, True)):
        evidence = sweep.idle_evidence(_Fetch(_Figure([0.0] * samples)), _Held())
        assert evidence.exceeds(10800) is qualifies, samples


def test_a_nan_or_sentinel_sample_is_unknown_and_breaks_the_idle_run():
    assert policy.sample_value("nan", "GPU%") is None
    assert policy.sample_value("inf", "GPU%") is None
    assert policy.sample_value("140737488355328", "POWER_W") is None
    assert policy.sample_value("2147483632", "GPU%") is None
    assert policy.sample_value("-1", "GPU%") is None
    assert policy.sample_value("0.0", "GPU%") == 0.0
    assert policy.sample_value("71.5%", "GPU%") == 71.5


class _SeenUnit:
    def __init__(self, nodes, means):
        self.found = {"nodes": set(nodes)}
        self.means = means


def test_a_node_with_gpu_jobs_and_no_metrics_is_silent():
    identity = {"1": {"node": "n[1-2]", "gres": "gpu:h100:4"},
                "2": {"node": "n3", "gres": "gpu:h100:1"}}
    units = [_SeenUnit(["n1.cluster"], {"POWER_W": 300.0})]
    assert sweep.silent_nodes_of(units, identity, 5.0) == (["n2", "n3"], 3, 0)


def test_a_unit_with_no_values_does_not_cover_its_nodes():
    identity = {"1": {"node": "n1", "gres": "gpu:1"}}
    assert sweep.silent_nodes_of([_SeenUnit(["n1"], {})], identity, 5.0) == (["n1"], 1, 0)


def test_cpu_only_jobs_do_not_make_a_node_silent():
    identity = {"1": {"node": "n1", "gres": "(null)"}}
    assert sweep.silent_nodes_of([], identity, 5.0) == ([], 0, 0)


def test_a_gpu_job_whose_node_list_cannot_be_expanded_is_counted_not_dropped(monkeypatch):
    monkeypatch.setattr(sweep.slurm, "run_capture", lambda *args, **kwargs: None)
    monkeypatch.setattr(sweep.slurm, "_HOSTLIST", {})
    identity = {"1": {"node": "n[1-2]x[3-4]", "gres": "gpu:4"},
                "2": {"node": "n5", "gres": "gpu:1"}}
    units = [_SeenUnit(["n5"], {"POWER_W": 300.0})]
    assert sweep.silent_nodes_of(units, identity, 5.0) == ([], 1, 1)


class _Plan:
    cfg = specs = verify_options = None
    workers = 1
    timeout = 5.0
    min_idle = "3h"
    min_elapsed = 10800


class _JobVerdict:
    failed: list[str] = []
    gpu_failed: list[str] = []

    def __init__(self, name="wasteful", gpu_name="wasteful", withheld=""):
        self.name, self.gpu_name, self.withheld = name, gpu_name, withheld


def _squeue(nodelist="n1", *details):
    """squeue --json's view of job 100 now: its nodes and each one's gres_detail."""
    return {"100": JobNow(jobid="100", states=("RUNNING",), nodelist=nodelist,
                          gres_detail=details or ("gpu:1(IDX:0)",))}


def _remeasured(monkeypatch, verdict=None, figures=None, held=None, raises=None,
                live=_squeue(), ordered=("n1", "n2")):
    """The re-measurement, faked, of job 100; ``ordered`` are the nodes in [kill]
    gres_in_minor_order, or None to read them from the configuration."""
    def verdict_for(jobid, *args):
        if raises is not None:
            raise raises
        if verdict is None:
            return None
        return verdict, [], _Fetch(*(figures or [_idle_for(4 * 3600)]))

    monkeypatch.setattr(sweep, "verdict_for", verdict_for)
    monkeypatch.setattr(sweep, "allocations_for",
                        lambda jobids, plan: {"100": held or _Held()})
    monkeypatch.setattr(sweep.allocation, "live_jobs", lambda jobids, timeout: live)
    if ordered is not None:
        monkeypatch.setattr(kill_jobs, "kill_settings", lambda partition="": (
            kill_jobs.KillSettings(gres_in_minor_order=list(ordered))))


def _counted(monkeypatch, **counts):
    """scontrol show node, faked: Slurm counts ``counts`` GPUs on each node."""
    def run_capture(cmd, timeout, what, soft=False):
        assert cmd[:4] == ["scontrol", "-o", "show", "node"] and soft
        return "".join("NodeName=%s CfgTRES=cpu=8,gres/gpu=%d\n" % one for one in counts.items())

    monkeypatch.setattr(sweep.allocation.slurm, "run_capture", run_capture)


def _observed(**over):
    record = {"jobid": "100", "start_s": 1_790_000_000, "min_idle_s": 10800}
    record.update(over)
    return record


def test_a_job_still_idle_when_re_measured_may_be_cancelled(monkeypatch):
    _remeasured(monkeypatch, _JobVerdict())
    assert sweep.recheck(_observed(), ["wasteful"], _Plan()) == sweep.Evidence(
        STARTED + 239 * 60 - 60, 300)


def test_re_measured_evidence_goes_stale_with_the_gpu_whose_newest_sample_is_oldest(
        monkeypatch):
    figures = [_idle_for(4 * 3600, gpu="0"), _Figure([0.0] * 239, gpu="1", step=60)]
    _remeasured(monkeypatch, _JobVerdict(), figures=figures, held=_Held(gpus=2),
                live=_squeue("n1", "gpu:2(IDX:0-1)"))
    assert sweep.recheck(_observed(), ["wasteful"], _Plan()) == sweep.Evidence(
        STARTED + 238 * 60 - 60, 300)


@pytest.mark.parametrize("now,expired", [(1300, False), (1301, True)])
def test_evidence_is_fresh_until_its_limit_after_its_scrape_and_not_after(now, expired):
    said = sweep.Evidence(1000, 300).expired(now)
    assert (said is not None) is expired
    if expired:
        assert said == ("the re-measured telemetry went stale before the job could be "
                        "canceled: its newest sample may have been scraped at "
                        "1970-01-01T00:16:40Z, so it was fresh only until 1970-01-01T00:21:40Z, "
                        "and it is 1970-01-01T00:21:41Z now")


def test_a_job_that_worked_since_the_sweep_is_refused(monkeypatch):
    _remeasured(monkeypatch, _JobVerdict(), figures=[_Figure([0.0] * 200 + [80.0])])
    reason = sweep.recheck(_observed(), ["wasteful"], _Plan())
    assert reason.startswith("re-measured, it is not idle for more than 3h00m")


def test_a_re_measurement_that_fails_refuses(monkeypatch):
    from sgpu.scope.errors import ScopeError

    _remeasured(monkeypatch, raises=ScopeError("prometheus said 503"))
    assert "prometheus said 503" in sweep.recheck(_observed(), ["wasteful"], _Plan())
    _remeasured(monkeypatch, None)
    assert "found no telemetry" in sweep.recheck(_observed(), ["wasteful"], _Plan())


def test_a_restarted_job_is_refused_on_re_measurement(monkeypatch):
    _remeasured(monkeypatch, _JobVerdict(), held=_Held(start=1_790_000_900))
    assert "start time changed" in sweep.recheck(_observed(), ["wasteful"], _Plan())


def test_the_re_measurement_refuses_series_crowded_onto_one_node(monkeypatch):
    _remeasured(monkeypatch, _JobVerdict(),
                figures=[_idle_for(4 * 3600, gpu="0"), _idle_for(4 * 3600, gpu="1")],
                held=_Held(gpus=2, nodelist="n1,n2", by_node={"n1": 1, "n2": 1}))
    assert "covers 2 GPU(s) on n1" in sweep.recheck(_observed(), ["wasteful"], _Plan())


def test_the_re_measurement_refuses_a_job_on_several_nodes_slurm_did_not_place(monkeypatch):
    _remeasured(monkeypatch, _JobVerdict(),
                figures=[_idle_for(4 * 3600, node="n1"), _idle_for(4 * 3600, node="n2")],
                held=_Held(gpus=2, nodelist="n1,n2"))
    assert "no GPU count per node" in sweep.recheck(_observed(), ["wasteful"], _Plan())


def test_a_withheld_re_measurement_refuses(monkeypatch):
    _remeasured(monkeypatch, _JobVerdict(withheld="thin"))
    assert "withheld (thin)" in sweep.recheck(_observed(), ["wasteful"], _Plan())


def test_the_label_being_acted_on_must_still_hold(monkeypatch):
    _remeasured(monkeypatch, _JobVerdict(name="inefficient", gpu_name="wasteful"))
    assert "not wasteful" in sweep.recheck(_observed(), ["wasteful"], _Plan())
    assert isinstance(sweep.recheck(_observed(), ["gpu-wasteful"], _Plan()), sweep.Evidence)


def test_the_longer_of_the_observed_and_configured_idle_minimum_applies(monkeypatch):
    _remeasured(monkeypatch, _JobVerdict(), figures=[_idle_for(3 * 3600 + 600)])
    assert isinstance(sweep.recheck(_observed(), ["wasteful"], _Plan()), sweep.Evidence)
    assert isinstance(sweep.recheck(_observed(min_idle_s=4 * 3600), ["wasteful"], _Plan()), str)


class _RaisedFloor(_Plan):
    min_elapsed = 14400


def test_a_job_younger_than_a_raised_runtime_floor_is_refused_on_re_measurement(monkeypatch):
    _remeasured(monkeypatch, _JobVerdict(), figures=[_idle_for(10_980)])
    monkeypatch.setattr(sweep.time, "time", lambda: STARTED + 10_940)
    assert isinstance(sweep.recheck(_observed(), ["wasteful"], _Plan()), sweep.Evidence)
    reason = sweep.recheck(_observed(), ["wasteful"], _RaisedFloor())
    assert reason.startswith("the job has run 3h02m") and "runtime floor of 4h00m" in reason


@pytest.mark.parametrize("ran,refused", [(14_399, True), (14_400, True), (14_401, False)],
                         ids=["below", "at", "above"])
def test_the_runtime_floor_must_be_exceeded_on_re_measurement(monkeypatch, ran, refused):
    _remeasured(monkeypatch, _JobVerdict())
    monkeypatch.setattr(sweep.time, "time", lambda: STARTED + ran)
    assert isinstance(sweep.recheck(_observed(), ["wasteful"], _RaisedFloor()), str) is refused


def test_a_re_measurement_without_a_start_time_is_refused(monkeypatch):
    _remeasured(monkeypatch, _JobVerdict(), held=_Held(start=None))
    assert "no start time" in sweep.recheck(_observed(start_s=None), ["wasteful"], _Plan())


def test_cards_whose_minors_are_not_slurms_indices_refuse_the_cancellation(monkeypatch):
    _remeasured(monkeypatch, _JobVerdict(), figures=[_idle_for(4 * 3600, gpu="1")],
                live=_squeue("n1", "gpu:1(IDX:0)"))
    reason = sweep.recheck(_observed(), ["wasteful"], _Plan())
    assert "on n1 Slurm's GPU indices are 0 and the series come from minor numbers 1" in reason


def test_the_index_check_applies_to_the_label_being_acted_on_too(monkeypatch):
    _remeasured(monkeypatch, _JobVerdict(name="inefficient", gpu_name="wasteful"),
                live=_squeue("n1", "gpu:1(IDX:1)"))
    assert "GPU indices are 1" in sweep.recheck(_observed(), ["gpu-wasteful"], _Plan())


def test_a_whole_node_matches_however_its_gres_list_is_ordered(monkeypatch):
    figures = [_idle_for(4 * 3600, gpu=str(minor)) for minor in (1, 0, 3, 2)]
    _remeasured(monkeypatch, _JobVerdict(), figures=figures, held=_Held(gpus=4),
                live=_squeue("n1", "gpu:h100:4(IDX:0-3)"), ordered=())
    _counted(monkeypatch, n1=4)
    assert isinstance(sweep.recheck(_observed(), ["wasteful"], _Plan()), sweep.Evidence)


def test_matching_cards_on_a_node_not_verified_refuse_a_job_holding_part_of_it(monkeypatch):
    figures = [_idle_for(4 * 3600, gpu="0"), _idle_for(4 * 3600, gpu="2")]
    _remeasured(monkeypatch, _JobVerdict(), figures=figures, held=_Held(gpus=2),
                live=_squeue("n1", "gpu:h100:2(IDX:0,2)"), ordered=("n2",))
    _counted(monkeypatch, n1=4)
    assert sweep.recheck(_observed(), ["wasteful"], _Plan()) == (
        "re-measured, on n1 the job holds GPU indices 0,2 of the 4 GPUs Slurm counts there, and "
        "the node is not in [kill] gres_in_minor_order, so an index may not be the minor number "
        "of its card and the cards measured may be another job's")


@pytest.mark.parametrize("listed,cancelable", [("n[0-1]", True), ("n2", False)])
def test_the_re_measurement_reads_gres_in_minor_order_from_the_kill_settings(
        tmp_path, monkeypatch, listed, cancelable):
    figures = [_idle_for(4 * 3600, gpu="0"), _idle_for(4 * 3600, gpu="2")]
    _remeasured(monkeypatch, _JobVerdict(), figures=figures, held=_Held(gpus=2),
                live=_squeue("n1", "gpu:h100:2(IDX:0,2)"), ordered=None)
    path = tmp_path / "sweep.toml"
    path.write_text('[kill]\ngres_in_minor_order = ["%s"]\n' % listed)
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    sweep.settings._CONFIG_CACHE.clear()
    _counted(monkeypatch, n1=4)
    found = sweep.recheck(_observed(), ["wasteful"], _Plan())
    assert isinstance(found, sweep.Evidence) is cancelable


def test_every_node_of_a_job_on_several_must_match(monkeypatch):
    figures = [_idle_for(4 * 3600, node="n1", gpu="0"), _idle_for(4 * 3600, node="n2", gpu="3")]
    held = _Held(gpus=2, nodelist="n[1-2]", by_node={"n1": 1, "n2": 1})
    _remeasured(monkeypatch, _JobVerdict(), figures=figures, held=held,
                live=_squeue("n[1-2]", "gpu:1(IDX:0)", "gpu:1(IDX:3)"))
    assert isinstance(sweep.recheck(_observed(), ["wasteful"], _Plan()), sweep.Evidence)
    _remeasured(monkeypatch, _JobVerdict(), figures=figures, held=held,
                live=_squeue("n[1-2]", "gpu:1(IDX:0)", "gpu:1(IDX:2)"))
    assert "on n2 Slurm's GPU indices are 2" in sweep.recheck(_observed(), ["wasteful"],
                                                               _Plan())


@pytest.mark.parametrize("live,said", [
    (None, "squeue --json failed or gave an answer that could not be read"),
    ({}, "does not describe the job"),
    (_squeue("n1", "gpu(CNT:1)"), "no list of GPU indices"),
], ids=["squeue-failed", "not-listed", "count-only"])
def test_gpu_indices_that_cannot_be_read_refuse_the_cancellation(monkeypatch, live, said):
    _remeasured(monkeypatch, _JobVerdict(), live=live)
    assert said in sweep.recheck(_observed(), ["wasteful"], _Plan())


def test_a_recheck_plan_comes_from_the_sweep_configuration(tmp_path, monkeypatch):
    path = tmp_path / "sweep.toml"
    path.write_text("[sweep]\nwindow = \"90m\"\nmin_idle = \"2h\"\n")
    monkeypatch.setattr(sweep.preflight, "resolve", _cfg)
    plan = sweep.recheck_plan(str(path))
    assert (plan.window_label, plan.min_idle) == ("90m", "2h")


def _fetched(cpu, nodes=("n1",), thresholds=None, samples=200):
    """A real verification of one idle GPU per node, with ``cpu(node, index)`` as CPU%."""
    end = int(time.time()) - 30
    rows = [{"JOBID": "100", "USER": "alice", "EPOCH": str(end - (samples - 1 - index) * 60),
             "NODE": node, "GPU": "0", "MODEL": "NVIDIA H100", "GPU%": "0.0",
             "CPU%": cpu(node, index)}
            for node in nodes for index in range(samples)]
    options = RenderOptions(window=10800, thresholds=thresholds or Thresholds())
    return report.verify_figures(rows, ["GPU%", "CPU%"], options, window_end=end + 30)


def test_a_capped_metric_with_no_samples_at_all_is_unmeasured():
    data = _fetched(lambda node, index: "")
    verdict = report.job_verdict(data)
    assert "CPU%" not in data.shown and verdict.name == "wasteful"
    assert sweep.unmeasured_ceilings(verdict, data, _Held()) == ["CPU%"]


def test_a_capped_metric_measured_on_every_node_is_measured():
    data = _fetched(lambda node, index: "1.0", nodes=("n1", "n2"))
    assert sweep.unmeasured_ceilings(report.job_verdict(data), data,
                                     _Held(gpus=2, nodelist="n1,n2")) == []


@pytest.mark.parametrize("cpu", [
    lambda node, index: "1.0" if node == "n1" else "",
    lambda node, index: "1.0" if index < 5 else "",
], ids=["missing-on-one-node", "stale-and-sparse"])
def test_a_capped_metric_missing_from_a_node_or_gone_stale_is_unmeasured(cpu):
    data = _fetched(cpu, nodes=("n1", "n2"))
    assert sweep.unmeasured_ceilings(report.job_verdict(data), data,
                                     _Held(gpus=2, nodelist="n1,n2")) == ["CPU%"]


def test_without_a_node_list_no_node_can_be_shown_measured():
    data = _fetched(lambda node, index: "1.0")
    verdict = report.job_verdict(data)
    assert sweep.unmeasured_ceilings(verdict, data, None) == ["CPU%"]
    assert sweep.unmeasured_ceilings(verdict, data, _Held(nodelist="")) == ["CPU%"]


@pytest.mark.parametrize("thresholds", [Thresholds(ceilings={}), Thresholds(vote=("GPU%",))],
                         ids=["no-ceiling", "cpu-not-voting"])
def test_a_policy_that_caps_no_voting_metric_requires_none(thresholds):
    data = _fetched(lambda node, index: "", thresholds=thresholds)
    assert sweep.unmeasured_ceilings(report.job_verdict(data), data, _Held()) == []


def test_no_verdict_or_no_series_leaves_nothing_to_hold_down():
    data = _fetched(lambda node, index: "")
    assert sweep.unmeasured_ceilings(None, data, _Held()) == []
    assert sweep.unmeasured_ceilings(report.job_verdict(data), None, _Held()) == []


def _idle_job(gpus=(95, 0, 0, 0), cpu="1.0", nodes=("n1",), short=(),
              unknown=(), missing_cpu=(), withheld="", card_labels=None):
    end = STARTED + 199 * 60
    rows = []
    labels = {}
    for node in nodes:
        for gpu, value in enumerate(gpus):
            labels[(node, str(gpu))] = "wasteful" if value == 0 else "good"
            for index in range(200):
                reading = 95 if gpu in short and index < 190 else value
                rows.append({
                    "JOBID": "100", "USER": "alice",
                    "EPOCH": str(STARTED + index * 60), "NODE": node,
                    "GPU": str(gpu), "UUID": "GPU-%s-%s" % (node, gpu),
                    "MODEL": "NVIDIA H100",
                    "GPU%": "nan" if gpu in unknown and index == 199 else str(reading),
                    "CPU%": "" if node in missing_cpu else cpu})
    data = report.verify_figures(
        rows, ["GPU%", "CPU%"], RenderOptions(window=10800, thresholds=Thresholds()),
        window_end=end + 30, step=60)
    verdict = policy.job_verdict(data)
    if withheld:
        verdict = verdict._replace(withheld=withheld)
    unit = policy.UnitVerdict(
        verdict.name, ("100",), {"user": "alice", "nodes": set(nodes)},
        {"GPU%": sum(gpus) / len(gpus)}, max(gpus), gpu_label=verdict.gpu_name,
        card_labels=labels if card_labels is None else card_labels)
    alloc = _Held(gpus=len(gpus) * len(nodes), nodelist=",".join(nodes),
                  by_node={node: len(gpus) for node in nodes})
    return unit, verdict, data, alloc, sweep.idle_evidence(data, alloc)


def _idle_record(job, rule="any", evidence=None):
    unit, verdict, data, alloc, measured = job
    return sweep.build_record(
        unit, "gpu", "2026-08-12T09:00:00Z", verdict, [], data,
        window="180m", alloc=alloc, evidence=measured if evidence is None else evidence,
        idle_gpus=rule)


def test_all_fully_idle_preserves_the_complete_record():
    unit = policy.UnitVerdict(
        "wasteful", ("100",), {"user": "alice"}, {"GPU%": 0.0}, 0.0,
        gpu_label="wasteful", card_labels={("n1", str(i)): "wasteful" for i in range(4)})
    alloc = _Held(gpus=4)
    evidence = sweep.idle_evidence(
        _Fetch(*[_Figure([0.0] * 200, gpu=str(i)) for i in range(4)]), alloc)
    record = sweep.build_record(
        unit, "gpu", "2026-08-12T09:00:00Z", _JobVerdict(), ["unchanged"], None,
        window="180m", alloc=alloc, evidence=evidence, idle_gpus="all")
    assert record == {
        "schema": 1, "run_id": "2026-08-12T09:00:00Z", "partition": "gpu",
        "jobid": "100", "jobid_raw": "", "name": "", "user": "alice", "account": "",
        "label": "wasteful", "verdict": "wasteful", "window": "180m", "withheld": "",
        "qualified": True, "gpu_label": "wasteful", "gpu_verdict": "wasteful",
        "gpu_qualified": True, "idle_rule": "all", "gpus_idle": 4,
        "idle_units": ["n1:0", "n1:1", "n1:2", "n1:3"], "idle_now_s": 11940,
        "idle_evidence": "", "min_idle_s": 10800, "idle_short": False,
        "start_s": STARTED, "timelimit_s": None, "timelimit": "", "cpus_alloc": 0,
        "mem_alloc_bytes": 0, "gpus_alloc": 4, "nodes": 0, "summary": "unchanged",
        "sweep_metrics": {"GPU%": 0.0}, "verdict_metrics": [],
        "observed_at": "2026-08-12T09:00:00Z"}
    assert sweep.build_record(
        unit, "gpu", "2026-08-12T09:00:00Z", _JobVerdict(), ["unchanged"], None,
        window="180m", alloc=alloc, evidence=evidence) == record


def test_all_does_not_confirm_three_idle_cards_beside_a_busy_card():
    record = _idle_record(_idle_job(), "all")
    assert record["qualified"] is False
    assert record["gpu_qualified"] is False


def test_any_confirms_three_idle_cards_with_low_cpu_use():
    record = _idle_record(_idle_job())
    assert record["qualified"] is True
    assert record["gpu_qualified"] is True
    assert record["gpus_idle"] == 3
    assert record["idle_units"] == ["n1:1", "n1:2", "n1:3"]
    assert record["idle_short"] is False
    assert "3 of 4 GPUs idle" in record["summary"]


def test_any_confirms_three_idle_cards_without_reading_high_cpu_use():
    record = _idle_record(_idle_job(cpu="95"))
    assert record["qualified"] is True
    assert record["gpu_qualified"] is True
    assert record["gpus_idle"] == 3
    assert "CPU use is not read" in record["summary"]


def test_any_confirms_all_idle_cards_with_high_cpu_where_all_only_confirms_gpus():
    job = _idle_job(gpus=(0, 0, 0, 0), cpu="95")
    assert _idle_record(job)["qualified"] is True
    record = _idle_record(job, "all")
    assert record["qualified"] is False
    assert record["gpu_qualified"] is True


def test_any_confirms_idle_cards_when_cpu_is_missing_on_a_node():
    record = _idle_record(_idle_job(
        gpus=(0,), nodes=("n1", "n2"), missing_cpu=("n2",)))
    assert record["qualified"] is True
    assert "only gpu-wasteful can qualify" not in record["summary"]


def test_any_does_not_count_a_wasteful_card_with_a_short_idle_run():
    job = _idle_job(gpus=(95, 0), short=(1,))
    assert job[0].card_labels[("n1", "1")] == "wasteful"
    record = _idle_record(job)
    assert record["gpus_idle"] == 0
    assert record["idle_units"] == []
    assert record["idle_short"] is True
    assert record["qualified"] is False
    assert record["gpu_qualified"] is False


def test_any_does_not_count_a_long_idle_card_without_a_wasteful_first_label():
    record = _idle_record(_idle_job(
        gpus=(95, 0), card_labels={("n1", "0"): "good", ("n1", "1"): "inefficient"}))
    assert record["gpus_idle"] == 0
    assert record["idle_units"] == []
    assert record["qualified"] is False
    assert record["gpu_qualified"] is False


def test_any_does_not_confirm_refused_whole_job_evidence():
    record = _idle_record(
        _idle_job(gpus=(0, 0)),
        evidence=sweep.IdleEvidence(None, "the newest GPU% sample is stale on n1:0"))
    assert record["gpus_idle"] is None
    assert record["qualified"] is False
    assert record["gpu_qualified"] is False


def test_any_confirms_the_other_card_when_one_newest_reading_is_unknown():
    job = _idle_job(gpus=(0, 0), unknown=(0,))
    assert job[4].seconds is None
    record = _idle_record(job)
    assert record["qualified"] is True
    assert record["gpu_qualified"] is True
    assert record["gpus_idle"] == 1
    assert record["idle_units"] == ["n1:1"]


def test_any_never_confirms_a_withheld_verdict():
    record = _idle_record(_idle_job(withheld="thin"))
    assert record["withheld"] == "thin"
    assert record["qualified"] is False
    assert record["gpu_qualified"] is False


def test_any_preserves_every_confirmation_by_all_for_the_fixture_jobs():
    jobs = [
        _idle_job(gpus=(0, 0, 0, 0)), _idle_job(), _idle_job(cpu="95"),
        _idle_job(gpus=(0, 0, 0, 0), cpu="95"),
        _idle_job(gpus=(0,), nodes=("n1", "n2"), missing_cpu=("n2",)),
        _idle_job(gpus=(95, 0), short=(1,)),
        _idle_job(gpus=(95, 0), card_labels={("n1", "1"): "inefficient"}),
        _idle_job(gpus=(0, 0), unknown=(0,)), _idle_job(withheld="thin")]
    refused = sweep.IdleEvidence(None, "the newest GPU% sample is stale on n1:0")
    for job, evidence in [(job, None) for job in jobs] + [(jobs[0], refused)]:
        all_record = _idle_record(job, "all", evidence)
        any_record = _idle_record(job, "any", evidence)
        for key in ("qualified", "gpu_qualified"):
            assert not all_record[key] or any_record[key], (job[0], key)


def test_measure_partition_verifies_partly_idle_units_only_with_any(monkeypatch, capsys):
    unit = _idle_job()[0]
    assert unit.label != "wasteful" and unit.gpu_label != "wasteful"
    verified = []

    def verify(units, partition, plan, identity):
        verified.append(list(units))
        return []

    monkeypatch.setattr(sweep, "identities_for", lambda *args: ({}, False))
    monkeypatch.setattr(sweep, "sweep_partition", lambda *args: [unit])
    monkeypatch.setattr(sweep, "verify_all", verify)
    monkeypatch.setattr(sweep.disruption, "snapshot", lambda *args: {})
    monkeypatch.setattr(sweep.storage_health, "snapshot", lambda *args: {})
    monkeypatch.setattr(sweep.status_page, "snapshot", lambda *args: {})
    for rule, expected, suffix in [
            ("any", [unit], ", 1 partly idle"),
            ("all", [], "0 gpu-wasteful only")]:
        plan = sweep.plan_for(sweep.Settings(
            partitions=("gpu",), window="180m", idle_gpus=rule), _Args(), _cfg())
        status, records, health = sweep.measure_partition("gpu", plan)
        assert (status, records) == (0, [])
        assert verified[-1] == expected
        assert capsys.readouterr().err.rstrip().endswith(suffix)
        assert health is not None
        assert health["idle_rule"] == rule


def test_recheck_refuses_a_card_only_confirmation_when_idle_evidence_is_short(monkeypatch):
    record = _idle_record(_idle_job())
    assert record["qualified"] is True
    assert record["label"] != "wasteful"
    figures = [_Figure([95.0] * 200, gpu="0"),
               _Figure([95.0] * 190 + [0.0] * 10, gpu="1")]
    _remeasured(monkeypatch, _JobVerdict(), figures=figures, held=_Held(gpus=2))
    reason = sweep.recheck(_observed(**record), ["wasteful"], _Plan())
    assert isinstance(reason, str)
    assert "is not idle for more than" in reason


def test_any_counts_only_the_cards_that_confirm_a_job_the_job_rule_does_not():
    labels = {("n1", "0"): "wasteful", ("n1", "1"): "wasteful", ("n1", "2"): "wasteful",
              ("n1", "3"): "good"}
    unit, verdict, data, alloc, measured = _idle_job(gpus=(0, 0, 0, 0), card_labels=labels)
    unit = unit._replace(label="good", gpu_label="good")
    record = _idle_record((unit, verdict, data, alloc, measured))
    assert record["qualified"] and record["gpu_qualified"]
    assert record["gpus_idle"] == 3
    assert record["idle_units"] == ["n1:0", "n1:1", "n1:2"]
