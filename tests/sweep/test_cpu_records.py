from unittest.mock import Mock

import pytest

from sgpu.scope import config as jconfig
from sgpu.scope.config import Thresholds
from sgpu.sweep import allocation, sweep


class _Unit:
    def __init__(self, cpu_label: str = "wasteful") -> None:
        self.label = "wasteful"
        self.gpu_label = "wasteful"
        self.cpu_label = cpu_label
        self.key = ("100",)
        self.found = {"user": "alice"}
        self.means = {"GPU%": 0.0, "CPU%": 1.0}


class _Verdict:
    def __init__(self, cpu_name: str = "wasteful", withheld: str = "") -> None:
        self.name = "wasteful"
        self.gpu_name = "wasteful"
        self.cpu_name = cpu_name
        self.withheld = withheld


class _Alloc:
    start = 1_790_000_000
    timelimit_s = 259200
    timelimit = "3-00:00:00"
    mem_bytes = 512 * 1024 ** 3
    nodes = "1"

    def __init__(self, cpus: int = 8, gpus: int = 0) -> None:
        self.cpus = cpus
        self.gpus = gpus


def _record(
    *,
    unit: _Unit | None = None,
    verdict: _Verdict | None = _Verdict(),
    cpu: sweep.CpuEvidence | None = sweep.CpuEvidence(121, busy_cores=0.08),
    alloc: _Alloc | None = _Alloc(),
    kind: allocation.JobKind = allocation.JobKind("cpu"),
    cpu_idle_count: int = 4,
    min_idle: str | None = None,
) -> dict[str, object]:
    return sweep.build_record(
        unit or _Unit(), "gpu", "R1", verdict, [], None, window="1m",
        alloc=alloc, kind=kind, cpu=cpu, cpu_idle_count=cpu_idle_count, min_idle=min_idle,
    )


def _cfg() -> jconfig.Config:
    return jconfig.Config(
        prometheus_url=None, sampling_period=60, sampling_period_explicit=False,
        site_prom_config_path=None, thresholds=Thresholds(),
        defaults=jconfig.Defaults(workers=8, timeout=60.0),
    )


def test_gpu_kind_adds_only_the_eight_cpu_fields() -> None:
    unit, verdict = _Unit(), _Verdict()
    evidence = sweep.IdleEvidence(121)
    legacy = sweep.build_record(
        unit, "gpu", "R1", verdict, [], None, window="1m", evidence=evidence,
    )
    gpu = sweep.build_record(
        unit, "gpu", "R1", verdict, [], None, window="1m", evidence=evidence,
        kind=allocation.JobKind("gpu"),
    )
    added = {
        "job_kind": "gpu",
        "cpu_label": "wasteful",
        "cpu_verdict": "wasteful",
        "cpu_qualified": False,
        "cpu_busy_cores": None,
        "cpus_idle": None,
        "cpu_idle_count": None,
        "cpu_idle_s": None,
    }
    assert set(legacy).isdisjoint(added)
    assert gpu == {**legacy, **added}


def test_gpu_kind_without_a_verdict_keeps_cpu_confirmation_empty() -> None:
    record = _record(kind=allocation.JobKind("gpu"), verdict=None)
    assert record["job_kind"] == "gpu"
    assert record["cpu_verdict"] == ""
    assert record["cpu_qualified"] is False


def test_eight_cpu_job_at_one_percent_qualifies() -> None:
    record = _record()
    assert record["job_kind"] == "cpu"
    assert record["cpu_label"] == "wasteful"
    assert record["cpu_verdict"] == "wasteful"
    assert record["cpu_busy_cores"] == 0.08
    assert record["cpus_idle"] == 8
    assert record["cpu_idle_count"] == 4
    assert record["cpu_idle_s"] == 121
    assert record["cpu_qualified"] is True
    assert record["idle_short"] is False
    assert record["idle_evidence"] == ""
    assert record["min_idle_s"] == 60
    assert record["summary"] == ""


@pytest.mark.parametrize("label", ["good", "inefficient", "no-data"])
def test_cpu_confirmation_requires_a_wasteful_first_stage(label: str) -> None:
    assert _record(unit=_Unit(label))["cpu_qualified"] is False


@pytest.mark.parametrize("name", ["good", "inefficient", "no-data"])
def test_cpu_confirmation_requires_a_wasteful_second_stage(name: str) -> None:
    assert _record(verdict=_Verdict(name))["cpu_qualified"] is False


def test_withheld_cpu_verdict_cannot_qualify() -> None:
    record = _record(verdict=_Verdict(withheld="young"))
    assert record["withheld"] == "young"
    assert record["cpu_qualified"] is False


def test_missing_cpu_verdict_cannot_qualify() -> None:
    record = _record(verdict=None)
    assert record["cpu_verdict"] == ""
    assert record["withheld"] == "no series"
    assert record["cpu_qualified"] is False


@pytest.mark.parametrize("seconds,skew", [(59, 0), (60, 0), (120, 60)])
def test_cpu_run_must_strictly_exceed_the_required_time(seconds: int, skew: int) -> None:
    record = _record(cpu=sweep.CpuEvidence(seconds, busy_cores=0.08, skew=skew))
    assert record["cpu_idle_s"] == seconds
    assert record["min_idle_s"] == 60
    assert record["idle_short"] is True
    assert record["cpu_qualified"] is False


def test_unmeasured_cpu_run_preserves_the_problem() -> None:
    record = _record(cpu=sweep.CpuEvidence(None, "CPU% query timed out", busy_cores=0.08))
    assert record["cpu_idle_s"] is None
    assert record["idle_evidence"] == "CPU% query timed out"
    assert record["idle_short"] is True
    assert record["cpu_qualified"] is False
    assert record["summary"] == (
        "CPUs idle unmeasured (CPU%% query timed out) up to the newest scrape, more than %s required"
        % sweep.report.format_span(60)
    )


def test_missing_cpu_evidence_is_not_measured() -> None:
    record = _record(cpu=None)
    assert record["cpu_idle_s"] is None
    assert record["cpu_busy_cores"] is None
    assert record["cpus_idle"] is None
    assert record["idle_evidence"] == "not measured"
    assert record["idle_short"] is True
    assert record["cpu_qualified"] is False
    assert record["summary"] == (
        "CPUs idle unmeasured (not measured) up to the newest scrape, more than %s required"
        % sweep.report.format_span(60)
    )


def test_two_cpus_cannot_meet_a_four_cpu_requirement() -> None:
    record = _record(alloc=_Alloc(cpus=2), cpu=sweep.CpuEvidence(121, busy_cores=0.02))
    assert record["cpus_idle"] == 2
    assert record["cpu_idle_count"] == 4
    assert record["cpu_qualified"] is False
    assert record["summary"] == "2 CPU(s) idle, 4 required"


def test_idle_cpu_count_equal_to_the_requirement_qualifies() -> None:
    record = _record(cpu=sweep.CpuEvidence(121, busy_cores=2.0))
    assert record["cpus_idle"] == 4
    assert record["cpu_qualified"] is True


def test_cpu_confirmation_requires_a_known_allocation() -> None:
    record = _record(alloc=None)
    assert record["cpus_idle"] is None
    assert record["cpu_qualified"] is False
    assert record["cpus_alloc"] == 0


@pytest.mark.parametrize("cpus", [0, -1])
def test_nonpositive_cpu_allocation_leaves_idle_count_unknown(cpus: int) -> None:
    record = _record(alloc=_Alloc(cpus=cpus))
    assert record["cpus_idle"] is None
    assert record["cpu_qualified"] is False


def test_unknown_busy_cores_cannot_qualify() -> None:
    record = _record(cpu=sweep.CpuEvidence(121))
    assert record["cpu_busy_cores"] is None
    assert record["cpus_idle"] is None
    assert record["cpu_qualified"] is False


def test_record_rounds_busy_cores_without_rounding_the_idle_count_input() -> None:
    record = _record(cpu=sweep.CpuEvidence(121, busy_cores=0.499))
    assert record["cpu_busy_cores"] == 0.5
    assert record["cpus_idle"] == 8
    assert record["cpu_qualified"] is True


def test_cpu_confirmation_refuses_an_allocation_holding_a_gpu() -> None:
    record = _record(alloc=_Alloc(gpus=1))
    assert record["gpus_alloc"] == 1
    assert record["cpu_qualified"] is False
    assert record["summary"] == (
        "the allocation holds 1 GPU(s), so the job is not judged as a CPU job"
    )


def test_cpu_record_never_qualifies_as_a_gpu_record() -> None:
    record = _record()
    assert record["label"] == "wasteful"
    assert record["verdict"] == "wasteful"
    assert record["gpu_label"] == "wasteful"
    assert record["gpu_verdict"] == "wasteful"
    assert record["qualified"] is False
    assert record["gpu_qualified"] is False
    assert record["gpus_idle"] is None
    assert record["idle_units"] == []
    assert record["idle_now_s"] is None


def test_cpu_job_on_gpu_nodes_keeps_its_kind_and_names_the_nodes() -> None:
    record = _record(kind=allocation.JobKind("cpu", ("gpu01", "gpu02")))
    assert record["job_kind"] == "cpu"
    assert record["cpu_qualified"] is True
    assert record["summary"] == "holds no GPU on the GPU nodes gpu01, gpu02"


def test_cpu_summary_names_both_idle_shortfalls() -> None:
    record = _record(alloc=_Alloc(cpus=2), cpu=sweep.CpuEvidence(30, busy_cores=0.02))
    assert record["summary"] == (
        "CPUs idle %s up to the newest scrape, more than %s required | 2 CPU(s) idle, 4 required"
        % (sweep.report.format_span(30), sweep.report.format_span(60))
    )
    assert record["idle_short"] is True
    assert record["cpu_qualified"] is False


def test_cpu_min_idle_overrides_the_window() -> None:
    record = _record(min_idle="3m")
    assert record["window"] == "1m"
    assert record["min_idle_s"] == 180
    assert record["idle_short"] is True
    assert record["cpu_qualified"] is False


def test_cpu_record_does_not_consult_gpu_evidence_or_ceilings(monkeypatch: pytest.MonkeyPatch) -> None:
    ceilings = Mock(side_effect=AssertionError("CPU records must not check GPU ceilings"))
    evidence = Mock(spec=sweep.IdleEvidence, exceeds=Mock(
        side_effect=AssertionError("CPU records must not read GPU evidence")))
    monkeypatch.setattr(sweep, "unmeasured_ceilings", ceilings)
    record = sweep.build_record(
        _Unit(), "gpu", "R1", _Verdict(), [], None, window="1m", alloc=_Alloc(),
        kind=allocation.JobKind("cpu"), cpu=sweep.CpuEvidence(121, busy_cores=0.08),
        evidence=evidence,
    )
    assert record["cpu_qualified"] is True
    assert evidence.mock_calls == []
    ceilings.assert_not_called()


def test_cpu_record_preserves_allocation_metrics_and_identity() -> None:
    data = Mock(figures=[])
    record = sweep.build_record(
        _Unit(), "gpu", "R1", _Verdict(), ["CPU usage measured"], data,
        {"jobid_raw": "100", "name": "train", "account": "lab"},
        window="1m", alloc=_Alloc(), kind=allocation.JobKind("cpu"),
        cpu=sweep.CpuEvidence(121, busy_cores=0.08),
    )
    assert record["jobid"] == "100"
    assert record["jobid_raw"] == "100"
    assert record["name"] == "train"
    assert record["account"] == "lab"
    assert record["user"] == "alice"
    assert record["start_s"] == 1_790_000_000
    assert record["timelimit_s"] == 259200
    assert record["timelimit"] == "3-00:00:00"
    assert record["cpus_alloc"] == 8
    assert record["mem_alloc_bytes"] == 512 * 1024 ** 3
    assert record["gpus_alloc"] == 0
    assert record["nodes"] == 1
    assert record["sweep_metrics"] == {"CPU%": 1.0, "GPU%": 0.0}
    assert record["verdict_metrics"] == []
    assert record["idle_rule"] == "all"
    assert record["summary"] == "CPU usage measured"


@pytest.mark.parametrize("kind", ["cpu", "gpu", None])
def test_verify_all_requests_host_rows_only_for_cpu_kind(
    monkeypatch: pytest.MonkeyPatch, kind: str | None,
) -> None:
    cfg = _cfg()
    options = sweep.Stage(window=60)
    plan = sweep.Plan(
        cfg=cfg, specs=[], sweep_options=options, verify_options=options,
        workers=1, timeout=60.0, min_elapsed=60, window_label="1m", min_idle="1m",
        run_id="R1", out_dir="out", cpu_jobs=kind is not None, cpu_idle_count=4,
    )
    alloc = _Alloc()
    verdict = Mock(return_value=(_Verdict(), [], None))
    allocations = Mock(return_value={"100": alloc})
    cpu = Mock(return_value=sweep.CpuEvidence(121, busy_cores=0.08))
    gpu = Mock(return_value=sweep.IdleEvidence(121))
    build = Mock(wraps=sweep.build_record)
    monkeypatch.setattr(sweep, "verdict_for", verdict)
    monkeypatch.setattr(sweep, "allocations_for", allocations)
    monkeypatch.setattr(sweep, "cpu_evidence", cpu)
    monkeypatch.setattr(sweep, "idle_evidence", gpu)
    monkeypatch.setattr(sweep, "build_record", build)
    kinds = None if kind is None else {"100": allocation.JobKind(kind)}
    records = sweep.verify_all([_Unit()], "gpu", plan, {}, kinds=kinds)
    assert len(records) == 1
    allocations.assert_called_once_with(["100"], plan)
    args = ("100", cfg, [], options, 1, 60.0, 60)
    if kind == "cpu":
        verdict.assert_called_once_with(*args, host_only=True)
        cpu.assert_called_once_with(None, alloc)
        gpu.assert_not_called()
        assert records[0]["job_kind"] == "cpu"
        assert records[0]["cpus_idle"] == 8
        assert records[0]["cpu_idle_count"] == 4
        assert records[0]["cpu_qualified"] is True
    else:
        verdict.assert_called_once_with(*args)
        cpu.assert_not_called()
        gpu.assert_called_once_with(None, alloc)
        assert records[0]["qualified"] is True
        if kind == "gpu":
            assert records[0]["job_kind"] == "gpu"
            assert records[0]["cpu_qualified"] is False
        else:
            assert "job_kind" not in records[0]
            assert "kind" not in build.call_args.kwargs
            assert "cpu" not in build.call_args.kwargs
            assert "cpu_idle_count" not in build.call_args.kwargs


@pytest.mark.parametrize("host_only", [None, False, True])
def test_sweep_partition_forwards_host_only(
    monkeypatch: pytest.MonkeyPatch, host_only: bool | None,
) -> None:
    measure = Mock(return_value=None)
    monkeypatch.setattr(sweep, "measure_timeseries", measure)
    kwargs = {} if host_only is None else {"host_only": host_only}
    assert sweep.sweep_partition("gpu", _cfg(), [], sweep.Stage(60), 1, None, 60, **kwargs) == []
    assert measure.call_count == 1
    assert measure.call_args.kwargs["host_only"] is (host_only is True)


@pytest.mark.parametrize("host_only", [None, False, True])
def test_verdict_for_forwards_host_only(
    monkeypatch: pytest.MonkeyPatch, host_only: bool | None,
) -> None:
    measure = Mock(return_value=None)
    monkeypatch.setattr(sweep, "measure_timeseries", measure)
    kwargs = {} if host_only is None else {"host_only": host_only}
    assert sweep.verdict_for("100", _cfg(), [], sweep.Stage(60), 1, None, 120, **kwargs) is None
    assert measure.call_count == 1
    assert measure.call_args.kwargs["host_only"] is (host_only is True)
    assert measure.call_args.kwargs["fresh"] is True
    assert measure.call_args.kwargs["window"] == 300


def _shown_row(jobid, **more):
    row = {"partition": "cpu", "jobid": jobid, "user": "alice", "verdict": "wasteful",
           "qualified": False, "summary": "never ran"}
    row.update(more)
    return row


def test_the_preview_confirms_a_cpu_job_by_its_cpu_class(capsys):
    records = [_shown_row("1", job_kind="cpu", cpu_qualified=True),
               _shown_row("2", job_kind="cpu", cpu_qualified=False),
               _shown_row("3", job_kind="gpu", qualified=True),
               _shown_row("4", job_kind="gpu", gpu_qualified=True)]
    sweep.preview("cpu", records, {"qualified_jobs": 1, "cpu_qualified_jobs": 1}, 1)
    body = capsys.readouterr().out
    confirmed = {line.split()[1]: line.split()[4] for line in body.splitlines()
                 if line.split()[:1] == ["cpu"]}
    assert confirmed == {"1": "yes", "2": "no", "3": "yes", "4": "no"}
    assert "cpu: 4 job(s), 2 confirmed" in body


def test_the_preview_of_a_snapshot_with_no_cpu_count_keeps_its_count(capsys):
    sweep.preview("gpu", [_shown_row("3", partition="gpu", qualified=True)],
                  {"qualified_jobs": 1}, 1)
    assert "gpu: 1 job(s), 1 confirmed" in capsys.readouterr().out
