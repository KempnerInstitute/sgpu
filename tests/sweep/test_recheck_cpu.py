import time
from collections.abc import Iterable, Sequence
from typing import cast

import pytest

from sgpu.scope import policy, slurm
from sgpu.sweep import sweep

STARTED = 1_790_000_000
STEP = 60


class _Figure:
    def __init__(
        self, values: Sequence[float], node: str = "n1", unknown: Iterable[int] = (),
        expected: int | None = None, offset: int = 0, step: int = STEP,
        limit: float | None = 10.0,
    ) -> None:
        self.pairs = [(STARTED + offset + i * step, value) for i, value in enumerate(values)]
        self.limit = limit
        self.step = step
        self.key = ("100", node)
        self.unit = (node,)
        self.flags: list[str] = []
        self.expected = len(values) if expected is None else expected
        self.unknown = frozenset(unknown)
        self.breaks: frozenset[int] = frozenset()

    @property
    def mean(self) -> float | None:
        return sum(value for _stamp, value in self.pairs) / len(self.pairs) if self.pairs else None


class _Fetch:
    lead = policy.CPU_HEADER
    thresholds = None

    def __init__(self, *figures: _Figure, span: int | None = None) -> None:
        self.figures = figures
        self.metrics = [self.lead]
        self.shown = [self.lead] if figures else []
        self.failed: dict[str, str] = {}
        self.unread: dict[str, str] = {}
        self.history: _Fetch | None = None
        stamps = [stamp for figure in figures for stamp, _value in figure.pairs]
        self.oldest = min(stamps, default=STARTED)
        self.newest = max(stamps, default=STARTED) if span is None else self.oldest + span

    def on(self, metric: str) -> list[_Figure]:
        return list(self.figures) if metric == self.lead else []


class _Held:
    def __init__(
        self, start: int | None = STARTED, cpus: int = 8, nodelist: str = "n1",
    ) -> None:
        self.start = start
        self.cpus = cpus
        self.nodelist = nodelist


class _Plan:
    cfg = specs = verify_options = None
    workers = 1
    timeout = 5.0
    min_idle = "3h"
    min_elapsed = 10800
    cpu_idle_count = 1


class _Verdict:
    failed: list[str] = []
    gpu_failed: list[str] = []

    def __init__(
        self, cpu_name: str = "wasteful", withheld: str = "", name: str = "good",
        gpu_name: str = "good",
    ) -> None:
        self.cpu_name, self.withheld, self.name, self.gpu_name = cpu_name, withheld, name, gpu_name


def _observed(**over: object) -> dict[str, object]:
    record: dict[str, object] = {
        "jobid": "100", "start_s": STARTED, "min_idle_s": 10800, "job_kind": "cpu",
    }
    record.update(over)
    return record


def _remeasured(
    monkeypatch: pytest.MonkeyPatch, verdict: _Verdict | None = None,
    figures: list[_Figure] | None = None, held: _Held | None = None,
    raises: Exception | None = None, data: _Fetch | None = None,
    required: int = 10800,
) -> list[dict[str, object]]:
    seen: list[dict[str, object]] = []

    def verdict_for(
        jobid: str, *args: object, **kwargs: object,
    ) -> tuple[_Verdict, list[str], _Fetch] | None:
        assert jobid == "100"
        assert args == (None, None, None, 1, 5.0, required)
        seen.append(kwargs)
        if raises is not None:
            raise raises
        if verdict is None:
            return None
        fetched = data if data is not None else _Fetch(
            *(figures if figures is not None else [_Figure([0.0] * 240)]),
        )
        return verdict, [], fetched

    def no_card_match(*args: object, **kwargs: object) -> None:
        pytest.fail("a cpu kind record has no card to match")

    monkeypatch.setattr(sweep, "verdict_for", verdict_for)
    monkeypatch.setattr(sweep, "allocations_for", lambda jobids, plan: {"100": held or _Held()})
    monkeypatch.setattr(sweep.allocation, "live_jobs", no_card_match)
    monkeypatch.setattr(sweep.allocation, "unmatched_indices", no_card_match)
    return seen


def _recheck(
    record: dict[str, object] | None = None, plan: _Plan | None = None,
    labels: list[str] | None = None,
) -> str | sweep.Evidence:
    return sweep.recheck(
        _observed() if record is None else record,
        ["cpu-wasteful"] if labels is None else labels,
        cast(sweep.Plan, plan or _Plan()),
    )


def test_cpu_label_is_required_before_fetching(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _remeasured(monkeypatch, _Verdict())
    assert _recheck(labels=["wasteful"]) == "the round does not act on cpu-wasteful"
    assert seen == []


def test_fetch_error_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _remeasured(monkeypatch, raises=sweep.ScopeError("timed out"))
    assert _recheck() == "re-measuring the job before canceling failed: timed out"


def test_missing_telemetry_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _remeasured(monkeypatch)
    assert _recheck() == "re-measuring the job before canceling found no telemetry"


def test_changed_start_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _remeasured(monkeypatch, _Verdict(), held=_Held(start=STARTED + STEP))
    assert _recheck() == "the job's start time changed since it was observed"


def test_missing_start_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _remeasured(monkeypatch, _Verdict(), held=_Held(start=None))
    assert _recheck(_observed(start_s=None)) == (
        "Slurm accounting gave no start time for the job, so its runtime cannot be checked"
    )


def test_runtime_at_the_floor_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    now = int(time.time())
    monkeypatch.setattr(sweep.time, "time", lambda: now)
    held = _Held(start=now - 10800)
    _remeasured(monkeypatch, _Verdict(), held=held)
    assert _recheck(_observed(start_s=held.start)) == (
        "the job has run 3h00m, not more than the runtime floor of 3h00m "
        "(the longer of [sweep] min_elapsed and the window)"
    )


def test_withheld_verdict_is_refused_before_cpu_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    _remeasured(monkeypatch, _Verdict(cpu_name="good", withheld="missing host rows"))
    assert _recheck() == "re-measured, the verdict is withheld (missing host rows)"


def test_nonwasteful_cpu_verdict_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _remeasured(monkeypatch, _Verdict(cpu_name="good"))
    assert _recheck() == "re-measured, its CPU verdict is good, not wasteful"


def test_short_idle_run_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _remeasured(monkeypatch, _Verdict(), figures=[_Figure([0.0] * 100)])
    assert _recheck() == "re-measured, its CPUs are not idle for more than 3h00m: idle 1h39m"


def test_idle_run_must_exceed_required_time_after_skew(monkeypatch: pytest.MonkeyPatch) -> None:
    _remeasured(monkeypatch, _Verdict(), figures=[_Figure([0.0] * 182)])
    assert _recheck() == "re-measured, its CPUs are not idle for more than 3h00m: idle 3h01m"


@pytest.mark.parametrize("cpus", [0, -1])
def test_missing_cpu_count_preserves_evidence_problem(
    monkeypatch: pytest.MonkeyPatch, cpus: int,
) -> None:
    _remeasured(monkeypatch, _Verdict(), held=_Held(cpus=cpus))
    assert _recheck() == (
        "re-measured, its CPUs are not idle for more than 3h00m: "
        "Slurm accounting gave no CPU count for the job"
    )


def test_missing_busy_cores_is_refused_with_complete_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sweep.allocation, "nodes", lambda alloc: ["n1", "n2"])
    data = _Fetch(_Figure([0.0] * 240))
    data.history = _Fetch(_Figure([0.0] * 240), _Figure([0.0] * 240, node="n2"))
    _remeasured(monkeypatch, _Verdict(), held=_Held(nodelist="n1,n2"), data=data)
    assert _recheck() == "re-measured, the busy cores of the job are not known"


def test_one_busy_core_in_a_large_wasteful_job_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verdict = _Verdict()
    data = _Fetch(_Figure([1.5625] * 240))
    held = _Held(cpus=64)
    evidence = sweep.cpu_evidence(cast(policy.VerifyFetch, data), cast(slurm.JobRecord, held))
    assert verdict.cpu_name == "wasteful"
    assert evidence == sweep.CpuEvidence(14340, busy_cores=1.0, skew=60)
    assert evidence.exceeds(10800)
    _remeasured(monkeypatch, verdict, held=held, data=data)
    assert _recheck() == "re-measured, the job uses 1.00 busy core(s), not below 0.5"


def test_busy_core_limit_is_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    _remeasured(monkeypatch, _Verdict(), figures=[_Figure([6.25] * 240)])
    assert _recheck() == "re-measured, the job uses 0.50 busy core(s), not below 0.5"


def test_idle_cpu_count_below_floor_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FourCpuPlan(_Plan):
        cpu_idle_count = 4

    _remeasured(monkeypatch, _Verdict(), held=_Held(cpus=2))
    assert _recheck(plan=_FourCpuPlan()) == (
        "re-measured, 2 CPU(s) are idle, fewer than the 4 of [sweep] cpu_idle_count"
    )


def test_no_series_is_refused_even_if_evidence_qualifies(monkeypatch: pytest.MonkeyPatch) -> None:
    _remeasured(monkeypatch, _Verdict(), figures=[])
    monkeypatch.setattr(
        sweep, "cpu_evidence", lambda data, alloc: sweep.CpuEvidence(14340, busy_cores=0.0),
    )
    assert _recheck() == "re-measured, CPU% has no series to rest on"


def test_idle_cpu_job_confirms_with_host_rows_and_without_card_matching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _remeasured(monkeypatch, _Verdict(), figures=[_Figure([0.1] * 240)])
    assert _recheck() == sweep.Evidence(
        STARTED + 238 * STEP, sweep.job_eff.freshness_limit(STEP),
    )
    assert seen == [{"host_only": True}]


def test_idle_cpu_count_at_floor_confirms(monkeypatch: pytest.MonkeyPatch) -> None:
    class _EightCpuPlan(_Plan):
        cpu_idle_count = 8

    _remeasured(monkeypatch, _Verdict())
    assert _recheck(plan=_EightCpuPlan()) == sweep.Evidence(
        STARTED + 238 * STEP, sweep.job_eff.freshness_limit(STEP),
    )


def test_cpu_evidence_expires_with_the_oldest_newest_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sweep.allocation, "nodes", lambda alloc: ["n1", "n2"])
    _remeasured(
        monkeypatch, _Verdict(),
        figures=[_Figure([0.0] * 240), _Figure([0.0] * 239, node="n2")],
        held=_Held(nodelist="n1,n2"),
    )
    evidence = _recheck()
    limit = sweep.job_eff.freshness_limit(STEP)
    assert evidence == sweep.Evidence(STARTED + 237 * STEP, limit)
    assert isinstance(evidence, sweep.Evidence)
    assert evidence.scraped == STARTED + 237 * STEP
    assert evidence.limit == limit
    assert evidence.expired(STARTED + 237 * STEP + limit) is None
    assert evidence.expired(STARTED + 237 * STEP + limit + 1) == (
        "the re-measured telemetry went stale before the job could be canceled: its "
        "newest sample may have been scraped at %s, so it was fresh only until %s, "
        "and it is %s now"
        % (
            sweep.utcnow(STARTED + 237 * STEP),
            sweep.utcnow(STARTED + 237 * STEP + limit),
            sweep.utcnow(STARTED + 237 * STEP + limit + 1),
        )
    )


def test_cpu_evidence_uses_history_series_instead_of_the_judged_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _Fetch(_Figure([0.0] * 2, offset=238 * STEP))
    data.history = _Fetch(_Figure([0.0] * 239))
    _remeasured(monkeypatch, _Verdict(), data=data)
    assert _recheck() == sweep.Evidence(
        STARTED + 237 * STEP, sweep.job_eff.freshness_limit(STEP),
    )


def test_missing_history_samples_preserve_the_cpu_evidence_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _Fetch(_Figure([0.0] * 240))
    data.history = _Fetch()
    _remeasured(monkeypatch, _Verdict(), data=data)
    assert _recheck() == (
        "re-measured, its CPUs are not idle for more than 3h00m: "
        "CPU% has no samples, so activity on the job's CPUs cannot be ruled out"
    )


def test_record_idle_floor_cannot_be_shortened_by_the_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _remeasured(monkeypatch, _Verdict(), required=14400)
    assert _recheck(_observed(min_idle_s=14400)) == (
        "re-measured, its CPUs are not idle for more than 4h00m: idle 3h59m"
    )


def test_plan_idle_floor_cannot_be_shortened_by_the_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FourHourPlan(_Plan):
        min_idle = "4h"

    _remeasured(monkeypatch, _Verdict(), required=14400)
    assert _recheck(plan=_FourHourPlan()) == (
        "re-measured, its CPUs are not idle for more than 4h00m: idle 3h59m"
    )


@pytest.mark.parametrize("kind", [None, "gpu"])
def test_gpu_records_keep_previous_fetch_and_refusal(
    monkeypatch: pytest.MonkeyPatch, kind: str | None,
) -> None:
    def no_cpu_recheck(*args: object, **kwargs: object) -> None:
        pytest.fail("a gpu kind record must not take the cpu recheck path")

    seen = _remeasured(monkeypatch)
    monkeypatch.setattr(sweep, "_recheck_cpu", no_cpu_recheck)
    record = _observed()
    if kind is None:
        record.pop("job_kind")
    else:
        record["job_kind"] = kind
    assert _recheck(record) == "re-measuring the job before canceling found no telemetry"
    assert seen == [{}]
