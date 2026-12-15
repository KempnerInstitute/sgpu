from collections.abc import Iterable, Sequence
from typing import cast

import pytest

from sgpu.scope import job_eff, policy, slurm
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


def _evidence(data: _Fetch | None, alloc: _Held | None) -> sweep.CpuEvidence:
    return sweep.cpu_evidence(
        cast(policy.VerifyFetch | None, data), cast(slurm.JobRecord | None, alloc),
    )


def _idle_for(*figures: _Figure, cpus: int = 8, nodelist: str = "n1") -> sweep.CpuEvidence:
    return _evidence(_Fetch(*figures), _Held(cpus=cpus, nodelist=nodelist))


@pytest.mark.parametrize("cpus,busy,expected", [
    (1, 0.01, 1),
    (4, 0.07, 4),
    (8, 0.49, 8),
    (8, 0.5, 7),
    (8, 1.0, 6),
    (64, 1.0, 62),
    (2, 3.0, 0),
])
def test_idle_cpus_is_a_proven_minimum(cpus: int, busy: float, expected: int) -> None:
    assert sweep.idle_cpus(cpus, busy) == expected


def test_one_node_low_for_the_whole_fetch_has_the_full_run() -> None:
    assert _idle_for(_Figure([5.0] * 5)) == sweep.CpuEvidence(240, busy_cores=0.4, skew=STEP)


def test_a_busy_sample_in_the_middle_ends_the_previous_run() -> None:
    assert _idle_for(_Figure([0.0, 0.0, 50.0, 0.0, 0.0])) == sweep.CpuEvidence(
        60, busy_cores=0.8, skew=STEP,
    )


def test_a_busy_newest_sample_has_no_low_cpu_run() -> None:
    assert _idle_for(_Figure([0.0, 0.0, 60.0])) == sweep.CpuEvidence(
        0, busy_cores=1.6, skew=STEP,
    )


def test_two_nodes_share_only_the_overlap_of_their_runs() -> None:
    evidence = _idle_for(
        _Figure([0.0] * 5),
        _Figure([50.0, 0.0, 0.0, 0.0, 0.0], node="n2", offset=STEP),
        nodelist="n1,n2",
    )
    assert evidence == sweep.CpuEvidence(120, busy_cores=0.8, skew=STEP)


def test_two_nodes_with_no_overlap_have_no_shared_run() -> None:
    evidence = _idle_for(
        _Figure([0.0] * 3),
        _Figure([0.0] * 3, node="n2", offset=3 * STEP),
        nodelist="n1,n2",
    )
    assert evidence == sweep.CpuEvidence(0, busy_cores=0.0, skew=STEP)


def test_busy_cores_uses_the_one_node_mean_and_total_cpu_count() -> None:
    assert _idle_for(_Figure([2.0, 6.0]), cpus=100) == sweep.CpuEvidence(
        60, busy_cores=4.0, skew=STEP,
    )


def test_busy_cores_uses_the_largest_node_mean_with_the_total_cpu_count() -> None:
    evidence = _idle_for(
        _Figure([2.0, 4.0]), _Figure([6.0, 8.0], node="n2"), cpus=100, nodelist="n1,n2",
    )
    assert evidence == sweep.CpuEvidence(60, busy_cores=7.0, skew=STEP)


@pytest.mark.parametrize("cpus", [0, -1])
def test_no_cpu_count_leaves_both_measurements_unknown(cpus: int) -> None:
    assert _idle_for(_Figure([0.0] * 5), cpus=cpus) == sweep.CpuEvidence(
        None, "Slurm accounting gave no CPU count for the job", skew=STEP,
    )


def test_no_cpu_count_is_reported_even_when_the_newest_sample_is_stale() -> None:
    figure = _Figure([0.0] * 5)
    figure.flags = [job_eff.STALE]
    assert _idle_for(figure, cpus=0) == sweep.CpuEvidence(
        None, "Slurm accounting gave no CPU count for the job",
    )


def test_a_stale_newest_sample_leaves_the_run_unknown_but_keeps_busy_cores() -> None:
    figure = _Figure([5.0] * 5)
    figure.flags = [job_eff.STALE]
    assert _idle_for(figure) == sweep.CpuEvidence(
        None, "the newest CPU% sample is stale on n1", busy_cores=0.4,
    )


def test_a_missing_node_series_names_the_node_and_leaves_busy_cores_unknown() -> None:
    assert _idle_for(_Figure([5.0] * 5), nodelist="n1,n2") == sweep.CpuEvidence(
        None, "CPU% has no valid sample on n2, so activity there cannot be ruled out",
    )


def test_a_failed_cpu_query_leaves_the_run_unknown_but_keeps_busy_cores() -> None:
    data = _Fetch(_Figure([5.0] * 5))
    data.failed = {policy.CPU_HEADER: "timed out"}
    evidence = _evidence(data, _Held())
    assert (evidence.seconds, evidence.busy_cores, evidence.skew) == (None, 0.4, 0)
    assert "CPU%" in evidence.problem
    assert "cannot be ruled out" in evidence.problem


def test_every_cpu_reading_invalid_leaves_the_run_unknown() -> None:
    data = _Fetch()
    data.unread = {policy.CPU_HEADER: "invalid"}
    assert _evidence(data, _Held()) == sweep.CpuEvidence(
        None, "every CPU% reading is invalid, so activity on the job's CPUs cannot be ruled out",
    )


@pytest.mark.parametrize("failed,unread,problem", [
    ({"CPU%": "CPU% query timed out"}, {}, "CPU% query timed out"),
    ({}, {"CPU%": "every CPU% reading is invalid"}, "every CPU% reading is invalid"),
])
def test_cpu_refusals_preserve_reasons_that_already_name_the_metric(
    failed: dict[str, str], unread: dict[str, str], problem: str,
) -> None:
    data = _Fetch(_Figure([5.0] * 5))
    data.failed = failed
    data.unread = unread
    assert _evidence(data, _Held()) == sweep.CpuEvidence(
        None, "%s, so activity on the job's CPUs cannot be ruled out" % problem, busy_cores=0.4,
    )


def test_no_fetch_is_not_read_as_idle() -> None:
    assert _evidence(None, _Held()) == sweep.CpuEvidence(
        None, "CPU% has no samples, so activity on the job's CPUs cannot be ruled out",
    )


def test_no_cpu_figure_is_not_read_as_idle() -> None:
    assert _evidence(_Fetch(), _Held()) == sweep.CpuEvidence(
        None, "CPU% has no samples, so activity on the job's CPUs cannot be ruled out",
    )


def test_no_allocation_leaves_the_run_and_busy_cores_unknown() -> None:
    assert _evidence(_Fetch(_Figure([5.0] * 5)), None) == sweep.CpuEvidence(
        None, "Slurm accounting gave no allocation for the job",
    )


def test_no_start_time_leaves_the_run_unknown_but_keeps_busy_cores() -> None:
    assert _evidence(_Fetch(_Figure([5.0] * 5)), _Held(start=None)) == sweep.CpuEvidence(
        None, "Slurm accounting gave no start time for the job", busy_cores=0.4,
    )


def test_an_unknown_newest_reading_is_not_read_as_idle() -> None:
    figure = _Figure([5.0] * 5, unknown={STARTED + 4 * STEP})
    assert _idle_for(figure) == sweep.CpuEvidence(
        None, "the newest CPU% sample on n1 is not a valid reading", busy_cores=0.4,
    )


def test_an_unknown_middle_reading_ends_the_previous_run() -> None:
    figure = _Figure([5.0] * 5, unknown={STARTED + 2 * STEP})
    assert _idle_for(figure) == sweep.CpuEvidence(60, busy_cores=0.4, skew=STEP)


def test_a_missing_active_cutoff_cannot_time_the_run() -> None:
    assert _idle_for(_Figure([5.0] * 5, limit=None)) == sweep.CpuEvidence(
        None, "CPU% has no samples to time idleness from", busy_cores=0.4,
    )


def test_the_active_cutoff_decides_which_samples_end_the_run() -> None:
    assert _idle_for(_Figure([5.0, 20.0, 5.0, 5.0], limit=15.0)) == sweep.CpuEvidence(
        60, busy_cores=0.7, skew=STEP,
    )


def test_history_times_the_run_but_the_judged_window_supplies_busy_cores() -> None:
    data = _Fetch(_Figure([5.0, 5.0], offset=3 * STEP))
    data.history = _Fetch(_Figure([9.0, 9.0, 9.0, 5.0, 5.0]))
    assert _evidence(data, _Held()) == sweep.CpuEvidence(240, busy_cores=0.4, skew=STEP)


def test_a_failed_history_query_is_not_hidden_by_the_judged_window() -> None:
    data = _Fetch(_Figure([5.0] * 5))
    data.history = _Fetch(_Figure([5.0] * 5))
    data.history.failed = {policy.CPU_HEADER: "timed out"}
    evidence = _evidence(data, _Held())
    assert (evidence.seconds, evidence.busy_cores, evidence.skew) == (None, 0.4, 0)
    assert "CPU%" in evidence.problem
    assert "cannot be ruled out" in evidence.problem


def test_node_names_match_by_short_host_name() -> None:
    assert _idle_for(_Figure([5.0] * 5, node="n1.example.org")) == sweep.CpuEvidence(
        240, busy_cores=0.4, skew=STEP,
    )


def test_allocation_node_names_also_match_by_short_host_name() -> None:
    assert _idle_for(_Figure([5.0] * 5), nodelist="n1.example.org") == sweep.CpuEvidence(
        240, busy_cores=0.4, skew=STEP,
    )


def test_the_largest_node_step_is_the_skew() -> None:
    evidence = _idle_for(
        _Figure([5.0] * 5), _Figure([5.0] * 3, node="n2", step=120), nodelist="n1,n2",
    )
    assert evidence == sweep.CpuEvidence(240, busy_cores=0.4, skew=120)
    assert not evidence.exceeds(120)
    assert evidence.exceeds(119)


def test_an_unknown_run_never_exceeds_a_required_duration() -> None:
    evidence = _evidence(None, _Held())
    assert (evidence.seconds, evidence.busy_cores, evidence.skew) == (None, None, 0)
    assert not evidence.exceeds(0)


def test_the_run_never_reaches_back_before_the_job_started() -> None:
    assert _evidence(_Fetch(_Figure([5.0] * 5)), _Held(start=STARTED + 30)) == sweep.CpuEvidence(
        210, busy_cores=0.4, skew=STEP,
    )


def test_more_samples_than_the_cadence_allows_are_refused() -> None:
    assert _idle_for(_Figure([5.0] * 5, expected=4)) == sweep.CpuEvidence(
        None, "CPU% on n1 has 5 samples where its 60s cadence has room for 4", busy_cores=0.4,
    )


def test_a_run_longer_than_the_fetch_is_refused() -> None:
    assert _evidence(_Fetch(_Figure([5.0] * 5), span=120), _Held()) == sweep.CpuEvidence(
        None, "CPU% on n1 reads 240s idle in a 120s fetch", busy_cores=0.4,
    )
