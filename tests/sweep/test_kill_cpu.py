import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from sgpu.sweep import disruption, kill_jobs, scheduler, settings, vocabulary
from sgpu.sweep.decision import Decision
from sgpu.sweep.sweep import Evidence

NODES = frozenset(("n1", "n2", "n3", "n4"))
CPU_LABELS = ["cpu-wasteful"]
NEEDS_CPU = "[kill] labels: 'cpu-wasteful' needs [sweep] cpu_jobs = true"
NO_SECOND_SOURCE = "no second source for the CPU time"


@pytest.fixture(autouse=True)
def _configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "allowlist.toml"
    path.write_text('[kill.only]\npartitions = ["gpu"]\n')
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    monkeypatch.delenv("SGPU_SWEEP_NEVER_KILL", raising=False)
    monkeypatch.delenv("SGPU_SWEEP_KILL_LABELS", raising=False)
    settings._CONFIG_CACHE.clear()


@pytest.fixture(autouse=True)
def _no_real_slurm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        kill_jobs.disruption, "node_states",
        lambda *args, **kwargs: disruption.NodeStates({}, NODES, True),
    )
    monkeypatch.setattr(kill_jobs, "expand_nodelist", lambda hosts, timeout: ["n1"])
    monkeypatch.setattr(kill_jobs.allocation, "node_kinds", lambda hosts, timeout: {"n1": "cpu"})


def _observation(jobid: str = "100", kind: str = "cpu", **extra: Any) -> dict[str, Any]:
    cpu = kind == "cpu"
    record = {
        "run_id": "R1", "partition": "gpu", "jobid": jobid,
        "name": "train", "user": "alice", "account": "lab",
        "label": "cpu-wasteful" if cpu else "wasteful",
        "verdict": "cpu-wasteful" if cpu else "wasteful", "withheld": "",
        "qualified": not cpu, "gpu_qualified": False, "cpu_qualified": cpu,
        "job_kind": kind, "cpus_alloc": 8,
        "summary": "never ran", "observed_at": "R1", "window": "180m",
        "start_s": 1_790_000_000, "gpus_alloc": 0 if cpu else 1, "nodes": 1,
    }
    record.update(extra)
    return record


def _now(jobid: str = "100", **extra: Any) -> scheduler.JobNow:
    values: dict[str, Any] = {
        "jobid": jobid, "states": ("RUNNING",), "user": "alice", "account": "lab",
        "partition": "gpu", "start": 1_790_000_000, "nodes": 1,
        "nodelist": "n1", "gpus": 0, "cpus": 8,
    }
    values.update(extra)
    return scheduler.JobNow(**values)


class _Scheduler:
    def __init__(self, *live: scheduler.JobNow) -> None:
        self.live = {job.jobid: job for job in live}
        self.asked: list[list[str]] = []
        self.cancelled: list[str] = []

    def jobs(self, jobids: Iterable[str]) -> dict[str, scheduler.JobNow]:
        wanted = list(jobids)
        self.asked.append(wanted)
        return {jobid: self.live[jobid] for jobid in wanted if jobid in self.live}

    def cancel(self, job: scheduler.JobNow) -> scheduler.Cancelled:
        self.cancelled.append(job.target)
        return scheduler.Cancelled(
            vocabulary.CONFIRMED, "canceled %s; now CANCELLED" % job.target,
        )


def _still_idle(record: dict[str, Any], labels: list[str]) -> Evidence:
    return Evidence(int(time.time()), 3600)


def _execute(records: list[dict[str, Any]], slurm: _Scheduler, **extra: Any) -> list[Decision]:
    return kill_jobs.decide(
        records, execute=True, scheduler=slurm, spare=[], recheck=_still_idle, **extra,
    )


@pytest.mark.parametrize("source", ["config", "environment", "flag"])
@pytest.mark.parametrize("partition", ["", "gpu"])
def test_cpu_labels_require_cpu_jobs(
    source: str, partition: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "labels.toml"
    table = "kill.gpu" if partition else "kill"
    path.write_text(f'[{table}]\nlabels = ["cpu-wasteful"]\n' if source == "config" else "")
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    monkeypatch.setattr(kill_jobs, "_cpu_jobs", lambda: False)
    if source == "environment":
        monkeypatch.setenv(kill_jobs.LABELS_ENV, "cpu-wasteful")
    settings._CONFIG_CACHE.clear()
    with pytest.raises(settings.ConfigError, match=f"^{re.escape(NEEDS_CPU)}$"):
        kill_jobs.kill_labels(partition, flag=CPU_LABELS if source == "flag" else None)


@pytest.mark.parametrize("source", ["config", "environment", "flag"])
def test_cpu_labels_accepted(
    source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "enabled.toml"
    path.write_text('[kill]\nlabels = ["cpu-wasteful"]\n' if source == "config" else "")
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    monkeypatch.setattr(kill_jobs, "_cpu_jobs", lambda: True)
    if source == "environment":
        monkeypatch.setenv(kill_jobs.LABELS_ENV, "cpu-wasteful")
    settings._CONFIG_CACHE.clear()
    assert kill_jobs.kill_labels(flag=CPU_LABELS if source == "flag" else None) == CPU_LABELS


def test_gpu_labels_do_not_read_sweep(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected() -> bool:
        pytest.fail("GPU labels must not read sweep settings")

    monkeypatch.setattr(kill_jobs, "_cpu_jobs", unexpected)
    assert kill_jobs.kill_labels(flag=["wasteful"]) == ["wasteful"]


def test_cpu_label_selects_cpu_record() -> None:
    record = _observation()
    assert kill_jobs.selects(record, "cpu-wasteful") is True
    rows = kill_jobs.decide([record], spare=[], labels=CPU_LABELS)
    assert [(row.status, row.outcome, row.detail) for row in rows] == [
        ("planned", "selected", NO_SECOND_SOURCE),
    ]


@pytest.mark.parametrize("label", ["wasteful", "gpu-wasteful"])
def test_gpu_label_does_not_select_cpu_record(label: str) -> None:
    record = _observation(qualified=True, gpu_qualified=True)
    assert kill_jobs.selects(record, label) is False
    assert kill_jobs.decide([record], spare=[], labels=[label]) == []


def test_cpu_label_does_not_select_gpu_record() -> None:
    record = _observation(kind="gpu", cpu_qualified=True)
    assert kill_jobs.selects(record, "cpu-wasteful") is False
    assert kill_jobs.decide([record], spare=[], labels=CPU_LABELS) == []


@pytest.mark.parametrize("kind", [None, ""])
def test_legacy_record_is_selected_by_wasteful(kind: str | None) -> None:
    record = _observation(kind="gpu")
    if kind is None:
        del record["job_kind"]
    else:
        record["job_kind"] = kind
    assert kill_jobs.selects(record, "wasteful") is True
    rows = kill_jobs.decide([record], spare=[], labels=["wasteful"])
    assert [(row.status, row.outcome, row.detail) for row in rows] == [("planned", "selected", "")]


@pytest.mark.parametrize(
    ("tres", "cpus"),
    [("cpu=16,mem=16G,node=1,billing=16", 16), ("mem=16G,node=1", 0),
     ("billing=4,cpu=4,mem=8G", 4)],
)
def test_job_from_reads_cpu_allocation(tres: str, cpus: int) -> None:
    job = scheduler.job_from({"job_id": 100, "job_state": ["RUNNING"], "tres_alloc_str": tres})
    assert job is not None
    assert job.cpus == cpus


def test_cpu_revalidate_refuses_gpu_allocation() -> None:
    assert kill_jobs.revalidate(_observation(), _now(gpus=2), settings.Gate("kill")) == (
        "the job holds 2 GPU(s) now and was observed as a CPU job"
    )


@pytest.mark.parametrize("observed", [0, -1, 16, None])
def test_cpu_revalidate_refuses_cpu_count(observed: int | None) -> None:
    record = _observation(cpus_alloc=observed)
    if observed is None:
        del record["cpus_alloc"]
    expected = 0 if observed is None else observed
    assert kill_jobs.revalidate(record, _now(), settings.Gate("kill")) == (
        f"the job holds 8 CPU(s) now and held {expected} when observed"
    )


def test_cpu_revalidate_refuses_node_count() -> None:
    assert kill_jobs.revalidate(_observation(), _now(nodes=2), settings.Gate("kill")) == (
        "the job spans 2 node(s) now and spanned 1 when observed"
    )


def test_cpu_revalidate_refuses_unlisted_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kill_jobs, "expand_nodelist", lambda hosts, timeout: [])
    assert kill_jobs.revalidate(_observation(), _now(), settings.Gate("kill")) == (
        "the job's nodes ('n1') could not be listed, "
        "so it is not known whether the job runs on a GPU node"
    )


def test_cpu_revalidate_refuses_missing_node_record(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kill_jobs.allocation, "node_kinds", lambda hosts, timeout: {})
    assert kill_jobs.revalidate(_observation(), _now(), settings.Gate("kill")) == (
        "no node record for n1, so it is not known whether the job runs on a GPU node"
    )


def test_cpu_revalidate_refuses_gpu_node(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kill_jobs.allocation, "node_kinds", lambda hosts, timeout: {"n1": "gpu"})
    assert kill_jobs.revalidate(_observation(), _now(), settings.Gate("kill")) == (
        "the job runs on GPU node n1; a CPU job on a GPU node is not canceled"
    )


def test_cpu_revalidate_checks_every_expanded_node(monkeypatch: pytest.MonkeyPatch) -> None:
    def expand(hosts: str, timeout: int) -> list[str]:
        assert (hosts, timeout) == ("n[1-2]", 60)
        return ["n1", "n2"]

    def kinds(hosts: list[str], timeout: int) -> dict[str, str]:
        assert (hosts, timeout) == (["n1", "n2"], 60)
        return {"n1": "cpu", "n2": "gpu"}

    monkeypatch.setattr(kill_jobs, "expand_nodelist", expand)
    monkeypatch.setattr(kill_jobs.allocation, "node_kinds", kinds)
    assert kill_jobs.revalidate(
        _observation(nodes=2), _now(nodes=2, nodelist="n[1-2]"), settings.Gate("kill"),
    ) == "the job runs on GPU node n2; a CPU job on a GPU node is not canceled"


def test_cpu_revalidate_passes_cpu_node() -> None:
    assert kill_jobs.revalidate(_observation(), _now(), settings.Gate("kill")) is None


def test_cpu_revalidate_does_not_apply_partly_idle_check() -> None:
    record = _observation(gpus_alloc=2, gpus_idle=1)
    assert kill_jobs.revalidate(record, _now(), settings.Gate("kill")) is None


def test_cpu_revalidate_applies_gate_last() -> None:
    gate = settings.Gate.of(["alice"], "kill")
    assert kill_jobs.revalidate(_observation(), _now(), gate) == (
        "user alice is on the [kill.never] list")
    assert kill_jobs.revalidate(_observation(), _now(gpus=1), gate) == (
        "the job holds 1 GPU(s) now and was observed as a CPU job"
    )


def test_gpu_revalidate_does_not_read_node_kinds(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(hosts: list[str], timeout: int) -> dict[str, str]:
        pytest.fail("GPU revalidation must not read node kinds")

    monkeypatch.setattr(kill_jobs.allocation, "node_kinds", unexpected)
    assert kill_jobs.revalidate(_observation(kind="gpu"), _now(gpus=1), settings.Gate("kill")) is None


def test_cpu_revalidate_refuses_missing_job() -> None:
    assert kill_jobs.revalidate(_observation(), None, settings.Gate("kill")) == (
        "Slurm no longer lists the job, so there is nothing to cancel"
    )


def test_cpu_revalidate_refuses_nonrunning_job() -> None:
    assert kill_jobs.revalidate(_observation(), _now(states=("PENDING",)), settings.Gate("kill")) == (
        "the job is PENDING now, not RUNNING"
    )


def test_cpu_revalidate_refuses_changed_user() -> None:
    assert kill_jobs.revalidate(_observation(), _now(user="bob"), settings.Gate("kill")) == (
        "the job belongs to 'bob' now and to 'alice' when observed"
    )


def test_cpu_revalidate_refuses_changed_partition() -> None:
    assert kill_jobs.revalidate(_observation(), _now(partition="cpu"), settings.Gate("kill")) == (
        "the job runs in partition 'cpu' now and ran in 'gpu' when observed"
    )


def test_cpu_revalidate_refuses_changed_account() -> None:
    assert kill_jobs.revalidate(_observation(), _now(account="other"), settings.Gate("kill")) == (
        "the job is charged to 'other' now and was charged to 'lab' when observed"
    )


def test_cpu_revalidate_refuses_changed_start() -> None:
    assert kill_jobs.revalidate(_observation(), _now(start=1_790_000_001), settings.Gate("kill")) == (
        "the job started at 1790000001 and the observation was of a start at 1790000000, "
        "so it was requeued or restarted since"
    )


def test_cpu_revalidate_refuses_missing_start() -> None:
    record = _observation()
    del record["start_s"]
    assert kill_jobs.revalidate(record, _now(), settings.Gate("kill")) == (
        "the observation does not record when the job started, so a requeue since "
        "cannot be ruled out; sweep again before canceling"
    )


def test_cpu_revalidate_refuses_heterogeneous_job() -> None:
    assert kill_jobs.revalidate(_observation(), _now(het_job_id=200), settings.Gate("kill")) == (
        "the job is a component of heterogeneous job 200, and canceling one component is not supported"
    )


BOTH = ["wasteful", "cpu-wasteful"]


def _shown(rows: list[Decision]) -> list[tuple[str, str, str, str]]:
    return [(row.jobid, row.status, row.outcome, row.detail) for row in rows]


def test_dry_run_plans_a_cpu_record_with_the_second_source_reason() -> None:
    rows = kill_jobs.decide([_observation("100"), _observation("200", kind="gpu")],
                            spare=[], labels=BOTH)
    assert _shown(rows) == [
        ("100", vocabulary.PLANNED, vocabulary.SELECTED, NO_SECOND_SOURCE),
        ("200", vocabulary.PLANNED, vocabulary.SELECTED, ""),
    ]


def test_dry_run_leaves_out_a_cpu_record_that_no_label_selects() -> None:
    rows = kill_jobs.decide([_observation("100"), _observation("200", kind="gpu")],
                            spare=[], labels=["wasteful"])
    assert _shown(rows) == [("200", vocabulary.PLANNED, vocabulary.SELECTED, "")]


@pytest.mark.usefixtures("cancels_jobs")
def test_execute_never_cancels_a_cpu_record() -> None:
    slurm, journal = _Scheduler(_now()), []
    rows = _execute([_observation()], slurm, labels=CPU_LABELS, journal=journal.append,
                    warned=lambda record: None)
    assert _shown(rows) == [("100", vocabulary.PLANNED, vocabulary.SELECTED, NO_SECOND_SOURCE)]
    assert slurm.cancelled == []
    assert _shown(journal) == _shown(rows)
    assert kill_jobs.CPU_SECOND_SOURCE is False


@pytest.mark.usefixtures("cancels_jobs")
def test_execute_refuses_a_cpu_record_on_a_gpu_node(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kill_jobs.allocation, "node_kinds", lambda hosts, timeout: {"n1": "gpu"})
    slurm = _Scheduler(_now())
    rows = _execute([_observation()], slurm, labels=CPU_LABELS, warned=lambda record: None)
    assert _shown(rows) == [
        ("100", vocabulary.SKIPPED, vocabulary.SKIPPED,
         "the job runs on GPU node n1; a CPU job on a GPU node is not canceled")]
    assert slurm.cancelled == []


@pytest.mark.usefixtures("cancels_jobs")
def test_execute_still_cancels_a_gpu_record_of_the_same_round() -> None:
    slurm = _Scheduler(_now("100"), _now("200", gpus=1, cpus=4))
    rows = _execute([_observation("100"), _observation("200", kind="gpu")], slurm, labels=BOTH,
                    warned=lambda record: None)
    assert [(row.jobid, row.status) for row in rows] == [
        ("100", vocabulary.PLANNED), ("200", vocabulary.DONE)]
    assert slurm.cancelled == ["200"]


@pytest.mark.usefixtures("cancels_jobs")
def test_the_cap_leaves_out_cpu_records() -> None:
    slurm = _Scheduler(_now("100"), _now("101"), _now("200", gpus=1, cpus=4))
    rows = _execute([_observation("100"), _observation("101"), _observation("200", kind="gpu")], slurm,
                    labels=BOTH, warned=lambda record: None, max_kills=1)
    assert [(row.jobid, row.status) for row in rows] == [
        ("100", vocabulary.PLANNED), ("101", vocabulary.PLANNED), ("200", vocabulary.DONE)]
    assert slurm.cancelled == ["200"]


@pytest.mark.usefixtures("cancels_jobs")
def test_the_cap_counts_gpu_records() -> None:
    slurm = _Scheduler(_now("100"), _now("200", gpus=1, cpus=4), _now("201", gpus=1, cpus=4))
    records = [_observation("100"), _observation("200", kind="gpu"), _observation("201", kind="gpu")]
    with pytest.raises(kill_jobs.TooMany, match="2 jobs qualify"):
        _execute(records, slurm, labels=BOTH, warned=lambda record: None, max_kills=1)
    assert slurm.cancelled == []


def test_uncounted_compares_the_cpu_side_with_its_own_counter() -> None:
    health = {"cpu_qualified_jobs": 0, "qualified_jobs": 5}
    assert kill_jobs.uncounted([_observation()], health, CPU_LABELS) == kill_jobs.UNCOUNTED % (
        1, "cpu-wasteful", "cpu_qualified_jobs", "0")


def test_uncounted_refuses_a_snapshot_with_no_cpu_counter() -> None:
    assert kill_jobs.uncounted([_observation()], {"qualified_jobs": 5}, CPU_LABELS) == (
        kill_jobs.UNCOUNTED % (1, "cpu-wasteful", "cpu_qualified_jobs", "null"))


def test_uncounted_passes_when_each_side_is_counted() -> None:
    records = [_observation("100"), _observation("200", kind="gpu")]
    assert kill_jobs.uncounted(records, {"cpu_qualified_jobs": 1, "qualified_jobs": 1}, BOTH) is None


def test_uncounted_names_the_gpu_side_when_only_that_side_is_short() -> None:
    records = [_observation("100"), _observation("200", kind="gpu")]
    health = {"cpu_qualified_jobs": 1, "qualified_jobs": 0}
    assert kill_jobs.uncounted(records, health, BOTH) == kill_jobs.UNCOUNTED % (
        1, "wasteful", "qualified_jobs", "0")


def test_uncounted_keeps_cpu_records_out_of_the_gpu_side() -> None:
    records = [_observation("100"), _observation("101")]
    assert kill_jobs.uncounted(records, {"cpu_qualified_jobs": 2, "qualified_jobs": 0}, BOTH) is None
