import contextlib
import sqlite3
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from sgpu.sweep import (
    decision,
    disruption,
    kill_jobs,
    load_store,
    pipeline,
    query,
    records,
    scheduler,
    settings,
    vocabulary,
)
from sgpu.sweep.decision import Decision
from sgpu.sweep.sweep import Evidence

NODES = frozenset(("n1", "n2", "n3", "n4"))
CPU_LABELS = ["cpu-wasteful"]
STARTED = 1_790_000_000
NO_SECOND_SOURCE = "no second source for the CPU time"


@pytest.fixture(autouse=True)
def _configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "allowlist.toml"
    path.write_text('[kill.only]\npartitions = ["gpu"]\n')
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    monkeypatch.delenv("SGPU_SWEEP_NEVER_KILL", raising=False)
    monkeypatch.delenv("SGPU_SWEEP_KILL_LABELS", raising=False)
    monkeypatch.setattr(kill_jobs, "_cpu_jobs", lambda: True)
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
        "start_s": STARTED, "gpus_alloc": 0 if cpu else 1, "nodes": 1,
    }
    record.update(extra)
    return record


def _now(jobid: str = "100", **extra: Any) -> scheduler.JobNow:
    values: dict[str, Any] = {
        "jobid": jobid, "states": ("RUNNING",), "user": "alice", "account": "lab",
        "partition": "gpu", "start": STARTED, "nodes": 1,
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
        return scheduler.Cancelled(vocabulary.CONFIRMED, "canceled %s; now CANCELLED" % job.target)


def _still_idle(record: dict[str, Any], labels: list[str]) -> Evidence:
    return Evidence(int(time.time()), 3600)


def _shown(rows: list[Decision]) -> list[tuple[str, str, str, str]]:
    return [(row.jobid, row.status, row.outcome, row.detail) for row in rows]


def _stamp(age_s: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - age_s))


def _store(tmp_path: Path) -> str:
    path = str(tmp_path / "idle.sqlite3")
    with contextlib.closing(load_store.connect(path)):
        pass
    return path


def _sent(path: str, jobid: str = "100", start: int = STARTED, age_s: float = 25 * 3600,
          status: str = vocabulary.DONE, source: str = "cpu-wasteful") -> str:
    stamp = _stamp(age_s)
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.execute(
            "INSERT INTO job_actions (jobid, user, start_s, action, status, decided_at, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (jobid, "alice", start, decision.EMAIL, status, stamp, source))
        db.commit()
    return stamp


def test_cpu_grace_default() -> None:
    assert kill_jobs.KillSettings().cpu_grace == "24h"


@pytest.mark.parametrize("grace", ["24h", "90m"])
def test_cpu_grace_accepts_positive_duration(grace: str) -> None:
    assert kill_jobs.KillSettings(cpu_grace=grace).cpu_grace == grace


@pytest.mark.parametrize("grace", ["", "0", "0s", "soon", 24])
def test_cpu_grace_refuses_invalid_duration(grace: Any) -> None:
    with pytest.raises(settings.ConfigError, match="^cpu_grace must be a duration above 0"):
        kill_jobs.KillSettings(cpu_grace=grace)


def test_cpu_grace_from_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "grace.toml"
    path.write_text('[kill]\ncpu_grace = "12h"\n')
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    settings._CONFIG_CACHE.clear()
    assert kill_jobs.kill_settings().cpu_grace == "12h"


def test_first_warning_without_notice(tmp_path: Path) -> None:
    path = _store(tmp_path)
    with contextlib.closing(sqlite3.connect(path)) as db:
        assert query.first_warning(db, "100", STARTED) is None


def test_first_warning_sent_notice(tmp_path: Path) -> None:
    path = _store(tmp_path)
    stamp = _sent(path)
    with contextlib.closing(sqlite3.connect(path)) as db:
        assert query.first_warning(db, "100", STARTED) == stamp


def test_first_warning_ignores_planned_notice(tmp_path: Path) -> None:
    path = _store(tmp_path)
    _sent(path, status=vocabulary.PLANNED)
    with contextlib.closing(sqlite3.connect(path)) as db:
        assert query.first_warning(db, "100", STARTED) is None


def test_first_warning_ignores_other_source(tmp_path: Path) -> None:
    path = _store(tmp_path)
    _sent(path, source="wasteful")
    with contextlib.closing(sqlite3.connect(path)) as db:
        assert query.first_warning(db, "100", STARTED) is None


def test_first_warning_matches_explicit_source(tmp_path: Path) -> None:
    path = _store(tmp_path)
    stamp = _sent(path, source="wasteful")
    with contextlib.closing(sqlite3.connect(path)) as db:
        assert query.first_warning(db, "100", STARTED, source="wasteful") == stamp


def test_first_warning_ignores_earlier_run(tmp_path: Path) -> None:
    path = _store(tmp_path)
    _sent(path, start=STARTED - 3600)
    with contextlib.closing(sqlite3.connect(path)) as db:
        assert query.first_warning(db, "100", STARTED) is None


def test_first_warning_ignores_other_job(tmp_path: Path) -> None:
    path = _store(tmp_path)
    _sent(path, jobid="101")
    with contextlib.closing(sqlite3.connect(path)) as db:
        assert query.first_warning(db, "100", STARTED) is None


@pytest.mark.parametrize("start", [None, 0])
def test_first_warning_requires_start(tmp_path: Path, start: int | None) -> None:
    path = _store(tmp_path)
    _sent(path)
    with contextlib.closing(sqlite3.connect(path)) as db:
        assert query.first_warning(db, "100", start) is None


def test_first_warning_without_table(tmp_path: Path) -> None:
    with contextlib.closing(sqlite3.connect(tmp_path / "empty.sqlite3")) as db:
        assert query.first_warning(db, "100", STARTED) is None


@pytest.mark.parametrize("column", ["source", "start_s"])
def test_first_warning_without_required_column(tmp_path: Path, column: str) -> None:
    fields = {
        "jobid": "TEXT", "start_s": "INTEGER", "action": "TEXT",
        "status": "TEXT", "decided_at": "TEXT", "source": "TEXT",
    }
    definitions = ", ".join(f"{name} {kind}" for name, kind in fields.items() if name != column)
    with contextlib.closing(sqlite3.connect(tmp_path / "legacy.sqlite3")) as db:
        db.execute(f"CREATE TABLE job_actions ({definitions})")
        assert query.first_warning(db, "100", STARTED) is None


@pytest.mark.parametrize(
    ("first", "expected"),
    [(None, "no warning sent"), ("not a time", "no warning sent")],
)
def test_warned_block_requires_time(first: str | None, expected: str) -> None:
    assert kill_jobs.warned_block(first, "24h", 1_790_000_000) == expected


@pytest.mark.parametrize(
    ("age", "grace", "expected"),
    [
        (3600, "24h", "warned less than 24h ago"),
        (25 * 3600, "24h", None),
        (24 * 3600, "24h", None),
        (3600, "90m", "warned less than 90m ago"),
        (90 * 60, "90m", None),
    ],
)
def test_warned_block_grace_boundary(age: int, grace: str, expected: str | None) -> None:
    now = 1_790_000_000
    first = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - age))
    assert kill_jobs.warned_block(first, grace, now) == expected


def test_notice_check_missing_store(tmp_path: Path) -> None:
    record = _observation()
    check = kill_jobs.notice_check(str(tmp_path / "missing.sqlite3"), "24h", [record])
    assert check(record) == "no warning sent"
    assert (tmp_path / "missing.sqlite3").exists() is False


def test_notice_check_without_notice(tmp_path: Path) -> None:
    record = _observation()
    check = kill_jobs.notice_check(_store(tmp_path), "24h", [record])
    assert check(record) == "no warning sent"


def test_notice_check_old_notice(tmp_path: Path) -> None:
    path = _store(tmp_path)
    _sent(path)
    record = _observation()
    check = kill_jobs.notice_check(path, "24h", [record])
    assert check(record) is None


def test_notice_check_recent_notice(tmp_path: Path) -> None:
    path = _store(tmp_path)
    _sent(path, age_s=3600)
    record = _observation()
    check = kill_jobs.notice_check(path, "24h", [record])
    assert check(record) == "warned less than 24h ago"


def test_notice_check_requeued_job(tmp_path: Path) -> None:
    path = _store(tmp_path)
    _sent(path, start=STARTED - 3600)
    record = _observation()
    check = kill_jobs.notice_check(path, "24h", [record])
    assert check(record) == "no warning sent"


def test_notice_check_unreadable_store(tmp_path: Path) -> None:
    path = tmp_path / "invalid.sqlite3"
    path.write_text("not an SQLite database")
    record = _observation()
    check = kill_jobs.notice_check(str(path), "24h", [record])
    assert check(record) == (
        "the notice history could not be read (DatabaseError: file is not a database), "
        "so a warning to the owner is not known"
    )


def test_decide_warning_refusal_before_scheduler() -> None:
    slurm = _Scheduler(_now())
    rows = kill_jobs.decide(
        [_observation()], spare=[], labels=CPU_LABELS, scheduler=slurm,
        warned=lambda record: "warned less than 24h ago",
    )
    assert _shown(rows) == [("100", "skipped", "skipped", "warned less than 24h ago")]
    assert slurm.asked == []


def test_decide_warning_allows_cpu() -> None:
    rows = kill_jobs.decide(
        [_observation()], spare=[], labels=CPU_LABELS, scheduler=_Scheduler(_now()),
        warned=lambda record: None,
    )
    assert _shown(rows) == [("100", "planned", "selected", NO_SECOND_SOURCE)]


def test_decide_dry_run_without_warning_check() -> None:
    rows = kill_jobs.decide(
        [_observation()], spare=[], labels=CPU_LABELS, scheduler=_Scheduler(_now()), warned=None,
    )
    assert _shown(rows) == [("100", "planned", "selected", NO_SECOND_SOURCE)]


def test_decide_gpu_never_checks_warning() -> None:
    def warned(record: dict[str, Any]) -> str | None:
        pytest.fail("GPU jobs must not check CPU warning history")

    rows = kill_jobs.decide(
        [_observation(kind="gpu")], spare=[], labels=["wasteful"],
        scheduler=_Scheduler(_now(gpus=1)), warned=warned,
    )
    assert [row.jobid for row in rows] == ["100"]


@pytest.mark.usefixtures("cancels_jobs")
def test_decide_execute_requires_warning_history() -> None:
    slurm = _Scheduler(_now())
    rows = kill_jobs.decide(
        [_observation()], execute=True, scheduler=slurm, spare=[], recheck=_still_idle,
        labels=CPU_LABELS, warned=None,
    )
    assert _shown(rows) == [(
        "100", "skipped", "skipped",
        "the notice history was not read, so a warning to the owner is not known",
    )]
    assert slurm.cancelled == []
    assert slurm.asked == []


@pytest.mark.usefixtures("cancels_jobs")
def test_decide_execute_refuses_unwarned_cpu() -> None:
    slurm = _Scheduler(_now())
    rows = kill_jobs.decide(
        [_observation()], execute=True, scheduler=slurm, spare=[], recheck=_still_idle,
        labels=CPU_LABELS, warned=lambda record: kill_jobs.NO_WARNING,
    )
    assert _shown(rows) == [("100", "skipped", "skipped", "no warning sent")]
    assert slurm.cancelled == []
    assert slurm.asked == []


def test_decide_records_without_notice(tmp_path: Path) -> None:
    path = _store(tmp_path)
    out = tmp_path / "actions"
    out.mkdir()
    status, written = kill_jobs.decide_records(
        [_observation()], None, str(out), labels=CPU_LABELS, scheduler=_Scheduler(_now()), store=path,
    )
    assert status == 0
    assert written is not None
    rows = records.read_jsonl(written)
    assert [(r["jobid"], r["status"], r["outcome"], r["detail"]) for r in rows] == [
        ("100", "skipped", "skipped", "no warning sent"),
    ]


def test_decide_records_old_notice(tmp_path: Path) -> None:
    path = _store(tmp_path)
    _sent(path)
    out = tmp_path / "actions"
    out.mkdir()
    status, written = kill_jobs.decide_records(
        [_observation()], None, str(out), labels=CPU_LABELS, scheduler=_Scheduler(_now()), store=path,
    )
    assert status == 0
    assert written is not None
    rows = records.read_jsonl(written)
    assert [(r["jobid"], r["status"], r["outcome"], r["detail"]) for r in rows] == [
        ("100", "planned", "selected", NO_SECOND_SOURCE),
    ]


def test_decide_records_requeued_job(tmp_path: Path) -> None:
    path = _store(tmp_path)
    _sent(path, start=STARTED - 3600)
    out = tmp_path / "actions"
    out.mkdir()
    status, written = kill_jobs.decide_records(
        [_observation()], None, str(out), labels=CPU_LABELS, scheduler=_Scheduler(_now()), store=path,
    )
    assert status == 0
    assert written is not None
    rows = records.read_jsonl(written)
    assert [(r["jobid"], r["status"], r["outcome"], r["detail"]) for r in rows] == [
        ("100", "skipped", "skipped", "no warning sent"),
    ]


def _rehearsal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: str) -> None:
    path = tmp_path / "rehearsal.toml"
    path.write_text(
        '[sweep]\ncpu_jobs = true\n\n[paths]\nbase = "%s"\ndb = "%s"\n\n'
        '[kill]\nlabels = ["cpu-wasteful"]\n\n[kill.only]\npartitions = ["gpu"]\n'
        % (tmp_path, store))
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    monkeypatch.delenv("SGPU_SWEEP_DB", raising=False)
    settings._CONFIG_CACHE.clear()


def test_a_rehearsal_skips_a_cpu_job_with_no_warning(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _rehearsal(tmp_path, monkeypatch, _store(tmp_path))
    rows = pipeline.rehearsed_decisions("gpu", [_observation()])
    assert _shown(rows) == [("100", "skipped", "skipped", "no warning sent")]


def test_a_rehearsal_plans_a_cpu_job_warned_before_the_grace_period(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _store(tmp_path)
    _sent(path)
    _rehearsal(tmp_path, monkeypatch, path)
    rows = pipeline.rehearsed_decisions("gpu", [_observation()])
    assert _shown(rows) == [("100", "planned", "selected", NO_SECOND_SOURCE)]


def test_gpu_records_need_no_notice_history(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kill_jobs, "notice_check",
                        lambda *args: pytest.fail("the notice history was read"))
    assert kill_jobs.warned_by("gpu", [_observation(kind="gpu")], ["wasteful"]) is None
