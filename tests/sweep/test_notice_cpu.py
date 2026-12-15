import contextlib
import re
import sqlite3
import textwrap
from pathlib import Path
from typing import Any

import pytest

from sgpu.sweep import email_user, load_store, pipeline, query, settings, vocabulary

CPU = "cpu-wasteful"
CPU_VALUES = {
    "job_kind": "cpu", "cpu_label": "wasteful", "cpu_verdict": "wasteful",
    "cpu_qualified": True, "cpu_busy_cores": 0.032, "cpus_idle": 8,
    "cpu_idle_count": 8, "cpu_idle_s": 11100,
}


def _job(jobid: str = "100", **values: Any) -> dict[str, Any]:
    return {
        "jobid": jobid, "user": "alice", "partition": "gpu", "run_id": "R1",
        "start_s": 1790000000, "jobid_raw": "", "status": vocabulary.PLANNED,
        "job_kind": "cpu", "cpus_alloc": 8, "cpus_idle": 8, "cpu_idle_s": 11100,
        "metrics": {"CPU%": 0.4, "GPU%": 0.0}, "classes": [CPU], **values,
    }


def _entry(*jobs: dict[str, Any]) -> dict[str, Any]:
    return {"user": "alice", "jobs": len(jobs),
            "partitions": [{"partition": "gpu", "jobs": list(jobs)}]}


def _outcome(word: str) -> str:
    return (
        "This is a measurement, not a decision. Nothing has been canceled and "
        "nothing is planned: the CPUs allocated to the %s below measured as idle, "
        "and you are being told so that a wrong reading can be corrected before "
        "any policy acts on one." % word
    )


def _brief(word: str) -> str:
    return ("Nothing has been canceled. The CPUs held by the %s below measured as idle. "
            "Reply if that reading is wrong." % word)


def test_outcome_one() -> None:
    assert email_user._outcome(True, False, CPU) == _outcome("job")


def test_outcome_two() -> None:
    assert email_user._outcome(False, False, CPU) == _outcome("jobs")


def test_outcome_brief_one() -> None:
    assert email_user._outcome_brief(True, False, CPU) == _brief("job")


def test_outcome_brief_two() -> None:
    assert email_user._outcome_brief(False, False, CPU) == _brief("jobs")


def test_cpu_table_exact() -> None:
    assert email_user.render_jobs(_entry(_job()), source=CPU).splitlines() == [
        "gpu", "  JobID         CPUs  CPU%", "  100    8 of 8 idle   0.4",
        "      CPU use was low for the last 3h05m",
    ]


def test_cpu_table_without_idle_count() -> None:
    job = _job()
    del job["cpus_idle"]
    assert email_user.render_jobs(_entry(job), source=CPU).splitlines() == [
        "gpu", "  JobID  CPUs  CPU%", "  100       8   0.4",
        "      CPU use was low for the last 3h05m",
    ]


def test_cpu_table_without_allocation() -> None:
    job = _job()
    del job["cpus_alloc"]
    assert email_user.render_jobs(_entry(job), source=CPU).splitlines() == [
        "gpu", "  JobID  CPUs  CPU%", "  100       -   0.4",
        "      CPU use was low for the last 3h05m",
    ]


def test_cpu_table_ignores_configured_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(email_user, "mail_settings",
                        lambda: email_user.MailSettings(template_metrics=["GPU%"]))
    entry = _entry(_job())
    assert email_user.render_jobs(entry, source=CPU) == (
        "gpu\n  JobID         CPUs  CPU%\n  100    8 of 8 idle   0.4\n"
        "      CPU use was low for the last 3h05m")
    assert email_user.render_jobs(entry, columns=["GPU%"], source=CPU) == (
        email_user.render_jobs(entry, source=CPU))


def test_cpu_table_without_span() -> None:
    job = _job()
    del job["cpu_idle_s"]
    assert email_user.render_jobs(_entry(job), source=CPU).splitlines() == [
        "gpu", "  JobID         CPUs  CPU%", "  100    8 of 8 idle   0.4",
    ]


def test_cpu_span_precedes_reasons() -> None:
    assert email_user.render_jobs(_entry(_job(summary="low CPU use")), source=CPU).splitlines() == [
        "gpu", "  JobID         CPUs  CPU%", "  100    8 of 8 idle   0.4",
        "      CPU use was low for the last 3h05m", "      low CPU use",
    ]


@pytest.mark.parametrize("span", [0, -1, None, True, 1.5])
def test_cpu_invalid_span(span: Any) -> None:
    assert email_user.render_jobs(_entry(_job(cpu_idle_s=span)), source=CPU).splitlines() == [
        "gpu", "  JobID         CPUs  CPU%", "  100    8 of 8 idle   0.4",
    ]


def test_cpu_html_headers() -> None:
    html = email_user.render_jobs_html(_entry(_job()), source=CPU)
    assert re.findall(r"<th[^>]*>(.*?)</th>", html) == ["JobID", "CPUs", "CPU%"]
    assert re.findall(r"<td[^>]*>(.*?)</td>", html) == [
        "100", "8 of 8 idle", "0.4", "CPU use was low for the last 3h05m"]


def test_existing_table_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(email_user, "mail_settings", email_user.MailSettings)
    entry = _entry(_job(job_kind="gpu", gpus=2))
    assert email_user.render_jobs(entry) == email_user.render_jobs(entry, source="wasteful")
    assert email_user.render_jobs_html(entry) == email_user.render_jobs_html(entry, source="wasteful")


def test_builtin_one() -> None:
    subject, body = email_user._builtin(_entry(_job()), CPU)
    assert subject == "[sgpu sweep] 1 idle CPU job of yours"
    assert body.split("\n\n")[0] == textwrap.fill(
        "One of your running jobs was measured as idle on the CPUs it holds, "
        "by two independent checks.", 76)
    assert body.split("\n\n")[-1] == (
        "If this is wrong (the job was between phases, or the CPU work is not\n"
        "visible to the exporters), please reply and say so.")
    assert "GPU" not in subject + body
    assert email_user.render_jobs(_entry(_job()), source=CPU) in body


def test_builtin_two() -> None:
    subject, body = email_user._builtin(_entry(_job(), _job("101")), CPU)
    assert subject == "[sgpu sweep] 2 idle CPU jobs of yours"
    assert body.split("\n\n")[0] == textwrap.fill(
        "2 of your running jobs were measured as idle on the CPUs they hold, "
        "by two independent checks.", 76)
    assert body.split("\n\n")[-1] == (
        "If this is wrong (the job was between phases, or the CPU work is not\n"
        "visible to the exporters), please reply and say so.")
    assert "GPU" not in subject + body


def test_fields_cpu() -> None:
    entry = _entry(_job())
    values = email_user.fields(entry, "B1", CPU)
    assert values["JOBS"] == email_user.render_jobs(entry, source=CPU)
    assert values["OUTCOME"] == textwrap.fill(_outcome("job"), 78)
    assert values["OUTCOME_BRIEF"] == textwrap.fill(_brief("job"), 78)
    assert email_user.html_fields(entry, "B1", CPU)["JOBS_TABLE"] == (
        email_user.render_jobs_html(entry, source=CPU))


def test_cpu_part_ignores_gpu_partial_note() -> None:
    entry = _entry(_job(gpus_idle=1, gpus_alloc=2))
    assert email_user.fields(entry, "B1", CPU)["OUTCOME"] == textwrap.fill(_outcome("job"), 78)
    assert "GPU" not in email_user._builtin(entry, CPU)[1]


def test_decided_cpu_keeps_existing_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(email_user, "mail_settings", email_user.MailSettings)
    entry = _entry(_job())
    assert email_user._builtin(entry, "decided") == email_user._builtin(entry)
    assert email_user._builtin(entry, "decided")[0] == (
        "[sgpu sweep] 1 idle GPU job of yours was selected to be canceled")
    assert email_user._outcome(True, False, "decided") == email_user._outcome(True, False)


def test_cancelled_cpu_keeps_existing_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(email_user, "mail_settings", email_user.MailSettings)
    entry = _entry(_job(status=vocabulary.DONE))
    assert email_user._builtin(entry, CPU) == email_user._builtin(entry, "killed")
    assert email_user._outcome(True, True, CPU) == email_user._outcome(True, True, "killed")
    assert email_user._outcome_brief(True, True, CPU) == email_user._outcome_brief(True, True, "killed")

STORED = {
    "run_id": "R1", "partition": "cpu", "jobid": "100", "user": "alice", "account": "lab",
    "label": "good", "verdict": "good", "qualified": 0, "gpu_qualified": 0,
    "observed_at": "R1", "gpus_alloc": 0, "cpus_alloc": 8, "summary": "idle",
}

CPU_COLUMNS = ("job_kind", "cpu_label", "cpu_verdict", "cpu_qualified", "cpu_busy_cores",
               "cpus_idle", "cpu_idle_count", "cpu_idle_s")


def _insert(db: sqlite3.Connection, row: dict[str, Any]) -> None:
    db.execute("INSERT INTO job_observations (%s) VALUES (%s)"
               % (", ".join(row), ", ".join("?" for _ in row)), list(row.values()))
    db.commit()


def _observed(path: Path) -> list[dict[str, Any]]:
    with contextlib.closing(query.connect(str(path))) as handle:
        return query.observed(handle, ["R1"])


def test_observed_gives_the_cpu_columns_of_a_store_of_this_version(tmp_path: Path) -> None:
    path = tmp_path / "idle.sqlite3"
    with contextlib.closing(load_store.connect(str(path))) as db:
        _insert(db, {**STORED, **CPU_VALUES})
    record, = _observed(path)
    assert {name: record[name] for name in CPU_COLUMNS} == CPU_VALUES
    assert record["cpu_qualified"] is True
    assert record["cpus_alloc"] == 8


def test_observed_gives_a_false_flag_for_a_job_that_is_not_confirmed(tmp_path: Path) -> None:
    path = tmp_path / "idle.sqlite3"
    with contextlib.closing(load_store.connect(str(path))) as db:
        _insert(db, {**STORED, **CPU_VALUES, "cpu_qualified": 0})
    record, = _observed(path)
    assert record["cpu_qualified"] is False


def test_observed_reads_a_store_with_no_cpu_columns(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite3"
    schema = "\n".join(
        line for line in load_store.schema_sql().splitlines()
        if line.strip().split(" ")[0].strip(",") not in CPU_COLUMNS)
    with contextlib.closing(sqlite3.connect(str(path))) as db:
        db.executescript(schema)
        _insert(db, STORED)
    record, = _observed(path)
    assert {name: record[name] for name in CPU_COLUMNS} == {
        "job_kind": "", "cpu_label": "", "cpu_verdict": "", "cpu_qualified": False,
        "cpu_busy_cores": None, "cpus_idle": None, "cpu_idle_count": None, "cpu_idle_s": None}


def test_pipeline_keeps_the_cpu_evidence_for_the_notice(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    row = {
        "run_id": "R1", "partition": "cpu", "jobid": "100", "name": "train", "user": "alice",
        "account": "lab", "label": "good", "verdict": "good", "withheld": "",
        "qualified": False, "gpu_qualified": False, "summary": "idle", "observed_at": "R1",
        "window": "180m", "start_s": 1_790_000_000, "gpus_alloc": 0, "cpus_alloc": 8,
        "nodes": 1, "sweep_metrics": {"CPU%": 0.4}, **CPU_VALUES,
    }
    round = pipeline.Round(
        layout=settings.Layout(str(tmp_path)), partitions=("cpu",), stages=frozenset(),
        kill="dry", email="dry", batch="B1", nolock=True, since="", load_timeout=0,
        config_file="", window="180m", workers=None, notify=(CPU,))
    (tmp_path / "idle.sqlite3").touch()
    monkeypatch.setattr(pipeline.records, "present", lambda path: True)
    monkeypatch.setattr(pipeline.query, "connect", lambda *args, **kw: sqlite3.connect(":memory:"))
    monkeypatch.setattr(pipeline.query, "pending_notices", lambda *args, **kw: ([], []))
    monkeypatch.setattr(pipeline.query, "wasteful", lambda *args, **kw: [row])
    grouped = pipeline.grouping(round)
    assert grouped is not None
    entry = grouped["users"][0]
    job = entry["partitions"][0]["jobs"][0]
    assert {name: job[name] for name in ("cpus_idle", "cpus_alloc", "cpu_idle_s",
                                         "cpu_idle_count")} == {
        "cpus_idle": 8, "cpus_alloc": 8, "cpu_idle_s": 11100, "cpu_idle_count": 8}
    body = email_user._builtin(entry, CPU)[1]
    assert "8 of 8 idle" in body
    assert "CPU use was low for the last 3h05m" in body
    assert "GPU" not in body
