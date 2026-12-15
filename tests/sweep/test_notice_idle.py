"""Notices about jobs that use part of their GPUs."""

import sqlite3

import pytest

from sgpu.sweep import (
    decision,
    email_user,
    load_store,
    pipeline,
    query,
    settings,
    user_group,
    vocabulary,
)


def _observation(**kw):
    row = {
        "run_id": "R1", "partition": "gpu", "jobid": "100", "name": "train",
        "user": "alice", "account": "lab", "label": "wasteful", "verdict": "wasteful",
        "withheld": "", "qualified": True, "gpu_qualified": True, "summary": "idle",
        "observed_at": "R1", "window": "180m", "start_s": 1_790_000_000,
        "gpus_alloc": 4, "nodes": 1, "sweep_metrics": {},
    }
    row.update(kw)
    return row


def _entry(rows, status="planned"):
    chosen = [decision.for_job(row, decision.KILL, status, "", "R1") for row in rows]
    entry = user_group.group(chosen, "B1")["users"][0]
    by_job = {row["jobid"]: row for row in rows}
    for group in entry["partitions"]:
        for job in group["jobs"]:
            row = by_job[job["jobid"]]
            job.update({name: row[name] for name in ("gpus_idle", "idle_rule", "gpus_alloc")
                        if name in row})
    return entry


def _notice(entry, source=vocabulary.WASTEFUL):
    message = email_user.compose(entry, "alice@example.edu", "B1", source, template=None)
    return str(message["Subject"]), email_user.plain_body(message)


TODAY = (
    "[sgpu sweep] 1 idle GPU job of yours",
    "One of your running jobs was measured as idle on the GPU it holds, by two independent\n"
    "checks.\n\n"
    "This is a measurement, not a decision. Nothing has been canceled and nothing\n"
    "is planned: the job below was measured as idle, and you are being told so\n"
    "that a wrong reading can be corrected before any policy acts on one.\n\n"
    "gpu   account: lab\n"
    "  JobID  GPUs\n"
    "  100       -\n"
    "      idle\n\n"
    "If this is wrong (the job was between phases, or the GPU work is not\n"
    "visible to the exporters), please reply and say so.\n",
)

EXPLANATION = (
    "A job marked N of M idle uses part of its GPUs: N of its M GPUs were idle "
    "for the whole period."
)


@pytest.mark.parametrize("rule", ["all", ""])
def test_fully_idle_notice_is_unchanged(rule):
    assert _notice(_entry([_observation(gpus_idle=4, idle_rule=rule)])) == TODAY


@pytest.mark.parametrize("source", [vocabulary.WASTEFUL, vocabulary.GPU_WASTEFUL])
def test_partly_idle_notice_names_the_idle_gpus(source):
    entry = _entry([_observation(gpus_idle=3, idle_rule="any")])
    subject, body = _notice(entry, source)
    assert subject == TODAY[0]
    assert "3 of 4 idle" in body
    assert EXPLANATION in " ".join(body.split())
    assert "Each job was measured as idle on one GPU or more, by two independent checks." \
        in " ".join(body.split())
    assert "GPU it holds" not in body
    assert "GPUs they hold" not in body
    assert "CPU work" not in body
    assert "3 of 4 idle" in email_user.render_jobs_html(entry)
    assert " ".join(body.split()).count(EXPLANATION) == 1
    found = email_user.fields(entry, "B1", source)
    for name in ("OUTCOME", "OUTCOME_BRIEF"):
        assert "CPU work" not in found[name]
        assert EXPLANATION in " ".join(found[name].split()), "a site template shows it too"


def test_fully_idle_template_fields_have_no_explanation():
    found = email_user.fields(_entry([_observation(gpus_idle=4, idle_rule="any")]), "B1")
    assert EXPLANATION not in " ".join(found["OUTCOME"].split())
    assert EXPLANATION not in " ".join(found["OUTCOME_BRIEF"].split())


def test_mixed_notice_explains_partial_idle():
    entry = _entry([_observation(gpus_idle=4, idle_rule="all"),
                    _observation(jobid="101", gpus_idle=3, idle_rule="any")])
    body = _notice(entry)[1]
    assert "3 of 4 idle" in body
    assert EXPLANATION in " ".join(body.split())
    assert "GPUs they hold" not in body


def test_canceled_notice_is_unchanged():
    baseline = _entry([_observation()], status="done")
    partly = _entry([_observation(gpus_idle=3, idle_rule="any")], status="done")
    assert _notice(partly) == _notice(baseline)
    assert email_user.render_jobs_html(partly) == email_user.render_jobs_html(baseline)


@pytest.mark.parametrize("missing", [(), ("gpus_idle",), ("idle_rule",),
                                    ("gpus_idle", "idle_rule")])
def test_wasteful_returns_idle_columns_and_old_store_defaults(tmp_path, missing):
    path = tmp_path / "idle.sqlite3"
    schema = "\n".join(
        line for line in load_store.schema_sql().splitlines()
        if line.strip().split(" ")[0].strip(",") not in missing)
    db = sqlite3.connect(path)
    db.executescript(schema)
    row = _observation(gpus_idle=3, idle_rule="any")
    available = {column[1] for column in db.execute("PRAGMA table_info(job_observations)")}
    for name, kind in (("gpus_idle", "INTEGER"), ("idle_rule", "TEXT")):
        if name not in missing and name not in available:
            db.execute("ALTER TABLE job_observations ADD COLUMN %s %s" % (name, kind))
    columns = ["run_id", "partition", "jobid", "user", "account", "label", "verdict",
               "qualified", "gpu_qualified", "observed_at", "gpus_alloc", "summary"]
    columns += [name for name in ("gpus_idle", "idle_rule") if name not in missing]
    db.execute("INSERT INTO job_observations (%s) VALUES (%s)"
               % (", ".join(columns), ", ".join("?" for _ in columns)),
               [row[name] for name in columns])
    db.commit()
    db.close()
    handle = query.connect(str(path))
    try:
        found = query.wasteful(handle, unsent=False)
    finally:
        handle.close()
    assert len(found) == 1
    assert found[0]["gpus_idle"] == (None if "gpus_idle" in missing else 3)
    assert found[0]["idle_rule"] == ("" if "idle_rule" in missing else "any")
    if "gpus_idle" in missing:
        assert _notice(_entry(found)) == TODAY


def test_pipeline_keeps_idle_counts_for_the_notice(tmp_path, monkeypatch):
    row = _observation(gpus_idle=3, idle_rule="any")
    round = pipeline.Round(
        layout=settings.Layout(str(tmp_path)), partitions=("gpu",), stages=frozenset(),
        kill="dry", email="dry", batch="B1", nolock=True, since="", load_timeout=0,
        config_file="", window="180m", workers=None, notify=(vocabulary.WASTEFUL,))
    (tmp_path / "idle.sqlite3").touch()
    monkeypatch.setattr(pipeline.records, "present", lambda path: True)
    monkeypatch.setattr(pipeline.query, "connect", lambda *args, **kw: sqlite3.connect(":memory:"))
    monkeypatch.setattr(pipeline.query, "pending_notices", lambda *args, **kw: ([], []))
    monkeypatch.setattr(pipeline.query, "wasteful", lambda *args, **kw: [row])
    grouped = pipeline.grouping(round)
    assert grouped is not None
    body = _notice(grouped["users"][0])[1]
    assert "3 of 4 idle" in body
    assert "CPU work" not in body
