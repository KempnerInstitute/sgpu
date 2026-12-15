import ast
import errno
import itertools
import json
import os
import pathlib
import re
import signal
import sqlite3
import subprocess
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from sgpu.sweep import decision, email_user, load_store, pipeline, records, settings, vocabulary
from sgpu.sweep.sweep import Evidence

from .conftest import judged_health, round_record

pytestmark = pytest.mark.usefixtures("cancels_jobs")


def _config(tmp_path, monkeypatch, extra="", partitions=("gpu",), domain="example.edu"):
    head = ""
    if partitions:
        head += "[sweep]\npartitions = [%s]\n" % ", ".join('"%s"' % one for one in partitions)
    head += '[paths]\nbase = "%s"\n[store]\nnolock = false\n' % (tmp_path / "out")
    if "[kill.only]" not in extra:
        head += '[kill.only]\npartitions = ["gpu", "other"]\n'
    head += "[mail]\n"
    if domain:
        head += 'domain = "%s"\n' % domain
    path = tmp_path / "config.toml"
    path.write_text(head + extra)
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    settings._CONFIG_CACHE.clear()
    for name in ("SGPU_SWEEP_KILL", "SGPU_SWEEP_EMAIL",
                 "SGPU_SWEEP_RUN", "SGPU_SWEEP_NOTIFY", "SGPU_SWEEP_BASE",
                 "SGPU_SWEEP_MAIL_DOMAIN", "SLURM_CPUS_PER_TASK",
                 email_user.TEST_EMAIL_ENV, email_user.RETIRED_REDIRECT_ENV):
        monkeypatch.delenv(name, raising=False)
    return settings.Layout(str(tmp_path / "out"))


def _observation(jobid="1", user="alice", partition="gpu", run_id="", **kw):
    run_id = run_id or records.utcnow()
    base = dict(schema=1, run_id=run_id, partition=partition,
                jobid=jobid, name="train", user=user, account="lab", label="wasteful",
                verdict="wasteful", window="180m", withheld="", qualified=True,
                summary="never ran: no GPU%% sample reached 2", sweep_metrics={},
                verdict_metrics=[], observed_at=run_id,
                start_s=1_790_000_000, gpus_alloc=1, nodes=1)
    base.update(kw)
    return base


def _one_run(*jobs):
    """One sweep run's observations; built one by one, their run ids could straddle a second."""
    run_id = records.utcnow()
    return [_observation(run_id=run_id, **job) for job in jobs]


def _slurm_allows(monkeypatch, *jobids, user="alice", account="lab", partition="gpu"):
    from sgpu.sweep import scheduler, vocabulary

    cancelled = []

    class Fake:
        def jobs(self, wanted):
            return {j: scheduler.JobNow(jobid=j, states=("RUNNING",), user=user,
                                        account=account, partition=partition,
                                        start=1_790_000_000, nodes=1, nodelist="n1", gpus=1)
                    for j in wanted if j in jobids}

        def cancel(self, job):
            cancelled.append(job.target)
            return scheduler.Cancelled(vocabulary.CONFIRMED, "canceled %s; now CANCELLED"
                                       % job.target)

    monkeypatch.setattr(pipeline.kill_jobs, "Scheduler", Fake)
    monkeypatch.setattr(pipeline.kill_jobs, "live_recheck",
                        lambda: (lambda record, labels: Evidence(int(time.time()), 3600)))
    monkeypatch.setattr(pipeline.kill_jobs.disruption, "node_states",
                        lambda *a, **k: pipeline.kill_jobs.disruption.NodeStates(
                            {}, frozenset(("n1",)), True))
    return cancelled


def _snapshot(partition="gpu", swept_at=None, run_id="", **kw):
    now = records.utcnow()
    return judged_health(schema=1, partition=partition, run_id=run_id or now,
                         swept_at=swept_at or now, **kw)


def _loaded_round(layout, observations=None, snapshot=None):
    """Writes and stores one loaded round of one run: observations, snapshot and round record."""
    layout.ensure()
    named = [one.get("run_id") for one in observations or []] + [(snapshot or {}).get("run_id")]
    run_id = next((one for one in named if one), "") or records.utcnow()
    records_out = observations if observations is not None else [_observation(run_id=run_id)]
    pathlib.Path(layout.stored(layout.observations("gpu"))).write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in records_out))
    pathlib.Path(layout.stored(layout.health("gpu"))).write_text(
        json.dumps(snapshot if snapshot is not None else _snapshot(run_id=run_id)))
    pathlib.Path(layout.stored(layout.round_file())).write_text(
        json.dumps(round_record(run_id)))
    from sgpu.sweep import load_actions
    db = load_store.connect(layout.db)
    try:
        load_actions.load_health(db, layout.stored(layout.health("gpu")))
        load_actions.load_round(db, layout.stored(layout.round_file()))
    finally:
        db.close()


def _observed_in_store(layout, observations=None, snapshot=None):
    _loaded_round(layout, observations, snapshot)
    from sgpu.sweep import load_actions
    db = load_store.connect(layout.db)
    try:
        load_store.load_file(db, layout.stored(layout.observations("gpu")))
        load_actions.load_health(db, layout.stored(layout.health("gpu")))
    finally:
        db.close()


def _load_health_only(layout, snapshot):
    from sgpu.sweep import load_actions
    path = pathlib.Path(layout.stored(layout.health("gpu")))
    path.write_text(json.dumps(snapshot))
    db = load_store.connect(layout.db)
    try:
        load_actions.load_health(db, str(path))
    finally:
        db.close()


def _rows(layout, sql, args=()):
    db = sqlite3.connect(layout.db)
    try:
        return db.execute(sql, args).fetchall()
    finally:
        db.close()


def _hours_ago(hours):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - hours * 3600))


def test_no_stage_flag_is_a_rehearsal_that_writes_nothing(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    round = pipeline.resolve(pipeline_args())
    assert round.stages == frozenset(("sweep",))
    assert round.no_write is True
    assert round.rehearsal is True


def test_naming_a_stage_is_what_asks_for_the_real_thing(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    for argv in (("--sweep",), ("--sweep", "--kill", "--email")):
        round = pipeline.resolve(pipeline_args(*argv))
        assert round.no_write is False, argv
        assert round.rehearsal is False, argv


def test_a_rehearsal_still_defaults_both_actions_to_dry(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    round = pipeline.resolve(pipeline_args())
    assert round.kill == "dry-run" and round.email == "dry-run"


def test_a_quoted_false_nolock_stops_the_round_while_it_resolves(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    path = tmp_path / "config.toml"
    path.write_text(path.read_text().replace("nolock = false", 'nolock = "false"'))
    settings._CONFIG_CACHE.clear()
    with pytest.raises(settings.ConfigError, match="nolock must be true or false, not 'false'"):
        pipeline.resolve(pipeline_args())


def test_a_store_mode_that_is_not_a_permission_mode_stops_the_round_while_it_resolves(
        tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    path = tmp_path / "config.toml"
    path.write_text(path.read_text().replace("nolock = false", 'nolock = false\nmode = "0880"'))
    settings._CONFIG_CACHE.clear()
    with pytest.raises(settings.ConfigError,
                       match=r'\[store\] mode must be an octal file mode from "0000" to "0777"'):
        pipeline.resolve(pipeline_args())


@pytest.mark.parametrize("table,line,said", [
    ("[paths]", "db = false", "[paths] db must be a string, not False"),
    ("[paths]", "db = 0", "[paths] db must be a string, not 0"),
    ("[paths]", "db_replicas = false", "[paths] db_replicas must be a path or a list of paths"),
    ("[paths]", 'db_replicas = ["/a.sqlite3", 3]',
     "[paths] db_replicas must list each path as a quoted string, not 3"),
    ("[mail]", "since = 0", "[mail] since must be a string, not 0"),
    ("[mail]", "run = false", "[mail] run must be a string, not False"),
])
def test_a_mistyped_path_or_mail_value_stops_the_round_while_it_resolves(tmp_path, monkeypatch,
                                                                         table, line, said):
    _config(tmp_path, monkeypatch)
    path = tmp_path / "config.toml"
    path.write_text(path.read_text().replace(table + "\n", "%s\n%s\n" % (table, line), 1))
    settings._CONFIG_CACHE.clear()
    with pytest.raises(settings.ConfigError, match=re.escape(said)):
        pipeline.resolve(pipeline_args("--sweep"))


@pytest.mark.parametrize("written,said", [
    ("false", "[kill] run must be a string, not False"),
    ("0", "[kill] run must be a string, not 0"),
])
def test_a_kill_run_that_is_not_a_string_stops_the_round_while_it_resolves(tmp_path, monkeypatch,
                                                                          written, said):
    _config(tmp_path, monkeypatch, extra="[kill]\nrun = %s\n" % written)
    with pytest.raises(settings.ConfigError, match=re.escape(said)):
        pipeline.resolve(pipeline_args("--kill"))


def test_naming_one_stage_runs_only_that_stage(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    assert pipeline.resolve(pipeline_args("--kill")).stages == frozenset(("kill",))
    assert pipeline.resolve(pipeline_args("--sweep")).stages == frozenset(("sweep",))
    assert pipeline.resolve(
        pipeline_args("--sweep", "--email")).stages == frozenset(("sweep", "email"))


def test_execute_is_a_separate_word(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    assert pipeline.resolve(pipeline_args("--kill")).kill == "dry-run"
    assert pipeline.resolve(pipeline_args("--kill", "execute")).kill == "execute"


def test_a_mode_nobody_defined_is_refused(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    assert pipeline.main(["--kill", "yes"]) == 2


def test_an_option_can_never_be_read_as_a_partition_name(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    assert pipeline.main(["--sweep", "--help"]) == 0
    assert pipeline.main(["--sweep", "-x"]) == 2


def test_a_bare_partition_name_is_refused_with_the_flag_it_needs(tmp_path, monkeypatch,
                                                                capsys):
    layout = _config(tmp_path, monkeypatch)
    assert pipeline.main(["kempner_h100"]) == 2
    assert "--sweep kempner_h100" in capsys.readouterr().err
    assert not pathlib.Path(layout.base).exists()


@pytest.mark.parametrize("raw", ["1", "true", "execute", "test"])
def test_no_environment_variable_arms_a_stage(tmp_path, monkeypatch, raw):
    _config(tmp_path, monkeypatch)
    monkeypatch.setenv("SGPU_SWEEP_KILL", raw)
    monkeypatch.setenv("SGPU_SWEEP_EMAIL", raw)
    round = pipeline.resolve(pipeline_args("--kill", "--email"))
    assert (round.kill, round.email) == ("dry-run", "dry-run")
    assert pipeline.resolve(pipeline_args()).kill == "dry-run"


def test_test_mode_without_a_redirect_is_refused(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    assert pipeline.main(["--email", "test"]) == 2
    said = capsys.readouterr().err
    assert "[mail] test_email" in said and "--email execute" in said


def test_execute_is_refused_while_a_redirect_is_set(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, extra='test_email = "me@example.edu"\n')
    assert pipeline.main(["--email", "execute"]) == 2
    said = capsys.readouterr().err
    assert "me@example.edu" in said, "it has to name the address that is in the way"
    assert "--email test" in said, "and what to type instead"


def test_the_audience_is_settled_before_the_round_does_anything(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, extra='test_email = "me@example.edu"\n')
    assert pipeline.main(["--sweep", "--kill", "--email", "execute"]) == 2
    out = capsys.readouterr()
    assert "mode    :" not in out.out, "the banner never printed, so no stage ran"
    assert not (tmp_path / "out" / "actions").exists(), "nothing was decided or recorded"


def test_kill_can_decide_from_a_named_run(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    _observed_in_store(layout, _one_run(dict(jobid="1"), dict(jobid="2", user="bob")))
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--kill", "--run", "latest"]) == 0
    assert sorted(_rows(layout, "SELECT jobid FROM job_actions WHERE action='kill'")) == \
        [("1",), ("2",)]


def test_a_named_run_and_a_fresh_sweep_decide_the_same_jobs(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    _observed_in_store(layout, _one_run(dict(jobid="1"), dict(jobid="2", user="bob")))
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--kill"]) == 0
    from_artifact = sorted(_rows(layout, "SELECT jobid, status FROM job_actions "
                                         "WHERE action='kill'"))
    assert pipeline.main(["--kill", "--run", "latest"]) == 0
    assert sorted(_rows(layout, "SELECT jobid, status FROM job_actions "
                                "WHERE action='kill'")) == from_artifact


def test_a_named_run_still_answers_to_the_health_gate(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    snapshot = _snapshot(healthy=False, reasons=["made up for this test"])
    _observed_in_store(layout, [_observation(jobid="1", run_id=snapshot["run_id"])],
                       snapshot=snapshot)
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--kill", "execute", "--run", "latest"]) == 0
    assert _rows(layout, "SELECT DISTINCT status FROM job_actions "
                         "WHERE action='kill'") == [("skipped",)]
    assert "made up for this test" in capsys.readouterr().err


@pytest.mark.parametrize("stored", ["false", "true", 2], ids=["text-false", "text-true", "two"])
def test_a_named_run_whose_stored_health_flag_is_not_0_or_1_cancels_nothing(
        tmp_path, monkeypatch, capsys, stored):
    layout = _config(tmp_path, monkeypatch)
    snapshot = _snapshot()
    _observed_in_store(layout, [_observation(jobid="1", run_id=snapshot["run_id"])],
                       snapshot=snapshot)
    db = load_store.connect(layout.db)
    try:
        db.execute("PRAGMA ignore_check_constraints = ON")
        with db:
            db.execute("UPDATE sweep_health SET healthy = ?", (stored,))
    finally:
        db.close()
    asked: list = []

    class Slurm:
        def jobs(self, wanted):
            asked.append(list(wanted))
            return {}

        def cancel(self, job):
            asked.append(job)
            raise AssertionError("canceled %r" % (job,))

    monkeypatch.setattr(pipeline.kill_jobs, "Scheduler", Slurm)
    monkeypatch.setattr(pipeline.kill_jobs.status_page, "live_block",
                        lambda partition, bounds: None)
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--kill", "execute", "--run", "latest"]) == 0
    assert asked == [], "Slurm was never asked about the job, let alone told to cancel it"
    assert _rows(layout, "SELECT DISTINCT status FROM job_actions "
                         "WHERE action='kill'") == [("skipped",)]
    assert "healthy flag of run %s is %r, not 0 or 1" % (snapshot["run_id"], stored) in \
        capsys.readouterr().err


def _slurm_never_asked(monkeypatch):
    """Every question the kill stage puts to Slurm, recorded; a cancellation fails the test."""
    asked: list = []

    class Slurm:
        def jobs(self, wanted):
            asked.append(list(wanted))
            return {}

        def cancel(self, job):
            asked.append(job)
            raise AssertionError("canceled %r" % (job,))

    monkeypatch.setattr(pipeline.kill_jobs, "Scheduler", Slurm)
    monkeypatch.setattr(pipeline.kill_jobs.status_page, "live_block",
                        lambda partition, bounds: None)
    monkeypatch.setattr(subprocess, "run", _forbidden)
    return asked


def _identity_only(run_id):
    return {"run_id": run_id, "partition": "gpu", "window": "180m", "healthy": True,
            "identity_ok": True, "swept_at": records.utcnow(), "reasons": [],
            "judged_labels": ["wasteful"]}


def _unmeasured(run_id):
    return _snapshot(run_id=run_id, measured_ok=False, measure_problem="made up for this test")


UNPROVEN = "which the gate's checks read, so it cannot be judged again"


@pytest.mark.parametrize("snapshot,said", [
    (_identity_only, UNPROVEN),
    (_unmeasured, "the sweep measured none of this partition's jobs: made up for this test"),
], ids=["identity-only", "unmeasured"])
def test_a_named_run_whose_stored_snapshot_the_gate_would_refuse_cancels_nothing(
        tmp_path, monkeypatch, capsys, snapshot, said):
    layout = _config(tmp_path, monkeypatch)
    run_id = records.utcnow()
    _observed_in_store(layout, [_observation(jobid="1", run_id=run_id)],
                       snapshot=snapshot(run_id))
    asked = _slurm_never_asked(monkeypatch)

    assert pipeline.main(["--kill", "execute", "--run", "latest"]) == 0
    assert asked == [], "Slurm was never asked about the job, let alone told to cancel it"
    assert _rows(layout, "SELECT DISTINCT status FROM job_actions "
                         "WHERE action='kill'") == [("skipped",)]
    assert said in capsys.readouterr().err


def test_a_named_run_stored_before_the_store_kept_whole_snapshots_cancels_nothing(
        tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    snapshot = _snapshot()
    _observed_in_store(layout, [_observation(jobid="1", run_id=snapshot["run_id"])],
                       snapshot=snapshot)
    db = load_store.connect(layout.db)
    try:
        with db:
            db.execute("UPDATE sweep_health SET snapshot = ''")
    finally:
        db.close()
    asked = _slurm_never_asked(monkeypatch)

    assert pipeline.main(["--kill", "execute", "--run", "latest"]) == 0
    assert asked == []
    assert _rows(layout, "SELECT DISTINCT status FROM job_actions "
                         "WHERE action='kill'") == [("skipped",)]
    assert UNPROVEN in capsys.readouterr().err


def test_a_named_run_whose_stored_snapshot_the_gate_passes_again_is_canceled(tmp_path,
                                                                            monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    snapshot = _snapshot()
    _observed_in_store(layout, [_observation(jobid="1", run_id=snapshot["run_id"])],
                       snapshot=snapshot)
    cancelled = _slurm_allows(monkeypatch, "1")

    assert pipeline.main(["--kill", "execute", "--run", "latest"]) == 0
    assert cancelled == ["1"]
    assert _rows(layout, "SELECT status FROM job_actions WHERE action='kill'") == [("done",)]


def test_stale_ok_lifts_the_age_bound_and_nothing_else(tmp_path, monkeypatch, capsys):
    from sgpu.sweep import kill_jobs
    old = judged_health(window="1m", swept_at="2020-01-01T00:00:00Z")
    assert "old" in kill_jobs.health_block(old)
    assert kill_jobs.health_block(old, stale_ok=True) is None

    unhealthy = dict(old, healthy=False, reasons=["the gate refused"])
    assert "the gate refused" in kill_jobs.health_block(unhealthy, stale_ok=True)
    assert kill_jobs.health_block(None, stale_ok=True), "no snapshot still blocks"


def test_a_selection_without_a_stage_is_refused(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    assert pipeline.main(["--run", "1"]) == 2
    assert "neither" in capsys.readouterr().err


def test_an_email_only_selector_needs_the_email_stage(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    assert pipeline.main(["--kill", "--notify", "killed"]) == 2
    assert "--email was not asked for" in capsys.readouterr().err


def test_a_run_and_a_sweep_together_are_refused(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    assert pipeline.main(["--sweep", "--kill", "--run", "1"]) == 2
    assert "Drop one of them" in capsys.readouterr().err


def test_stale_ok_without_a_run_is_refused(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    assert pipeline.main(["--kill", "--stale-ok"]) == 2
    assert "no --run" in capsys.readouterr().err


def test_stale_ok_without_the_kill_stage_is_refused(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    assert pipeline.main(["--email", "--run", "latest", "--stale-ok"]) == 2
    assert "--kill" in capsys.readouterr().err


def test_skipping_the_health_gate_needs_kill_execute(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    for argv in (["--kill", "--skip-health-gate"],
                 ["--sweep", "--skip-health-gate"],
                 ["--email", "execute", "--run", "latest", "--skip-health-gate"]):
        assert pipeline.main(argv) == 2, argv
        assert "--kill execute was not given" in capsys.readouterr().err


def test_run_can_be_repeated_as_well_as_comma_separated(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    assert pipeline.resolve(pipeline_args("--email", "--run", "3", "--run", "4")).runs \
        == ("3", "4")
    assert pipeline.resolve(pipeline_args("--email", "--run", "3,4")).runs == ("3", "4")


def test_a_range_of_runs_decides_each_job_once(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    first, second = "2026-09-01T00:00:00Z", "2026-09-02T00:00:00Z"
    _observed_in_store(layout, [_observation(jobid="1", run_id=first)],
                       snapshot=_snapshot(run_id=first))
    _observed_in_store(layout, [_observation(jobid="1", run_id=second)],
                       snapshot=_snapshot(run_id=second))
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--kill", "--run", "1,2"]) == 0
    written = sorted(pathlib.Path(layout.actions).glob("kills_gpu_*.jsonl*"))
    assert len(written) == 1
    decided = [json.loads(line) for line in written[0].read_text().splitlines()
               if line.strip()]
    assert [(d["jobid"], d["run_id"]) for d in decided] == [("1", second)]


def test_a_named_run_answers_to_the_partitions_own_evidence_age(tmp_path, monkeypatch,
                                                                capsys):
    layout = _config(tmp_path, monkeypatch,
                     extra='\n[health.gpu]\nmax_evidence_age = "30m"\n')
    snapshot = _snapshot(swept_at=_hours_ago(2))
    _observed_in_store(layout, [_observation(jobid="1", run_id=snapshot["run_id"])],
                       snapshot=snapshot)
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--kill", "execute", "--run", "latest"]) == 0
    assert _rows(layout, "SELECT DISTINCT status FROM job_actions "
                         "WHERE action='kill'") == [("skipped",)]
    assert "30m" in capsys.readouterr().err, "and it has to name the bound it refused on"


def test_latest_is_one_answer_for_the_jobs_and_for_the_verdict(tmp_path, monkeypatch,
                                                               capsys):
    layout = _config(tmp_path, monkeypatch)
    old, new = "2026-09-01T00:00:00Z", "2026-09-02T00:00:00Z"
    _observed_in_store(layout, [_observation(jobid="1", run_id=old)],
                       snapshot=_snapshot(run_id=old, healthy=False,
                                          reasons=["made up for this test"]))
    _load_health_only(layout, _snapshot(run_id=new))
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--kill", "execute", "--run", "latest"]) == 0
    assert _rows(layout, "SELECT DISTINCT status FROM job_actions "
                         "WHERE action='kill'") == [("skipped",)]
    assert "made up for this test" in capsys.readouterr().err


def test_the_missing_store_is_named_once_for_the_round(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    (tmp_path / "config.toml").write_text(
        '[sweep]\npartitions = ["a", "b", "c"]\n'
        '[paths]\nbase = "%s"\n[store]\nnolock = false\n' % (tmp_path / "out"))
    settings._CONFIG_CACHE.clear()

    assert pipeline.main(["--kill", "--run", "latest"]) != 0
    assert capsys.readouterr().err.count("nothing has been observed yet") == 1


def test_resend_without_a_run_is_refused(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    assert pipeline.main(["--email", "--resend"]) == 2
    assert "--resend needs --run" in capsys.readouterr().err


def test_notify_wasteful_reaches_a_job_no_kill_ever_decided_about(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _observed_in_store(layout, [_observation(jobid="1")])
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--email"]) == 0
    assert _rows(layout, "SELECT 1 FROM job_actions WHERE action='email'") == []

    assert pipeline.main(["--email", "--notify", "wasteful"]) == 0
    assert _rows(layout, "SELECT jobid FROM job_actions WHERE action='email'") == [("1",)]


def test_notify_killed_is_only_what_scancel_ended(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _observed_in_store(layout, [_observation(jobid="1")])
    monkeypatch.setattr(subprocess, "run", _forbidden)
    assert pipeline.main(["--kill"]) == 0

    assert pipeline.main(["--email", "--notify", "killed"]) == 0
    assert _rows(layout, "SELECT 1 FROM job_actions WHERE action='email'") == []
    assert pipeline.main(["--email", "--notify", "decided"]) == 0
    assert _rows(layout, "SELECT jobid FROM job_actions WHERE action='email'") == [("1",)]


def test_a_wasteful_notice_does_not_claim_a_policy_looked_at_it(tmp_path, monkeypatch):
    from sgpu.sweep import email_user
    from sgpu.sweep.vocabulary import WASTEFUL
    entry = {"user": "alice", "jobs": 1, "partitions": [{"partition": "gpu", "jobs": [
        {"jobid": "1", "name": "t", "status": "planned", "summary": "never ran",
         "gpus": 1, "metrics": {}}]}]}
    _config(tmp_path, monkeypatch)

    plain = email_user.plain_body(email_user.compose(entry, "a@x.edu", "B1"))
    measured = email_user.plain_body(email_user.compose(entry, "a@x.edu", "B1", WASTEFUL))
    assert "dry run of a policy" in plain
    assert "dry run of a policy" not in measured
    assert "a measurement, not a decision" in measured
    assert "selected to be canceled" not in measured


def test_a_notify_word_nobody_defined_is_refused(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    assert pipeline.main(["--email", "--notify", "skipped"]) == 2
    said = capsys.readouterr().err
    assert "decided, killed, wasteful" in said


def test_a_run_that_matches_nothing_refuses_rather_than_mailing_everything(
        tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    monkeypatch.setattr(subprocess, "run", _forbidden)
    assert pipeline.main(["--kill"]) == 0
    capsys.readouterr()

    assert pipeline.main(["--email", "--run", "9999"]) != 0
    said = capsys.readouterr()
    assert "only" in said.err, "it has to say how many runs there are"
    assert not _rows(layout, "SELECT 1 FROM job_actions WHERE action='email'"), \
        "a typo must not be answered with every job ever decided"


def _armed(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch,
                     extra='transport = "sendmail"\nfrom_address = "sweep@example.edu"\n')
    _loaded_round(layout)
    monkeypatch.setattr(subprocess, "run", _forbidden)
    assert pipeline.main(["--kill"]) == 0

    from sgpu.sweep import email_user
    handed: list = []
    monkeypatch.setattr(email_user.subprocess, "run",
                        lambda *a, **kw: handed.append(kw.get("input", b"")) or _Proc())
    capsys.readouterr()
    return layout, handed


def test_a_scheduled_round_still_cannot_mail_twice(tmp_path, monkeypatch, capsys):
    _, handed = _armed(tmp_path, monkeypatch, capsys)
    assert pipeline.main(["--email", "execute"]) == 0
    assert len(handed) == 1, "the first round really sent"

    assert pipeline.main(["--email", "execute"]) == 0
    assert len(handed) == 1, "the second round handed the transport nothing"


def test_load_actions_between_two_notices_of_a_round_leaves_its_record_file_alone(
        tmp_path, monkeypatch, capsys):
    from sgpu.sweep import load_actions
    layout = _config(tmp_path, monkeypatch,
                     extra='transport = "sendmail"\nfrom_address = "sweep@example.edu"\n')
    _loaded_round(layout, _one_run(dict(jobid="1"), dict(jobid="2", user="bob")))
    monkeypatch.setattr(subprocess, "run", _forbidden)
    assert pipeline.main(["--kill"]) == 0
    handed: list = []
    monkeypatch.setattr(email_user.subprocess, "run",
                        lambda *a, **kw: handed.append(kw.get("input", b"")) or _Proc())
    write, loads = records.Journal.write, []

    def load_after_the_first_notice(journal, row):
        write(journal, row)
        if row.get("action") == decision.EMAIL and row["status"] == vocabulary.DONE \
                and not loads:
            loads.append(load_actions.main([journal.path, "--db", layout.db]))

    monkeypatch.setattr(records.Journal, "write", load_after_the_first_notice)
    capsys.readouterr()
    first = pipeline.main(["--email", "execute"])
    second = pipeline.main(["--email", "execute"])
    assert len(handed) == 2, "the next round mailed a notice of the first one again"
    assert loads == [2] and "another round holds" in capsys.readouterr().err
    assert (first, second) == (0, 0)
    assert sorted(_rows(layout, "SELECT jobid, status FROM job_actions "
                                "WHERE action = 'email'")) == [("1", "done"), ("2", "done")]


def test_an_email_round_refuses_a_since_it_cannot_read(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    with pytest.raises(settings.ConfigError) as raised:
        pipeline.resolve(pipeline_args("--email", "test", "--since", "1h30m"))
    assert "[mail] since" in str(raised.value) and "'1h30m'" in str(raised.value)
    assert pipeline.resolve(pipeline_args("--sweep", "--since", "1h30m")).since == "1h30m"


def test_since_alone_does_not_turn_the_interlock_off(tmp_path, monkeypatch, capsys):
    _, handed = _armed(tmp_path, monkeypatch, capsys)
    assert pipeline.main(["--email", "execute", "--since", "72h"]) == 0
    assert len(handed) == 1
    assert pipeline.main(["--email", "execute", "--since", "72h"]) == 0
    assert len(handed) == 1, "--since is not a selection, so the interlock still holds"


def test_an_explicit_run_mails_a_job_that_was_already_told(tmp_path, monkeypatch, capsys):
    layout, handed = _armed(tmp_path, monkeypatch, capsys)
    assert pipeline.main(["--email", "execute"]) == 0
    assert len(handed) == 1
    rows = len(_rows(layout, "SELECT 1 FROM job_actions WHERE action='email'"))

    assert pipeline.main(["--email", "execute", "--run", "latest", "--resend"]) == 0
    assert len(handed) == 2, "a named set means that set, however recently it was told"
    assert len(_rows(layout, "SELECT 1 FROM job_actions "
                             "WHERE action='email'")) == rows, "and it is still one row"


def test_naming_a_run_is_not_by_itself_a_licence_to_mail_again(tmp_path, monkeypatch, capsys):
    _, handed = _armed(tmp_path, monkeypatch, capsys)
    assert pipeline.main(["--email", "execute"]) == 0
    assert len(handed) == 1

    assert pipeline.main(["--email", "execute", "--run", "latest"]) == 0
    assert len(handed) == 1, "the same jobs, and they have all been told"

    assert pipeline.main(["--email", "execute", "--run", "latest", "--resend"]) == 0
    assert len(handed) == 2, "and this is the flag that says otherwise"


def test_a_notice_the_transport_had_when_the_round_stopped_is_not_mailed_again(
        tmp_path, monkeypatch, capsys):
    layout, handed = _armed(tmp_path, monkeypatch, capsys)
    from sgpu.sweep import email_user

    def taken(*args, **kwargs):
        handed.append(kwargs.get("input", b""))
        if len(handed) == 1:
            raise settings.Terminated("stopped by signal 15")
        return _Proc()

    monkeypatch.setattr(email_user.subprocess, "run", taken)
    email = "SELECT status, outcome FROM job_actions WHERE action = 'email'"
    assert pipeline.main(["--email", "execute"]) == 143
    assert pipeline.main(["--email", "execute"]) == 0
    assert len(handed) == 1, "it may have been delivered, so it is not sent again"
    assert _rows(layout, email) == [("failed", "sending")]

    assert pipeline.main(["--email", "execute", "--run", "latest", "--resend"]) == 0
    assert len(handed) == 2, "--resend sends it again on purpose"
    assert _rows(layout, email) == [("done", "")]


@pytest.mark.parametrize("code", [137, 143])
def test_a_notice_whose_sendmail_wrapper_reports_a_signal_is_not_mailed_again(
        tmp_path, monkeypatch, capsys, code):
    layout, handed = _armed(tmp_path, monkeypatch, capsys)
    from sgpu.sweep import email_user

    def taken(argv, **kwargs):
        handed.append(kwargs.get("input", b""))
        return subprocess.CompletedProcess(argv, code, b"", b"")

    monkeypatch.setattr(email_user.subprocess, "run", taken)
    email = "SELECT status, outcome, detail FROM job_actions WHERE action = 'email'"
    assert pipeline.main(["--email", "execute"]) == 1
    again = pipeline.main(["--email", "execute"])
    assert len(handed) == 1, "the wrapper may have handed it on, so it is not sent again"
    assert again == 0
    (status, outcome, detail), = _rows(layout, email)
    assert (status, outcome) == ("failed", "unknown")
    assert "exited %d, which a wrapper reports when signal %d stops" % (code, code - 128) in detail


def test_untold_asks_accounting_whether_an_earlier_notice_was_about_this_job(
        tmp_path, monkeypatch, accounting):
    now, day = 1_794_000_000, 86400
    runs, _ = accounting
    runs["6262"] = [(now - day, 0), (now, 0)]
    runs["7373"] = [(now - 31 * day, 0), (now, 1)]
    runs["5555"] = [(now - 3 * day, 15), (now - 2 * day, 16), (now - day, 17), (now, 18)]
    runs["8484"] = [(now - 70 * day, 0), (now, 1)]
    runs["9595"] = [(now - 2 * day, 0), (now - day, 1), (now, 0)]
    layout = _config(tmp_path, monkeypatch)
    layout.ensure()
    db = load_store.connect(layout.db)
    with db:
        for jobid, user, start in (("4242", "alice", now - day), ("6262", "dave", now - day),
                                   ("7373", "erin", now - 31 * day),
                                   ("5555", "carol", now - 2 * day),
                                   ("8484", "frank", now - 70 * day),
                                   ("9595", "grace", now - day)):
            db.execute("INSERT INTO job_actions (jobid, start_s, action, status, decided_at,"
                       " partition, user) VALUES (?, ?, 'email', 'done',"
                       " '2026-10-01T00:05:00Z', 'gpu', ?)", (jobid, start, user))
    db.close()
    round = pipeline.resolve(pipeline_args("--kill", "--email"))
    planned = [decision.for_job({"jobid": jobid, "user": user, "partition": "gpu",
                                 "start_s": now},
                                decision.KILL, "planned", "", "2026-11-07T00:00:00Z")
               for jobid, user in (("4242", "bob"), ("6262", "dave"), ("7373", "erin"),
                                   ("5555", "carol"), ("8484", "frank"), ("9595", "grace"))]
    assert [(one.jobid, one.user) for one in pipeline.untold(round, planned)] == \
        [("4242", "bob"), ("6262", "dave"), ("9595", "grace")], \
        "another owner, and two jobs whose count starts again at 0; not the restarted jobs"


def test_a_job_accounting_cannot_place_is_told_and_its_record_says_why(tmp_path, monkeypatch,
                                                                     capsys, accounting):
    runs, _ = accounting
    runs["1"] = None
    layout, handed = _armed(tmp_path, monkeypatch, capsys)
    db = load_store.connect(layout.db)
    with db:
        db.execute("INSERT INTO job_actions (jobid, start_s, action, status, decided_at,"
                   " partition, user, source) VALUES ('1', 1789996400, 'email', 'done',"
                   " '2026-10-01T00:05:00Z', 'gpu', 'alice', 'decided')")
    db.close()
    assert pipeline.main(["--email", "execute"]) == 0
    assert len(handed) == 1, "the earlier notice may have been about another job"
    told = _rows(layout, "SELECT detail FROM job_actions WHERE action = 'email'"
                         " AND start_s = 1790000000")
    assert told and "accounting could not say" in told[0][0]


def test_a_preview_cannot_unsend_a_notice(tmp_path, monkeypatch, capsys):
    layout, handed = _armed(tmp_path, monkeypatch, capsys)
    assert pipeline.main(["--email", "execute"]) == 0
    assert len(handed) == 1
    sent = _rows(layout, "SELECT jobid, status FROM job_actions WHERE action='email'")
    assert sent and {status for _, status in sent} == {"done"}

    assert pipeline.main(["--email", "--run", "latest", "--resend"]) == 0
    assert _rows(layout, "SELECT jobid, status FROM job_actions WHERE action='email'") \
        == sent, "the preview rewrote the record of what was delivered"

    assert pipeline.main(["--email", "execute"]) == 0
    assert len(handed) == 1, "so the standing round still knows they were told"


_ELEMENT = dict(jobid="4200_7", jobid_raw="4242")

_ROUNDS = {
    "decided": (["--kill", "--run", "latest"], ["--email", "execute"]),
    "wasteful": (["--email", "execute", "--notify", "wasteful"],),
    "same-round": (["--kill", "--run", "latest", "--email", "execute"],),
}

_RESEND = {
    "decided": ["--email", "execute", "--run", "latest", "--resend"],
    "wasteful": ["--email", "execute", "--notify", "wasteful", "--run", "latest", "--resend"],
    "same-round": ["--email", "execute", "--run", "latest", "--resend"],
}


def _mailed(tmp_path, monkeypatch):
    """A round configured to mail through sendmail; what it hands sendmail is in the list.
    Any other command is refused."""
    layout = _config(tmp_path, monkeypatch,
                     extra='transport = "sendmail"\nfrom_address = "sweep@example.edu"\n')
    handed: list = []

    def run(*args, **kwargs):
        if "input" not in kwargs:
            return _forbidden(*args, **kwargs)
        handed.append(kwargs["input"])
        return _Proc()

    monkeypatch.setattr(subprocess, "run", run)
    return layout, handed


def _two_rounds(tmp_path, monkeypatch, first, then, mode):
    """Two rounds an hour apart, each observing one job of alice's that started at the same
    time, as ``first`` and then as ``then``, and each notifying as ``mode`` says."""
    layout, handed = _mailed(tmp_path, monkeypatch)
    for hours, job in ((2, first), (1, then)):
        _observed_in_store(layout, [_observation(run_id=_hours_ago(hours), **job)])
        for argv in _ROUNDS[mode]:
            assert pipeline.main(argv) == 0
    return layout, handed


@pytest.mark.parametrize("mode", list(_ROUNDS))
@pytest.mark.parametrize("first,then", [(dict(jobid="4242"), _ELEMENT),
                                        (_ELEMENT, dict(jobid="4242"))],
                         ids=["raw-then-element", "element-then-raw"])
def test_an_array_element_told_under_one_id_is_not_told_again_under_the_other(
        tmp_path, monkeypatch, capsys, first, then, mode):
    layout, handed = _two_rounds(tmp_path, monkeypatch, first, then, mode)
    assert len(handed) == 1, "one element of the array, one run: its owner is told once"

    assert pipeline.main(_RESEND[mode]) == 0
    assert len(handed) == 2, "--resend still sends it again on purpose"


@pytest.mark.parametrize("mode", list(_ROUNDS))
@pytest.mark.parametrize("then", [dict(jobid="4200_8", jobid_raw="4243"),
                                  dict(jobid="4200_9", jobid_raw="4200"), dict(jobid="4200")],
                         ids=["next-element", "element-with-the-array-id", "array-id"])
def test_another_element_of_the_same_array_is_still_told(tmp_path, monkeypatch, capsys, then,
                                                         mode):
    _, handed = _two_rounds(tmp_path, monkeypatch, _ELEMENT, then, mode)
    assert len(handed) == 2, "another element of array 4200 is another job"


@pytest.mark.parametrize("notify", ["decided", "wasteful"])
def test_an_element_decided_under_both_ids_is_one_job_in_its_notice(tmp_path, monkeypatch,
                                                                     capsys, notify):
    layout, handed = _mailed(tmp_path, monkeypatch)
    for hours, job in ((2, dict(jobid="4242")), (1, _ELEMENT)):
        _observed_in_store(layout, [_observation(run_id=_hours_ago(hours), **job)])
        assert pipeline.main(["--kill", "--run", "latest"]) == 0
    assert pipeline.main(["--email", "execute", "--notify", notify]) == 0
    assert len(handed) == 1
    assert _rows(layout, "SELECT jobid FROM job_actions WHERE action = 'email'") == \
        [("4200_7",)], "the newest record of the element, once"


_ONE_ELEMENT = (dict(jobid="100"), dict(jobid="90_3", jobid_raw="100"), dict(jobid="90_3"))


def _one_element_observed(layout, order):
    """Three rounds an hour apart, each observing the same run of one of alice's array elements:
    under its raw id 100, as 90_3 with that raw id, and as 90_3 alone, as a store from before
    raw ids has it. ``order`` says which round observes which."""
    for hours, at in zip((3, 2, 1), order):
        _observed_in_store(layout, [_observation(run_id=_hours_ago(hours), **_ONE_ELEMENT[at])])


def _subject(message: bytes) -> str:
    import email
    from email import policy
    return str(email.message_from_bytes(message, policy=policy.default)["Subject"])


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_an_element_observed_under_each_of_its_ids_is_warned_once(tmp_path, monkeypatch,
                                                                  order):
    layout, handed = _mailed(tmp_path, monkeypatch)
    _one_element_observed(layout, order)
    assert pipeline.main(["--email", "execute", "--notify", "wasteful"]) == 0
    assert len(handed) == 1
    assert "1 idle GPU job of yours" in _subject(handed[0]), "one job, so one entry"
    assert len(_rows(layout, "SELECT jobid FROM job_actions WHERE action = 'email'")) == 1


def _confirmed_cancellation(layout):
    """A confirmed cancellation of alice's job 100, of the run every observation here is of,
    that nobody has been told of yet."""
    db = load_store.connect(layout.db)
    with db:
        db.execute("INSERT INTO job_actions (jobid, start_s, action, status, decided_at, run_id,"
                   " partition, user, target, outcome) VALUES ('100', 1790000000, 'kill',"
                   " 'done', ?, ?, 'gpu', 'alice', '100', ?)",
                   (records.utcnow(), _hours_ago(1), vocabulary.CONFIRMED))
    db.close()


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_a_job_canceled_under_its_raw_id_is_not_also_warned_under_another(tmp_path,
                                                                          monkeypatch, order):
    layout, handed = _mailed(tmp_path, monkeypatch)
    _one_element_observed(layout, order)
    _confirmed_cancellation(layout)
    assert pipeline.main(["--email", "execute", "--notify", "wasteful"]) == 0
    assert len(handed) == 1, "only the notice that the job was canceled"
    assert "1 idle GPU job of yours" in _subject(handed[0])
    said = _said(handed[0])
    assert "no longer running" in said
    assert "nothing has been canceled" not in said.lower()
    assert _rows(layout, "SELECT jobid, source FROM job_actions WHERE action = 'email'") == \
        [("100", "killed")]


@pytest.mark.parametrize("link", ["covered", "outside-the-window"])
@pytest.mark.parametrize("first", ["warning", "cancellation"])
def test_a_job_told_under_one_id_is_not_warned_in_a_later_round_under_the_other(
        tmp_path, monkeypatch, first, link):
    layout, handed = _mailed(tmp_path, monkeypatch)
    if link == "outside-the-window":
        _observed_in_store(layout, [_observation(run_id=_hours_ago(30), jobid="90_3",
                                                 jobid_raw="100")])
    rounds = [(3, dict(jobid="100"))]
    if link == "covered":
        rounds.append((2, dict(jobid="90_3", jobid_raw="100")))
    rounds.append((1, dict(jobid="90_3")))
    for at, (hours, job) in enumerate(rounds):
        _observed_in_store(layout, [_observation(run_id=_hours_ago(hours), **job)])
        if not at and first == "cancellation":
            _confirmed_cancellation(layout)
        assert pipeline.main(["--email", "execute", "--notify", "wasteful"]) == 0
    assert _rows(layout, "SELECT jobid, source FROM job_actions WHERE action = 'email'") == \
        [("100", "killed" if first == "cancellation" else "wasteful")]
    assert len(handed) == 1, (
        "told under the raw id, the element is not warned again as 90_3, which only a stored "
        "observation from a round the notices passed over names beside 100")


@pytest.mark.parametrize("canceled", [False, True], ids=["warned", "canceled"])
def test_an_element_whose_ids_only_an_old_round_links_is_one_job_in_a_round(
        tmp_path, monkeypatch, canceled):
    layout, handed = _mailed(tmp_path, monkeypatch)
    for hours, job in ((30, dict(jobid="90_3", jobid_raw="100")), (2, dict(jobid="100")),
                       (1, dict(jobid="90_3"))):
        _observed_in_store(layout, [_observation(run_id=_hours_ago(hours), **job)])
    if canceled:
        _confirmed_cancellation(layout)
    assert pipeline.main(["--email", "execute", "--notify", "wasteful"]) == 0
    assert len(handed) == 1
    assert "1 idle GPU job of yours" in _subject(handed[0])
    assert ("nothing has been canceled" in _said(handed[0]).lower()) is not canceled


def _fresh_output(tmp_path, monkeypatch, capsys):
    """An armed round whose store exists, with an output directory no round has made yet."""
    layout, handed = _armed(tmp_path, monkeypatch, capsys)
    fresh = tmp_path / "fresh" / "out"
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(fresh))
    monkeypatch.setenv("SGPU_SWEEP_DB", layout.db)
    return fresh, handed


def test_a_new_output_directory_reaches_the_disk_before_the_first_notice(
        tmp_path, monkeypatch, capsys, fsyncs):
    fresh, handed = _fresh_output(tmp_path, monkeypatch, capsys)
    since = len(fsyncs)
    seen = []

    def taken(*args, **kwargs):
        seen.append([fsyncs.of(path) in fsyncs[since:]
                     for path in (tmp_path, fresh.parent, fresh, fresh / "actions")])
        handed.append(kwargs.get("input", b""))
        return _Proc()

    monkeypatch.setattr(email_user.subprocess, "run", taken)
    assert pipeline.main(["--email", "execute"]) == 0
    assert seen == [[True, True, True, True]], "a notice went out before its directories"


def test_a_new_output_directory_that_cannot_reach_the_disk_stops_the_round(
        tmp_path, monkeypatch, capsys):
    fresh, handed = _fresh_output(tmp_path, monkeypatch, capsys)
    parent = os.stat(tmp_path)
    real = os.fsync

    def failing(fd):
        found = os.fstat(fd)
        if (found.st_dev, found.st_ino) == (parent.st_dev, parent.st_ino):
            raise OSError(errno.EIO, "Input/output error")
        real(fd)

    monkeypatch.setattr(os, "fsync", failing)
    for attempt in ("first", "second"):
        assert pipeline.main(["--email", "execute"]) == 1, attempt
        err = capsys.readouterr().err
        assert "could not be made and forced to disk" in err and "Nothing was run." in err
    assert handed == [], "a notice went out although its directory may not survive a crash"
    assert not fresh.parent.exists(), "a directory whose name is not on disk was kept"


def test_a_wasteful_notice_does_not_spend_the_one_about_the_cancellation(
        tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch,
                     extra='transport = "sendmail"\nfrom_address = "sweep@example.edu"\n')
    _observed_in_store(layout, [_observation(jobid="1")])
    handed: list = []
    monkeypatch.setattr(email_user.subprocess, "run",
                        lambda *a, **kw: handed.append(kw.get("input", b"")) or _Proc())
    capsys.readouterr()

    assert pipeline.main(["--email", "execute", "--notify", "wasteful"]) == 0
    assert len(handed) == 1, "the measurement notice went out"
    assert _rows(layout, "SELECT source FROM job_actions WHERE action='email'") \
        == [("wasteful",)], "and the row remembers what it was about"

    assert pipeline.main(["--kill"]) == 0
    assert pipeline.main(["--email", "execute"]) == 0
    assert len(handed) == 2, "the notice about the decision is still owed"

    assert pipeline.main(["--email", "execute"]) == 0
    assert len(handed) == 2, "and having been sent, it is not owed twice"


def _killed_for_real(tmp_path, monkeypatch, observations, snapshot=None):
    layout = _config(tmp_path, monkeypatch,
                     extra='transport = "sendmail"\nfrom_address = "sweep@example.edu"\n')
    _observed_in_store(layout, observations, snapshot)
    _slurm_allows(monkeypatch, "1")
    handed: list = []

    def run(*args, **kw):
        if kw.get("input"):
            handed.append(kw["input"])
        return _Proc()

    monkeypatch.setattr(email_user.subprocess, "run", run)
    return layout, handed


def _said(message: bytes) -> str:
    import email
    from email import policy
    parsed = email.message_from_bytes(message, policy=policy.default)
    return " ".join(email_user.plain_body(parsed).split())


def test_a_warning_round_tells_a_cancelled_job_it_was_cancelled(tmp_path, monkeypatch):
    layout, handed = _killed_for_real(tmp_path, monkeypatch, [_observation(jobid="1")])
    assert pipeline.main(["--kill", "execute"]) == 0
    assert _rows(layout, "SELECT status FROM job_actions WHERE action='kill'") == [("done",)]

    assert pipeline.main(["--email", "execute", "--notify", "wasteful"]) == 0
    assert len(handed) == 1
    said = _said(handed[0])
    assert "no longer running" in said
    assert "nothing has been canceled" not in said.lower()
    assert _rows(layout, "SELECT source FROM job_actions WHERE action='email'") \
        == [("killed",)], "it was the cancellation notice, and is recorded as one"

    assert pipeline.main(["--email", "execute", "--notify", "killed"]) == 0
    assert len(handed) == 1, "so the cancellation is not announced twice"


def test_a_warning_round_splits_a_user_by_what_happened(tmp_path, monkeypatch):
    observed = _one_run(dict(jobid="1"), dict(jobid="2"))
    layout, handed = _killed_for_real(
        tmp_path, monkeypatch, observed,
        _snapshot(run_id=observed[0]["run_id"], wasteful_jobs=2, qualified_jobs=2,
                  either_qualified_jobs=2))
    assert pipeline.main(["--kill", "execute"]) == 0
    assert sorted(_rows(layout, "SELECT jobid, status FROM job_actions "
                                "WHERE action='kill'")) == [("1", "done"), ("2", "skipped")]

    assert pipeline.main(["--email", "execute", "--notify", "wasteful"]) == 0
    assert len(handed) == 2, "one message cannot say both"
    told = sorted(_said(one) for one in handed)
    assert any("no longer running" in one for one in told)
    assert any("nothing has been canceled" in one.lower() for one in told)
    assert sorted(_rows(layout, "SELECT jobid, source FROM job_actions "
                                "WHERE action='email'")) \
        == [("1", "killed"), ("2", "wasteful")]


def test_a_job_warned_before_it_was_cancelled_is_still_told(tmp_path, monkeypatch):
    layout, handed = _killed_for_real(tmp_path, monkeypatch, [_observation(jobid="1")])
    assert pipeline.main(["--email", "execute", "--notify", "wasteful"]) == 0
    assert len(handed) == 1

    assert pipeline.main(["--kill", "execute"]) == 0
    assert pipeline.main(["--email", "execute", "--notify", "wasteful"]) == 0
    assert len(handed) == 2, "a delivered warning does not spend the cancellation notice"
    assert "no longer running" in _said(handed[1])


def _taken_then_stopped_once(handed):
    stopped: list = []

    def run(*args, **kw):
        handed.append(kw["input"])
        if not stopped:
            stopped.append(True)
            raise settings.Terminated("stopped by signal 15")
        return _Proc()

    return run


def test_a_cancellation_notice_stopped_after_a_delivered_warning_is_not_sent_twice(
        tmp_path, monkeypatch):
    layout, handed = _killed_for_real(tmp_path, monkeypatch, [_observation(jobid="1")])
    assert pipeline.main(["--email", "execute", "--notify", "wasteful"]) == 0
    assert pipeline.main(["--kill", "execute"]) == 0
    monkeypatch.setattr(email_user.subprocess, "run", _taken_then_stopped_once(handed))
    assert pipeline.main(["--email", "execute", "--notify", "wasteful"]) == 143
    assert pipeline.main(["--email", "execute", "--notify", "wasteful"]) == 0
    assert len(handed) == 2, "the warning, and the cancellation notice once"
    assert sorted(_rows(layout, "SELECT source, status, outcome FROM job_actions"
                                " WHERE action = 'email'")) == \
        [("killed", "failed", "sending"), ("wasteful", "done", "")]


def test_a_cancellation_notice_stopped_after_a_delivered_dry_run_notice_is_not_sent_twice(
        tmp_path, monkeypatch):
    layout, handed = _killed_for_real(tmp_path, monkeypatch, [_observation(jobid="1")])
    assert pipeline.main(["--kill", "--email", "execute"]) == 0
    db = sqlite3.connect(layout.db)
    with db:
        db.execute("UPDATE job_actions SET decided_at = '2026-01-01T00:00:00Z'"
                   " WHERE action = 'email'")
    db.close()
    monkeypatch.setattr(email_user.subprocess, "run", _taken_then_stopped_once(handed))
    assert pipeline.main(["--kill", "execute", "--email", "execute"]) == 143
    assert pipeline.main(["--email", "execute"]) == 0
    assert len(handed) == 2, "the dry-run notice, and the cancellation notice once"
    assert sorted(_rows(layout, "SELECT source, status, outcome FROM job_actions"
                                " WHERE action = 'email'")) == \
        [("decided", "done", ""), ("killed", "failed", "sending")]


def test_kill_has_no_test_mode(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    assert pipeline.main(["--kill", "test"]) == 2
    said = capsys.readouterr().err
    assert "'test' is not a mode" in said
    assert "dry-run, execute" in said and "test," not in said

    assert pipeline.main(["--kill=test"]) == 2
    assert "test" in capsys.readouterr().err


def test_the_mistyped_word_refusal_offers_the_flags_own_words(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    assert pipeline.main(["--email", "nope"]) == 2
    assert "dry-run, test, execute" in capsys.readouterr().err


def test_no_write_refuses_a_test_too(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    assert pipeline.main(["--no-write", "--sweep", "--email", "test"]) == 2
    assert "--no-write cannot be combined with `test`" in capsys.readouterr().err


def test_only_the_word_on_the_command_line_arms_the_kill_stage(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    assert pipeline.resolve(pipeline_args("--kill", "execute")).kill == "execute"
    assert pipeline.resolve(pipeline_args("--kill", "dry-run")).kill == "dry-run"


def test_arming_one_action_does_not_arm_the_other(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    round = pipeline.resolve(pipeline_args("--kill", "execute", "--email"))
    assert round.kill == "execute" and round.email == "dry-run"


def test_no_partitions_anywhere_is_a_message_not_a_traceback(tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.toml"
    path.write_text('[paths]\nbase = "%s"\n' % (tmp_path / "out"))
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    settings._CONFIG_CACHE.clear()
    assert pipeline.main(["--sweep"]) == 2
    assert "[sweep] partitions" in capsys.readouterr().err


def _stub_sweep(monkeypatch, layout, writes=True, status=0, snapshot=None):
    from sgpu.sweep import preflight, sweep
    monkeypatch.setattr(preflight, "check", lambda cfg=None: (0, object()))
    monkeypatch.setattr(pipeline, "plan_for", lambda round: SimpleNamespace(run_id=records.utcnow()))

    def fake(partition, plan):
        layout.ensure()
        health = (snapshot if snapshot is not None
                  else _snapshot(partition, run_id=getattr(plan, "run_id", "")))
        if writes:
            pathlib.Path(layout.observations(partition)).write_text(json.dumps(
                _observation(partition=partition, run_id=health["run_id"]), sort_keys=True)
                + "\n")
        pathlib.Path(layout.health(partition)).write_text(json.dumps(health))
        return status

    monkeypatch.setattr(sweep, "sweep_one_partition", fake)


def test_a_round_makes_the_directory_of_a_store_kept_apart_from_its_output(
        tmp_path, monkeypatch, fsyncs):
    layout = _config(tmp_path, monkeypatch)
    db = tmp_path / "stores" / "sweep" / "idle.sqlite3"
    monkeypatch.setenv("SGPU_SWEEP_DB", str(db))
    _stub_sweep(monkeypatch, layout, writes=False)
    assert pipeline.main(["--sweep"]) == 0
    with closing(sqlite3.connect(str(db))) as handle, handle:
        assert handle.execute("SELECT partition FROM sweep_health").fetchall() == [("gpu",)]
    synced = {key for directory, key in fsyncs if directory}
    assert fsyncs.of(str(tmp_path / "stores"))[1] in synced, "the new directory is not on disk"


def test_a_store_directory_that_cannot_be_made_stops_the_round_before_it_measures(
        tmp_path, monkeypatch, capsys):
    from sgpu.sweep import preflight
    _config(tmp_path, monkeypatch)
    blocker = tmp_path / "stores"
    blocker.write_text("a file where the store's directory would go\n")
    monkeypatch.setenv("SGPU_SWEEP_DB", str(blocker / "idle.sqlite3"))
    monkeypatch.setattr(preflight, "check", _forbidden)
    assert pipeline.main(["--sweep"]) == 1
    err = capsys.readouterr().err
    assert str(blocker) in err and "Nothing was run." in err
    assert not (tmp_path / "out").exists(), "a directory of a round that never ran was kept"


def test_a_partition_that_confirmed_nothing_is_not_a_failure(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    _stub_sweep(monkeypatch, layout, writes=False)
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--sweep", "--kill"]) == 0
    assert "nothing confirmed, nothing to load" in capsys.readouterr().out


def test_the_health_snapshot_is_loaded_even_when_nothing_was_confirmed(tmp_path,
                                                                      monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _stub_sweep(monkeypatch, layout, writes=False,
                snapshot=_snapshot(wasteful_jobs=0, qualified_jobs=0, either_qualified_jobs=0))
    assert pipeline.main(["--sweep"]) == 0
    assert _rows(layout, "SELECT partition, healthy FROM sweep_health") == [("gpu", 1)]


def test_a_failed_sweep_still_loads_whatever_it_wrote(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    _stub_sweep(monkeypatch, layout, status=1)
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--sweep", "--kill"]) == 1
    assert "loading whatever it wrote" in capsys.readouterr().err
    assert _rows(layout, "SELECT jobid FROM job_observations") == [("1",)]


def test_an_orphan_from_an_earlier_failed_load_is_taken_by_this_round(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    layout.ensure()
    orphan = layout.orphan("gpu", "2026-08-01T00:00:00Z")
    pathlib.Path(orphan).write_text(
        json.dumps(_observation(jobid="99", run_id="2026-08-01T00:00:00Z")) + "\n")
    _stub_sweep(monkeypatch, layout)

    assert pipeline.main(["--sweep"]) == 0
    assert sorted(_rows(layout, "SELECT jobid FROM job_observations")) == [("1",), ("99",)]
    assert pathlib.Path(layout.stored(orphan)).exists()


def test_an_orphan_already_in_the_store_is_not_loaded_again(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    layout.ensure()
    done = layout.stored(layout.orphan("gpu", "2026-08-01T00:00:00Z"))
    pathlib.Path(done).write_text(json.dumps(_observation(jobid="99")) + "\n")

    assert layout.unloaded("gpu") == []
    _stub_sweep(monkeypatch, layout)
    assert pipeline.main(["--sweep"]) == 0
    assert _rows(layout, "SELECT jobid FROM job_observations") == [("1",)]
    assert not pathlib.Path(done + ".last").exists()


def test_an_unhealthy_sweep_cancels_nothing_and_says_why_in_every_row(tmp_path, monkeypatch,
                                                                     capsys):
    layout = _config(tmp_path, monkeypatch)
    _stub_sweep(monkeypatch, layout, snapshot=_snapshot(identity_ok=False))
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--sweep", "--kill", "execute"]) == 0
    assert "unhealthy" in capsys.readouterr().err
    rows = _rows(layout, "SELECT status, detail FROM job_actions WHERE action = 'kill'")
    assert [status for status, _ in rows] == ["skipped"]
    assert "never_kill" in rows[0][1]
    assert _rows(layout, "SELECT healthy FROM sweep_health") == [(0,)]


def test_a_dry_run_is_not_silenced_by_an_unhealthy_sweep(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _stub_sweep(monkeypatch, layout, snapshot=_snapshot(identity_ok=False))
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--sweep", "--kill"]) == 0
    assert _rows(layout, "SELECT status FROM job_actions "
                         "WHERE action = 'kill'") == [("planned",)]


def test_the_sweep_is_skipped_entirely_when_only_a_later_stage_is_named(tmp_path,
                                                                       monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    from sgpu.sweep import preflight, sweep
    monkeypatch.setattr(preflight, "check", _forbidden)
    monkeypatch.setattr(sweep, "sweep_one_partition", _forbidden)
    monkeypatch.setattr(subprocess, "run", _forbidden)
    assert pipeline.main(["--kill", "--email"]) == 0


def test_one_batch_per_round_and_it_is_not_a_run_id(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch, extra="")
    _loaded_round(layout, [_observation(jobid="1", run_id="2026-08-01T00:00:00Z")])
    monkeypatch.setattr(subprocess, "run", _forbidden)
    assert pipeline.main(["--kill", "--email"]) == 0
    batches = _rows(layout, "SELECT DISTINCT batch FROM job_actions WHERE action='email'")
    assert len(batches) == 1
    assert batches[0][0] != "2026-08-01T00:00:00Z"


def test_a_kill_round_decides_from_the_store_and_cancels_nothing(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout, _one_run(dict(jobid="1"), dict(jobid="2", user="bob")))
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--kill"]) == 0
    assert sorted(_rows(layout, "SELECT jobid, status FROM job_actions "
                                "WHERE action = 'kill'")) == [("1", "planned"),
                                                              ("2", "planned")]


def test_a_kill_round_never_reaches_for_the_sweep_or_prometheus(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    from sgpu.sweep import preflight, sweep
    monkeypatch.setattr(preflight, "check", _forbidden)
    monkeypatch.setattr(sweep, "sweep_one_partition", _forbidden)
    monkeypatch.setattr(subprocess, "run", _forbidden)
    assert pipeline.main(["--kill"]) == 0


def test_the_heavy_modules_are_imported_inside_the_stage_that_needs_them():
    tree = ast.parse(pathlib.Path(pipeline.__file__).read_text())
    top = {alias.name
           for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
           for alias in node.names}
    assert "sweep" not in top and "preflight" not in top


def test_nothing_is_decided_from_observations_that_never_reached_the_store(tmp_path,
                                                                          monkeypatch,
                                                                          capsys):
    layout = _config(tmp_path, monkeypatch)
    layout.ensure()
    pathlib.Path(layout.observations("gpu")).write_text(
        json.dumps(_observation()) + "\n")
    assert pipeline.main(["--kill"]) == 1
    assert "nothing was loaded for it" in capsys.readouterr().err
    assert list(pathlib.Path(layout.actions).glob("kills_*")) == []


def test_a_stale_snapshot_stops_an_execute_round(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout, snapshot=_snapshot(swept_at=_hours_ago(4)))
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--kill", "execute"]) == 0
    statuses = _rows(layout, "SELECT status, detail FROM job_actions WHERE action = 'kill'")
    assert [s for s, _ in statuses] == ["skipped"]
    assert "180m window it judged" in statuses[0][1]
    said = capsys.readouterr().err
    assert "not canceling" in said and "warnings are not affected" not in said


def test_a_fresh_snapshot_still_lets_an_execute_round_through(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout, snapshot=_snapshot(swept_at=_hours_ago(1)))
    cancelled = _slurm_allows(monkeypatch, "1")

    assert pipeline.main(["--kill", "execute"]) == 0
    assert cancelled == ["1"]
    assert _rows(layout, "SELECT status FROM job_actions WHERE action='kill'") == [("done",)]


def _failing_loader(only=None):
    from sgpu.sweep import load_actions

    real = load_actions.load_held

    def refuse(args):
        if only is None or any(only in path for path in args.files):
            return 1
        return real(args)

    return refuse


def test_a_cancelled_job_is_notified_even_when_its_load_failed(tmp_path, monkeypatch,
                                                              capsys):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout, snapshot=_snapshot(swept_at=_hours_ago(1)))
    _slurm_allows(monkeypatch, "1")
    monkeypatch.setattr(pipeline.load_actions, "load_held", _failing_loader("kills_"))

    assert pipeline.main(["--kill", "execute", "--email"]) == 1
    err = capsys.readouterr().err
    assert "jobs were CANCELLED; notifying their owners anyway" in err
    assert len(list(pathlib.Path(layout.notices).glob("*.eml"))) == 1


def test_a_decision_file_that_cannot_be_looked_up_after_its_load_failed_keeps_its_notices_owed(
        tmp_path, monkeypatch, capsys, stat_fails):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout, snapshot=_snapshot(swept_at=_hours_ago(1)))
    cancelled = _slurm_allows(monkeypatch, "1")
    real = pipeline.load_actions.load_held

    def refuse(args):
        if "kills_" in args.files[0]:
            stat_fails(args.files[0])
            return 1
        return real(args)

    monkeypatch.setattr(pipeline.load_actions, "load_held", refuse)
    assert pipeline.main(["--kill", "execute", "--email"]) == 1
    err = capsys.readouterr().err
    assert cancelled == ["1"]
    assert "email-users did not run" in err and "Input/output error" in err
    assert "notices stay owed" in err
    assert list(pathlib.Path(layout.notices).glob("*.eml")) == []

    stat_fails.clear()
    monkeypatch.setattr(pipeline.load_actions, "load_held", real)
    assert pipeline.main(["--email"]) == 0
    assert len(list(pathlib.Path(layout.notices).glob("*.eml"))) == 1


def test_a_planned_decision_whose_load_failed_waits_for_the_next_round(tmp_path,
                                                                      monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    monkeypatch.setattr(subprocess, "run", _forbidden)
    monkeypatch.setattr(pipeline.load_actions, "load_held", _failing_loader("kills_"))

    assert pipeline.main(["--kill", "--email"]) == 1
    assert "no confirmed jobs this round" in capsys.readouterr().out
    assert list(pathlib.Path(layout.notices).glob("*.eml")) == []


def test_email_alone_notifies_the_kills_nobody_has_been_told_about(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout, _one_run(dict(jobid="1"), dict(jobid="2", user="bob")))
    monkeypatch.setattr(subprocess, "run", _forbidden)
    assert pipeline.main(["--kill"]) == 0

    assert pipeline.main(["--email"]) == 0
    assert sorted(_rows(layout, "SELECT jobid, target FROM job_actions "
                                "WHERE action = 'email'")) == [
        ("1", "alice@example.edu"), ("2", "bob@example.edu")]
    assert len(list(pathlib.Path(layout.notices).glob("*.eml"))) == 2


def _sent(monkeypatch):
    from sgpu.sweep import email_user
    monkeypatch.setenv("SGPU_SWEEP_MAIL_TRANSPORT", "sendmail")
    monkeypatch.setattr(email_user.subprocess, "run", lambda *a, **kw: _Proc())


def _sent_over_graph(monkeypatch, posted=None):
    from sgpu.sweep import oauth_mail
    oauth_mail.forget_tokens()
    monkeypatch.setenv("SGPU_SWEEP_MAIL_TRANSPORT", "oauth")
    monkeypatch.setenv("SGPU_SWEEP_MAIL_FROM", "cluster@example.edu")
    monkeypatch.setenv(oauth_mail.TENANT_ENV, "tenant")
    monkeypatch.setenv(oauth_mail.CLIENT_ENV, "client")
    monkeypatch.setenv(oauth_mail.SECRET_ENV, "shhh")
    monkeypatch.setattr(oauth_mail.urllib.request, "urlopen",
                        lambda request, timeout=None, context=None: _Graph(request, posted))


class _Graph:
    def __init__(self, request, posted=None):
        if posted is not None:
            posted.append(request)
        token = "oauth2/v2.0/token" in request.full_url
        self.status = 200 if token else 202
        self._body = ('{"access_token": "eyJfake", "expires_in": 3600}' if token else "")

    def read(self, size=-1):
        return self._body.encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_a_job_whose_notice_was_sent_is_never_written_to_again(tmp_path, monkeypatch,
                                                              capsys):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    _slurm_allows(monkeypatch, "1")
    _sent(monkeypatch)

    assert pipeline.main(["--kill", "execute", "--email", "execute"]) == 0
    assert _rows(layout, "SELECT status FROM job_actions "
                         "WHERE action = 'email'") == [("done",)]

    assert pipeline.main(["--email", "execute"]) == 0
    assert "no kill decision" in capsys.readouterr().out


def test_a_dry_run_notice_does_not_block_the_real_one(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    monkeypatch.setattr(subprocess, "run", _forbidden)
    assert pipeline.main(["--kill", "--email"]) == 0
    assert _rows(layout, "SELECT status FROM job_actions "
                         "WHERE action = 'email'") == [("planned",)]

    _sent(monkeypatch)
    assert pipeline.main(["--email", "execute"]) == 0
    assert _rows(layout, "SELECT status FROM job_actions "
                         "WHERE action = 'email'") == [("done",)]


def test_a_repeating_dry_kill_round_mails_each_job_once(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch,
                     extra='transport = "sendmail"\nfrom_address = "sweep@example.edu"\n')
    _loaded_round(layout)
    from sgpu.sweep import email_user
    handed: list = []
    monkeypatch.setattr(email_user.subprocess, "run",
                        lambda *a, **kw: handed.append(kw.get("input", b"")) or _Proc())

    assert pipeline.main(["--kill", "--email", "execute"]) == 0
    assert len(handed) == 1, "the first round tells the owner"
    capsys.readouterr()

    assert pipeline.main(["--kill", "--email", "execute"]) == 0
    assert len(handed) == 1, "the job is decided again, and its owner is not told again"
    assert "already have a notice recorded" in capsys.readouterr().out
    assert _rows(layout, "SELECT status FROM job_actions WHERE action = 'email'") == [("done",)]


def test_a_cancellation_is_told_even_after_a_dry_run_notice(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch,
                     extra='transport = "sendmail"\nfrom_address = "sweep@example.edu"\n')
    _loaded_round(layout)
    from sgpu.sweep import email_user
    handed: list = []
    monkeypatch.setattr(email_user.subprocess, "run",
                        lambda *a, **kw: handed.append(kw.get("input", b"")) or _Proc())
    assert pipeline.main(["--kill", "--email", "execute"]) == 0
    assert len(handed) == 1

    _slurm_allows(monkeypatch, "1")
    assert pipeline.main(["--kill", "execute", "--email", "execute"]) == 0
    assert len(handed) == 2, "the warning was about a plan; this notice is about the cancellation"
    assert pipeline.main(["--email", "execute"]) == 0
    assert len(handed) == 2, "and after that, nothing is owed"


def test_without_a_readable_store_only_a_cancellation_is_told(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    pathlib.Path(layout.db).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(layout.db).write_text("not a database")
    round = pipeline.resolve(pipeline_args("--kill", "--email"))
    planned = decision.for_job({"jobid": "1", "user": "alice", "partition": "gpu"},
                               decision.KILL, "planned", "", "2026-09-01T00:00:00Z")
    done = decision.for_job({"jobid": "2", "user": "alice", "partition": "gpu"},
                            decision.KILL, "done", "", "2026-09-01T00:00:00Z")
    assert [one.jobid for one in pipeline.untold(round, [planned, done])] == ["2"]
    assert "could not say who was already told" in capsys.readouterr().out


def test_a_store_that_cannot_be_looked_up_tells_only_a_cancellation(tmp_path, monkeypatch,
                                                                    capsys, stat_fails):
    layout = _config(tmp_path, monkeypatch)
    _observed_in_store(layout)
    round = pipeline.resolve(pipeline_args("--kill", "--email"))
    stat_fails(layout.db)
    planned = decision.for_job({"jobid": "1", "user": "alice", "partition": "gpu"},
                               decision.KILL, "planned", "", "2026-09-01T00:00:00Z")
    done = decision.for_job({"jobid": "2", "user": "alice", "partition": "gpu"},
                            decision.KILL, "done", "", "2026-09-01T00:00:00Z")
    assert [one.jobid for one in pipeline.untold(round, [planned, done])] == ["2"]
    said = capsys.readouterr()
    assert "could not say who was already told" in said.out
    assert "Input/output error" in said.err


def test_a_notice_skipped_for_want_of_an_address_is_offered_again(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch, domain="")
    _loaded_round(layout)
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--kill", "--email"]) == 0
    assert _rows(layout, "SELECT status, detail FROM job_actions "
                         "WHERE action = 'email'") == [("skipped", "no address for alice")]

    monkeypatch.setenv("SGPU_SWEEP_MAIL_DOMAIN", "example.edu")
    _sent(monkeypatch)
    assert pipeline.main(["--email", "execute"]) == 0
    assert _rows(layout, "SELECT status, target FROM job_actions "
                         "WHERE action = 'email'") == [("done", "alice@example.edu")]


def test_a_round_sends_over_the_oauth_transport_and_records_done(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    posted = []
    _sent_over_graph(monkeypatch, posted)

    assert pipeline.main(["--kill", "--email", "execute"]) == 0
    assert _rows(layout, "SELECT status, target FROM job_actions "
                         "WHERE action = 'email'") == [("done", "alice@example.edu")]
    assert [r.full_url.rsplit("/", 1)[-1] for r in posted] == ["token", "sendMail"]


def test_a_round_with_no_credentials_says_so_once_and_still_records_every_job(
        tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout, _one_run(dict(jobid="1"), dict(jobid="2", user="bob")))
    monkeypatch.setenv("SGPU_SWEEP_MAIL_TRANSPORT", "oauth")
    for name in ("SGPU_SWEEP_O365_TENANT_ID", "SGPU_SWEEP_O365_CLIENT_ID",
                 "SGPU_SWEEP_O365_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)

    assert pipeline.main(["--kill", "--email", "execute"]) == 1
    printed = capsys.readouterr()
    assert printed.err.count("cannot send") == 1
    assert "SGPU_SWEEP_O365_CLIENT_SECRET" in printed.err
    assert _rows(layout, "SELECT DISTINCT status FROM job_actions "
                         "WHERE action = 'email'") == [("failed",)]
    assert len(list(pathlib.Path(layout.notices).glob("*.eml"))) == 2


def test_since_bounds_how_far_back_a_first_notice_run_reaches(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    monkeypatch.setattr(subprocess, "run", _forbidden)
    assert pipeline.main(["--kill"]) == 0
    db = sqlite3.connect(layout.db)
    with db:
        db.execute("UPDATE job_actions SET decided_at = ? WHERE action = 'kill'",
                   (_hours_ago(48),))
    db.close()

    assert pipeline.main(["--email", "--since", "6h"]) == 0
    assert "no kill decision in the last 6h" in capsys.readouterr().out
    assert pipeline.main(["--email", "--since", "72h"]) == 0
    assert _rows(layout, "SELECT COUNT(*) FROM job_actions WHERE action='email'") == [(1,)]


def test_a_round_that_ran_the_kill_stage_does_not_reach_into_history(tmp_path, monkeypatch,
                                                                    capsys):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    monkeypatch.setattr(subprocess, "run", _forbidden)
    assert pipeline.main(["--kill"]) == 0
    pathlib.Path(layout.stored(layout.observations("gpu"))).unlink()

    assert pipeline.main(["--kill", "--email"]) == 0
    assert "no confirmed jobs this round" in capsys.readouterr().out
    assert _rows(layout, "SELECT COUNT(*) FROM job_actions WHERE action='email'") == [(0,)]


def test_the_notice_carries_the_name_and_the_reason_from_the_observations(tmp_path,
                                                                         monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    observation = _observation(run_id=records.utcnow())
    _loaded_round(layout, [observation])
    load_store.connect(layout.db).close()
    monkeypatch.setattr(subprocess, "run", _forbidden)
    db = load_store.connect(layout.db)
    with db:
        db.execute("INSERT INTO job_observations (run_id, partition, jobid, name, user, "
                   "account, label, verdict, withheld, qualified, summary, observed_at) "
                   "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                   (observation["run_id"], "gpu", "1", "train-bert", "alice", "lab",
                    "wasteful", "wasteful", "", 1, "never reached 2% on any card",
                    observation["run_id"]))
    db.close()
    assert pipeline.main(["--kill"]) == 0

    assert pipeline.main(["--email"]) == 0

    grouping = json.loads(next(pathlib.Path(layout.actions).glob("usergroup_*.json"))
                          .read_text())
    job = grouping["users"][0]["partitions"][0]["jobs"][0]
    assert job["name"] == "train-bert"
    assert job["account"] == "lab", "carried alongside it, and dropped here until recently"

    notice = next(pathlib.Path(layout.notices).glob("*.eml")).read_text()
    assert "never reached 2" in notice


def test_a_load_that_hangs_is_bounded_and_says_how_to_retry(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    round = pipeline.resolve(pipeline_args("--kill"))
    round.load_timeout = 1

    def hangs(argv):
        time.sleep(30)
        return 0

    assert pipeline.load(round, "LOAD", hangs, ["a.jsonl"]) is False
    err = capsys.readouterr().err
    assert "timed out after 1s" in err and "SGPU_SWEEP_NOLOCK=1" in err
    assert round.status == 1


def test_the_kill_step_is_not_cut_short_by_the_load_timeout(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    from sgpu.sweep import kill_jobs
    armed = []

    def decide(*args, **kwargs):
        armed.append((signal.getitimer(signal.ITIMER_REAL)[0], kwargs.get("execute")))
        return 0, None

    monkeypatch.setattr(kill_jobs, "decide_one", decide)
    assert pipeline.main(["--kill", "--load-timeout", "600"]) == 0
    assert armed == [(0.0, False)], "an alarm between scancel and its record would lose it"


def test_the_timeout_cannot_be_swallowed_by_the_loaders_own_error_handling():
    assert not issubclass(pipeline.LoadTimeout,
                          (OSError, ValueError, KeyError, sqlite3.Error))


def test_a_timeout_of_zero_disables_the_bound(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    round = pipeline.resolve(pipeline_args("--kill"))
    round.load_timeout = 0
    assert pipeline.load(round, "LOAD", lambda argv: 0, ["a.jsonl"]) is True


def test_a_step_that_refuses_its_arguments_cannot_end_the_round(tmp_path, monkeypatch,
                                                               capsys):
    _config(tmp_path, monkeypatch)
    round = pipeline.resolve(pipeline_args("--kill"))

    def refuses(argv):
        raise SystemExit(2)

    assert pipeline.load(round, "LOAD", refuses, ["a.jsonl"]) is False
    assert "a bug in the pipeline" in capsys.readouterr().err
    assert round.status == 1


def test_nolock_comes_from_the_one_implementation(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, extra="")
    seen = []
    round = pipeline.resolve(pipeline_args("--kill"))
    round.nolock = True
    pipeline.load(round, "LOAD", lambda argv: seen.append(argv) or 0, ["a.jsonl"])
    assert seen[0][-1] == "--nolock"


def test_the_mode_line_says_whether_this_was_a_rehearsal(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    monkeypatch.setenv(email_user.TEST_EMAIL_ENV, "me@example.edu")
    pipeline.banner(pipeline.resolve(pipeline_args("--kill", "execute", "--email")))
    printed = capsys.readouterr().out
    assert "mode    : kill=EXECUTE" in printed and "email=dry-run" in printed


def test_a_dry_round_says_the_redirect_is_set_without_claiming_to_use_it(
        tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    monkeypatch.setenv(email_user.TEST_EMAIL_ENV, "me@example.edu")
    pipeline.banner(pipeline.resolve(pipeline_args("--email")))
    printed = capsys.readouterr().out
    mode_line = [line for line in printed.splitlines()
                 if line.startswith("mode    :")][0]
    assert "me@example.edu" not in mode_line, "a dry round redirects nothing"
    assert "[mail] test_email is set to me@example.edu" in printed
    assert "`--email execute` is refused" in printed


def test_the_mode_line_never_calls_a_test_a_dry_run(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    monkeypatch.setenv(email_user.TEST_EMAIL_ENV, "me@example.edu")
    pipeline.banner(pipeline.resolve(pipeline_args("--email", "test")))
    printed = capsys.readouterr().out
    assert "email=TEST" in printed
    assert "dry-run" not in printed
    assert "-> me@example.edu" in printed, "and it says where, because that is the point"


def test_the_summary_counts_only_this_round(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    monkeypatch.setattr(subprocess, "run", _forbidden)
    assert pipeline.main(["--kill"]) == 0
    db = sqlite3.connect(layout.db)
    with db:
        db.execute("UPDATE job_actions SET decided_at = ?", (_hours_ago(48),))
    db.close()

    round = pipeline.resolve(pipeline_args("--kill"))
    pipeline.report(round)
    assert "(nothing)" in capsys.readouterr().out


def test_a_round_with_no_store_yet_does_not_read_as_broken(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    round = pipeline.resolve(pipeline_args("--kill"))
    pipeline.report(round)
    assert "nothing has been loaded yet" in capsys.readouterr().out


def test_a_whole_dry_round_never_reaches_off_the_host(tmp_path, monkeypatch):
    from sgpu import _lockprobe

    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout, _one_run(dict(jobid="1"), dict(jobid="2", user="bob")))
    _lockprobe.check(os.path.dirname(os.path.abspath(layout.db)))
    for name in ("run", "call", "check_call", "check_output", "Popen"):
        monkeypatch.setattr(subprocess, name, _forbidden)
    import smtplib
    monkeypatch.setattr(smtplib, "SMTP", _forbidden)
    monkeypatch.setattr(smtplib, "SMTP_SSL", _forbidden)
    import http.client
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", _forbidden)
    monkeypatch.setattr(http.client.HTTPSConnection, "request", _forbidden)

    assert pipeline.main(["--kill", "--email"]) == 0
    for path in pathlib.Path(layout.actions).glob("*.jsonl.last"):
        for line in path.read_text().splitlines():
            assert json.loads(line)["status"] in ("planned", "skipped")


class _Proc:
    returncode = 0
    stdout = ""
    stderr = ""


def _forbidden(*args, **kwargs):
    raise AssertionError("the round tried to execute something: %r" % (args,))


def pipeline_args(*argv):
    parsed = {}

    def capture(args):
        parsed["args"] = args
        raise _Stop()

    original = pipeline.resolve
    pipeline.resolve = capture
    try:
        pipeline.main(list(argv))
    except _Stop:
        pass
    finally:
        pipeline.resolve = original
    return parsed["args"]


class _Stop(Exception):
    pass


def test_a_partition_with_nothing_loaded_is_skipped_not_failed(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch, extra='')
    monkeypatch.setattr(settings, "partitions",
                        lambda named=(), table=None: ("gpu", "cpu", "other"))
    _loaded_round(layout)
    assert pipeline.main(["--kill"]) == 0
    printed = capsys.readouterr()
    for partition in ("cpu", "other"):
        assert "%s; nothing loaded" % partition in printed.out
    assert "FAILED" not in printed.out and "FAILED" not in printed.err
    assert _rows(layout, "SELECT COUNT(*) FROM job_actions WHERE action='kill'")[0][0] == 1


def test_an_email_only_round_does_not_announce_partitions_it_ignores(tmp_path, monkeypatch,
                                                                    capsys):
    layout = _config(tmp_path, monkeypatch)
    monkeypatch.setattr(settings, "partitions",
                        lambda named=(), table=None: ("gpu", "cpu"))
    layout.ensure()
    assert pipeline.main(["--email"]) == 0
    printed = capsys.readouterr().out
    assert "=== gpu" not in printed and "=== cpu" not in printed
    assert "notices" in printed


def test_the_three_stages_run_separately_reach_the_same_end_as_one_round(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    assert pipeline.main(["--kill"]) == 0
    assert pipeline.main(["--email"]) == 0
    assert _rows(layout, "SELECT COUNT(*) FROM job_actions WHERE action='kill'")[0][0] == 1
    assert _rows(layout, "SELECT COUNT(*) FROM job_actions WHERE action='email'")[0][0] == 1


def _rehearsal(monkeypatch, records, health=None):
    """A rehearsal that measures ``records`` and ``health``; by default the snapshot of their run."""
    import sgpu.sweep.sweep as sweep_module
    from sgpu.sweep import preflight
    run_id = records[0]["run_id"] if records else ""
    monkeypatch.setattr(sweep_module, "measure_partition",
                        lambda partition, plan: (0, records, health or _snapshot(run_id=run_id)))
    monkeypatch.setattr(pipeline, "plan_for", lambda round: object())
    monkeypatch.setattr(preflight, "check", lambda cfg=None: (0, object()))


def test_no_write_does_not_load_what_an_earlier_round_left(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    layout.ensure()
    stale = pathlib.Path(layout.observations("gpu"))
    stale.write_text(json.dumps(_observation(jobid="from-an-earlier-round")) + "\n")
    pathlib.Path(layout.health("gpu")).write_text(json.dumps(_snapshot()))
    _rehearsal(monkeypatch, [_observation(jobid="1")])

    assert pipeline.main(["--sweep", "--no-write"]) == 0
    assert not pathlib.Path(layout.db).exists(), "a stale artifact was loaded anyway"
    assert stale.exists(), "and the loader must not have renamed it to .last either"


def test_no_write_runs_the_kill_and_email_stages_in_memory(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch, 'recipients_file = "who.toml"\n')
    (tmp_path / "who.toml").write_text('alice = "alice@example.edu"\n')
    layout.ensure()
    _rehearsal(monkeypatch, [_observation(jobid="4242", user="alice")])

    assert pipeline.main(["--sweep", "--no-write", "--kill", "--email"]) == 0
    printed = capsys.readouterr().out
    assert "4242" in printed
    assert "would be" in printed
    assert "alice@example.edu" in printed
    assert "Nothing was written" in printed

    assert not pathlib.Path(layout.db).exists()
    assert list(pathlib.Path(layout.actions).glob("*")) == [], "no decision file"
    assert list(pathlib.Path(layout.notices).glob("*")) == [], "no .eml filed"


def test_the_rehearsal_banner_says_which_stages_work_in_memory(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch, 'recipients_file = "who.toml"\n')
    (tmp_path / "who.toml").write_text('alice = "alice@example.edu"\n')
    layout.ensure()
    _rehearsal(monkeypatch, [_observation(jobid="4242", user="alice")])

    assert pipeline.main(["--sweep", "--no-write", "--kill", "--email"]) == 0
    printed = " ".join(capsys.readouterr().out.split())
    assert ("The decisions and notices asked for are made in memory and shown below; none is "
            "recorded, filed or sent.") in printed
    assert "Nothing is decided or sent." not in printed

    assert pipeline.main(["--sweep", "--no-write"]) == 0
    printed = " ".join(capsys.readouterr().out.split())
    assert "The store is not read either. Nothing is decided or sent." in printed
    assert "in memory" not in printed


def test_a_rehearsal_can_never_be_armed(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    for argv in (["--sweep", "--no-write", "--kill", "execute"],
                 ["--sweep", "--no-write", "--email", "execute"]):
        assert pipeline.main(argv) == 2, argv
        assert "cannot be combined with `execute`" in capsys.readouterr().err


def test_no_write_without_a_sweep_is_refused(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    assert pipeline.main(["--no-write", "--kill"]) == 2
    assert "needs --sweep" in capsys.readouterr().err


def test_a_rehearsal_still_consults_the_health_gate(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    layout.ensure()
    _rehearsal(monkeypatch, [_observation(jobid="1")],
               health=_snapshot(identity_ok=False, classified_jobs=0, measured_jobs=0))

    assert pipeline.main(["--sweep", "--no-write", "--kill"]) in (0, 1)
    assert "health gate would refuse" in capsys.readouterr().out


def _thin(run_id, share):
    return _observation(run_id=run_id, verdict_metrics=[
        {"metric": "GPU%", "n": round(share * 180), "expected": 180}])


def test_a_rehearsal_judges_the_coverage_of_what_it_measured(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    layout.ensure()
    run_id = records.utcnow()
    _rehearsal(monkeypatch, [_thin(run_id, 0.1)], health=_snapshot(run_id=run_id, coverage=0.99))

    assert pipeline.main(["--sweep", "--no-write"]) == 0
    assert ("the confirmed jobs have 10% of their expected samples (needs 50%)"
            in capsys.readouterr().out)


def test_a_rehearsal_that_counted_wasteful_jobs_and_measured_none_refuses(tmp_path, monkeypatch,
                                                                          capsys):
    layout = _config(tmp_path, monkeypatch)
    layout.ensure()
    run_id = records.utcnow()
    _rehearsal(monkeypatch, [], health=_snapshot(run_id=run_id, wasteful_jobs=1))

    assert pipeline.main(["--sweep", "--no-write"]) == 0
    assert ("health gate would refuse this partition: no observations of run %s were found in "
            "this rehearsal's measurements" % run_id) in capsys.readouterr().out


def test_a_rehearsal_takes_no_coverage_from_the_snapshot_it_did_not_measure(tmp_path, monkeypatch,
                                                                           capsys):
    layout = _config(tmp_path, monkeypatch)
    layout.ensure()
    run_id = records.utcnow()
    _rehearsal(monkeypatch, [_thin(run_id, 0.9)], health=_snapshot(run_id=run_id, coverage=0.1))

    assert pipeline.main(["--sweep", "--no-write"]) == 0
    assert "expected samples" not in capsys.readouterr().out


def _gpu_only(run_id, share, jobid="77"):
    return _observation(jobid=jobid, run_id=run_id, qualified=False, gpu_qualified=True,
                        gpu_label="wasteful", gpu_verdict="wasteful",
                        verdict_metrics=[{"metric": "GPU%", "n": round(share * 180),
                                          "expected": 180}])


def _gpu_only_snapshot(run_id):
    return _snapshot(run_id=run_id, qualified_jobs=0, gpu_wasteful_jobs=1, gpu_qualified_jobs=1,
                     either_qualified_jobs=1)


@pytest.mark.parametrize("labels", ['["gpu-wasteful"]', '["wasteful", "gpu-wasteful"]'],
                         ids=["gpu-only", "both"])
def test_a_rehearsal_judges_and_decides_the_jobs_its_kill_labels_act_on(tmp_path, monkeypatch,
                                                                          capsys, labels):
    layout = _config(tmp_path, monkeypatch, "[kill]\nlabels = %s\n" % labels)
    layout.ensure()
    run_id = records.utcnow()
    _rehearsal(monkeypatch, [_gpu_only(run_id, 0.1)], health=_gpu_only_snapshot(run_id))

    assert pipeline.main(["--sweep", "--no-write", "--kill"]) == 0
    printed = capsys.readouterr().out
    assert "the confirmed jobs have 10% of their expected samples (needs 50%)" in printed
    assert re.search(r"^\s*77\s+alice\s+planned\s*$", printed, re.M), printed


def test_a_rehearsal_on_wasteful_alone_leaves_gpu_only_jobs_alone(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    layout.ensure()
    run_id = records.utcnow()
    _rehearsal(monkeypatch, [_gpu_only(run_id, 0.1)], health=_gpu_only_snapshot(run_id))

    assert pipeline.main(["--sweep", "--no-write", "--kill"]) == 0
    printed = capsys.readouterr().out
    assert "expected samples" not in printed
    assert "kill-jobs: nothing confirmed, nothing to decide" in printed


def test_a_long_summary_is_cut_down_to_a_column(tmp_path):
    from sgpu.sweep import sweep
    one = "holygpu8a15602:0  never ran: no GPU% sample reached 2 anywhere in this window"
    assert len(sweep._brief(one)) < len(one)
    four = " | ".join([one] * 4)
    brief = sweep._brief(four)
    assert "(+3 more unit(s))" in brief and len(brief) < 100
    assert sweep._brief("") == ""


def test_an_empty_sweep_value_sweeps_every_configured_partition(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, partitions=("a", "b"))
    assert pipeline.resolve(pipeline_args("--sweep", "")).partitions == ("a", "b")


def test_the_run_selector_can_come_from_the_file(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill]\nrun = "latest"\n')
    assert pipeline.resolve(pipeline_args("--kill")).runs == ("latest",)

    _config(tmp_path, monkeypatch, 'run = "2,5"\n')
    assert pipeline.resolve(pipeline_args("--email")).runs == ("2", "5")


def test_the_kill_stages_key_answers_when_both_stages_run(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, 'run = "9"\n[kill]\nrun = "latest"\n')
    assert pipeline.resolve(pipeline_args("--kill", "--email")).runs == ("latest",)


def test_the_run_flag_beats_the_file(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, 'run = "latest"\n')
    assert pipeline.resolve(pipeline_args("--email", "--run", "7")).runs == ("7",)


def test_a_configured_run_is_ignored_by_a_sweep_and_says_so(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, '[kill]\nrun = "latest"\n')
    assert pipeline.resolve(pipeline_args("--sweep", "--kill")).runs == ()
    said = capsys.readouterr().err
    assert "[kill] run" in said and "latest" in said and "ignored" in said


def test_a_configured_run_does_not_make_resend_reachable(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, 'run = "latest"\n')
    assert pipeline.main(["--email", "--resend"]) == 2
    assert "--resend needs --run" in capsys.readouterr().err
    assert pipeline._selected(pipeline.resolve(pipeline_args("--email"))) is False


def test_a_selection_is_not_resolved_for_a_round_with_no_acting_stage(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    monkeypatch.setenv("SGPU_SWEEP_RUN", "latest")
    assert pipeline.resolve(pipeline_args()).runs == ()
    assert pipeline.resolve(pipeline_args("--kill")).runs == ("latest",)


def test_the_notify_source_can_come_from_the_file(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, 'notify = "wasteful"\n')
    assert pipeline.resolve(pipeline_args("--email")).notify == ("wasteful",)
    assert pipeline.resolve(pipeline_args("--email", "--notify", "killed")).notify == ("killed",)


def test_a_file_cannot_arm_either_stage(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, 'notify = "killed"\n[kill]\nrun = "latest"\n')
    round = pipeline.resolve(pipeline_args("--kill", "--email"))
    assert round.kill == "dry-run" and round.email == "dry-run"
    for extra in ('[kill]\nexecute = true\n', 'execute = true\n'):
        _config(tmp_path, monkeypatch, extra)
        with pytest.raises(settings.ConfigError):
            pipeline.resolve(pipeline_args("--kill", "--email"))


def test_an_excluded_user_is_not_reported_as_having_no_address(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, '[mail.only]\npartitions = ["other"]\n')
    layout = settings.Layout(str(tmp_path / "out"))
    _loaded_round(layout)
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--kill", "--email"]) == 0
    said = capsys.readouterr().err
    assert "no address for" not in said, said
    assert "outside [mail.only]/[mail.never]" in said, said
    assert _rows(layout, "SELECT status FROM job_actions "
                         "WHERE action = 'email'") == [("skipped",)]


def test_a_genuinely_missing_address_is_still_reported_as_one(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch, domain="")
    _loaded_round(layout)
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--kill", "--email"]) == 0
    said = capsys.readouterr().err
    assert "no address for alice" in said, said
    assert "outside [mail.only]" not in said, said


def test_an_email_only_round_needs_no_partition_list(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, partitions=())
    assert pipeline.resolve(pipeline_args("--email")).partitions == ()
    assert pipeline.main(["--email"]) == 0


def test_a_kill_round_falls_back_to_the_allowed_list(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill.only]\npartitions = ["gpu", "rtx"]\n',
            partitions=())
    assert pipeline.resolve(pipeline_args("--kill")).partitions == ("gpu", "rtx")


def test_the_configured_list_still_wins_over_the_allowed_list(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill.only]\npartitions = ["derived"]\n',
            partitions=("said",))
    assert pipeline.resolve(pipeline_args("--kill")).partitions == ("said",)


def test_the_sweep_flag_still_beats_both(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill.only]\npartitions = ["derived"]\n',
            partitions=())
    assert pipeline.resolve(pipeline_args("--sweep", "a,b", "--kill")).partitions == ("a", "b")


@pytest.mark.parametrize("argv,named", [
    (("--sweep", "gpu", "--sweep", "gpu_long"), ["gpu", "gpu_long"]),
    (("--sweep", "a,b", "--sweep", "c"), ["a", "b", "c"]),
    (("--sweep", "gpu", "--sweep", "gpu"), ["gpu"]),
    (("--sweep", "--sweep", "gpu"), ["gpu"]),
    (("--sweep",), []),
    (("--sweep", "--kill"), []),
    (("--kill",), None),
])
def test_every_sweep_flag_adds_its_partitions(tmp_path, monkeypatch, argv, named):
    _config(tmp_path, monkeypatch)
    assert pipeline_args(*argv).sweep == named


def test_a_repeated_sweep_flag_sweeps_every_partition_it_names(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, partitions=("configured",))
    _rehearsal(monkeypatch, [_observation(jobid="1")])

    assert pipeline.main(["--sweep", "gpu", "--sweep", "gpu_long", "--no-write"]) == 0
    printed = capsys.readouterr().out
    assert "=== gpu " in printed and "=== gpu_long " in printed
    assert "=== configured" not in printed


def test_the_fallback_is_only_for_the_kill_stage(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch, '[kill.only]\npartitions = ["derived"]\n',
            partitions=())
    assert pipeline.resolve(pipeline_args("--sweep")).partitions == ()
    assert pipeline.main(["--sweep"]) == 2


def test_a_bare_run_with_no_partitions_anywhere_still_refuses(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, '[kill.only]\npartitions = ["derived"]\n',
            partitions=())
    assert pipeline.main([]) == 2
    assert "no partitions" in capsys.readouterr().err


def test_a_kill_round_with_neither_refuses_and_names_both(tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch, '[kill.only]\nusers = ["alice"]\n', partitions=())
    assert pipeline.main(["--kill"]) == 2
    said = capsys.readouterr().err
    assert "[sweep] partitions" in said and "[kill.only] partitions" in said


def test_a_dry_kill_round_needs_no_re_measurement():
    round_ = pipeline.Round(layout=None, partitions=(), stages=frozenset(), kill="dry-run",
                            email="dry-run", batch="", nolock=False, since="", load_timeout=0,
                            config_file="", window="", workers=None)
    assert pipeline.recheck_for(round_) is None


def test_a_cancelling_round_re_measures_with_its_own_plan(monkeypatch):
    from sgpu.sweep import sweep

    seen = []
    monkeypatch.setattr(sweep, "recheck", lambda record, labels, plan: seen.append(plan))
    round_ = pipeline.Round(layout=None, partitions=(), stages=frozenset(), kill="execute",
                            email="dry-run", batch="", nolock=False, since="", load_timeout=0,
                            config_file="", window="", workers=None, plan="the plan")
    pipeline.recheck_for(round_)({"jobid": "1"}, ["wasteful"])
    assert seen == ["the plan"]


def test_a_cancelling_round_without_a_sweep_builds_one_re_measurement(monkeypatch):
    built = []
    monkeypatch.setattr(pipeline.kill_jobs, "live_recheck",
                        lambda: built.append(1) or (lambda record, labels: None))
    round_ = pipeline.Round(layout=None, partitions=(), stages=frozenset(), kill="execute",
                            email="dry-run", batch="", nolock=False, since="", load_timeout=0,
                            config_file="", window="", workers=None)
    first = pipeline.recheck_for(round_)
    assert pipeline.recheck_for(round_) is first and built == [1]


def test_a_live_re_measurement_that_cannot_be_prepared_refuses_every_cancel(monkeypatch):
    from sgpu.scope.errors import ScopeError
    from sgpu.sweep import sweep

    def broken(config_path=None):
        raise ScopeError("no Prometheus endpoint configured")

    monkeypatch.setattr(sweep, "recheck_plan", broken)
    refuse = pipeline.kill_jobs.live_recheck()
    assert "no Prometheus endpoint configured" in refuse({"jobid": "1"}, ["wasteful"])


def test_a_live_re_measurement_uses_the_plan_it_prepared(monkeypatch):
    from sgpu.sweep import sweep

    monkeypatch.setattr(sweep, "recheck_plan", lambda config_path=None: "prepared")
    monkeypatch.setattr(sweep, "recheck", lambda record, labels, plan: "used %s" % plan)
    assert pipeline.kill_jobs.live_recheck()({"jobid": "1"}, ["wasteful"]) == "used prepared"


def test_two_rounds_never_act_at_once(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    layout.ensure()
    with settings.round_lock(layout.base):
        with pytest.raises(settings.Busy, match="another round holds"):
            pipeline.run_round(pipeline.resolve(pipeline_args("--kill")))


def test_a_record_file_an_earlier_round_left_unloaded_is_loaded_first(tmp_path, monkeypatch,
                                                                      capsys):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    left = decision.for_job({"jobid": "9", "user": "alice", "partition": "gpu",
                             "run_id": "R0"}, decision.KILL, "done",
                            "canceled 9; now CANCELLED", "2026-09-01T00:00:00Z",
                            outcome="confirmed")
    actions = pathlib.Path(layout.actions)
    actions.mkdir(parents=True, exist_ok=True)
    (actions / "kills_gpu_left.jsonl").write_text(json.dumps(left.to_dict()) + "\n")
    assert pipeline.main(["--kill"]) == 0
    assert "left unloaded" in capsys.readouterr().out
    assert _rows(layout, "SELECT status FROM job_actions WHERE jobid = '9'") == [("done",)]
    assert (actions / "kills_gpu_left.jsonl.last").exists()


def test_a_round_whose_unloaded_records_will_not_load_neither_cancels_nor_mails(
        tmp_path, monkeypatch, capsys):
    from sgpu.sweep import email_user
    layout = _config(tmp_path, monkeypatch,
                     extra='transport = "sendmail"\nfrom_address = "sweep@example.edu"\n')
    _loaded_round(layout, snapshot=_snapshot(swept_at=_hours_ago(1)))
    cancelled = _slurm_allows(monkeypatch, "1")
    handed: list = []
    monkeypatch.setattr(email_user.subprocess, "run",
                        lambda *a, **kw: handed.append(kw.get("input", b"")) or _Proc())
    maybe_sent = decision.for_job(_observation(), decision.EMAIL, "failed",
                                  email_user.WITH_THE_TRANSPORT, "2026-09-01T00:00:00Z",
                                  target="alice@example.edu", source="decided",
                                  outcome="sending")
    actions = pathlib.Path(layout.actions)
    actions.mkdir(parents=True, exist_ok=True)
    left = actions / "email_20260901T000000Z.jsonl"
    left.write_text(json.dumps(maybe_sent.to_dict()) + "\n")
    real = pipeline.load_actions.load_held
    monkeypatch.setattr(pipeline.load_actions, "load_held", _failing_loader("email_"))

    assert pipeline.main(["--kill", "execute", "--email", "execute"]) == 1
    err = capsys.readouterr().err
    assert "kill-jobs and email-users did not run" in err
    assert left.name in err and "sgpu sweep load-actions" in err
    assert cancelled == [] and handed == []
    assert list(actions.glob("kills_*")) == []

    monkeypatch.setattr(pipeline.load_actions, "load_held", real)
    assert pipeline.main(["--kill", "--email", "execute"]) == 0
    assert handed == [], "the notice that may have gone out is in the store now"
    assert _rows(layout, "SELECT status, outcome FROM job_actions WHERE action = 'email'") == \
        [("failed", "sending")]


def test_a_round_whose_record_files_cannot_be_listed_neither_decides_nor_mails(
        tmp_path, monkeypatch, capsys, scandir_fails):
    from sgpu.sweep import email_user
    layout = _config(tmp_path, monkeypatch,
                     extra='transport = "sendmail"\nfrom_address = "sweep@example.edu"\n')
    _loaded_round(layout)
    handed: list = []
    monkeypatch.setattr(email_user.subprocess, "run",
                        lambda *a, **kw: handed.append(kw.get("input", b"")) or _Proc())
    scandir_fails(layout.actions)

    assert pipeline.main(["--kill", "--email", "execute"]) == 1
    err = capsys.readouterr().err
    assert "kill-jobs and email-users did not run" in err
    assert "%s could not be listed (Permission denied)" % layout.actions in err
    assert handed == []
    assert [name for name in os.listdir(layout.actions)
            if name.startswith(("kills_", "email_"))] == []


def test_the_email_step_is_not_cut_short_by_the_load_timeout(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _loaded_round(layout)
    armed = []

    def send(*args, **kwargs):
        armed.append(signal.getitimer(signal.ITIMER_REAL)[0])
        return [], None

    monkeypatch.setattr(email_user, "send_recorded", send)
    assert pipeline.main(["--kill", "--email", "--load-timeout", "600"]) == 0
    assert armed == [0.0], "the load timeout's alarm is armed while notices are sent"


def test_a_partition_that_confirmed_nothing_is_still_gated(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    unjudged = {key: value for key, value in _snapshot().items()
                if key not in ("healthy", "reasons", "notes", "judged_labels")}
    _stub_sweep(monkeypatch, layout, writes=False, snapshot=unjudged)

    assert pipeline.main(["--sweep"]) == 0
    kept = json.loads(pathlib.Path(layout.stored(layout.health("gpu"))).read_text())
    assert isinstance(kept["healthy"], bool)


def test_every_partition_is_measured_before_the_first_kill_decision(tmp_path, monkeypatch):
    from sgpu.sweep import sweep
    layout = _config(tmp_path, monkeypatch, partitions=("gpu", "other"))
    _stub_sweep(monkeypatch, layout)
    events = []
    measured, acted = sweep.sweep_one_partition, pipeline.act

    def measure(partition, plan):
        events.append("measure %s" % partition)
        return measured(partition, plan)

    def act(round, partition):
        events.append("act %s" % partition)
        return acted(round, partition)

    monkeypatch.setattr(sweep, "sweep_one_partition", measure)
    monkeypatch.setattr(pipeline, "act", act)
    monkeypatch.setattr(subprocess, "run", _forbidden)

    assert pipeline.main(["--sweep", "gpu,other", "--kill"]) == 0
    assert events == ["measure gpu", "measure other", "act gpu", "act other"]


def test_a_sweep_round_writes_and_loads_its_round_record_before_the_email_stage(
        tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _stub_sweep(monkeypatch, layout)
    stored, notify = [], pipeline.notify

    def spy(round):
        stored.append(_rows(layout, "SELECT healthy FROM round_health"))
        return notify(round)

    monkeypatch.setattr(pipeline, "notify", spy)
    assert pipeline.main(["--sweep", "--email"]) == 0
    assert pathlib.Path(layout.stored(layout.round_file())).exists()
    assert len(stored) == 1 and len(stored[0]) == 1


def test_a_round_gate_that_raises_fails_the_round_and_leaves_no_verdict(
        tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    layout.ensure()

    def refuse(*args, **kwargs):
        raise RuntimeError("made up for this test")

    monkeypatch.setattr(pipeline.round_gate, "gate", refuse)
    round = pipeline.resolve(pipeline_args("--sweep"))

    assert pipeline.round_verdict(round) is None
    assert round.verdict is None and round.status == 1
    assert "ROUND-GATE failed: RuntimeError: made up for this test" in capsys.readouterr().err


def test_a_failed_round_gate_loads_no_round_record(tmp_path, monkeypatch):
    layout = _config(tmp_path, monkeypatch)
    _stub_sweep(monkeypatch, layout)

    def refuse(*args, **kwargs):
        raise RuntimeError("made up for this test")

    monkeypatch.setattr(pipeline.round_gate, "gate", refuse)
    assert pipeline.main(["--sweep"]) == 1
    assert _rows(layout, "SELECT run_id FROM round_health") == []


def test_a_round_record_the_loader_refuses_fails_the_round(tmp_path, monkeypatch, capsys):
    from sgpu.sweep import preflight, sweep
    layout = _config(tmp_path, monkeypatch)
    monkeypatch.setattr(preflight, "check", lambda cfg=None: (0, object()))
    monkeypatch.setattr(pipeline, "plan_for", lambda round: object())
    monkeypatch.setattr(sweep, "sweep_one_partition", lambda partition, plan: 0)

    assert pipeline.main(["--sweep"]) == 1
    err = capsys.readouterr().err
    assert "LOAD-ROUND failed (exit 1)" in err
    assert "run_id" in err
    assert not pathlib.Path(layout.stored(layout.round_file())).exists()
    assert pathlib.Path(layout.round_file()).exists()


def test_the_round_gate_prints_its_verdict_reasons_and_unchecked_checks(
        tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    _stub_sweep(monkeypatch, layout, snapshot=_snapshot(slurm_ok=False))

    assert pipeline.main(["--sweep"]) == 0
    err = capsys.readouterr().err
    assert re.search(r"^round-gate: run \S+; unhealthy$", err, re.M)
    assert "  refused: scontrol ping failed" in err
    assert re.search(r"^  unchecked: .*pooled_share", err, re.M)


@pytest.mark.parametrize("found, line", [
    ("/etc/sgpu/health.toml", "health  : /etc/sgpu/health.toml"),
    ("", "health  : <none: [health] of the config above>"),
], ids=["named", "none"])
def test_the_banner_names_the_health_config(tmp_path, monkeypatch, capsys, found, line):
    _config(tmp_path, monkeypatch)
    round = pipeline.resolve(pipeline_args("--sweep"))
    monkeypatch.setattr(settings, "find_health_config", lambda: found)
    pipeline.banner(round)
    lines = capsys.readouterr().out.splitlines()
    assert lines[lines.index(next(one for one in lines if one.startswith("config  :"))) + 1] \
        == line


def test_a_rehearsal_says_when_the_round_gate_would_refuse_and_writes_nothing(
        tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    layout.ensure()
    run_id = records.utcnow()
    _rehearsal(monkeypatch, [_observation(run_id=run_id)],
               health=_snapshot(run_id=run_id, slurm_ok=False))

    assert pipeline.main(["--sweep", "--no-write"]) == 0
    out = capsys.readouterr().out
    assert "round gate would refuse this round: scontrol ping failed" in out
    assert "round gate: not checked: " in out
    assert not pathlib.Path(layout.round_file()).exists()
    assert not pathlib.Path(layout.db).exists()


def test_a_rehearsal_of_a_healthy_round_does_not_say_it_would_refuse(
        tmp_path, monkeypatch, capsys):
    _config(tmp_path, monkeypatch)
    _rehearsal(monkeypatch, [_observation()])

    assert pipeline.main(["--sweep", "--no-write"]) == 0
    out = capsys.readouterr().out
    assert "round gate would refuse" not in out
    assert "round gate: not checked: " in out


def _load_round_record(layout, record):
    from sgpu.sweep import load_actions
    path = pathlib.Path(layout.stored(layout.round_file()))
    path.write_text(json.dumps(record))
    db = load_store.connect(layout.db)
    try:
        load_actions.load_round(db, str(path))
    finally:
        db.close()


def _planned_for_a_run(tmp_path, monkeypatch, run_id="", snapshot_over=None, record=None):
    """Stores one run, its snapshot, its round record if given, and a dry kill decision."""
    layout = _config(tmp_path, monkeypatch)
    run_id = run_id or records.utcnow()
    _observed_in_store(layout, [_observation(jobid="1", run_id=run_id)],
                       _snapshot(run_id=run_id, **(snapshot_over or {})))
    if record is None:
        db = sqlite3.connect(layout.db)
        with db:
            db.execute("DELETE FROM round_health")
        db.close()
    else:
        _load_round_record(layout, dict(record, run_id=run_id))
    monkeypatch.setattr(subprocess, "run", _forbidden)
    assert pipeline.main(["--kill"]) == 0
    return layout, run_id


def _email_rows(layout):
    return _rows(layout, "SELECT status, detail FROM job_actions WHERE action = 'email'")


@pytest.mark.parametrize("snapshot_over,record,said", [
    (dict(healthy=False, reasons=["coverage too low"]), round_record(),
     "held by the health gate: health gate refused run %s of gpu: coverage too low"),
    ({}, round_record(healthy=False, reasons=["slurm down"]),
     "held by the health gate: round gate refused run %s: slurm down"),
    ({}, None, "held by the health gate: run %s has no round decision"),
], ids=["partition-refused", "round-refused", "no-round-row"])
def test_an_email_round_holds_the_notices_of_a_run_a_gate_refused(
        tmp_path, monkeypatch, capsys, snapshot_over, record, said):
    layout, run_id = _planned_for_a_run(tmp_path, monkeypatch, snapshot_over=snapshot_over,
                                        record=record)
    capsys.readouterr()

    assert pipeline.main(["--email"]) == 0
    assert _email_rows(layout) == [("skipped", said % run_id)]
    assert list(pathlib.Path(layout.notices).glob("*.eml")) == []
    assert "email-users: notices for alice held by the health gate; recorded as skipped" \
        in capsys.readouterr().err


def test_a_healthy_run_has_its_notice_composed(tmp_path, monkeypatch):
    layout, _run = _planned_for_a_run(tmp_path, monkeypatch, record=round_record())
    assert pipeline.main(["--email"]) == 0
    assert [status for status, _detail in _email_rows(layout)] == ["planned"]
    assert len(list(pathlib.Path(layout.notices).glob("*.eml"))) == 1


def test_a_job_recorded_as_canceled_is_notified_although_its_run_is_refused(
        tmp_path, monkeypatch):
    layout, _run = _planned_for_a_run(tmp_path, monkeypatch)
    db = sqlite3.connect(layout.db)
    with db:
        db.execute("UPDATE job_actions SET status = 'done', outcome = 'confirmed'"
                   " WHERE action = 'kill'")
    db.close()

    assert pipeline.main(["--email"]) == 0
    assert [status for status, _detail in _email_rows(layout)] == ["planned"]
    assert len(list(pathlib.Path(layout.notices).glob("*.eml"))) == 1


def test_held_notices_hold_every_pair_when_the_store_cannot_be_read(tmp_path, monkeypatch):
    _config(tmp_path, monkeypatch)
    round = pipeline.resolve(pipeline_args("--email"))
    planned = decision.Decision(jobid="1", action="email", status="planned", decided_at="T",
                                run_id="R1", partition="gpu")
    done = decision.Decision(jobid="2", action="kill", status="done", decided_at="T",
                             run_id="R2", partition="gpu")

    assert pipeline.held_notices(round, [planned, done]) == {
        ("R1", "gpu"): "held by the health gate: the store could not say whether the run "
                       "was judged"}


def test_held_notices_hold_every_pair_when_reading_the_store_fails(tmp_path, monkeypatch, capsys):
    layout = _config(tmp_path, monkeypatch)
    _observed_in_store(layout, [_observation(jobid="1", run_id="R1")],
                       _snapshot(run_id="R1"))

    def unreadable(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(pipeline.query, "gate_refusal", unreadable)
    round = pipeline.resolve(pipeline_args("--email"))
    planned = decision.Decision(jobid="1", action="email", status="planned", decided_at="T",
                                run_id="R1", partition="gpu")
    other = decision.Decision(jobid="3", action="email", status="planned", decided_at="T",
                              run_id="R3", partition="cpu")
    done = decision.Decision(jobid="2", action="kill", status="done", decided_at="T",
                             run_id="R2", partition="gpu")

    held = pipeline.held_notices(round, [planned, other, done])

    said = email_user.HELD + "the store could not say whether the run was judged"
    assert held == {("R1", "gpu"): said, ("R3", "cpu"): said}
    assert round.status == 1
    assert "disk I/O error" in capsys.readouterr().err


@pytest.mark.parametrize("record,said", [
    (None, "no round decision for this sweep"),
    (round_record(healthy=False, reasons=["slurm down"]), "round gate refused: slurm down"),
], ids=["no-round-row", "round-refused"])
def test_a_named_run_whose_round_was_not_judged_healthy_cancels_nothing(
        tmp_path, monkeypatch, capsys, record, said):
    layout = _config(tmp_path, monkeypatch)
    run_id = records.utcnow()
    _observed_in_store(layout, [_observation(jobid="1", run_id=run_id)],
                       snapshot=_snapshot(run_id=run_id))
    if record is None:
        db = sqlite3.connect(layout.db)
        with db:
            db.execute("DELETE FROM round_health")
        db.close()
    else:
        _load_round_record(layout, dict(record, run_id=run_id))
    asked = _slurm_never_asked(monkeypatch)

    assert pipeline.main(["--kill", "execute", "--run", "latest"]) == 0
    assert asked == []
    assert _rows(layout, "SELECT DISTINCT status FROM job_actions "
                         "WHERE action='kill'") == [("skipped",)]
    assert said in capsys.readouterr().err
