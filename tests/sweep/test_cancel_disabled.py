"""sgpu 0.1.0 does not cancel jobs: every way to arm the kill stage is refused before Slurm."""

import json
import pathlib
import sqlite3
import subprocess

import pytest
import typer

from sgpu.sweep import cli, decision, kill_jobs, operator_gate, pipeline, records, settings
from sgpu.sweep.vocabulary import NOTIFY

REFUSED = "does not cancel jobs"


@pytest.fixture
def nothing_runs(monkeypatch):
    """Fails the test if anything reaches the operator check or starts a process."""
    def forbidden(*args, **kwargs):
        raise AssertionError("a refused command reached %r" % (args,))

    for name in ("run", "Popen", "call", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, name, forbidden)
    monkeypatch.setattr(operator_gate, "admin_level", forbidden)
    monkeypatch.setattr(operator_gate, "require", forbidden)


def _artifact(tmp_path):
    path = tmp_path / "idle_gpu.jsonl.last"
    path.write_text(json.dumps({"run_id": "R1", "partition": "gpu", "jobid": "1",
                                "user": "alice", "qualified": True,
                                "start_s": 1_790_000_000}) + "\n")
    return str(path)


def test_this_release_ships_with_canceling_off():
    assert kill_jobs.CANCELS_JOBS is False


def test_the_front_page_says_this_release_refuses_to_cancel(capsys):
    assert cli.main(["--help"]) == 0
    printed = " ".join(capsys.readouterr().out.split())
    assert "This release cancels no job: `--kill execute` is refused with exit status 2" in printed
    assert "`--kill execute` is refused with exit status 2: this release cancels no job" in printed
    assert "to arm a stage" not in printed


def test_the_refusal_says_what_to_run_instead():
    said = kill_jobs.refusal("--kill execute")
    assert said.startswith("sgpu ") and said.endswith(
        " does not cancel jobs: --kill execute is refused; run the kill stage as a dry run to "
        "record its decisions.")


@pytest.mark.usefixtures("cancels_jobs")
def test_the_switch_is_the_only_thing_the_refusal_reads():
    assert kill_jobs.refusal("--kill execute") is None


@pytest.mark.usefixtures("nothing_runs")
@pytest.mark.parametrize("argv", [
    ["run", "--kill", "execute"],
    ["run", "--sweep", "--kill", "execute"],
    ["run", "--sweep", "gpu", "--kill", "execute", "--email", "execute"],
    ["run", "--run", "latest", "--kill", "execute", "--stale-ok"],
    ["run", "--kill", "execute", "--skip-health-gate"],
    ["run", "--kill", "execute", "--config", "sweep-enforce.toml"],
], ids=["kill", "with-sweep", "with-email", "stored-run", "skip-gate", "config"])
def test_sweep_run_kill_execute_is_refused_before_the_operator_check(argv, capsys):
    assert cli.invoke(argv) == 2
    err = capsys.readouterr().err
    assert REFUSED in err and "--kill execute is refused" in err


@pytest.mark.usefixtures("nothing_runs")
@pytest.mark.parametrize("extra", [[], ["--skip-health-gate"], ["--max-kills", "5"]],
                         ids=["execute", "skip-gate", "cap"])
def test_kill_jobs_execute_is_refused_before_the_operator_check(tmp_path, capsys, extra):
    out = tmp_path / "actions"
    argv = ["kill-jobs", _artifact(tmp_path), "--out", str(out), "--execute"] + extra
    assert cli.invoke(argv) == 2
    assert "--execute is refused" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.usefixtures("nothing_runs")
def test_the_module_entry_points_refuse_too(tmp_path, capsys):
    assert pipeline.main(["--kill", "execute"]) == 2
    assert kill_jobs.main([_artifact(tmp_path), "--out", str(tmp_path), "--execute"]) == 2
    assert capsys.readouterr().err.count(REFUSED) == 2


@pytest.mark.usefixtures("nothing_runs")
def test_the_round_refuses_an_execute_kill_given_to_it_directly(capsys):
    assert pipeline.run_from(cli.RunArgs(kill=settings.EXECUTE, sweep=[])) == 2
    assert "run: " in capsys.readouterr().err


@pytest.mark.usefixtures("nothing_runs")
def test_the_kill_stage_refuses_an_execute_given_to_it_directly(tmp_path, capsys):
    out = tmp_path / "actions"
    args = kill_jobs.KillJobsArgs(artifacts=(_artifact(tmp_path),), out=str(out), execute=True)
    assert kill_jobs.run_from(args) == 2
    records = [{"jobid": "1", "qualified": True, "partition": "gpu", "user": "alice"}]
    assert kill_jobs.decide_records(records, None, str(out), execute=True,
                                    skip_health=True) == (2, None)
    assert kill_jobs.decide_one(_artifact(tmp_path), str(out), execute=True) == (2, None)
    assert kill_jobs.run([_artifact(tmp_path)], str(out), execute=True) == 2
    assert not out.exists() and capsys.readouterr().err.count(REFUSED) == 4


KINDS = ("empty", "missing", "malformed", "valid")


def _inputs(tmp_path, kind):
    """Artifact paths: none, one that does not exist, one that is not JSON, or a real one."""
    if kind == "empty":
        return []
    if kind == "valid":
        return [_artifact(tmp_path)]
    path = tmp_path / ("idle_%s.jsonl.last" % kind)
    if kind == "malformed":
        path.write_text("{not json\n")
    return [str(path)]


@pytest.mark.usefixtures("nothing_runs")
@pytest.mark.parametrize("kind", KINDS)
def test_run_refuses_execute_before_it_reads_any_artifact(tmp_path, capsys, kind):
    out = tmp_path / "actions"
    assert kill_jobs.run(_inputs(tmp_path, kind), str(out), execute=True) == 2
    assert REFUSED in capsys.readouterr().err and not out.exists()


@pytest.mark.usefixtures("nothing_runs")
@pytest.mark.parametrize("kind", KINDS[1:])
def test_decide_one_refuses_execute_before_it_reads_the_artifact(tmp_path, capsys, kind):
    out = tmp_path / "actions"
    path, = _inputs(tmp_path, kind)
    assert kill_jobs.decide_one(path, str(out), execute=True) == (2, None)
    assert REFUSED in capsys.readouterr().err and not out.exists()


@pytest.mark.usefixtures("nothing_runs")
@pytest.mark.parametrize("kind", KINDS)
def test_the_kill_jobs_step_refuses_execute_whatever_its_artifacts(tmp_path, capsys, kind):
    out = tmp_path / "actions"
    args = kill_jobs.KillJobsArgs(artifacts=tuple(_inputs(tmp_path, kind)), out=str(out),
                                  execute=True)
    assert kill_jobs.run_from(args) == 2
    if kind != "empty":
        assert cli.invoke(["kill-jobs", *args.artifacts, "--out", str(out), "--execute"]) == 2
    assert REFUSED in capsys.readouterr().err and not out.exists()


@pytest.mark.usefixtures("nothing_runs")
@pytest.mark.parametrize("records", [
    [],
    [{"jobid": "1"}],
    [{"jobid": "1", "qualified": True, "partition": "gpu", "user": "alice"}],
], ids=["empty", "malformed", "valid"])
def test_the_decision_helpers_refuse_execute_whatever_their_records(tmp_path, capsys, records):
    out = tmp_path / "actions"
    assert kill_jobs.decide_records(records, None, str(out), execute=True) == (2, None)
    with pytest.raises(kill_jobs.Disabled, match=REFUSED):
        kill_jobs.decide(records, spare=[], execute=True)
    assert REFUSED in capsys.readouterr().err and not out.exists()


def _round(tmp_path, **over):
    fields = dict(layout=settings.Layout(base=str(tmp_path / "out")), partitions=("gpu",),
                  stages=frozenset((pipeline.SWEEP, pipeline.KILL)), kill=settings.EXECUTE,
                  email=settings.DRY, batch="B1", nolock=False, since="24h", load_timeout=60,
                  config_file="", window="", workers=None)
    fields.update(over)
    return pipeline.Round(**fields)


@pytest.mark.usefixtures("nothing_runs")
@pytest.mark.parametrize("over", [
    {},
    {"email": settings.EXECUTE,
     "stages": frozenset((pipeline.SWEEP, pipeline.KILL, pipeline.EMAIL))},
    {"stages": frozenset((pipeline.KILL,)), "runs": ("latest",)},
    {"no_write": True},
], ids=["sweep-and-kill", "with-email", "stored-run", "no-write"])
def test_a_round_with_an_execute_kill_refuses_before_it_does_anything(tmp_path, capsys, over):
    assert pipeline.run_round(_round(tmp_path, **over)) == 2
    assert REFUSED in capsys.readouterr().err and not (tmp_path / "out").exists()


@pytest.mark.usefixtures("nothing_runs")
@pytest.mark.parametrize("over", [{}, {"runs": ("latest",)}], ids=["artifact", "stored-run"])
def test_the_kill_step_of_a_round_refuses_an_execute_kill(tmp_path, capsys, over):
    round = _round(tmp_path, **over)
    assert pipeline._act_on_run(round, "gpu") == (2, None)
    pipeline.act(round, "gpu")
    assert round.status == 2 and capsys.readouterr().err.count(REFUSED) == 2
    assert not (tmp_path / "out").exists()


def test_the_decision_itself_refuses_to_execute_before_asking_slurm():
    class Untouchable:
        def jobs(self, jobids):
            raise AssertionError("Slurm was asked about %r" % (list(jobids),))

        def cancel(self, job):
            raise AssertionError("scancel was reached for %r" % (job,))

    records = [{"jobid": "1", "qualified": True, "partition": "gpu", "user": "alice"}]
    with pytest.raises(kill_jobs.Disabled, match=REFUSED):
        kill_jobs.decide(records, spare=[], execute=True, scheduler=Untouchable(),
                         recheck=lambda record, labels: None)


def test_no_environment_variable_turns_canceling_on(monkeypatch, capsys):
    for name in ("SGPU_SWEEP_CANCELS_JOBS", "SGPU_SWEEP_KILL", "SGPU_SWEEP_EXECUTE"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(operator_gate, "require", lambda step: None)
    assert kill_jobs.refusal("--kill execute") is not None
    assert cli.invoke(["run", "--kill", "execute"]) == 2
    assert REFUSED in capsys.readouterr().err


def test_a_dry_kill_still_decides_and_records(tmp_path):
    out = tmp_path / "actions"
    args = kill_jobs.KillJobsArgs(artifacts=(_artifact(tmp_path),), out=str(out))
    assert kill_jobs.run_from(args) == 0
    rows = [json.loads(line) for path in out.glob("kills_*.jsonl")
            for line in path.read_text().splitlines()]
    assert [(row["status"], row["outcome"]) for row in rows] == [("skipped", "skipped")]
    decided = kill_jobs.decide([{"jobid": "1", "qualified": True, "partition": "gpu",
                                 "user": "alice"}], spare=[])
    assert [(one.status, one.outcome) for one in decided] == [("planned", "selected")]


def _loaded_history(tmp_path, monkeypatch):
    """The store, holding one confirmed cancellation loaded from an earlier record file."""
    config = tmp_path / "config.toml"
    config.write_text('[sweep]\npartitions = ["gpu"]\ncpu_jobs = true\n[mail]\ndomain = "example.edu"\n')
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(config))
    settings._CONFIG_CACHE.clear()
    job = {"jobid": "7", "start_s": 1_790_000_000, "partition": "gpu", "user": "alice",
           "run_id": "R1"}
    canceled = decision.for_job(job, decision.KILL, "done", "canceled 7", records.utcnow(),
                                outcome="confirmed")
    history = tmp_path / "kills_gpu_history.jsonl"
    history.write_text(json.dumps(canceled.to_dict()) + "\n")
    assert cli.invoke(["load-actions", str(history)]) == 0
    return settings.layout().db


@pytest.mark.parametrize("notify", NOTIFY)
def test_an_email_round_still_selects_a_cancellation_already_in_the_store(
        tmp_path, monkeypatch, notify):
    db = _loaded_history(tmp_path, monkeypatch)

    def forbidden(*args, **kwargs):
        raise AssertionError("the round tried to execute %r" % (args,))

    for name in ("run", "Popen", "call", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, name, forbidden)
    assert kill_jobs.CANCELS_JOBS is False
    assert pipeline.main(["--email", "--notify", notify]) == 0
    store = sqlite3.connect(db)
    try:
        told = store.execute("SELECT jobid, source FROM job_actions"
                             " WHERE action = 'email'").fetchall()
    finally:
        store.close()
    assert told == [("7", "killed")]


def _flat(text):
    return " ".join(text.split())


def test_help_and_docs_say_a_killed_notice_is_about_a_cancellation_already_stored():
    run = typer.main.get_command(cli.app).commands["run"]
    root = pathlib.Path(__file__).resolve().parents[2]
    reference = _flat((root / "docs" / "configuration.md").read_text())
    admin = _flat((root / "docs" / "sweep" / "admin.md").read_text())
    passages = {
        "help": _flat(next(p for p in run.params if p.name == "notify").help),
        "configuration.md": reference.split("- `notify`: string", 1)[1].split("Flag:", 1)[0],
        "admin.md": admin.split("What a notice is about is", 1)[1].split("`${OUTCOME}`", 1)[0],
    }
    for where, text in passages.items():
        assert "cancels no job and records no new cancellation" in text, where
        assert "a `killed` notice is only about a confirmed cancellation already in the " \
               "store" in text, where
        assert "selects no" not in text and "selects none" not in text, where
        assert "none in this release" not in text, where
