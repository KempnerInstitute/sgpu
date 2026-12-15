import json
import pathlib

from sgpu.sweep import email_user, kill_jobs, load_actions, settings, user_group
from sgpu.sweep import load_store as load_sqlite

from .conftest import judged_health, round_record

SAID = email_user.HELD + "the store could not say whether the run was judged"


def _observation(run_id="R1", partition="gpu"):
    return {
        "run_id": run_id, "partition": partition, "jobid": "100",
        "name": "train", "user": "alice", "account": "lab",
        "label": "wasteful", "verdict": "wasteful", "withheld": "",
        "qualified": True, "gpu_qualified": False,
        "summary": "never ran: GPU%% peak 0.0",
        "observed_at": run_id, "window": "180m",
        "start_s": 1_790_000_000, "gpus_alloc": 1, "nodes": 1,
    }


def _store(path, health=None, decided=None):
    db = load_sqlite.connect(str(path))
    folder = pathlib.Path(path).parent
    for name, record, load in (("idle_gpu.health.json", health, load_actions.load_health),
                               ("idle.round.json", decided, load_actions.load_round)):
        if record is not None:
            written = folder / name
            written.write_text(json.dumps(record))
            load(db, str(written))
    db.close()
    return str(path)


def _send(tmp_path, capsys, db=""):
    grouped = user_group.group(kill_jobs.decide([_observation()], spare=[]), batch="B1")
    grouping = user_group.write_group(grouped, str(tmp_path))
    recipients = tmp_path / "recipients.toml"
    recipients.write_text('alice = "a@example.edu"\n')
    args = email_user.EmailUsersArgs(grouping=grouping, out=str(tmp_path / "actions"),
                                     notices=str(tmp_path / "notices"),
                                     recipients=str(recipients), db=db)
    assert email_user.run_from(args) == 0
    capsys.readouterr()
    rows = [json.loads(line) for path in (tmp_path / "actions").glob("email_*.jsonl")
            for line in path.read_text().splitlines()]
    return [(row["status"], row["detail"]) for row in rows], list(
        (tmp_path / "notices").glob("*.eml"))


def test_a_refused_round_holds_the_notices_of_the_standalone_step(tmp_path, capsys):
    db = _store(tmp_path / "idle.sqlite3", judged_health(),
                round_record(healthy=False, reasons=["slurm down"]))
    rows, notices = _send(tmp_path, capsys, db)
    assert rows == [("skipped", email_user.HELD + "round gate refused run R1: slurm down")]
    assert notices == []


def test_a_refused_partition_holds_the_notices_of_the_standalone_step(tmp_path, capsys):
    db = _store(tmp_path / "idle.sqlite3", judged_health(healthy=False, reasons=["gaps"]),
                round_record())
    rows, notices = _send(tmp_path, capsys, db)
    assert rows == [("skipped", email_user.HELD + "health gate refused run R1 of gpu: gaps")]
    assert notices == []


def test_a_healthy_judged_round_sends_the_notices_of_the_standalone_step(tmp_path, capsys):
    db = _store(tmp_path / "idle.sqlite3", judged_health(), round_record())
    rows, notices = _send(tmp_path, capsys, db)
    assert [status for status, _ in rows] == ["planned"]
    assert len(notices) == 1


def test_a_missing_store_holds_every_notice(tmp_path, capsys):
    rows, notices = _send(tmp_path, capsys, str(tmp_path / "none.sqlite3"))
    assert rows == [("skipped", SAID)]
    assert notices == []


def test_an_unreadable_store_holds_every_notice(tmp_path, capsys):
    broken = tmp_path / "idle.sqlite3"
    broken.write_text("this is not a database" * 100)
    rows, notices = _send(tmp_path, capsys, str(broken))
    assert rows == [("skipped", SAID)]
    assert notices == []


def test_the_step_reads_the_configured_store_without_db(tmp_path, capsys):
    _store(settings.layout().db, judged_health(), round_record())
    rows, notices = _send(tmp_path, capsys)
    assert [status for status, _ in rows] == ["planned"]
    assert len(notices) == 1


def test_the_command_takes_the_store_option():
    from typer.testing import CliRunner

    from sgpu.sweep import cli
    assert "--db" in CliRunner().invoke(cli.app, ["email-users", "--help"]).output
