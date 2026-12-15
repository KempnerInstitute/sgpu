import contextlib
import io
import sqlite3
from pathlib import Path
from typing import Any

import pytest
import typer

from sgpu.sweep import (
    cli,
    config_cmd,
    decision,
    email_user,
    load_store,
    pipeline,
    settings,
    user_group,
    vocabulary,
)


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(pipeline.NOTIFY_ENV, raising=False)


def _notify(value: Any, cpu_jobs: bool = False) -> tuple[str, ...]:
    return pipeline._notify(cli.RunArgs(), email_user.MailSettings(notify=value), cpu_jobs)


def _job(jobid: str = "100", **values: Any) -> dict[str, Any]:
    return dict({
        "jobid": jobid, "user": "alice", "partition": "gpu", "account": "lab",
        "run_id": "R1", "start_s": 1_790_000_000, "jobid_raw": "",
        "qualified": True, "gpu_qualified": True, "cpu_qualified": False,
        "summary": "idle", "name": "train",
    }, **values)


def _decision(job: dict[str, Any]) -> decision.Decision:
    return decision.for_job(job, decision.KILL, vocabulary.PLANNED, "", "B1")


def test_notify_string() -> None:
    assert _notify("wasteful") == ("wasteful",)


def test_notify_config_list() -> None:
    assert _notify(["cpu-wasteful", "gpu-wasteful", "wasteful"], True) == (
        "wasteful", "gpu-wasteful", "cpu-wasteful")


def test_notify_flag_precedes_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(pipeline.NOTIFY_ENV, "killed")
    assert pipeline._notify(
        cli.RunArgs(notify="gpu-wasteful,wasteful"), email_user.MailSettings()
    ) == ("wasteful", "gpu-wasteful")


def test_notify_environment_precedes_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(pipeline.NOTIFY_ENV, " GPU-WASTEFUL, , wasteful ")
    assert _notify("killed") == ("wasteful", "gpu-wasteful")


def test_notify_duplicate() -> None:
    assert _notify(["wasteful", "wasteful"]) == ("wasteful",)
    assert _notify("decided,decided") == ("decided",)


def test_notify_decided_stands_alone() -> None:
    with pytest.raises(settings.ConfigError, match="'decided' stands alone"):
        _notify(["decided", "wasteful"])


def test_notify_killed_stands_alone() -> None:
    with pytest.raises(settings.ConfigError, match="'killed' stands alone"):
        _notify(["killed", "wasteful"])


def test_notify_unknown() -> None:
    with pytest.raises(settings.ConfigError, match="'nope' is not a notice source"):
        _notify("nope")


@pytest.mark.parametrize("value", [3, False, ["wasteful", 3]])
def test_notify_requires_text(value: Any) -> None:
    with pytest.raises(settings.ConfigError) as error:
        _notify(value)
    word = 3 if isinstance(value, list) else value
    assert str(error.value) == "notify must be a string, not %r" % word


@pytest.mark.parametrize("origin", ["config", "environment", "flag"])
def test_notify_cpu_requires_cpu_jobs(origin: str, monkeypatch: pytest.MonkeyPatch) -> None:
    args = cli.RunArgs(notify="cpu-wasteful" if origin == "flag" else None)
    mail = email_user.MailSettings()
    if origin == "config":
        mail.notify = "cpu-wasteful"
    elif origin == "environment":
        monkeypatch.setenv(pipeline.NOTIFY_ENV, "cpu-wasteful")
    with pytest.raises(settings.ConfigError) as error:
        pipeline._notify(args, mail)
    assert str(error.value) == "[mail] notify: 'cpu-wasteful' needs [sweep] cpu_jobs = true"


def test_notify_cpu_enabled() -> None:
    assert _notify("cpu-wasteful", True) == ("cpu-wasteful",)


def _parse_notify(value: str) -> dict[str, Any]:
    command = typer.main.get_command(cli.app).commands["run"]
    with command.make_context("run", ["--notify", value]) as context:
        return dict(context.params)


def test_cli_accepts_notice_list() -> None:
    assert _parse_notify("wasteful,gpu-wasteful")["notify"] == "wasteful,gpu-wasteful"


def test_cli_refuses_unknown_notice() -> None:
    with pytest.raises(typer.BadParameter) as error:
        _parse_notify("wasteful,nope")
    assert str(error.value) == (
        "'nope' is not a notice source. Choose from: " + ", ".join(vocabulary.NOTIFY))


def test_decision_classes() -> None:
    assert _decision(_job(cpu_qualified=True)).classes == [
        "wasteful", "gpu-wasteful", "cpu-wasteful"]
    assert _decision(_job(qualified=False, gpu_qualified=False, cpu_qualified=True)).classes == [
        "cpu-wasteful"]


def test_decision_classes_round_trip() -> None:
    record = _decision(_job())
    assert decision.Decision.from_dict(record.to_dict()) == record
    assert decision.Decision.from_dict(record.to_dict()).classes == ["wasteful", "gpu-wasteful"]


def test_decision_older_record() -> None:
    data = _decision(_job()).to_dict()
    del data["classes"]
    assert decision.Decision.from_dict(data).classes == []


def test_group_carries_classes() -> None:
    grouped = user_group.group([_decision(_job())], "B1")
    assert grouped["users"][0]["partitions"][0]["jobs"][0]["classes"] == [
        "wasteful", "gpu-wasteful"]


def test_kill_with_no_second_source_is_not_notifiable() -> None:
    record = decision.for_job(_job(), decision.KILL, vocabulary.PLANNED, vocabulary.NO_SECOND_SOURCE, "B1")
    assert not record.notifiable
    assert user_group.group([record], "B1")["users"] == []


def test_kill_with_other_detail_is_notifiable() -> None:
    assert _decision(_job()).notifiable
    assert decision.for_job(_job(), decision.KILL, vocabulary.DONE, "canceled", "B1").notifiable


@pytest.mark.parametrize(("sources", "classes", "expected"), [
    (("gpu-wasteful",), ["wasteful"], "gpu-wasteful"),
    (("wasteful", "gpu-wasteful"), ["wasteful", "gpu-wasteful"], "wasteful"),
    (("wasteful", "gpu-wasteful"), ["gpu-wasteful"], "gpu-wasteful"),
    (("wasteful", "gpu-wasteful"), ["cpu-wasteful"], ""),
    (("cpu-wasteful",), ["wasteful", "gpu-wasteful"], ""),
    (("cpu-wasteful",), ["cpu-wasteful"], "cpu-wasteful"),
    (("wasteful",), ["cpu-wasteful"], ""),
    (("decided",), ["cpu-wasteful"], "decided"),
    (("cpu-wasteful",), [], "cpu-wasteful"),
    (("wasteful",), ["gpu-wasteful"], "wasteful"),
])
def test_notice_class(sources: tuple[str, ...], classes: list[str], expected: str) -> None:
    assert email_user.notice_class({"classes": classes}, sources) == expected


def _round(tmp_path: Path) -> pipeline.Round:
    return pipeline.Round(
        layout=settings.Layout(str(tmp_path)), partitions=("gpu",), stages=frozenset(),
        kill=settings.DRY, email=settings.DRY, batch="B1", nolock=True, since="",
        load_timeout=0, config_file="", window="180m", workers=None,
        notify=("wasteful", "gpu-wasteful"))


def _store(round: pipeline.Round) -> None:
    Path(round.layout.db).parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(load_store.connect(round.layout.db)) as db, db:
        for job in (_job(), _job("101", qualified=False), _job("102")):
            row = dict(job, label="wasteful", verdict="wasteful", observed_at="R1")
            columns = list(row)
            db.execute("INSERT INTO job_observations (%s) VALUES (%s)"
                       % (", ".join(columns), ", ".join("?" for _ in columns)),
                       list(row.values()))
        _sent(db, "102", "gpu-wasteful")


def _sent(db: sqlite3.Connection, jobid: str, source: str) -> None:
    db.execute(
        "INSERT INTO job_actions "
        "(jobid, user, start_s, action, status, decided_at, source) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (jobid, "alice", 1_790_000_000, decision.EMAIL, vocabulary.DONE, "B1", source))


def test_pending_classes_deduplicates_and_remembers(tmp_path: Path) -> None:
    round = _round(tmp_path)
    _store(round)
    found = pipeline.pending_kills(round)
    assert [(one.jobid, one.classes) for one in found] == [
        ("100", ["wasteful", "gpu-wasteful"]), ("101", ["gpu-wasteful"])]
    assert [row["jobid"] for row in round.notice_evidence] == ["100", "101"]
    assert round.status == 0
    with contextlib.closing(sqlite3.connect(round.layout.db)) as db, db:
        _sent(db, "100", "wasteful")
        _sent(db, "101", "gpu-wasteful")
    assert pipeline.pending_kills(round) == []
    assert round.notice_evidence == []
    assert round.status == 0


@pytest.fixture
def messages(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    monkeypatch.setattr(email_user, "utcnow", lambda: "B1")
    monkeypatch.setattr(email_user, "redirect_to", lambda: "")
    monkeypatch.setattr(email_user, "copy_to", lambda: "")
    monkeypatch.setattr(email_user, "load_template", lambda: None)
    monkeypatch.setattr(email_user, "mail_settings", email_user.MailSettings)

    def send(message: Any, execute: bool = False) -> tuple[str, str]:
        found.append((str(message["Subject"]), email_user.plain_body(message)))
        return vocabulary.PLANNED, "dry"

    monkeypatch.setattr(email_user, "send", send)
    return found


def test_notify_partitions_messages(messages: list[tuple[str, str]]) -> None:
    grouped = user_group.group([
        _decision(_job()), _decision(_job("101", qualified=False))], "B1")
    records = email_user.notify(
        grouped, {"alice": "alice@example.edu"}, "", file_them=False,
        source=("wasteful", "gpu-wasteful"), gate=settings.Gate(stage="mail"))
    assert [(one.jobid, one.source) for one in records] == [
        ("100", "wasteful"), ("101", "gpu-wasteful")]
    assert len(messages) == 2
    assert [("100" in body, "101" in body) for _, body in messages] == [
        (True, False), (False, True)]


def test_notify_gives_a_gpu_job_no_cpu_notice(messages: list[tuple[str, str]]) -> None:
    grouped = user_group.group([_decision(_job())], "B1")
    records = email_user.notify(
        grouped, {"alice": "alice@example.edu"}, "", file_them=False,
        source=("cpu-wasteful",), gate=settings.Gate(stage="mail"))
    assert records == []
    assert messages == []


def _mailed(jobid: str, source: str, status: str = vocabulary.PLANNED) -> decision.Decision:
    return decision.for_job(_job(jobid), decision.EMAIL, status, "", "B1", source=source)


def test_messages_counts_each_user_and_source() -> None:
    assert email_user.composed_messages([_mailed("100", "wasteful"), _mailed("101", "cpu-wasteful")]) == 2
    assert email_user.composed_messages([_mailed("100", "wasteful"), _mailed("101", "wasteful")]) == 1
    assert email_user.composed_messages([
        _mailed("100", "wasteful"), _mailed("101", "cpu-wasteful", vocabulary.SKIPPED)]) == 1


def test_composed_messages_counts_a_killed_and_a_decided_record_of_one_user() -> None:
    assert email_user.composed_messages([_mailed("100", "killed"), _mailed("101", "decided")]) == 2


def test_notify_single_string_matches_tuple(messages: list[tuple[str, str]]) -> None:
    grouped = user_group.group([_decision(_job())], "B1")
    string_records = email_user.notify(
        grouped, {"alice": "alice@example.edu"}, "", source="wasteful",
        file_them=False, gate=settings.Gate(stage="mail"))
    tuple_records = email_user.notify(
        grouped, {"alice": "alice@example.edu"}, "", source=("wasteful",),
        file_them=False, gate=settings.Gate(stage="mail"))
    assert string_records == tuple_records
    assert len(messages) == 2
    assert messages[0] == messages[1]


def test_config_show_prints_a_notify_list() -> None:
    out = io.StringIO()
    table = {"sweep": {"cpu_jobs": True}, "mail": {"notify": ["wasteful", "cpu-wasteful"]}}
    assert config_cmd.show(table=table, out=out) == 0
    lines = out.getvalue().splitlines()
    assert "  * notify              wasteful, cpu-wasteful" in lines
    assert "  cpu-wasteful  cpu   yes      no" in lines
