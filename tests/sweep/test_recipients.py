import errno
import os
import pathlib
import re
import stat

import pytest

from sgpu.sweep import email_user, recipients_cmd, settings
from tests.destinations import locked_directory

EXAMPLE_PROFILE = pathlib.Path(__file__).resolve().parents[2] / "examples" / "generic"


def _roster(tmp_path, text, name="roster.csv"):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


ROSTER = ("alice,alice@x.edu,GRAD\n"
          "bob,bob@y.edu,STAFF\n"
          "carol,carol@z.edu\n")


def test_a_roster_becomes_a_mapping(tmp_path):
    table, complaints = recipients_cmd.read_roster(_roster(tmp_path, ROSTER))
    assert table == {"alice": "alice@x.edu", "bob": "bob@y.edu", "carol": "carol@z.edu"}
    assert complaints == []


def test_blank_lines_and_whitespace_are_not_complaints(tmp_path):
    table, complaints = recipients_cmd.read_roster(
        _roster(tmp_path, "\n  alice , alice@x.edu , GRAD \n\n,,\n"))
    assert table == {"alice": "alice@x.edu"}
    assert complaints == []


def test_a_header_row_is_skipped_if_somebody_adds_one(tmp_path):
    table, _ = recipients_cmd.read_roster(
        _roster(tmp_path, "username,email,role\nalice,alice@x.edu,GRAD\n"))
    assert table == {"alice": "alice@x.edu"}


def test_a_header_like_row_further_down_is_not_skipped(tmp_path):
    table, _ = recipients_cmd.read_roster(
        _roster(tmp_path, "alice,alice@x.edu\nemail,email@x.edu\n"))
    assert set(table) == {"alice", "email"}


def test_an_unusable_row_is_named_rather_than_dropped(tmp_path):
    table, complaints = recipients_cmd.read_roster(_roster(
        tmp_path, "alice,alice@x.edu\ncarol,not-an-address\n,dave@z.edu\neve\n"))
    assert table == {"alice": "alice@x.edu"}
    assert len(complaints) == 3
    assert any("carol" in c and "not-an-address" in c for c in complaints)
    assert any("no username" in c for c in complaints)
    assert any("fewer than 2 columns" in c for c in complaints)


def test_a_username_twice_with_two_addresses_is_a_question_not_an_overwrite(tmp_path):
    table, complaints = recipients_cmd.read_roster(
        _roster(tmp_path, "alice,first@x.edu\nalice,second@x.edu\n"))
    assert table == {"alice": "first@x.edu"}
    assert any("appears twice" in c and "keeping the first" in c for c in complaints)


def test_a_username_twice_with_the_same_address_is_not_news(tmp_path):
    table, complaints = recipients_cmd.read_roster(
        _roster(tmp_path, "alice,alice@x.edu\nalice,alice@x.edu\n"))
    assert table == {"alice": "alice@x.edu"} and complaints == []


@pytest.mark.parametrize("address", ["a@b.edu", "first.last@sub.b.ac.uk", "a+tag@b.com"])
def test_plausible_accepts_an_ordinary_address(address):
    assert recipients_cmd.plausible(address)


@pytest.mark.parametrize("address", ["", "nodomain", "a@b", "two@@b.edu", "a b@c.edu",
                                     "@b.edu", "a@.edu", "a@b.edu extra"])
def test_plausible_rejects_what_is_a_mistake_in_the_file(address):
    assert not recipients_cmd.plausible(address)


def test_a_name_only_in_the_roster_is_added():
    merged, added, conflicts = recipients_cmd.merge(
        {"alice": "alice@x.edu"}, {"alice": "alice@x.edu", "bob": "bob@y.edu"})
    assert merged == {"alice": "alice@x.edu", "bob": "bob@y.edu"}
    assert added == ["bob"] and conflicts == []


def test_a_hand_correction_survives_a_rebuild():
    merged, added, conflicts = recipients_cmd.merge(
        {"alice": "corrected@x.edu"}, {"alice": "wrong@x.edu"})
    assert merged == {"alice": "corrected@x.edu"}
    assert added == []
    assert len(conflicts) == 1 and "keeping corrected@x.edu" in conflicts[0]


def test_force_is_how_you_say_the_roster_is_right_after_all():
    merged, _, conflicts = recipients_cmd.merge(
        {"alice": "old@x.edu"}, {"alice": "new@x.edu"}, force=True)
    assert merged == {"alice": "new@x.edu"}
    assert len(conflicts) == 1 and "taking new@x.edu" in conflicts[0]


def test_force_replaces_a_differing_address_and_keeps_users_the_roster_omits(tmp_path):
    target = tmp_path / "recipients.toml"
    recipients_cmd.write(str(target), {"alice": "old@x.edu", "bob": "bob@y.edu"})
    assert recipients_cmd.main(["build", _roster(tmp_path, "alice,new@x.edu\n"),
                                "--out", str(target), "--force"]) == 0
    assert email_user.load_recipients(str(target)) == {
        "alice": "new@x.edu", "bob": "bob@y.edu"}


def test_force_help_says_what_it_replaces_and_what_it_keeps(capsys):
    assert recipients_cmd.main(["build", "--help"]) == 0
    said = " ".join(capsys.readouterr().out.split())
    assert "overwrite rather than merge" not in said
    assert "take the roster's address where it differs from the file's" in said
    assert "users the roster does not name stay either way" in said


def test_an_agreeing_entry_is_silent():
    _, added, conflicts = recipients_cmd.merge({"alice": "a@x.edu"}, {"alice": "a@x.edu"})
    assert added == [] and conflicts == []


def test_what_is_written_reads_back_as_what_went_in(tmp_path):
    target = str(tmp_path / "recipients.toml")
    table = {"alice": "alice@x.edu", "odd.user-2": "a+tag@sub.b.ac.uk"}
    recipients_cmd.write(target, table)
    assert email_user.load_recipients(target) == table


def test_a_username_that_is_not_a_bare_key_is_quoted_rather_than_refused(tmp_path):
    target = str(tmp_path / "recipients.toml")
    recipients_cmd.write(target, {"odd user.name": "a@b.edu"})
    assert email_user.load_recipients(target) == {"odd user.name": "a@b.edu"}


def test_the_file_is_not_world_readable(tmp_path):
    target = str(tmp_path / "recipients.toml")
    recipients_cmd.write(target, {"alice": "a@b.edu"})
    mode = stat.S_IMODE(os.stat(target).st_mode)
    assert not mode & stat.S_IROTH
    assert mode == recipients_cmd.FILE_MODE


def _comment_lines(text):
    return [line for line in text.splitlines() if line.lstrip().startswith("#")]


def test_the_file_carries_no_comment_and_stderr_says_where_it_came_from(tmp_path, capsys):
    target = tmp_path / "recipients.toml"
    target.write_text("# written by an earlier release\nzed = \"zed@x.edu\"\n")
    assert email_user.load_recipients(str(target)) == {"zed": "zed@x.edu"}
    roster = _roster(tmp_path, ROSTER)
    assert recipients_cmd.main(["build", roster, "--out", str(target)]) == 0
    assert _comment_lines(target.read_text()) == []
    assert email_user.load_recipients(str(target))["zed"] == "zed@x.edu"
    err = capsys.readouterr().err
    assert "from %s at " % roster in err and "keeps an entry already there" in err


def test_a_write_that_does_not_round_trip_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(recipients_cmd, "as_toml", lambda table: 'alice = "a@b.edu"\n')
    with pytest.raises(settings.ConfigError) as raised:
        recipients_cmd.write(str(tmp_path / "r.toml"),
                             {"alice": "a@b.edu", "bob": "b@b.edu"})
    assert "did not read back" in str(raised.value) and "bob" in str(raised.value)


def test_build_renders_a_roster_and_says_where(tmp_path, capsys):
    target = tmp_path / "recipients.toml"
    assert recipients_cmd.main(["build", _roster(tmp_path, ROSTER),
                                "--out", str(target)]) == 0
    assert email_user.load_recipients(str(target)) == {
        "alice": "alice@x.edu", "bob": "bob@y.edu", "carol": "carol@z.edu"}
    assert str(target) in capsys.readouterr().out


def test_build_exits_nonzero_when_a_row_was_unusable(tmp_path):
    target = tmp_path / "recipients.toml"
    assert recipients_cmd.main(["build", _roster(tmp_path, "alice,alice@x.edu\nbad,nope\n"),
                                "--out", str(target)]) == 1
    assert email_user.load_recipients(str(target)) == {"alice": "alice@x.edu"}


@pytest.mark.parametrize("case", ["a directory", "a locked directory"])
def test_build_refuses_a_file_it_cannot_write_before_it_reads_the_roster(tmp_path, capsys,
                                                                          case):
    if case == "a directory":
        target, why = tmp_path / "recipients", "it is a directory"
        target.mkdir()
    else:
        locked = locked_directory(tmp_path)
        target = locked / "recipients.toml"
        why = "the directory %s is not writable by you" % locked
    assert recipients_cmd.main(["build", _roster(tmp_path, ROSTER),
                                "--out", str(target)]) == 2
    err = capsys.readouterr().err
    assert ("recipients: cannot write %s: %s. Nothing was written." % (target, why)) in err
    assert "usable" not in err


def test_build_makes_the_missing_directories_of_its_file(tmp_path):
    target = tmp_path / "absent" / "deeper" / "recipients.toml"
    assert recipients_cmd.main(["build", _roster(tmp_path, ROSTER),
                                "--out", str(target)]) == 0
    assert email_user.load_recipients(str(target))["alice"] == "alice@x.edu"


def test_build_reports_a_write_that_fails_as_an_error(tmp_path, monkeypatch, capsys):
    def failing(path, text, mode=None):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(recipients_cmd, "write_atomic", failing)
    target = tmp_path / "recipients.toml"
    assert recipients_cmd.main(["build", _roster(tmp_path, ROSTER), "--out", str(target)]) == 1
    assert ("recipients: cannot write %s: Input/output error" % target
            in capsys.readouterr().err)


def test_no_write_changes_nothing(tmp_path, capsys):
    target = tmp_path / "recipients.toml"
    assert recipients_cmd.main(["build", _roster(tmp_path, ROSTER), "--out", str(target),
                                "--no-write"]) == 0
    assert not target.exists()
    assert "would write 3 address(es)" in capsys.readouterr().err


def test_an_empty_roster_does_not_replace_a_list_with_nothing(tmp_path):
    target = tmp_path / "recipients.toml"
    assert recipients_cmd.main(["build", _roster(tmp_path, "bad,nope\n"),
                                "--out", str(target)]) == 1
    assert not target.exists()


def test_build_refuses_when_there_is_nowhere_to_write(tmp_path, capsys):
    assert recipients_cmd.main(["build", _roster(tmp_path, ROSTER)]) == 2
    assert "recipients_file" in capsys.readouterr().err


def test_build_defaults_to_the_configured_recipients_file(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text('[mail]\nrecipients_file = "who.toml"\n')
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(config))
    settings._CONFIG_CACHE.clear()
    assert recipients_cmd.main(["build", _roster(tmp_path, ROSTER)]) == 0
    assert email_user.load_recipients() == {
        "alice": "alice@x.edu", "bob": "bob@y.edu", "carol": "carol@z.edu"}


def test_a_missing_roster_is_refused_rather_than_treated_as_empty(tmp_path, capsys):
    assert recipients_cmd.main(["build", str(tmp_path / "nope.csv"),
                                "--out", str(tmp_path / "r.toml")]) == 2
    assert "no roster at" in capsys.readouterr().err


def test_an_unknown_subcommand_is_refused_and_points_at_the_help(capsys):
    assert recipients_cmd.main(["frobnicate"]) == 2
    said = capsys.readouterr().err
    assert "No such command" in said and "frobnicate" in said
    assert "--help" in said


def test_no_subcommand_is_a_usage_line_rather_than_a_guess(capsys):
    assert recipients_cmd.main([]) == 2
    said = capsys.readouterr().err
    assert "Usage:" in said
    assert "build" in said and "check" in said


def _decided(store, user, status, detail, when="2026-08-20T00:00:00Z"):
    store.execute(
        "INSERT INTO job_actions (jobid, action, status, detail, user, decided_at) "
        "VALUES (?, 'email', ?, ?, ?, ?)",
        ("j-%s-%s" % (user, status), status, detail, user, when))


def _observed(store, user, qualified=1, when="2026-08-20T00:00:00Z"):
    store.execute(
        "INSERT INTO job_observations (run_id, partition, jobid, user, label, qualified, "
        "observed_at) VALUES ('R1', 'gpu', ?, ?, 'wasteful', ?, ?)",
        ("o-%s" % user, user, qualified, when))


def _configured(tmp_path, monkeypatch, store_path, recipients=""):
    path = tmp_path / "config.toml"
    path.write_text('[mail]\nrecipients_file = "%s"\n[paths]\ndb = "%s"\n'
                    '[store]\nnolock = false\n' % (recipients or "who.toml", store_path))
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(path))
    settings._CONFIG_CACHE.clear()


def test_check_lists_who_was_passed_over_for_want_of_an_address(tmp_path, monkeypatch,
                                                                capsys, empty_store):
    _decided(empty_store, "alice", "skipped", "no address for alice")
    _observed(empty_store, "alice")
    empty_store.commit()
    _configured(tmp_path, monkeypatch, str(tmp_path / "idle.sqlite3"))
    assert recipients_cmd.main(["check", "--since", "2026-01-01"]) == 0
    printed = capsys.readouterr().out
    assert "passed over for want of an address" in printed
    assert "alice" in printed


def test_check_counts_a_job_passed_over_by_two_notices_once(tmp_path, monkeypatch, capsys,
                                                            empty_store):
    for source in ("decided", "killed"):
        empty_store.execute(
            "INSERT INTO job_actions (jobid, action, status, detail, user, decided_at, source)"
            " VALUES ('7', 'email', 'skipped', 'no address for alice', 'alice',"
            " '2026-08-20T00:00:00Z', ?)", (source,))
    empty_store.commit()
    _configured(tmp_path, monkeypatch, str(tmp_path / "idle.sqlite3"))
    assert recipients_cmd.main(["check", "--since", "2026-01-01"]) == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines()
            if line.split()[:1] == ["alice"]]
    assert rows and rows[0][1] == "1"


def test_check_ignores_a_skip_that_was_not_about_an_address(tmp_path, monkeypatch,
                                                           capsys, empty_store):
    _decided(empty_store, "alice", "skipped", "some other reason entirely")
    empty_store.commit()
    _configured(tmp_path, monkeypatch, str(tmp_path / "idle.sqlite3"))
    assert recipients_cmd.main(["check", "--since", "2026-01-01"]) == 0
    assert "passed over" not in capsys.readouterr().out


def test_check_lists_who_is_next_even_before_a_notice_is_composed(tmp_path, monkeypatch,
                                                                  capsys, empty_store):
    _observed(empty_store, "bob")
    empty_store.commit()
    _configured(tmp_path, monkeypatch, str(tmp_path / "idle.sqlite3"))
    assert recipients_cmd.main(["check", "--since", "2026-01-01"]) == 0
    printed = capsys.readouterr().out
    assert "confirmed wasteful and not in the list" in printed and "bob" in printed


def test_check_says_nothing_is_missing_when_the_list_names_everybody(tmp_path, monkeypatch,
                                                                     capsys, empty_store):
    _observed(empty_store, "bob")
    empty_store.commit()
    who = tmp_path / "who.toml"
    who.write_text('bob = "bob@x.edu"\n')
    _configured(tmp_path, monkeypatch, str(tmp_path / "idle.sqlite3"))
    assert recipients_cmd.main(["check", "--since", "2026-01-01"]) == 0
    assert "is named in the address list" in capsys.readouterr().out


def test_check_warns_that_a_domain_fallback_guesses_instead_of_skipping(tmp_path, monkeypatch,
                                                                        capsys, empty_store):
    _observed(empty_store, "bob")
    empty_store.commit()
    _configured(tmp_path, monkeypatch, str(tmp_path / "idle.sqlite3"))
    monkeypatch.setenv("SGPU_SWEEP_MAIL_DOMAIN", "guess.edu")
    assert recipients_cmd.main(["check", "--since", "2026-01-01"]) == 0
    assert "guessed at rather than skipped" in capsys.readouterr().err


def test_an_unqualified_observation_is_not_somebody_who_is_next(tmp_path, monkeypatch,
                                                                capsys, empty_store):
    _observed(empty_store, "carol", qualified=0)
    empty_store.commit()
    _configured(tmp_path, monkeypatch, str(tmp_path / "idle.sqlite3"))
    assert recipients_cmd.main(["check", "--since", "2026-01-01"]) == 0
    assert "carol" not in capsys.readouterr().out


def test_check_help_gives_the_since_default_its_units_and_examples(capsys):
    assert recipients_cmd.main(["check", "--help"]) == 0
    said = " ".join(capsys.readouterr().out.split())
    assert "[default: 30d]" in said
    assert "a whole number with s, m, h or d (e.g. 7d, 12h)" in said
    assert "UTC instant (e.g. 2026-11-01 or 2026-11-01T09:00:00Z)" in said


@pytest.mark.parametrize("age", ["7d", "12h", "90m", "45s"])
def test_every_age_the_check_help_names_becomes_an_instant(age):
    from sgpu.sweep import query
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", query.since_instant(age))


def test_check_refuses_an_age_it_cannot_read(tmp_path, monkeypatch, capsys, empty_store):
    _configured(tmp_path, monkeypatch, str(tmp_path / "idle.sqlite3"))
    assert recipients_cmd.main(["check", "--since", "1h30m"]) == 2
    err = capsys.readouterr().err
    assert "--since takes an age" in err and "'1h30m'" in err


@pytest.mark.parametrize("argv,asked", [([], "30d"), (["--since", "12h"], "12h")])
def test_check_looks_back_as_far_as_its_help_says(argv, asked, tmp_path, monkeypatch,
                                                  empty_store):
    from sgpu.sweep import query
    seen = []
    real = query.since_instant
    monkeypatch.setattr(query, "since_instant", lambda text: seen.append(text) or real(text))
    _configured(tmp_path, monkeypatch, str(tmp_path / "idle.sqlite3"))
    assert recipients_cmd.main(["check"] + argv) == 0
    assert seen == [asked]


def _entry(status="planned", jobs=2, user="alice"):
    return {"user": user, "jobs": jobs, "partitions": [
        {"partition": "gpu", "jobs": [
            {"jobid": "1", "name": "vscode", "status": status, "summary": "never ran",
             "metrics": {"GPU%": 0.21, "CPU%": 0.47, "POWER_W": 81.4}},
            {"jobid": "2", "name": "train", "status": status, "summary": "idle 178m of 180m",
             "metrics": {"GPU%": 0.0, "CPU%": 1.2, "POWER_W": 74.9}}][:jobs]}]}


def _template(tmp_path, monkeypatch, text, name="notice.txt"):
    (tmp_path / name).write_text(text)
    config = tmp_path / "config.toml"
    config.write_text('[mail]\ntemplate = "%s"\n' % name)
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(config))
    settings._CONFIG_CACHE.clear()
    return str(tmp_path / name)


MINIMAL = "Subject: ${COUNT} idle ${JOB_WORD}\n\nHi ${USER},\n\n${OUTCOME}\n\n${JOBS}\n"


def test_no_template_configured_keeps_jobsweeps_own_wording(tmp_path, monkeypatch):
    assert email_user.load_template() is None
    message = email_user.compose(_entry(), "a@x.edu", "B1")
    assert "[sgpu sweep]" in message["Subject"]
    assert "measured as idle" in email_user.plain_body(message)


def test_a_template_replaces_the_body_and_the_subject(tmp_path, monkeypatch):
    _template(tmp_path, monkeypatch, MINIMAL)
    message = email_user.compose(_entry(), "a@x.edu", "B1")
    assert message["Subject"] == "2 idle jobs"
    body = email_user.plain_body(message)
    assert body.startswith("Hi alice,")
    assert "[sgpu sweep]" not in body


def test_the_subject_header_is_optional(tmp_path, monkeypatch):
    _template(tmp_path, monkeypatch, "Hi ${USER}. ${OUTCOME}\n")
    message = email_user.compose(_entry(), "a@x.edu", "B1")
    assert message["Subject"].startswith("[sgpu sweep]")
    assert email_user.plain_body(message).startswith("Hi alice.")


def test_a_template_that_cannot_say_what_happened_is_refused(tmp_path, monkeypatch):
    _template(tmp_path, monkeypatch, "Hi ${USER}, you had ${COUNT} idle jobs.\n")
    with pytest.raises(settings.ConfigError) as raised:
        email_user.load_template()
    assert "OUTCOME" in str(raised.value)


def test_a_named_template_that_is_missing_is_an_error(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text('[mail]\ntemplate = "gone.txt"\n')
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(config))
    settings._CONFIG_CACHE.clear()
    with pytest.raises(settings.ConfigError) as raised:
        email_user.load_template()
    assert "no notice template at" in str(raised.value)


def test_the_template_is_relative_to_the_config_that_names_it(tmp_path, monkeypatch):
    path = _template(tmp_path, monkeypatch, MINIMAL)
    assert email_user.template_path() == path


def test_the_environment_overrides_the_configured_template(tmp_path, monkeypatch):
    _template(tmp_path, monkeypatch, MINIMAL)
    other = tmp_path / "other.txt"
    other.write_text("elsewhere ${OUTCOME}\n")
    monkeypatch.setenv(email_user.TEMPLATE_ENV, str(other))
    assert email_user.load_template()[1].startswith("elsewhere")


def test_the_outcome_flips_between_a_rehearsal_and_a_cancellation(tmp_path, monkeypatch):
    _template(tmp_path, monkeypatch, MINIMAL)
    planned = email_user.plain_body(email_user.compose(_entry("planned"), "a@x.edu", "B1"))
    done = email_user.plain_body(email_user.compose(_entry("done"), "a@x.edu", "B1"))
    assert "Nothing has been canceled" in planned
    assert "Nothing has been canceled" not in done
    assert "no longer running" in done


def test_the_outcome_paragraph_is_wrapped(tmp_path, monkeypatch):
    _template(tmp_path, monkeypatch, MINIMAL)
    body = email_user.plain_body(email_user.compose(_entry(), "a@x.edu", "B1"))
    assert max(len(line) for line in body.splitlines()) <= 79


def test_a_mistyped_placeholder_is_left_standing_rather_than_raising(tmp_path, monkeypatch):
    _template(tmp_path, monkeypatch, "Hi ${USR}. ${OUTCOME}\n")
    assert "${USR}" in email_user.plain_body(email_user.compose(_entry(), "a@x.edu", "B1"))


def test_a_doubled_dollar_escapes_to_one(tmp_path, monkeypatch):
    _template(tmp_path, monkeypatch, "${OUTCOME}\n\n    $$ sgpu scope.sh -j <jobid>\n")
    body = email_user.plain_body(email_user.compose(_entry(), "a@x.edu", "B1"))
    assert "    $ sgpu scope.sh -j <jobid>" in body


def test_singular_and_plural_come_from_the_job_count(tmp_path, monkeypatch):
    _template(tmp_path, monkeypatch, "${COUNT} ${JOB_WORD}. ${OUTCOME}\n")
    assert email_user.plain_body(email_user.compose(_entry(jobs=1), "a@x.edu", "B1")).startswith("1 job.")
    assert email_user.plain_body(email_user.compose(_entry(jobs=2), "a@x.edu", "B1")).startswith("2 jobs.")


def test_the_unknown_file_is_shaped_like_recipients_toml(tmp_path):
    path = str(tmp_path / "unknown.toml")
    email_user.note_unknown(["bob", "alice"], path)
    body = pathlib.Path(path).read_text()
    assert 'alice = ""' in body and 'bob = ""' in body
    assert body.index('alice') < body.index('bob'), "sorted, so two rounds diff cleanly"
    assert _comment_lines(body) == []


def test_an_unknown_file_with_an_old_comment_header_still_merges(tmp_path):
    path = tmp_path / "unknown.toml"
    path.write_text("# Usernames sgpu sweep had no address for\n#\nalice = \"\"\n")
    email_user.note_unknown(["bob"], str(path))
    body = path.read_text()
    assert 'alice = ""' in body and 'bob = ""' in body
    assert _comment_lines(body) == []


def test_a_filled_in_entry_is_never_overwritten(tmp_path):
    path = str(tmp_path / "unknown.toml")
    email_user.note_unknown(["alice"], path)
    pathlib.Path(path).write_text('alice = "alice@example.edu"\n')
    email_user.note_unknown(["alice", "bob"], path)
    assert 'alice = "alice@example.edu"' in pathlib.Path(path).read_text()


def test_an_unknown_file_that_cannot_be_looked_up_is_not_written_over(tmp_path, capsys,
                                                                      stat_fails):
    path = tmp_path / "unknown.toml"
    path.write_text('alice = "alice@example.edu"\n')
    stat_fails(path)
    assert email_user.note_unknown(["bob"], str(path)) is None
    assert path.read_text() == 'alice = "alice@example.edu"\n'
    assert "Input/output error" in capsys.readouterr().err


def test_a_recipients_file_that_cannot_be_looked_up_is_refused_not_read_as_empty(tmp_path,
                                                                                 stat_fails):
    path = tmp_path / "recipients.toml"
    path.write_text('alice = "alice@elsewhere.org"\n')
    stat_fails(path)
    with pytest.raises(settings.ConfigError, match="Input/output error"):
        email_user.load_recipients(str(path))


def test_a_section_header_in_the_file_does_not_become_somebodys_address(tmp_path):
    path = str(tmp_path / "unknown.toml")
    pathlib.Path(path).write_text('alice = ""\n[pasted]\nbob = "bob@example.edu"\n')
    email_user.note_unknown(["carol"], path)

    body = pathlib.Path(path).read_text()
    assert "{" not in body, "a table must not be written back as a quoted address"
    assert 'alice = ""' in body and 'carol = ""' in body


def test_a_name_stays_until_somebody_deals_with_it(tmp_path):
    path = str(tmp_path / "unknown.toml")
    email_user.note_unknown(["alice"], path)
    email_user.note_unknown(["bob"], path)
    body = pathlib.Path(path).read_text()
    assert "alice" in body and "bob" in body


def test_a_file_that_cannot_be_written_does_not_fail_the_round(tmp_path, capsys):
    (tmp_path / "wall").write_text("not a directory")
    path = str(tmp_path / "wall" / "unknown.toml")
    assert email_user.note_unknown(["alice"], path) is None
    assert "could not record" in capsys.readouterr().err


def test_nothing_is_written_when_nobody_is_missing(tmp_path):
    path = tmp_path / "unknown.toml"
    assert email_user.note_unknown([], str(path)) is None
    assert not path.exists()


def test_no_path_configured_writes_nowhere(tmp_path):
    assert email_user.note_unknown(["alice"], "") is None


def test_the_table_shows_every_metric_the_jobs_carry(tmp_path):
    rendered = email_user.render_jobs(_entry())
    assert rendered.splitlines()[1].split() == ["JobID", "GPUs", "CPU%", "GPU%"]


def test_configured_columns_pin_the_order_and_the_selection(tmp_path):
    rendered = email_user.render_jobs(_entry(), columns=["GPU%", "CPU%"])
    assert rendered.splitlines()[1].split() == ["JobID", "GPUs", "GPU%", "CPU%"]


def test_the_default_column_order_is_chosen_rather_than_alphabetical(tmp_path):
    entry = _entry(jobs=1)
    entry["partitions"][0]["jobs"][0]["metrics"] = {
        name: 0.0 for name in ("POWER_W", "MEM%", "SM_ACT%", "CPU%", "TENSOR%", "DRAM%", "GPU%")}
    assert email_user.render_jobs(entry).splitlines()[1].split() == [
        "JobID", "GPUs", "CPU%", "GPU%", "SM_ACT%", "TENSOR%"]


def test_the_default_columns_are_a_chosen_set_not_everything_measured(tmp_path):
    entry = _entry(jobs=1)
    entry["partitions"][0]["jobs"][0]["metrics"] = {
        "GPU%": 1.0, "MEM%": 40.0, "DRAM%": 2.0, "NVLINK%": 3.0}
    assert email_user.render_jobs(entry).splitlines()[1].split() == ["JobID", "GPUs", "GPU%"]


def test_a_metric_left_out_by_default_comes_back_when_it_is_named(tmp_path):
    entry = _entry(jobs=1)
    entry["partitions"][0]["jobs"][0]["metrics"] = {"GPU%": 1.0, "MEM%": 40.0}
    assert email_user.render_jobs(entry, columns=["GPU%", "MEM%"]).splitlines()[1].split() \
        == ["JobID", "GPUs", "GPU%", "GMEM%"]


def test_gpu_memory_is_headed_gmem_not_mem(tmp_path):
    entry = _entry(jobs=1)
    entry["partitions"][0]["jobs"][0]["metrics"] = {"MEM%": 5.0}
    assert "GMEM%" in email_user.render_jobs(entry, columns=["MEM%"]).splitlines()[1]


def test_the_table_says_how_many_gpus_each_job_held(tmp_path):
    entry = _entry(jobs=1)
    entry["partitions"][0]["jobs"][0]["gpus"] = 4
    lines = email_user.render_jobs(entry).splitlines()
    assert "GPUs" in lines[1]
    assert lines[2].split()[1] == "4"


def test_a_job_with_no_counted_gpus_reads_as_a_dash(tmp_path):
    assert email_user.render_jobs(_entry(jobs=1)).splitlines()[2].split()[1] == "-"


def test_the_account_is_a_heading_and_not_a_column(tmp_path):
    entry = _entry()
    for job in entry["partitions"][0]["jobs"]:
        job["account"] = "kempner_lab"
    rendered = email_user.render_jobs(entry)
    assert rendered.splitlines()[0] == "gpu   account: kempner_lab"
    assert "account" not in rendered.splitlines()[1]


def test_jobs_that_disagree_about_the_account_name_none(tmp_path):
    entry = _entry()
    entry["partitions"][0]["jobs"][0]["account"] = "one"
    entry["partitions"][0]["jobs"][1]["account"] = "two"
    assert email_user.render_jobs(entry).splitlines()[0] == "gpu"


def test_the_reason_does_not_name_the_machine(tmp_path):
    entry = _entry(jobs=1)
    entry["partitions"][0]["jobs"][0]["summary"] = (
        "holygpu8a19104:3  never ran: no GPU% sample reached 2")
    rendered = email_user.render_jobs(entry)
    assert "holygpu8a19104" not in rendered
    assert "      never ran: no GPU% sample reached 2" in rendered


def test_identical_reasons_from_several_cards_collapse_to_one(tmp_path):
    entry = _entry(jobs=1)
    entry["partitions"][0]["jobs"][0]["summary"] = " | ".join(
        "node:%d  never ran" % i for i in range(4))
    reasons = [line for line in email_user.render_jobs(entry).splitlines()
               if "never ran" in line]
    assert reasons == ["      never ran"]


def test_cards_that_disagree_still_show_each_reason(tmp_path):
    entry = _entry(jobs=1)
    entry["partitions"][0]["jobs"][0]["summary"] = (
        "node:0  never ran | node:1  idle 178m of 180m | node:2  never ran")
    reasons = [line for line in email_user.render_jobs(entry).splitlines()
               if line.startswith("      ")]
    assert reasons == ["      never ran", "      idle 178m of 180m"]


def test_a_reason_with_a_colon_in_it_keeps_its_first_words(tmp_path):
    entry = _entry(jobs=1)
    entry["partitions"][0]["jobs"][0]["summary"] = "never ran: no GPU% sample reached 2"
    assert "      never ran: no GPU% sample reached 2" in email_user.render_jobs(entry)


def test_no_row_in_the_table_runs_past_a_readable_width(tmp_path):
    entry = _entry(jobs=1)
    job = entry["partitions"][0]["jobs"][0]
    job["name"] = "a-very-long-job-name-that-would-run-off-the-end-of-any-terminal"
    job["jobid"] = "44129271_132"
    job["metrics"] = {name: 100.0 for name in email_user.METRIC_ORDER}
    job["summary"] = ""
    for line in email_user.render_jobs(entry).splitlines():
        assert len(line) <= 78, "%d chars: %r" % (len(line), line)


def test_the_job_name_is_not_a_column(tmp_path):
    rendered = email_user.render_jobs(_entry())
    assert "Name" not in rendered.splitlines()[1]
    assert "vscode" not in rendered


def test_a_metric_nobody_measured_reads_as_a_dash_not_a_zero(tmp_path):
    rendered = email_user.render_jobs(_entry(), columns=["MISSING%"])
    assert "-" in rendered.splitlines()[2]
    assert "0.00" not in rendered


def test_the_header_and_the_figures_line_up(tmp_path):
    entry = _entry()
    entry["partitions"][0]["jobs"][0]["jobid"] = "4086962411111"
    lines = email_user.render_jobs(entry).splitlines()
    header, first = lines[1], lines[2]
    assert header.index("CPU%") + len("CPU%") == first.index("0.5") + len("0.5")


def test_each_job_keeps_the_sentence_saying_why(tmp_path):
    rendered = email_user.render_jobs(_entry())
    assert "never ran" in rendered and "idle 178m of 180m" in rendered


def test_metrics_ride_from_the_artifact_through_to_the_notice():
    from sgpu.sweep import kill_jobs, user_group
    record = {"run_id": "R1", "partition": "gpu", "jobid": "1", "name": "t", "user": "alice",
              "account": "lab", "label": "wasteful", "verdict": "wasteful", "withheld": "",
              "qualified": True, "summary": "never ran", "observed_at": "R1",
              "window": "180m", "sweep_metrics": {"GPU%": 0.25}}
    decided = kill_jobs.decide([record], spare=[])
    assert decided[0].metrics == {"GPU%": 0.25}
    grouped = user_group.group(decided, batch="B1")
    assert grouped["users"][0]["partitions"][0]["jobs"][0]["metrics"] == {"GPU%": 0.25}
    assert "0.2" in email_user.render_jobs(grouped["users"][0])


def test_carried_metrics_are_not_a_store_column():
    from sgpu.sweep import decision
    assert "metrics" not in decision.ACTION_COLUMNS


def test_the_example_template_is_usable_as_it_stands(monkeypatch):
    example = EXAMPLE_PROFILE / "email_template.txt"
    monkeypatch.setenv(email_user.TEMPLATE_ENV, str(example))
    subject, text = email_user.load_template()
    assert "${" not in subject or "COUNT" in subject
    message = email_user.compose(_entry(), "a@x.edu", "B1")
    assert "${" not in message["Subject"]
    body = email_user.plain_body(message)
    assert "${" not in body
    over = [line for line in text.splitlines() if len(line) > 78]
    assert not over, "would force quoted-printable: %r" % over[:2]


def _html_entry(summary="never ran: peak 0.0", jobid="46603826"):
    return {"user": "alice", "jobs": 1, "partitions": [
        {"partition": "kempner_h100",
         "jobs": [{"jobid": jobid, "gpus": 2, "account": "kempner_lab",
                   "metrics": {"CPU%": 0.4, "GPU%": 0.0, "SM_ACT%": 0.0},
                   "summary": summary}]}]}


def test_a_notice_carries_both_a_plain_and_an_html_part():
    message = email_user.compose(_html_entry(), "a@x.edu", "B1")
    assert message.get_content_type() == "multipart/alternative"
    assert [p.get_content_type() for p in message.iter_parts()] == \
        ["text/plain", "text/html"]


def test_the_plain_part_is_what_it_always_was():
    plain = email_user.plain_body(
        email_user.compose(_html_entry(), "a@x.edu", "B1"))
    assert plain == email_user.plain_body(
        email_user.compose(_html_entry(), "b@x.edu", "B1")), "stable for the same entry"
    assert "  JobID" in plain and "46603826" in plain
    assert "<table" not in plain and "&amp;" not in plain, "no markup leaks into it"
    assert email_user.render_jobs(_html_entry()) in plain, (
        "the padded table is still exactly what render_jobs produced")


def test_the_html_part_puts_the_metrics_in_a_real_table(monkeypatch):
    html = _example_html(monkeypatch)
    assert "<table" in html and "</table>" in html
    assert "<th" in html and "JobID" in html
    assert 'text-align:right' in html, "numeric columns line up on their right edge"
    assert "46603826" in html


def test_a_reason_spans_the_row_rather_than_splitting_the_table():
    html = email_user.render_jobs_html(_html_entry())
    assert 'colspan="5"' in html, (
        "the reason sits under its job across every column; between two rows it is what "
        "breaks the plain-text block in half")


def test_the_html_escapes_whatever_a_job_carries():
    """Free-text summaries are escaped; a raw one would close the table."""
    html = email_user.render_jobs_html(
        _html_entry(summary="fell over <b>hard</b> & stayed idle"))
    assert "<b>hard</b>" not in html
    assert "&lt;b&gt;hard&lt;/b&gt; &amp; stayed idle" in html


def test_an_html_template_that_names_no_job_is_refused(tmp_path, monkeypatch):
    marked = tmp_path / "t.html"
    marked.write_text("<html><body><p>Hello ${USER}</p></body></html>")
    monkeypatch.setenv(email_user.HTML_TEMPLATE_ENV, str(marked))
    with pytest.raises(settings.ConfigError) as caught:
        email_user.load_html_template()
    assert "JOBS_TABLE" in str(caught.value)


def test_the_html_template_is_found_beside_the_plain_one(tmp_path, monkeypatch):
    """A site copies the pair into its own directory; naming the second is optional."""
    (tmp_path / "n.txt").write_text("Subject: s\n\n${OUTCOME}\n${JOBS}\n")
    (tmp_path / "n.html").write_text("<html><body>${JOBS_TABLE}</body></html>")
    monkeypatch.setenv(email_user.TEMPLATE_ENV, str(tmp_path / "n.txt"))
    assert email_user.html_template_path() == str(tmp_path / "n.html")
    assert "<table" in email_user.html_body(
        email_user.compose(_html_entry(), "a@x.edu", "B1"))


def test_a_plain_template_with_no_html_beside_it_still_sends(tmp_path, monkeypatch):
    """Without an .html, the plain body is wrapped in a monospace pre block."""
    (tmp_path / "n.txt").write_text("Subject: s\n\n${OUTCOME}\n${JOBS}\n")
    monkeypatch.setenv(email_user.TEMPLATE_ENV, str(tmp_path / "n.txt"))
    html = email_user.html_body(email_user.compose(_html_entry(), "a@x.edu", "B1"))
    assert "<pre" in html and "font-family:monospace" in html
    assert "46603826" in html


def _example_html(monkeypatch):
    monkeypatch.setenv(email_user.TEMPLATE_ENV, str(EXAMPLE_PROFILE / "email_template.txt"))
    return email_user.html_body(
        email_user.compose(_html_entry(), "a@x.edu", "B1"))


def test_a_shell_line_becomes_a_code_block_rather_than_prose(monkeypatch):
    """Sans-serif prose hides that <jobid> is a placeholder, so commands get a pre block."""
    html = _example_html(monkeypatch)
    assert "<pre" in html and "font-family:monospace" in html
    assert "$ sgpu scope -j &lt;jobid&gt;</pre>" in html, (
        "the command sits alone in the block, with its placeholder shown literally")


def test_the_shell_block_does_not_wrap_a_command_onto_two_lines(monkeypatch):
    html = _example_html(monkeypatch)
    block = html[html.index("<pre"):html.index("</pre>")]
    assert "white-space:pre" in block and "overflow-x:auto" in block, (
        "a wrapped command line is a command that will not run")


def test_prose_around_the_command_is_still_prose(monkeypatch):
    html = _example_html(monkeypatch)
    assert "font-family:sans-serif" in html
    assert "You can check any of these yourself:" in html
    assert "<pre" not in html.split("You can check any of these yourself:")[0], \
        "the sentence introducing the command is not itself in the block"


def test_the_site_owns_the_command_markup(tmp_path, monkeypatch):
    (tmp_path / "n.txt").write_text("Subject: s\n\n${OUTCOME}\n${JOBS}\n")
    (tmp_path / "n.html").write_text(
        "<html><body>${JOBS_TABLE}"
        '<pre class="mine">$$ squeue -u $$USER</pre></body></html>')
    monkeypatch.setenv(email_user.TEMPLATE_ENV, str(tmp_path / "n.txt"))
    html = email_user.html_body(email_user.compose(_html_entry(), "a@x.edu", "B1"))
    assert '<pre class="mine">$ squeue -u $USER</pre>' in html, (
        "$$ is the literal dollar; a bare $USER would be substituted with the recipient")


def test_an_html_template_without_its_plain_half_is_refused(tmp_path, monkeypatch):
    """The HTML half needs the plain half, or the two parts carry different wording."""
    marked = tmp_path / "only.html"
    marked.write_text("<html><body>${JOBS_TABLE}</body></html>")
    monkeypatch.delenv(email_user.TEMPLATE_ENV, raising=False)
    monkeypatch.setenv(email_user.HTML_TEMPLATE_ENV, str(marked))
    with pytest.raises(settings.ConfigError) as caught:
        email_user.load_html_template()
    said = str(caught.value)
    assert "[mail] template" in said and "Subject" in said


def test_the_subject_comes_from_the_plain_template_for_both_halves(tmp_path, monkeypatch):
    """A message carries one Subject header, so only one half can set it."""
    (tmp_path / "n.txt").write_text(
        "Subject: [site] ${COUNT} idle\n\n${OUTCOME}\n${JOBS}\n")
    (tmp_path / "n.html").write_text("<html><body>${JOBS_TABLE}</body></html>")
    monkeypatch.setenv(email_user.TEMPLATE_ENV, str(tmp_path / "n.txt"))
    message = email_user.compose(_html_entry(), "a@x.edu", "B1")
    assert message["Subject"] == "[site] 1 idle"
    assert len(message.get_all("Subject")) == 1, "one header, not one per part"


@pytest.mark.parametrize("cancelled,source", [
    (False, "wasteful"), (False, "gpu-wasteful"), (True, "killed"), (False, "decided"),
])
def test_every_brief_outcome_still_says_whether_anything_was_cancelled(cancelled, source):
    """The brief form may shorten the explanation, never the cancellation fact."""
    said = email_user._outcome_brief(False, cancelled, source).lower()
    assert "cancel" in said or "no longer running" in said
    if not cancelled:
        assert "nothing has been canceled" in said
    else:
        assert "no longer running" in said and "nothing has been canceled" not in said


def test_the_brief_outcome_is_shorter_than_the_full_one():
    for cancelled, source in ((False, "wasteful"), (True, "killed"), (False, "decided")):
        full = email_user._outcome(False, cancelled, source)
        brief = email_user._outcome_brief(False, cancelled, source)
        assert len(brief) < len(full), (cancelled, source)


def test_the_gpu_brief_outcome_still_names_what_was_judged():
    said = email_user._outcome_brief(False, False, "gpu-wasteful")
    assert "GPU" in said and "CPU" in said, (
        "a recipient whose cores are busy needs to know that is not what was measured")


def test_a_template_may_use_either_outcome_register(tmp_path, monkeypatch):
    for placeholder in ("${OUTCOME}", "${OUTCOME_BRIEF}"):
        found = tmp_path / "n.txt"
        found.write_text("Subject: s\n\n%s\n${JOBS}\n" % placeholder)
        monkeypatch.setenv(email_user.TEMPLATE_ENV, str(found))
        body = email_user.plain_body(
            email_user.compose(_html_entry(), "a@x.edu", "B1"))
        assert "${" not in body, placeholder
        assert "cancel" in body.lower(), placeholder


def test_a_template_with_neither_outcome_register_is_refused(tmp_path, monkeypatch):
    found = tmp_path / "n.txt"
    found.write_text("Subject: s\n\nno outcome at all\n${JOBS}\n")
    monkeypatch.setenv(email_user.TEMPLATE_ENV, str(found))
    with pytest.raises(settings.ConfigError) as caught:
        email_user.load_template()
    assert "OUTCOME_BRIEF" in str(caught.value)


def test_a_reply_goes_where_the_config_says(monkeypatch):
    monkeypatch.setenv(email_user.REPLY_TO_ENV, "rchelp@rc.fas.harvard.edu")
    message = email_user.compose(_html_entry(), "a@x.edu", "B1")
    assert message["Reply-To"] == "rchelp@rc.fas.harvard.edu"


def test_no_reply_to_header_when_none_is_configured(monkeypatch):
    """Absent, not empty: a blank Reply-To is a header some clients honour literally."""
    monkeypatch.delenv(email_user.REPLY_TO_ENV, raising=False)
    message = email_user.compose(_html_entry(), "a@x.edu", "B1")
    assert message["Reply-To"] is None


def test_the_reply_address_reaches_graph_as_a_field_not_a_header(monkeypatch):
    """Graph drops Reply-To silently unless it is sent as the replyTo field."""
    from sgpu.sweep import oauth_mail

    monkeypatch.setenv(email_user.REPLY_TO_ENV, "rchelp@rc.fas.harvard.edu")
    message = email_user.compose(_html_entry(), "a@x.edu", "B1")
    built = oauth_mail.payload(message, "cluster@example.edu")
    assert built["message"]["replyTo"] == [
        {"emailAddress": {"address": "rchelp@rc.fas.harvard.edu"}}]


def test_graph_carries_no_reply_field_when_none_is_set(monkeypatch):
    from sgpu.sweep import oauth_mail

    monkeypatch.delenv(email_user.REPLY_TO_ENV, raising=False)
    message = email_user.compose(_html_entry(), "a@x.edu", "B1")
    assert "replyTo" not in oauth_mail.payload(message, "cluster@example.edu")["message"]


def test_a_blank_line_above_subject_does_not_lose_the_subject(tmp_path, monkeypatch):
    found = tmp_path / "n.txt"
    found.write_text("\n\nSubject: site subject ${COUNT}\n\n${OUTCOME}\n${JOBS}\n")
    monkeypatch.setenv(email_user.TEMPLATE_ENV, str(found))
    message = email_user.compose(_html_entry(), "a@x.edu", "B1")
    assert message["Subject"] == "site subject 1"
    assert "Subject:" not in email_user.plain_body(message), "and it left the body"


def test_html_in_the_plain_template_is_reported(tmp_path, monkeypatch, capsys):
    """The plain half is never rendered as markup; a pasted tag shows as angle brackets."""
    found = tmp_path / "n.txt"
    found.write_text('Subject: s\n\n${OUTCOME}\n${JOBS}\n'
                     '<pre style="background:#eee">$ sgpu scope -j x</pre>\n')
    monkeypatch.setenv(email_user.TEMPLATE_ENV, str(found))
    email_user.load_template()
    said = capsys.readouterr().err
    assert "has HTML in it" in said and ".html beside it" in said


def test_a_plain_template_without_markup_says_nothing(tmp_path, monkeypatch, capsys):
    found = tmp_path / "n.txt"
    found.write_text("Subject: s\n\n${OUTCOME}\n${JOBS}\n    $$ sgpu scope -j <jobid>\n")
    monkeypatch.setenv(email_user.TEMPLATE_ENV, str(found))
    email_user.load_template()
    assert capsys.readouterr().err == "", (
        "a shell placeholder in angle brackets is not markup")


def test_the_example_html_template_hides_nothing_in_a_comment(monkeypatch):
    """safe_substitute expands placeholders inside HTML comments too, so the example has none."""
    assert "<!--" not in (EXAMPLE_PROFILE / "email_template.html").read_text()
    html = _example_html(monkeypatch)
    assert "<!--" not in html
    assert html.count("<table") == 1, "one partition, one table"
    assert html.count("46603826") == 1, "the job appears once, in the visible table"
