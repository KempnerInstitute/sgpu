import os

import pytest

from sgpu.view import cli, settings

from .conftest import FIXTURES

FIXTURE = str(FIXTURES / "ts_sample.csv")


def test_a_config_error_is_one_line_and_exit_2(monkeypatch, capsys):
    monkeypatch.setenv("USER", "someone")
    assert cli.main(["--window", "soon"]) == 2
    err = capsys.readouterr().err
    assert "view: --window: not a duration: 'soon'" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("flag", ["--window", "--min-elapsed"])
@pytest.mark.parametrize("text", ["1e308d", "1e300s"])
def test_a_duration_too_long_to_hold_is_one_line_and_exit_2(monkeypatch, capsys, flag, text):
    monkeypatch.setenv("USER", "someone")
    assert cli.main([flag, text, "--outline"]) == 2
    err = capsys.readouterr().err
    assert "view: %s: duration too long: %r (at most 36500d)" % (flag, text) in err
    assert "Traceback" not in err


@pytest.mark.parametrize("argv, variable, said", [
    (["-j", "7", "--step=-5"], "", "view: --step must be a whole number, 0 or more, not -5"),
    (["-j", "7"], "nan", "view: $SGPU_VIEW_STEP must be a whole number, 0 or more, not nan"),
    (["-j", "7"], "-30", "view: $SGPU_VIEW_STEP must be a whole number, 0 or more, not -30"),
    (["config"], "inf", "view: $SGPU_VIEW_STEP must be a whole number, 0 or more, not inf"),
    (["-j", "7"], "0.5", "view: $SGPU_VIEW_STEP must be a whole number, 0 or more, not 0.5"),
    (["config"], "30.5", "view: $SGPU_VIEW_STEP must be a whole number, 0 or more, not 30.5"),
    (["-j", "7", "--step", "1.5"], "", "'1.5' is not a valid int"),
])
def test_a_step_out_of_range_is_refused_before_any_fetch(monkeypatch, capsys, argv, variable,
                                                         said):
    fetched = []

    def fetch(request, cfg, timeout, workers, specs, step, options, out=None):
        fetched.append(step)

    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", fetch)
    monkeypatch.setenv("USER", "someone")
    monkeypatch.setenv("SGPU_VIEW_STEP", variable)
    assert cli.main(argv) == 2
    assert said in capsys.readouterr().err
    assert fetched == []


def test_an_interrupted_fetch_exits_130(monkeypatch, capsys):
    def interrupted(request, cfg, timeout, workers, specs, step, options, out=None, failed=None):
        raise KeyboardInterrupt

    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", interrupted)
    monkeypatch.setenv("USER", "someone")
    assert cli.main(["-j", "7"]) == 130


def test_a_renamed_environment_variable_still_in_use_is_refused(monkeypatch, capsys):
    monkeypatch.setenv("GPUVIZ_USER", "alice")
    assert cli.main(["--outline", "--from", FIXTURE]) == 2
    said = capsys.readouterr()
    assert "these environment variables were renamed and are no longer read" in said.err
    assert "GPUVIZ_USER" in said.err and "SGPU_VIEW_USER" in said.err
    assert said.out == ""


def test_a_config_left_under_its_old_name_is_refused_rather_than_ignored(monkeypatch, capsys):
    monkeypatch.delenv(settings.ENV_CONFIG)
    old = os.path.join(os.environ["XDG_CONFIG_HOME"], "gpuviz", "config.toml")
    os.makedirs(os.path.dirname(old))
    with open(old, "w") as handle:
        handle.write('[view]\nwindow = "2h"\n')
    assert cli.main(["--outline", "--from", FIXTURE]) == 2
    err = capsys.readouterr().err
    assert "this configuration file was renamed and is no longer read" in err
    assert old in err
    assert os.path.join(os.environ["XDG_CONFIG_HOME"], "sgpu", "view.toml") in err


@pytest.mark.parametrize("argv, said", [
    (["-N", "0"], "view: -N/--lastn must be a positive integer"),
    (["-N", "-3"], "view: -N/--lastn must be a positive integer"),
    (["-D", "0"], "view: -D/--days must be a positive integer"),
])
def test_a_window_count_below_one_is_refused_before_any_fetch(monkeypatch, capsys, argv, said):
    fetched = []

    def fetch(request, cfg, timeout, workers, specs, step, options, out=None):
        fetched.append(request)

    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", fetch)
    monkeypatch.setenv("USER", "someone")
    assert cli.main(argv) == 2
    assert said in capsys.readouterr().err
    assert fetched == []


@pytest.mark.parametrize("argv, said", [
    (["-D", "0"], "view: -D/--days must be a positive integer"),
    (["finished", "-D", "-1"], "view: -D/--days must be a positive integer"),
    (["finished", "-N", "0"], "view: -N/--lastn must be a positive integer"),
])
def test_a_window_count_below_one_is_refused_before_the_layer_is_checked(monkeypatch, capsys,
                                                                         argv, said):
    monkeypatch.delattr("sgpu.scope.select.emit_timeseries")
    monkeypatch.setenv("USER", "someone")
    assert cli.main(argv) == 2
    err = capsys.readouterr().err
    assert said in err
    assert "cannot answer" not in err


@pytest.mark.parametrize("argv, named", [
    (["--finished"], "--finished"), (["-D", "3"], "-D/--days"), (["-D", "0"], "-D/--days"),
    (["-N", "5"], "-N/--lastn"), (["-S", "2026-07-15"], "-S/--starttime"),
    (["-S", "2026-07-15", "-E", "2026-07-16"], "-E/--endtime"), (["-t", "failed"], "-t/--state"),
])
def test_a_flag_that_selects_finished_jobs_is_refused_by_the_running_command(monkeypatch,
                                                                             capsys, argv,
                                                                             named):
    fetched = []

    def fetch(request, cfg, timeout, workers, specs, step, options, out=None, failed=None):
        fetched.append(request)

    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", fetch)
    monkeypatch.setenv("USER", "someone")
    assert cli.main(["running"] + argv + ["--outline"]) == 2
    err = capsys.readouterr().err
    assert named in err and "cannot apply to running jobs" in err
    assert fetched == []


@pytest.mark.parametrize("argv, field, value", [
    (["--finished"], "mode", "finished"), (["-D", "3"], "days", 3), (["-N", "5"], "lastn", 5),
    (["-S", "2026-07-15", "-E", "2026-07-16"], "endtime", "2026-07-16"),
    (["-t", "failed"], "state", "failed"),
])
def test_the_finished_command_and_the_default_keep_the_flags_that_select_finished_jobs(
        monkeypatch, capsys, argv, field, value):
    fetched = []

    def fetch(request, cfg, timeout, workers, specs, step, options, out=None, failed=None):
        fetched.append(request)

    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", fetch)
    monkeypatch.setenv("USER", "someone")
    for command in (["finished"], []):
        assert cli.main(command + argv + ["--outline"]) == 0
    assert [(request.mode, getattr(request, field)) for request in fetched] == [
        ("finished", value)] * 2


def _recording(monkeypatch):
    fetched = []

    def fetch(request, cfg, timeout, workers, specs, step, options, out=None, failed=None):
        fetched.append(request)

    monkeypatch.setattr("sgpu.scope.select.emit_timeseries", fetch)
    monkeypatch.setenv("USER", "someone")
    return fetched


@pytest.mark.parametrize("argv, named", [
    (["-D", "3"], "-D/--days"), (["-N", "5"], "-N/--lastn"),
    (["-S", "2026-07-15"], "-S/--starttime"),
    (["-S", "2026-07-15", "-E", "2026-07-16"], "-S/--starttime, -E/--endtime"),
    (["-t", "failed"], "-t/--state"), (["--min-elapsed", "30m"], "--min-elapsed"),
    (["-p", "gpu"], "-p/--partition"), (["-u", "alice"], "-u/--user"),
    (["--all-users"], "--all-users"), (["-A", "lab"], "-A/--account"),
    (["running", "-p", ""], "-p/--partition"),
    (["finished", "--min-elapsed", "0", "-A", "lab", "-u", "alice"],
     "-u/--user, -A/--account, --min-elapsed"),
])
def test_a_flag_that_job_ids_override_is_named_in_a_note(monkeypatch, capsys, argv, named):
    fetched = _recording(monkeypatch)
    assert cli.main(argv + ["-j", "7", "--outline"]) == 0
    notes = [line for line in capsys.readouterr().err.splitlines() if "note:" in line]
    assert notes == ["sgpu view: note: explicit job ids given; ignoring %s" % named]
    assert len(fetched) == 1


@pytest.mark.parametrize("argv", [
    ["-j", "7", "--window", "30m", "--step", "60", "--all-metrics"], ["finished", "-j", "7"],
    ["-p", "gpu", "-D", "3"],
])
def test_no_note_is_printed_when_nothing_is_overridden(monkeypatch, capsys, argv):
    _recording(monkeypatch)
    assert cli.main(argv + ["--outline"]) == 0
    assert "note:" not in capsys.readouterr().err


@pytest.mark.parametrize("argv", [
    ["--all-users", "-u", "alice"], ["finished", "-u", "", "--all-users"],
    ["running", "-j", "7", "--all-users", "-u", "alice"],
])
def test_all_users_and_one_user_together_are_refused(monkeypatch, capsys, argv):
    fetched = _recording(monkeypatch)
    assert cli.main(argv + ["--outline"]) == 2
    assert "view: --all-users and -u/--user are mutually exclusive" in capsys.readouterr().err
    assert fetched == []


def _layered(tmp_path, monkeypatch, variables, keys):
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    view = tmp_path / "view.toml"
    view.write_text("[select]\n" + keys)
    return view


@pytest.mark.parametrize("argv, variables, keys, asked", [
    (["-u", "alice"], {"SGPU_VIEW_ALL_USERS": "1"}, "", ("alice", False)),
    (["-u", "alice"], {}, "all_users = true\n", ("alice", False)),
    (["--all-users"], {"SGPU_VIEW_USER": "bob"}, "", (None, True)),
    (["--all-users"], {}, 'user = "bob"\n', (None, True)),
    ([], {"SGPU_VIEW_USER": "bob"}, "all_users = true\n", ("bob", False)),
    ([], {"SGPU_VIEW_ALL_USERS": "yes"}, 'user = "bob"\n', (None, True)),
    (["-u", "carol"], {}, 'user = "bob"\nall_users = true\n', ("carol", False)),
    (["--all-users"], {"SGPU_VIEW_USER": "bob", "SGPU_VIEW_ALL_USERS": "1"}, "", (None, True)),
])
def test_the_higher_layer_of_user_and_all_users_wins_and_scope_never_gets_both(
        tmp_path, monkeypatch, capsys, argv, variables, keys, asked):
    fetched = _recording(monkeypatch)
    view = _layered(tmp_path, monkeypatch, variables, keys)
    assert cli.main(argv + ["-c", str(view), "--outline"]) == 0
    assert [(request.user, request.all_users) for request in fetched] == [asked]


@pytest.mark.parametrize("variables, keys, said", [
    ({"SGPU_VIEW_USER": "bob", "SGPU_VIEW_ALL_USERS": "1"}, "",
     "view: $SGPU_VIEW_ALL_USERS and $SGPU_VIEW_USER are mutually exclusive"),
    ({}, 'user = "bob"\nall_users = true\n',
     "view: [select] all_users and user in {view} are mutually exclusive"),
])
def test_one_layer_naming_a_user_and_all_users_is_refused(tmp_path, monkeypatch, capsys,
                                                          variables, keys, said):
    fetched = _recording(monkeypatch)
    view = _layered(tmp_path, monkeypatch, variables, keys)
    assert cli.main(["-c", str(view), "--outline"]) == 2
    assert said.format(view=view) in capsys.readouterr().err
    assert fetched == []


def test_asking_for_help_is_never_refused_for_a_stale_name(monkeypatch, capsys):
    monkeypatch.setenv("GPUVIZ_USER", "alice")
    assert cli.main(["--help"]) == 0
    assert "preflight" in capsys.readouterr().out
