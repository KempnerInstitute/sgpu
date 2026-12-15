import os

import pytest

from sgpu.view import cli
from tests.imported import modules_loaded_by, scope_modules

from .conftest import FIXTURES


def _commands():
    import typer.main
    return typer.main.get_command(cli.app).commands


def test_help_lists_every_command_it_can_dispatch_to(capsys):
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    for name in _commands():
        assert name in out, name


def test_help_loads_no_scope_module_beyond_the_light_ones():
    leaked = scope_modules(modules_loaded_by("from sgpu.view import cli\ncli.main(['--help'])"))
    assert not leaked, leaked


def test_version_is_the_distribution_version(capsys):
    from sgpu import __version__
    assert cli.main(["--version"]) == 0
    printed = capsys.readouterr().out
    assert printed.strip() == "sgpu %s" % __version__


def test_an_unknown_command_is_refused_rather_than_guessed(capsys):
    assert cli.main(["prefligt"]) == 2
    err = capsys.readouterr().err.lower()
    assert "no such command" in err


def test_a_bare_flag_falls_through_to_the_default_command(capsys):
    assert cli.ViewGroup.DEFAULT == "show"
    assert cli.main(["--outline", "--from", str(FIXTURES / "ts_sample.csv")]) == 0
    assert "alice" in capsys.readouterr().out


def test_a_help_flag_is_not_swallowed_by_the_default_command(capsys):
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "preflight" in out and "config" in out


def test_every_step_module_still_answers_to_argv():
    import importlib
    commands = _commands()
    body = commands["show"].callback.__name__
    for name in commands:
        if name != "show" and commands[name].callback.__name__ == body:
            continue
        module = importlib.import_module(
            "sgpu.view.%s" % ("config_cmd" if name == "config" else name))
        assert callable(getattr(module, "main", None)), name


def test_config_command_reports_the_resolved_file(capsys):
    from sgpu.view import config_cmd
    assert config_cmd.main([]) == 0
    out = capsys.readouterr().out
    assert "config file" in out
    assert "[view]" in out and "[select]" in out


def _config_lines(capsys, *argv):
    from sgpu import cli as root
    assert root.main(["view", "config", *argv]) == 0
    return [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]


def test_config_shows_each_value_a_run_uses_and_where_it_came_from(tmp_path, monkeypatch,
                                                                    capsys):
    path = tmp_path / "view.toml"
    path.write_text('[view]\nwindow = "3h"\nall_metrics = true\n[select]\npartition = "gpu"\n')
    monkeypatch.setenv("SGPU_VIEW_WINDOW", "2h")
    monkeypatch.setenv("SGPU_VIEW_ALL_USERS", "yes")
    lines = _config_lines(capsys, "-c", str(path))
    for expected in ("window '2h' $SGPU_VIEW_WINDOW", "all_metrics True file",
                     "partition 'gpu' file", "all_users True $SGPU_VIEW_ALL_USERS",
                     "mode 'running' default", "step 0 default"):
        assert expected in lines, (expected, lines)


def test_a_run_and_the_config_report_resolve_alike(tmp_path, monkeypatch):
    from sgpu.view import settings
    monkeypatch.setenv("USER", "someone")
    path = tmp_path / "view.toml"
    path.write_text('[view]\nwindow = "3h"\n[select]\nmin_elapsed = "10m"\naccount = "lab"\n')
    monkeypatch.setenv("SGPU_VIEW_WINDOW", "2h")
    monkeypatch.setenv("SGPU_VIEW_ACCOUNT", "other")
    selection = settings.selection_from_args(settings.ShowArgs(config=str(path)))
    view = settings.effective("view", str(path))
    select = settings.effective("select", str(path))
    assert view["window"] == settings.Effective("2h", "$SGPU_VIEW_WINDOW")
    assert selection.window == 7200
    assert select["min_elapsed"] == settings.Effective("10m", settings.FILE)
    assert selection.min_elapsed == 600
    assert select["account"] == settings.Effective("other", "$SGPU_VIEW_ACCOUNT")
    assert selection.account == "other"


def test_config_example_is_parseable_toml(capsys):
    from sgpu.view.settings import _toml
    if _toml is None:
        pytest.skip("no tomllib/tomli available")

    from sgpu.view import config_cmd
    assert config_cmd.main(["--example"]) == 0
    _toml.loads(capsys.readouterr().out)


def test_a_file_that_is_not_jobscope_csv_is_refused_with_one_line(tmp_path, capsys):
    bad = tmp_path / "notes.csv"
    bad.write_text("not,a,sgpu scope,csv\n1,2,3,4\n")

    from sgpu.view import show
    assert show.main(["--outline", "--from", str(bad)]) == 2
    err = capsys.readouterr().err
    assert "not `sgpu scope --ts --csv` output" in err
    assert "Traceback" not in err


def test_an_empty_capture_outlines_as_nothing_matched(tmp_path, capsys):
    empty = tmp_path / "empty.csv"
    empty.write_text("")

    from sgpu.view import show
    assert show.main(["--outline", "--from", str(empty)]) == 0
    assert "nothing matched" in capsys.readouterr().out


def test_a_missing_capture_file_is_a_usage_error(capsys):
    from sgpu.view import show
    assert show.main(["--from", "/nonexistent/nope.csv"]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_launching_the_tui_without_a_terminal_refuses_instead_of_hanging(capsys):
    from sgpu.view import show
    assert show.main(["--from", str(FIXTURES / "ts_sample.csv")]) == 2
    err = capsys.readouterr().err
    assert "not a terminal" in err
    assert "--outline" in err


def test_selection_flags_are_refused_with_from_rather_than_ignored(capsys):
    from sgpu.view import show
    assert show.main(["--outline", "--window", "30m",
                      "--from", str(FIXTURES / "ts_sample.csv")]) == 2
    err = capsys.readouterr().err
    assert "--window" in err and "cannot apply to --from" in err


@pytest.mark.parametrize("flag,value,named", [
    ("-N", "5", "-N/--lastn"), ("-S", "2026-07-15", "-S/--starttime"),
    ("-E", "2026-07-16", "-E/--endtime"), ("-t", "failed", "-t/--state")])
def test_the_finished_window_flags_are_refused_with_from(capsys, flag, value, named):
    from sgpu.view import show
    assert show.main(["--outline", flag, value,
                      "--from", str(FIXTURES / "ts_sample.csv")]) == 2
    assert named in capsys.readouterr().err


@pytest.mark.parametrize("argv, named", [
    (["-j", ""], "-j/--jobid"), (["-u", ""], "-u/--user"), (["-A", ""], "-A/--account"),
    (["-p", ""], "-p/--partition"), (["--all-users"], "--all-users"),
    (["--finished"], "--finished"), (["-D", "0"], "-D/--days"), (["-N", "0"], "-N/--lastn"),
    (["-N", "-3"], "-N/--lastn"), (["-S", ""], "-S/--starttime"), (["-E", ""], "-E/--endtime"),
    (["-t", ""], "-t/--state"), (["--min-elapsed", ""], "--min-elapsed"),
    (["--window", ""], "--window"), (["--step", "0"], "--step"),
    (["--all-metrics"], "--all-metrics"), (["-c", os.devnull], "-c/--config"),
    (["finished"], "the finished command"), (["running"], "the running command"),
])
def test_every_fetch_option_and_mode_is_refused_with_from_whatever_its_value(capsys, argv,
                                                                            named):
    assert cli.main(argv + ["--outline", "--from", str(FIXTURES / "ts_sample.csv")]) == 2
    said = capsys.readouterr()
    assert named in said.err and "cannot apply to --from" in said.err
    assert said.out == ""


def test_an_empty_live_result_reports_instead_of_opening_an_empty_tui(monkeypatch, capsys):
    from sgpu.view import collect, settings, show

    monkeypatch.setenv("USER", "someone")
    monkeypatch.setattr(show, "_mtime", lambda path: 0)
    monkeypatch.setattr(collect, "fetch", lambda selection, config_path=None: collect.Fetch(
        columns=(), rows=(), fetched_at=0, selection=selection.summary))
    monkeypatch.setattr("sgpu.view.preflight.missing_surfaces", lambda: [])
    monkeypatch.setattr(settings, "selection_from_args", settings.selection_from_args)

    assert show.main([]) == 0
    err = capsys.readouterr().err
    assert "fetching user someone running" in err
    assert "nothing matched" in err
    assert "--finished --days 1" in err
    assert "-j JOBID" in err


def test_running_and_finished_are_commands():
    commands = _commands()
    for name in ("show", "running", "finished", "preflight", "config"):
        assert name in commands, name


def test_show_is_still_listed_first():
    listed = list(_commands())
    assert listed.index("show") < listed.index("running")
    assert listed.index("running") < listed.index("finished")


def test_the_three_names_share_one_body():
    commands = _commands()
    bodies = {commands[n].callback.__name__ for n in ("show", "running", "finished")}
    assert bodies == {"show_command"}, bodies


def test_every_selection_flag_works_under_the_new_commands():
    commands = _commands()
    for name in ("running", "finished"):
        opts = {o for p in commands[name].params for o in p.opts}
        for flag in ("-p", "-j", "-u", "-A", "--all-users", "--outline"):
            assert flag in opts, "%s lost %s" % (name, flag)
