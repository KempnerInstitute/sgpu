import sys

import pytest
import typer

from sgpu.sweep import cli

STEPS = {
    "config": "config_cmd",
    "recipients": "recipients_cmd",
    "preflight": "preflight",
    "run": "pipeline",
    "query": "query",
    "replicate": "replicate",
    "sweep": "sweep",
    "load-jobs": "load_store",
    "health-gate": "health_gate",
    "round-gate": "round_gate",
    "kill-jobs": "kill_jobs",
    "load-actions": "load_actions",
    "fill-starts": "fill_starts",
    "group-users": "user_group",
    "email-users": "email_user",
}

ACTING = frozenset({
    "run",
    "sweep",
    "load-jobs",
    "health-gate",
    "round-gate",
    "kill-jobs",
    "load-actions",
    "fill-starts",
    "group-users",
    "email-users",
    "recipients build",
})


def _usage() -> str:
    import click
    import typer

    group = typer.main.get_command(cli.app)
    return group.get_help(click.Context(group, info_name="sgpu sweep", terminal_width=cli.WIDTH))



def _registered():
    return typer.main.get_command(cli.app).commands


def test_the_steps_are_exactly_the_registered_commands():
    assert sorted(STEPS) == sorted(cli.BLURBS) == sorted(_registered())


def test_every_step_names_a_module_that_exists_and_has_a_main():
    import importlib
    for step, module_name in STEPS.items():
        module = importlib.import_module(".%s" % module_name, "sgpu.sweep")
        assert callable(getattr(module, "main", None)), \
            "step %r -> %s has no main()" % (step, module_name)


def test_the_notice_sources_are_all_named_and_killed_means_a_confirmed_cancellation():
    import pathlib

    from sgpu.sweep.vocabulary import NOTIFY
    run = typer.main.get_command(cli.app).commands["run"]
    words = " ".join(next(p for p in run.params if p.name == "notify").help.split())
    root = pathlib.Path(__file__).resolve().parents[2]
    reference = " ".join((root / "docs" / "configuration.md").read_text().split())
    entry = reference.split("- `notify`: string", 1)[1].split("Flag: `--notify`", 1)[0]
    for text in (words, entry):
        for source in NOTIFY:
            assert "`%s`" % source in text, source
        assert "confirmed the job canceled" in text and "this release" in text
        assert "exited 0" not in text and "succeeded" not in text


SEARCH = ("$SGPU_SWEEP_CONFIG", "./sweep.toml", "<checkout>/configfiles/sweep.toml",
          "<checkout>/sweep.toml", "$XDG_CONFIG_HOME/sgpu/sweep.toml")


@pytest.mark.parametrize("command", ["run", "sweep"])
def test_the_config_help_gives_the_search_order_the_settings_follow(command, monkeypatch):
    from sgpu.sweep import settings
    option = next(p for p in typer.main.get_command(cli.app).commands[command].params
                  if p.name == "config")
    words = " ".join(option.help.split())
    assert "config path" not in words
    assert "`sgpu sweep config` prints the file this order finds" in words
    places = [words.index(place) for place in SEARCH]
    assert places == sorted(places)
    monkeypatch.setattr(settings, "repo_root", lambda: "/checkout")
    monkeypatch.setenv("XDG_CONFIG_HOME", "/xdg")
    assert settings.config_search_paths() == (
        "sweep.toml", "/checkout/configfiles/sweep.toml", "/checkout/sweep.toml",
        "/xdg/sgpu/sweep.toml")


def test_sweep_config_prints_the_file_the_search_order_finds(tmp_path, monkeypatch, capsys):
    from sgpu.sweep import settings
    work, xdg = tmp_path / "work", tmp_path / "xdg"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv(settings.CONFIG_ENV)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.setattr(settings, "repo_root", lambda: None)
    settings._CONFIG_CACHE.clear()
    assert cli.main(["config", "path"]) == 2
    refused = capsys.readouterr().err
    assert "Missing argument" in refused and "output|store|replicas|actions|notices" in refused
    assert cli.main(["config"]) == 0
    said = capsys.readouterr().out
    assert "config     : <none found: using built-in defaults>" in said
    assert "looked in: sweep.toml" in said and str(xdg / "sgpu" / "sweep.toml") in said
    (work / "sweep.toml").write_text("")
    settings._CONFIG_CACHE.clear()
    assert cli.main(["config"]) == 0
    assert "config     : %s\n" % (work / "sweep.toml") in capsys.readouterr().out


def test_help_lists_every_step(capsys):
    assert cli.main(["--help"]) == 0
    printed = capsys.readouterr().out
    for step in _registered():
        assert step in printed, step


def test_an_unknown_step_is_refused_rather_than_guessed(capsys):
    assert cli.main(["sweeep"]) == 2
    err = capsys.readouterr().err.lower()
    assert "no such command" in err

def test_no_line_is_wider_than_a_terminal():
    for line in _usage().splitlines():
        assert len(line) <= cli.WIDTH, "%d chars: %r" % (len(line), line)


def test_every_command_appears_somewhere_in_the_layout():
    placed = {name for _, names, _ in cli.LAYOUT for name in names}
    placed |= {name for _, _, steps in cli.STAGES for name in steps}
    missing = [name for name in _registered() if name not in placed]
    assert not missing, "registered but in no LAYOUT group or STAGE: %s" % missing


def test_the_layout_names_nothing_that_cannot_be_run():
    for title, names, _ in cli.LAYOUT:
        for name in names:
            assert name in STEPS, "%r in group %r is not a command" % (name, title)
    for flag, _, steps in cli.STAGES:
        for name in steps:
            assert name in STEPS, "%r under %s is not a command" % (name, flag)


def test_a_blurb_stays_short_enough_to_scan():
    for name, blurb in cli.BLURBS.items():
        assert blurb, name
        assert len(blurb) <= 48, "%s: %d chars" % (name, len(blurb))
        assert blurb[0].islower() or blurb.startswith("$"), \
            "%s: a blurb is a phrase, not a sentence" % name


def test_the_front_page_imports_no_step_module():
    heavy = {"sgpu.sweep.%s" % module for module in STEPS.values()}
    saved = {name: sys.modules.pop(name) for name in list(heavy) if name in sys.modules}
    try:
        _usage()
        landed = heavy & set(sys.modules)
        assert not landed, "printing the usage imported %s" % sorted(landed)
    finally:
        sys.modules.update(saved)


def test_the_stage_lines_name_the_steps_that_stage_calls():
    printed = _usage()
    for flag, stage, steps in cli.STAGES:
        assert flag in printed and stage in printed
        assert " > ".join(steps) in printed


def test_setup_comes_before_the_round():
    printed = _usage()
    titles = [title for title, _, _ in cli.LAYOUT]
    positions = [printed.index(title) for title in titles]
    assert positions == sorted(positions), "groups render out of order: %s" % titles
    assert titles[0] == "setting up"


def test_a_stage_line_says_which_command_it_belongs_to():
    printed = _usage()
    for flag, _, _ in cli.STAGES:
        assert "run %s" % flag in printed, flag
    assert "runs three stages" in cli.BLURBS["run"]


def test_every_command_answers_help():
    import importlib
    for _name, module_name in STEPS.items():
        module = importlib.import_module(".%s" % module_name, "sgpu.sweep")
        try:
            status = module.main(["--help"])
        except SystemExit as exc:
            status = exc.code or 0
        assert status == 0, "`sgpu sweep %s --help` exited %s" % (_name, status)


def test_acting_names_nothing_that_cannot_be_run():
    for name in ACTING:
        head = name.split()[0]
        assert head in STEPS, "%r in ACTING is not a command" % name


def test_exactly_the_acting_commands_are_gated():
    group = typer.main.get_command(cli.app)
    found = set()

    def walk(command, path):
        if hasattr(command, "list_commands"):
            for name in command.list_commands(None) or ():
                child = command.get_command(None, name)
                if child is not None:
                    walk(child, path + [name])
            return
        if getattr(command.callback, "__operator_only__", False):
            found.add(" ".join(path))

    walk(group, [])
    assert found == ACTING, (
        "gated but not in ACTING: %s; in ACTING but not gated: %s"
        % (sorted(found - ACTING), sorted(ACTING - found)))


def _option_help(path, flag):
    command = typer.main.get_command(cli.app)
    for name in path:
        command = command.get_command(None, name)
    return " ".join(next(param.help for param in command.params if flag in param.opts).split())


@pytest.mark.parametrize("path,flag,variable,key", [
    (["run"], "--base", "$SGPU_SWEEP_BASE", "[paths] base"),
    (["run"], "--db", "$SGPU_SWEEP_DB", "[paths] db"),
    (["load-jobs"], "--db", "$SGPU_SWEEP_DB", "[paths] db"),
    (["load-jobs"], "--db", "$SGPU_SWEEP_BASE", "[paths] base"),
    (["load-actions"], "--db", "$SGPU_SWEEP_DB", "[paths] db"),
    (["replicate"], "--db", "$SGPU_SWEEP_DB", "[paths] db"),
    (["replicate"], "--into", "$SGPU_SWEEP_DB_REPLICAS", "[paths] db_replicas"),
    (["query", "offenders"], "--db", "$SGPU_SWEEP_DB", "[paths] db"),
    (["query", "offenders"], "--db", "$SGPU_SWEEP_DB_REPLICAS", "[paths] db_replicas"),
])
def test_path_help_names_the_variable_before_the_file_as_the_resolver_reads_them(
        path, flag, variable, key):
    said = _option_help(path, flag)
    assert variable in said and key in said, said
    assert said.index(variable) < said.index(key), said


def test_the_actions_filters_list_the_values_they_accept():
    from sgpu.sweep.vocabulary import ACTIONS, STATUSES
    status = _option_help(["query", "actions"], "--status")
    for word in STATUSES:
        assert word in status, word
    assert "outcome, such as confirmed, is not a status" in status
    action = _option_help(["query", "actions"], "--action")
    for word in ACTIONS:
        assert word in action, word


@pytest.mark.parametrize("path", [["run"], ["sweep"]])
def test_window_and_workers_help_give_the_accepted_values_and_the_fallbacks(path):
    from sgpu.scope import config as jconfig
    window = _option_help(path, "--window")
    assert "a whole number and one unit, s, m, h or d" in window and "above 0" in window
    assert window.index("[sweep] window") < window.index("[defaults] verdict_window")
    assert "%s unless set" % jconfig.DEFAULT_VERDICT_WINDOW in window
    workers = _option_help(path, "--workers")
    assert "a whole number, 1 or more" in workers
    assert workers.index("[sweep] workers") < workers.index("[defaults] workers")
    assert "%d unless set" % jconfig.DEFAULT_WORKERS in workers


def test_no_write_help_says_the_later_stages_run_in_memory():
    said = _option_help(["run"], "--no-write")
    assert "decisions and notices are made in memory and printed" in said
    assert "none is recorded, filed or sent" in said
    assert "Nothing is decided" not in said


def _query_counts():
    group = typer.main.get_command(cli.app).commands["query"]
    for name in sorted(group.commands):
        for param in group.commands[name].params:
            if param.name in ("limit", "min_strikes"):
                yield name, param.opts[0]


QUERY_COUNTS = list(_query_counts())


def test_every_query_count_is_found():
    assert {name for name, flag in QUERY_COUNTS if flag == "--limit"} == {
        "offenders", "latest", "users", "partitions", "hist", "runs", "actions", "health"}
    assert ("offenders", "--min-strikes") in QUERY_COUNTS


@pytest.mark.parametrize("value", ["-1", "0"])
@pytest.mark.parametrize("command,flag", QUERY_COUNTS)
def test_a_query_count_below_one_is_refused_before_the_store_is_asked(
        command, flag, value, monkeypatch, capsys):
    from sgpu.sweep import query

    def asked(args):
        raise AssertionError("the store was asked with %r" % (args,))

    monkeypatch.setattr(query, "run_question", asked)
    assert cli.main(["query", command, "%s=%s" % (flag, value)]) == 2
    assert flag in capsys.readouterr().err


def test_a_limit_of_one_still_reaches_the_store(monkeypatch):
    from sgpu.sweep import query
    seen = []
    monkeypatch.setattr(query, "run_question", lambda args: seen.append(args.limit) or 0)
    assert cli.main(["query", "latest", "--limit", "1"]) == 0
    assert seen == [1]


def test_the_read_only_commands_are_not_gated():
    for name in ("query", "config", "preflight", "recipients check"):
        assert name not in ACTING, name
