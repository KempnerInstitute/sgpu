import argparse
import importlib
import importlib.metadata
import socket
import subprocess
import sys
import urllib.request

import pytest
import typer

from sgpu import cli
from sgpu.cli import SUBAPPS

OPTIONAL_EXTRAS = ("textual", "textual_plotext", "plotext", "bokeh")


def _click_tree(command, path):
    yield path, command
    if hasattr(command, "list_commands"):
        ctx = command.context_class(command, info_name=path[-1] if path else "sgpu")
        for name in command.list_commands(ctx):
            sub = command.get_command(ctx, name)
            if sub is not None:
                yield from _click_tree(sub, path + [name])


def _argparse_tree(parser, path):
    yield path, parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                yield from _argparse_tree(sub, path + [name])


def _tree():
    for name, (module_name, _blurb) in SUBAPPS.items():
        module = importlib.import_module(module_name)
        if hasattr(module, "app"):
            yield from _click_tree(typer.main.get_command(module.app), [name])
        else:
            yield from _argparse_tree(module._parser(), [name])


TREE = list(_tree())
PATHS = [[]] + [path for path, _node in TREE]


def _name(path):
    return " ".join(["sgpu"] + list(path))


@pytest.fixture
def offline(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("printing help reached outside the process: %r" % (args[:1],))

    for name in ("run", "Popen", "call", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, name, refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setenv("PATH", str(tmp_path / "no-tools"))
    for module in list(sys.modules):
        if module.split(".")[0] in OPTIONAL_EXTRAS:
            monkeypatch.delitem(sys.modules, module)
    for extra in OPTIONAL_EXTRAS:
        monkeypatch.setitem(sys.modules, extra, None)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def test_the_tree_covers_every_tool_and_their_nested_commands():
    names = {_name(path) for path in PATHS}
    for expected in ("sgpu", "sgpu scope", "sgpu sweep", "sgpu view", "sgpu store",
                     "sgpu report", "sgpu mcp", "sgpu sweep query actions", "sgpu sweep config path",
                     "sgpu sweep recipients build", "sgpu sweep replicate", "sgpu store collect",
                     "sgpu scope probe", "sgpu sweep fill-starts"):
        assert expected in names, expected
    assert len(names) > 40


def test_the_tree_reaches_every_registered_command():
    walked = {tuple(path) for path in PATHS}
    for path, node in TREE:
        for name in getattr(node, "commands", {}):
            assert tuple(path) + (name,) in walked, "%s is registered but never walked" % (
                _name(path + [name]))


@pytest.mark.parametrize("path", PATHS, ids=_name)
def test_every_command_answers_help_offline_without_extras_or_slurm(path, offline, capsys):
    assert cli.main(list(path) + ["--help"]) == 0
    out = capsys.readouterr().out
    assert "usage" in out.lower(), out[:200]
    assert "%%" not in out, "a help string escapes a percent sign nothing formats"
    assert "{{" not in out, "a metavar carries braces that the usage line adds again"
    assert list(offline.iterdir()) == [], "printing help wrote files"


@pytest.mark.parametrize("path,node", TREE, ids=lambda value: _name(value)
                         if isinstance(value, list) else "")
def test_every_command_and_option_carries_help(path, node):
    if isinstance(node, argparse.ArgumentParser):
        assert node.description or node.format_usage()
        for action in node._actions:
            if isinstance(action, (argparse._HelpAction, argparse._SubParsersAction)):
                continue
            if action.help == argparse.SUPPRESS:
                continue
            assert (action.help or "").strip(), "%s %s has no help" % (
                _name(path), "/".join(action.option_strings) or action.dest)
        return
    assert (node.help or node.short_help or "").strip(), "%s has no help" % _name(path)
    for param in node.params:
        assert (getattr(param, "help", None) or "").strip(), "%s %s has no help" % (
            _name(path), "/".join(param.opts) or param.name)


def _sweep_options_without_a_default():
    for path, node in TREE:
        if path[:1] != ["sweep"] or isinstance(node, argparse.ArgumentParser):
            continue
        for param in node.params:
            if (param.param_type_name == "option" and not param.is_flag
                    and not param.required and param.default is None):
                yield _name(path), "/".join(param.opts), " ".join((param.help or "").split())


SWEEP_UNSET = list(_sweep_options_without_a_default())


def test_the_sweep_default_rule_reaches_the_options_it_was_written_for():
    found = {(command, flag) for command, flag, _text in SWEEP_UNSET}
    for flag in ("--window", "--workers", "--out"):
        assert ("sgpu sweep sweep", flag) in found, flag
    assert ("sgpu sweep query latest", "--run") in found


@pytest.mark.parametrize("command,flag,text", SWEEP_UNSET,
                         ids=["%s %s" % (command, flag) for command, flag, _ in SWEEP_UNSET])
def test_a_sweep_option_without_a_parser_default_names_what_applies_instead(command, flag,
                                                                           text):
    """The rule: a sgpu sweep option that takes a value, is not required and whose parser
    default is None says in its help, with the word default, what applies when it is left out.
    Click prints no default for None, so only the help text can say it."""
    assert "default" in text.lower(), "%s %s: %s" % (command, flag, text)


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_the_version_is_the_distribution_version_offline(flag, offline, capsys):
    assert cli.main([flag]) == 0
    assert capsys.readouterr().out.strip() == "sgpu %s" % importlib.metadata.version("sgpu-tools")


@pytest.mark.parametrize("tool", ["scope", "sweep", "view"])
def test_each_typer_tool_reports_the_same_version(tool, offline, capsys):
    assert cli.main([tool, "--version"]) == 0
    assert capsys.readouterr().out.strip() == "sgpu %s" % importlib.metadata.version("sgpu-tools")


def test_an_unknown_command_is_a_usage_error(capsys):
    assert cli.main(["no-such-tool"]) == 2
    assert "No such command" in capsys.readouterr().err


def test_an_operator_only_command_still_answers_help_for_anybody(offline, capsys):
    assert cli.main(["sweep", "run", "--help"]) == 0
    out = capsys.readouterr().out
    assert "--kill" in out and "execute" in out
