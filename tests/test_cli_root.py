import subprocess
import sys

import pytest

from sgpu import cli
from tests import child_env
from tests.imported import modules_loaded_by, scope_modules

HEAVY = ("textual", "textual_plotext", "plotext", "rich", "requests", "urllib3",
         "bokeh", "numpy", "PIL")


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=child_env.environment())


def test_the_front_page_names_all_three_tools(capsys):
    assert cli.main(["--help"]) == 0
    printed = capsys.readouterr().out
    for name in cli.SUBAPPS:
        assert name in printed


def test_the_front_page_renders_every_blurb_from_the_table(capsys):
    assert cli.main(["--help"]) == 0
    printed = capsys.readouterr().out
    for _module, blurb in cli.SUBAPPS.values():
        assert blurb in " ".join(printed.split())


def test_every_named_module_exists_and_has_a_main():
    import importlib
    for name, (module, _blurb) in cli.SUBAPPS.items():
        assert callable(getattr(importlib.import_module(module), "main")), name


def test_a_blurb_stays_short_enough_to_scan():
    for name, (_module, blurb) in cli.SUBAPPS.items():
        assert len(blurb) <= 62, "%s: %d chars" % (name, len(blurb))


def test_the_version_is_the_distribution_version(capsys):
    from sgpu import __version__
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == "sgpu %s" % __version__


def test_bare_sgpu_shows_the_front_page_rather_than_doing_anything():
    assert cli.main([]) == 2


def test_an_unknown_command_is_refused_rather_than_guessed(capsys):
    assert cli.main(["nosuch"]) == 2
    assert "No such command" in capsys.readouterr().err


@pytest.mark.parametrize("tool", sorted(cli.SUBAPPS))
def test_each_tool_answers_its_own_help(tool):
    done = _run("from sgpu.cli import main; raise SystemExit(main(['%s', '--help']))" % tool)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip(), "no help printed for %s" % tool


def test_argv_reaches_the_subcommand_untouched():
    done = _run("from sgpu.cli import main; raise SystemExit(main(['scope', '--version']))")
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("sgpu "), done.stdout


@pytest.mark.parametrize("tool", list(cli.SUBAPPS))
def test_joined_command_help_matches_the_subcommand(tool):
    joined = _run("import sys; from sgpu.cli import subcommand_main; "
                  "sys.argv = %r; raise SystemExit(subcommand_main())"
                  % (["/some/bin/sgpu-" + tool, "--help"],))
    plain = _run("from sgpu.cli import app; app(args=%r, prog_name='sgpu')"
                 % ([tool, "--help"],))
    assert joined.returncode == plain.returncode == 0, joined.stderr
    assert joined.stdout == plain.stdout


@pytest.mark.parametrize("program", ["sgpu", "sgpu-nosuch"])
@pytest.mark.parametrize("args", [["--version"], []])
def test_unrecognized_program_names_use_the_plain_root(program, args):
    from sgpu import __version__
    joined = _run("import sys; from sgpu.cli import subcommand_main; "
                  "sys.argv = %r; raise SystemExit(subcommand_main())"
                  % ([program, *args],))
    plain = _run("from sgpu.cli import app; app(args=%r, prog_name='sgpu')" % (args,))
    assert joined.returncode == plain.returncode == (0 if args else 2)
    assert joined.stdout == plain.stdout
    assert joined.stderr == plain.stderr
    if args:
        assert joined.stdout.strip() == "sgpu " + __version__


def test_joined_command_passes_nested_arguments_through():
    joined = _run("import sys; from sgpu.cli import subcommand_main; "
                  "sys.argv = ['sgpu-sweep', 'query', '--help']; "
                  "raise SystemExit(subcommand_main())")
    plain = _run("from sgpu.cli import app; "
                 "app(args=['sweep', 'query', '--help'], prog_name='sgpu')")
    assert joined.returncode == plain.returncode == 0, joined.stderr
    assert joined.stdout == plain.stdout


def test_an_interrupt_ends_a_joined_command_as_it_ends_the_plain_one():
    patch = ("import sys, sgpu.scope.cli\n"
             "def stop(argv): raise KeyboardInterrupt\n"
             "sgpu.scope.cli.main = stop\n"
             "from sgpu.cli import app, subcommand_main\n")
    joined = _run(patch + "sys.argv = ['/bin/sgpu-scope']\nsubcommand_main()")
    plain = _run(patch + "app(args=['scope'], prog_name='sgpu')")
    assert joined.returncode == plain.returncode != 0
    assert joined.stdout == plain.stdout
    assert joined.stderr == plain.stderr


@pytest.mark.parametrize("argv", [[], ["--help"], ["--version"],
                                  ["view", "--help"], ["sweep", "--help"],
                                  ["report", "--help"]])
def test_the_front_page_imports_no_tool_and_no_terminal_library(argv):
    loaded = modules_loaded_by("from sgpu.cli import main\n"
                               "try: main(%r)\n"
                               "except SystemExit: pass" % (argv,))
    heavy = scope_modules(loaded) + sorted(m for m in loaded if m.split(".")[0] in HEAVY)
    assert not heavy, heavy


def test_importing_the_root_does_not_import_rich():
    done = _run("import sys; import sgpu.cli; "
                "assert 'rich' not in sys.modules, sorted(m for m in sys.modules "
                "if m.startswith('rich'))")
    assert done.returncode == 0, done.stderr


def test_importing_the_root_does_not_resolve_the_version():
    done = _run("import sys; import sgpu.cli; "
                "assert 'importlib.metadata' not in sys.modules")
    assert done.returncode == 0, done.stderr


def test_completion_installation_is_not_offered(capsys):
    assert cli.main(["--help"]) == 0
    assert "--install-completion" not in capsys.readouterr().out
