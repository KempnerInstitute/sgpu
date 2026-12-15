"""Every command sgpu prints or documents parses offline as its tool reads it.

A printed command is one a string in the source holds in quotes or backticks, or one that
starts an indented line, as a listing or an example does; a listing's description follows two
spaces. A documented command is a line of a shell block in the README or under docs/. A usage
line is grammar rather than a command, and a class docstring is never printed. In a synopsis,
[X] is checked with and without X, and A|B once for each choice. A bare command path is
checked by asking for its help, everything else by parsing it with nothing run.
"""

import ast
import importlib
import pathlib
import re
import shlex
import socket
import subprocess
import urllib.request
from unittest import mock

import pytest
import typer

from sgpu import cli
from sgpu.cli import SUBAPPS
from sgpu.scope import cli as scope_cli
from tests.test_help import PATHS

ROOT = pathlib.Path(__file__).resolve().parents[1]

TOOL = r"sgpu (?:%s)(?=[ '`\n]|$)" % "|".join(SUBAPPS)

QUOTED = re.compile(r"['`](%s[^'`\n]*)['`]" % TOOL)

LISTED = re.compile(r"^#?(?:[ \t]{2,}|[ \t]*(?!usage:)\w+:[ \t]+)(%s[^\n]*)$" % TOOL,
                    re.M)

SAMPLES = {"<jobid>": "12345", "JOBID": "12345", "<id>": "12345", "<partition>": "gpu",
           "PARTITION": "gpu", "<view>": "running", "<anything>": "running",
           "NODE": "node01"}

AFTER = {"--since": "24h", "-p": "gpu", "--partition": "gpu", "--sweep": "gpu",
         "--coverage": "gpu", "--run": "latest", "query": "actions", "hist": "latest",
         "--start": "2026-03-04T15:00:00Z"}

SHELL = ("|", ">", ">>", "<", ";", "&&", "||")

FORMAT = re.compile(r"%[-#0 +]*\d*(?:\.\d+)?[sdrgf]")

OPTIONAL = re.compile(r"\[([^\[\]]+)\]")

PLACEHOLDER = re.compile(r"<[^<>]*>")

FENCE = re.compile(r"( *)(`{3,}|~{3,})\s*([\w+-]*)")

SHELL_LANGUAGES = ("bash", "sh", "shell", "console")

COMMAND_PATHS = {tuple(path) for path in PATHS}


def _strings():
    """Every string in the source that can be printed, with where it is."""
    for path in sorted((ROOT / "src" / "sgpu").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        unprinted = {id(node.body[0].value) for node in ast.walk(tree)
                     if isinstance(node, ast.ClassDef) and ast.get_docstring(node) is not None}
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and id(node) not in unprinted):
                yield node.value, "%s:%d" % (path.relative_to(ROOT), node.lineno)


def _printed() -> list[tuple[str, str]]:
    found = set()
    for text, where in _strings():
        for match in QUOTED.finditer(text):
            found.add((match.group(1).strip(), where))
        for match in LISTED.finditer(text):
            found.add((re.split(r"\s{2,}", match.group(1).strip())[0], where))
    return sorted(found)


def _shell_lines(path: pathlib.Path):
    """The commands of a Markdown file's shell blocks, continuations joined, with line numbers."""
    fence, language, pending, start = "", "", "", 0
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not fence:
            opened = FENCE.match(line)
            if opened:
                fence, language = opened.group(2), opened.group(3).lower()
            continue
        stripped = line.strip()
        if stripped and set(stripped) == {fence[0]} and len(stripped) >= len(fence):
            fence = ""
            continue
        if language not in SHELL_LANGUAGES:
            continue
        if language == "console":
            if not (stripped.startswith("$ ") or pending):
                continue
            stripped = stripped[2:] if stripped.startswith("$ ") else stripped
        if not pending:
            start = number
        if stripped.endswith("\\"):
            pending += stripped[:-1] + " "
            continue
        yield pending + stripped, start
        pending = ""


def _documented() -> list[tuple[str, str]]:
    found = []
    for path in [ROOT / "README.md"] + sorted((ROOT / "docs").glob("**/*.md")):
        for command, number in _shell_lines(path):
            words = command.split()
            while words and re.match(r"^\w+=", words[0]):
                words = words[1:]
            if words and (words[0] == "sgpu" or words[0].endswith("/sgpu")):
                found.append((" ".join(["sgpu"] + words[1:]),
                              "%s:%d" % (path.relative_to(ROOT), number)))
    return found


def _variants(command: str) -> list[str]:
    """Each command a synopsis stands for: [X] without X and with it, A|B once per choice."""
    optional = OPTIONAL.search(command)
    if optional:
        head, tail = command[:optional.start()], command[optional.end():]
        choices = [""] + [part.strip() for part in optional.group(1).split("|")]
        return [variant for chosen in choices
                for variant in _variants(" ".join((head + " " + chosen + " " + tail).split()))]
    choice = next((word for word in command.split() if "|" in word and word not in SHELL),
                  None)
    if choice:
        return [variant for alternative in choice.split("|")
                for variant in _variants(command.replace(choice, alternative, 1))]
    return [command]


def _cases() -> list[tuple[str, str]]:
    cases = {}
    for command, where in _printed() + _documented():
        for variant in _variants(command):
            cases.setdefault(variant, where)
    return sorted(cases.items())


def _argv(command: str) -> list[str]:
    """The words after ``sgpu``, placeholders filled, cut where the shell takes over."""
    text = command.replace("%%", "%").replace(" ...", "").replace("...", "")
    for name, value in SAMPLES.items():
        text = text.replace(name, value)
    unfilled = PLACEHOLDER.search(text)
    if unfilled:
        raise AssertionError("%s is not a value a shell can pass" % unfilled.group(0))
    words: list[str] = []
    for word in shlex.split(text, comments=True)[1:]:
        if word in SHELL:
            break
        words.append(FORMAT.sub(AFTER.get(words[-1] if words else "", "12345"), word))
    return words


def _parse(argv: list[str]) -> None:
    """Parse as the tool would, and run nothing it would do with the result."""
    if (tuple(argv) in COMMAND_PATHS or not argv or argv[0] in ("-V", "--version")
            or {"-h", "--help"} & set(argv)):
        assert cli.main(argv if argv[-1:] in (["-h"], ["--help"], ["--version"], ["-V"])
                        else argv + ["--help"]) == 0
        return
    tool, rest = argv[0], argv[1:]
    if tool == "scope":
        parsed = scope_cli.parse_argv(rest)
        word = scope_cli.resolve_argv(rest)[0]
        if word == "probe":
            scope_cli._reclaim_probe_target(parsed)
            scope_cli._refuse_probe_conflicts(parsed)
        elif word in scope_cli.MODES:
            scope_cli.build_request(scope_cli.normalize(parsed))
        return
    module = importlib.import_module(SUBAPPS[tool][0])
    if hasattr(module, "invoke"):
        context = typer.main.get_command(module.app).context_class
        with mock.patch.object(context, "invoke", lambda self, *a, **k: None):
            assert module.invoke(rest) == 0
        return
    module._parser().parse_args(rest)


@pytest.fixture
def offline(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("parsing a command reached outside the process: %r" % (args[:1],))

    for name in ("run", "Popen", "call", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, name, refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setenv("USER", "alice")
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("command,where", _cases(),
                         ids=lambda value: value if value.startswith("sgpu") else "")
def test_a_printed_command_parses(command, where, offline, capsys):
    try:
        _parse(_argv(command))
    except SystemExit as exc:
        pytest.fail("%s: %r exits %s: %s" % (where, command, exc.code,
                                             capsys.readouterr().err.strip()))
    except Exception as exc:
        pytest.fail("%s: %r is refused: %s" % (where, command, exc))


def test_no_printed_command_carries_a_shell_comment():
    commented = ["%s: %s" % (where, match.group(1).strip()) for text, where in _strings()
                 for match in LISTED.finditer(text) if re.search(r"(^|\s)#", match.group(1))]
    assert commented == []


def test_the_scan_finds_the_setup_commands():
    printed = {command for command, _where in _printed()}
    documented = {command for command, _where in _documented()}
    cases = {command for command, _where in _cases()}
    assert {"sgpu scope config --example", "sgpu scope probe --init"} <= printed
    assert {"sgpu scope probe", "sgpu sweep preflight", "sgpu view preflight"} <= documented
    assert "sgpu scope probe --metrics [JOBID]" in documented
    assert {"sgpu scope probe --metrics", "sgpu scope probe --metrics JOBID"} <= cases
    assert {"sgpu scope running", "sgpu scope finished"} <= cases


@pytest.mark.parametrize("synopsis,expected", [
    ("sgpu scope probe --toml [JOBID]", ["sgpu scope probe --toml",
                                         "sgpu scope probe --toml JOBID"]),
    ("sgpu report --show table|plot", ["sgpu report --show table", "sgpu report --show plot"]),
    ("sgpu report -j 1 -o - | gzip", ["sgpu report -j 1 -o - | gzip"]),
    ("sgpu scope [-a|-u bob]", ["sgpu scope", "sgpu scope -a", "sgpu scope -u bob"]),
])
def test_a_synopsis_stands_for_each_command_it_allows(synopsis, expected):
    assert _variants(synopsis) == expected
