"""Install each built distribution into a fresh environment outside the checkout and use it.

The wheel and a wheel built from the sdist are each installed twice, without extras and with
every extra. Every installation must report its version, answer --help for every command it
registers, from sgpu --help down, read the package resources the tools use, draw the view
outline from a capture, and discover nothing from a source checkout or from the developer's
configuration. Without extras, each command that needs one must explain how to install it.
With extras, the chart, the report page and the terminal interface run on fixtures.

Every sgpu command runs with only the environment's own bin directory on PATH, so no Slurm
command, and with HTTP proxies that refuse every connection.

    python tools/smoke_install.py dist
"""

import inspect
import json
import os
import pathlib
import pty
import subprocess
import sys
import tarfile
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]

EXTRAS = "plot,view,report,mcp"

CAPTURE = ROOT / "tests" / "view" / "fixtures" / "ts_sample.csv"

CAPTURE_USERS = ["alice", "bala"]

SERIES = ("JOBID,EPOCH,TIME,NODE,GPU,GPU%,SM_ACT%\n"
          "100,1000,t0,node01,0,90,50\n"
          "100,1060,t1,node01,0,92,52\n"
          "100,1120,t2,node01,0,88,49\n")

REFUSED = "http://127.0.0.1:9"

RESOURCES = """
import importlib.resources as r
for package, name in (("sgpu.scope", "config.example.toml"), ("sgpu.scope", "store.sql"),
                      ("sgpu.sweep", "schema.sql"), ("sgpu.view", "app.tcss")):
    assert r.files(package).joinpath(name).read_text().strip(), (package, name)
import sgpu.sweep.scheduler, sgpu.sweep.kill_jobs, sgpu.scope.report
print("resources ok")
"""

COMMANDS = """
import argparse
import importlib
import json

import typer

from sgpu.cli import SUBAPPS


def click_paths(command, path):
    yield path
    if hasattr(command, "list_commands"):
        ctx = command.context_class(command, info_name=path[-1])
        names = list(command.list_commands(ctx))
        names += [name for name in getattr(command, "commands", {}) if name not in names]
        for name in names:
            sub = getattr(command, "commands", {}).get(name) or command.get_command(ctx, name)
            if sub is not None:
                yield from click_paths(sub, path + [name])


def argparse_paths(parser, path):
    yield path
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                yield from argparse_paths(sub, path + [name])


paths = [[]]
for name, (module_name, _blurb) in SUBAPPS.items():
    module = importlib.import_module(module_name)
    if hasattr(module, "app"):
        paths += click_paths(typer.main.get_command(module.app), [name])
    else:
        paths += argparse_paths(module._parser(), [name])
print(json.dumps(paths))
"""

EXTRAS_IN_USE = """
import asyncio
import json
import pathlib
import sys

from sgpu.report import collect as report_collect
from sgpu.report import page
from sgpu.view import collect as view_collect
from sgpu.view import tree
from sgpu.view.app import ViewApp

series = report_collect.Series(jobid="100", node="node01", gpu="0", model="H100",
                               metric="GPU%", stamps=[1000, 1060, 1120],
                               values=[90.0, 92.0, 88.0])
measurement = report_collect.Measurement(
    averaged_text="", averaged_jobs=0, series=[series], stats_text="", palette=(33, 208),
    context=[("User:", "alice")], source_note="", store_note="", slice_note="",
    fetched_at=1000)
html = page.build(measurement, data="series", show="plot", title="smoke")
assert "Bokeh" in html and "<script" in html, "the report page drew no figure"

columns, rows = view_collect.parse(pathlib.Path(sys.argv[1]).read_text())
fetch = view_collect.Fetch(columns=tuple(columns), rows=tuple(rows), fetched_at=1000,
                           selection="fixture")


async def browse():
    app = ViewApp(tree.build(columns, rows), fetch=fetch)
    async with app.run_test() as pilot:
        await pilot.pause()
        return [str(node.label) for node in app.query_one("#tree").root.children]


users = asyncio.run(browse())
assert users == json.loads(sys.argv[2]), users
print("extras ok")
"""

MCP_IN_USE = """
import anyio
from mcp.client.client import Client

from sgpu.mcp_server.server import build_server
from sgpu.scope.config import Mcp


async def listed():
    async with Client(build_server(config=Mcp()), mode="legacy") as client:
        return sorted(tool.name for tool in (await client.list_tools()).tools)


names = anyio.run(listed)
assert len(names) == 7, names
print("mcp ok")
"""


def run(argv: list[str], env: dict, cwd: str, stdout_only: bool = False) -> str:
    done = subprocess.run(argv, env=env, cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit("FAIL: %s exited %d\n%s%s" % (" ".join(argv), done.returncode,
                                                     done.stdout, done.stderr))
    return done.stdout if stdout_only else done.stdout + done.stderr


def refused(argv: list[str], env: dict, cwd: str) -> str:
    done = subprocess.run(argv, env=env, cwd=cwd, capture_output=True, text=True)
    if done.returncode == 0:
        raise SystemExit("FAIL: %s succeeded without the extra it needs" % " ".join(argv))
    return done.stdout + done.stderr


def on_terminal(argv: list[str], env: dict, cwd: str) -> tuple[int, str]:
    """Run with a pseudo-terminal for stdin, stdout and stderr, as from an interactive shell."""
    leader, follower = pty.openpty()
    try:
        status = subprocess.run(argv, env=env, cwd=cwd, stdin=follower, stdout=follower,
                                stderr=follower, timeout=120).returncode
    except subprocess.TimeoutExpired:
        raise SystemExit("FAIL: %s did not exit on a terminal" % " ".join(argv))
    finally:
        os.close(follower)
    output = b""
    while True:
        try:
            chunk = os.read(leader, 65536)
        except OSError:
            break
        if not chunk:
            break
        output += chunk
    os.close(leader)
    return status, output.decode("utf-8", "replace")


def environment(work: pathlib.Path) -> dict:
    home = work / "home"
    home.mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith("SGPU_")}
    env.update(HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"),
               XDG_DATA_HOME=str(home / ".local" / "share"), PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    return env


def offline(env: dict, venv: pathlib.Path) -> dict:
    quiet = dict(env, PATH=str(venv / "bin"), NO_PROXY="", no_proxy="")
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy",
                 "all_proxy"):
        quiet[name] = REFUSED
    return quiet


def help_pages(label: str, python: str, sgpu: str, env: dict, work: pathlib.Path) -> int:
    paths = json.loads(run([python, "-c", COMMANDS], env, str(work), stdout_only=True))
    blank = work / "help"
    blank.mkdir()
    for path in paths:
        out = run([sgpu, *path, "--help"], env, str(blank))
        if "usage" not in out.lower():
            raise SystemExit("FAIL: %s: sgpu %s --help printed no usage"
                             % (label, " ".join(path)))
    if any(blank.iterdir()):
        raise SystemExit("FAIL: %s: printing help wrote %s"
                         % (label, sorted(p.name for p in blank.iterdir())))
    return len(paths)


def without_extras(label: str, sgpu: str, env: dict, tmp: str, capture: str,
                   series: str) -> None:
    if "bokeh" not in refused([sgpu, "report", "-j", "123", "--data", "series"], env, tmp):
        raise SystemExit("FAIL: %s did not explain the missing report extra" % label)
    if "plotext" not in refused([sgpu, "scope", "plot", "--no-color", series], env, tmp):
        raise SystemExit("FAIL: %s did not explain the missing plot extra" % label)
    status, out = on_terminal([sgpu, "view", "--from", capture], env, tmp)
    if status != 2 or "[view] extra" not in out:
        raise SystemExit("FAIL: %s did not explain the missing view extra (exit %d)\n%s"
                         % (label, status, out))
    if "sgpu-tools[mcp]" not in refused([sgpu, "mcp"], env, tmp):
        raise SystemExit("FAIL: %s did not explain the missing mcp extra" % label)


def with_extras(sgpu: str, python: str, env: dict, tmp: str, capture: str,
                series: str) -> None:
    run([sgpu, "scope", "plot", "--kind", "line", "--no-color", series], env, tmp)
    run([python, "-c", EXTRAS_IN_USE, capture, json.dumps(CAPTURE_USERS)], env, tmp)
    run([python, "-c", MCP_IN_USE], env, tmp)


def check(label: str, requirement: str, extras: bool) -> None:
    with tempfile.TemporaryDirectory(prefix="sgpu-smoke-") as tmp:
        work = pathlib.Path(tmp)
        env = environment(work)
        venv = work / "venv"
        run([sys.executable, "-m", "venv", str(venv)], env, tmp)
        python = str(venv / "bin" / "python")
        sgpu = str(venv / "bin" / "sgpu")
        run([python, "-m", "pip", "install", "--quiet", requirement], env, tmp)
        quiet = offline(env, venv)
        version = run([sgpu, "--version"], quiet, tmp).strip()
        expected = run([python, "-c", "import importlib.metadata as m; print(m.version('sgpu-tools'))"],
                       quiet, tmp).strip()
        if version != "sgpu %s" % expected:
            raise SystemExit("FAIL: %s reports %r" % (label, version))
        pages = help_pages(label, python, sgpu, quiet, work)
        run([python, "-c", RESOURCES], quiet, tmp)
        where = run([python, "-c", "import sgpu, os; print(os.path.dirname(sgpu.__file__))"],
                    quiet, tmp)
        if str(ROOT) in where:
            raise SystemExit("FAIL: %s imported sgpu from the checkout: %s" % (label, where))
        found = run([sgpu, "sweep", "config", "path", "output"], quiet, tmp).strip()
        if found != os.path.join(tmp, "out"):
            raise SystemExit("FAIL: %s resolved its output to %r, not the working directory"
                             % (label, found))
        capture = work / "capture.csv"
        capture.write_text(CAPTURE.read_text())
        series = work / "series.csv"
        series.write_text(SERIES)
        outline = run([sgpu, "view", "--outline", "--from", str(capture)], quiet, tmp)
        if not all(user in outline for user in CAPTURE_USERS):
            raise SystemExit("FAIL: %s drew no outline from the capture\n%s" % (label, outline))
        if extras:
            with_extras(sgpu, python, quiet, tmp, str(capture), str(series))
        else:
            without_extras(label, sgpu, quiet, tmp, str(capture), str(series))
        print("ok: %s, %d help pages" % (label, pages))


def unpacked(sdist: pathlib.Path, into: pathlib.Path) -> pathlib.Path:
    """Extract ``sdist`` into the new directory ``into`` and return its project directory.

    Every member must be a regular file or a directory below one top directory, with no
    absolute path and no .. part, so nothing lands outside ``into``; links and other special
    members are refused, wherever they point. Where extractall takes a filter argument, it has
    the data filter too, as both came with PEP 706, and that filter checks the extraction again.
    """
    with tarfile.open(sdist) as archive:
        members = archive.getmembers()
        tops: set[str] = set()
        for member in members:
            path = pathlib.PurePosixPath(member.name)
            if (path.is_absolute() or not path.parts or ".." in path.parts
                    or not (member.isfile() or member.isdir())):
                raise SystemExit("FAIL: %s holds %r, which is not a file or directory inside it"
                                 % (sdist.name, member.name))
            tops.add(path.parts[0])
        if len(tops) != 1:
            raise SystemExit("FAIL: %s holds %s, not one project directory"
                             % (sdist.name, sorted(tops)))
        into.mkdir()
        if "filter" in inspect.signature(archive.extractall).parameters:
            archive.extractall(into, members, filter="data")
        else:
            archive.extractall(into, members)
    return into / tops.pop()


def rebuilt_wheel(sdist: pathlib.Path, work: pathlib.Path) -> pathlib.Path:
    """Build a wheel from ``sdist`` below ``work``, from its extracted project directory:
    build 1.2, the lowest the dev extra allows, builds only from a directory."""
    project = unpacked(sdist, work / "sdist")
    wheels = work / "wheels"
    run([sys.executable, "-m", "build", "--wheel", "--outdir", str(wheels), str(project)],
        dict(os.environ), str(work))
    return next(wheels.glob("*.whl"))


def main(argv: list[str]) -> int:
    directory = pathlib.Path(argv[1] if len(argv) > 1 else "dist").resolve()
    wheel = next(directory.glob("*.whl"))
    sdist = next(directory.glob("*.tar.gz"))
    check("wheel", str(wheel), extras=False)
    check("wheel with extras", "%s[%s]" % (wheel, EXTRAS), extras=True)
    with tempfile.TemporaryDirectory(prefix="sgpu-sdist-") as tmp:
        rebuilt = rebuilt_wheel(sdist, pathlib.Path(tmp))
        check("wheel built from the sdist", str(rebuilt), extras=False)
        check("wheel built from the sdist, with extras", "%s[%s]" % (rebuilt, EXTRAS),
              extras=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
