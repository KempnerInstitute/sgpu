import inspect
import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import types

import pytest
import typer

from tests import child_env
from tests.release_tools import load

smoke = load("smoke_install")

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _walk() -> list[str]:
    env = child_env.environment(PYTHONPATH=os.pathsep.join(
        [str(ROOT / "src")] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    done = subprocess.run([sys.executable, "-c", smoke.COMMANDS], capture_output=True,
                          text=True, env=env, cwd=str(ROOT))
    assert done.returncode == 0, done.stderr
    return [" ".join(path) for path in json.loads(done.stdout)]


def test_the_walk_starts_at_sgpu_and_reaches_nested_commands():
    paths = _walk()
    assert paths[0] == ""
    for expected in ("scope", "sweep", "view", "store", "report", "mcp", "scope probe",
                     "sweep query actions", "sweep recipients build", "store collect"):
        assert expected in paths, expected
    assert len(paths) == len(set(paths))


def test_the_walk_takes_every_registered_command_not_only_the_listed_ones():
    from sgpu.sweep import cli as sweep_cli

    group = typer.main.get_command(sweep_cli.app)
    assert {"sweep %s" % name for name in group.commands} <= set(_walk())


def test_a_command_run_on_a_terminal_sees_one(tmp_path):
    status, out = smoke.on_terminal(
        [sys.executable, "-c", "import sys; print(sys.stdin.isatty(), sys.stdout.isatty())"],
        child_env.environment(), str(tmp_path))
    assert status == 0
    assert out.split() == ["True", "True"]


def test_the_offline_environment_reaches_no_slurm_command(tmp_path):
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    env = smoke.offline(child_env.environment(PATH="/usr/bin:/bin"), venv)
    done = subprocess.run([sys.executable, "-c", "import shutil; print(shutil.which('sacct'))"],
                          capture_output=True, text=True, env=env)
    assert done.stdout.strip() == "None"
    assert all(env[name] == smoke.REFUSED for name in ("HTTPS_PROXY", "https_proxy"))


PROJECT = [("sgpu-0.1.0", tarfile.DIRTYPE, ""),
           ("sgpu-0.1.0/pyproject.toml", tarfile.REGTYPE, "[project]\n"),
           ("sgpu-0.1.0/src/sgpu/__init__.py", tarfile.REGTYPE, "")]


def _sdist(path: pathlib.Path, members) -> pathlib.Path:
    """A .tar.gz at ``path`` holding ``members``: the name, the type and the text or link
    target of each."""
    with tarfile.open(path, "w:gz") as archive:
        for name, kind, value in members:
            info = tarfile.TarInfo(name)
            info.type = kind
            info.mode = 0o755 if kind == tarfile.DIRTYPE else 0o644
            if kind == tarfile.REGTYPE:
                data = value.encode()
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            else:
                info.linkname = value
                archive.addfile(info)
    return path


def _build_1_2(argv: list[str], env: dict, cwd: str, stdout_only: bool = False) -> str:
    """python -m build as build 1.2 runs it, which builds only from a source directory; the
    wheel it writes holds the pyproject.toml it was built from."""
    assert argv[1:4] == ["-m", "build", "--wheel"], argv
    source = pathlib.Path(argv[-1])
    if not source.is_dir():
        raise SystemExit("FAIL: ERROR Source %s is not a directory" % source)
    wheels = pathlib.Path(argv[argv.index("--outdir") + 1])
    wheels.mkdir(parents=True, exist_ok=True)
    (wheels / "sgpu-0.1.0-py3-none-any.whl").write_text((source / "pyproject.toml").read_text())
    return ""


def test_the_sdist_is_rebuilt_from_its_extracted_directory_as_build_1_2_needs(tmp_path,
                                                                             monkeypatch):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "sgpu-0.1.0-py3-none-any.whl").write_text("built\n")
    _sdist(dist / "sgpu-0.1.0.tar.gz", PROJECT)
    checked = []

    def check(label: str, requirement: str, extras: bool) -> None:
        checked.append((label, pathlib.Path(requirement.partition("[")[0]).read_text(), extras))

    monkeypatch.setattr(smoke, "run", _build_1_2)
    monkeypatch.setattr(smoke, "check", check)
    assert smoke.main(["smoke_install.py", str(dist)]) == 0
    assert checked == [("wheel", "built\n", False), ("wheel with extras", "built\n", True),
                       ("wheel built from the sdist", "[project]\n", False),
                       ("wheel built from the sdist, with extras", "[project]\n", True)]


FILTERS = "filter" in inspect.signature(tarfile.TarFile.extractall).parameters


class _Unfiltered(tarfile.TarFile):
    """A TarFile whose extractall takes no filter and trusts every member, as before PEP 706."""

    def extractall(self, path=".", members=None, *, numeric_owner=False):
        trusted = {"filter": "fully_trusted"} if FILTERS else {}
        super().extractall(path, members, numeric_owner=numeric_owner, **trusted)


SHAPES = pytest.mark.parametrize("filters", [True, False],
                                 ids=["filter parameter", "no filter parameter"])


def _extractall_shaped(monkeypatch, filters: bool) -> None:
    """The real extractall when it takes a filter, or one that takes none, as before PEP 706."""
    if filters and not FILTERS:
        pytest.skip("this Python's extractall takes no filter")
    if not filters:
        monkeypatch.setattr(smoke, "tarfile", types.SimpleNamespace(open=_Unfiltered.open))


@SHAPES
def test_an_sdist_of_files_and_directories_is_extracted_to_its_project(tmp_path, monkeypatch,
                                                                       filters):
    _extractall_shaped(monkeypatch, filters)
    project = smoke.unpacked(_sdist(tmp_path / "sgpu-0.1.0.tar.gz", PROJECT), tmp_path / "out")
    assert project == tmp_path / "out" / "sgpu-0.1.0"
    assert (project / "pyproject.toml").read_text() == "[project]\n"
    assert (project / "src" / "sgpu" / "__init__.py").is_file()


@pytest.mark.parametrize("name, kind, value", [
    ("{tmp}/escaped", tarfile.REGTYPE, "x"),
    ("../escaped", tarfile.REGTYPE, "x"),
    ("sgpu-0.1.0/../../escaped", tarfile.REGTYPE, "x"),
    ("sgpu-0.1.0/link", tarfile.SYMTYPE, "{tmp}/escaped"),
    ("sgpu-0.1.0/link", tarfile.SYMTYPE, "../../escaped"),
    ("sgpu-0.1.0/link", tarfile.SYMTYPE, "pyproject.toml"),
    ("sgpu-0.1.0/hard", tarfile.LNKTYPE, "{tmp}/escaped"),
    ("sgpu-0.1.0/fifo", tarfile.FIFOTYPE, ""),
    ("other-0.1.0/README", tarfile.REGTYPE, "x"),
], ids=["absolute path", "parent", "parent below the project", "link out by absolute path",
        "link out by parent", "link inside", "hard link out", "fifo", "second project"])
@SHAPES
def test_an_sdist_member_that_is_not_a_file_or_directory_inside_it_extracts_nothing(
        tmp_path, monkeypatch, name, kind, value, filters):
    _extractall_shaped(monkeypatch, filters)
    member = (name.format(tmp=tmp_path), kind, value.format(tmp=tmp_path))
    sdist = _sdist(tmp_path / "sgpu-0.1.0.tar.gz", PROJECT + [member])
    with tarfile.open(sdist) as archive:
        stray = archive.getmembers()[-1]
    assert (stray.name, stray.type) == member[:2], "the archive does not hold the member as written"
    assert not (stray.issym() or stray.islnk()) or stray.linkname == member[2]
    with pytest.raises(SystemExit, match=r"^FAIL: sgpu-0\.1\.0\.tar\.gz holds "):
        smoke.unpacked(sdist, tmp_path / "out")
    assert sorted(tmp_path.iterdir()) == [sdist], "it extracted before it refused"
