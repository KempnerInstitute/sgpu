import pathlib
import subprocess

import pytest

from sgpu.scope import config
from tests import child_env

REPO = pathlib.Path(__file__).resolve().parents[1]
TOOLS = ("sweep", "store")
LAYOUTS = [
    (),
    ("configfiles/scope.toml",),
    ("configfiles/scope.toml", "configfiles/scope.local.toml"),
    ("configfiles/scope.toml", "scope.local.toml", "scope.toml"),
    ("scope.local.toml", "scope.toml"),
    ("scope.toml",),
]
RECORDER = '#!/bin/bash\nprintf "%s\\0" "$@" > "$SGPU_TEST_RECORD"\n'


def _fake_root(tmp_path: pathlib.Path, tool: str, files=()) -> pathlib.Path:
    root = tmp_path / "root"
    (root / "bin" / tool).mkdir(parents=True)
    (root / "bin" / tool / "env.sh").write_text((REPO / "bin" / tool / "env.sh").read_text())
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    return root


def _sourced(tmp_path: pathlib.Path, root: pathlib.Path, tool: str, **env) -> tuple[str, str]:
    """``(the variable after sourcing env.sh, the value the sgpu it calls was given)``."""
    seen = tmp_path / "seen"
    shim = tmp_path / "sgpu"
    shim.write_text('#!/bin/bash\necho "${SGPU_SCOPE_CONFIG-unset}" > "%s"\n' % seen)
    shim.chmod(0o755)
    done = subprocess.run(
        ["bash", "-c", 'set -u; . "%s/bin/%s/env.sh" >/dev/null || exit 1;'
         ' echo "${SGPU_SCOPE_CONFIG-unset}"' % (root, tool)],
        capture_output=True, text=True, cwd=str(tmp_path),
        env=child_env.environment({}, PATH="/usr/bin:/bin", HOME=str(tmp_path),
                                  SGPU_CMD=str(shim), searched=("SGPU_SCOPE_CONFIG",), **env))
    assert done.returncode == 0, done.stderr
    return done.stdout.strip(), seen.read_text().strip()


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("files", LAYOUTS)
def test_a_wrapper_names_the_scope_file_the_checkout_search_would_find(tmp_path, monkeypatch,
                                                                       tool, files):
    root = _fake_root(tmp_path, tool, files)
    monkeypatch.setattr(config, "_repo_root", lambda: root)
    found = config.resolve_config_path(env={"XDG_CONFIG_HOME": str(tmp_path / "xdg")})
    expected = str(found) if found.exists() else "unset"
    assert _sourced(tmp_path, root, tool) == (expected, expected)


@pytest.mark.parametrize("tool", TOOLS)
def test_a_wrapper_keeps_the_scope_file_the_operator_named(tmp_path, tool):
    root = _fake_root(tmp_path, tool, ("configfiles/scope.local.toml",))
    assert _sourced(tmp_path, root, tool, SGPU_SCOPE_CONFIG="/by/hand.toml") == (
        "/by/hand.toml", "/by/hand.toml")


@pytest.mark.parametrize("tool", TOOLS)
def test_an_empty_variable_counts_as_unset(tmp_path, tool):
    root = _fake_root(tmp_path, tool, ("configfiles/scope.toml",))
    expected = str(root / "configfiles" / "scope.toml")
    assert _sourced(tmp_path, root, tool, SGPU_SCOPE_CONFIG="") == (expected, expected)


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("name", ["configfiles/scope.local.toml", "scope.toml"])
def test_a_deployment_hands_the_image_the_scope_file_the_wrapper_chose(tmp_path, tool, name):
    root = _fake_root(tmp_path, tool, (name, "DEPLOYED", ".deploy.lock", "container/sgpu.sif"))
    wrapper = root / "container" / "sgpu-container"
    wrapper.write_text((REPO / "container" / "sgpu-container").read_text())
    wrapper.chmod(0o755)
    runtime = tmp_path / "runtime"
    runtime.write_text(RECORDER)
    runtime.chmod(0o755)
    record = tmp_path / "argv"
    done = subprocess.run(
        ["bash", "-c", 'set -u; . "%s/bin/%s/env.sh" >/dev/null || exit 1; "${%s[@]}" config'
         % (root, tool, tool.upper())],
        capture_output=True, text=True, cwd=str(tmp_path),
        env=child_env.environment(
            {}, searched=("SGPU_SCOPE_CONFIG",), PATH="/usr/bin:/bin", HOME=str(tmp_path),
            SGPU_CONTAINER_RUNTIME=str(runtime),
            SGPU_TEST_RECORD=str(record), SLURM_CONF=str(tmp_path / "no-slurm" / "slurm.conf"),
            JOBSTATS_DIR=str(tmp_path / "no-jobstats")))
    assert done.returncode == 0, done.stderr
    argv = record.read_bytes().decode().split("\0")[:-1]
    given = [argv[i + 1] for i, flag in enumerate(argv[:-1]) if flag == "--env"]
    binds = [bind for i, flag in enumerate(argv[:-1]) if flag == "--bind"
             for bind in argv[i + 1].split(",")]
    assert "SGPU_SCOPE_CONFIG=%s" % (root / name) in given, given
    assert str(root) in binds, binds
    assert argv[-2:] == [tool, "config"]
