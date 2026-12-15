import os

import pytest

from sgpu import _legacy
from sgpu.scope import config as _scope_config
from sgpu.store import settings as _store_settings
from sgpu.sweep import email_user as _email_user
from sgpu.sweep import settings as _sweep_settings
from sgpu.view import settings as _view_settings
from tests import child_env
from tests.child_env import PROXY_VARIABLES, SLURM_COMMANDS
from tests.patching import patched_everywhere


def git_environment(home) -> dict[str, str]:
    """The whole environment of a real git run: PATH, ``home`` as HOME, no system or global
    configuration or attributes, and hooks off. Only the working directory or -C then selects
    the repository."""
    return {"PATH": os.environ["PATH"], "HOME": str(home), "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull, "GIT_ATTR_NOSYSTEM": "1", "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "core.hooksPath", "GIT_CONFIG_VALUE_0": os.devnull}


@pytest.fixture(autouse=True)
def isolated_site(tmp_path_factory, monkeypatch):
    """A test starts in an empty working directory, with configuration and data homes of its own.

    A tool's working-directory tier then finds nothing in the checkout or in the directory
    pytest was started from. Relative PYTHONPATH entries are made absolute first, so a child
    process still imports the code under test. A run inside the sgpu image starts as one on a
    host, without the container markers that make the sendmail transport look for its program.
    No inherited GIT_ variable reaches git: none names another repository, index, object store,
    template, configuration or hook. git reads no system configuration or attributes, and its
    global configuration is the test's own, with hooks off.
    """
    for name in list(os.environ):
        if name.startswith(("SGPU_", "GIT_")) or name in _email_user.CONTAINER_ENVS:
            monkeypatch.delenv(name)
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "data"))
    gitconfig = home / "gitconfig"
    gitconfig.write_text("[core]\n\thooksPath = %s\n" % os.devnull)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gitconfig))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_ATTR_NOSYSTEM", "1")
    pythonpath = os.environ.get("PYTHONPATH")
    if pythonpath:
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
            os.path.abspath(entry) for entry in pythonpath.split(os.pathsep)))
    work = home / "work"
    work.mkdir()
    monkeypatch.chdir(work)


@pytest.fixture(scope="session")
def child_stubs(tmp_path_factory):
    return child_env.write_stubs(tmp_path_factory.mktemp("child-stubs"))


@pytest.fixture(autouse=True)
def stubbed_children(child_stubs, monkeypatch):
    """A child process of a test finds the stubs of tests.child_env first on PATH, whatever
    started it; a test whose children ran one fails, naming it."""
    child_env.taken(child_stubs)
    monkeypatch.setenv(child_env.FOLDER_VARIABLE, str(child_stubs))
    monkeypatch.setenv("PATH", child_env.first_on_path(os.environ.get("PATH", ""), child_stubs))
    yield
    ran = child_env.taken(child_stubs)
    assert not ran, "a child process of this test ran %s, which the stubs refused" % ran


@pytest.fixture(autouse=True)
def no_real_slurm(monkeypatch):
    """Fail a test that would run a real Slurm command; tests fake Slurm at its boundary."""
    import subprocess

    def refuse(argv):
        if isinstance(argv, (list, tuple)) and argv:
            name = os.path.basename(str(argv[0]))
            if name in SLURM_COMMANDS:
                raise AssertionError("a test ran the real %s command" % name)

    real_run = subprocess.run

    def guarded_run(*args, **kwargs):
        refuse(args[0] if args else kwargs.get("args"))
        return real_run(*args, **kwargs)

    class GuardedPopen(subprocess.Popen):
        def __init__(self, args, *rest, **kwargs):
            refuse(args)
            super().__init__(args, *rest, **kwargs)

    with patched_everywhere(monkeypatch, (subprocess, "run", guarded_run),
                            (subprocess, "Popen", GuardedPopen)):
        yield


@pytest.fixture(autouse=True)
def no_repo_config(monkeypatch):
    monkeypatch.delenv("SGPU_SWEEP_HEALTH_CONFIG", raising=False)
    _sweep_settings._CONFIG_CACHE.clear()
    with patched_everywhere(monkeypatch, (_scope_config, "_repo_root", lambda: None),
                            (_sweep_settings, "repo_root", lambda: None),
                            (_view_settings, "repo_root", lambda: None),
                            (_store_settings, "repo_root", lambda: None)):
        yield


@pytest.fixture
def no_proxy(monkeypatch):
    """Requests go straight to their host, never through a proxy the environment or system names."""
    for name in PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, "*")


@pytest.fixture(autouse=True)
def no_legacy_env(monkeypatch):
    for table in (_legacy.SCOPE, _legacy.SWEEP, _legacy.VIEW):
        for old in table:
            monkeypatch.delenv(old, raising=False)
