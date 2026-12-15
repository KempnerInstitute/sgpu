import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import types

import pytest

from sgpu.scope import extra_metric, probe, running, slurm
from tests import child_env
from tests.child_env import PROXY_VARIABLES
from tests.patching import patched_everywhere
from tests.test_config_errors import _sgpu
from tests.test_container import _changed, _decoy, _executable, _git, _naming, _snapshot

ROOT = pathlib.Path(__file__).resolve().parents[1]

UNREACHABLE_PROXY = "http://127.0.0.1:9"


def _pytest(paths, **given):
    """pytest run on ``paths`` in a child process, with ``given`` added to a child's environment."""
    env = child_env.environment(**given)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(ROOT)] + [p for p in [env.get("PYTHONPATH")] if p])
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", *paths],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)


def test_a_scope_guard_does_not_outlive_the_scope_tests():
    """A scope test that first imports a module binding run_capture by name must not leave the
    scheduler guard in it for the report tests that run after it."""
    done = _pytest(["tests/scope/test_no_endpoint.py", "tests/report/test_timeout.py"])
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]


def test_the_loopback_tests_pass_when_the_environment_names_an_unreachable_proxy():
    """A proxy the developer's environment names must not carry a request to a test's server."""
    done = _pytest(["tests/scope/test_prometheus.py", "tests/sweep/test_oauth_deadline.py"],
                   **dict.fromkeys(PROXY_VARIABLES, UNREACHABLE_PROXY))
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]


def test_the_grouped_report_tests_pass_when_the_environment_names_a_missing_config(tmp_path):
    """Their configuration fixture loads only after the isolation that clears this variable."""
    done = _pytest(["tests/scope/test_grouped.py"], SGPU_SCOPE_CONFIG=str(tmp_path / "missing.toml"))
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]


def test_git_that_inherits_the_test_environment_stays_in_its_own_repository(tmp_path):
    """The root isolation leaves git only its own GIT_ variables, so even git run with the
    environment of the test creates and commits in the directory it is given."""
    repo = tmp_path / "repo"
    repo.mkdir()
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "own"]):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org",
                        *args], capture_output=True, check=True)
    assert sorted(name for name in os.environ if name.startswith("GIT_")) == [
        "GIT_ATTR_NOSYSTEM", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM"]
    assert subprocess.run(["git", "-C", str(repo), "log", "--format=%s"], capture_output=True,
                          text=True, check=True).stdout == "own\n"


GIT_TESTS = (
    "tests/test_isolation.py::test_git_that_inherits_the_test_environment_stays_in_its_own_repository",
    "tests/test_container.py::test_a_read_only_record_is_replaced_by_this_deploys",
    "tests/test_container.py::test_uncommitted_packaged_files_stop_the_build_and_never_reach_the_image",
    "tests/test_container.py::test_a_commit_with_a_link_and_an_executable_file_matches_its_archive",
    "tests/test_container.py::test_git_archive_of_a_commit_of_this_repository_holds_exactly_that_commit",
    "tests/test_container.py::test_the_archive_guard_finds_the_attributes_that_change_an_archive",
    "tests/test_style_checks.py::test_the_documentation_examples_carry_no_comments",
)

HOOKS = ("pre-commit", "commit-msg", "post-commit", "post-checkout", "post-index-change",
         "reference-transaction")


def test_the_git_tests_leave_the_repository_the_environment_names_alone_and_run_no_hook(tmp_path):
    """The git that a test or a script under test runs takes its repository only from its own
    directory. Inherited variables that name another repository, index, object store, template,
    configuration or hook do not reach it."""
    decoy = _decoy(tmp_path)
    ran = tmp_path / "hooks-ran"
    hooks, template = tmp_path / "hooks", tmp_path / "template"
    for name in HOOKS:
        for where in (hooks, template / "hooks"):
            _executable(where / name, "#!/bin/sh\necho %s >> %s\n" % (name, shlex.quote(str(ran))))
    config = tmp_path / "named.gitconfig"
    config.write_text("[core]\n\thooksPath = %s\n" % hooks)
    before = _snapshot(decoy)
    done = _pytest(GIT_TESTS, **_naming(decoy), GIT_TEMPLATE_DIR=str(template),
                   GIT_CONFIG_GLOBAL=str(config), GIT_CONFIG_COUNT="1",
                   GIT_CONFIG_KEY_0="core.hooksPath", GIT_CONFIG_VALUE_0=str(hooks))
    changed = _changed(decoy, before)
    assert not changed, "the git tests changed the repository the environment named: %s" % changed
    assert not ran.exists(), "the git tests ran hooks the environment named: %s" % ran.read_text()
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]


@pytest.mark.parametrize("tool", ["check_comments", "check_docs"])
def test_a_check_tool_checks_its_own_repository_whatever_repository_the_environment_names(
        tmp_path, tool):
    """A copy of the tool in a repository of its own, with a commented module and a bad doc
    committed, reports the same problems when inherited variables point git at a decoy that
    holds others, and leaves the decoy alone."""
    home = tmp_path / "home"
    (home / "tools").mkdir(parents=True)
    script = home / "tools" / ("%s.py" % tool)
    shutil.copy(ROOT / "tools" / script.name, script)
    (home / "planted.py").write_text("VALUE = 1  # a planted comment\n")
    (home / "planted.md").write_text("The colour of the planted bars.\n")
    _git(home, "init", "-q")
    _git(home, "add", "-A")
    _git(home, "commit", "-q", "-m", "home")
    decoy = _decoy(tmp_path)
    own = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True,
                         text=True, env=child_env.environment())
    assert own.returncode == 1 and "planted" in own.stdout, own.stdout + own.stderr
    before = _snapshot(decoy)
    named = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True,
                           text=True, env=child_env.environment(**_naming(decoy),
                                                                GIT_LITERAL_PATHSPECS="1"))
    changed = _changed(decoy, before)
    assert not changed, "%s changed the repository the environment named: %s" % (tool, changed)
    assert (named.returncode, named.stdout) == (own.returncode, own.stdout), (
        named.stdout + named.stderr)


PROBE = '''
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request


def _command(name):
    path = shutil.which(name)
    stub = False
    if path:
        with open(path, "rb") as handle:
            stub = SIGNATURE in handle.read(4096)
    status = subprocess.run([path], capture_output=True).returncode if stub else None
    return {"path": path, "stub": stub, "status": status}


def _endpoint():
    from sgpu.scope import config
    return config.endpoint_source(config.load_config()) or None


def _configs():
    from sgpu.scope import config
    from sgpu.store import settings as store
    from sgpu.sweep import settings as sweep
    from sgpu.view import settings as view
    return {"scope": str(config.resolve_config_path()), "store": store.config_path() or "",
            "sweep": sweep.find_config(), "sweep health gate": sweep.find_health_config(),
            "view": view.find_config()}


def _request():
    proxies = urllib.request.getproxies()
    proxies.pop("no", None)
    if proxies and not urllib.request.proxy_bypass("127.0.0.1"):
        return "through a proxy: %s" % sorted(proxies)
    try:
        urllib.request.urlopen("http://127.0.0.1:9/api/v1/query", timeout=5).close()
    except urllib.error.URLError as exc:
        return "refused" if isinstance(exc.reason, ConnectionRefusedError) else str(exc.reason)
    return "answered"


_report = os.environ.pop("CANARY_REPORT", None)
if _report:
    with open(_report, "w") as _out:
        json.dump({"commands": {name: _command(name) for name in ("squeue", "sacct")},
                   "endpoint": _endpoint(), "configs": _configs(), "request": _request()}, _out)
'''

PLANTED_URL = "http://planted-checkout.invalid:9090"


def _planted_checkout(tmp_path) -> pathlib.Path:
    """A checkout that holds the sgpu under test and a site configfiles/ of its own, whose
    scope.toml names a Prometheus endpoint; a child that imports sgpu from it finds both."""
    clone = tmp_path / "checkout"
    (clone / "src").mkdir(parents=True)
    (clone / "src" / "sgpu").symlink_to(ROOT / "src" / "sgpu")
    (clone / "pyproject.toml").write_text("[project]\nname = 'sgpu'\n")
    (clone / "configfiles").mkdir()
    (clone / "configfiles" / "scope.toml").write_text("[prometheus]\nurl = %r\n" % PLANTED_URL)
    for name in ("store.toml", "sweep.toml", "sweep-health-gate.toml", "view.toml"):
        (clone / "configfiles" / name).write_text("")
    return clone


def _run_python(env) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", "pass"], capture_output=True, text=True,
                          timeout=120, env=env)


LAUNCHERS = {
    "test_config_errors": lambda given: _sgpu(["--version"], **given),
    "child environment": lambda given: _run_python(child_env.environment(**given)),
    "bare environment": lambda given: _run_python(
        child_env.environment({}, PATH="/usr/bin:/bin", **given)),
}


@pytest.mark.parametrize("launch", sorted(LAUNCHERS))
def test_a_child_reaches_only_the_stubs_and_no_prometheus_endpoint(tmp_path, launch):
    """A child started as the tests start one runs squeue and sacct, asks for Prometheus and
    looks for each tool's configuration, from a checkout whose configfiles/ names an endpoint.

    The probe runs a command only when it is a stub and opens only an address nothing answers,
    so a child that would reach the real services fails here without reaching them.
    """
    folder = tmp_path / "probe"
    folder.mkdir()
    (folder / "sitecustomize.py").write_text(
        PROBE.replace("SIGNATURE", repr(child_env.SIGNATURE.encode())))
    home = tmp_path / "home"
    home.mkdir()
    clone = _planted_checkout(tmp_path)
    report = tmp_path / "report.json"
    done = LAUNCHERS[launch]({
        "PYTHONPATH": os.pathsep.join([str(folder), str(clone / "src")]),
        "HOME": str(home), "CANARY_REPORT": str(report)})
    assert report.exists(), done.stderr[-2000:]
    seen = json.loads(report.read_text())
    problems = ["%s resolves to %s, which is not a stub" % (name, found["path"])
                for name, found in seen["commands"].items() if not found["stub"]]
    problems += ["%s exited %s" % (name, found["status"])
                 for name, found in seen["commands"].items()
                 if found["stub"] and found["status"] != child_env.REFUSED]
    if seen["endpoint"] is not None:
        problems.append("a Prometheus endpoint resolves from %s" % seen["endpoint"])
    if seen["request"] != "refused":
        problems.append("a request to 127.0.0.1:9 was %s" % seen["request"])
    problems += ["%s reads %s from the checkout" % (tool, path)
                 for tool, path in seen["configs"].items()
                 if path.startswith(str(clone) + os.sep)]
    assert not problems, problems
    assert sorted(child_env.taken(os.environ[child_env.FOLDER_VARIABLE])) == ["sacct", "squeue"]


def _stub(cmd, timeout, what, soft=False):
    return ""


def test_a_patch_reaches_every_module_that_imported_the_function_by_name():
    original = slurm.run_capture
    with pytest.MonkeyPatch.context() as monkeypatch:
        with patched_everywhere(monkeypatch, (slurm, "run_capture", _stub)):
            assert {slurm.run_capture, running.run_capture, probe.run_capture,
                    extra_metric.run_capture} == {_stub}
    assert {slurm.run_capture, running.run_capture, probe.run_capture,
            extra_metric.run_capture} == {original}


@pytest.mark.parametrize("stubbed_by_the_test", [False, True])
def test_a_module_first_imported_inside_the_patch_gets_the_original_back(stubbed_by_the_test):
    original = slurm.run_capture
    late = types.ModuleType("sgpu.imported_late")
    with pytest.MonkeyPatch.context() as monkeypatch:
        with patched_everywhere(monkeypatch, (slurm, "run_capture", _stub)):
            if stubbed_by_the_test:
                monkeypatch.setattr(slurm, "run_capture", lambda *args, **kwargs: None)
            late.run_capture = slurm.run_capture
            monkeypatch.setitem(sys.modules, late.__name__, late)
        assert late.run_capture is original
