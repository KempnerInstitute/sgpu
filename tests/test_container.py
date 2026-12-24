import ast
import hashlib
import io
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import tarfile
import time

import pytest

from tests import child_env
from tests.conftest import git_environment

ROOT = pathlib.Path(__file__).resolve().parents[1]

WRAPPER = ROOT / "container" / "sgpu-container"

ENTRY_POINT = "/usr/local/bin/sgpu"

IMAGE_PROGRAMS = (ENTRY_POINT, "/usr/local/bin/python3")

RECORDER = ('#!/bin/bash\nprintf "%s\\0" "$@" > "$SGPU_TEST_RECORD"\n'
            'for name in $(compgen -e); do printf "%s=%s\\0" "$name" "${!name}"; done'
            ' > "$SGPU_TEST_RECORD.env"\n')

CONFIGS = ("SGPU_SCOPE_CONFIG", "SGPU_STORE_CONFIG", "SGPU_SWEEP_CONFIG", "SGPU_VIEW_CONFIG",
           "SGPU_SWEEP_HEALTH_CONFIG")


class Invocation:
    """What the wrapper handed the container runtime."""

    def __init__(self, argv: list[str], environ: dict[str, str]):
        assert argv[0] == "exec", argv
        self.environ = environ
        self.binds: list[str] = []
        self.env: dict[str, str] = {}
        rest = argv[1:]
        while rest and rest[0] in ("--bind", "--env"):
            flag, value, rest = rest[0], rest[1], rest[2:]
            if flag == "--bind":
                self.binds += value.split(",")
            else:
                name, _, setting = value.partition("=")
                self.env[name] = setting
        self.image, self.command = rest[0], rest[1:]

    def mounts(self) -> list[tuple[str, str]]:
        return [(spec.split(":")[0], (spec.split(":") + [spec])[1]) for spec in self.binds]

    def sees(self, path) -> bool:
        """Whether the host's ``path`` is visible at the same path inside the container."""
        path = str(path)
        return any(source == target and (path == target or path.startswith(target + "/"))
                   for source, target in self.mounts())


@pytest.fixture
def site(tmp_path):
    root = tmp_path / "site"
    (root / "configfiles").mkdir(parents=True)
    for name in ("scope.toml", "store.toml", "sweep.toml", "view.toml"):
        (root / "configfiles" / name).write_text("")
    return root


def _wrap(tmp_path, site, args=(), cwd=None, first=(), *, program=WRAPPER, **env) -> Invocation:
    image = tmp_path / "sgpu.sif"
    image.write_text("")
    runtime = tmp_path / "runtime"
    runtime.write_text(RECORDER)
    runtime.chmod(0o755)
    record = tmp_path / "argv"
    settings = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "SGPU_SITE": str(site),
                "SGPU_SIF": str(image), "SGPU_CONTAINER_RUNTIME": str(runtime),
                "SGPU_TEST_RECORD": str(record),
                "SLURM_CONF": str(tmp_path / "no-slurm" / "slurm.conf"),
                "JOBSTATS_DIR": str(tmp_path / "no-jobstats")}
    settings.update(env)
    done = subprocess.run(["bash", str(program), *args],
                          env=child_env.environment({}, first=first,
                                                    searched=tuple(child_env.CONFIG_FILES),
                                                    **settings),
                          cwd=str(cwd or tmp_path), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return _recorded(record)


def _recorded(record: pathlib.Path) -> Invocation:
    """The arguments and the environment the fake runtime was last started with."""
    settings = record.with_name(record.name + ".env").read_bytes().decode().split("\0")[:-1]
    return Invocation(record.read_bytes().decode().split("\0")[:-1],
                      {name: value for name, _, value in (s.partition("=") for s in settings)})


def _file(path: pathlib.Path) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    return path


def test_a_joined_scope_link_forwards_the_same_command(tmp_path, site):
    wrapper = tmp_path / "sgpu-container"
    shutil.copy2(WRAPPER, wrapper)
    link = tmp_path / "sgpu-scope"
    link.symlink_to(wrapper)
    direct = _wrap(tmp_path, site, ["scope", "finished", "-D", "1"], program=wrapper)
    joined = _wrap(tmp_path, site, ["finished", "-D", "1"], program=link)
    assert joined.command == direct.command == [ENTRY_POINT, "scope", "finished", "-D", "1"]


def test_a_joined_link_elsewhere_finds_the_default_image_and_site(tmp_path, site):
    container = site / "container"
    container.mkdir()
    wrapper = container / "sgpu-container"
    shutil.copy2(WRAPPER, wrapper)
    image = _file(container / "sgpu.sif")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    link = elsewhere / "sgpu-sweep"
    link.symlink_to(wrapper)
    direct = _wrap(tmp_path, site, ["sweep", "config"], program=wrapper,
                   SGPU_SIF="", SGPU_SITE="")
    joined = _wrap(tmp_path, site, ["config"], program=link, SGPU_SIF="", SGPU_SITE="")
    assert joined.image == direct.image == str(image)
    assert joined.binds == direct.binds
    assert joined.env == direct.env
    assert joined.command == direct.command == [ENTRY_POINT, "sweep", "config"]


def test_a_link_that_does_not_resolve_runs_nothing(tmp_path, site):
    wrapper = tmp_path / "sgpu-container"
    shutil.copy2(WRAPPER, wrapper)
    link = tmp_path / "sgpu-scope"
    link.symlink_to(wrapper)
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "readlink").write_text("#!/bin/sh\nexit 1\n")
    (stubs / "readlink").chmod(0o755)
    record = tmp_path / "argv"
    done = subprocess.run(["bash", str(link), "finished"],
                          env=child_env.environment({}, first=[stubs],
                                                    searched=tuple(child_env.CONFIG_FILES),
                                                    PATH="/usr/bin:/bin", HOME=str(tmp_path),
                                                    SGPU_SITE=str(site),
                                                    SGPU_CONTAINER_RUNTIME=str(tmp_path / "runtime"),
                                                    SGPU_TEST_RECORD=str(record)),
                          cwd=str(tmp_path), capture_output=True, text=True)
    assert done.returncode == 1
    assert "sgpu-container: could not resolve the link %s, and nothing runs" % link in done.stderr
    assert not record.exists()


def test_the_wrapper_name_keeps_arguments_unchanged(tmp_path, site):
    args = ["scope", "finished", "-D", "1"]
    run = _wrap(tmp_path, site, args)
    assert run.command == [ENTRY_POINT, *args]


def test_the_site_files_fill_every_variable_that_is_unset(tmp_path, site):
    _file(site / "configfiles" / "scope.local.toml")
    run = _wrap(tmp_path, site, args=["sweep", "config"])
    files = site / "configfiles"
    assert run.env["SGPU_SCOPE_CONFIG"] == str(files / "scope.local.toml")
    assert run.env["SGPU_STORE_CONFIG"] == str(files / "store.toml")
    assert run.env["SGPU_SWEEP_CONFIG"] == str(files / "sweep.toml")
    assert run.env["SGPU_VIEW_CONFIG"] == str(files / "view.toml")
    assert "SGPU_SWEEP_HEALTH_CONFIG" not in run.env
    assert run.sees(files / "sweep.toml")
    assert run.command == [ENTRY_POINT, "sweep", "config"]


def test_scope_falls_back_to_scope_toml_and_an_empty_variable_counts_as_unset(tmp_path, site):
    run = _wrap(tmp_path, site, SGPU_SCOPE_CONFIG="")
    assert run.env["SGPU_SCOPE_CONFIG"] == str(site / "configfiles" / "scope.toml")


@pytest.mark.parametrize("name", CONFIGS)
def test_an_explicit_file_is_kept_and_reachable(tmp_path, site, name):
    chosen = _file(tmp_path / "isolated" / "chosen.toml")
    run = _wrap(tmp_path, site, **{name: str(chosen)})
    assert run.env[name] == str(chosen)
    assert run.sees(chosen)
    assert run.sees(chosen.parent / "sweep-health-gate.toml"), "and the files beside it"
    for other in set(CONFIGS) - {name, "SGPU_SWEEP_HEALTH_CONFIG"}:
        assert run.env[other].startswith(str(site / "configfiles")), other


def test_a_relative_file_is_passed_as_an_absolute_path(tmp_path, site):
    work = tmp_path / "work"
    chosen = _file(work / "conf" / "sweep.toml")
    run = _wrap(tmp_path, site, cwd=work, SGPU_SWEEP_CONFIG="conf/sweep.toml")
    assert run.env["SGPU_SWEEP_CONFIG"] == str(chosen)
    assert run.sees(chosen)


@pytest.mark.parametrize("how", ["named", "found in the site"])
def test_a_linked_file_brings_the_directory_it_points_into(tmp_path, site, how):
    target = _file(tmp_path / "real" / "store.toml")
    if how == "named":
        link = tmp_path / "links" / "store.toml"
        link.parent.mkdir()
        named = {"SGPU_STORE_CONFIG": str(link)}
    else:
        link = site / "configfiles" / "store.toml"
        link.unlink()
        named = {}
    link.symlink_to(target)
    run = _wrap(tmp_path, site, **named)
    assert run.env["SGPU_STORE_CONFIG"] == str(link)
    assert run.sees(link) and run.sees(target)


def test_a_missing_explicit_file_is_left_for_sgpu_to_refuse(tmp_path, site):
    missing = tmp_path / "absent" / "view.toml"
    run = _wrap(tmp_path, site, SGPU_VIEW_CONFIG=str(missing))
    assert run.env["SGPU_VIEW_CONFIG"] == str(missing)


@pytest.mark.parametrize("flags", [["--config", "{}"], ["-c", "{}"], ["--config={}"], ["-c{}"]])
def test_a_file_named_on_the_command_line_is_reachable(tmp_path, site, flags):
    stage = _file(tmp_path / "stage" / "sweep-enforce.toml")
    args = ["sweep", "run"] + [flag.format(stage) for flag in flags] + ["--kill", "dry-run"]
    run = _wrap(tmp_path, site, args=args)
    assert run.sees(stage)
    assert run.command == [ENTRY_POINT] + args


@pytest.mark.skipif(not os.path.isfile("/usr/bin/env"), reason="needs /usr/bin/env")
def test_a_file_in_a_system_directory_is_bound_without_its_directory(tmp_path, site):
    run = _wrap(tmp_path, site, SGPU_SWEEP_HEALTH_CONFIG="/usr/bin/env")
    assert "/usr/bin/env" in run.binds
    assert "/usr/bin" not in run.binds


IMAGE_SYSTEM_DIRECTORIES = ("/", "/etc", "/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/ssl",
                            "/etc/ssl/certs")


def _system_directories_replaced(run: Invocation) -> list[str]:
    return [target for _source, target in run.mounts() if target in IMAGE_SYSTEM_DIRECTORIES]


@pytest.mark.parametrize("conf", ["/etc/slurm.conf", "/etc/hosts"])
def test_a_slurm_conf_directly_in_etc_is_bound_alone(tmp_path, site, conf):
    run = _wrap(tmp_path, site, SLURM_CONF=conf)
    assert _system_directories_replaced(run) == [], "the image's CA bundle would be hidden"
    assert run.sees(conf) == os.path.exists(conf)
    assert run.env["REQUESTS_CA_BUNDLE"] == "/etc/ssl/certs/ca-certificates.crt"


@pytest.mark.parametrize("target", ["/etc/hosts", "/etc/sgpu-test-absent-slurm.conf"])
def test_a_slurm_conf_link_into_etc_brings_the_file_it_points_to_alone(tmp_path, site, target):
    link = tmp_path / "slurm" / "slurm.conf"
    link.parent.mkdir()
    link.symlink_to(target)
    run = _wrap(tmp_path, site, SLURM_CONF=str(link))
    assert _system_directories_replaced(run) == []
    assert run.sees(link.parent / "nodes.conf"), "the files beside the link are bound"
    assert run.sees(target) == os.path.exists(target)


def test_with_no_slurm_conf_named_a_configless_host_uses_the_sackd_copy(tmp_path, site):
    run = _wrap(tmp_path, site, SLURM_CONF="")
    if os.path.exists("/etc/slurm/slurm.conf") or not os.path.exists("/run/slurm/conf/slurm.conf"):
        assert run.environ.get("SLURM_CONF", "") == ""
        return
    assert run.environ["SLURM_CONF"] == "/run/slurm/conf/slurm.conf"
    assert run.sees("/run/slurm/conf/topology.conf")


def test_a_slurm_conf_in_its_own_directory_brings_the_files_beside_it(tmp_path, site):
    conf = _file(tmp_path / "etc" / "slurm" / "slurm.conf")
    run = _wrap(tmp_path, site, SLURM_CONF=str(conf))
    assert (str(conf.parent), str(conf.parent)) in run.mounts()


def _a_file_two_levels_below(directory: str) -> pathlib.Path | None:
    try:
        return next((path for path in sorted(pathlib.Path(directory).glob("*/*"))
                     if path.is_file()), None)
    except OSError:
        return None


@pytest.mark.parametrize("directory", ["/lib", "/lib64", "/etc/ssl"])
def test_a_file_below_a_library_or_certificate_directory_is_bound_alone(tmp_path, site,
                                                                         directory):
    found = _a_file_two_levels_below(directory)
    if found is None:
        pytest.skip("no file two levels below %s on this host" % directory)
    run = _wrap(tmp_path, site, SGPU_SWEEP_HEALTH_CONFIG=str(found))
    assert str(found) in run.binds
    assert str(found.parent) not in [target for _source, target in run.mounts()]
    assert _system_directories_replaced(run) == []


JOBSTATS_CONFIG = 'PROM_SERVER = "http://prometheus.example.org:9090"\nSAMPLING_PERIOD = 30\n'


def _jobstats(directory: pathlib.Path) -> pathlib.Path:
    directory.mkdir(parents=True)
    command = directory / "jobstats"
    command.write_text("#!/bin/sh\n")
    command.chmod(0o755)
    (directory / "config.py").write_text(JOBSTATS_CONFIG)
    return directory


def test_the_kempner_profile_reads_its_jobstats_config_inside_the_container(tmp_path, site):
    from sgpu.scope import config

    profile = ROOT / "examples" / "kempner-fas" / "scope.toml"
    named = config.read_toml(profile)["prometheus"]["site_prom_config_path"]
    jobstats = _jobstats(tmp_path / "host" / named.strip("/"))
    run = _wrap(tmp_path, site, first=[jobstats], JOBSTATS_DIR="")

    assert run.sees(jobstats / "config.py")
    assert not run.sees(jobstats / "python3"), "the image's own files there stay visible"
    assert (str(jobstats), "/opt/site-bin") in run.mounts()
    path = run.env["PATH"].split(":")
    assert path.index("/opt/site-bin") == len(path) - 1, "a program there shadows the image's"
    assert _resolve(run, "jobstats") == str(jobstats / "jobstats")

    copy = tmp_path / "scope.toml"
    copy.write_text(profile.read_text().replace('"%s"' % named, '"%s"' % jobstats))
    url, _period = config.resolve_prometheus(config.load_config(str(copy)))
    assert url == "http://prometheus.example.org:9090"


def test_a_jobstats_directory_given_by_name_is_bound_the_same_way(tmp_path, site):
    jobstats = _jobstats(tmp_path / "opt" / "jobstats")
    run = _wrap(tmp_path, site, cwd=tmp_path / "opt", JOBSTATS_DIR="jobstats")
    assert run.sees(jobstats / "config.py")
    assert (str(jobstats), "/opt/site-bin") in run.mounts()


def _resolve(run: Invocation, command: str) -> str | None:
    """The program the container runs for ``command``: the host file that the binding covering
    it supplies, or else the image's own, searched along the wrapper's PATH for a bare name."""
    paths = [command] if "/" in command else [
        directory + "/" + command for directory in run.env["PATH"].split(":")]
    for path in paths:
        covering = [(source, target) for source, target in run.mounts()
                    if path == target or path.startswith(target + "/")]
        if not covering:
            if path in IMAGE_PROGRAMS:
                return path
            continue
        source, target = max(covering, key=lambda mount: len(mount[1]))
        host = source + path[len(target):]
        if os.path.isfile(host) and os.access(host, os.X_OK):
            return host
    return None


def test_a_host_sgpu_beside_jobstats_never_runs_in_place_of_the_image(tmp_path, site):
    definition = (ROOT / "container" / "sgpu.def").read_text()
    assert re.search(r"^From: python:\S+$", definition, re.M), (
        "the entry point is where pip installs it on the official Python image")
    jobstats = _jobstats(tmp_path / "host" / "bin")
    for name in ("sgpu", "python3"):
        _executable(jobstats / name, "#!/bin/sh\necho host\n")
    run = _wrap(tmp_path, site, args=["sweep", "run"], JOBSTATS_DIR=str(jobstats))
    assert (str(jobstats), "/opt/site-bin") in run.mounts()
    assert _resolve(run, run.command[0]) == ENTRY_POINT
    assert run.command[1:] == ["sweep", "run"]
    assert _resolve(run, "sgpu") == ENTRY_POINT
    assert _resolve(run, "python3") == "/usr/local/bin/python3"
    assert _resolve(run, "jobstats") == str(jobstats / "jobstats"), "sgpu still finds jobstats"


CLEARED_PYTHON = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE",
                  "PYTHONPLATLIBDIR", "PYTHONPYCACHEPREFIX", "PYTHONINSPECT", "PYTHONBREAKPOINT",
                  "PYTHONWARNINGS", "PYTHONOPTIMIZE")


def _shadowing(tmp_path) -> dict[str, str]:
    """Host settings under which the image's Python would import an old checkout's sgpu."""
    checkout = tmp_path / "old-checkout" / "src"
    package = _file(checkout / "sgpu" / "__init__.py")
    return {"PYTHONPATH": str(checkout), "PYTHONHOME": str(checkout),
            "PYTHONUSERBASE": str(checkout), "PYTHONSTARTUP": str(package),
            "PYTHONNOUSERSITE": "", "PYTHONINSPECT": "1", "PYTHONOPTIMIZE": "2",
            "PYTHONVERBOSE": "1", "APPTAINERENV_PYTHONPATH": str(checkout),
            "SINGULARITYENV_PYTHONPATH": str(checkout)}


def _isolated(run: Invocation) -> None:
    leaked = sorted(name for name in run.environ
                    if name.startswith(("PYTHON", "APPTAINERENV_PYTHON", "SINGULARITYENV_PYTHON")))
    assert leaked == [], "the runtime was handed %s" % leaked
    assert {name: run.env.get(name) for name in CLEARED_PYTHON} == dict.fromkeys(
        CLEARED_PYTHON, ""), "Python reads an empty value as unset, whatever else sets one"
    assert run.env["PYTHONNOUSERSITE"] == "1", "the runtime binds HOME, and ~/.local with it"
    assert run.command[0] == ENTRY_POINT


def test_the_hosts_python_settings_never_reach_the_images_python(tmp_path, site):
    _isolated(_wrap(tmp_path, site, args=["sweep", "run"], **_shadowing(tmp_path)))


def _programs_sgpu_runs() -> set[str]:
    from tests.conftest import SLURM_COMMANDS

    found = set()
    for path in (ROOT / "src" / "sgpu").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.List) and node.elts
                    and isinstance(node.elts[0], ast.Constant)
                    and node.elts[0].value in SLURM_COMMANDS):
                found.add(node.elts[0].value)
    return found


def test_the_container_has_every_slurm_command_sgpu_runs(tmp_path, site):
    from tests.conftest import SLURM_COMMANDS

    needed = _programs_sgpu_runs()
    assert {"sacct", "sacctmgr", "scancel", "scontrol", "sdiag", "sinfo", "squeue"} <= needed
    slurm = tmp_path / "slurm-bin"
    slurm.mkdir()
    for name in SLURM_COMMANDS:
        command = slurm / name
        command.write_text("#!/bin/sh\n")
        command.chmod(0o755)
    run = _wrap(tmp_path, site, SGPU_SLURM_BIN=str(slurm))
    provided = {target[len("/usr/bin/"):] for source, target in run.mounts()
                if target.startswith("/usr/bin/") and source == str(slurm / target[9:])}
    assert needed <= provided, "not in the container: %s" % sorted(needed - provided)
    assert "/usr/bin" in run.env["PATH"].split(":")


LUSTRE_LIBRARIES = ("liblustreapi.so.1", "liblnetconfig.so.4", "libnl-genl-3.so.200",
                    "libnl-3.so.200", "libyaml-0.so.2", "libkeyutils.so.1", "libreadline.so.7")


def _lustre_host(tmp_path, lctl=True, lfs=True) -> dict[str, str]:
    host = tmp_path / "lustre-host"
    libraries = host / "lib64"
    libraries.mkdir(parents=True)
    for name in LUSTRE_LIBRARIES:
        (libraries / name).write_text("")
    present = {}
    for variable, name, wanted in (("SGPU_LCTL", "lctl", lctl), ("SGPU_LFS", "lfs", lfs)):
        present[variable] = str(host / name)
        if wanted:
            (host / name).write_text("")
    return {**present, "SGPU_HOST_LIB": str(libraries)}


def _lustre_mounts(run: Invocation, libraries: str) -> set[tuple[str, str]]:
    names = {"/usr/bin/lctl", "/usr/bin/lfs",
             *("/lib/x86_64-linux-gnu/" + name for name in LUSTRE_LIBRARIES)}
    return {(source, target) for source, target in run.mounts()
            if target in names and (target.startswith("/usr/bin/")
                                    or source.startswith(libraries + "/"))}


def test_the_host_lustre_tools_and_their_libraries_are_bound_into_the_container(tmp_path, site):
    host = _lustre_host(tmp_path)
    run = _wrap(tmp_path, site, **host)
    expected = {(host["SGPU_LCTL"], "/usr/bin/lctl"), (host["SGPU_LFS"], "/usr/bin/lfs")}
    expected |= {(host["SGPU_HOST_LIB"] + "/" + name, "/lib/x86_64-linux-gnu/" + name)
                 for name in LUSTRE_LIBRARIES if name != "libreadline.so.7"}
    assert expected <= set(run.mounts())


def test_no_lustre_bind_is_made_when_neither_tool_exists(tmp_path, site):
    host = _lustre_host(tmp_path, lctl=False, lfs=False)
    run = _wrap(tmp_path, site, **host)
    assert not _lustre_mounts(run, host["SGPU_HOST_LIB"])
    assert not any(source.startswith(host["SGPU_HOST_LIB"]) for source, _target in run.mounts())


def test_with_only_lfs_present_lfs_and_the_libraries_are_bound_and_lctl_is_not(tmp_path, site):
    host = _lustre_host(tmp_path, lctl=False)
    run = _wrap(tmp_path, site, **host)
    bound = _lustre_mounts(run, host["SGPU_HOST_LIB"])
    assert (host["SGPU_LFS"], "/usr/bin/lfs") in bound
    assert not any(target == "/usr/bin/lctl" for _source, target in run.mounts())
    others = [name for name in LUSTRE_LIBRARIES if name != "libreadline.so.7"]
    assert {target for _source, target in bound if target.startswith("/lib/")
            and not target.endswith("libreadline.so.7")} == {
        "/lib/x86_64-linux-gnu/" + name for name in others}


def test_the_readline_destination_is_bound_once_and_the_slurm_bind_wins(tmp_path, site):
    host = _lustre_host(tmp_path)
    run = _wrap(tmp_path, site, **host)
    destination = "/lib/x86_64-linux-gnu/libreadline.so.7"
    sources = [source for source, target in run.mounts() if target == destination]
    slurm_source = "/usr/lib64/libreadline.so.7"
    fallback = host["SGPU_HOST_LIB"] + "/libreadline.so.7"
    expected = slurm_source if pathlib.Path(slurm_source).exists() else fallback
    assert sources == [expected]


def test_the_image_installs_no_mail_transfer_agent_and_the_wrapper_binds_none(tmp_path, site):
    definition = (ROOT / "container" / "sgpu.def").read_text()
    installed = re.findall(r"apt-get install[^\n]*", definition)
    assert installed and not any(re.search(r"\b(postfix|exim|sendmail|msmtp|ssmtp|nullmailer)\b",
                                           line) for line in installed)
    from sgpu.sweep import email_user

    run = _wrap(tmp_path, site)
    assert not any(target == email_user.DEFAULT_SENDMAIL for _source, target in run.mounts())


@pytest.fixture
def mail(monkeypatch):
    from sgpu.sweep import email_user

    for name in email_user.CONTAINER_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SGPU_SWEEP_MAIL_TRANSPORT", "sendmail")
    return email_user


def test_in_the_container_a_missing_sendmail_cannot_send(tmp_path, monkeypatch, mail):
    monkeypatch.setenv("APPTAINER_CONTAINER", "/site/container/sgpu.sif")
    monkeypatch.setenv("SGPU_SWEEP_SENDMAIL", str(tmp_path / "no-such-mta"))
    problem = mail.transport_problem()
    assert "no-such-mta" in problem and "/site/container/sgpu.sif" in problem
    assert 'transport = "oauth"' in problem and "SGPU_CONTAINER_BINDS" in problem


def test_in_the_container_a_bound_sendmail_program_is_accepted(tmp_path, monkeypatch, mail):
    program = tmp_path / "msmtp"
    program.write_text("#!/bin/sh\n")
    program.chmod(0o755)
    monkeypatch.setenv("APPTAINER_CONTAINER", "/site/container/sgpu.sif")
    monkeypatch.setenv("SGPU_SWEEP_SENDMAIL", str(program))
    assert mail.transport_problem() == ""


def test_on_a_host_sendmail_is_left_to_report_at_send_time(tmp_path, monkeypatch, mail):
    monkeypatch.setenv("SGPU_SWEEP_SENDMAIL", str(tmp_path / "no-such-mta"))
    assert mail.transport_problem() == ""


DEPLOY = ROOT / "container" / "deploy.sh"

DEPLOY_TOOLS = ("awk", "timeout", "basename", "cat", "chmod", "cp", "date", "dirname", "find", "flock", "git",
                "hostname", "id", "mkdir", "mktemp", "mv", "readlink", "rm", "sed", "sha256sum",
                "sort", "tar")

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

needs_rsync = pytest.mark.skipif(shutil.which("rsync") is None, reason="needs rsync")


def _git(repo: pathlib.Path, *args) -> str:
    done = subprocess.run(["git", "-C", str(repo), "-c", "user.name=t",
                           "-c", "user.email=t@example.org", *args],
                          env=git_environment(repo.parent), capture_output=True, text=True,
                          check=True)
    return done.stdout.strip()


def _snapshot(top: pathlib.Path) -> dict[str, tuple[int, bytes | None]]:
    """Each path below ``top`` with its mode and, for a file, its bytes."""
    return {str(path.relative_to(top)): (path.lstat().st_mode,
                                         path.read_bytes() if path.is_file() else None)
            for path in top.rglob("*")}


def _changed(top: pathlib.Path, before: dict[str, tuple[int, bytes | None]]) -> list[str]:
    after = _snapshot(top)
    return sorted(path for path in before.keys() | after.keys()
                  if before.get(path) != after.get(path))


def _decoy(top: pathlib.Path) -> pathlib.Path:
    """A repository holding a commented module and a bad doc, with a staged change, a change
    not staged and an untracked file."""
    decoy = top / "decoy"
    decoy.mkdir()
    (decoy / "module.py").write_text("VALUE = 1  # a comment\n")
    (decoy / "README.md").write_text("The colour of the decoy.\n")
    _git(decoy, "init", "-q")
    _git(decoy, "add", "-A")
    _git(decoy, "commit", "-q", "-m", "decoy")
    (decoy / "module.py").write_text("VALUE = 2  # a staged comment\n")
    _git(decoy, "add", "module.py")
    (decoy / "README.md").write_text("The colour of a change not staged.\n")
    (decoy / "untracked.md").write_text("An untracked colour.\n")
    return decoy


def _naming(decoy: pathlib.Path) -> dict[str, str]:
    """Inherited variables that point git at ``decoy`` from any directory."""
    return {"GIT_DIR": str(decoy / ".git"), "GIT_WORK_TREE": str(decoy),
            "GIT_INDEX_FILE": str(decoy / ".git" / "index"),
            "GIT_OBJECT_DIRECTORY": str(decoy / ".git" / "objects")}


@pytest.fixture
def checkout(tmp_path):
    """Two commits that differ in src/, deploy.sh among them, and an image."""
    repo = tmp_path / "repo"
    for name, text in (("pyproject.toml", "[project]\n"), ("bin/run.sh", "#!/bin/sh\n"),
                       ("configfiles/README.md", "site\n"), (".gitignore", "*.sif\n"),
                       ("src/sgpu/__init__.py", "VERSION = 1\n")):
        _file(repo / name).write_text(text)
    (repo / "container").mkdir()
    shutil.copy(DEPLOY, repo / "container" / "deploy.sh")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "first")
    (repo / "src" / "sgpu" / "__init__.py").write_text("VERSION = 2\n")
    _git(repo, "commit", "-q", "-a", "-m", "second")
    _file(repo / "container" / "sgpu.sif")
    return repo


def _inspector(output: str, status: int = 0) -> str:
    return ("#!/bin/sh\n[ \"$1\" = inspect ] || exit 9\ncat <<'END'\n%sEND\nexit %d\n"
            % (output, status))


def _labels(commit: str, source_files: str | None = "committed") -> str:
    marker = "" if source_files is None else "Source_files: %s\n" % source_files
    return "Built_from_commit: %s\nPython: 3.14-slim\n%sTool: sgpu\n" % (commit, marker)


def _deploying(tmp_path, repo, runtime, via="apptainer", args=(), copies=False, stubs=None,
               **extra) -> dict:
    """How to run deploy.sh with only the tools it needs on PATH, and ``runtime`` as the runtime.
    rsync is a stub that copies nothing unless ``copies`` is set; ``stubs`` maps other tools to
    the scripts that stand in for them."""
    tools = tmp_path / "tools"
    tools.mkdir()
    for name, text in (stubs or {}).items():
        _executable(tools / name, text)
    for name in DEPLOY_TOOLS + (("rsync",) if copies else ()):
        if not (tools / name).exists():
            (tools / name).symlink_to(shutil.which(name))
    if not copies:
        (tools / "rsync").write_text("#!/bin/sh\nexit 0\n")
        (tools / "rsync").chmod(0o755)
    env = {**git_environment(tmp_path), "PATH": str(tools), **extra}
    if runtime is not None:
        program = tmp_path / "runtime" if via == "SGPU_CONTAINER_RUNTIME" else tools / via
        program.write_text(runtime)
        program.chmod(0o755)
        if via == "SGPU_CONTAINER_RUNTIME":
            env[via] = str(program)
    return {"args": [shutil.which("bash"), str(repo / "container" / "deploy.sh"), *args,
                     str(tmp_path / "dest")], "env": env, "cwd": str(tmp_path)}


def _deploy(tmp_path, repo, runtime, **options) -> subprocess.CompletedProcess:
    return subprocess.run(**_deploying(tmp_path, repo, runtime, **options), capture_output=True,
                          text=True)


@needs_git
@pytest.mark.parametrize("via", ["apptainer", "SGPU_CONTAINER_RUNTIME"])
def test_an_image_built_from_the_deployed_commit_deploys(tmp_path, checkout, via):
    head = _git(checkout, "rev-parse", "HEAD")
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)), via=via)
    assert done.returncode == 0, done.stderr
    record = _deployed_cleanly(tmp_path / "dest")
    assert "commit       %s\n" % head in record
    assert "image_label  %s\n" % head in record
    assert "provenance   verified\n" in record


@needs_git
def test_a_singularity_program_on_path_is_not_used_as_the_runtime(tmp_path, checkout):
    head = _git(checkout, "rev-parse", "HEAD")
    refused = _deploy(tmp_path, checkout, _inspector(_labels(head)), via="singularity")
    assert refused.returncode == 2, refused.stdout
    assert "found no apptainer" in refused.stderr
    assert not (tmp_path / "dest").exists()


def _texts(directory: pathlib.Path) -> dict[str, str]:
    """The text of each file below ``directory``, by its path there."""
    return {str(path.relative_to(directory)): path.read_text()
            for path in directory.rglob("*") if path.is_file()}


@needs_git
@needs_rsync
def test_a_deployment_holds_the_committed_scripts_and_the_sites_configuration(tmp_path,
                                                                             checkout):
    head = _git(checkout, "rev-parse", "HEAD")
    _file(checkout / "configfiles" / "sweep.toml").write_text("[paths]\n")
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)), copies=True)
    assert done.returncode == 0, done.stderr
    dest = tmp_path / "dest"
    assert _texts(dest / "bin") == _texts(checkout / "bin")
    assert _texts(dest / "configfiles") == {"README.md": "site\n", "sweep.toml": "[paths]\n"}
    record = _deployed_cleanly(dest)
    assert "commit       %s\n" % head in record
    assert "uncommitted  none\n" in record


NO_HEALTH_WARNING = ("has no health gate configuration: storage and the status page will not "
                     "be checked")


@needs_git
@needs_rsync
@pytest.mark.parametrize("name, text, warned", [
    (None, None, True),
    ("sweep.toml", "[paths]\n", True),
    ("sweep.toml", "[health]\nmax_agent_queue = 5\n", False),
    ("sweep-health-gate.toml", "[health]\n", False),
])
def test_a_deploy_without_a_health_gate_configuration_warns(tmp_path, checkout, name, text,
                                                            warned):
    head = _git(checkout, "rev-parse", "HEAD")
    if name:
        _file(checkout / "configfiles" / name).write_text(text)
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)), copies=True)
    assert done.returncode == 0, done.stderr
    expected = "deploy.sh: %s %s" % (tmp_path / "dest", NO_HEALTH_WARNING)
    assert (expected in done.stderr) is warned
    assert NO_HEALTH_WARNING not in done.stdout


@needs_git
@needs_rsync
@pytest.mark.parametrize("text, warned", [
    ("[healthcare]\n", True),
    ("  [health]\n", False),
    ("\t[health.status]\n", False),
    ("x = 1 [health]\n", True),
])
def test_only_a_health_table_header_counts_as_health_configuration(tmp_path, checkout, text,
                                                                   warned):
    head = _git(checkout, "rev-parse", "HEAD")
    _file(checkout / "configfiles" / "sweep.toml").write_text(text)
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)), copies=True)
    assert done.returncode == 0, done.stderr
    assert (NO_HEALTH_WARNING in done.stderr) is warned


@needs_git
@needs_rsync
@pytest.mark.parametrize("name, warned", [(None, True), ("sweep-health-gate.toml", False)])
def test_a_dry_run_checks_the_configuration_it_would_copy(tmp_path, checkout, name, warned):
    head = _git(checkout, "rev-parse", "HEAD")
    if name:
        _file(checkout / "configfiles" / name).write_text("[health]\n")
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)), copies=True, args=("--dry-run",))
    assert done.returncode == 0, done.stderr
    expected = "deploy.sh: %s %s" % (tmp_path / "dest", NO_HEALTH_WARNING)
    assert (expected in done.stderr) is warned


def _alike(*paths: pathlib.Path) -> None:
    """Give every path the same modification time, after checking they have the same size."""
    assert len({path.stat().st_size for path in paths}) == 1
    for path in paths:
        os.utime(path, (1700000000, 1700000000))


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@needs_git
@needs_rsync
def test_an_image_with_the_size_and_time_of_the_deployed_one_still_replaces_it(tmp_path,
                                                                              checkout):
    head = _git(checkout, "rev-parse", "HEAD")
    image = checkout / "container" / "sgpu.sif"
    image.write_text("new image\n")
    deployed = _file(tmp_path / "dest" / "container" / "sgpu.sif")
    deployed.write_text("old image\n")
    _alike(image, deployed)
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)), copies=True)
    assert done.returncode == 0, done.stderr
    assert deployed.read_text() == "new image\n"
    record = _deployed_cleanly(tmp_path / "dest")
    assert "image_sha256 %s\n" % _sha256(deployed) in record, record
    assert "image_from   %s\n" % image.resolve() in record, record
    assert "provenance   verified\n" in record


@needs_git
@needs_rsync
def test_a_site_file_with_the_size_and_time_of_the_deployed_one_still_replaces_it(tmp_path,
                                                                                 checkout):
    head = _git(checkout, "rev-parse", "HEAD")
    site = _file(checkout / "configfiles" / "sweep.toml")
    site.write_text("[paths]\nbase = 1\n")
    deployed = _file(tmp_path / "dest" / "configfiles" / "sweep.toml")
    deployed.write_text("[paths]\nbase = 2\n")
    _alike(site, deployed)
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)), copies=True)
    assert done.returncode == 0, done.stderr
    assert deployed.read_text() == "[paths]\nbase = 1\n"


@needs_git
@needs_rsync
@pytest.mark.parametrize("link", ["relative", "absolute"])
def test_an_image_that_is_a_link_deploys_the_file_it_links_to(tmp_path, checkout, link):
    head = _git(checkout, "rev-parse", "HEAD")
    target = _file(tmp_path / "images" / "built.sif")
    target.write_text("linked image\n")
    image = checkout / "container" / "sgpu.sif"
    image.unlink()
    image.symlink_to(os.path.relpath(target, image.parent) if link == "relative" else target)
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)), copies=True)
    assert done.returncode == 0, done.stderr
    deployed = tmp_path / "dest" / "container" / "sgpu.sif"
    assert not deployed.is_symlink() and deployed.read_text() == "linked image\n"
    record = _deployed_cleanly(tmp_path / "dest")
    assert "image_sha256 %s\n" % _sha256(target) in record, record
    assert "image_from   %s\n" % target.resolve() in record, record


def _inspector_by_place(dest: pathlib.Path, log: pathlib.Path, image: str, copy: str,
                        copy_status: int = 0) -> str:
    """A runtime whose inspect prints ``image`` for the image in the checkout, and ``copy`` with
    exit status ``copy_status`` for a file below ``dest``; it logs each path it inspects."""
    return ("#!/bin/sh\n[ \"$1\" = inspect ] || exit 9\nprintf '%%s\\n' \"$2\" >> %s\n"
            "case \"$2\" in\n%s/*) cat <<'END'\n%sEND\nexit %d ;;\nesac\ncat <<'END'\n%sEND\n"
            % (shlex.quote(str(log)), shlex.quote(str(dest)), copy, copy_status, image))


@needs_git
def test_the_labels_recorded_are_read_from_the_copy_that_is_put_in_place(tmp_path, checkout):
    head = _git(checkout, "rev-parse", "HEAD")
    dest, log = tmp_path / "dest", tmp_path / "inspected"
    done = _deploy(tmp_path, checkout,
                   _inspector_by_place(dest, log, _labels(head), _labels(head)))
    assert done.returncode == 0, done.stderr
    inspected = log.read_text().splitlines()
    assert inspected[0] == str(checkout / "container" / "sgpu.sif"), inspected
    assert len(inspected) == 2 and re.fullmatch(
        re.escape(str(dest / "container" / ".sgpu.sif.")) + r"\w{6}", inspected[1]), inspected
    assert "image_label  %s\n" % head in _deployed_cleanly(dest)


def _deployed_nothing(done, dest: pathlib.Path, said: str) -> None:
    """The deploy failed before it changed the deployment, and left no staged image behind."""
    assert done.returncode == 1, done.stdout
    assert said in done.stderr, done.stderr
    assert (dest / "container" / "sgpu.sif").read_text() == "old image\n"
    assert not (dest / "DEPLOYED").exists() and not (dest / "bin").exists()
    assert not list(dest.glob("container/.sgpu.sif.*")), "the staged image was left behind"


@needs_git
@needs_rsync
@pytest.mark.parametrize("copy", ["other labels", "no labels", "inspect fails"])
def test_a_copy_that_does_not_show_the_checked_labels_is_not_put_in_place(tmp_path, checkout,
                                                                          copy):
    head = _git(checkout, "rev-parse", "HEAD")
    dest = tmp_path / "dest"
    _file(dest / "container" / "sgpu.sif").write_text("old image\n")
    shown = {"other labels": (_labels("0" * 40), 0), "no labels": ("Tool: sgpu\n", 0),
             "inspect fails": ("FATAL: could not open image\n", 255)}[copy]
    done = _deploy(tmp_path, checkout, _inspector_by_place(dest, tmp_path / "inspected",
                                                           _labels(head), *shown), copies=True)
    said = ("could not read the labels of the copy" if copy == "inspect fails"
            else "this deploy checked, so nothing is deployed")
    _deployed_nothing(done, dest, said)


@needs_git
@needs_rsync
def test_a_copy_that_differs_from_the_image_is_not_put_in_place(tmp_path, checkout):
    head = _git(checkout, "rev-parse", "HEAD")
    dest = tmp_path / "dest"
    _file(dest / "container" / "sgpu.sif").write_text("old image\n")
    corrupting = ('#!/bin/sh\n%s "$@" || exit\nfor last; do :; done\nprintf x >> "$last"\n'
                  % shlex.quote(shutil.which("cp")))
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)), copies=True,
                   stubs={"cp": corrupting})
    _deployed_nothing(done, dest, "is not byte for byte the image")


@needs_git
@needs_rsync
@pytest.mark.parametrize("change, listed", [
    ("untracked script", "?? bin/extra.sh"),
    ("modified script", " M bin/run.sh"),
    ("modified module", " M src/sgpu/__init__.py"),
])
def test_uncommitted_files_stop_the_deploy_and_never_reach_the_deployment(tmp_path, checkout,
                                                                          change, listed):
    head = _git(checkout, "rev-parse", "HEAD")
    committed = _texts(checkout / "bin")
    if change == "untracked script":
        _executable(checkout / "bin" / "extra.sh", "#!/bin/sh\necho extra\n")
    elif change == "modified script":
        (checkout / "bin" / "run.sh").write_text("#!/bin/sh\necho modified\n")
    else:
        (checkout / "src" / "sgpu" / "__init__.py").write_text("VERSION = 3\n")
    refused = _deploy(tmp_path, checkout, _inspector(_labels(head)), args=["--force"])
    assert refused.returncode == 2, refused.stdout
    assert listed in refused.stderr, refused.stderr
    assert "deploy the commit without them with --ignore-uncommitted" in refused.stderr
    assert not (tmp_path / "dest").exists()

    shutil.rmtree(tmp_path / "tools")
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)),
                   args=["--ignore-uncommitted"], copies=True)
    assert done.returncode == 0, done.stderr
    assert "--ignore-uncommitted was given, so the deployment leaves them out" in done.stderr
    assert _texts(tmp_path / "dest" / "bin") == committed
    record = _deployed_cleanly(tmp_path / "dest")
    assert "commit       %s\n" % head in record
    assert "provenance   verified\n" in record
    assert "uncommitted  left out (--ignore-uncommitted): %s\n" % listed[3:] in record


@needs_git
@pytest.mark.parametrize("rule", ["export-ignore", "export-subst", "text eol=crlf"])
def test_an_attribute_of_the_clone_that_changes_the_archive_stops_the_deploy(tmp_path, checkout,
                                                                            rule):
    _executable(checkout / "bin" / "stamp.sh", "#!/bin/sh\necho '$Format:%H$'\n")
    _git(checkout, "add", "-A")
    _git(checkout, "commit", "-q", "-m", "stamp")
    head = _git(checkout, "rev-parse", "HEAD")
    _file(checkout / ".git" / "info" / "attributes").write_text("/bin/stamp.sh %s\n" % rule)
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)),
                   args=["--force", "--ignore-uncommitted"])
    assert done.returncode == 2, done.stdout
    assert ("deploy.sh: git archive of commit %s wrote files that are not the commit's:\n"
            "    bin/stamp.sh\n" % head) in done.stderr, done.stderr
    assert not (tmp_path / "dest").exists()


@needs_git
def test_a_tree_that_is_not_a_git_checkout_is_not_deployed_even_forced(tmp_path):
    """Not even when it lies inside another repository: git looks no higher than the tree."""
    plain = tmp_path / "plain"
    for name in ("bin/run.sh", "configfiles/README.md", "src/sgpu/__init__.py",
                 "pyproject.toml"):
        _file(plain / name)
    shutil.copy(DEPLOY, _file(plain / "container" / "deploy.sh"))
    _file(plain / "container" / "sgpu.sif")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "around the tree")
    done = _deploy(tmp_path, plain, None, args=["--force"])
    assert done.returncode == 2, done.stdout
    assert "deploy.sh: found no commit to deploy in %s." % plain in done.stderr
    assert not (tmp_path / "dest").exists()


@needs_git
@pytest.mark.parametrize("case, said", [
    ("no runtime", "found no apptainer"),
    ("inspect fails", "could not read the image's labels"),
    ("no label", "the image has no Built_from_commit label"),
    ("dirty label", "built from a tree with uncommitted changes"),
    ("not a commit", "which is not a commit here"),
    ("older build", "no Source_files: committed label, so it may hold files outside"),
])
def test_an_image_whose_provenance_cannot_be_shown_is_refused_unless_forced(
        tmp_path, checkout, case, said):
    head = _git(checkout, "rev-parse", "HEAD")
    runtime = {"no runtime": None,
               "inspect fails": _inspector("FATAL: could not open image\n", 255),
               "no label": _inspector("Python: 3.14-slim\nTool: sgpu\n"),
               "dirty label": _inspector(_labels(head + "-dirty")),
               "not a commit": _inspector(_labels("unknown")),
               "older build": _inspector(_labels(head, source_files=None))}[case]
    refused = _deploy(tmp_path, checkout, runtime)
    assert refused.returncode == 2, refused.stdout
    assert said in refused.stderr and "or deploy unchecked with --force" in refused.stderr
    assert ("SGPU_CONTAINER_RUNTIME" if runtime is None else "./container/build.sh") in (
        refused.stderr)
    assert not (tmp_path / "dest").exists()

    shutil.rmtree(tmp_path / "tools")
    forced = _deploy(tmp_path, checkout, runtime, args=["--force"])
    assert forced.returncode == 0, forced.stderr
    assert "skips the image provenance check" in forced.stderr
    record = (tmp_path / "dest" / "DEPLOYED").read_text()
    assert "commit       %s\n" % head in record
    assert re.search(r"^provenance   unverified \(--force\): .*%s" % re.escape(said), record,
                     re.MULTILINE), record


@needs_git
@pytest.mark.parametrize("path, refused", [
    ("src/sgpu/__init__.py", True),
    ("pyproject.toml", True),
    ("setup.cfg", True),
    ("MANIFEST.in", True),
    ("README.md", True),
    ("LICENSE", True),
    ("container/sgpu.def", True),
    ("tests/test_sgpu.py", False),
])
def test_an_image_whose_commit_differs_in_what_it_is_built_from_is_refused_even_forced(
        tmp_path, checkout, path, refused):
    built_from = _git(checkout, "rev-parse", "HEAD")
    _file(checkout / path).write_text("changed after the image was built\n")
    _git(checkout, "add", "-A")
    _git(checkout, "commit", "-q", "-m", "after the image")
    head = _git(checkout, "rev-parse", "HEAD")
    done = _deploy(tmp_path, checkout, _inspector(_labels(built_from)), args=["--force"])
    if not refused:
        assert done.returncode == 0, done.stderr
        assert "provenance   verified\n" in _deployed_cleanly(tmp_path / "dest")
        return
    assert done.returncode == 2, done.stdout
    assert ("deploy.sh: the image is out of date. These files it is built from differ between\n"
            "  commit %s, which built it, and commit %s,\n  which this deploy holds: %s.\n"
            % (built_from, head, path)) in done.stderr, done.stderr
    assert "--force does not skip this check" in done.stderr
    assert not (tmp_path / "dest").exists()


@needs_git
@pytest.mark.parametrize("change", ["checked out again", "uncommitted"])
def test_a_source_file_newer_than_a_current_image_does_not_stop_the_deploy(tmp_path, checkout,
                                                                          change):
    head = _git(checkout, "rev-parse", "HEAD")
    module = checkout / "src" / "sgpu" / "__init__.py"
    if change == "uncommitted":
        module.write_text("VERSION = 3\n")
    later = time.time() + 3600
    os.utime(module, (later, later))
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)),
                   args=["--ignore-uncommitted"] if change == "uncommitted" else [])
    assert done.returncode == 0, done.stderr
    assert "older than" not in done.stderr and "out of date" not in done.stderr
    assert "provenance   verified\n" in _deployed_cleanly(tmp_path / "dest")


def _packaged(script: pathlib.Path) -> list[str]:
    match = re.search(r"^PACKAGED=\((.*)\)$", script.read_text(), re.M)
    assert match, "%s does not name the files the image is built from" % script.name
    return match.group(1).split()


def test_the_build_and_the_deploy_name_every_file_the_image_is_built_from():
    built = _packaged(ROOT / "container" / "build.sh")
    assert _packaged(ROOT / "container" / "deploy.sh") == built
    project = (ROOT / "pyproject.toml").read_text()
    readme = re.search(r'^readme = "([^"]+)"$', project, re.M)
    licenses = re.search(r"^license-files = \[([^]]*)\]$", project, re.M)
    assert readme and licenses, "pyproject.toml names its readme or license files another way"
    named = {readme.group(1), *re.findall(r'"([^"]+)"', licenses.group(1)), "src",
             "pyproject.toml", "MANIFEST.in", "container/sgpu.def"}
    assert not named - set(built), "the image is built from %s too" % sorted(named - set(built))


def _executable(path: pathlib.Path, text: str) -> pathlib.Path:
    _file(path).write_text(text)
    path.chmod(0o755)
    return path


@needs_git
@pytest.mark.parametrize("kind", ["installed", "link"])
def test_a_destination_holding_a_virtual_environment_is_refused_unless_forced(
        tmp_path, checkout, kind):
    head = _git(checkout, "rev-parse", "HEAD")
    venv = tmp_path / "dest" / ".venv"
    if kind == "installed":
        _executable(venv / "bin" / "sgpu", "#!/bin/sh\necho stale\n")
    else:
        venv.parent.mkdir()
        venv.symlink_to(tmp_path / "elsewhere")
    refused = _deploy(tmp_path, checkout, _inspector(_labels(head)))
    assert refused.returncode == 2, refused.stdout
    assert "deploy.sh: %s exists" % venv in refused.stderr
    assert "Remove it, or deploy anyway with --force." in refused.stderr
    assert not (tmp_path / "dest" / "DEPLOYED").exists()

    shutil.rmtree(tmp_path / "tools")
    forced = _deploy(tmp_path, checkout, _inspector(_labels(head)), args=["--force"])
    assert forced.returncode == 0, forced.stderr
    assert "so %s stays. The deployed scripts do not" % venv in forced.stderr
    assert "provenance   verified\n" in (tmp_path / "dest" / "DEPLOYED").read_text()
    if kind == "installed":
        assert (venv / "bin" / "sgpu").read_text() == "#!/bin/sh\necho stale\n"
    else:
        assert venv.readlink() == tmp_path / "elsewhere"


def _deployed_cleanly(dest: pathlib.Path) -> str:
    """The record a deploy wrote, after checking it is whole, private and alone."""
    record = dest / "DEPLOYED"
    assert record.is_file() and not record.is_symlink()
    assert record.stat().st_mode & 0o007 == 0, "other users can read the record"
    assert not list(dest.glob(".DEPLOYED.*")), "the staged record was left behind"
    assert not (dest / "DEPLOYING").exists(), "the deploy still says it is under way"
    assert not list(dest.glob("container/.sgpu.sif.*")), "the staged image was left behind"
    image = dest / "container" / "sgpu.sif"
    assert image.is_file() and not image.is_symlink()
    assert image.stat().st_mode & 0o007 == 0, "other users can read the image"
    return record.read_text()


@needs_git
def test_a_read_only_record_is_replaced_by_this_deploys(tmp_path, checkout):
    head = _git(checkout, "rev-parse", "HEAD")
    stale = _file(tmp_path / "dest" / "DEPLOYED")
    stale.write_text("commit       stale\n")
    stale.chmod(0o444)
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)))
    assert done.returncode == 0, done.stderr
    record = _deployed_cleanly(tmp_path / "dest")
    assert "commit       %s\n" % head in record and "stale" not in record, record


@needs_git
@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into a read-only directory")
def test_a_destination_that_cannot_be_written_is_left_as_it_was(tmp_path, checkout):
    head = _git(checkout, "rev-parse", "HEAD")
    dest = tmp_path / "dest"
    (dest / "container").mkdir(parents=True)
    dest.chmod(0o555)
    try:
        done = _deploy(tmp_path, checkout, _inspector(_labels(head)))
    finally:
        dest.chmod(0o755)
    assert done.returncode == 1, done.stdout
    assert "deploy.sh: could not open %s" % (dest / ".deploy.lock") in done.stderr, done.stderr
    assert "nothing is deployed" in done.stderr and "deployed:" not in done.stdout
    assert sorted(path.name for path in dest.rglob("*")) == ["container"]


HOLDS_THE_COPY = ('#!/bin/sh\nif [ -n "${DEPLOY_HOLD:-}" ]; then\n    : > "$DEPLOY_HOLD.held"\n'
                  '    read _ <> "$DEPLOY_HOLD"\nfi\nexec %s "$@"\n')


def _state(directory: pathlib.Path) -> list:
    """directory and every path below it, with its mode, size, time and, for a file, its bytes."""
    return [(str(path), path.lstat().st_mode, path.lstat().st_size, path.lstat().st_mtime_ns,
             path.read_bytes() if path.is_file() and not path.is_symlink() else None)
            for path in [directory, *sorted(directory.rglob("*"))]]


@needs_git
@pytest.mark.skipif(shutil.which("flock") is None, reason="needs flock")
def test_a_second_deploy_into_a_destination_being_deployed_changes_nothing(tmp_path, checkout):
    head = _git(checkout, "rev-parse", "HEAD")
    dest, hold = tmp_path / "dest", tmp_path / "hold"
    held = pathlib.Path("%s.held" % hold)
    os.mkfifo(hold)
    run = _deploying(tmp_path, checkout, _inspector(_labels(head)),
                     stubs={"cp": HOLDS_THE_COPY % shlex.quote(shutil.which("cp"))})
    first = subprocess.Popen(**{**run, "env": {**run["env"], "DEPLOY_HOLD": str(hold)}},
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        waiting = time.monotonic() + 60
        while not held.exists() and first.poll() is None and time.monotonic() < waiting:
            time.sleep(0.1)
        assert held.exists(), "the first deploy did not reach its copy of the image"
        before = _state(dest)
        second = subprocess.run(**run, capture_output=True, text=True, timeout=60)
        after = _state(dest)
    finally:
        if first.poll() is None:
            try:
                release = os.open(hold, os.O_WRONLY | os.O_NONBLOCK)
            except OSError:
                first.kill()
            else:
                os.write(release, b"go\n")
                os.close(release)
        _, errors = first.communicate(timeout=60)
    assert second.returncode == 2, second.stdout + second.stderr
    assert ("deploy.sh: another deploy into %s is under way" % dest) in second.stderr, (
        second.stderr)
    assert after == before, "the refused deploy changed the destination"
    assert first.returncode == 0, errors
    assert "commit       %s\n" % head in _deployed_cleanly(dest)


@needs_git
@pytest.mark.parametrize("kind", ["directory", "link"])
def test_a_lock_path_that_is_not_a_regular_file_is_refused(tmp_path, checkout, kind):
    head = _git(checkout, "rev-parse", "HEAD")
    dest = tmp_path / "dest"
    lock = dest / ".deploy.lock"
    if kind == "directory":
        lock.mkdir(parents=True)
    else:
        dest.mkdir()
        lock.symlink_to(_file(tmp_path / "elsewhere"))
    before = _state(dest)
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)))
    assert done.returncode == 2, done.stdout
    assert "deploy.sh: %s is not a regular file" % lock in done.stderr, done.stderr
    assert _state(dest) == before


FAILS_TO_RENAME_TO = ('#!/bin/sh\nfor last; do :; done\ncase "$last" in */%s) exit 1 ;; esac\n'
                      'exec %s "$@"\n')


def _launch(root: pathlib.Path, tool: str, **env) -> subprocess.CompletedProcess:
    """Source a deployment's env.sh as every script in bin/ does; it prints ran if it may run.
    The store paths are given, so env.sh need not ask the image for them."""
    return subprocess.run(
        ["bash", "-c", 'set -u; . "$1" >/dev/null || exit 3; echo ran', "env",
         str(root / "bin" / tool / "env.sh")],
        env=child_env.environment({}, PATH="/usr/bin:/bin", HOME=str(root.parent),
                                  SGPU_STORE_PARTS=str(root.parent / "parts"),
                                  BACKFILL_DIR=str(root.parent / "backfill"), **env),
        capture_output=True, text=True)


def _refused(done, root: pathlib.Path) -> None:
    assert done.returncode == 3, "ran: %s" % done.stdout
    assert ("env.sh: a deploy into %s started and did not finish" % root) in done.stderr, (
        done.stderr)


def _start(root: pathlib.Path, **env) -> subprocess.CompletedProcess:
    """Run a tree's container/sgpu-container itself, as container/README.md shows, with a
    runtime that records how it was started in root.parent / "started"."""
    started = root.parent / "started"
    started.unlink(missing_ok=True)
    return subprocess.run(
        [str(root / "container" / "sgpu-container"), "version"],
        env=child_env.environment(
            {}, **{"PATH": "/usr/bin:/bin", "HOME": str(root.parent),
                   "SGPU_CONTAINER_RUNTIME": str(_executable(root.parent / "recorder", RECORDER)),
                   "SGPU_TEST_RECORD": str(started),
                   "SLURM_CONF": str(root.parent / "no-slurm" / "slurm.conf"),
                   "JOBSTATS_DIR": str(root.parent / "no-jobstats"), **env}),
        capture_output=True, text=True)


def _started(done, root: pathlib.Path) -> None:
    assert done.returncode == 0, done.stderr
    assert _recorded(root.parent / "started").command == [ENTRY_POINT, "version"]


def _stopped(done, root: pathlib.Path, tree: pathlib.Path | None = None) -> None:
    """Check that the launcher of ``root`` refused because a deploy into ``tree``, ``root``
    unless given, did not finish."""
    tree = tree or root
    assert done.returncode == 1, "ran: %s" % done.stdout
    assert ("sgpu-container: a deploy into %s started and did not finish (%s),"
            % (tree, tree / "DEPLOYING")) in done.stderr, done.stderr
    assert not (root.parent / "started").exists(), "the launcher started the runtime"


def _unfinished(marker: pathlib.Path, kind: str) -> None:
    if kind == "file":
        _file(marker)
    elif kind == "directory":
        marker.mkdir(parents=True)
    else:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.symlink_to(marker.parent / "gone")


@needs_git
@needs_rsync
@pytest.mark.parametrize("failing", ["sgpu.sif", "DEPLOYED"],
                         ids=["putting the image in place", "writing the record"])
def test_a_deploy_that_fails_part_way_leaves_scripts_that_refuse_to_run(tmp_path, checkout,
                                                                        failing):
    for tool in ("store", "sweep"):
        shutil.copy(ROOT / "bin" / tool / "env.sh", _file(checkout / "bin" / tool / "env.sh"))
    shutil.copy(WRAPPER, checkout / "container" / "sgpu-container")
    _git(checkout, "add", "-A")
    _git(checkout, "commit", "-q", "-m", "launchers")
    head = _git(checkout, "rev-parse", "HEAD")
    dest = tmp_path / "dest"
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)), copies=True)
    assert done.returncode == 0, done.stderr
    record = _deployed_cleanly(dest)
    assert _launch(dest, "store").stdout == "ran\n"
    _started(_start(dest), dest)

    (checkout / "bin" / "run.sh").write_text("#!/bin/sh\necho new\n")
    _git(checkout, "commit", "-q", "-a", "-m", "a new script")
    shutil.rmtree(tmp_path / "tools")
    stub = FAILS_TO_RENAME_TO % (failing, shlex.quote(shutil.which("mv")))
    failed = _deploy(tmp_path, checkout, _inspector(_labels(head)), copies=True,
                     stubs={"mv": stub})
    assert failed.returncode == 1, failed.stdout
    assert (dest / "bin" / "run.sh").read_text() == "#!/bin/sh\necho new\n"
    assert (dest / "DEPLOYED").read_text() == record
    for tool in ("store", "sweep"):
        _refused(_launch(dest, tool), dest)
        _refused(_launch(dest, tool, SGPU_CMD="/bin/true"), dest)
    _stopped(_start(dest), dest)
    assert ("deploy.sh: the deploy did not finish, so %s stays" % (dest / "DEPLOYING")
            in failed.stderr), failed.stderr

    shutil.rmtree(tmp_path / "tools")
    again = _deploy(tmp_path, checkout, _inspector(_labels(head)), copies=True)
    assert again.returncode == 0, again.stderr
    assert "commit       %s\n" % _git(checkout, "rev-parse", "HEAD") in _deployed_cleanly(dest)
    assert _launch(dest, "store").stdout == "ran\n"
    _started(_start(dest), dest)


@needs_git
@pytest.mark.parametrize("kind", ["directory", "link to a file", "dangling link"])
def test_a_record_path_that_is_not_a_regular_file_is_refused_even_forced(tmp_path, checkout,
                                                                         kind):
    head = _git(checkout, "rev-parse", "HEAD")
    record = tmp_path / "dest" / "DEPLOYED"
    target = tmp_path / "elsewhere" / "DEPLOYED"
    if kind == "directory":
        record.mkdir(parents=True)
    else:
        record.parent.mkdir()
        if kind == "link to a file":
            _file(target).write_text("kept\n")
        record.symlink_to(target)
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)), args=["--force"])
    assert done.returncode == 2, done.stdout
    assert "deploy.sh: %s is not a regular file" % record in done.stderr
    assert not (tmp_path / "dest" / "container").exists(), "it copied before it refused"
    if kind == "link to a file":
        assert target.read_text() == "kept\n"
    else:
        assert not target.exists()


@pytest.mark.parametrize("tool", ["store", "sweep"])
def test_a_deployment_runs_the_image_even_beside_a_virtual_environment(tmp_path, tool):
    root = tmp_path / "deployment"
    venv = _executable(root / ".venv" / "bin" / "sgpu", "#!/bin/sh\necho /resolved\n")
    image = _executable(root / "container" / "sgpu-container", "#!/bin/sh\necho /resolved\n")
    env_sh = _file(root / "bin" / tool / "env.sh")
    shutil.copy(ROOT / "bin" / tool / "env.sh", env_sh)

    def chosen(**env) -> str:
        done = subprocess.run(
            ["bash", "-c", 'set -u; . "$1" >/dev/null 2>&1; echo "$SGPU_CMD"', "env", str(env_sh)],
            env=child_env.environment({}, PATH="/usr/bin:/bin", HOME=str(tmp_path), **env),
            capture_output=True, text=True)
        return done.stdout.strip()

    assert chosen() == str(venv), "a checkout keeps its virtual environment"
    _file(root / ".deploy.lock")
    _file(root / "DEPLOYED")
    assert chosen() == str(image), "a deployment ran an sgpu the deploy did not check"
    assert chosen(SGPU_CMD=str(venv)) == str(venv), "the operator can still name another"


@pytest.mark.parametrize("tool", ["store", "sweep"])
def test_a_deployment_keeps_a_host_checkout_out_of_the_images_python(tmp_path, tool):
    root = tmp_path / "deployment"
    (root / "configfiles").mkdir(parents=True)
    _executable(root / "container" / "sgpu-container", WRAPPER.read_text())
    _file(root / "container" / "sgpu.sif")
    env_sh = _file(root / "bin" / tool / "env.sh")
    shutil.copy(ROOT / "bin" / tool / "env.sh", env_sh)
    _file(root / ".deploy.lock")
    _file(root / "DEPLOYED")
    record = tmp_path / "argv"
    done = subprocess.run(
        ["bash", "-c", 'set -u; . "$1" >/dev/null || exit 1; "$SGPU_CMD" version', "env",
         str(env_sh)],
        env=child_env.environment(
            {}, PATH="/usr/bin:/bin", HOME=str(tmp_path),
            SGPU_CONTAINER_RUNTIME=str(_executable(tmp_path / "runtime", RECORDER)),
            SGPU_TEST_RECORD=str(record), SLURM_CONF=str(tmp_path / "no-slurm" / "slurm.conf"),
            JOBSTATS_DIR=str(tmp_path / "no-jobstats"), **_shadowing(tmp_path)),
        capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    run = _recorded(record)
    _isolated(run)
    assert run.command == [ENTRY_POINT, "version"]


@pytest.mark.parametrize("tool", ["store", "sweep"])
@pytest.mark.parametrize("kind", ["directory", "link to a file", "dangling link"])
def test_a_marker_that_is_not_a_regular_file_stops_the_scripts(tmp_path, tool, kind):
    root = tmp_path / "deployment"
    venv = _executable(root / ".venv" / "bin" / "sgpu", "#!/bin/sh\necho /resolved\n")
    image = _executable(root / "container" / "sgpu-container", "#!/bin/sh\necho /resolved\n")
    env_sh = _file(root / "bin" / tool / "env.sh")
    shutil.copy(ROOT / "bin" / tool / "env.sh", env_sh)
    _file(root / ".deploy.lock")
    marker = root / "DEPLOYED"
    if kind == "directory":
        marker.mkdir()
    else:
        marker.symlink_to(_file(tmp_path / "record") if kind == "link to a file"
                          else tmp_path / "gone")
    done = subprocess.run(
        ["bash", "-c", 'set -u; . "$1" >/dev/null || exit 3; echo "$SGPU_CMD"', "env",
         str(env_sh)],
        env=child_env.environment({}, PATH="/usr/bin:/bin", HOME=str(tmp_path)),
        capture_output=True, text=True)
    assert done.returncode == 3, "ran %s" % done.stdout
    assert str(venv) not in done.stdout and str(image) not in done.stdout
    assert "env.sh: %s is not a regular file" % marker in done.stderr


@pytest.mark.parametrize("tool", ["store", "sweep"])
@pytest.mark.parametrize("kind", ["file", "directory", "dangling link"])
def test_an_unfinished_deploy_stops_the_scripts_even_with_a_command_named(tmp_path, tool,
                                                                          kind):
    root = tmp_path / "deployment"
    shutil.copy(ROOT / "bin" / tool / "env.sh", _file(root / "bin" / tool / "env.sh"))
    _file(root / ".deploy.lock")
    _file(root / "DEPLOYED")
    marker = root / "DEPLOYING"
    if kind == "file":
        _file(marker)
    elif kind == "directory":
        marker.mkdir()
    else:
        marker.symlink_to(tmp_path / "gone")
    for named in ({}, {"SGPU_CMD": str(_executable(tmp_path / "sgpu", "#!/bin/sh\n"))}):
        _refused(_launch(root, tool, **named), root)


@pytest.mark.parametrize("kind", ["file", "directory", "dangling link"])
def test_an_unfinished_deploy_stops_the_launcher_before_it_does_anything_else(tmp_path, site,
                                                                              kind):
    root = tmp_path / "deployment"
    _executable(root / "container" / "sgpu-container", WRAPPER.read_text())
    _unfinished(root / "DEPLOYING", kind)
    image = _file(tmp_path / "elsewhere" / "sgpu.sif")
    for named in ({}, {"SGPU_SITE": str(site), "SGPU_SIF": str(image)}):
        done = _start(root, **named)
        _stopped(done, root)
        assert "no image" not in done.stderr, done.stderr


@pytest.mark.parametrize("kind", ["file", "directory", "dangling link"])
def test_an_unfinished_deploy_into_the_site_it_binds_stops_the_launcher(tmp_path, site, kind):
    root = tmp_path / "deployment"
    _executable(root / "container" / "sgpu-container", WRAPPER.read_text())
    _file(root / "container" / "sgpu.sif")
    _started(_start(root, SGPU_SITE=str(site)), root)
    _unfinished(site / "DEPLOYING", kind)
    _stopped(_start(root, SGPU_SITE=str(site)), root, site)


def _unfinished_deploy_rule(script: pathlib.Path) -> str:
    """The lines of ``script`` that refuse while DEPLOYING exists, with the variable that holds
    the tree, the script's name and the way it stops written the same way for every script."""
    found = re.search(r'^( *)if \[ -e "\$(\w+)/DEPLOYING" \].*?^\1fi$', script.read_text(),
                      re.M | re.S)
    assert found, "%s does not refuse while DEPLOYING exists" % script
    block = re.sub("^" + found.group(1), "", found.group(0), flags=re.M)
    rule = re.sub(r"\$%s\b" % found.group(2), "$TREE", block)
    return re.sub(r"^( +)(return|exit) 1$", r"\1stop", rule.replace(script.name + ":", "NAME:"),
                  flags=re.M)


def test_the_launcher_and_the_scripts_refuse_an_unfinished_deploy_by_one_rule():
    scripts = (WRAPPER, ROOT / "bin" / "store" / "env.sh", ROOT / "bin" / "sweep" / "env.sh")
    rules = {str(script.relative_to(ROOT)): _unfinished_deploy_rule(script) for script in scripts}
    assert len(set(rules.values())) == 1, rules


def _deploy_lock_rule(script: pathlib.Path) -> str:
    """The lines of ``script`` that take the shared lock on .deploy.lock, with the variable that
    holds the tree, the script's name and the way it stops written the same way for every
    script."""
    found = re.search(r'^( *)if \[ -e "\$(\w+)/\.deploy\.lock" \].*?^\1fi$', script.read_text(),
                      re.M | re.S)
    assert found, "%s takes no lock on .deploy.lock" % script
    block = re.sub("^" + found.group(1), "", found.group(0), flags=re.M)
    rule = re.sub(r"\$%s\b" % found.group(2), "$TREE", block)
    return re.sub(r"^( +)(return|exit) 1", r"\1stop", rule.replace(script.name + ":", "NAME:"),
                  flags=re.M)


def test_the_launcher_and_the_scripts_take_the_deploy_lock_by_one_rule():
    scripts = (WRAPPER, ROOT / "bin" / "store" / "env.sh", ROOT / "bin" / "sweep" / "env.sh")
    rules = {str(script.relative_to(ROOT)): _deploy_lock_rule(script) for script in scripts}
    assert len(set(rules.values())) == 1, rules


needs_flock = pytest.mark.skipif(shutil.which("flock") is None, reason="needs flock")


@pytest.mark.parametrize("probe, status, timeout_status", [
    ("1", "sleep", 137), ("1", "sleep", 124), ("0", "0", 137), ("0.5", "0", 137),
    ("1", "75", 137), ("x", "0", 137),
])
def test_container_deploy_lock_deadline(tmp_path, probe, status, timeout_status):
    root = tmp_path / "root"
    wrapper = _file(root / "container" / "sgpu-container")
    shutil.copy(WRAPPER, wrapper)
    _file(root / ".deploy.lock")
    image = _file(root / "container" / "sgpu.sif")
    tools = tmp_path / "tools"
    tools.mkdir()
    _executable(tools / "flock", "#!/bin/sh\n" + (
        "exec /bin/sleep 30\n" if status == "sleep" else "exit %s\n" % status))
    calls = tmp_path / "timeout.calls"
    _executable(tools / "timeout",
                '#!/bin/sh\nprintf "%s\\n" "$*" >> "%s"\n%s "$@"\n'
                'status=$?\ncase $status in 124|137) exit %s ;; esac\nexit "$status"\n'
                % ("%s", calls, shutil.which("timeout"), timeout_status))
    ran = tmp_path / "ran"
    runtime = _executable(tmp_path / "runtime", '#!/bin/sh\n: > "%s"\n' % ran)
    started = time.monotonic()
    done = subprocess.run(["bash", str(wrapper), "version"], capture_output=True, text=True,
                          timeout=20, env=child_env.environment(
                              {}, PATH="%s:/usr/bin:/bin" % tools, SGPU_SITE=str(root),
                              SGPU_SIF=str(image), SGPU_CONTAINER_RUNTIME=str(runtime),
                              SGPU_LOCK_PROBE_SECONDS=probe))
    assert time.monotonic() - started < 20
    if status == "sleep":
        assert done.returncode == 1, done.stderr
        assert ("sgpu-container: the lock service of %s did not answer in 11 s, so nothing "
                "keeps a deploy apart from running scripts, and nothing runs" % root) in done.stderr
    elif probe == "x":
        assert done.returncode == 1
        assert "SGPU_LOCK_PROBE_SECONDS" in done.stderr
        assert not calls.exists()
    elif status == "75":
        assert done.returncode == 1
        assert "a deploy into %s is under way" % root in done.stderr
    else:
        assert done.returncode == 0, done.stderr
        assert ran.exists()
        assert calls.exists() == (probe != "0")
        if probe == "0.5":
            assert "-s KILL 10.5 flock" in calls.read_text()
    if done.returncode:
        assert not ran.exists()


@needs_git
@pytest.mark.parametrize("probe, stage, timeout_status", [
    ("1", 1, 137), ("1", 2, 137), ("1", 3, 137),
    ("1", 1, 124), ("1", 2, 124), ("1", 3, 124),
    ("0", 0, 137), ("0.5", 0, 137), ("x", 0, 137),
])
def test_deploy_lock_deadline(tmp_path, checkout, probe, stage, timeout_status):
    count = tmp_path / "flock.count"
    calls = tmp_path / "timeout.calls"
    copied = tmp_path / "copied"
    flock = ('#!/bin/sh\nn=0\n[ ! -f "%s" ] || read n < "%s"\n'
             'n=$((n + 1))\necho "$n" > "%s"\n'
             '[ "$n" != "%s" ] || exec /bin/sleep 30\n'
             '[ "%s" != 3 ] || [ "$n" != 2 ] || exit 75\nexit 0\n'
             % (count, count, count, stage, stage))
    run = _deploying(tmp_path, checkout, _inspector(_labels(_git(checkout, "rev-parse", "HEAD"))),
                     args=["--wait", "2" if stage == 3 else "0"], copies=True,
                     SGPU_LOCK_PROBE_SECONDS=probe, stubs={
                         "flock": flock,
                         "timeout": '#!/bin/sh\nprintf "%s\\n" "$*" >> "%s"\n%s "$@"\n'
                         'status=$?\ncase $status in 124|137) exit %s ;; esac\nexit "$status"\n'
                         % ("%s", calls, shutil.which("timeout"), timeout_status),
                         "rsync": '#!/bin/sh\n: > "%s"\n' % copied})
    started = time.monotonic()
    done = subprocess.run(**run, capture_output=True, text=True, timeout=20)
    assert time.monotonic() - started < 20
    dest = tmp_path / "dest"
    if stage:
        assert done.returncode == 1, done.stderr
        assert ("deploy.sh: the lock service of %s did not answer in %s s, so nothing keeps "
                "a deploy apart from running scripts, and nothing was deployed"
                % (dest, 3 if stage == 3 else 1)) in done.stderr
        assert not copied.exists()
        assert not (dest / "DEPLOYING").exists()
        assert not (dest / "DEPLOYED").exists()
    elif probe == "x":
        assert done.returncode == 1
        assert "SGPU_LOCK_PROBE_SECONDS" in done.stderr
        assert not count.exists()
        assert not copied.exists()
    else:
        assert done.returncode == 0, done.stderr
        assert copied.exists()
        assert calls.exists() == (probe != "0")
        if probe == "0.5":
            assert "-s KILL 0.5 flock" in calls.read_text()


PAUSES = '#!/bin/sh\n: > "$SGPU_TEST_PAUSE.started"\nread _ <> "$SGPU_TEST_PAUSE"\n'

PAUSES_BEFORE_THE_MARKER = ('#!/bin/sh\ncase "$*" in */.DEPLOYED.*) : > "$DEPLOY_HOLD.held"; '
                            'read _ <> "$DEPLOY_HOLD" ;; esac\nexec %s "$@"\n')

LAUNCHERS = ("sgpu-container", "store", "sweep")


def _deployment(tmp_path, checkout) -> pathlib.Path:
    """A deployment that deploy.sh made from ``checkout`` with this tree's launchers."""
    for tool in ("store", "sweep"):
        shutil.copy(ROOT / "bin" / tool / "env.sh", _file(checkout / "bin" / tool / "env.sh"))
    for name in ("fslatency.sh", "fs_probe.py"):
        shutil.copy(ROOT / "bin" / "store" / name, checkout / "bin" / "store" / name)
    shutil.copy(WRAPPER, checkout / "container" / "sgpu-container")
    _git(checkout, "add", "-A")
    _git(checkout, "commit", "-q", "-m", "launchers")
    head = _git(checkout, "rev-parse", "HEAD")
    done = _deploy(tmp_path, checkout, _inspector(_labels(head)), copies=True)
    assert done.returncode == 0, done.stderr
    shutil.rmtree(tmp_path / "tools")
    return tmp_path / "dest"


def _launcher(root: pathlib.Path, launcher: str, pause: pathlib.Path | None = None) -> dict:
    """How to start ``launcher`` of the deployment ``root``: its sgpu-container, or a script that
    sources its bin/<launcher>/env.sh. Once it may run, it waits on the fifo ``pause`` when one
    is given, and otherwise records that it started in root.parent / "started"."""
    started = root.parent / "started"
    env = {"PATH": "/usr/bin:/bin", "HOME": str(root.parent), "SGPU_TEST_RECORD": str(started),
           "SGPU_TEST_PAUSE": str(pause or root.parent / "no-pause"),
           "SLURM_CONF": str(root.parent / "no-slurm" / "slurm.conf"),
           "JOBSTATS_DIR": str(root.parent / "no-jobstats")}
    env.update((name, str(root.parent / name)) for name in (
        "SGPU_SWEEP_BASE", "SGPU_SWEEP_DB", "SGPU_SWEEP_DB_REPLICAS", "SGPU_STORE_PARTS",
        "BACKFILL_DIR"))
    if launcher == "sgpu-container":
        runtime = _executable(root.parent / ("pauses" if pause else "recorder"),
                              PAUSES if pause else RECORDER)
        env["SGPU_CONTAINER_RUNTIME"] = str(runtime)
        args = [str(root / "container" / "sgpu-container"), "version"]
    else:
        then = ': > "$SGPU_TEST_PAUSE.started"; read _ <> "$SGPU_TEST_PAUSE"' if pause else (
            ': > "$SGPU_TEST_RECORD"')
        args = ["bash", "-c", '. "$1" >/dev/null || exit 3; %s' % then, "env",
                str(root / "bin" / launcher / "env.sh")]
    return {"args": args, "env": child_env.environment({}, **env)}


def _until(path: pathlib.Path, process: subprocess.Popen) -> None:
    waiting = time.monotonic() + 60
    while not path.exists() and process.poll() is None and time.monotonic() < waiting:
        time.sleep(0.1)
    assert path.exists(), "it never reached %s" % path.name


def _release(fifo: pathlib.Path, process: subprocess.Popen) -> None:
    if process.poll() is None:
        try:
            release = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
        except OSError:
            process.kill()
        else:
            os.write(release, b"go\n")
            os.close(release)


@needs_git
@needs_rsync
@needs_flock
@pytest.mark.parametrize("launcher", LAUNCHERS)
def test_a_running_launcher_keeps_a_deploy_waiting_until_it_ends(tmp_path, checkout, launcher):
    dest = _deployment(tmp_path, checkout)
    pause = tmp_path / "pause"
    os.mkfifo(pause)
    (checkout / "bin" / "run.sh").write_text("#!/bin/sh\necho new\n")
    _git(checkout, "commit", "-q", "-a", "-m", "a new script")
    head = _git(checkout, "rev-parse", "HEAD")
    running = subprocess.Popen(**_launcher(dest, launcher, pause), stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    deploy = None
    said = ""
    try:
        _until(pathlib.Path("%s.started" % pause), running)
        before = _state(dest)
        deploy = subprocess.Popen(**_deploying(tmp_path, checkout, _inspector(_labels(head)),
                                               copies=True),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert deploy.stderr is not None
        for line in deploy.stderr:
            said += line
            if "waiting up to 60s" in line:
                break
        assert ("deploy.sh: sgpu commands started from %s are running" % dest) in said, (
            "the deploy did not wait for the sgpu run from the deployment: %s" % said)
        assert _state(dest) == before, "the deploy changed the deployment while sgpu ran"
    finally:
        _release(pause, running)
        _, errors = running.communicate(timeout=60)
        rest = deploy.communicate(timeout=120)[1] if deploy else ""
    assert running.returncode == 0, errors
    assert deploy.returncode == 0, said + rest
    assert (dest / "bin" / "run.sh").read_text() == "#!/bin/sh\necho new\n"
    assert "commit       %s\n" % head in _deployed_cleanly(dest)


@needs_git
@needs_rsync
@needs_flock
def test_a_deploy_that_cannot_wait_longer_for_a_launcher_changes_nothing(tmp_path, checkout):
    dest = _deployment(tmp_path, checkout)
    pause = tmp_path / "pause"
    os.mkfifo(pause)
    head = _git(checkout, "rev-parse", "HEAD")
    running = subprocess.Popen(**_launcher(dest, "sgpu-container", pause),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        _until(pathlib.Path("%s.started" % pause), running)
        before = _state(dest)
        done = _deploy(tmp_path, checkout, _inspector(_labels(head)), copies=True,
                       args=["--wait", "0"])
        after = _state(dest)
    finally:
        _release(pause, running)
        running.communicate(timeout=60)
    assert done.returncode == 2, done.stdout + done.stderr
    assert ("deploy.sh: %s is still held after 0s" % (dest / ".deploy.lock")) in done.stderr, (
        done.stderr)
    assert after == before, "the refused deploy changed the deployment"


@needs_git
@needs_rsync
@needs_flock
def test_a_deploy_under_way_makes_every_new_launcher_refuse(tmp_path, checkout):
    """Even before the deploy writes DEPLOYING, a launcher started while it holds the lock
    refuses: it never runs from files a deploy is about to replace."""
    dest = _deployment(tmp_path, checkout)
    head = _git(checkout, "rev-parse", "HEAD")
    hold = tmp_path / "hold"
    os.mkfifo(hold)
    run = _deploying(tmp_path, checkout, _inspector(_labels(head)), copies=True, stubs={
        "mktemp": PAUSES_BEFORE_THE_MARKER % shlex.quote(shutil.which("mktemp") or "mktemp")})
    deploy = subprocess.Popen(**{**run, "env": {**run["env"], "DEPLOY_HOLD": str(hold)}},
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    refused = {}
    try:
        _until(pathlib.Path("%s.held" % hold), deploy)
        assert not (dest / "DEPLOYING").exists()
        launched = {launcher: subprocess.Popen(**_launcher(dest, launcher),
                                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                               text=True)
                    for launcher in LAUNCHERS}
        for launcher, process in launched.items():
            refused[launcher] = (process.communicate(timeout=60)[1], process.returncode)
        started = (tmp_path / "started").exists()
    finally:
        _release(hold, deploy)
        _, errors = deploy.communicate(timeout=120)
    assert not started, "a launcher ran while a deploy held the lock"
    for launcher, (said, status) in refused.items():
        name = "sgpu-container" if launcher == "sgpu-container" else "env.sh"
        assert status == (1 if launcher == "sgpu-container" else 3), (launcher, said)
        assert ("%s: a deploy into %s is under way" % (name, dest)) in said, (launcher, said)
    assert deploy.returncode == 0, errors


@needs_git
@needs_rsync
@needs_flock
def test_the_latency_sweep_lets_go_of_the_deploy_lock_and_a_store_script_keeps_it(tmp_path,
                                                                                checkout):
    """fslatency.sh runs no sgpu, and a probe stuck on a stalled filesystem would otherwise
    keep every deploy out for as long as it is stuck."""
    dest = _deployment(tmp_path, checkout)
    lock = dest / ".deploy.lock"
    holds = _executable(tmp_path / "python", (
        '#!/bin/sh\nfor fd in /proc/$$/fd/*; do\n'
        '    [ "$(readlink "$fd")" = "%s" ] && echo held\ndone > "$SGPU_TEST_RECORD"\nexit 0\n'
        % lock))
    record = tmp_path / "fds"
    env = _launcher(dest, "store")["env"]
    env.update(SGPU_PYTHON=str(holds), SGPU_TEST_RECORD=str(record),
               FSLATENCY_CSV=str(_file(tmp_path / "latency.csv")))
    done = subprocess.run([str(dest / "bin" / "store" / "fslatency.sh"), "--summary"], env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert record.read_text() == "", "the latency sweep handed the deploy lock to its probes"
    done = subprocess.run(["bash", "-c", '. "$1" || exit 3; "$SGPU_PYTHON"', "env",
                           str(dest / "bin" / "store" / "env.sh")], env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert record.read_text() == "held\n", "a store script ran without the deploy lock"


HOLDS_THE_LOCK = ('\nstatus=$?\nfor fd in /proc/$$/fd/*; do\n'
                  '    [ "$(readlink "$fd")" = "$0" ] && echo held\ndone\nexit $status\n')


@needs_git
@needs_rsync
@needs_flock
@pytest.mark.parametrize("name", ["dest", "it's a dest"])
def test_the_check_a_deploy_prints_runs_and_lets_go_of_the_deploy_lock(tmp_path, checkout, name):
    """Sourced straight into the operator's shell, env.sh would keep its shared lock open there,
    and every later deploy would wait for that shell to end."""
    shutil.copy(ROOT / "bin" / "sweep" / "env.sh", _file(checkout / "bin" / "sweep" / "env.sh"))
    shutil.copy(WRAPPER, checkout / "container" / "sgpu-container")
    _git(checkout, "add", "-A")
    _git(checkout, "commit", "-q", "-m", "launchers")
    head = _git(checkout, "rev-parse", "HEAD")
    deploying = _deploying(tmp_path, checkout, _inspector(_labels(head)), copies=True)
    dest = tmp_path / name
    deploying["args"][-1] = str(dest)
    done = subprocess.run(**deploying, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    shutil.rmtree(tmp_path / "tools")
    check, = [line.strip() for line in done.stdout.splitlines() if "bin/sweep/env.sh" in line]
    ran = subprocess.run(["bash", "-c", check + HOLDS_THE_LOCK,
                          str((dest / ".deploy.lock").resolve())],
                         env=_launcher(dest, "sgpu-container")["env"], cwd=str(tmp_path),
                         capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr
    assert _recorded(tmp_path / "started").command == [ENTRY_POINT, "sweep", "config"]
    assert "held" not in ran.stdout, "the check left the deploy lock open in the shell that ran it"


BUILD_TOOLS = ("awk", "cat", "cmp", "cp", "date", "df", "dirname", "find", "git", "grep",
               "hostname", "id", "ls", "mkdir", "mktemp", "readlink", "rm", "sed", "sort", "stat",
               "tail", "tar", "tr", "wc")

WRITES_IMAGE = '#!/bin/sh\n[ "$1" = build ] || exit 9\nprintf "sif\\n" > "$4"\n'

WRITES_NOTHING = '#!/bin/sh\n[ "$1" = build ] || exit 9\nexit 0\n'

QUEUE = '#!/bin/sh\nprintf "%s\\n" "$SGPU_SIF" > "$SGPU_TEST_RECORD"\n'

WRITES_LABELS_KEEPS_INPUTS = r'''#!/bin/sh
case "$1" in
    build)
        sed -n '/^%labels/,/^%/s/^ *\([A-Za-z_]*\) \(.*\)$/\1: \2/p' "$5" > "$4" &&
            cp -R .build-src "$4.inputs" && cp "$5" "$4.def" ;;
    inspect) cat "$2" ;;
    *) exit 9 ;;
esac
'''


@pytest.fixture
def builder(tmp_path):
    """A committed checkout holding the container scripts, sgpu.def and a package, and an
    empty directory to run build.sh from."""
    repo = tmp_path / "repo"
    _file(repo / "pyproject.toml").write_text("[project]\n")
    _file(repo / "src" / "sgpu" / "__init__.py").write_text("VERSION = 1\n")
    _file(repo / "bin" / "run.sh").write_text("#!/bin/sh\n")
    _file(repo / "configfiles" / "README.md").write_text("site\n")
    (repo / "container").mkdir()
    for name in ("build.sh", "deploy.sh", "sgpu.def"):
        shutil.copy(ROOT / "container" / name, repo / "container" / name)
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "first")
    (tmp_path / "invoked").mkdir()
    return repo


def _build(tmp_path, repo, runtime, in_job=True, stubs=None, args=(), **env):
    """build.sh run from ``invoked`` with ``runtime`` as the runtime and a stub for sbatch, so
    nothing reaches Slurm. ``stubs`` replaces more tools."""
    tools = tmp_path / "tools"
    tools.mkdir()
    scripts = {"sbatch": QUEUE, **(stubs or {})}
    for name in BUILD_TOOLS:
        if name not in scripts:
            (tools / name).symlink_to(shutil.which(name))
    for name, text in scripts.items():
        (tools / name).write_text(text)
        (tools / name).chmod(0o755)
    program = tmp_path / "runtime"
    program.write_text(runtime)
    program.chmod(0o755)
    settings = {**git_environment(tmp_path), "PATH": str(tools),
                "SGPU_CONTAINER_RUNTIME": str(program),
                "APPTAINER_CACHEDIR": str(tmp_path / "cache"),
                "SGPU_SLURM_LOGS": str(tmp_path / "logs"),
                "SGPU_TEST_RECORD": str(tmp_path / "queued")}
    if in_job:
        settings["SLURM_JOB_ID"] = "test-%d-%s" % (os.getpid(), tmp_path.name)
    settings.update(env)
    return subprocess.run([shutil.which("bash"), str(repo / "container" / "build.sh"), *args],
                          env=settings, cwd=str(tmp_path / "invoked"), capture_output=True,
                          text=True)


def _contents(repo: pathlib.Path) -> dict[str, str]:
    """The text of each file committed at HEAD, by path."""
    return {path: _git(repo, "show", "HEAD:%s" % path) for path in
            _git(repo, "ls-files").splitlines()}


def _frozen(image: pathlib.Path) -> dict[str, str]:
    """The text of each file the build handed the runtime, as the fake runtime copied them
    beside ``image``, by path."""
    inputs = image.with_name(image.name + ".inputs")
    return {str(path.relative_to(inputs)): path.read_text().strip()
            for path in inputs.rglob("*") if path.is_file()}


@needs_git
@needs_rsync
def test_a_clean_checkout_builds_its_commit_alone_and_the_image_deploys_verified(tmp_path,
                                                                                 builder):
    head = _git(builder, "rev-parse", "HEAD")
    built = _build(tmp_path, builder, WRITES_LABELS_KEEPS_INPUTS)
    assert built.returncode == 0, built.stdout + built.stderr
    image = builder / "container" / "sgpu.sif"
    labels = image.read_text().splitlines()
    assert "Built_from_commit: %s" % head in labels and "Source_files: committed" in labels
    assert _frozen(image) == _contents(builder)

    shutil.rmtree(tmp_path / "tools")
    done = _deploy(tmp_path, builder, WRITES_LABELS_KEEPS_INPUTS, via="SGPU_CONTAINER_RUNTIME",
                   copies=True)
    assert done.returncode == 0, done.stderr
    assert _texts(tmp_path / "dest" / "container") == {
        "sgpu.sif": image.read_text(),
        **{name: (builder / "container" / name).read_text() for name in ("build.sh", "sgpu.def")}}
    record = _deployed_cleanly(tmp_path / "dest")
    assert "image_label  %s\n" % head in record
    assert "provenance   verified\n" in record


@needs_git
@needs_rsync
def test_git_variables_naming_another_repository_change_neither_the_build_nor_the_deploy(
        tmp_path, builder):
    """Inherited variables that point git at a decoy repository reach neither build.sh nor
    deploy.sh: the image holds the checkout's own commit, the deploy verifies it, and the decoy
    is left alone."""
    head = _git(builder, "rev-parse", "HEAD")
    decoy = _decoy(tmp_path)
    named = {**_naming(decoy), "GIT_LITERAL_PATHSPECS": "1"}
    before = _snapshot(decoy)
    built = _build(tmp_path, builder, WRITES_LABELS_KEEPS_INPUTS, **named)
    assert built.returncode == 0, built.stdout + built.stderr
    image = builder / "container" / "sgpu.sif"
    assert "Built_from_commit: %s" % head in image.read_text().splitlines()
    assert _frozen(image) == _contents(builder)

    shutil.rmtree(tmp_path / "tools")
    done = _deploy(tmp_path, builder, WRITES_LABELS_KEEPS_INPUTS, via="SGPU_CONTAINER_RUNTIME",
                   copies=True, **named)
    assert done.returncode == 0, done.stderr
    record = _deployed_cleanly(tmp_path / "dest")
    assert "commit       %s\n" % head in record and "provenance   verified\n" in record, record
    changed = _changed(decoy, before)
    assert not changed, (
        "the build or the deploy changed the repository the environment named: %s" % changed)


@needs_git
@pytest.mark.parametrize("change, listed", [
    ("untracked module", "?? src/sgpu/local_extension.py"),
    ("changed module", " M src/sgpu/__init__.py"),
    ("changed definition", " M container/sgpu.def"),
])
def test_uncommitted_packaged_files_stop_the_build_and_never_reach_the_image(
        tmp_path, builder, change, listed):
    head = _git(builder, "rev-parse", "HEAD")
    if change == "untracked module":
        _file(builder / "src" / "sgpu" / "local_extension.py").write_text("EXTRA = 1\n")
    elif change == "changed module":
        (builder / "src" / "sgpu" / "__init__.py").write_text("VERSION = 2\n")
    else:
        definition = builder / "container" / "sgpu.def"
        definition.write_text(definition.read_text().replace("python:3.14", "python:3.13"))
    image = builder / "container" / "sgpu.sif"
    refused = _build(tmp_path, builder, WRITES_LABELS_KEEPS_INPUTS)
    assert refused.returncode == 2, refused.stdout
    assert listed in refused.stderr, refused.stderr
    assert "build the commit without them with --ignore-uncommitted" in refused.stderr
    assert not image.exists() and not list((builder / "container").glob(".build-*"))

    shutil.rmtree(tmp_path / "tools")
    built = _build(tmp_path, builder, WRITES_LABELS_KEEPS_INPUTS, args=["--ignore-uncommitted"])
    assert built.returncode == 0, built.stdout + built.stderr
    assert "--ignore-uncommitted was given, so the image leaves them out" in built.stderr
    assert _frozen(image) == _contents(builder), "the image holds files %s does not" % head
    assert "Built_from_commit: %s" % head in image.read_text().splitlines()
    committed = _contents(builder)["container/sgpu.def"]
    assert image.with_name("sgpu.sif.def").read_text().strip() == committed.replace(
        "@COMMIT@", head).replace("@SOURCE_FILES@", "committed")


@needs_git
def test_a_tree_that_is_not_a_git_checkout_is_not_built(tmp_path):
    """Not even when it lies inside another repository: git looks no higher than the tree."""
    plain = tmp_path / "plain"
    (plain / "container").mkdir(parents=True)
    for name in ("build.sh", "sgpu.def"):
        shutil.copy(ROOT / "container" / name, plain / "container" / name)
    (tmp_path / "invoked").mkdir()
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "around the tree")
    done = _build(tmp_path, plain, WRITES_IMAGE)
    assert done.returncode == 2, done.stdout
    assert "build.sh: found no commit to build in %s." % plain in done.stderr
    assert not (plain / "container" / "sgpu.sif").exists()


@needs_git
@pytest.mark.parametrize("rule", ["export-ignore", "export-subst", "text eol=crlf"])
def test_an_attribute_of_the_clone_that_changes_the_archive_stops_the_build(tmp_path, builder,
                                                                           rule):
    _file(builder / "src" / "sgpu" / "version.py").write_text("COMMIT = '$Format:%H$'\n")
    _git(builder, "add", "-A")
    _git(builder, "commit", "-q", "-m", "version")
    head = _git(builder, "rev-parse", "HEAD")
    _file(builder / ".git" / "info" / "attributes").write_text("/src/sgpu/version.py %s\n" % rule)
    done = _build(tmp_path, builder, WRITES_LABELS_KEEPS_INPUTS)
    assert done.returncode == 2, done.stdout
    assert ("build.sh: git archive of commit %s wrote files that are not the commit's:\n"
            "    src/sgpu/version.py\n" % head) in done.stderr, done.stderr
    assert not (builder / "container" / "sgpu.sif").exists()
    assert not list((builder / "container").glob(".build-*"))


@needs_git
def test_a_commit_with_a_link_and_an_executable_file_matches_its_archive(tmp_path, builder):
    (builder / "src" / "sgpu" / "alias.py").symlink_to("__init__.py")
    _executable(builder / "src" / "sgpu" / "tool.py", "#!/bin/sh\n")
    _git(builder, "add", "-A")
    _git(builder, "commit", "-q", "-m", "link and tool")
    done = _build(tmp_path, builder, WRITES_LABELS_KEEPS_INPUTS)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (builder / "container" / "sgpu.sif.inputs" / "src" / "sgpu" / "alias.py").is_symlink()


def _function(script: pathlib.Path, name: str) -> str:
    match = re.search(r"^%s\(\) \{\n.*?^\}$" % name, script.read_text(), re.M | re.S)
    assert match, "%s has no function %s" % (script.name, name)
    return match.group(0)


def test_the_build_and_the_deploy_check_an_archive_the_same_way():
    assert (_function(ROOT / "container" / "build.sh", "paths_unlike_commit")
            == _function(ROOT / "container" / "deploy.sh", "paths_unlike_commit"))


def _export_rules(repo: pathlib.Path, home: pathlib.Path) -> list[str]:
    """Each tracked file that git archive leaves out or rewrites because of the repository's
    own attributes, with the attribute that does it."""
    env = git_environment(home)
    files = subprocess.run(["git", "-C", str(repo), "ls-files", "-z"], env=env,
                           capture_output=True, check=True).stdout
    fields = subprocess.run(["git", "-C", str(repo), "check-attr", "-z", "--stdin",
                             "export-ignore", "export-subst"], input=files, env=env,
                            capture_output=True, check=True).stdout.decode().split("\0")[:-1]
    return ["%s: %s" % (path, attribute)
            for path, attribute, value in zip(fields[::3], fields[1::3], fields[2::3])
            if value not in ("unspecified", "unset")]


@needs_git
def test_git_archive_of_a_commit_of_this_repository_holds_exactly_that_commit(tmp_path):
    if subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-dir"],
                      env=git_environment(tmp_path), capture_output=True).returncode:
        pytest.skip("not a git checkout")
    rules = _export_rules(ROOT, tmp_path)
    assert not rules, (
        "container/build.sh and container/deploy.sh take a commit with git archive and say "
        "that the image or the deployment holds exactly that commit. git archive leaves out "
        "files marked export-ignore and rewrites files marked export-subst, so that would no "
        "longer be true. Remove these attributes: %s" % ", ".join(rules))


@needs_git
def test_the_archive_guard_finds_the_attributes_that_change_an_archive(tmp_path):
    repo = tmp_path / "repo"
    _file(repo / "src" / "kept.py").write_text("KEPT = 1\n")
    _file(repo / "src" / "left_out.py").write_text("LEFT_OUT = 1\n")
    _file(repo / "src" / "version.py").write_text("COMMIT = '$Format:%H$'\n")
    _file(repo / ".gitattributes").write_text("/src/version.py export-subst\n")
    _file(repo / "src" / ".gitattributes").write_text("left_out.py export-ignore\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "first")
    assert sorted(_export_rules(repo, tmp_path)) == ["src/left_out.py: export-ignore",
                                                     "src/version.py: export-subst"]
    archive = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", "HEAD"],
                             env=git_environment(tmp_path), capture_output=True,
                             check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        names = tar.getnames()
        version = tar.extractfile("src/version.py")
        assert version is not None
        assert "src/left_out.py" not in names and "src/kept.py" in names
        assert version.read().decode() == "COMMIT = '%s'\n" % _git(repo, "rev-parse", "HEAD")


@needs_git
@pytest.mark.parametrize("named", ["review.sif", "images/review.sif"])
def test_a_relative_image_path_is_written_where_it_was_asked_for_and_kept(tmp_path, builder,
                                                                         named):
    (tmp_path / "invoked" / "images").mkdir()
    done = _build(tmp_path, builder, WRITES_IMAGE, SGPU_SIF=named)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "invoked" / named).read_text() == "sif\n"
    assert not list((builder / "container").glob(".build-*")), "the frozen inputs were kept"


@needs_git
def test_an_absolute_or_default_image_path_is_written_as_given(tmp_path, builder):
    chosen = tmp_path / "elsewhere.sif"
    done = _build(tmp_path, builder, WRITES_IMAGE, SGPU_SIF=str(chosen))
    assert done.returncode == 0, done.stdout + done.stderr
    assert chosen.read_text() == "sif\n"
    shutil.rmtree(tmp_path / "tools")
    done = _build(tmp_path, builder, WRITES_IMAGE)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (builder / "container" / "sgpu.sif").read_text() == "sif\n"


@needs_git
def test_a_build_that_leaves_no_image_fails(tmp_path, builder):
    done = _build(tmp_path, builder, WRITES_NOTHING, SGPU_SIF="review.sif")
    assert done.returncode == 1, done.stdout
    assert ("build.sh: the runtime reported success, but there is no image at %s"
            % (tmp_path / "invoked" / "review.sif")) in done.stderr


@needs_git
def test_the_queued_build_is_given_the_image_path_resolved_where_it_was_asked_for(
        tmp_path, builder):
    done = _build(tmp_path, builder, WRITES_IMAGE, in_job=False, SGPU_SIF="review.sif")
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "queued").read_text() == "%s\n" % (tmp_path / "invoked" / "review.sif")


STAMP = "2026-11-11T120000Z"

STOPPED_CLOCK = '#!/bin/sh\ncase "$*" in *%%H%%M%%S*) echo %s ;; *) exec %s "$@" ;; esac\n'

QUEUE_FROZEN = ('#!/bin/sh\nfor a; do case "$a" in --export=*) '
                'printf "%s\\n" "${a##*SGPU_FROZEN=}" >> "$SGPU_TEST_RECORD" ;; esac; done\n')


@needs_git
def test_builds_in_the_same_second_freeze_into_directories_of_their_own(tmp_path, builder):
    stubs = {"date": STOPPED_CLOCK % (STAMP, shutil.which("date")), "sbatch": QUEUE_FROZEN}
    for _ in range(2):
        done = _build(tmp_path, builder, WRITES_IMAGE, in_job=False, stubs=stubs)
        assert done.returncode == 0, done.stdout + done.stderr
        shutil.rmtree(tmp_path / "tools")
    queued = (tmp_path / "queued").read_text().splitlines()
    assert len(queued) == 2 and all(".build-%s" % STAMP in path for path in queued), queued
    assert queued[0] != queued[1], "two queued builds share one set of frozen inputs"

    built = _build(tmp_path, builder, WRITES_IMAGE, stubs=stubs)
    assert built.returncode == 0, built.stdout + built.stderr
    for frozen in queued:
        assert (pathlib.Path(frozen) / "sgpu.def").is_file(), (
            "a finished build removed the inputs of a build still queued")


SPOOLS = ('#!/bin/sh\nfor a; do case "$a" in --export=*) frozen=${a##*SGPU_FROZEN=} ;; esac; '
          'script=$a; done\n'
          'cp "$script" "$SGPU_TEST_SPOOL/slurm_script" || exit 1\n'
          'printf "%s\\n" "$frozen" > "$SGPU_TEST_SPOOL/frozen"\n'
          'printf "%s\\n" "$SGPU_SIF" > "$SGPU_TEST_SPOOL/image"\n')


def _queue(tmp_path, repo, spool: pathlib.Path) -> pathlib.Path:
    """build.sh run outside a job from ``invoked``, with an sbatch that copies the script it is
    given into ``spool``, as Slurm does, and the frozen inputs build.sh named."""
    spool.mkdir()
    shutil.rmtree(tmp_path / "tools", ignore_errors=True)
    done = _build(tmp_path, repo, WRITES_LABELS_KEEPS_INPUTS, in_job=False,
                  stubs={"sbatch": SPOOLS}, SGPU_TEST_SPOOL=str(spool))
    assert done.returncode == 0, done.stdout + done.stderr
    return pathlib.Path((spool / "frozen").read_text().strip())


def _spooled(tmp_path, spool: pathlib.Path, **env) -> subprocess.CompletedProcess:
    """The queued build as Slurm starts it: the spooled copy of build.sh, from a directory that
    holds no checkout, with what build.sh exported to sbatch and SLURM_SUBMIT_DIR naming
    ``invoked``, where it was run."""
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir(exist_ok=True)
    settings = {**git_environment(tmp_path), "PATH": str(tmp_path / "tools"),
                "SGPU_CONTAINER_RUNTIME": str(tmp_path / "runtime"),
                "APPTAINER_CACHEDIR": str(tmp_path / "cache"),
                "SLURM_JOB_ID": "test-%d-%s-job" % (os.getpid(), tmp_path.name),
                "SLURM_SUBMIT_DIR": str(tmp_path / "invoked"),
                "SGPU_FROZEN": (spool / "frozen").read_text().strip(),
                "SGPU_SIF": (spool / "image").read_text().strip()}
    settings.update(env)
    return subprocess.run([shutil.which("bash"), str(spool / "slurm_script")], env=settings,
                          cwd=str(unrelated), capture_output=True, text=True)


@needs_git
def test_a_build_queued_from_another_directory_builds_from_its_frozen_inputs(tmp_path,
                                                                            builder):
    head = _git(builder, "rev-parse", "HEAD")
    committed = _contents(builder)
    frozen = _queue(tmp_path, builder, tmp_path / "spool")
    assert frozen.parent == builder / "container"
    built = _spooled(tmp_path, tmp_path / "spool")
    assert built.returncode == 0, built.stdout + built.stderr
    image = builder / "container" / "sgpu.sif"
    assert "Built_from_commit: %s" % head in image.read_text().splitlines()
    assert _frozen(image) == committed


@needs_git
@pytest.mark.parametrize("change, said", [
    ("a frozen file", "are not those of commit"),
    ("an added file", "are not those of commit"),
    ("the definition", "is not the definition of commit"),
    ("the commit", "names no commit of"),
])
def test_a_queued_build_refuses_frozen_inputs_changed_after_they_were_frozen(tmp_path, builder,
                                                                           change, said):
    frozen = _queue(tmp_path, builder, tmp_path / "spool")
    if change == "a frozen file":
        (frozen / ".build-src" / "src" / "sgpu" / "__init__.py").write_text("VERSION = 9\n")
    elif change == "an added file":
        _file(frozen / ".build-src" / "src" / "sgpu" / "extra.py")
    elif change == "the definition":
        definition = frozen / "sgpu.def"
        definition.write_text(definition.read_text() + "%post\n    true\n")
    else:
        (frozen / "commit").write_text("0" * 40 + "\n")
    refused = _spooled(tmp_path, tmp_path / "spool")
    assert refused.returncode == 2, refused.stdout
    assert said in refused.stderr and "Run build.sh again." in refused.stderr, refused.stderr
    assert not (builder / "container" / "sgpu.sif").exists()
    assert (frozen / ".build-src").is_dir(), "the refused build removed what it was given"


@needs_git
@pytest.mark.parametrize("named", ["another name", "a link", "a relative path", "a dot-dot"])
def test_a_build_refuses_a_frozen_directory_build_sh_did_not_make(tmp_path, builder, named):
    frozen = _queue(tmp_path, builder, tmp_path / "spool")
    container = builder / "container"
    if named == "another name":
        given = str(container / "inputs")
        shutil.copytree(frozen, given)
    elif named == "a link":
        given = str(container / ".build-link")
        os.symlink(frozen, given)
    elif named == "a relative path":
        given = os.path.relpath(frozen, tmp_path / "unrelated")
    else:
        given = str(container / ".." / "container" / frozen.name)
    before = _snapshot(container)
    refused = _spooled(tmp_path, tmp_path / "spool", SGPU_FROZEN=given)
    assert refused.returncode == 2, refused.stdout
    assert ("build.sh: SGPU_FROZEN=%s is not a directory that build.sh froze" % given
            in refused.stderr), refused.stderr
    assert _snapshot(container) == before


@needs_git
def test_a_build_queued_for_days_keeps_its_inputs_and_builds_from_them(tmp_path, builder):
    """No later submission or build removes the frozen inputs of a build still queued, however
    old they are, and the queued build then builds the commit it froze."""
    first = _git(builder, "rev-parse", "HEAD")
    committed = _contents(builder)
    aged = _queue(tmp_path, builder, tmp_path / "spool")
    long_ago = time.time() - 5 * 86400
    for path in [aged, *aged.rglob("*")]:
        os.utime(path, (long_ago, long_ago), follow_symlinks=False)
    (builder / "src" / "sgpu" / "__init__.py").write_text("VERSION = 2\n")
    _git(builder, "commit", "-q", "-a", "-m", "second")
    later = _queue(tmp_path, builder, tmp_path / "later-spool")
    shutil.rmtree(tmp_path / "tools")
    other = _build(tmp_path, builder, WRITES_LABELS_KEEPS_INPUTS, SGPU_SIF=str(tmp_path / "o.sif"))
    assert other.returncode == 0, other.stdout + other.stderr
    for frozen in (aged, later):
        assert (frozen / "sgpu.def").is_file(), "another run removed the inputs of a queued build"

    built = _spooled(tmp_path, tmp_path / "spool")
    assert built.returncode == 0, built.stdout + built.stderr
    image = builder / "container" / "sgpu.sif"
    assert "Built_from_commit: %s" % first in image.read_text().splitlines()
    assert _frozen(image) == committed
    assert not aged.exists() and (later / "sgpu.def").is_file()


FAILS = '#!/bin/sh\n[ "$1" = build ] || exit 9\nexit 1\n'


@needs_git
@pytest.mark.parametrize("ending, status", [("the runtime fails", 1), ("no runtime", 2)])
def test_a_build_that_ends_removes_its_own_inputs_and_no_others(tmp_path, builder, ending,
                                                                 status):
    queued = _queue(tmp_path, builder, tmp_path / "spool")
    shutil.rmtree(tmp_path / "tools")
    unset = {"SGPU_CONTAINER_RUNTIME": ""} if ending == "no runtime" else {}
    done = _build(tmp_path, builder, FAILS, **unset)
    assert done.returncode == status, done.stdout + done.stderr
    removed = re.findall(r"^removed: (\S+)  \(the frozen inputs of this build\)$", done.stdout,
                         re.M)
    assert len(removed) == 1 and removed[0] != str(queued), done.stdout
    assert list((builder / "container").glob(".build-*")) == [queued]


@needs_git
def test_a_submission_sbatch_refuses_keeps_its_inputs_and_names_them(tmp_path, builder):
    refuses = "#!/bin/sh\necho 'sbatch: error: invalid partition specified' >&2\nexit 1\n"
    done = _build(tmp_path, builder, WRITES_IMAGE, in_job=False, stubs={"sbatch": refuses})
    assert done.returncode == 1, done.stdout
    [frozen] = (builder / "container").glob(".build-*")
    assert "build.sh: sbatch exited 1, so the build may not be queued" in done.stderr, done.stderr
    assert "inputs stay at %s;" % frozen in done.stderr, done.stderr


NESTED_BUILD = ('#!/bin/sh\n[ "$1" = build ] || exit 9\n'
                'printf "%%s\\n" "$APPTAINER_TMPDIR" >> "$SGPU_TEST_RECORD"\n'
                'if [ -n "$SGPU_TEST_NESTED" ]; then\n'
                '    SGPU_SIF="$SGPU_TEST_NESTED" SGPU_TEST_NESTED= %s "$SGPU_TEST_BUILD" || exit 8\n'
                '    [ -d "$APPTAINER_TMPDIR" ] || exit 7\n'
                'fi\n'
                'printf "sif\\n" > "$4"\n')


@needs_git
def test_a_build_that_ends_leaves_the_scratch_of_another_in_the_same_job(tmp_path, builder):
    job = "test-%d-%s-shared" % (os.getpid(), tmp_path.name)
    first, second = tmp_path / "first.sif", tmp_path / "second.sif"
    done = _build(tmp_path, builder, NESTED_BUILD % shutil.which("bash"), SLURM_JOB_ID=job,
                  SGPU_SIF=str(first), SGPU_TEST_NESTED=str(second),
                  SGPU_TEST_BUILD=str(builder / "container" / "build.sh"))
    assert done.returncode != 7, "the build that ended first removed the other's scratch"
    assert done.returncode == 0, done.stdout + done.stderr
    scratch = (tmp_path / "queued").read_text().splitlines()
    assert len(scratch) == 2 and scratch[0] != scratch[1], scratch
    assert all(path.startswith("/tmp/sgpu-sif-%s." % job) for path in scratch), scratch
    assert first.read_text() == second.read_text() == "sif\n"
    assert not [path for path in scratch if os.path.exists(path)], "a build left its scratch"
