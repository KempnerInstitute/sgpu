"""The environment of a child process a test starts: Slurm, mail, the network and the
checkout's configuration refused.

A stub stands first on PATH for each command in STUBBED. It records its arguments in a marker
named after itself, says that it refused, and exits with REFUSED, so a child that reaches for
the scheduler, the mail system or the network fails instead of reaching the real one.
"""

import os
import pathlib
import shlex
import tempfile

SLURM_COMMANDS = frozenset({"sacct", "sacctmgr", "salloc", "sbatch", "scancel", "scontrol",
                            "sdiag", "sinfo", "squeue", "srun"})

STUBBED = SLURM_COMMANDS | {"curl", "jobstats", "sendmail", "wget"}

PROXY_VARIABLES = ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                   "ALL_PROXY")

FOLDER_VARIABLE = "TESTS_CHILD_STUBS"

REFUSED = 97

SIGNATURE = "refused by the test stubs"

_NETWORK = PROXY_VARIABLES + ("no_proxy", "NO_PROXY", "SGPU_SCOPE_PROM_URL")

CONFIG_FILES = {"SGPU_SCOPE_CONFIG": "scope.toml", "SGPU_STORE_CONFIG": "store.toml",
                "SGPU_SWEEP_CONFIG": "sweep.toml",
                "SGPU_SWEEP_HEALTH_CONFIG": "sweep-health-gate.toml",
                "SGPU_SWEEP_ENFORCE_CONFIG": "sweep-enforce.toml",
                "SGPU_SWEEP_EMAIL_CONFIG": "sweep-email.toml", "SGPU_VIEW_CONFIG": "view.toml"}


def empty_configs() -> dict[str, str]:
    """A new folder of empty configuration files, one per variable of CONFIG_FILES, by variable."""
    folder = pathlib.Path(tempfile.mkdtemp(prefix="config-", dir=os.environ[FOLDER_VARIABLE]))
    for name in CONFIG_FILES.values():
        (folder / name).write_text("")
    return {variable: str(folder / name) for variable, name in CONFIG_FILES.items()}


def write_stubs(folder: pathlib.Path) -> pathlib.Path:
    """``folder`` with a stub for each name in STUBBED in its bin/ and an empty ran/ beside it."""
    (folder / "bin").mkdir(parents=True)
    (folder / "ran").mkdir()
    for name in sorted(STUBBED):
        stub = folder / "bin" / name
        stub.write_text("#!/bin/sh\nprintf '%%s\\n' \"$*\" >> %s\necho %s >&2\nexit %d\n" % (
            shlex.quote(str(folder / "ran" / name)),
            shlex.quote("%s: %s; fake it at its boundary" % (name, SIGNATURE)), REFUSED))
        stub.chmod(0o755)
    return folder


def taken(folder) -> dict[str, str]:
    """The arguments each stub in ``folder`` was run with, by name; the markers are removed."""
    found = {}
    for marker in sorted(pathlib.Path(folder, "ran").iterdir()):
        found[marker.name] = marker.read_text()
        marker.unlink()
    return found


def first_on_path(path: str, folder) -> str:
    """``path`` with the stubs of ``folder`` moved to its front."""
    stubs = str(pathlib.Path(folder, "bin"))
    return os.pathsep.join([stubs] + [entry for entry in path.split(os.pathsep)
                                      if entry and entry != stubs])


def environment(base=None, *, first=(), searched=(), **given: str) -> dict[str, str]:
    """``base``, this process's environment by default, with ``given`` on top.

    PATH runs through ``first``, the test's own stand-ins, then the stubs, then the rest of the
    PATH given or inherited. It names no Prometheus endpoint and no proxy unless ``given`` does,
    and with no proxy given a request goes straight to its host, never through one the system
    names. Each variable of CONFIG_FILES that ``given`` leaves out and ``base`` leaves empty
    names an empty file of empty_configs, so no tool falls back to the configfiles/ of the
    checkout it runs from. The health gate's falls back as the tool does once that search is
    left out: to sweep-health-gate.toml beside a sweep.toml the test names, else to that
    sweep.toml whole. A variable in ``searched`` that ``given`` leaves out is left unset
    instead, for a test of that search.
    """
    env = {name: value for name, value in (os.environ if base is None else base).items()
           if name not in _NETWORK}
    env.update(given)
    unnamed = [variable for variable in CONFIG_FILES
               if variable not in searched and variable not in given and not env.get(variable)]
    if unnamed:
        empty = empty_configs()
        env.update((variable, empty[variable]) for variable in unnamed)
    sweep = env.get("SGPU_SWEEP_CONFIG", "")
    if ("SGPU_SWEEP_HEALTH_CONFIG" in unnamed and "SGPU_SWEEP_CONFIG" not in unnamed
            and os.path.isfile(sweep)):
        beside = os.path.join(os.path.dirname(sweep), CONFIG_FILES["SGPU_SWEEP_HEALTH_CONFIG"])
        env["SGPU_SWEEP_HEALTH_CONFIG"] = beside if os.path.isfile(beside) else sweep
    for variable in searched:
        if variable not in given:
            env.pop(variable, None)
    if not any(name in given for name in PROXY_VARIABLES):
        env.update(no_proxy="*", NO_PROXY="*")
    rest = first_on_path(env.get("PATH", ""), os.environ[FOLDER_VARIABLE])
    env["PATH"] = os.pathsep.join([str(entry) for entry in first] + [rest])
    return env
