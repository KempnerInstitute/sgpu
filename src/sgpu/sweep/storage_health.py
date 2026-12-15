import contextlib
import os
import re
import signal
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

from sgpu import _cliutil

SCRIPT = os.path.join("bin", "health", "fs_health.sh")

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_FINDING = re.compile(r"^\s*(CRIT|WARN)\s+(.*\S)")

REAP_SECONDS = 5.0


def script_path() -> str | None:
    root = _cliutil.repo_root(__file__, "src", "sgpu", "sweep", "storage_health.py")
    return os.path.join(root, SCRIPT) if root else None


def configured_script(configured: str = "") -> str | None:
    """The storage check to run: [health] storage_script, resolved beside the health config.

    Only the empty string is unset, which means bin/health/fs_health.sh of a source checkout,
    and nothing in an installed copy. [health] refuses a value that is not a string when it
    loads, so false, 0 or [] never selects that script.
    """
    if configured == "":
        return script_path()
    if os.path.isabs(configured):
        return configured
    from . import settings

    found = settings.find_health_config() or settings.find_config()
    return os.path.join(os.path.dirname(found) or ".", configured)


def findings(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {"crit": [], "warn": []}
    for line in _ANSI.sub("", text).splitlines():
        match = _FINDING.match(line)
        if match:
            out[match.group(1).lower()].append(match.group(2))
    return out


def _failed(message: str) -> dict:
    return {"exit": None, "crit": [message], "warn": []}


def _stopped(proc: subprocess.Popen, timeout: float, name: str) -> dict:
    """Kill a check that ran past its time; give up on one that will not go away.

    A process stuck in uninterruptible I/O can outlive SIGKILL and keep its output open, so
    draining is bounded by ``REAP_SECONDS`` too. A process still there then is reaped by a
    background thread whenever it exits, and the round does not wait for it.
    """
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    try:
        proc.communicate(timeout=REAP_SECONDS)
    except subprocess.TimeoutExpired:
        if proc.stdout is not None:
            proc.stdout.close()
        threading.Thread(target=proc.wait, daemon=True).start()
        return _failed("%s did not finish in %gs and was still running %gs after it was killed"
                       % (name, timeout, REAP_SECONDS))
    return _failed("%s did not finish in %gs" % (name, timeout))


def check_path(script: str, path: str, timeout: float, scan_procs: bool = False) -> dict:
    """exit is 0 healthy, 1 warnings, 2 critical, None when the script could not finish."""
    name = os.path.basename(script)
    cmd = [os.path.abspath(script), "-f", path, "-t", str(max(int(timeout // 4), 5))]
    if not scan_procs:
        cmd.append("--no-procs")
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                universal_newlines=True, start_new_session=True)
    except OSError as exc:
        return _failed("%s could not start: %s" % (name, exc))
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        return _stopped(proc, timeout, name)
    return dict(findings(out or ""), exit=proc.returncode)


_CACHE: dict[tuple, dict] = {}


def snapshot(paths: list[str], timeout: float, scan_procs: bool = False,
             script: str | None = None) -> dict:
    """Probes run in parallel, once per process: the paths do not depend on the partition."""
    if not paths:
        return {}
    script = script or script_path()
    key = (script, tuple(paths), timeout, scan_procs)
    if key not in _CACHE:
        if not script or not os.path.exists(script):
            _CACHE[key] = {p: _failed("no storage check script at %s; set [health] "
                                      "storage_script" % (script or "<unset>"))
                           for p in paths}
        elif not (os.path.isfile(script) and os.access(script, os.X_OK)):
            _CACHE[key] = {p: _failed("the storage check %s is not an executable file; make it "
                                      "executable, or set [health] storage_script to a program "
                                      "that is" % script)
                           for p in paths}
        else:
            with ThreadPoolExecutor(max_workers=len(paths)) as pool:
                results = pool.map(lambda p: check_path(script, p, timeout, scan_procs), paths)
                _CACHE[key] = dict(zip(paths, results))
    return {"storage_status": _CACHE[key]}
