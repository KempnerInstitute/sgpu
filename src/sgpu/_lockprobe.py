"""A bounded check, in a child process, that a directory's filesystem answers file locks."""

import os
import re
import signal
import subprocess
import sys
import time

PROBE_ENV = "SGPU_LOCK_PROBE_SECONDS"

DEFAULT_SECONDS = 15.0

PROBE_NAME = ".sgpu-lockprobe"

CHILD_CODE = (
    "import errno, fcntl, os, sys\n"
    "fd = os.open(sys.argv[1], int(sys.argv[2]), 0o644)\n"
    "try:\n"
    "    try:\n"
    "        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)\n"
    "    except BlockingIOError:\n"
    "        pass\n"
    "    fcntl.flock(fd, fcntl.LOCK_UN)\n"
    "    try:\n"
    "        fcntl.lockf(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)\n"
    "    except OSError as exc:\n"
    "        if exc.errno not in (errno.EACCES, errno.EAGAIN):\n"
    "            raise\n"
    "    fcntl.lockf(fd, fcntl.LOCK_UN)\n"
    "finally:\n"
    "    os.close(fd)\n")

_PASSED: set = set()

_ABANDONED: list = []


class Stalled(OSError):
    """The probe did not end before the deadline."""


class Refused(OSError):
    """The probe ended with an error."""


def deadline() -> float:
    """The seconds a probe may take, from the environment; 0 turns the check off."""
    raw = os.environ.get(PROBE_ENV, "")
    if not raw:
        return DEFAULT_SECONDS
    if re.fullmatch(r"[0-9]+(\.[0-9]+)?", raw) is None:
        raise ValueError("%s must be a number of seconds, 0 or more, not %r"
                         % (PROBE_ENV, raw)) from None
    value = float(raw)
    if not value >= 0 or value == float("inf"):
        raise ValueError("%s must be a number of seconds, 0 or more, not %r" % (PROBE_ENV, raw))
    return value


def _detail(err: bytes) -> str:
    lines = [line.strip() for line in err.decode("utf-8", "replace").splitlines()
             if line.strip()]
    return lines[-1] if lines else "exit status unknown"


def _stop(child: subprocess.Popen) -> None:
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except OSError:
        pass
    try:
        child.wait(timeout=1)
    except subprocess.TimeoutExpired:
        _ABANDONED.append(child)
    finally:
        child.stderr.close()


def check(directory: str, existing: str | None = None) -> float | None:
    """Probe the file locks of directory once per process, and return the seconds it took."""
    limit = deadline()
    if limit == 0:
        return None
    key = os.path.realpath(directory)
    if key in _PASSED:
        return None
    path = os.path.join(directory, PROBE_NAME) if existing is None else existing
    flags = os.O_RDONLY | os.O_CREAT if existing is None else os.O_RDONLY
    started = time.monotonic()
    try:
        child = subprocess.Popen(
            [sys.executable, "-I", "-c", CHILD_CODE, path, str(flags)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            start_new_session=True)
    except OSError as exc:
        raise Refused("the probe could not start: %s" % exc) from exc
    try:
        _out, err = child.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        _stop(child)
        raise Stalled("the file locks of %s did not answer in %g s" % (directory, limit))
    except BaseException:
        _stop(child)
        raise
    took = time.monotonic() - started
    if child.returncode != 0:
        raise Refused(_detail(err) if err else "exit status %d" % child.returncode)
    _PASSED.add(key)
    return took


def stalled_message(directory: str) -> str:
    """The one-line refusal for a probe that did not answer in time."""
    return ("the file locks of %s did not answer in %g s, so nothing was opened or written. "
            "The lock service of that filesystem is down or slow: run again later. "
            "%s sets the wait and 0 turns the check off." % (directory, deadline(), PROBE_ENV))


def refused_message(directory: str, exc: BaseException) -> str:
    """The one-line refusal for a probe that ended with an error."""
    return "%s cannot take a file lock (%s), so nothing was opened or written." % (directory, exc)


def explain(directory: str, exc: BaseException) -> str:
    """The message for an error that check raised."""
    if isinstance(exc, Stalled):
        return stalled_message(directory)
    if isinstance(exc, Refused):
        return refused_message(directory, exc)
    return str(exc)
