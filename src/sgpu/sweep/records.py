import calendar
import datetime
import fnmatch
import json
import os
import re
import tempfile
import time
from typing import TextIO

try:
    import tomllib as _toml
except ModuleNotFoundError:
    import tomli as _toml

from sgpu import _epoch
from sgpu._cliutil import present


def utcnow(when: float | None = None) -> str:
    """``when``, or now, in UTC; ``?`` for a time the platform cannot show."""
    if when is None:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return _epoch.formatted("%Y-%m-%dT%H:%M:%SZ", when, utc=True) or "?"


INSTANT_RE = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", re.ASCII)

DISPLAY_FORMAT = "%Y-%m-%d %H:%M:%S %Z"


def is_instant(value) -> bool:
    return isinstance(value, str) and bool(INSTANT_RE.match(value))


def resolve_zone(name: str = ""):
    name = (name or "").strip()
    if not name or name.lower() == "local":
        return None
    if name.upper() == "UTC":
        return datetime.timezone.utc
    try:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
    except ImportError:
        raise ValueError("%r needs the zoneinfo module; use UTC or leave it unset" % name)
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError("%r is not a timezone. Use an IANA name such as "
                         "America/New_York, or UTC, or leave it unset for this machine's "
                         "own zone." % name)


def in_zone(when: str, zone=None) -> str:
    if not is_instant(when):
        return when
    utc = datetime.datetime.strptime(when, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=datetime.timezone.utc)
    return utc.astimezone(zone).strftime(DISPLAY_FORMAT)


def stamp(when: str) -> str:
    return when.replace(":", "").replace("-", "")


def epoch_of(when: str) -> int | None:
    """The epoch of a time written as :func:`utcnow` writes it, or None for anything else."""
    found = _epoch.read_time(when, "%Y-%m-%dT%H:%M:%SZ")
    return None if found is None else calendar.timegm(found)


def age_of(when: str) -> float | None:
    at = epoch_of(when)
    return None if at is None else time.time() - at


def as_words(seconds: float) -> str:
    minutes = int(seconds // 60)
    hours, minutes = divmod(minutes, 60)
    return "%dh%02dm" % (hours, minutes) if hours else "%dm" % minutes


def read_jsonl(path: str) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def listed(directory: str, pattern: str) -> list[str]:
    """The paths in ``directory`` whose names match the glob ``pattern``, sorted; none when the
    directory does not exist. Any other error in listing it raises OSError, so a directory that
    cannot be read is never taken for an empty one."""
    try:
        with os.scandir(directory or ".") as entries:
            names = [entry.name for entry in entries]
    except FileNotFoundError:
        return []
    return sorted(os.path.join(directory, name) for name in fnmatch.filter(names, pattern))


def _read_umask() -> int:
    current = os.umask(0)
    os.umask(current)
    return current


_UMASK_MODE = 0o666 & ~_read_umask()


def write_atomic(path: str, text: str, mode: int | None = None) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    blob = text.encode("utf-8")
    handle, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".",
                                   prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        try:
            os.fchmod(handle, _UMASK_MODE if mode is None else mode)
            if os.write(handle, blob) != len(blob):
                raise OSError("only part of %s could be written" % path)
        finally:
            os.close(handle)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def _sync_directory(path: str) -> None:
    """Forces the entries of directory ``path`` to disk; raises OSError when that fails."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _missing(path: str) -> list[str]:
    """The directories of ``path`` that do not exist yet, innermost first."""
    directory = os.path.abspath(path)
    missing = []
    while not os.path.isdir(directory) and os.path.dirname(directory) != directory:
        missing.append(directory)
        directory = os.path.dirname(directory)
    return missing


def make_directories(*paths: str) -> None:
    """Makes each directory in ``paths`` and forces the name of every directory it made to disk.

    When one cannot be made or forced, the empty directories it made are removed, so that a
    later call makes and forces them again, and OSError is raised.
    """
    made: list[str] = []
    try:
        for path in paths:
            made += _missing(path)
            os.makedirs(path, exist_ok=True)
        for parent in dict.fromkeys(os.path.dirname(one) for one in made):
            _sync_directory(parent)
    except OSError:
        for one in sorted(made, reverse=True):
            try:
                os.rmdir(one)
            except OSError:
                pass
        raise


class Journal:
    """JSON lines appended to a new file and forced to disk one at a time.

    A round that stops part way keeps every line it wrote. The file is created by the first
    line, never over an existing file, so a journal is never replaced by a later one. Its name,
    and every directory made for it, is forced to disk before the first line returns, so a
    line written before an irreversible step survives a crash; when that fails, the line
    raises OSError and so does every later one. A directory it made whose name could not be
    forced is removed again, so that a later journal makes and forces it anew.
    """

    def __init__(self, path: str, mode: int | None = None) -> None:
        self.path = path
        self.mode = _UMASK_MODE if mode is None else mode
        self.lines = 0
        self._handle = None
        self._refused = ""

    def _create(self) -> TextIO:
        directory = os.path.dirname(self.path) or "."
        make_directories(directory)
        fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_APPEND, self.mode)
        try:
            os.fchmod(fd, self.mode)
            _sync_directory(directory)
        except OSError:
            os.close(fd)
            raise
        return os.fdopen(fd, "w", encoding="utf-8")

    def write(self, record: dict) -> None:
        if self._handle is None:
            if self._refused:
                raise OSError(self._refused)
            try:
                self._handle = self._create()
            except OSError as exc:
                self._refused = "%s could not be started: %s" % (self.path, exc)
                raise
        self._handle.write(json.dumps(record, sort_keys=True) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self.lines += 1

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


FILE_MODE = 0o640

BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def toml_table(table: dict[str, str]) -> str:
    lines = ["%s = %s" % (user if BARE_KEY.match(user) else json.dumps(user),
                          json.dumps(address))
             for user, address in sorted(table.items())]
    return "\n".join(lines) + "\n"


def load_toml(path: str) -> dict:
    """The parsed TOML file at ``path``; {} when there is no file.

    Raises ConfigError, naming the file and the cause, when it cannot be looked up or read, or
    is not TOML: a file that cannot be looked up is never read as no file.
    """
    from sgpu import _cliutil

    from .settings import ConfigError
    try:
        if not path or not present(path):
            return {}
        with open(path, "rb") as handle:
            return _toml.load(handle)
    except OSError as exc:
        raise ConfigError("cannot read %s: %s"
                          % (_cliutil.redact_value(path), exc.strerror or exc)) from exc
    except ValueError as exc:
        raise ConfigError("cannot parse %s: %s" % (_cliutil.redact_value(path),
                                                   _cliutil.redact_value(str(exc)))) from exc
