import contextlib
import dataclasses
import glob
import json
import math
import os
import re
import signal
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any, get_args, get_origin, get_type_hints

from sgpu import _cliutil, _lockprobe

from . import records
from .records import load_toml, stamp

CONFIG_ENV = "SGPU_SWEEP_CONFIG"
HEALTH_CONFIG_ENV = "SGPU_SWEEP_HEALTH_CONFIG"
HEALTH_CONFIG_NAME = "sweep-health-gate.toml"


class ConfigError(ValueError):
    pass


def repo_root() -> str | None:
    return _cliutil.repo_root(__file__, "src", "sgpu", "sweep", "settings.py")


def config_search_paths() -> tuple[str, ...]:
    paths = ["sweep.toml"]
    root = repo_root()
    if root is not None:
        paths.append(os.path.join(root, _cliutil.CONFIG_DIR, "sweep.toml"))
        paths.append(os.path.join(root, "sweep.toml"))
    paths.append(os.path.join(os.environ.get("XDG_CONFIG_HOME")
                              or os.path.expanduser("~/.config"),
                              "sgpu", "sweep.toml"))
    return tuple(paths)


def legacy_config_pairs() -> tuple[tuple[str, str], ...]:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return (("config.toml", "sweep.toml"),
            (os.path.join(base, "jobsweep", "config.toml"),
             os.path.join(base, "sgpu", "sweep.toml")))


def find_config(path: str | None = None) -> str:
    named = path or os.environ.get(CONFIG_ENV, "")
    if named:
        if not _cliutil.config_present(named, ConfigError):
            raise ConfigError("no config file at %s" % _cliutil.redact_value(named))
        return named
    for candidate in config_search_paths():
        if _cliutil.config_present(candidate, ConfigError):
            return os.path.abspath(candidate)
    return ""


_CONFIG_CACHE: dict[str, dict] = {}


def config(path: str | None = None) -> dict:
    found = find_config(path)
    if found not in _CONFIG_CACHE:
        _CONFIG_CACHE[found] = load_toml(found)
    return _CONFIG_CACHE[found]


def health_config_paths() -> tuple[str, ...]:
    paths = []
    root = repo_root()
    if root is not None:
        paths.append(os.path.join(root, _cliutil.CONFIG_DIR, HEALTH_CONFIG_NAME))
    main = find_config()
    if main:
        paths.append(os.path.join(os.path.dirname(main), HEALTH_CONFIG_NAME))
    paths.append(os.path.join(os.environ.get("XDG_CONFIG_HOME")
                              or os.path.expanduser("~/.config"),
                              "sgpu", HEALTH_CONFIG_NAME))
    return tuple(paths)


def find_health_config() -> str:
    named = os.environ.get(HEALTH_CONFIG_ENV, "")
    if named:
        if not _cliutil.config_present(named, ConfigError):
            raise ConfigError("no health gate config file at %s" % _cliutil.redact_value(named))
        return named
    for candidate in health_config_paths():
        if _cliutil.config_present(candidate, ConfigError):
            return os.path.abspath(candidate)
    return ""


_HEALTH_WARNED: set = set()


def health_config() -> dict:
    """sweep-health-gate.toml read whole; without one, the whole of sweep.toml, as before."""
    found = find_health_config()
    if not found:
        return config()
    main = config()
    if "health" in main and found not in _HEALTH_WARNED:
        _HEALTH_WARNED.add(found)
        print("sweep: [health] in %s is ignored; %s is in use"
              % (find_config() or "sweep.toml", found), file=sys.stderr)
    return config(found)


def beside_config(configured: str) -> str:
    if configured and not os.path.isabs(configured):
        return os.path.join(os.path.dirname(find_config()) or ".", configured)
    return configured


def names(key: str, value: Any) -> list[str]:
    """A configured list of names, each stripped of surrounding spaces; None is no names.

    Anything else is refused rather than guessed at: a bare string would be read one character
    at a time, so ``users = "alice"`` would name only ``a``, ``l``, ``i``, ``c`` and ``e``.
    """
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ConfigError("%s must be a list, such as %s = [\"name\"], not %s"
                          % (key, key, _cliutil.shown(value)))
    found = []
    for one in value:
        if not isinstance(one, str):
            raise ConfigError("%s must list each entry as a quoted string, not %s"
                              % (key, _cliutil.shown(one)))
        if not one.strip():
            raise ConfigError("an empty name in %s matches nothing; remove it" % key)
        found.append(one.strip())
    return found


_HOSTNAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def hostnames(key: str, value: Any) -> frozenset[str]:
    """The short names of the nodes that a configured list of Slurm hostlists names.

    Each entry is expanded here, as ``gpu[01-04,07]`` is, never by asking Slurm, so a form that
    only ``scontrol show hostnames`` expands, such as ``gpu[1-2]a[3-4]``, is refused, and so is a
    name with a space or a bracket in it.
    """
    from sgpu.scope.config import short_host
    from sgpu.scope.slurm import hostlist
    found: set[str] = set()
    for entry in names(key, value):
        hosts = hostlist(entry)
        if not hosts or not all(_HOSTNAME.fullmatch(host) for host in hosts):
            raise ConfigError("%s: %s is not a Slurm hostlist that sgpu expands, such as "
                              "\"gpu[01-04,07]\"" % (key, _cliutil.shown(entry)))
        found.update(short_host(host) for host in hosts)
    return frozenset(found)


def bounded(key: str, value: Any, what: str, low: float, high: float = math.inf,
            above: bool = False, whole: bool = False) -> None:
    """Refuse a configured number that is not finite, not of its kind, or out of range.

    ``low`` itself is allowed unless ``above`` is set. NaN is never in range: every comparison
    with it is false, so a bound of NaN would never refuse anything.
    """
    kinds: tuple[type, ...] = (int,) if whole else (int, float)
    if (isinstance(value, bool) or not isinstance(value, kinds) or not math.isfinite(value)
            or value < low or (above and value == low) or value > high):
        raise ConfigError("%s must be %s, not %s" % (key, what, _cliutil.shown(value)))


def switch(key: str, value: Any) -> None:
    """Refuse a configured switch that is not true or false, such as the string "false"."""
    if not isinstance(value, bool):
        raise ConfigError("%s must be true or false, not %s" % (key, _cliutil.shown(value)))


def text(key: str, value: Any) -> None:
    """Refuse a configured value that is not a string, such as false, 0 or [], which would
    otherwise read as unset."""
    if not isinstance(value, str):
        raise ConfigError("%s must be a string, not %s" % (key, _cliutil.shown(value)))


def path_list(key: str, value: Any) -> None:
    """Refuse a configured list of paths that is neither one string nor a list of strings.

    ``false`` or ``0`` would otherwise read as no paths, a number in the list as a file named
    after it, and an empty string in the list as the working directory.
    """
    if isinstance(value, str):
        return
    if not isinstance(value, (list, tuple)):
        raise ConfigError("%s must be a path or a list of paths, such as %s = [\"/path\"], not %s"
                          % (key, key, _cliutil.shown(value)))
    for one in value:
        if not isinstance(one, str):
            raise ConfigError("%s must list each path as a quoted string, not %s"
                              % (key, _cliutil.shown(one)))
        if not one.strip():
            raise ConfigError("an empty path in %s names no file; remove it" % key)


def duration(key: str, value: Any, above: bool = False) -> None:
    """Refuse a configured duration that is not a string such as "60m"; ``above`` refuses 0."""
    from sgpu.scope.config import parse_duration
    from sgpu.scope.errors import ScopeError
    try:
        seconds = parse_duration(value) if isinstance(value, str) else None
    except ScopeError:
        seconds = None
    if seconds is None or (above and seconds == 0):
        what = 'a duration above 0 such as "6h"' if above else 'a duration such as "60m"'
        raise ConfigError("%s must be %s, not %s" % (key, what, _cliutil.shown(value)))


@dataclasses.dataclass
class Selector:
    partitions: list[str] = dataclasses.field(default_factory=list)
    accounts: list[str] = dataclasses.field(default_factory=list)
    users: list[str] = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        for name in ("partitions", "accounts", "users"):
            setattr(self, name, names(name, getattr(self, name)))

    @property
    def given(self) -> bool:
        return bool(self.partitions or self.accounts or self.users)

    def hit(self, partition: str, account: str, user: str) -> str:
        for axis, value, listed in (("user", user, self.users),
                                    ("account", account, self.accounts),
                                    ("partition", partition, self.partitions)):
            if listed and value in listed:
                return "%s %s" % (axis, value)
        return ""

    def plus(self, names: Sequence[str]) -> "Selector":
        both = [name for name in names if name]
        return Selector(partitions=list(self.partitions),
                        accounts=list(dict.fromkeys(list(self.accounts) + both)),
                        users=list(dict.fromkeys(list(self.users) + both)))


@dataclasses.dataclass(frozen=True)
class Gate:
    """Which jobs a stage may touch: never wins over only.

    An empty ``only`` restricts nothing unless ``only_required`` is set, in which case an
    empty ``only`` permits nothing.
    """

    stage: str
    only: Selector = dataclasses.field(default_factory=Selector)
    never: Selector = dataclasses.field(default_factory=Selector)
    only_required: bool = False

    @classmethod
    def of(cls, names: Sequence[str], stage: str) -> "Gate":
        return cls(stage=stage, never=Selector().plus(names))

    def blocks(self, partition: str = "", account: str = "",
               user: str = "") -> str | None:
        hit = self.never.hit(partition, account, user)
        if hit:
            return "%s is on the [%s.never] list" % (hit, self.stage)
        if self.only_required and not self.only.given:
            return ("[%s.only] names no partition, account or user, and an empty allowlist "
                    "permits nothing" % self.stage)
        if self.only.given and not self.only.hit(partition, account, user):
            said = ", ".join("%s %s" % (axis, value or "?") for axis, value, listed
                             in (("partition", partition, self.only.partitions),
                                 ("account", account, self.only.accounts),
                                 ("user", user, self.only.users)) if listed)
            return "no [%s.only] entry matches: %s" % (self.stage, said)
        return None


_NESTED: dict[type, dict[str, type]] = {}

_LISTED: dict[type, frozenset[str]] = {}


def _nested(cls) -> dict[str, type]:
    if cls not in _NESTED:
        hints = get_type_hints(cls)
        _NESTED[cls] = {f.name: hints[f.name] for f in dataclasses.fields(cls)
                        if dataclasses.is_dataclass(hints.get(f.name))}
    return _NESTED[cls]


def _listed(cls) -> frozenset[str]:
    if cls not in _LISTED:
        hints = get_type_hints(cls)
        _LISTED[cls] = frozenset(f.name for f in dataclasses.fields(cls)
                                 if hints.get(f.name) == list[str])
    return _LISTED[cls]


_KINDS = {str: "a string", int: "a whole number", float: "a number", bool: "true or false"}


def _kind(hint) -> str:
    """How a value of type ``hint`` is written, for a refusal: a list, a string, a number."""
    if get_origin(hint) in (list, tuple):
        return "a list"
    return next((_KINDS[one] for one in get_args(hint) or (hint,) if one in _KINDS), "a value")


def _built(cls, values: dict, where: str):
    """``cls`` from a table's values, each list of names checked; a refusal names the table.

    A table given for a field that is not itself a table is refused, never dropped.
    """
    try:
        tables = sorted(key for key, value in values.items() if isinstance(value, dict))
        if tables:
            raise ConfigError("%s must be %s, not a table"
                              % (tables[0], _kind(get_type_hints(cls)[tables[0]])))
        listed = {key: names(key, value) for key, value in values.items()
                  if key in _listed(cls)}
        return cls(**{**values, **listed})
    except ConfigError as exc:
        raise ConfigError("%s %s" % (where, exc)) from exc


def table_of(table: dict, name: str) -> dict:
    """``[name]`` of a whole configuration: empty when absent, refused when not a table.

    ``health = false``, ``[]`` or ``""`` is a section written wrong, never one left out.
    """
    found = table.get(name, {})
    if not isinstance(found, dict):
        raise ConfigError("[%s] must be a table, not %s" % (name, _cliutil.shown(found)))
    return found


PER_PARTITION: frozenset[str] = frozenset({"kill", "health"})


def section(table: dict, name: str, cls, partition: str = ""):
    """``[name]`` built as ``cls``; for a section in :data:`PER_PARTITION`, with the
    ``[name.PARTITION]`` table of ``partition`` layered over it.

    A table in ``[name]`` must be a sub-table of ``cls``, such as ``[mail.only]``, or in a
    section read per partition, a partition's table. Any other, such as a misspelled
    ``[mail.onyl]``, is refused, never passed over.
    """
    whole = table_of(table, name)
    known = {f.name for f in dataclasses.fields(cls)}
    nested = _nested(cls)

    def checked(values, where, valid=known):
        unknown = sorted(set(values) - valid)
        if unknown:
            raise ConfigError("%s does not know %s. Valid keys: %s"
                              % (where, ", ".join(_cliutil.redact_value(k) for k in unknown),
                                 ", ".join(sorted(valid))))
        return values

    stray = sorted(key for key, value in whole.items()
                   if isinstance(value, dict) and key not in known)
    if stray and name not in PER_PARTITION:
        tables = ", ".join("[%s.%s]" % (name, field) for field in sorted(nested))
        raise ConfigError("[%s] does not know the table [%s.%s]. %s"
                          % (name, name, _cliutil.redact_value(stray[0]),
                             "Valid tables: %s" % tables if tables
                             else "[%s] has no tables" % name))
    values = checked({k: v for k, v in whole.items()
                      if not isinstance(v, dict) or (k in known and k not in nested)},
                     "[%s]" % name)
    for field in nested:
        if field in values:
            raise ConfigError("[%s] %s must be a table: write its keys under [%s.%s]"
                              % (name, field, name, field))
    for field, sub_cls in nested.items():
        sub = whole.get(field)
        if isinstance(sub, dict):
            valid = {f.name for f in dataclasses.fields(sub_cls)}
            where = "[%s.%s]" % (name, field)
            values[field] = _built(sub_cls, checked(sub, where, valid), where)
    built = _built(cls, values, "[%s]" % name)
    if partition and partition not in nested:
        where = "[%s.%s]" % (name, _cliutil.redact_value(partition))
        over = checked(whole.get(partition) or {}, where)
        for field in nested:
            if field in over:
                raise ConfigError(
                    "%s %s: a per-partition %s table is not supported; name the "
                    "partition in [%s.%s] partitions instead"
                    % (where, field, field, name, field))
        built = _built(cls, {**values, **over}, where)
    return built


def every_section(table: dict, name: str, cls) -> dict[str, Any]:
    """``[name]`` and each ``[name.PARTITION]`` table in it, each built by :func:`section`,
    by partition, "" for ``[name]`` itself. The first that cannot be built raises its
    ConfigError, so a table is refused even when no partition being worked on uses it."""
    known = {f.name for f in dataclasses.fields(cls)}
    parts = sorted(key for key, value in table_of(table, name).items()
                   if isinstance(value, dict) and key not in known)
    return {part: section(table, name, cls, part) for part in [""] + parts}


def _given(value: Any) -> bool:
    return value is not None and value != "" and value != () and value != []


def pick(flag: Any, env_name: str, configured: Any, default: Any = None,
         coerce: Callable[[str], Any] | None = None) -> Any:
    if _given(flag):
        return flag
    raw = os.environ.get(env_name, "") if env_name else ""
    if raw != "":
        if coerce is None:
            return raw
        try:
            return coerce(raw)
        except ValueError as exc:
            raise ConfigError("$%s=%s is not valid: %s"
                              % (env_name, _cliutil.shown(raw),
                                 _cliutil.redact_value(str(exc)))) from exc
    if _given(configured):
        return configured
    return default


def as_list(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def as_bool(raw: str) -> bool:
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def as_int(raw: str) -> int:
    return int(str(raw).strip())


DRY = "dry-run"
EXECUTE = "execute"
TEST = "test"

MODES = (DRY, EXECUTE)

MAIL_MODES = (DRY, TEST, EXECUTE)

ARMED = (TEST, EXECUTE)


def arms(mode: str) -> bool:
    return mode in ARMED


@dataclasses.dataclass
class PathSettings:
    base: str = ""
    db: str = ""
    db_replicas: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        text("base", self.base)
        text("db", self.db)
        path_list("db_replicas", self.db_replicas)


@dataclasses.dataclass
class StoreSettings:
    nolock: bool | None = None
    load_timeout: int = 240
    mode: str = "0640"

    def __post_init__(self) -> None:
        if self.nolock is not None:
            switch("nolock", self.nolock)
        bounded("load_timeout", self.load_timeout, "a whole number of seconds, 0 or more", 0,
                whole=True)
        try:
            _cliutil.file_mode(self.mode)
        except ValueError as exc:
            raise ConfigError("mode %s" % exc) from exc


@dataclasses.dataclass(frozen=True)
class QuerySettings:
    timezone: str = ""

    def __post_init__(self) -> None:
        text("timezone", self.timezone)


def query_zone(table: dict | None = None, flag: str = ""):
    configured = section(table if table is not None else config(),
                         "query", QuerySettings).timezone
    try:
        return records.resolve_zone(flag or configured)
    except ValueError as exc:
        raise ConfigError("%s: %s" % ("--timezone" if flag else "[query] timezone",
                                      _cliutil.redact_value(str(exc))))


def base_dir(table: dict | None = None, flag: str = "") -> str:
    table = config() if table is None else table
    configured = section(table, "paths", PathSettings).base
    fallback = os.path.abspath("out")
    return pick(flag, "SGPU_SWEEP_BASE", configured, fallback)


def store_path(table: dict | None = None, flag: str = "") -> str:
    table = config() if table is None else table
    configured = section(table, "paths", PathSettings).db
    return pick(flag, "SGPU_SWEEP_DB", configured, "")


REPLICA_SEP = ":"


def store_mode(table: dict | None = None) -> str:
    table = config() if table is None else table
    return section(table, "store", StoreSettings).mode


def store_replicas(table: dict | None = None, flag: str = "") -> tuple[str, ...]:
    table = config() if table is None else table
    configured = section(table, "paths", PathSettings).db_replicas
    named = pick(flag, "SGPU_SWEEP_DB_REPLICAS", "", "")
    if named:
        return tuple(p for p in named.split(REPLICA_SEP) if p)
    if isinstance(configured, str):
        return (configured,) if configured.strip() else ()
    return tuple(configured)


def partition_names(value: Any) -> tuple[str, ...]:
    """``[sweep] partitions`` as names: a string or an empty name is refused, never split."""
    try:
        return tuple(names("partitions", value))
    except ConfigError as exc:
        raise ConfigError("[sweep] %s" % exc) from exc


def partitions(named: Iterable[str] = (), table: dict | None = None) -> tuple[str, ...]:
    """Checks the configured list even when ``named`` replaces it, as the sweep step does."""
    table = config() if table is None else table
    configured = partition_names(table_of(table, "sweep").get("partitions"))
    return tuple(named) if named else configured


LOADED_SUFFIX = ".last"


def orphan_of(path: str, run_id: str) -> str:
    return "%s.orphan-%s" % (path, stamp(run_id))


STORE_NAME = "idle.sqlite3"


@dataclasses.dataclass(frozen=True)
class Layout:
    base: str
    store: str = ""
    replicas: tuple[str, ...] = ()

    @property
    def db(self) -> str:
        if not self.store:
            return os.path.join(self.base, STORE_NAME)
        return os.path.join(self.base, self.store)

    @property
    def actions(self) -> str:
        return os.path.join(self.base, "actions")

    @property
    def notices(self) -> str:
        return os.path.join(self.base, "notices")

    def round_file(self) -> str:
        return os.path.join(self.base, "idle.round.json")

    def stem(self, partition: str) -> str:
        return os.path.join(self.base, "idle_%s" % partition)

    def observations(self, partition: str) -> str:
        return self.stem(partition) + ".jsonl"

    def health(self, partition: str) -> str:
        return self.stem(partition) + ".health.json"

    def orphan(self, partition: str, run_id: str = "*") -> str:
        return orphan_of(self.observations(partition), run_id)

    @property
    def reads(self) -> tuple[str, ...]:
        return (self.db,) + tuple(self.replicas)

    def stored(self, path: str) -> str:
        return path + LOADED_SUFFIX


    def unloaded(self, partition: str) -> list[str]:
        artifact = self.observations(partition)
        found = [artifact] if os.path.exists(artifact) else []
        return found + sorted(path for path in glob.glob(self.orphan(partition))
                              if not path.endswith(LOADED_SUFFIX))

    def ensure(self) -> None:
        """Makes the output directories and the store's, each new one forced to disk.

        Raises OSError when one cannot be made or forced, before a round measures anything.
        """
        records.make_directories(self.base, self.actions, self.notices,
                                 os.path.dirname(os.path.abspath(self.db)))


def layout(table: dict | None = None, flag: str = "", db: str = "") -> Layout:
    table = config() if table is None else table
    return Layout(base_dir(table, flag), store_path(table, db),
                  store_replicas(table))


NOLOCK_ENV = "SGPU_SWEEP_NOLOCK"


def needs_nolock(path: str) -> bool:
    forced = pick(None, NOLOCK_ENV, section(config(), "store", StoreSettings).nolock,
                  None, coerce=as_bool)
    if forced is not None:
        return bool(forced)
    return _cliutil.nolock_by_path(path)


LOCK_NAME = ".sgpu-sweep.lock"


class Busy(ConfigError):
    pass


class Terminated(BaseException):
    """SIGTERM arrived while a round held its lock; raised so that the round unwinds."""


def _terminate(signum, _frame) -> None:
    raise Terminated("stopped by signal %d" % signum)


def _holder(path: str) -> dict:
    try:
        with open(path) as handle:
            found = json.load(handle)
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, TypeError, ValueError, OverflowError):
        return True
    return True


def _claim(path: str, nonce: str) -> bool:
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o640)
    except FileExistsError:
        return False
    with os.fdopen(handle, "w") as out:
        json.dump({"host": socket.gethostname(), "pid": os.getpid(), "nonce": nonce,
                   "since": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, out)
    return True


def _take_over(path: str, stale: dict, nonce: str) -> bool:
    """Replace a lock whose holder died on this host. One round at a time may try."""
    guard = path + ".takeover"
    try:
        os.close(os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o640))
    except FileExistsError:
        return False
    try:
        if _holder(path) != stale:
            return False
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)
        return _claim(path, nonce)
    finally:
        with contextlib.suppress(OSError):
            os.remove(guard)


@contextlib.contextmanager
def round_lock(directory: str, active: bool = True, store: str = ""):
    """Hold the one-round-at-a-time lock in ``directory`` while a round may act or record.

    A missing ``directory`` is made, and every directory made for it is forced to disk, before
    the lock is taken, so records written below it later survive a crash; when that fails, or
    the lock cannot be written there, ConfigError refuses the round. A lock left by a process
    that no longer runs on this host is taken over, by one round only. A lock held from another
    host, or by a live process, refuses the round. While the lock is held, SIGTERM raises
    ``Terminated``, so the round unwinds and releases it; only the lock this round wrote is
    ever removed. With ``store``, the file locks of the directory of the store are probed
    before the lock is taken, and a lock service that does not answer refuses the round.
    """
    if not active:
        yield None
        return
    directory = directory or "."
    try:
        records.make_directories(directory)
    except OSError as exc:
        raise ConfigError("%s, the directory of the round lock, could not be made and forced to "
                          "disk (%s). Nothing was done." % (directory, exc)) from exc
    if store and not needs_nolock(store):
        home = os.path.dirname(os.path.abspath(store))
        if os.path.isdir(home):
            try:
                _lockprobe.check(home)
            except (_lockprobe.Stalled, _lockprobe.Refused, ValueError) as exc:
                raise ConfigError(_lockprobe.explain(home, exc)) from exc
    path = os.path.join(directory, LOCK_NAME)
    nonce = os.urandom(8).hex()
    try:
        claimed = _claim(path, nonce)
    except OSError as exc:
        raise ConfigError("%s, the round lock, could not be written (%s). Nothing was done."
                          % (path, exc.strerror or exc)) from exc
    if not claimed:
        holder = _holder(path)
        dead = holder.get("host") == socket.gethostname() and not _alive(holder.get("pid"))
        if not (dead and _take_over(path, holder, nonce)):
            holder = _holder(path)
            raise Busy("another round holds %s (host %s, pid %s, since %s). Wait for it to "
                       "finish; if no round is running, remove that file."
                       % (path, holder.get("host", "?"), holder.get("pid", "?"),
                          holder.get("since", "?")))
    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        yield path
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
        if _holder(path).get("nonce") == nonce:
            with contextlib.suppress(OSError):
                os.remove(path)
