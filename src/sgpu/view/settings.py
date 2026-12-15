import dataclasses
import math
import os
import re
from collections.abc import Callable, Mapping
from typing import Any, get_type_hints

from sgpu import _cliutil

try:
    import tomllib as _toml
except ModuleNotFoundError:
    try:
        import tomli as _toml
    except ModuleNotFoundError:
        _toml = None

ENV_CONFIG = "SGPU_VIEW_CONFIG"

_DURATION_ONLY = re.compile(r"^\d+(?:\.\d+)?[smhd]$", re.IGNORECASE | re.ASCII)

_CONFIG_CACHE: dict[str, dict[str, Any]] = {}


class ConfigError(ValueError):
    pass


def repo_root() -> str | None:
    return _cliutil.repo_root(__file__, "src", "sgpu", "view", "settings.py")


def legacy_config_pairs() -> tuple[tuple[str, str], ...]:
    user_base = (os.environ.get("XDG_CONFIG_HOME")
                 or os.path.expanduser("~/.config"))
    pairs = []
    root = repo_root()
    if root:
        pairs.append((os.path.join(root, "config.toml"),
                      os.path.join(root, "view.toml")))
    pairs.append((os.path.join(user_base, "gpuviz", "config.toml"),
                  os.path.join(user_base, "sgpu", "view.toml")))
    return tuple(pairs)


def config_search_paths() -> tuple[str, ...]:
    paths = []
    root = repo_root()
    if root:
        paths.append(os.path.join(root, _cliutil.CONFIG_DIR, "view.toml"))
        paths.append(os.path.join(root, "view.toml"))
    paths.append(os.path.join(
        os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"),
        "sgpu", "view.toml"))
    return tuple(paths)


def _a_file(path: str) -> bool:
    return _cliutil.config_present(path, ConfigError) and os.path.isfile(path)


def find_config(explicit: str | None = None) -> str:
    if explicit:
        if not _a_file(explicit):
            raise ConfigError("config file not found: %s" % _cliutil.redact_value(explicit))
        return explicit

    from_env = os.environ.get(ENV_CONFIG, "")
    if from_env:
        if not _a_file(from_env):
            raise ConfigError("$%s names a file that does not exist: %s"
                              % (ENV_CONFIG, _cliutil.redact_value(from_env)))
        return from_env

    for path in config_search_paths():
        if _a_file(path):
            return path
    return ""


def load(explicit: str | None = None) -> dict[str, Any]:
    path = find_config(explicit)
    if not path:
        return {}
    if path in _CONFIG_CACHE:
        return _CONFIG_CACHE[path]
    if _toml is None:
        raise ConfigError("reading %s needs tomli on Python < 3.11 "
                          "(pip install tomli)" % _cliutil.redact_value(path))
    try:
        with open(path, "rb") as fobj:
            table = _toml.load(fobj)
    except OSError as exc:
        raise ConfigError("cannot read %s: %s"
                          % (_cliutil.redact_value(path), exc.strerror or exc))
    except Exception as exc:
        raise ConfigError("cannot parse %s: %s" % (_cliutil.redact_value(path),
                                                   _cliutil.redact_value(str(exc))))
    _CONFIG_CACHE[path] = table
    return table


def clear_cache() -> None:
    _CONFIG_CACHE.clear()


def _truthy(raw: str) -> bool:
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


FLAG = "flag"
FILE = "file"
DEFAULT = "default"


def picked(flag: Any, env_name: str, configured: Any, default: Any,
           coerce: Callable[[str], Any] | None = None) -> tuple[Any, str]:
    """The value and its source: FLAG, ``$`` and the variable's name, FILE or DEFAULT."""
    if flag is not None and flag != "":
        return flag, FLAG
    raw = os.environ.get(env_name, "") if env_name else ""
    if raw:
        if coerce is None:
            return raw, "$" + env_name
        try:
            return coerce(raw), "$" + env_name
        except (TypeError, ValueError) as exc:
            raise ConfigError("$%s: %s" % (env_name, exc))
    if configured is not None and configured != "":
        return configured, FILE
    return default, DEFAULT


def _check_number(where: str, hint, value) -> None:
    if hint is int and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
        raise ConfigError("%s must be a whole number, 0 or more, not %s"
                          % (where, _cliutil.shown(value)))
    if hint is float and (isinstance(value, bool) or not isinstance(value, (int, float))
                          or not math.isfinite(value) or value < 0):
        raise ConfigError("%s must be a finite number, 0 or more, not %s"
                          % (where, _cliutil.shown(value)))


def _number(raw: str) -> int | float:
    """The variable's number as written: ``30`` is an integer, ``30.0`` and ``30.5`` are not.

    Only ASCII text is a number; ``float`` would also read full-width digits.
    """
    text = str(raw).strip()
    try:
        if not text.isascii():
            raise ValueError(text)
        return int(text) if re.fullmatch(r"[+-]?\d+", text, re.ASCII) else float(text)
    except ValueError:
        raise ValueError("%s is not a number" % _cliutil.shown(raw))


def section(table: dict[str, Any], name: str, cls):
    raw = table.get(name, {})
    if not isinstance(raw, dict):
        raise ConfigError("[%s] must be a table, not %s" % (name, type(raw).__name__))
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ConfigError("[%s] has no setting %s (valid: %s)"
                          % (name, ", ".join(_cliutil.redact_value(k) for k in unknown),
                             ", ".join(sorted(known))))
    hints = get_type_hints(cls)
    for key, value in raw.items():
        if hints[key] is bool and not isinstance(value, bool):
            raise ConfigError("[%s] %s must be true or false, not %s"
                              % (name, key, _cliutil.shown(value)))
        if hints[key] is str and not isinstance(value, str):
            raise ConfigError("[%s] %s must be a string, not %s"
                              % (name, key, _cliutil.shown(value)))
        _check_number("[%s] %s" % (name, key), hints[key], value)
    return cls(**raw)


def parse_duration(text: str) -> int:
    value = str(text).strip().lower()
    if not value:
        raise ValueError("empty duration")
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    if value[-1] in units:
        number, scale = value[:-1], units[value[-1]]
    else:
        number, scale = value, 1
    try:
        amount = float(number)
    except ValueError:
        amount = math.nan
    if not math.isfinite(amount):
        raise ValueError("not a duration: %s (try 30m, 2h, 1d)" % _cliutil.shown(text))
    if amount < 0:
        raise ValueError("duration cannot be negative: %s" % _cliutil.shown(text))
    if amount * scale > _cliutil.LONGEST_DURATION:
        raise ValueError("duration too long: %s (at most %dd)"
                         % (_cliutil.shown(text), _cliutil.LONGEST_DURATION // 86400))
    return int(amount * scale)


def current_user() -> str | None:
    user = os.environ.get("USER")
    if not user:
        try:
            import getpass
            user = getpass.getuser()
        except Exception:
            user = None
    return user or None


@dataclasses.dataclass
class ViewSettings:
    window: str = "1h"
    step: int = 0
    all_metrics: bool = False


@dataclasses.dataclass
class SelectSettings:
    mode: str = "running"
    partition: str = ""
    account: str = ""
    user: str = ""
    all_users: bool = False
    min_elapsed: str = ""
    timeout: float = 0.0
    workers: int = 8


def view_settings(explicit: str | None = None) -> ViewSettings:
    return section(load(explicit), "view", ViewSettings)


def select_settings(explicit: str | None = None) -> SelectSettings:
    return section(load(explicit), "select", SelectSettings)


SECTIONS: dict[str, type] = {"view": ViewSettings, "select": SelectSettings}

ENVIRONMENT: dict[tuple[str, str], tuple[str, Callable[[str], Any] | None]] = {
    ("view", "window"): ("SGPU_VIEW_WINDOW", None),
    ("view", "step"): ("SGPU_VIEW_STEP", _number),
    ("view", "all_metrics"): ("SGPU_VIEW_ALL_METRICS", _truthy),
    ("select", "partition"): ("SGPU_VIEW_PARTITION", None),
    ("select", "account"): ("SGPU_VIEW_ACCOUNT", None),
    ("select", "user"): ("SGPU_VIEW_USER", None),
    ("select", "all_users"): ("SGPU_VIEW_ALL_USERS", _truthy),
    ("select", "min_elapsed"): ("SGPU_VIEW_MIN_ELAPSED", None),
}


@dataclasses.dataclass(frozen=True)
class Effective:
    value: Any
    source: str


def effective(name: str, explicit: str | None = None,
              flags: Mapping[str, Any] | None = None) -> dict[str, Effective]:
    """Every key of [name] as a run resolves it: flag, then variable, then file, then default."""
    cls = SECTIONS[name]
    table = load(explicit)
    built = section(table, name, cls)
    given = table.get(name, {})
    flags = flags or {}
    hints = get_type_hints(cls)
    resolved = {}
    for field in dataclasses.fields(cls):
        env_name, coerce = ENVIRONMENT.get((name, field.name), ("", None))
        configured = getattr(built, field.name) if field.name in given else None
        value, source = picked(flags.get(field.name), env_name, configured, field.default,
                               coerce)
        if source == FLAG:
            _check_number("--%s" % field.name.replace("_", "-"), hints[field.name], value)
        elif source.startswith("$"):
            _check_number(source, hints[field.name], value)
        resolved[field.name] = Effective(value, source)
    return resolved


@dataclasses.dataclass(frozen=True)
class SelectionArgs:
    jobid: tuple[str, ...] = ()
    user: str | None = None
    account: str | None = None
    partition: str | None = None
    all_users: bool | None = None
    finished: bool | None = None
    mode: str | None = None
    days: int | None = None
    lastn: int | None = None
    starttime: str | None = None
    endtime: str | None = None
    state: str | None = None
    min_elapsed: str | None = None
    window: str | None = None
    step: int | None = None
    all_metrics: bool | None = None
    config: str | None = None


@dataclasses.dataclass(frozen=True)
class ShowArgs(SelectionArgs):
    from_file: str | None = None
    outline: bool = False
    summary: bool = False


def _layer(source: str) -> int:
    return 2 if source.startswith("$") else {FLAG: 3, FILE: 1, DEFAULT: 0}[source]


def _user_or_all_users(user: Effective, all_users: Effective,
                       explicit: str | None) -> tuple[str | None, bool]:
    """A user or all users, never both: the higher layer wins, one layer naming both is refused."""
    if not (user.value and all_users.value):
        return user.value or None, bool(all_users.value)
    if _layer(user.source) == _layer(all_users.source):
        named = {FLAG: "--all-users and -u/--user",
                 FILE: "[select] all_users and user in %s" % find_config(explicit)}
        raise ConfigError("%s are mutually exclusive" % named.get(
            all_users.source, "%s and %s" % (all_users.source, user.source)))
    if _layer(user.source) > _layer(all_users.source):
        return user.value, False
    return None, True


def selection_from_args(args) -> "object":
    from sgpu.view.collect import Selection

    view = {key: found.value for key, found in effective(
        "view", args.config,
        {"window": args.window, "step": args.step, "all_metrics": args.all_metrics}).items()}
    chosen = effective(
        "select", args.config,
        {"partition": args.partition, "account": args.account, "user": args.user,
         "all_users": args.all_users, "min_elapsed": args.min_elapsed})
    select = {key: found.value for key, found in chosen.items()}

    window = view["window"]
    step = view["step"]
    min_elapsed = select["min_elapsed"]

    window_flags = (args.days, args.lastn, args.starttime, args.endtime, args.state)
    named = getattr(args, "mode", None)
    mode = named or ("finished" if (args.finished or any(f is not None for f in window_flags))
                     else (select["mode"] or "running"))
    if mode not in ("running", "finished"):
        raise ConfigError("[select] mode must be 'running' or 'finished', not %s"
                          % _cliutil.shown(mode))
    if mode == "running":
        finished_only = [flag for flag, value in (
            ("--finished", args.finished), ("-D/--days", args.days), ("-N/--lastn", args.lastn),
            ("-S/--starttime", args.starttime), ("-E/--endtime", args.endtime),
            ("-t/--state", args.state)) if value is not None]
        if finished_only:
            raise ConfigError(
                "%s cannot apply to running jobs, since each selects finished jobs. "
                "Use `sgpu view finished`, or drop %s."
                % (", ".join(finished_only), "it" if len(finished_only) == 1 else "them"))

    if args.days is not None:
        if args.days <= 0:
            raise ConfigError("-D/--days must be a positive integer")
        if args.lastn is not None:
            raise ConfigError("-D/--days cannot be combined with -N/--lastn")
        if args.starttime or args.endtime:
            raise ConfigError("-D/--days sets the window; do not also pass -S/-E")
    if args.lastn is not None and args.lastn <= 0:
        raise ConfigError("-N/--lastn must be a positive integer")
    if args.all_users is not None and args.user is not None:
        raise ConfigError("--all-users and -u/--user are mutually exclusive")
    if args.endtime and not args.starttime:
        raise ConfigError("-E/--endtime needs -S/--starttime to bound the window")
    for flag, value in (("-S/--starttime", args.starttime), ("-E/--endtime", args.endtime)):
        if value and _DURATION_ONLY.match(value.strip()):
            raise ConfigError(
                "%s takes a date like 2026-07-15 or 2026-07-15T09:00:00, not the "
                "duration %r. For a duration you may want --window (how much of "
                "each series) or -D/--days (how far back)." % (flag, value))

    def _seconds(text, label):
        try:
            return parse_duration(text)
        except ValueError as exc:
            raise ConfigError("%s: %s" % (label, exc))

    jobids = tuple(args.jobid or ())
    user, all_users = _user_or_all_users(chosen["user"], chosen["all_users"], args.config)

    if not jobids and not all_users and not user:
        user = current_user()
        if not user:
            raise ConfigError(
                "could not determine the current user from $USER; "
                "pass -u/--user, or --all-users to sweep the whole cluster")

    return Selection(
        mode=mode,
        explicit_mode=bool(named),
        jobids=jobids,
        user=user,
        all_users=all_users,
        account=select["account"] or None,
        partition=select["partition"] or None,
        days=args.days,
        lastn=args.lastn,
        starttime=args.starttime,
        endtime=args.endtime,
        state=args.state,
        min_elapsed=_seconds(min_elapsed, "--min-elapsed") if min_elapsed else None,
        window=_seconds(window, "--window") if window else None,
        step=int(step) if step else None,
        all_metrics=bool(view["all_metrics"]),
        timeout=(select["timeout"] or None),
        workers=int(select["workers"] or 8),
    )
