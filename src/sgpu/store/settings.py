import dataclasses
import os
from collections.abc import Sequence

from sgpu import _cliutil
from sgpu.scope import config as jconfig
from sgpu.scope.errors import ScopeError

DATA_ENV = "XDG_DATA_HOME"
STORE_DIR = "store"

CONFIG_ENV = "SGPU_STORE_CONFIG"

PARTS_DIR = "parts"


@dataclasses.dataclass
class Settings:
    collect_to: str = ""
    parts_to: str = ""
    backfill_to: str = ""
    partitions: tuple[str, ...] = ()
    window: str = "2h"
    step: int = 0
    settle: str = "20m"
    max_rows: int = 75_000_000
    min_elapsed: str = "0s"
    series_min_elapsed: str = ""
    mode: str = "0644"
    shard: str = "month"
    cluster: str = ""


def default_store_path() -> str:
    base = os.environ.get(DATA_ENV) or os.path.join(os.path.expanduser("~"),
                                                    ".local", "share")
    return os.path.join(base, "sgpu", STORE_DIR)


def repo_root() -> str | None:
    return _cliutil.repo_root(__file__, "src", "sgpu", "store", "settings.py")


def parts_path(chosen: "Settings") -> str:
    """Part database path. Beside the archive, not the checkout, so it sits on the archive's filesystem."""
    return chosen.parts_to or os.path.join(
        chosen.collect_to or default_store_path(), PARTS_DIR)


def backfill_path(chosen: "Settings") -> str:
    """Text artifacts path (logs, script snapshot, parts manifest).

    Unset, not derived: only the shell knows the checkout.
    """
    return chosen.backfill_to


def config_search_paths() -> tuple[str, ...]:
    paths = [os.path.join(os.getcwd(), "store.toml")]
    root = repo_root()
    if root is not None:
        paths.append(os.path.join(root, _cliutil.CONFIG_DIR, "store.toml"))
        paths.append(os.path.join(root, "store.toml"))
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(
        os.path.expanduser("~"), ".config")
    paths.append(os.path.join(base, "sgpu", "store.toml"))
    return tuple(paths)


def config_path() -> str | None:
    named = os.environ.get(CONFIG_ENV)
    if named:
        return named
    return next((p for p in config_search_paths()
                 if _cliutil.config_present(p, ScopeError) and os.path.isfile(p)), None)


def load(partitions: Sequence[str] | None = None) -> Settings:
    path = config_path()
    table = {}
    if path:
        table = jconfig.read_toml(path).get("store", {})
    if not isinstance(table, dict):
        raise ScopeError("[store] must be a table, not %s" % _cliutil.shown(table))
    defaults = {f.name: f.default for f in dataclasses.fields(Settings)}
    unknown = sorted(set(table) - set(defaults))
    if unknown:
        raise ScopeError("[store] does not know %s. Valid keys: %s."
                         % (", ".join(_cliutil.shown(k) for k in unknown),
                            ", ".join(sorted(defaults))))
    for name, value in sorted(table.items()):
        if isinstance(defaults[name], str) and not isinstance(value, str):
            raise ScopeError("[store] %s must be a string, not %s"
                             % (name, _cliutil.shown(value)))
    if "partitions" in table:
        raw = table["partitions"]
        if isinstance(raw, str) or not isinstance(raw, (list, tuple)):
            raise ScopeError('[store] partitions must be a list, e.g. ["gpu*"]')
        bad = [p for p in raw if not (isinstance(p, str) and p.strip())]
        if bad:
            raise ScopeError("[store] partitions must list each partition or pattern as a "
                             "quoted name, not %s" % _cliutil.shown(bad[0]))
        table["partitions"] = tuple(p.strip() for p in raw)
    chosen = Settings(**table)
    for name in ("window", "settle", "min_elapsed"):
        jconfig.parse_duration(getattr(chosen, name))
    if not jconfig.parse_duration(chosen.window):
        raise ScopeError('[store] window must be a duration above 0, such as "2h", not %s: it '
                         "is the length of each collection window" % _cliutil.shown(chosen.window))
    if chosen.series_min_elapsed:
        jconfig.parse_duration(chosen.series_min_elapsed)
        if (jconfig.parse_duration(chosen.series_min_elapsed)
                < jconfig.parse_duration(chosen.min_elapsed)):
            raise ScopeError(
                "[store] series_min_elapsed (%s) is below min_elapsed (%s): series cannot be "
                "collected for runs the archive does not record. Raise the series floor, or "
                "lower min_elapsed." % (chosen.series_min_elapsed, chosen.min_elapsed))
    for name, what, low in (("step", "a whole number of seconds, 0 or more", 0),
                            ("max_rows", "a whole number, at least 1", 1)):
        value = getattr(chosen, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise ScopeError("[store] %s must be %s, not %s" % (name, what, _cliutil.shown(value)))
    if chosen.shard not in ("month", "year"):
        raise ScopeError('[store] shard must be "month" or "year" (got %s)'
                         % _cliutil.shown(chosen.shard))
    try:
        _cliutil.file_mode(chosen.mode)
    except ValueError as exc:
        raise ScopeError("[store] mode %s" % exc) from exc
    if partitions:
        chosen.partitions = tuple(partitions)
    return chosen


def partitions_to_collect(chosen: Settings) -> tuple[str, ...]:
    """The partition patterns a collecting command works on. There is no default."""
    if not chosen.partitions:
        raise ScopeError("no partitions to collect: name them with --partition, or list "
                         "them under [store] partitions in store.toml")
    return chosen.partitions


def writable(path: str, parents: bool = False) -> tuple[bool, str]:
    """Whether this account can write path, or create it; with parents, missing parents too."""
    if os.path.isdir(path):
        return (True, "") if os.access(path, os.W_OK | os.X_OK) else (
            False, "the directory exists and is not writable by you")
    if os.path.exists(path):
        return (True, "") if os.access(path, os.W_OK) else (
            False, "it exists and is not writable by you")
    parent = os.path.dirname(os.path.abspath(path))
    while parents and not os.path.exists(parent) and os.path.dirname(parent) != parent:
        parent = os.path.dirname(parent)
    if not os.path.isdir(parent):
        return False, "the directory %s does not exist" % parent
    if not os.access(parent, os.W_OK | os.X_OK):
        return False, "the directory %s is not writable by you" % parent
    return True, ""


apply_mode = _cliutil.apply_mode
