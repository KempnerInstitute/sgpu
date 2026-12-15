import ast
import importlib
import importlib.resources
import importlib.util
import math
import os
import re
import shutil
import sys
import unicodedata
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Optional

from sgpu import _cliutil

from .errors import ScopeError

try:
    import tomllib as _toml
except ModuleNotFoundError:
    import tomli as _toml

CONFIG_ENV = "SGPU_SCOPE_CONFIG"
PROM_URL_ENV = "SGPU_SCOPE_PROM_URL"

DEFAULT_SAMPLING_PERIOD = 60
DEFAULT_WORKERS = 8
DEFAULT_TIMEOUT = 60.0
DEFAULT_MIN_ELAPSED = "30m"
DEFAULT_MAX_TIME = "0s"

DEFAULT_MAX_QUERIES_PER_SECOND = 50.0
DEFAULT_QUERY_BURST = 200

DEFAULT_MAX_RUNNING_JOBS = 2000

DEFAULT_VERIFY_WINDOWS: tuple[tuple[str, int], ...] = (("2h", 7200), ("30m", 1800))
DEFAULT_VERDICT_WINDOW = "180m"

DEFAULT_DAYS = 1
DEFAULT_STATE = "completed"
DEFAULT_WORST_JOBS = 3
DEFAULT_LONG_RUNNING = "3h"
TIERS = (
    ("wasteful", "wasteful"),
    ("inefficient", "inefficient"),
    ("needs improvement", "improvement"),
    ("average", "average"),
    ("good", None),
)
TIER_NAMES = tuple(name for name, _key in TIERS)
EDGE_KEYS = tuple(key for _name, key in TIERS if key)

BUCKET_OF = {"wasteful": "red", "inefficient": "red", "needs improvement": "yellow",
             "average": "green", "good": "green"}
BUCKETS = ("red", "yellow", "green")
BUCKET_TIER = {"red": "inefficient", "yellow": "needs improvement", "green": "good"}

DEFAULT_BANDS = {"wasteful": 2.0, "inefficient": 10.0, "improvement": 20.0,
                 "average": 40.0}

DEFAULT_VOTE_CEILING = {"CPU%": "inefficient"}

DEFAULT_CORROBORATE = {"GPU%": ("SM_ACT%", 0.1)}

DEFAULT_POWER_W = 100.0
POWER_HEADER = "POWER_W"

BAND_VIEWS = ("summary", "timeslice")

THRESHOLD_KEYS = ("edges", "power_w", "power_w_by_model") + BAND_VIEWS

PROMETHEUS_KEYS = ("url", "credentials_file", "site_prom_config_path", "sampling_period",
                   "max_queries_per_second", "query_burst")

LEGACY_THRESHOLD_KEYS = ("gpu", "gmem", "mem", "default", "red", "cpu",
                         "wasteful", "inefficient", "improvement", "average")

RENAMED_PROMETHEUS_KEYS = {"site_jobstats_config_path": "site_prom_config_path"}

KNOWN_SECTIONS = frozenset({
    "prometheus", "thresholds", "defaults", "metrics", "gpu", "host", "eff",
    "colors", "site", "report", "plot", "store", "mcp",
})

DEFAULT_COLORS = {"wasteful": "red", "inefficient": "red", "improvement": "yellow",
                  "average": "green", "good": "green", "long_running": "bright_red"}
COLOR_ROLES = tuple(DEFAULT_COLORS)
_SGR_NAMED = {"black": 30, "red": 31, "green": 32, "yellow": 33, "blue": 34,
              "magenta": 35, "cyan": 36, "white": 37,
              "bright_black": 90, "bright_red": 91, "bright_green": 92,
              "bright_yellow": 93, "bright_blue": 94, "bright_magenta": 95,
              "bright_cyan": 96, "bright_white": 97}
_COLOR_N_RE = re.compile(r"^color\((\d{1,3})\)$", re.ASCII)


def _palette_index(colour: str) -> int | None:
    """N of ``color(N)`` when N is an index of the 256-color palette, 0 to 255; else None."""
    cube = _COLOR_N_RE.match(colour or "")
    index = int(cube.group(1)) if cube else None
    return index if index is not None and index <= 255 else None


def _sgr(colour: str) -> str:
    code = _SGR_NAMED.get(colour)
    if code is not None:
        return "\033[%dm" % code
    index = _palette_index(colour)
    return "\033[38;5;%dm" % index if index is not None else ""


def valid_colour(colour: str) -> bool:
    return colour in _SGR_NAMED or _palette_index(colour) is not None


@dataclass(frozen=True)
class Palette:
    colors: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_COLORS))

    def __post_init__(self) -> None:
        if set(self.colors) != set(DEFAULT_COLORS):
            object.__setattr__(self, "colors", {**DEFAULT_COLORS, **self.colors})

    def for_tier(self, tier: str) -> str:
        return self.colors.get(dict(TIERS).get(tier, tier) or tier, "")

    def for_bucket(self, bucket: str) -> str:
        return self.for_tier(BUCKET_TIER.get(bucket, bucket))

    def sgr(self) -> Mapping[str, str]:
        table = {role: _sgr(colour) for role, colour in self.colors.items()}
        for tier, key in TIERS:
            table[tier] = _sgr(self.for_tier(tier))
            if key:
                table[key] = table[tier]
        for bucket in BUCKETS:
            table[bucket] = _sgr(self.for_bucket(bucket))
        return table


def parse_duration(text: str) -> int:
    match = re.match(r"^(\d+)([smhd])$", str(text).strip(), re.ASCII)
    if not match:
        raise ScopeError(
            "invalid duration %s: use a count and a unit, e.g. '30s', '5m', '2h', '7d'"
            % _cliutil.shown(text))
    digits = match.group(1).lstrip("0") or "0"
    seconds = (int(digits) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[match.group(2)]
               if len(digits) <= len(str(_cliutil.LONGEST_DURATION)) else None)
    if seconds is None or seconds > _cliutil.LONGEST_DURATION:
        raise ScopeError("invalid duration %s: longer than %dd"
                         % (_cliutil.shown(text), _cliutil.LONGEST_DURATION // 86400))
    return seconds


def format_duration(seconds: int) -> str:
    """``seconds`` as :func:`parse_duration` reads it, in the largest unit that divides it."""
    for size, unit in ((86400, "d"), (3600, "h"), (60, "m")):
        if seconds >= size and seconds % size == 0:
            return "%d%s" % (seconds // size, unit)
    return "%ds" % seconds


def metric_header(key: str) -> str:
    text = str(key).strip()
    family, _, rest = text.partition("-")
    if rest and family.lower() in ("dcgm", "nvml", "cgroup"):
        text = rest
    for spec in _lookup(text):
        return spec.header
    header = text.upper()
    return header if header.endswith("%") else header + "%"


def _lookup(name: str):
    from .cpu import spec_named as cgroup_named
    from .dcgm import spec_named as gpu_named
    found = cgroup_named(name) or gpu_named(name)
    return (found,) if found is not None else ()


@dataclass(frozen=True)
class Thresholds:
    defaults: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_BANDS))
    by_metric: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    floors: Mapping[str, Mapping[str, float]] = field(
        default_factory=lambda: {POWER_HEADER: {"": DEFAULT_POWER_W}})
    vote: tuple[str, ...] | None = None
    ceilings: Mapping[str, str] = field(
        default_factory=lambda: dict(DEFAULT_VOTE_CEILING))
    corroborate: Mapping[str, tuple[str, float]] = field(
        default_factory=lambda: dict(DEFAULT_CORROBORATE))

    def __post_init__(self) -> None:
        if set(self.defaults) != set(DEFAULT_BANDS):
            object.__setattr__(self, "defaults", {**DEFAULT_BANDS, **self.defaults})
        object.__setattr__(self, "by_metric",
                           {header: dict(edges) for header, edges in self.by_metric.items()})

    def floor_of(self, header: str, model: str | None = None) -> float | None:
        table = self.floors.get(header)
        if not table:
            return None
        if model and model in table:
            return float(table[model])
        return float(table[""]) if "" in table else None

    def floor_for(self, model: str | None = None) -> float:
        found = self.floor_of(POWER_HEADER, model)
        return DEFAULT_POWER_W if found is None else found

    @property
    def power_w(self) -> float:
        return self.floor_for(None)

    @property
    def power_w_by_model(self) -> Mapping[str, float]:
        return {model: value
                for model, value in (self.floors.get(POWER_HEADER) or {}).items()
                if model}

    def for_model(self, model: str | None) -> "Thresholds":
        resolved = {}
        changed = False
        for header in self.floors:
            here = self.floor_of(header, model)
            if here is None:
                continue
            resolved[header] = {"": here}
            changed = changed or here != self.floor_of(header, None)
        return replace(self, floors=resolved) if changed else self

    def edge(self, key: str, header: str = "") -> float:
        return self.by_metric.get(header, {}).get(key, self.defaults[key])

    def vote_ceiling(self, header: str) -> str | None:
        return self.ceilings.get(header)

    def edges(self, header: str = "") -> tuple[float, ...]:
        return tuple(self.edge(key, header) for key in EDGE_KEYS)

    def tier(self, header: str, value: float | None) -> str:
        if value is None or not _graded(header):
            return ""
        if value < self.edge("wasteful", header):
            return "wasteful"
        for name, key in TIERS[1:]:
            if key is None or value <= self.edge(key, header):
                return name
        return "good"

    def grade(self, header: str, value: float | None) -> str:
        if value is None:
            return ""
        if header == "POWER_W":
            return floor_band(value, self.power_w)
        return BUCKET_OF.get(self.tier(header, value), "")


def _graded(header: str) -> bool:
    """Whether the tiers grade ``header``: only a percentage has them."""
    return str(header).endswith("%")


def _eff(table: Mapping, power_w: float,
         by_model: Mapping[str, float]) -> tuple:
    known = ("vote", "floor", "ceiling", "corroborate")
    unknown = sorted(set(table) - set(known))
    if unknown:
        raise ScopeError("[eff] has no %s; it takes %s"
                            % (", ".join(_cliutil.shown(k) for k in unknown), ", ".join(known)))

    vote = _metric_list("[eff] vote", table.get("vote"))
    if vote is not None and not vote:
        raise ScopeError(
            "[eff] vote is empty, which leaves nothing to judge a job by. Omit "
            "it to use every graded percentage, or name at least one metric.")
    resolved = tuple(metric_header(n) for n in vote) if vote else None

    floor_table = table.get("floor")
    if floor_table is None:
        floors = power_floors(power_w, by_model)
    elif not isinstance(floor_table, Mapping):
        raise ScopeError(
            "[eff] floor must be a table per metric, not %s, e.g.\n"
            "  [eff.floor.power]\n  default = 100\n"
            "Write a bare [eff.floor] for no floors at all."
            % _cliutil.shown(floor_table))
    else:
        floors = {metric_header(name): _floor_table(
            "[eff.floor.%s]" % _cliutil.redact_value(name), body, power_w)
            for name, body in floor_table.items()}

    ceiling_table = _table(table, "ceiling", "[eff] ceiling")
    ceilings = dict(DEFAULT_VOTE_CEILING)
    for name, tier in ceiling_table.items():
        if str(tier) not in TIER_NAMES:
            raise ScopeError(
                "[eff.ceiling] %s = %s is not a tier; the tiers are %s"
                % (_cliutil.redact_value(name), _cliutil.shown(tier),
                   ", ".join(TIER_NAMES)))
        ceilings[metric_header(name)] = str(tier)

    both = sorted(set(resolved or ()) & set(floors))
    if both:
        raise ScopeError(
            "[eff] names %s as both a vote and a floor. A vote can only raise a "
            "verdict and a floor can only lower it, so a metric cannot be both; "
            "pick one." % ", ".join(_cliutil.redact_value(h) for h in both))

    _check_eff_names("[eff] vote", resolved)
    ungraded = ["%s (%s)" % (_cliutil.shown(name), _cliutil.redact_value(header))
                for name, header in zip(vote or (), resolved or ()) if not _graded(header)]
    if ungraded:
        raise ScopeError(
            "[eff] vote names %s, which the tiers do not grade, so it cannot vote. A vote takes "
            "a percentage metric: %s. A reading such as POWER_W can be a floor in [eff.floor] "
            "instead." % (", ".join(ungraded), ", ".join(sorted(_known_percent_headers()))))
    _check_eff_names("[eff] floor", tuple(floors) if floor_table else None)
    _check_eff_names("[eff.ceiling]",
                     tuple(metric_header(n) for n in ceiling_table))
    return resolved, floors, ceilings, _corroborate(table.get("corroborate"))


def _corroborate(table) -> dict[str, tuple[str, float]]:
    if table is None:
        return dict(DEFAULT_CORROBORATE)
    example = '  [eff.corroborate]\n  gpu = { sm_act = 0.1 }'
    if not isinstance(table, Mapping):
        raise ScopeError("[eff] corroborate must be a table, e.g.\n%s\nand not %s. Write a "
                         "bare [eff.corroborate] to check nothing."
                         % (example, _cliutil.shown(table)))
    pairs = {}
    for name, body in table.items():
        if not isinstance(body, Mapping) or len(body) != 1:
            raise ScopeError("[eff.corroborate] %s = %s must name ONE metric and its minimum, "
                             "e.g.\n%s" % (_cliutil.redact_value(name),
                                           _cliutil.shown(body), example))
        (other, raw), = body.items()
        minimum = _cutoff_number("[eff.corroborate] %s: %s"
                                 % (_cliutil.redact_value(name),
                                    _cliutil.redact_value(other)), raw)
        pairs[metric_header(name)] = (metric_header(other), minimum)
    _check_eff_names("[eff.corroborate]",
                     tuple(pairs) + tuple(o for o, _m in pairs.values()))
    return pairs


def _check_sections(data: Mapping) -> None:
    unknown = sorted(set(data) - KNOWN_SECTIONS)
    if unknown:
        raise ScopeError(
            "sgpu scope reads no table %s; its tables are %s. 'sgpu scope config --example' "
            "shows each."
            % (", ".join("[%s]" % _cliutil.redact_value(name) for name in unknown),
               ", ".join(sorted(KNOWN_SECTIONS))))


def _check_policy_keys(prom: Mapping, thr: Mapping, dfl: Mapping, chosen: Path) -> None:
    for old, new in sorted(RENAMED_PROMETHEUS_KEYS.items()):
        if old in prom:
            raise ScopeError("[prometheus] %s has been renamed to %s and the old name is not"
                             " read. Rename the key in %s; the value is unchanged."
                             % (old, new, _cliutil.redact_value(chosen)))
    _check_keys("[prometheus]", prom, PROMETHEUS_KEYS)
    stale = sorted(key for key in LEGACY_THRESHOLD_KEYS if key in thr)
    if stale:
        raise ScopeError("[thresholds] %s no longer apply at the top level; the band edges"
                         " now live per view and per metric, as [thresholds.summary.<edge>] and"
                         " [thresholds.timeslice.<edge>] (see sgpu scope config --example)"
                         % ", ".join(stale))
    _check_keys("[thresholds]", thr, THRESHOLD_KEYS)
    _check_keys("[defaults]", dfl, [f.name for f in fields(Defaults)])


def _check_eff_names(where: str, headers: tuple[str, ...] | None) -> None:
    if not headers:
        return
    known = _known_percent_headers() | _all_headers()
    strays = sorted(h for h in headers if h not in known)
    if strays:
        raise ScopeError(
            "%s names no metric %s. Use the short names 'sgpu scope probe --metrics' "
            "lists, e.g. gpu, sm_act, cpu, power."
            % (where, ", ".join(_cliutil.shown(h) for h in strays)))


def _all_headers() -> frozenset:
    from . import metrics
    return frozenset(metrics.catalog().by_header)


def _metric_list(where: str, raw) -> list | None:
    """``raw`` as metric names: only a list of quoted names is one.

    A table such as ``{ gpu = false }`` is refused, never read as the names of its keys.
    """
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        raise ScopeError("%s must be a list of metric names, such as [\"gpu\", \"sm_act\"], "
                         "not %s" % (where, _cliutil.shown(raw)))
    bad = [n for n in raw if not (isinstance(n, str) and n.strip())]
    if bad:
        raise ScopeError("%s must list each metric as a quoted name, not %s"
                         % (where, _cliutil.shown(bad[0])))
    return [n.strip() for n in raw]


def _floor_table(where: str, body, fallback: float) -> dict:
    if body is None:
        return {"": float(fallback)}
    if not isinstance(body, Mapping):
        raise ScopeError("%s must be a table, e.g.\n  %s\n  default = 100"
                            % (where, where))
    table = {}
    for key, value in body.items():
        table["" if key == "default" else str(key)] = _cutoff_number(
            "%s: %s" % (where, _cliutil.redact_value(key)), value)
    if "" not in table:
        raise ScopeError(
            "%s needs a `default`, the floor for hardware it does not name; "
            "otherwise a card with no entry has no floor and never caps" % where)
    return table


def power_floors(default: float = DEFAULT_POWER_W,
                 by_model: Mapping[str, float] | None = None) -> dict:
    table = {"": float(default)}
    table.update({str(model): float(value) for model, value in (by_model or {}).items()})
    return {POWER_HEADER: table}


def floor_band(value: float, floor: float) -> str:
    return "green" if value >= floor else "red"


@dataclass(frozen=True)
class Defaults:
    workers: int
    timeout: float
    min_elapsed: str = DEFAULT_MIN_ELAPSED
    days: int = DEFAULT_DAYS
    state: str = DEFAULT_STATE
    worst_jobs: int = DEFAULT_WORST_JOBS
    long_running: str = DEFAULT_LONG_RUNNING
    max_running_jobs: int = DEFAULT_MAX_RUNNING_JOBS
    verdict_window: str = DEFAULT_VERDICT_WINDOW
    running_min_elapsed: str = ""
    max_time: str = DEFAULT_MAX_TIME

    def min_elapsed_for(self, mode: str) -> tuple[str, str]:
        """``(duration, key)``; the key names the config line that supplied an invalid value."""
        if mode == "running" and self.running_min_elapsed:
            return self.running_min_elapsed, "running_min_elapsed"
        return self.min_elapsed, "min_elapsed"


REPORT_SECTIONS = ("problems", "metrics", "efficiency")

LEGEND_SHORT = "short"
LEGEND_FULL = "full"
LEGEND_OFF = "off"
LEGEND_MODES = (LEGEND_SHORT, LEGEND_FULL, LEGEND_OFF)

DEFAULT_PLOT_METRICS = ("GPU%", "DUTY%", "GMEM%", "SM_ACT%", "OCC%", "TENSOR%", "DRAM%")

DEFAULT_PLOT_PALETTE = (196, 46, 33, 208, 201, 51, 226, 129, 244, 39)

DEFAULT_HEAT_MAX_ROWS = 40
DEFAULT_PLOT_PANELS = 12


@dataclass(frozen=True)
class Report:
    sections: tuple[str, ...] = REPORT_SECTIONS
    legend: str = LEGEND_SHORT
    verify_windows: tuple[tuple[str, int], ...] = DEFAULT_VERIFY_WINDOWS


@dataclass(frozen=True)
class Plot:
    metrics: tuple[str, ...] = DEFAULT_PLOT_METRICS
    palette: tuple[int, ...] = DEFAULT_PLOT_PALETTE
    max_rows: int = DEFAULT_HEAT_MAX_ROWS
    panels: int = DEFAULT_PLOT_PANELS


ACCESS = ("read", "write", "read-write")

READABLE = frozenset(("read", "read-write"))
WRITABLE = frozenset(("write", "read-write"))


@dataclass(frozen=True)
class Location:
    path: str
    access: str = "read-write"

    @property
    def readable(self) -> bool:
        return self.access in READABLE

    @property
    def writable(self) -> bool:
        return self.access in WRITABLE


@dataclass(frozen=True)
class Store:
    path: tuple[str, ...] = ()
    location: tuple[Location, ...] = ()
    nolock: bool | None = None
    timeout: int = 5


@dataclass(frozen=True)
class Metrics:
    summary: tuple = ()
    timeseries: tuple = ()
    extended: tuple = ()
    host_summary: tuple = ()
    host_timeseries: tuple = ()
    host_extended: tuple = ()

    def __post_init__(self) -> None:
        from . import cpu as cpu_module
        from .dcgm import catalog, default_view, specs_named
        gpu_catalog = catalog()
        for name in VIEWS:
            if not getattr(self, name):
                object.__setattr__(self, name, tuple(default_view(name)))
            host = "host_" + name
            if not getattr(self, host):
                object.__setattr__(self, host, tuple(cpu_module.default_view(name)))
        required = [spec for spec in gpu_catalog.all_specs
                    if spec.key in gpu_catalog.jobstats_backed_keys]
        for name in ("summary", "extended"):
            listed = getattr(self, name)
            missing = [s for s in required if s.column not in {x.column for x in listed}]
            if missing:
                object.__setattr__(self, name, tuple(specs_named(
                    [s.key for s in listed] + [s.key for s in missing])))


@dataclass(frozen=True)
class Site:
    host_label: str = "host"
    jobid_label: str = "jobid"
    gpu_job_join: str = "nvidia_gpu_jobId"
    cgroup_selector: str = "step='',task=''"
    gpu_job_label: str = ""
    gpu_job_label_series: str = "DCGM_FI_PROF_SM_ACTIVE"
    cluster_label: str = "slurm_cluster"


SITE_KEYS_MAY_BE_EMPTY = frozenset({"gpu_job_label", "cluster_label"})

LABEL_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def gpu_join() -> str:
    return get_config().site.gpu_job_join


def cluster_matcher(cluster: str) -> str:
    """The matcher that keeps the job join to the Slurm ``cluster``.

    Empty when sacct named no cluster, or when ``[site] cluster_label`` is empty for an
    exporter that serves one cluster and labels no series with it. Raises ScopeError for a
    cluster name with a control character rather than put it in a selector.
    """
    label = get_config().site.cluster_label
    if not (label and cluster):
        return ""
    if any(unicodedata.category(char) == "Cc" for char in cluster):
        raise ScopeError(
            "sacct names the cluster %r, which holds a control character, so it cannot go "
            "in a Prometheus selector. Set [site] cluster_label = \"\" to read the GPU join "
            "without a cluster filter." % cluster)
    return "%s=%s" % (label, single_quoted(cluster))


def single_quoted(value: str) -> str:
    """``value`` as a single-quoted PromQL string, with its backslashes and single quotes escaped.

    A double quote stays as it is: inside single quotes PromQL refuses ``\\"`` as an
    unknown escape.
    """
    return "'%s'" % value.replace("\\", "\\\\").replace("'", "\\'")


def jobid_label() -> str:
    return get_config().site.jobid_label


def gpu_job_label() -> str:
    return get_config().site.gpu_job_label


def gpu_job_label_series() -> str:
    return get_config().site.gpu_job_label_series


def host_of(labels: Mapping[str, str], site: Optional["Site"] = None) -> str:
    site = get_config().site if site is None else site
    return str(labels.get(site.host_label, "?")).split(":")[0]


def short_host(name) -> str:
    return str(name).split(".")[0]


@dataclass(frozen=True)
class Config:
    prometheus_url: str | None
    sampling_period: int
    sampling_period_explicit: bool
    site_prom_config_path: str | None
    thresholds: Thresholds
    defaults: Defaults
    source_path: Path | None = None
    timeslice_thresholds: Thresholds = field(default_factory=Thresholds)
    metrics: "Metrics" = field(default_factory=lambda: Metrics())
    palette: Palette = field(default_factory=Palette)
    site: "Site" = field(default_factory=lambda: Site())
    prometheus_from: str = ""
    max_queries_per_second: float = DEFAULT_MAX_QUERIES_PER_SECOND
    query_burst: int = DEFAULT_QUERY_BURST
    report: "Report" = field(default_factory=lambda: Report())
    plot: "Plot" = field(default_factory=lambda: Plot())
    gpu: "Gpu" = field(default_factory=lambda: Gpu())
    host: "Host" = field(default_factory=lambda: Host())
    store: "Store" = field(default_factory=lambda: Store())
    mcp: "Mcp" = field(default_factory=lambda: Mcp())


@dataclass(frozen=True)
class Mcp:
    other_users: bool = False
    timeout: float = 150.0
    max_days: int = 14
    max_jobs: int = 8


@dataclass(frozen=True)
class Gpu:
    source: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.source:
            from .source import DEFAULT_PREFERENCE
            object.__setattr__(self, "source", DEFAULT_PREFERENCE)


@dataclass(frozen=True)
class Host:
    source: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.source:
            from .source import DEFAULT_HOST_PREFERENCE
            object.__setattr__(self, "source", DEFAULT_HOST_PREFERENCE)


def default_config_path(env: Mapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    base = env.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(base) / "sgpu" / "scope.toml"


def _repo_root() -> Path | None:
    root = _cliutil.repo_root(__file__, "src", "sgpu", "scope", "config.py")
    return Path(root) if root is not None else None


def legacy_config_pairs(env: Mapping[str, str] | None = None
                        ) -> tuple[tuple[Path, Path], ...]:
    env = os.environ if env is None else env
    base = env.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    pairs = []
    root = _repo_root()
    if root is not None:
        pairs.append((root / "config.toml", root / "scope.local.toml"))
        pairs.append((root / "jobscope.toml", root / "scope.toml"))
    pairs.append((Path(base) / "jobscope" / "config.toml", default_config_path(env)))
    return tuple(pairs)


def config_search_paths(env: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    paths = []
    root = _repo_root()
    if root is not None:
        for base in (root / _cliutil.CONFIG_DIR, root):
            paths.append(base / "scope.local.toml")
            paths.append(base / "scope.toml")
    paths.append(default_config_path(env))
    return tuple(paths)


def resolve_config_path(path: str | None = None,
                        env: Mapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    explicit = path if path is not None else env.get(CONFIG_ENV)
    if explicit:
        return Path(explicit)
    searched = config_search_paths(env)
    return next((p for p in searched if _cliutil.config_present(p, ScopeError)), searched[-1])


def init_target_path(env: Mapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    explicit = env.get(CONFIG_ENV)
    if explicit:
        return Path(explicit)
    root = _repo_root()
    if root is None:
        return default_config_path(env)
    holder = root / _cliutil.CONFIG_DIR
    return (holder if holder.is_dir() else root) / "scope.local.toml"


def read_toml(path) -> dict:
    """The parsed TOML file at ``path``.

    Raises ScopeError, naming the file and the cause, when it cannot be read or is not TOML.
    """
    return _read_toml(Path(path))


def _read_toml(path: Path) -> dict:
    try:
        with open(path, "rb") as fh:
            return _toml.load(fh)
    except OSError as exc:
        raise ScopeError("cannot read %s: %s"
                         % (_cliutil.redact_value(path), exc.strerror or exc)) from exc
    except ValueError as exc:
        raise ScopeError("cannot parse %s: %s" % (_cliutil.redact_value(path),
                                                  _cliutil.redact_value(str(exc)))) from exc


def load_config(path: str | None = None,
                env: Mapping[str, str] | None = None,
                gpu_source: str | None = None) -> Config:
    env = os.environ if env is None else env
    explicit = path if path is not None else env.get(CONFIG_ENV)
    chosen = resolve_config_path(path, env)
    found = _cliutil.config_present(chosen, ScopeError)
    if explicit and not found:
        raise ScopeError("sgpu scope config not found: %s" % _cliutil.redact_value(chosen))
    data = _read_toml(chosen) if found else {}

    _check_sections(data)
    sections = {name: _table(data, name, "[%s]" % name) for name in sorted(KNOWN_SECTIONS)}

    prom = sections["prometheus"]
    thr = sections["thresholds"]
    dfl = sections["defaults"]
    _check_policy_keys(prom, thr, dfl, chosen)
    for key, wanted in (("url", "the endpoint"),
                        ("credentials_file", "the file that holds USER:TOKEN"),
                        ("site_prom_config_path", "the directory that holds a jobstats config.py")):
        if key not in prom:
            continue
        if not isinstance(prom[key], str):
            raise ScopeError("[prometheus] %s must be a string, not %s"
                             % (key, _cliutil.shown(prom[key])))
        if not prom[key].strip():
            raise ScopeError("[prometheus] %s is empty. Name %s, or remove the key to leave it "
                             "unset" % (key, wanted))

    gpu_section = _gpu(sections["gpu"])
    host_section = _host(sections["host"])
    if gpu_source:
        from .source import parse_preference
        gpu_section = Gpu(source=parse_preference(gpu_source, "--gpu-source"))
    build_catalogs(sections["metrics"], gpu_section.source, host_section.source)

    power_w = _cutoff_number("[thresholds] power_w", thr.get("power_w", DEFAULT_POWER_W))
    by_model = {str(k): _cutoff_number("[thresholds] power_w_by_model: %s"
                                       % _cliutil.redact_value(k), v)
                for k, v in _table(thr, "power_w_by_model",
                                   "[thresholds] power_w_by_model").items()}
    edges = _edges(thr.get("edges"))
    named = [view for view in BAND_VIEWS if view in thr]
    if len(named) == 1:
        other = [view for view in BAND_VIEWS if view != named[0]][0]
        print("note: [thresholds.%s] is set but [thresholds.%s] is not, so the two"
              " views grade differently: %s keeps %s (nothing is inherited between"
              " them). 'sgpu scope config' prints both."
              % (named[0], other, other,
                 "the [thresholds] edges" if edges else "the built-in edges"),
              file=sys.stderr)
    vote, floors, ceilings, corroborate = _eff(sections["eff"], power_w, by_model)
    bands = {view: _band_table(thr.get(view, {}), view, floors, vote, ceilings,
                               base=edges, corroborate=corroborate)
             for view in BAND_VIEWS}

    defaults = Defaults(
        workers=_positive(dfl.get("workers", DEFAULT_WORKERS), "[defaults] workers"),
        timeout=_non_negative_float(dfl.get("timeout", DEFAULT_TIMEOUT), "[defaults] timeout"),
        min_elapsed=_duration_text(dfl.get("min_elapsed", DEFAULT_MIN_ELAPSED),
                                   "[defaults] min_elapsed"),
        running_min_elapsed=_duration_text(dfl.get("running_min_elapsed", ""),
                                           "[defaults] running_min_elapsed"),
        days=_positive(dfl.get("days", DEFAULT_DAYS), "[defaults] days"),
        state=_state_name(dfl.get("state", DEFAULT_STATE)),
        worst_jobs=_positive(dfl.get("worst_jobs", DEFAULT_WORST_JOBS),
                             "[defaults] worst_jobs"),
        long_running=_duration_text(dfl.get("long_running", DEFAULT_LONG_RUNNING),
                                    "[defaults] long_running"),
        max_running_jobs=_positive(dfl.get("max_running_jobs", DEFAULT_MAX_RUNNING_JOBS),
                                   "[defaults] max_running_jobs"),
        verdict_window=_duration(dfl.get("verdict_window", DEFAULT_VERDICT_WINDOW),
                                 "[defaults] verdict_window"),
        max_time=_duration_text(dfl.get("max_time", DEFAULT_MAX_TIME), "[defaults] max_time"),
    )
    url, url_from = _prometheus_url(prom, env, chosen)
    return Config(
        prometheus_url=url,
        prometheus_from=url_from,
        sampling_period=_positive(prom.get("sampling_period", DEFAULT_SAMPLING_PERIOD),
                                  "[prometheus] sampling_period"),
        sampling_period_explicit="sampling_period" in prom,
        max_queries_per_second=_non_negative_float(
            prom.get("max_queries_per_second", DEFAULT_MAX_QUERIES_PER_SECOND),
            "[prometheus] max_queries_per_second"),
        query_burst=_positive(prom.get("query_burst", DEFAULT_QUERY_BURST),
                              "[prometheus] query_burst"),
        site_prom_config_path=prom.get("site_prom_config_path"),
        thresholds=bands["summary"],
        defaults=defaults,
        source_path=chosen if found else None,
        timeslice_thresholds=bands["timeslice"],
        metrics=_metrics(sections["metrics"]),
        palette=_palette(sections["colors"]),
        site=_site(sections["site"]),
        report=_report(sections["report"]),
        plot=_plot(sections["plot"]),
        gpu=gpu_section,
        host=host_section,
        store=_store(sections["store"]),
        mcp=_mcp(sections["mcp"]),
    )


def _table(holder: Mapping, name: str, where: str) -> Mapping:
    """``holder[name]``: empty when absent, refused when present and not a table.

    ``eff = false``, ``0``, ``""`` or ``[]`` is a table written wrong, never one left out.
    """
    found = holder.get(name, {})
    if not isinstance(found, Mapping):
        raise ScopeError("%s must be a table, not %s" % (where, _cliutil.shown(found)))
    return found


def _non_negative_float(raw, where: str) -> float:
    """A number of 0 or more; nan and inf, which TOML also writes, would turn a limit off.

    Only a TOML integer or float is a number: ``true`` and a quoted number are refused.
    """
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ScopeError("%s = %s is not a number" % (where, _cliutil.shown(raw)))
    value = float(raw)
    if not math.isfinite(value):
        raise ScopeError("%s = %s is not a finite number" % (where, _cliutil.shown(raw)))
    if value < 0:
        raise ScopeError("%s cannot be negative, got %g" % (where, value))
    return value


def _duration_text(raw, where: str) -> str:
    """``raw`` when it is a string; read as a duration where it is used. ``30`` or ``false``
    is refused here rather than turned into text that only fails later."""
    if not isinstance(raw, str):
        raise ScopeError('%s must be a duration such as "30m", not %s'
                         % (where, _cliutil.shown(raw)))
    return raw


def _duration(raw, where: str) -> str:
    text = str(raw).strip()
    try:
        parse_duration(text)
    except ScopeError as exc:
        raise ScopeError("%s: %s" % (where, exc))
    return text


def _positive(raw, where: str) -> int:
    """A TOML integer of 1 or more; a fraction, a string or a boolean is refused, not converted."""
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ScopeError("%s = %s is not a whole number" % (where, _cliutil.shown(raw)))
    if raw < 1:
        raise ScopeError("%s must be at least 1, not %d" % (where, raw))
    return raw


def _state_name(raw) -> str:
    from .slurm import states_for
    name = str(raw).strip().lower()
    try:
        states_for(name)
    except ScopeError as exc:
        raise ScopeError("[defaults] state = %s: %s"
                         % (_cliutil.shown(raw), _cliutil.redact_value(str(exc))))
    return name


def _site(table: Mapping) -> Site:
    defaults = {f.name: f.default for f in fields(Site)}
    known = set(defaults)
    unknown = sorted(set(table) - known)
    if unknown:
        raise ScopeError(
            "[site] does not know %s. Valid keys: %s."
            % (", ".join(_cliutil.shown(k) for k in unknown), ", ".join(sorted(known))))
    values = {}
    for name in known:
        if name in table:
            raw = table[name]
            if not isinstance(raw, str):
                raise ScopeError("[site] %s must be a string" % name)
            value = raw.strip()
            if not value and name not in SITE_KEYS_MAY_BE_EMPTY:
                raise ScopeError("[site] %s must be a non-empty string" % name)
            if name == "cluster_label" and value and not LABEL_NAME.match(value):
                raise ScopeError(
                    "[site] cluster_label = %s is not a label name. Name the label that "
                    "carries the Slurm cluster on the GPU join series, such as "
                    "\"slurm_cluster\", or set \"\" for an exporter that serves one cluster."
                    % _cliutil.shown(value))
            values[name] = value
    return Site(**values)


def _verify_windows(table: Mapping) -> tuple[str, ...]:
    if "verify_windows" not in table:
        return DEFAULT_VERIFY_WINDOWS
    raw = table["verify_windows"]
    if isinstance(raw, str) or not isinstance(raw, (list, tuple)):
        raise ScopeError(
            "[report] verify_windows must be a list of durations, e.g. %r"
            % (list(DEFAULT_VERIFY_WINDOWS),))
    labels = [str(item).strip() for item in raw]
    return tuple(sorted(((text, parse_duration(text)) for text in labels),
                        key=lambda pair: pair[1], reverse=True))


def _mcp(table: Mapping) -> Mcp:
    known = {"other_users", "timeout", "max_days", "max_jobs"}
    unknown = sorted(set(table) - known)
    if unknown:
        raise ScopeError(
            "[mcp] does not know %s. Valid keys: %s."
            % (", ".join(_cliutil.shown(k) for k in unknown), ", ".join(sorted(known))))
    other_users = table.get("other_users", False)
    if not isinstance(other_users, bool):
        raise ScopeError("[mcp] other_users must be a boolean")
    timeout = _non_negative_float(table.get("timeout", 150.0), "[mcp] timeout")
    if timeout == 0:
        raise ScopeError("[mcp] timeout must be a finite number above 0")
    return Mcp(
        other_users=other_users,
        timeout=timeout,
        max_days=_positive(table.get("max_days", 14), "[mcp] max_days"),
        max_jobs=_positive(table.get("max_jobs", 8), "[mcp] max_jobs"),
    )


def _report(table: Mapping) -> Report:
    unknown = sorted(set(table) - {"sections", "legend", "verify_windows"})
    if unknown:
        raise ScopeError(
            "[report] does not know %s. Valid keys: sections, legend, verify_windows."
            % ", ".join(_cliutil.shown(k) for k in unknown))
    windows = _verify_windows(table)
    legend = str(table.get("legend", LEGEND_SHORT)).strip().lower()
    if legend not in LEGEND_MODES:
        raise ScopeError("[report] legend has no %s; it takes %s"
                         % (_cliutil.shown(legend), ", ".join(LEGEND_MODES)))
    if "sections" not in table:
        return Report(legend=legend, verify_windows=windows)
    raw = table["sections"]
    if isinstance(raw, str) or not isinstance(raw, (list, tuple)):
        raise ScopeError(
            "[report] sections must be a list, e.g. sections = %r" % (list(REPORT_SECTIONS),))
    chosen = [str(x).strip() for x in raw]
    bad = [x for x in chosen if x not in REPORT_SECTIONS]
    if bad:
        raise ScopeError("[report] sections has no %s; it takes %s"
                            % (", ".join(_cliutil.shown(x) for x in bad),
                               ", ".join(REPORT_SECTIONS)))
    seen = [x for i, x in enumerate(chosen) if x in chosen[:i]]
    if seen:
        raise ScopeError("[report] sections repeats %s" % ", ".join(sorted(set(seen))))
    return Report(sections=tuple(chosen), legend=legend, verify_windows=windows)


def _store_paths(raw, where: str) -> tuple[str, ...]:
    if isinstance(raw, str):
        return (raw,) if raw.strip() else ()
    if not isinstance(raw, (list, tuple)):
        raise ScopeError("%s must be a path or a list of paths, not %s"
                         % (where, _cliutil.shown(raw)))
    for item in raw:
        if not isinstance(item, str):
            raise ScopeError("%s must list each path as a quoted string, not %s"
                             % (where, _cliutil.shown(item)))
        if not item.strip():
            raise ScopeError("an empty path in %s names no file; remove it" % where)
    return tuple(raw)


def _store_locations(raw, where: str) -> tuple[Location, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ScopeError("%s must be a list of tables, written [[store.location]]" % where)
    out = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, Mapping):
            raise ScopeError("%s entry %d must be a table with a path and an access"
                             % (where, index))
        unknown = sorted(set(item) - {"path", "access"})
        if unknown:
            raise ScopeError("%s entry %d does not know %s. Valid keys: access, path."
                             % (where, index, ", ".join(_cliutil.shown(k) for k in unknown)))
        location = item.get("path", "")
        if not isinstance(location, str):
            raise ScopeError("%s entry %d path must be a quoted string, not %s"
                             % (where, index, _cliutil.shown(location)))
        location = location.strip()
        if not location:
            raise ScopeError("%s entry %d has no path" % (where, index))
        access = item.get("access", "read-write")
        access = access.strip() if isinstance(access, str) else access
        if access not in ACCESS:
            raise ScopeError(
                "%s entry %d has access %s; it must be one of %s. A replica on a filesystem "
                "that cannot take transactional writes wants \"read\"."
                % (where, index, _cliutil.shown(access), ", ".join(ACCESS)))
        out.append(Location(path=location, access=access))
    return tuple(out)


def _store(table: Mapping) -> Store:
    known = {f.name for f in fields(Store)}
    unknown = sorted(set(table) - known)
    if unknown:
        raise ScopeError(
            "[store] does not know %s. Valid keys: %s. Collector settings (partitions, "
            "window, max_rows, collect_to) belong in store.toml, which `sgpu store` reads."
            % (", ".join(_cliutil.shown(k) for k in unknown), ", ".join(sorted(known))))
    values = {}
    if "location" in table and "path" in table:
        raise ScopeError(
            "[store] has both `path` and [[store.location]]. Use one: `path` for stores the "
            "tools may read and write, [[store.location]] when one of them is a read-only "
            "copy.")
    if "location" in table:
        values["location"] = _store_locations(table["location"], "[store] location")
    elif "path" in table:
        values["location"] = tuple(
            Location(path=p) for p in _store_paths(table["path"], "[store] path"))
    if "location" in values:
        values["path"] = tuple(one.path for one in values["location"] if one.readable)
    if "timeout" in table:
        number = table["timeout"]
        if isinstance(number, bool) or not isinstance(number, int) or number < 0:
            raise ScopeError("[store] timeout must be a whole number of seconds")
        values["timeout"] = number
    if "nolock" in table:
        if not isinstance(table["nolock"], bool):
            raise ScopeError("[store] nolock must be true or false, not %s"
                             % _cliutil.shown(table["nolock"]))
        values["nolock"] = table["nolock"]
    return Store(**values)


def _plot(table: Mapping) -> Plot:
    known = {f.name for f in fields(Plot)}
    unknown = sorted(set(table) - known)
    if unknown:
        raise ScopeError("[plot] does not know %s. Valid keys: %s."
                            % (", ".join(_cliutil.shown(k) for k in unknown),
                               ", ".join(sorted(known))))
    values = {}
    for name in ("metrics", "palette"):
        if name not in table:
            continue
        raw = table[name]
        if isinstance(raw, str) or not isinstance(raw, (list, tuple)):
            raise ScopeError("[plot] %s must be a list" % name)
        if not raw:
            raise ScopeError("[plot] %s is empty; omit the key to keep the default"
                                % name)
        values[name] = tuple(raw)
    if "metrics" in values:
        for metric in values["metrics"]:
            if not isinstance(metric, str) or not metric.strip():
                raise ScopeError("[plot] metrics must list each metric as a quoted name, not %s"
                                 % _cliutil.shown(metric))
        values["metrics"] = tuple(metric_header(m.strip()) for m in values["metrics"])
    if "palette" in values:
        for colour in values["palette"]:
            if isinstance(colour, bool) or not isinstance(colour, int) or not 0 <= colour <= 255:
                raise ScopeError(
                    "[plot] palette takes 256-color codes (0-255), not %s"
                    % _cliutil.shown(colour))
    for name in ("max_rows", "panels"):
        if name in table:
            raw = table[name]
            if not isinstance(raw, int) or isinstance(raw, bool) or raw < 1:
                raise ScopeError("[plot] %s must be a positive integer, not %s"
                                    % (name, _cliutil.shown(raw)))
            values[name] = raw
    return Plot(**values)


VIEWS = ("summary", "timeseries", "extended")

FAMILIES = ("dcgm", "nvml", "cgroup")

_GPU_KEYS = {"query", "header", "reducer", "agg", "scale", "decimals", "unit"}
_CGROUP_KEYS = {"query", "header", "kind", "denom", "decimals"}


def _definitions(table: Mapping) -> Mapping:
    """The family tables of ``table``; a table under a view name is left for the view to refuse."""
    return {key: value for key, value in table.items()
            if isinstance(value, Mapping) and key not in VIEWS}


def _builtin_named(family: str, name: str):
    if family == "cgroup":
        from .cpu import CGROUP_METRICS
        return next((spec for spec in CGROUP_METRICS if spec.key == name), None)
    from .dcgm import METRICS
    return next((spec for spec in METRICS
                 if spec.key == name and spec.family == family), None)


def _one_of(where: str, body: Mapping, key: str, allowed, default: str) -> str:
    raw = body.get(key, default)
    value = str(raw).strip().lower()
    if value not in allowed:
        raise ScopeError("%s %s must be %s, not %s"
                            % (where, key, " or ".join(allowed), _cliutil.shown(raw)))
    return value


def _gpu_spec(family: str, name: str, body: Mapping):
    from .dcgm import MetricSpec
    where = "[metrics.%s.%s]" % (family, _cliutil.redact_value(name))
    _check_keys(where, body, _GPU_KEYS)
    base = _builtin_named(family, name)
    return MetricSpec(
        key=name,
        header=_header(where, body, name, base),
        metric=_query(where, body),
        scale=_number(where, body, "scale", base.scale if base else 1.0),
        decimals=_int(where, body, "decimals", base.decimals if base else 1),
        group="all",
        reducer=_one_of(where, body, "reducer", ("avg", "max", "delta"),
                        base.reducer if base else "avg"),
        agg=_one_of(where, body, "agg", ("mean", "sum", "max"),
                    base.agg if base else "mean"),
        family=family,
        uuid_label="uuid" if family == "nvml" else "UUID")


def _cgroup_spec(name: str, body: Mapping):
    from .cpu import CgroupSpec
    where = "[metrics.cgroup.%s]" % _cliutil.redact_value(name)
    _check_keys(where, body, _CGROUP_KEYS)
    base = _builtin_named("cgroup", name)
    denom = _one_of(where, body, "denom", ("cpus", "total_memory"),
                    base.denom if base else "total_memory")
    return CgroupSpec(
        key=name, header=_header(where, body, name, base), metric=_query(where, body),
        kind=_one_of(where, body, "kind", ("gauge", "rate"), base.kind if base else "gauge"),
        denom=denom, decimals=_int(where, body, "decimals", base.decimals if base else 1),
        group="all")


def _check_keys(where: str, body: Mapping, allowed) -> None:
    stray = sorted(set(body) - set(allowed))
    if stray:
        raise ScopeError("%s does not take %s; it takes %s"
                            % (where, ", ".join(_cliutil.shown(k) for k in stray),
                               ", ".join(sorted(allowed))))


def _query(where: str, body: Mapping) -> str:
    raw = body.get("query")
    if not isinstance(raw, str) or not raw.strip():
        raise ScopeError("%s needs query = \"<prometheus series>\": the series "
                            "name exactly as 'sgpu scope probe --metrics' lists it" % where)
    return raw.strip()


def _header(where: str, body: Mapping, name: str, base=None) -> str:
    raw = body.get("header")
    if raw is None:
        return base.header if base is not None else name.upper()
    if not isinstance(raw, str) or not raw.strip():
        raise ScopeError("%s header must be a non-empty string" % where)
    return raw.strip()


def _number(where: str, body: Mapping, key: str, default: float) -> float:
    raw = body.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        raise ScopeError("%s %s must be a finite number, not %s"
                         % (where, key, _cliutil.shown(raw)))
    return float(raw)


def _int(where: str, body: Mapping, key: str, default: int) -> int:
    raw = body.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ScopeError("%s %s must be an integer, not %s" % (where, key, _cliutil.shown(raw)))
    if raw < 0:
        raise ScopeError("%s %s must not be negative" % (where, key))
    return raw


def _gpu(table: Mapping) -> "Gpu":
    from .source import parse_preference
    unknown = sorted(set(table) - {"source"})
    if unknown:
        raise ScopeError("[gpu] has no %s; it takes source"
                            % ", ".join(_cliutil.shown(k) for k in unknown))
    if "source" not in table:
        return Gpu()
    return Gpu(source=parse_preference(table["source"]))


def _host(table: Mapping) -> "Host":
    from .source import HOST_SOURCES, parse_preference
    unknown = sorted(set(table) - {"source"})
    if unknown:
        raise ScopeError("[host] has no %s; it takes source"
                            % ", ".join(_cliutil.shown(k) for k in unknown))
    if "source" not in table:
        return Host()
    return Host(source=parse_preference(table["source"], "[host] source", HOST_SOURCES))


def _site_specs(table: Mapping) -> tuple[list, list]:
    definitions = _definitions(table)
    stray = sorted(set(definitions) - set(FAMILIES))
    if stray:
        raise ScopeError(
            "[metrics] has no family %s; the families are %s"
            % (", ".join(_cliutil.shown(k) for k in stray), ", ".join(FAMILIES)))
    gpu, cgroup = [], []
    for family in FAMILIES:
        for name, body in (definitions.get(family) or {}).items():
            if name in VIEWS:
                continue
            if not isinstance(body, Mapping):
                label = _cliutil.redact_value(name)
                raise ScopeError(
                    "[metrics.%s.%s] must be a table, e.g.\n"
                    '  [metrics.%s.%s]\n  query = "..."' % (family, label, family, label))
            if family == "cgroup":
                cgroup.append(_cgroup_spec(name, body))
            else:
                gpu.append(_gpu_spec(family, name, body))
    return gpu, cgroup


def build_catalogs(table: Mapping, gpu_pref: tuple[str, ...],
                   host_pref: tuple[str, ...]) -> None:
    from . import cpu, dcgm
    gpu_specs, cgroup_specs = _site_specs(table)
    try:
        dcgm.register(gpu_specs, gpu_pref)
    except dcgm.NameClash as clash:
        raise ScopeError(_name_clash(clash)) from None
    cpu.register(cgroup_specs)
    cpu.set_preference(host_pref)


def _name_clash(clash) -> str:
    from .dcgm import METRICS
    pair = (clash.first, clash.second)
    builtin = next((spec for spec in pair if spec in METRICS), None)
    named = ["the built-in %s" % spec.header if spec in METRICS
             else "[metrics.%s.%s]" % (spec.family, _cliutil.redact_value(spec.key))
             for spec in pair]
    fix = "Give one of them a name and a header that no other metric answers to."
    if builtin is not None:
        fix = ("To change how %s is read, write [metrics.%s.%s] instead; to add a metric, give "
               "it a name and a header that no other metric answers to."
               % (builtin.header, builtin.family, builtin.key))
    return "%s and %s both answer to the name %s. %s" % (named[0], named[1],
                                                         _cliutil.shown(clash.name), fix)


def _metrics(table: Mapping) -> Metrics:
    from . import cpu as cpu_module
    from . import dcgm as dcgm_module
    from .dcgm import spec_named, specs_named
    gpu_catalog = dcgm_module.catalog()
    families = _definitions(table)
    leading = gpu_catalog.resolved.leading_exporter()
    _note_unread_view_lists(table, families, leading)
    per_source = {view: names for view, names in (families.get(leading) or {}).items()
                  if view in VIEWS}
    table = {k: v for k, v in table.items() if k not in families}
    table = dict(per_source, **table)
    unknown = [key for key in table if key not in VIEWS]
    if unknown:
        raise ScopeError(
            "[metrics] has no %s; it takes %s, or a family table such as "
            "[metrics.dcgm.<name>] to define a metric"
            % (", ".join(_cliutil.redact_value(k) for k in sorted(unknown)), ", ".join(VIEWS)))
    resolved = {}
    for view, names in table.items():
        if isinstance(names, str):
            if names.strip().lower() != "all":
                raise ScopeError('[metrics] %s = %s must be a list of metric names'
                                    ' or the string "all"' % (view, _cliutil.shown(names)))
            resolved[view] = tuple(gpu_catalog.all_specs)
            resolved["host_" + view] = tuple(cpu_module.default_view("extended"))
            continue
        if not isinstance(names, (list, tuple)):
            raise ScopeError('[metrics] %s must be a list of metric names or "all",'
                               " not %s" % (view, _cliutil.shown(names)))
        both = [n for n in names
                if spec_named(n) is not None and cpu_module.spec_named(n) is not None]
        if both:
            raise ScopeError(_cliutil.redact_value(
                "[metrics] %s: %s names both %s and %s. Write %s for the GPU column or"
                " %s for the host one."
                % (view, ", ".join(repr(n) for n in both),
                   spec_named(both[0]).header, cpu_module.spec_named(both[0]).header,
                   repr(spec_named(both[0]).header.lower()),
                   repr(cpu_module.spec_named(both[0]).header.lower()))))
        gpu_names = [n for n in names if spec_named(n) is not None]
        host_names = [n for n in names if cpu_module.spec_named(n) is not None]
        strays = [n for n in names if n not in gpu_names and n not in host_names]
        if strays:
            raise ScopeError(
                "[metrics] %s names no metric %s; the catalog is %s"
                % (view, ", ".join(_cliutil.shown(n) for n in strays),
                   ", ".join(_cliutil.redact_value(n) for n in tuple(gpu_catalog.names)
                             + tuple(cpu_module.catalog().names))))
        if not names:
            raise ScopeError("[metrics] %s is empty; omit it to keep the built-in"
                                " list, or name at least one metric" % view)
        if gpu_names:
            resolved[view] = tuple(specs_named(gpu_names))
        if host_names:
            resolved["host_" + view] = tuple(cpu_module.specs_named(host_names))
    return Metrics(**resolved)


def _note_unread_view_lists(table: Mapping, families: Mapping, leading: str) -> None:
    for family, body in sorted(families.items()):
        for view in sorted(set(body) & set(VIEWS)):
            if family != leading:
                why = ("only [metrics.%s], the family that serves GPU columns first, holds view"
                       " lists that apply; move it to [metrics] to use it" % leading)
            elif view in table:
                why = "the [metrics] %s list wins over it" % view
            else:
                continue
            print("note: [metrics.%s] %s is not read: %s." % (family, view, why),
                  file=sys.stderr)


def _palette(table: Mapping) -> Palette:
    unknown = [key for key in table if key not in COLOR_ROLES]
    if unknown:
        raise ScopeError("[colors] has no %s; it takes %s"
                            % (", ".join(_cliutil.redact_value(k) for k in sorted(unknown)),
                               ", ".join(COLOR_ROLES)))
    colors = {}
    for role, raw in table.items():
        colour = str(raw).strip().lower()
        if not valid_colour(colour):
            raise ScopeError(
                "[colors] %s = %s is not a color; it takes %s, or color(N) with N from 0 to"
                " 255 for the 256-color palette"
                % (role, _cliutil.shown(raw), ", ".join(sorted(_SGR_NAMED))))
        colors[role] = colour
    return Palette(colors=colors)


def _known_percent_headers() -> frozenset:
    from .cpu import catalog as host_catalog
    from .dcgm import catalog, columns_for
    return frozenset([header for _key, header, _dec
                      in columns_for(catalog().all_specs)
                      if header.endswith("%")]
                     + [header for header in host_catalog().headers
                        if header.endswith("%")])


def _finite(where: str, value: float) -> float:
    """``value``, which a cutoff needs to be finite; TOML also writes inf and nan as numbers.

    A cutoff of infinity or NaN would put every reading on one side of it, so that a busy GPU
    could read as idle, and the configuration is refused instead.
    """
    if not math.isfinite(value):
        raise ScopeError("%s = %r is not a finite number; a cutoff of infinity or NaN would "
                         "put every reading on one side of it" % (where, value))
    return value


def _cutoff_number(where: str, raw) -> float:
    """``raw`` as a finite cutoff; only a TOML integer or float is one, not ``true`` or ``"2"``."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ScopeError("%s = %s is not a number" % (where, _cliutil.shown(raw)))
    return _finite(where, float(raw))


def _edges(raw) -> dict[str, float]:
    if raw is None:
        return {}
    example = "edges = [%s]" % ", ".join("%g" % DEFAULT_BANDS[k] for k in EDGE_KEYS)
    if isinstance(raw, str) or not isinstance(raw, (list, tuple)):
        raise ScopeError("[thresholds] edges must be a list of %d numbers. Example: %s"
                            % (len(EDGE_KEYS), example))
    if len(raw) != len(EDGE_KEYS):
        raise ScopeError(
            "[thresholds] edges takes %d numbers, one per band edge (%s), not %d"
            ". Example: %s" % (len(EDGE_KEYS), ", ".join(EDGE_KEYS), len(raw), example))
    out = {}
    for key, value in zip(EDGE_KEYS, raw):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ScopeError("[thresholds] edges: %s is not a number. Example: %s"
                             % (_cliutil.shown(value), example))
        out[key] = _finite("[thresholds] edges: %s" % key, float(value))
    return out


def _band_table(table: Mapping, view: str, floors: Mapping,
                vote: tuple[str, ...] | None, ceilings: Mapping,
                base: Mapping[str, float] | None = None,
                corroborate: Mapping | None = None) -> Thresholds:
    where = "[thresholds.%s]" % view
    if not isinstance(table, Mapping):
        raise ScopeError("%s must be a table of edge names (%s), not a value"
                            % (where, ", ".join(EDGE_KEYS)))
    unknown = [key for key in table if key not in EDGE_KEYS]
    if unknown:
        raise ScopeError(
            "%s has no edge %s; it takes %s, each its own table, e.g.\n"
            "  [thresholds.%s.wasteful]\n  default = 2\n  gpu = 2\n  cpu = 5"
            % (where, ", ".join(_cliutil.redact_value(k) for k in sorted(unknown)),
               ", ".join(EDGE_KEYS), view))

    known = _known_percent_headers()
    defaults, by_metric = dict(base or {}), {}
    for key in EDGE_KEYS:
        if key not in table:
            continue
        edges, at = table[key], "[thresholds.%s.%s]" % (view, key)
        if not isinstance(edges, Mapping):
            raise ScopeError(
                "%s must be a table of per-metric cutoffs, not a bare value;"
                " write\n  %s\n  default = %s"
                % (at, at, _cliutil.redact_value(str(edges))))
        strays = sorted(name for name in edges
                        if name != "default" and metric_header(name) not in known)
        if strays:
            raise ScopeError(
                "%s names no percentage metric %s. Write default, or the short name of a"
                " percentage column that 'sgpu scope probe --metrics' lists, e.g. gpu, cpu,"
                " sm_act." % (at, ", ".join(_cliutil.shown(name) for name in strays)))
        for name, raw in edges.items():
            value = _cutoff_number("%s: %s" % (at, _cliutil.redact_value(name)), raw)
            if name == "default":
                defaults[key] = value
            else:
                by_metric.setdefault(metric_header(name), {})[key] = value

    bands = Thresholds(defaults=defaults, by_metric=by_metric, floors=floors,
                       vote=vote, ceilings=ceilings,
                       corroborate=(dict(DEFAULT_CORROBORATE) if corroborate is None
                                    else corroborate))
    _check_order(bands, where)
    return bands


def _check_order(bands: Thresholds, where: str) -> None:
    for header in [""] + sorted(bands.by_metric):
        edges = bands.edges(header)
        if list(edges) != sorted(edges):
            raise ScopeError(
                "%s: %s edges must not decrease, but %s are %s; a band between two"
                " of them can never be reached"
                % (where, "the default" if not header else header,
                   "/".join(EDGE_KEYS), "/".join("%g" % e for e in edges)))


def _discover_site_jobstats_dir() -> str | None:
    path = shutil.which("jobstats")
    return os.path.dirname(path) if path else None


def resolve_prometheus(cfg: Config) -> tuple[str, int]:
    url, sampling_period, _source = _resolve_endpoint(cfg)
    return url, sampling_period


def endpoint_source(cfg: Config) -> str:
    try:
        return _resolve_endpoint(cfg)[2]
    except ScopeError:
        return ""


def effective_sampling_period(cfg: Config) -> int:
    """The scrape interval a query resolves, a jobstats SAMPLING_PERIOD included.

    It is what the Prometheus client and so the archive collector use, read from the
    configuration and the jobstats config.py alone, so an archive read needs no endpoint. When
    no endpoint resolves it is the configured interval, and a live query then fails on its own.
    """
    try:
        return resolve_prometheus(cfg)[1]
    except ScopeError:
        return cfg.sampling_period


def _resolve_endpoint(cfg: Config) -> tuple[str, int, str]:
    url = cfg.prometheus_url
    sampling_period = cfg.sampling_period
    source = cfg.prometheus_from
    if not url:
        explicit = cfg.site_prom_config_path
        site_path = explicit or _discover_site_jobstats_dir()
        if site_path:
            site_url, site_sp = _read_site_prometheus(site_path, required=bool(explicit))
            if site_url:
                url = site_url
                source = "%s/config.py (jobstats%s)" % (
                    site_path.rstrip("/"), "" if explicit else ", auto-discovered")
                if site_sp and not cfg.sampling_period_explicit:
                    sampling_period = int(site_sp)
    if not url:
        raise ScopeError(_no_endpoint_message(cfg))
    if not _cliutil.is_http_url(url):
        raise ScopeError(
            "the Prometheus endpoint%s is not an http:// or https:// URL with a host: %s."
            " Percent-encode each reserved character (/ ? # @ : %%) of a credential written"
            " into the URL, or keep the credential in [prometheus] credentials_file."
            % (" from %s" % source if source else "", redact_url(url)))
    return url, sampling_period, source


def _read_site_prometheus(config_path: str,
                          required: bool = True) -> tuple[str | None, int | None]:
    """PROM_SERVER and SAMPLING_PERIOD from a jobstats config.py, read without running it.

    Only plain literal assignments count, so a value the file computes is not used.
    """
    cfg_file = os.path.join(config_path, "config.py")
    if not os.path.isfile(cfg_file):
        if required:
            raise ScopeError("no jobstats config.py found in %s" % _cliutil.shown(config_path))
        return None, None
    try:
        with open(cfg_file, encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), cfg_file)
    except (OSError, SyntaxError, ValueError) as exc:
        if required:
            raise ScopeError(
                "could not read the site jobstats config from %s: %s"
                % (_cliutil.shown(config_path), _cliutil.redact_path(str(exc))))
        return None, None
    found: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        if isinstance(target, ast.Name) and target.id in ("PROM_SERVER", "SAMPLING_PERIOD"):
            try:
                found[target.id] = ast.literal_eval(value)
            except (ValueError, TypeError, RecursionError):
                found[target.id] = None
    server = found.get("PROM_SERVER")
    period = found.get("SAMPLING_PERIOD")
    return (server if isinstance(server, str) else None,
            int(period) if isinstance(period, (int, float)) and not isinstance(period, bool)
            and math.isfinite(period) and period == int(period) and period >= 1 else None)


def _read_credentials(spec: str, config_path: Path) -> str:
    """The file's ``USER:TOKEN`` with each part percent-encoded, ready to go before ``@``."""
    path = Path(os.path.expanduser(spec))
    if not path.is_absolute():
        path = config_path.parent / path
    shown = _cliutil.redact_value(path)
    if not path.exists():
        raise ScopeError("[prometheus] credentials_file not found: %s" % shown)

    mode = path.stat().st_mode
    if mode & 0o077:
        raise ScopeError(
            "[prometheus] credentials_file %s is readable by group or other (mode %s)."
            " It holds a Prometheus credential: chmod 600 %s" % (shown, oct(mode & 0o777), shown))

    text = path.read_text().strip()
    if not text:
        raise ScopeError("[prometheus] credentials_file is empty: %s" % shown)
    if "://" in text:
        raise ScopeError(
            "[prometheus] credentials_file %s looks like a URL. It should hold only the"
            " credential, as USER:TOKEN on one line; the endpoint goes in [prometheus] url."
            % path)
    if "@" in text:
        raise ScopeError(
            "[prometheus] credentials_file %s must not contain '@'; write USER:TOKEN"
            " only, without the host." % path)
    user, colon, token = text.partition(":")
    if not colon:
        raise ScopeError(
            "[prometheus] credentials_file %s holds no ':'. Write USER:TOKEN on one line;"
            " a token alone is not sent." % path)
    return "%s:%s" % (urllib.parse.quote(user, safe=""), urllib.parse.quote(token, safe=""))


def _prometheus_url(prom: Mapping, env: Mapping[str, str],
                    config_path: Path) -> tuple[str | None, str]:
    if env.get(PROM_URL_ENV):
        if prom.get("credentials_file"):
            print("note: $%s is set, so [prometheus] credentials_file is not being read."
                  " Unset it to use the file." % PROM_URL_ENV, file=sys.stderr)
        return env[PROM_URL_ENV], "$" + PROM_URL_ENV

    url = prom.get("url")
    creds = prom.get("credentials_file")
    if not creds:
        return (url or None), ("[prometheus] url" if url else "")
    if not url:
        raise ScopeError(
            "[prometheus] credentials_file is set but url is not. The file holds only the"
            " credential; the endpoint it belongs to goes in [prometheus] url.")

    text = str(url)
    scheme = _URL_SCHEME.match(text)
    if not scheme:
        raise ScopeError(
            "[prometheus] url must include a scheme (https://...) to use credentials_file;"
            " got %s" % redact_url(text))
    if "@" in text:
        raise ScopeError(
            "[prometheus] url already embeds a credential and credentials_file is also"
            " set. Keep the secret in one place: strip the 'USER:TOKEN@' from url.")

    spliced = "%s%s@%s" % (scheme.group(0), _read_credentials(str(creds), config_path),
                           text[scheme.end():])
    return spliced, "[prometheus] url + credentials_file"


_URL_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://")


def redact_url(url: str) -> str:
    """``url`` with everything from the end of its scheme to its last ``@`` shown as ``***``.

    The last ``@``, so that a credential holding an unencoded ``/`` or ``@`` is hidden whole;
    a URL without a scheme is redacted the same way.
    """
    text = str(url)
    scheme = _URL_SCHEME.match(text)
    head = scheme.group(0) if scheme else ""
    if "@" not in text[len(head):]:
        return text
    return head + "***@" + text.rpartition("@")[2]


def _no_endpoint_message(cfg: Config) -> str:
    target = cfg.source_path or default_config_path()
    return (
        "no Prometheus endpoint configured; running jobs, --ts, --verify and --no-jobstats "
        "need one.\n"
        "(No 'jobstats' binary with a usable config.py was found on your PATH.)\n"
        "Fix any one of:\n"
        "  - set the SGPU_SCOPE_PROM_URL environment variable, or\n"
        '  - add [prometheus] url = "https://.../api/prom" to %s, or\n'
        "  - set [prometheus] site_prom_config_path to a dir holding a jobstats config.py.\n"
        "Without one, only finished jobs can be measured, from what is stored: the jobstats\n"
        "summary that sacct returns, which is all that 'sgpu scope finished --no-dcgm' and\n"
        "'sgpu scope finished --cpu' read, and the [store] archive for the GPU columns it holds.\n"
        "--cpu selects columns and does not stop the queries:\n"
        "'sgpu scope running --cpu' still needs an endpoint." % target)


_active: Config | None = None


def get_config() -> Config:
    global _active
    if _active is None:
        _active = load_config()
    return _active


def set_config(cfg: Config) -> None:
    global _active
    _active = cfg


def reset_config() -> None:
    global _active
    _active = None


def example_config_text() -> str:
    return (importlib.resources.files(__package__) / "config.example.toml").read_text()
