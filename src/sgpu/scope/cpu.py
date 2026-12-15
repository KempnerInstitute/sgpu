import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from .. import _epoch, _whole
from . import config, source
from .jobstats import store_as
from .ownership import job_id
from .prometheus import (
    Fetch,
    PrometheusClient,
    discontinued,
    failure,
    merge_scrapes,
    own_scrapes,
    query_value,
    scraped_within,
)

RATE_LOOKBACK_SCRAPES = 4


@dataclass(frozen=True)
class CgroupSpec:
    key: str
    header: str
    metric: str
    kind: str
    denom: str
    decimals: int
    group: str
    roles: frozenset[str] = frozenset()
    family: str = "cgroup"
    provides: str = ""

    @property
    def column(self) -> str:
        return self.provides or self.header

    @property
    def label(self) -> str:
        return self.header.rstrip("%")

    @property
    def share_tag(self) -> str:
        return self.label.lower()

    def selector(self, raw_jobid: str) -> str:
        site = config.get_config().site
        return "%s{%s='%s',%s}" % (self.metric, site.jobid_label, raw_jobid,
                                   site.cgroup_selector)

    def query(self, raw_jobid: str, step: int, sampling_period: int,
              fresh: bool = False) -> str:
        """The range query of this metric for one job at ``step``.

        With ``fresh`` a step keeps a reading only where the metric's newest raw sample was
        scraped within the step before it, as a verdict's GPU series are (see
        ``dcgm.scraped``). A rate otherwise goes on answering for most of its window after the
        counter's last scrape, and a gauge repeats its last scrape for five minutes, so a
        stopped exporter would still read as fresh.
        """
        selector = self.selector(raw_jobid)
        reading = selector
        if self.kind == "rate":
            window = max(step, RATE_LOOKBACK_SCRAPES * sampling_period)
            reading = "rate(%s[%ds])" % (selector, window)
        if not fresh:
            return reading
        return "%s and %s" % (reading, scraped_within(selector, step))


CGROUP_METRICS: list[CgroupSpec] = [
    CgroupSpec("cpu", "CPU%", "cgroup_cpu_total_seconds",
               "rate", "cpus", 0, "default",
               roles=frozenset({"worst"})),
    CgroupSpec("mem", "MEM%", "cgroup_memory_rss_bytes",
               "gauge", "total_memory", 0, "default",
               roles=frozenset({"memory"})),
    CgroupSpec("cpu_user", "CPU_USER%", "cgroup_cpu_user_seconds",
               "rate", "cpus", 1, "all"),
    CgroupSpec("cpu_sys", "CPU_SYS%", "cgroup_cpu_system_seconds",
               "rate", "cpus", 1, "all"),
    CgroupSpec("cache", "CACHE%", "cgroup_memory_cache_bytes",
               "gauge", "total_memory", 1, "all", roles=frozenset({"memory"})),
    CgroupSpec("mem_used", "MEM_USED%", "cgroup_memory_used_bytes",
               "gauge", "total_memory", 1, "all", roles=frozenset({"memory"})),
]

SLURM_SPECS: list[CgroupSpec] = [
    CgroupSpec("cpu_slurm", "CPU%", "", "gauge", "cpus", 0, "default",
               family="slurm", provides="CPU%", roles=frozenset({"worst"})),
    CgroupSpec("mem_slurm", "MEM%", "", "gauge", "total_memory", 0, "default",
               family="slurm", provides="MEM%", roles=frozenset({"memory"})),
]

@dataclass(frozen=True)
class HostCatalog:
    metrics: tuple[CgroupSpec, ...]
    preference: tuple[str, ...]
    candidates: tuple[CgroupSpec, ...]
    resolved: source.Resolution
    spec_by_key: Mapping[str, CgroupSpec]
    default_specs: tuple[CgroupSpec, ...]
    headers: tuple[str, ...]
    names: tuple[str, ...]
    order: Mapping[str, int]


def _build(metrics: Sequence[CgroupSpec],
           preference: Sequence[str]) -> HostCatalog:
    metrics = tuple(metrics)
    preference = tuple(preference)
    candidates = metrics + tuple(SLURM_SPECS)
    return HostCatalog(
        metrics=metrics,
        preference=preference,
        candidates=candidates,
        resolved=source.resolve(candidates, preference, source.JOBSTATS_HOST_COLUMNS),
        spec_by_key={spec.key: spec for spec in metrics},
        default_specs=tuple(s for s in metrics if s.group == "default"),
        headers=tuple(spec.header for spec in metrics),
        names=tuple(spec.key for spec in metrics),
        order={spec.key: i for i, spec in enumerate(metrics)},
    )


_ACTIVE: HostCatalog = _build(CGROUP_METRICS, source.DEFAULT_HOST_PREFERENCE)


def catalog() -> HostCatalog:
    return _ACTIVE


def set_preference(preference: tuple[str, ...]) -> None:
    global _ACTIVE
    _ACTIVE = _build(_ACTIVE.metrics, preference)


def default_view(view: str, family: str | None = None) -> list[CgroupSpec]:
    active = catalog()
    return list(active.metrics if view == "extended" else active.default_specs)


def register(extra: list[CgroupSpec]) -> None:
    global _ACTIVE
    _ACTIVE = _build(source.merged_metrics(CGROUP_METRICS, extra, _inherit),
                     _ACTIVE.preference)


def _inherit(builtin: CgroupSpec, override: CgroupSpec | None) -> CgroupSpec:
    if override is None:
        return builtin
    return replace(override, group=builtin.group, roles=builtin.roles)


def spec_named(name: str) -> CgroupSpec | None:
    active = catalog()
    text = str(name).strip().lower()
    found = active.spec_by_key.get(text)
    if found is not None:
        return found
    header = text.upper() if text.endswith("%") else text.upper() + "%"
    return next((s for s in active.metrics if s.header == header), None)


def chosen_specs(specs: list[CgroupSpec] | None) -> list[CgroupSpec]:
    return list(specs if specs is not None else catalog().default_specs)


def specs_named(names) -> list[CgroupSpec]:
    order = catalog().order
    found = {}
    for name in names:
        spec = spec_named(name)
        if spec is not None:
            found[spec.key] = spec
    return [found[key] for key in sorted(found, key=order.__getitem__)]


def _host_of(series: dict) -> str:
    return config.host_of(series["metric"])


def _divides(divisor) -> bool:
    """Whether ``divisor``, a host's CPU count or memory allocation, is a finite number above
    zero, the only kind a reading can be a percentage of."""
    try:
        return math.isfinite(divisor) and divisor > 0
    except TypeError:
        return False


def host_series(raw_jobid: str, divisors: dict[str, dict[str, float]],
                start: int, end: int, step: int, sampling_period: int,
                client: PrometheusClient, timeout: float | None,
                specs: list[CgroupSpec] | None = None, fresh: bool = False,
                breaks: dict[str, dict[int, set[str]]] | None = None,
                failed: dict[str, str] | None = None
                ) -> dict[str, dict[int, dict[str, float]]]:
    """Each host's percentages by stamp.

    ``fresh`` is the verdict's fetch. There a step keeps a sample only where the metric was
    scraped within the step (see :meth:`CgroupSpec.query`), and only where that raw scrape is
    its own (see :func:`own_scrapes`). A sample whose raw scrape does not continue from the
    one a step before is kept, and its stamp is added to ``breaks`` by host under the
    metric's header. The scrapes are read within each series and across every series of the
    host (see :func:`discontinued`), so a series that takes over the host under other labels,
    as when its exporter is replaced, continues the run only when its first scrape continues
    from the last one of the series before it. A sample that is not a number is unknown (NaN)
    rather than dropped, and so is a sample that two series for one host give different
    readings of, since neither can be told to be the job's own. An unknown sample can only be
    replaced by unknown, so no answer order turns it into an idle reading. Without ``fresh``
    the later series wins, as the views that read it only show figures.

    A host with no divisor for a metric is left out of it. A divisor that is not a finite
    number above zero, from a stored summary or from Prometheus, leaves the host's samples
    unknown: NaN with ``fresh`` and left out without it, never 0%.

    A metric whose range query or scrape-time query fails has no samples, and why is added to
    ``failed``, when given, under its header: it is unknown, not absent.
    """
    series: dict[str, dict[int, dict[str, float]]] = {}
    for spec in chosen_specs(specs):
        asked = "range"
        try:
            found = client.query_range(spec.query(raw_jobid, step, sampling_period, fresh),
                                       start, end, step, timeout)
            if fresh:
                asked = "scrape-time"
                found = own_scrapes(client, found, spec.selector(raw_jobid), start, end, step,
                                    timeout)
        except Exception as exc:
            if failed is not None:
                failed[spec.header] = "the %s %s query failed: %s" % (spec.header, asked,
                                                                     failure(exc))
            continue
        sampled: dict[str, set[int]] = {}
        times: dict[str, dict[int, tuple[float, float]]] = {}
        for result in found:
            host = _host_of(result)
            divisor = (divisors.get(host) or {}).get(spec.denom)
            divides = _divides(divisor)
            if divisor is None or not (divides or fresh):
                continue
            if breaks is not None:
                for stamp in result.get("breaks") or ():
                    breaks.setdefault(host, {}).setdefault(stamp, set()).add(spec.header)
                merge_scrapes(times.setdefault(host, {}), result.get("scrapes") or {})
            for stamp, value in result.get("values", []):
                moment = _epoch.instant(stamp)
                if moment is None:
                    continue
                number = _whole.sample(value)
                if number is None and not fresh:
                    continue
                pct = 100 * number / divisor if divides and number is not None else math.nan
                cells = series.setdefault(host, {}).setdefault(moment, {})
                held = cells.get(spec.header)
                conflict = fresh and held is not None and held != pct
                cells[spec.header] = math.nan if conflict else pct
                sampled.setdefault(host, set()).add(moment)
        if fresh and breaks is not None:
            for host, stamps in sampled.items():
                for stamp in discontinued(times.get(host, {}), stamps, step):
                    breaks.setdefault(host, {}).setdefault(stamp, set()).add(spec.header)
    return series


HOST_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("cpus", "cgroup_cpus", "max"),
    ("total_time", "cgroup_cpu_total_seconds", "max"),
    ("used_memory", "cgroup_memory_rss_bytes", "max"),
    ("total_memory", "cgroup_memory_total_bytes", "max"),
)


def _selector(raw_jobid: str) -> str:
    site = config.get_config().site
    return "{%s='%s',%s}" % (site.jobid_label, raw_jobid, site.cgroup_selector)


def host_query(metric: str, reducer: str, raw_jobid: str, duration: int) -> str:
    return "%s_over_time(%s%s[%ds])" % (reducer, metric, _selector(raw_jobid), duration)


def host_query_many(metric: str, reducer: str, raw_jobids, duration: int) -> str:
    site = config.get_config().site
    return "%s_over_time(%s{%s=~\"^(%s)$\",%s}[%ds])" % (
        reducer, metric, site.jobid_label, "|".join(str(j) for j in raw_jobids),
        site.cgroup_selector, duration)


def host_stats(raw_jobid: str, duration: int, at, client: PrometheusClient,
               timeout: float | None = None,
               failed: dict[str, str] | None = None) -> dict[str, dict]:
    """Each host's figures by field, asked as one fetch (see :class:`Fetch`). A query that
    fails adds why to ``failed``, when given, under its field."""
    fetch = Fetch(client)
    nodes: dict[str, dict] = {}
    for field, metric, reducer in HOST_FIELDS:
        lost: list[str] = []
        for labels, value in query_value(
                fetch, host_query(metric, reducer, raw_jobid, duration), at, timeout, lost):
            if value is not None:
                nodes.setdefault(config.host_of(labels), {})[field] = store_as(field, value)
        if lost and failed is not None:
            failed[field] = "the %s query failed: %s" % (metric, lost[0])
    return nodes


def host_stats_many(jobs: dict[int, int], at, client: PrometheusClient,
                    timeout: float | None = None,
                    failed: dict[str, str] | None = None) -> dict[int, dict[str, dict]]:
    """Each job's figures by host and field, asked as one fetch (see :class:`Fetch`). A query
    that fails adds why to ``failed``, when given, under its field."""
    if not jobs:
        return {}
    fetch = Fetch(client)
    window = max(jobs.values())
    label = config.jobid_label()
    out: dict[int, dict[str, dict]] = {}
    for field, metric, reducer in HOST_FIELDS:
        lost: list[str] = []
        for labels, value in query_value(
                fetch, host_query_many(metric, reducer, jobs, window), at, timeout, lost):
            if value is None:
                continue
            raw_jobid = job_id(labels.get(label))
            if raw_jobid is None or raw_jobid not in jobs:
                continue
            out.setdefault(raw_jobid, {}).setdefault(
                config.host_of(labels), {})[field] = store_as(field, value)
        if lost and failed is not None:
            failed[field] = "the %s query failed: %s" % (metric, lost[0])
    return out


SUMMARY_FIELDS = {"CPU%": ("cpus", "total_time"), "MEM%": ("used_memory", "total_memory")}


def summary_failures(lost: Mapping[str, str],
                     columns: Mapping[str, tuple[str, ...]] = SUMMARY_FIELDS) -> dict[str, str]:
    """By summary column of ``columns``, why a field it is worked out from could not be asked,
    from ``lost``, which gives that by field."""
    out = {}
    for header, fields in columns.items():
        why = next((lost[field] for field in fields if field in lost), "")
        if why:
            out[header] = "%s, so %s is unknown" % (why, header)
    return out
