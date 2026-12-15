import math
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .. import _epoch, _whole
from .config import short_host
from .cpu import CgroupSpec, chosen_specs, host_series, host_stats, host_stats_many
from .dcgm import (
    DiscoveryFailed,
    MetricSpec,
    applicable_derived,
    columns_for,
    derived_failures,
    discover_gpus,
    gpu_minor_key,
    ownership_clip,
    ownership_series,
    scaled,
    scraped,
    values_by_key,
)
from .errors import ScopeError
from .models import TS_BREAKS, TS_ID_COLUMNS, TS_UUID
from .prometheus import (
    Fetch,
    PrometheusClient,
    discontinued,
    failure,
    merge_scrapes,
    own_scrape_times,
    own_scrapes,
    warn_unknown,
)
from .running import Gpu, RunningJob, job_sort_key, range_window
from .slurm import JobRecord

GpuIdentity = dict[str, tuple[str, str, str]]

Breaks = dict[str, dict[int, set[str]]]

Owned = dict[str, dict[int, tuple[float, float]]]


@dataclass
class JobSeries:
    """A job's samples by card and by host, each by stamp.

    ``gpu_breaks`` and ``host_breaks`` give, by card and by host, the stamps of a fresh fetch
    whose samples do not continue from the samples a step before, with the headers they break
    (see :func:`own_scrapes` and :func:`discontinued`). ``failed`` gives, by header, why a
    query that a metric's samples rest on failed: that metric is unknown, not absent.
    """

    jobid: str
    user: str
    gpus: GpuIdentity = field(default_factory=dict)
    gpu: dict[str, dict[int, dict]] = field(default_factory=dict)
    host: dict[str, dict[int, dict]] = field(default_factory=dict)
    hosts: tuple[str, ...] = ()
    instanced: frozenset[str] = frozenset()
    gpu_breaks: Breaks = field(default_factory=dict)
    host_breaks: Breaks = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)


class UnitFilter:
    def __init__(self, nodename: str | None = None, gpu_ids=None):
        self.nodename = nodename
        self.gpu_ids = tuple(gpu_ids) if gpu_ids else ()
        self.seen: set = set()
        self.seen_gpus: set = set()
        self.hit_gpus: set = set()
        self.matched = False

    def __bool__(self) -> bool:
        return bool(self.nodename or self.gpu_ids)

    def keep(self, uuid_to):
        if self.nodename:
            self.seen.update(node for node, _minor, _model in uuid_to.values())
            uuid_to = {u: nm for u, nm in uuid_to.items() if nm[0] == self.nodename}
            if not uuid_to:
                return uuid_to
            self.matched = True
        if self.gpu_ids:
            self.seen_gpus.update(str(minor) for _n, minor, _m in uuid_to.values())
            uuid_to = {u: nm for u, nm in uuid_to.items() if str(nm[1]) in self.gpu_ids}
            self.hit_gpus.update(str(minor) for _n, minor, _m in uuid_to.values())
        return uuid_to

    def check(self) -> None:
        if self.nodename and not self.matched:
            raise ScopeError(
                "no rows for node %r in this selection; it ran on: %s"
                % (self.nodename, ", ".join(sorted(self.seen)) or "(none)"))
        missing = [g for g in self.gpu_ids if g not in self.hit_gpus]
        if missing:
            raise ScopeError(
                "no rows for GPU %s in this selection; it used: %s"
                % (", ".join(repr(g) for g in missing),
                   ", ".join(sorted(self.seen_gpus)) or "(none)"))


def cgroup_hosts(nodes: dict, nodename: str | None):
    hosts = [host for host, node in nodes.items() if node.get("cpus")]
    if nodename is None:
        return nodes, hosts
    if nodename not in hosts:
        return nodes, []
    return {nodename: nodes[nodename]}, [nodename]


def _distinct(specs: list[MetricSpec]) -> list[MetricSpec]:
    seen, out = set(), []
    for spec in specs:
        if spec.metric not in seen:
            seen.add(spec.metric)
            out.append(spec)
    return out


def _owned_scrapes(client: PrometheusClient, uuid_label: str, raw_jobid, uuids: list[str],
                   start: int, end: int, span: int, timeout: float | None) -> Owned:
    """Each card's raw scrapes, by stamp, of the series that give it to the job, as the
    earliest and the newest of them.

    They are the scrapes of each series :func:`ownership_series` names, as the clip reads it,
    that name the job at a stamp and are its own (see :func:`own_scrape_times`). Each series
    costs two range queries.
    """
    owned: Owned = {}
    for label, selector, test in ownership_series(uuid_label, raw_jobid, uuids):
        found = client.query_range(scraped(selector, span) + test, start, end, span, timeout)
        for one, own in zip(found, own_scrape_times(client, found, selector, start, end, span,
                                                     timeout)):
            card = (one.get("metric") or {}).get(label)
            if card is None:
                continue
            merge_scrapes(owned.setdefault(card, {}), own)
    return owned


def _fail(failed: dict[str, str], specs: list[MetricSpec], metric: str, query: str,
          why: str) -> None:
    """Name the failed ``query`` and ``why`` under the header of every spec that reads ``metric``."""
    for spec in specs:
        if spec.metric == metric:
            failed[spec.header] = "the %s %s query failed: %s" % (spec.header, query, why)


def _gpu_samples(client: PrometheusClient, specs: list[MetricSpec], uuids,
                 start: int, end: int, span: int, timeout: float | None, raw_jobid=None,
                 fresh: bool = False, breaks: Breaks | None = None
                 ) -> tuple[dict[str, dict[int, dict]], frozenset[str], dict[str, str]]:
    """Each card's samples by stamp, the cards whose series name a MIG instance by GPU_I_ID,
    and why, by header, a query that a metric's samples rest on failed.

    There is one range query per metric at a step of ``span``. With ``fresh`` a stamp keeps a
    sample only where the metric, and the job join that owns the card, were scraped within the
    step before it, and only where the metric's raw scrape is its own (see
    :func:`own_scrapes`), which a second query per metric asks for. A sample whose raw scrape
    does not continue from the one a step before is kept, and its stamp is added to
    ``breaks`` by card under the metric's header, so that the run through it is broken. The
    scrapes are read within each series and across every series that reports the card (see
    :func:`discontinued`), so a series that takes over the card under other labels, as when
    its exporter is replaced, continues the run only when its first scrape continues from the
    last one of the series before it. So is a sample whose ownership does not continue from
    the sample a step before, from the raw scrapes of the series that give its card to the
    job, which two more queries per such series and job ask for.
    A range query otherwise repeats a series' last sample for up to five minutes after it
    stops, so a scrape that never arrived would read as one that did. With ``fresh`` a
    reading that is not a number is unknown (NaN) rather than skipped, and two series that
    give one card different readings of a metric at one stamp also leave that sample
    unknown, since neither can be told to be the card's own: an unreadable reading beside a
    valid one leaves that sample unknown whichever series answers first. Without ``fresh`` the
    later series wins, since an unbounded query overlaps a replaced series with its successor
    for minutes, but a number always wins over a reading that is not a number, which is
    unknown (NaN) only where no series gave the card a number at that stamp: a metric
    answered with no valid reading is then told apart from one no series answered for.

    A metric whose range query, or with ``fresh`` whose scrape-time query, fails keeps no
    sample. One whose job join queries fail keeps its samples, each a break. Either is named
    among the failures, unlike a metric that was answered with no series. The job join's
    queries are asked once per label whether or not they fail.
    """
    regex = "^(" + "|".join(uuids) + ")$"
    within = span if fresh else None
    series: dict[str, dict] = {uuid: {} for uuid in uuids}
    instanced = set()
    owners: dict[str, Owned] = {}
    unowned: dict[str, str] = {}
    failed: dict[str, str] = {}
    for spec in _distinct(specs):
        metric_selector = '%s{%s=~"%s"}' % (spec.metric, spec.uuid_label, regex)
        selector = scraped(metric_selector, within)
        clip = ownership_clip(spec.uuid_label, raw_jobid, list(uuids), within)
        if clip:
            selector = "%s and %s" % (selector, clip)
        asked = "range"
        try:
            found = client.query_range(selector, start, end, span, timeout)
            if fresh:
                asked = "scrape-time"
                found = own_scrapes(client, found, metric_selector, start, end, span, timeout)
        except Exception as exc:
            _fail(failed, specs, spec.metric, asked, failure(exc))
            continue
        sampled: dict[str, set[int]] = {}
        times: dict[str, dict[int, tuple[float, float]]] = {}
        for result in found:
            metric = result["metric"]
            uuid = metric.get(spec.uuid_label) or metric.get("uuid") or metric.get("UUID")
            if uuid not in series:
                continue
            if metric.get("GPU_I_ID"):
                instanced.add(uuid)
            if breaks is not None:
                for stamp in result.get("breaks") or ():
                    breaks.setdefault(uuid, {}).setdefault(stamp, set()).add(spec.header)
                merge_scrapes(times.setdefault(uuid, {}), result.get("scrapes") or {})
            for stamp, value in result["values"]:
                reading = _reading(value, spec)
                moment = _epoch.instant(stamp)
                if moment is None:
                    continue
                cells = series[uuid].setdefault(moment, {})
                held = cells.get(spec.header)
                if fresh and held is not None and held != reading:
                    reading = math.nan
                elif not fresh and held is not None and math.isnan(reading):
                    reading = held
                cells[spec.header] = reading
                sampled.setdefault(uuid, set()).add(moment)
        if fresh and breaks is not None:
            for uuid, stamps in sampled.items():
                for stamp in discontinued(times.get(uuid, {}), stamps, span):
                    breaks.setdefault(uuid, {}).setdefault(stamp, set()).add(spec.header)
        if fresh and clip and breaks is not None and sampled:
            label = spec.uuid_label
            if label not in owners and label not in unowned:
                try:
                    owners[label] = _owned_scrapes(client, label, raw_jobid, list(uuids),
                                                   start, end, span, timeout)
                except Exception as exc:
                    unowned[label] = failure(exc)
            if label in unowned:
                _fail(failed, specs, spec.metric, "job join", unowned[label])
            for uuid, stamps in sampled.items():
                for stamp in discontinued(owners.get(label, {}).get(uuid, {}), stamps, span):
                    breaks.setdefault(uuid, {}).setdefault(stamp, set()).add(spec.header)
    return series, frozenset(instanced), failed


def _reading(value, spec: MetricSpec) -> float:
    """``value`` as a number; NaN when it is unknown (see :func:`sgpu._whole.sample`)."""
    number = scaled(spec, _whole.sample(value))
    return math.nan if number is None else number


def _apply_derived(specs: list[MetricSpec], series: dict[str, dict[int, dict]]) -> None:
    derived = applicable_derived(specs)
    if not derived:
        return
    for by_stamp in series.values():
        for cells in by_stamp.values():
            keyed = values_by_key(specs, cells)
            for column in derived:
                cells[column.header] = column.fn(keyed)


def _divisors(record: JobRecord, client: PrometheusClient, timeout: float | None,
              failed: dict[str, str], cgroup: list[CgroupSpec]) -> dict:
    """Each host's divisors, from the stored summary or else from Prometheus.

    A divisor query that fails adds why to ``failed`` under the header of each metric of
    ``cgroup`` it leaves unknown: every one when the core count is unknown, since a host
    without one is left out.
    """
    nodes = (record.stats or {}).get("nodes") if record else None
    if not nodes and record and record.jobid_raw and record.duration:
        lost: dict[str, str] = {}
        nodes = host_stats(record.jobid_raw, record.duration, record.end, client, timeout,
                           lost)
        for spec in cgroup:
            why = lost.get(spec.denom) or lost.get("cpus")
            if why:
                failed[spec.header] = "%s, so %s is unknown" % (why, spec.header)
    return nodes or {}


def _cards(record: JobRecord, client: PrometheusClient, timeout: float | None,
           fresh: bool) -> list[dict]:
    """The job's cards. ``fresh`` refuses, by ScopeError, a job whose cards are unknown because
    discovery failed, which would otherwise read as a job without cards."""
    if not fresh:
        return discover_gpus(record, client, timeout)
    try:
        return discover_gpus(record, client, timeout, strict=True)
    except DiscoveryFailed as exc:
        raise ScopeError("job %s: GPU discovery failed: %s, so its cards are unknown"
                         % (record.jobid, failure(exc.__cause__ or exc))) from exc


def _attribution_clash(gpus: list[dict]) -> str:
    """Why discovery's cards cannot be attributed to the job, or "" when they can.

    They cannot when discovery places one UUID on two cards, by node and minor number: keeping
    either place would measure a card the job may not hold. A place is compared by its short
    host name, so one node spelled two ways is still one card.
    """
    places: dict[str, set[tuple[str, str]]] = {}
    for gpu in gpus:
        places.setdefault(gpu["uuid"], set()).add((short_host(gpu["node"]), str(gpu["minor"])))
    clashes = sorted((uuid, seen) for uuid, seen in places.items() if len(seen) > 1)
    if not clashes:
        return ""
    uuid, seen = clashes[0]
    return ("discovery places card %s at %s, so the job's cards cannot be attributed"
            % (uuid, " and ".join("%s:%s" % one for one in sorted(seen))))


def finished_gpu(jobids: list[str], records: dict[str, JobRecord],
                 specs: list[MetricSpec], client: PrometheusClient,
                 timeout: float | None, nodename: str | None = None,
                 gpu_ids=None, window: int | None = None, step: int | None = None,
                 with_host: bool = False,
                 host_specs: list[CgroupSpec] | None = None,
                 match: UnitFilter | None = None,
                 fresh: bool = False, host_only: bool = False) -> Iterator[JobSeries]:
    """Each job's GPU series, and its host series too with ``with_host``.

    With ``host_only`` a job without cards is given with its host series and no card, unless
    it has no host sample and no failed host query.

    ``fresh`` is the verdict's fetch: it keeps only fresh scrapes (see :func:`_gpu_samples`),
    leaves conflicting host samples unknown (see :func:`host_series`), and it refuses, by
    ScopeError, a job whose cards discovery cannot attribute or could not find because a
    query failed.

    Each job's series name, under ``failed``, every metric that a failed query left unknown.
    Without ``fresh`` each such failure is also a warning, so a view never shows it as absent.
    Each job is one fetch (see :class:`Fetch`).
    """
    match = match if match is not None else UnitFilter(nodename, gpu_ids)
    sampling_period = client.sampling_period
    cgroup = chosen_specs(host_specs)

    for jid in jobids:
        record = records.get(jid)
        fetch = Fetch(client)
        gpus = _cards(record, fetch, timeout, fresh) if record else []
        if not gpus:
            alone = (_host_job(jid, record, fetch, timeout, cgroup, window, step, fresh)
                     if host_only and record else None)
            if alone is None:
                print("warn: job %s has no GPU samples" % jid, file=sys.stderr)
            else:
                yield alone
            continue
        clash = _attribution_clash(gpus) if fresh else ""
        if clash:
            raise ScopeError("job %s: %s" % (jid, clash))
        uuid_to: GpuIdentity = {g["uuid"]: (g["node"], g["minor"], g.get("model", ""))
                                for g in gpus}
        if match:
            uuid_to = match.keep(uuid_to)
            if not uuid_to:
                continue
        start, span = range_window(record.start, record.end, window,
                                   sampling_period, step)
        gpu_breaks: Breaks = {}
        series, instanced, failed = _gpu_samples(fetch, specs, uuid_to, start, record.end,
                                                 span, timeout, raw_jobid=record.jobid_raw,
                                                 fresh=fresh, breaks=gpu_breaks)
        _apply_derived(specs, series)
        derived_failures(specs, failed)

        host: dict[str, dict[int, dict]] = {}
        host_breaks: Breaks = {}
        if with_host:
            divisors, hosts = cgroup_hosts(_divisors(record, fetch, timeout, failed, cgroup),
                                           None)
            if hosts:
                host = host_series(record.jobid_raw, divisors, start, record.end, span,
                                   sampling_period, fetch, timeout, cgroup, fresh=fresh,
                                   breaks=host_breaks, failed=failed)
        if not fresh:
            warn_unknown(jid, failed)
        yield JobSeries(jobid=jid, user=record.user, gpus=uuid_to, gpu=series, host=host,
                        instanced=instanced, gpu_breaks=gpu_breaks, host_breaks=host_breaks,
                        failed=failed)


def _host_job(jid: str, record: JobRecord, client: PrometheusClient, timeout: float | None,
              cgroup: list[CgroupSpec], window: int | None, step: int | None,
              fresh: bool) -> JobSeries | None:
    """The host series of a job without cards, or None with no sample and no failed query."""
    start, span = range_window(record.start, record.end, window, client.sampling_period, step)
    failed: dict[str, str] = {}
    host: dict[str, dict[int, dict]] = {}
    host_breaks: Breaks = {}
    divisors, hosts = cgroup_hosts(_divisors(record, client, timeout, failed, cgroup), None)
    if hosts:
        host = host_series(record.jobid_raw, divisors, start, record.end, span,
                           client.sampling_period, client, timeout, cgroup, fresh=fresh,
                           breaks=host_breaks, failed=failed)
    if not any(host.values()) and not failed:
        return None
    if not fresh:
        warn_unknown(jid, failed)
    return JobSeries(jobid=jid, user=record.user, host=host, host_breaks=host_breaks,
                     failed=failed)


def finished_host(jobids: list[str], records: dict[str, JobRecord],
                  client: PrometheusClient, timeout: float | None,
                  nodename: str | None = None, window: int | None = None,
                  step: int | None = None,
                  host_specs: list[CgroupSpec] | None = None,
                  match: UnitFilter | None = None) -> Iterator[JobSeries]:
    match = match if match is not None else UnitFilter(nodename)
    sampling_period = client.sampling_period
    cgroup = chosen_specs(host_specs)

    for jid in jobids:
        record = records.get(jid)
        fetch = Fetch(client)
        failed: dict[str, str] = {}
        nodes = _divisors(record, fetch, timeout, failed, cgroup) if record else {}
        warn_unknown(jid, failed)
        if not nodes:
            if not failed:
                print("warn: job %s has no CPU/memory records" % jid, file=sys.stderr)
            continue
        if match:
            match.seen.update(h for h, n in nodes.items() if n.get("cpus"))
        divisors, hosts = cgroup_hosts(nodes, match.nodename)
        if not hosts:
            continue
        if match:
            match.matched = True
        start, span = range_window(record.start, record.end, window,
                                   sampling_period, step)
        lost: dict[str, str] = {}
        host = host_series(record.jobid_raw, divisors, start, record.end, span,
                           sampling_period, fetch, timeout, cgroup, failed=lost)
        warn_unknown(jid, lost)
        yield JobSeries(jobid=jid, user=record.user, hosts=tuple(hosts), host=host,
                        failed={**failed, **lost})


def _running_windows(jobs: dict[int, RunningJob], divisors: dict,
                     window: int | None, sampling_period: int,
                     step: int | None, match: UnitFilter, warn: bool,
                     lost: dict[str, str], cgroup: list[CgroupSpec],
                     failed: dict[int, dict[str, str]]):
    """Each job's host series to fetch. A job without a core count is left out. When the
    core-count query failed, by ``lost`` by field, each metric of ``cgroup`` is added to
    ``failed`` by job and warned about as unknown."""
    tasks = []
    for raw_jobid, job in jobs.items():
        start, elapsed = job.get("start_epoch"), job.get("elapsed_seconds")
        if not start or not elapsed or elapsed <= 0:
            if warn:
                print("note: skipping CPU/MEM series for job %s: unknown runtime"
                      % job["jobid"], file=sys.stderr)
            continue
        by_host = divisors.get(raw_jobid, {})
        if not any(node.get("cpus") for node in by_host.values()):
            if lost.get("cpus"):
                unknown = {spec.header: "%s, so %s is unknown" % (lost["cpus"], spec.header)
                           for spec in cgroup}
                failed.setdefault(raw_jobid, {}).update(unknown)
                warn_unknown(job["jobid"], unknown)
            elif warn:
                print("warn: job %s has no CPU/memory records" % job["jobid"], file=sys.stderr)
            continue
        if match:
            match.seen.update(h for h, n in by_host.items() if n.get("cpus"))
        job_divisors, hosts = cgroup_hosts(by_host, match.nodename)
        if not hosts:
            continue
        if match:
            match.matched = True
        end = start + elapsed
        begin, span = range_window(start, end, window, sampling_period, step)
        tasks.append((raw_jobid, job_divisors, hosts, begin, end, span))
    return tasks


def running_host(jobs: dict[int, RunningJob], client: PrometheusClient,
                 timeout: float | None, workers: int,
                 nodename: str | None = None, window: int | None = None,
                 step: int | None = None,
                 host_specs: list[CgroupSpec] | None = None,
                 warn: bool = True,
                 match: UnitFilter | None = None,
                 failed: dict[int, dict[str, str]] | None = None) -> dict[int, JobSeries]:
    """Each running job's host series, a fetch per job (see :class:`Fetch`). A query that
    fails is warned about, and added to ``failed``, when given, by job and header."""
    failed = {} if failed is None else failed
    match = match if match is not None else UnitFilter(nodename)
    sampling_period = client.sampling_period
    cgroup = chosen_specs(host_specs)
    at = int(time.time())
    elapsed_by_job = {raw: job["elapsed_seconds"] for raw, job in jobs.items()
                      if (job.get("elapsed_seconds") or 0) > 0}
    lost: dict[str, str] = {}
    divisors = host_stats_many(elapsed_by_job, at, client, timeout, lost)

    tasks = _running_windows(jobs, divisors, window, sampling_period, step, match, warn, lost,
                             cgroup, failed)
    if not tasks:
        return {}

    def run(task):
        raw_jobid, job_divisors, _hosts, begin, end, span = task
        failed: dict[str, str] = {}
        return raw_jobid, host_series(str(raw_jobid), job_divisors, begin, end, span,
                                      sampling_period, Fetch(client), timeout, cgroup,
                                      failed=failed), failed

    series: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(tasks)))) as pool:
        for raw_jobid, found, lost_here in pool.map(run, tasks):
            series[raw_jobid] = found
            warn_unknown(jobs[raw_jobid]["jobid"], lost_here)
            if lost_here:
                failed.setdefault(raw_jobid, {}).update(lost_here)

    out: dict[int, JobSeries] = {}
    for raw_jobid, _d, hosts, _b, _e, _s in tasks:
        if raw_jobid not in series:
            continue
        job = jobs[raw_jobid]
        out[raw_jobid] = JobSeries(jobid=job["jobid"], user=job.get("user", "?"),
                                   hosts=tuple(hosts), host=series[raw_jobid])
    return out


def running_host_order(jobs: dict[int, RunningJob], collected: dict[int, JobSeries]):
    return sorted(collected, key=lambda j: job_sort_key(jobs[j]))


MIG_PREFIX = "MIG-"


def card_uuid(uuid: str, instanced) -> str:
    """A card's UUID as the UUID column gives it.

    dcgm-exporter reports a MIG card under the card's own UUID and tells its instances apart by
    a GPU_I_ID label. Such a card is written ``MIG-`` and its UUID, as NVIDIA's MIG device
    names begin, so that it is never taken for a whole card.
    """
    if uuid in instanced and not uuid.startswith(MIG_PREFIX):
        return MIG_PREFIX + uuid
    return uuid


@dataclass(frozen=True)
class SeriesTable:
    """Time series rows as typed cells, under the headers a CSV of them is written with.

    The first cells of a row, under ``ids``, name its sample: the job, user, stamp, local time,
    node, GPU, model and, when asked for, the card's UUID and the headers whose samples there
    do not continue from the samples a step before. Each later cell is a reading, a number,
    NaN where the reading was not a number, or None where none was measured, under its
    ``values`` header, which also gives the decimals a view rounds it to.
    """

    ids: list[str]
    values: list[tuple[str, int]]
    rows: Iterable[list]

    @property
    def metrics(self) -> list[str]:
        return [header for header, _decimals in self.values]

    @property
    def headers(self) -> list[str]:
        return self.ids + self.metrics

    def records(self) -> list[dict]:
        """Each row by header, its stamp and readings as numbers and its breaks as a set.

        The other identifiers are text, spelled as a CSV of the table spells them.
        """
        metrics = self.metrics
        out = []
        for row in self.rows:
            named = {header: cell if header in ("EPOCH", TS_BREAKS)
                     else ("" if cell is None else str(cell))
                     for header, cell in zip(self.ids, row)}
            out.append({**named, **dict(zip(metrics, row[len(self.ids):]))})
        return out


def _clock(stamp) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stamp))


def _reading_headers(columns, cgroup: list[CgroupSpec]) -> list[tuple[str, int]]:
    return ([(header, decimals) for _key, header, decimals in columns]
            + [(spec.header, spec.decimals) for spec in cgroup])


def combined_table(collected: Iterable[JobSeries], specs: list[MetricSpec],
                   host_specs: list[CgroupSpec] | None, uuids: bool,
                   breaks: bool = False, host_only: bool = False) -> SeriesTable:
    """Each card's readings and its node's host readings at each stamp, a job at a time.

    With ``host_only`` a job without cards has a row for each node and stamp of its host
    series, with None in each GPU cell.

    A card has a row at every stamp where it or its node has a sample, so neither timeline
    loses a sample the other lacks: a reading not measured there is None. The rows are built
    as ``collected`` is read, so a long selection streams. Within a job they run by node, GPU
    and stamp. With ``breaks`` each row names, under ``BREAKS``, the headers of the card and
    of its node whose samples there do not continue from the samples a step before.
    """
    columns = columns_for(specs)
    cgroup = chosen_specs(host_specs)
    return SeriesTable(TS_ID_COLUMNS + ([TS_UUID] if uuids else [])
                       + ([TS_BREAKS] if breaks else []),
                       _reading_headers(columns, cgroup),
                       _combined_rows(collected, columns, cgroup, uuids, breaks, host_only))


def _breaks_at(job: JobSeries, uuid: str, node: str, stamp: int) -> frozenset[str]:
    return frozenset(job.gpu_breaks.get(uuid, {}).get(stamp, ())).union(
        job.host_breaks.get(node, {}).get(stamp, ()))


def _combined_rows(collected: Iterable[JobSeries], columns, cgroup: list[CgroupSpec],
                   uuids: bool, breaks: bool, host_only: bool = False) -> Iterator[list]:
    for job in collected:
        if host_only and not job.gpus:
            for node in sorted(job.host):
                node_cpu = job.host[node]
                for stamp in sorted(node_cpu):
                    marks = ([frozenset(job.host_breaks.get(node, {}).get(stamp, ()))]
                             if breaks else [])
                    yield ([job.jobid, job.user, stamp, _clock(stamp), node, None, None]
                           + ([None] if uuids else []) + marks
                           + [None for _column in columns]
                           + [node_cpu[stamp].get(spec.header) for spec in cgroup])
            continue
        rows = []
        for uuid, (node, minor, model) in job.gpus.items():
            node_cpu = job.host.get(node, {})
            card = [card_uuid(uuid, job.instanced)] if uuids else []
            samples = job.gpu.get(uuid, {})
            for stamp in sorted(samples.keys() | node_cpu.keys()):
                cells = samples.get(stamp, {})
                host = node_cpu.get(stamp, {})
                marks = [_breaks_at(job, uuid, node, stamp)] if breaks else []
                rows.append((node, gpu_minor_key(minor), stamp,
                             [job.jobid, job.user, stamp, _clock(stamp), node, minor, model]
                             + card + marks
                             + [cells.get(header) for _key, header, _dec in columns]
                             + [host.get(spec.header) for spec in cgroup]))
        for _node, _minor, _stamp, row in sorted(rows, key=lambda x: (x[0], x[1], x[2])):
            yield row


def running_gpus(jobs: dict[int, RunningJob], gpus: dict[str, Gpu]):
    """Each running job in job order with each of its cards, or with None when it has none."""
    by_job: dict[int, list[Gpu]] = defaultdict(list)
    for gpu in gpus.values():
        by_job[gpu.jobid].append(gpu)
    for raw_jobid in sorted(jobs, key=lambda j: job_sort_key(jobs[j])):
        job = jobs[raw_jobid]
        found = sorted(by_job.get(raw_jobid, []), key=lambda g: (g.host, g.minor, g.uuid))
        if not found:
            yield job, None
            continue
        for gpu in found:
            yield job, gpu


def running_combined_table(jobs: dict[int, RunningJob], samples: dict[str, dict[int, dict]],
                           gpus: dict[str, Gpu], specs: list[MetricSpec],
                           collected: dict[int, JobSeries],
                           host_specs: list[CgroupSpec] | None,
                           host_only: bool = False) -> SeriesTable:
    """Each running card's readings and its node's host readings at each stamp, job by job.

    A derived column is worked out into each card's samples as its rows are built. With
    ``host_only`` a job without cards has a row for each node and stamp of its host series,
    with None in each GPU cell.
    """
    columns = columns_for(specs)
    cgroup = chosen_specs(host_specs)
    return SeriesTable(list(TS_ID_COLUMNS), _reading_headers(columns, cgroup),
                       _running_combined_rows(jobs, samples, gpus, columns,
                                              applicable_derived(specs), collected, cgroup,
                                              host_only))


def _running_combined_rows(jobs, samples, gpus, columns, derived, collected,
                           cgroup: list[CgroupSpec], host_only: bool = False) -> Iterator[list]:
    raw_of = {id(job): raw for raw, job in jobs.items()}
    for job, gpu in running_gpus(jobs, gpus):
        if gpu is None:
            found = collected.get(raw_of[id(job)]) if host_only else None
            if found is None:
                continue
            for node in sorted(found.host):
                node_cpu = found.host[node]
                for epoch in sorted(node_cpu):
                    yield ([job["jobid"], job.get("user", "?"), epoch, _clock(epoch), node,
                            None, None]
                           + [None for _column in columns]
                           + [node_cpu[epoch].get(spec.header) for spec in cgroup])
            continue
        found = collected.get(gpu.jobid)
        node_cpu = found.host.get(gpu.host, {}) if found else {}
        for epoch in sorted(samples.get(gpu.uuid, {})):
            values = samples[gpu.uuid][epoch]
            for column in derived:
                values[column.key] = column.fn(values)
            host = node_cpu.get(epoch, {})
            yield ([job["jobid"], job.get("user", "?"), epoch, _clock(epoch), gpu.host,
                    gpu.csv_id, gpu.model]
                   + [values.get(key) for key, _header, _dec in columns]
                   + [host.get(spec.header) for spec in cgroup])
