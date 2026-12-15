import contextlib
import itertools
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import NamedTuple

from . import config, cpu, dcgm, jobstats, limits, rows, timeseries
from .dcgm import JobGpuData, MetricSpec, compute_dcgm
from .errors import ScopeError, TooManyRunningJobs
from .job_ave_stats import (
    apply_slurm_host,
    figure_failures,
    fill_running,
    needs_fill,
    note_missing_host_series,
    note_offline_gap,
)
from .job_eff import JobRuntime
from .prometheus import PrometheusClient, client_from_config, warn_unknown
from .report import (
    RenderOptions,
    combined_timeseries,
    context_pairs,
    cpu_timeseries,
    dcgm_timeseries,
    known_pairs,
    narrowing_pairs,
    no_such_node,
    running_combined_timeseries,
    running_cpu_timeseries,
    running_timeseries,
    sampled_pair,
    source_pair,
)
from .running import (
    Gpu,
    RunningJob,
    RunningSelection,
    aggregate_by_job,
    collect_averaged,
    collect_instant,
    collect_timeseries,
    discover_gpus,
    fetch_jobs,
    format_duration,
    host_stats_for,
    job_sort_key,
    note_missing_gpu_join,
    per_gpu_by_node_minor,
    per_node_pooled,
    running_records,
)
from .slurm import (
    DEFAULT_END,
    DEFAULT_START,
    SLICE_SECONDS,
    JobRecord,
    Selection,
    as_timestamp,
    check_start,
    days_to_window,
    describe_window,
    end_of_day,
    epoch,
    expand_nodelist,
    fetch,
    fetch_chunks,
    fetch_window,
    floor_tally,
    note_other_jobs,
    reset_floor_tally,
    select_jobs,
    window_slices,
)

DcgmData = dict[str, JobGpuData]
Chunk = tuple[list[str], dict[str, JobRecord], DcgmData]

def jobstats_specs() -> list[MetricSpec]:
    active = dcgm.catalog()
    return [s for s in active.default_specs if s.key in active.jobstats_backed_keys]

RUNNING = "running"
FINISHED = "finished"
JOBIDS = "jobids"


@dataclass
class Request:
    mode: str = RUNNING
    jobids: list[str] = field(default_factory=list)
    start: int | None = None
    days: int | None = None
    lastn: int | None = None
    starttime: str | None = None
    endtime: str | None = None
    state: str = "all"
    user: str | None = None
    all_users: bool = False
    account: str | None = None
    partition: str | None = None
    min_elapsed: int = config.parse_duration(config.DEFAULT_MIN_ELAPSED)
    average: bool = False
    no_jobstats: bool = False
    no_dcgm: bool = False
    no_store: bool = False
    requery_empty: bool = False

    @property
    def running(self) -> bool:
        return self.mode == RUNNING


class Resolved(NamedTuple):
    context: list[tuple[str, str]]
    chunks: Iterator[Chunk]
    folded: bool = True
    total: int = 0


def resolve(request: Request, cfg: config.Config, timeout: float | None,
            workers: int, specs: list[MetricSpec] | None,
            nodename: str | None = None, gpu_ids=(),
            host_specs=None) -> Resolved | None:
    if request.running:
        return _resolve_running(request, cfg, timeout, workers, specs, nodename,
                                gpu_ids, host_specs)
    return _resolve_historical(request, cfg, timeout, workers, specs, nodename,
                               gpu_ids, host_specs)


def _running_selection(request: Request) -> RunningSelection:
    reset_floor_tally()
    return RunningSelection(jobids=list(request.jobids), partition=request.partition,
                         account=request.account, user=request.user,
                         min_elapsed=request.min_elapsed)


def _running_context(selection: RunningSelection, jobs: dict, gpus: dict,
                     specs=None, host_specs=None, average: bool = False,
                     nodename: str | None = None, gpu_ids=()) -> list[tuple[str, str]]:
    if selection.jobids:
        owners = sorted({job["user"] for job in jobs.values() if job.get("user")})
        user = ", ".join(owners) if owners else "(explicit job IDs)"
        pairs = [("User", user)]
        pairs += known_pairs([
            ("Account", tuple(sorted({job["account"] for job in jobs.values()
                                      if job.get("account")}))),
            ("Partition", tuple(sorted({job["partition"] for job in jobs.values()
                                        if job.get("partition")}))),
        ])
    else:
        pairs = [("User", selection.user or "(all users)"),
                 ("Account", selection.account or "(all accounts)"),
                 ("Partition", selection.partition or "(all partitions)")]
    pairs.append(("Select", selection.describe()))
    cards = "%d across %d job(s)" % (len(gpus), len(jobs))
    if gpu_ids:
        cards += ", ids %s only (per node)" % ", ".join(str(g) for g in gpu_ids)
    pairs.append(("GPUs", cards))
    pairs += narrowing_pairs(nodename, ())
    return (pairs + source_pair(specs, have_jobstats=False, host_specs=host_specs)
            + sampled_pair(specs, True, average, host_specs))


def _same_node(host: str, nodename: str) -> bool:
    return config.short_host(host) == config.short_host(nodename)


def _narrow_running(jobs: dict[int, RunningJob], gpus: dict[str, Gpu],
                    nodename: str | None, gpu_ids, timeout: float | None,
                    ) -> tuple[dict[int, RunningJob], dict[str, Gpu]]:
    """The running jobs and cards ``nodename`` and ``gpu_ids`` keep, before any is measured.

    A node keeps its cards and every job on it, by a card or by where Slurm placed the job.
    GPU ids, which are per node, keep those cards and the jobs that hold one. A filter that
    matches nothing in the selection is refused, naming what it could have matched.
    """
    kept = set(jobs)
    if nodename:
        placed = {raw: {config.short_host(n)
                        for n in expand_nodelist(str(job.get("node") or ""), timeout)}
                  for raw, job in jobs.items()}
        seen = {config.short_host(g.host) for g in gpus.values()}.union(*placed.values())
        gpus = {uuid: g for uuid, g in gpus.items() if _same_node(g.host, nodename)}
        kept = ({g.jobid for g in gpus.values()}
                | {raw for raw, nodes in placed.items()
                   if config.short_host(nodename) in nodes})
        if not kept:
            raise no_such_node(nodename, seen)
    if gpu_ids:
        gpus = _named_cards(gpus, gpu_ids)
        kept = {g.jobid for g in gpus.values()}
    return {raw: job for raw, job in jobs.items() if raw in kept}, gpus


def _named_cards(gpus: dict[str, Gpu], gpu_ids) -> dict[str, Gpu]:
    """The cards ``gpu_ids`` name, ids being per node; an id that no card has is refused."""
    used = {str(g.csv_id) for g in gpus.values()}
    missing = [g for g in gpu_ids if str(g) not in used]
    if missing:
        raise ScopeError("no rows for GPU %s in this selection; it used: %s"
                         % (", ".join(repr(g) for g in missing),
                            ", ".join(sorted(used)) or "(none)"))
    wanted = {str(g) for g in gpu_ids}
    return {uuid: g for uuid, g in gpus.items() if str(g.csv_id) in wanted}


def _report_no_running(selection) -> None:
    print("No running jobs match (%s)." % selection.describe_filters(), file=sys.stderr)
    hints = selection.widening_hints()
    if hints:
        print("Widen it: %s." % "; or ".join(hints), file=sys.stderr)


def _running_jobs(request: Request, cfg: config.Config, timeout: float | None,
                  ) -> tuple[RunningSelection, dict[int, RunningJob]] | None:
    """The running jobs ``request`` selects, with the selection; None when none match.

    Every running path selects here, so one larger than ``[defaults] max_running_jobs`` is
    refused before any telemetry is read.
    """
    selection = _running_selection(request)
    jobs = fetch_jobs(selection, timeout)
    if not jobs:
        _report_no_running(selection)
        return None
    limit = cfg.defaults.max_running_jobs
    if len(jobs) > limit:
        raise TooManyRunningJobs(len(jobs), limit)
    return selection, jobs


RUNNING_JOBS_PER_CHUNK = 8

_ESTIMATE_FROM_JOBS = 40


def _note_running_cost(jobs: int, cards: int, specs: int, rate: float) -> None:
    if jobs < _ESTIMATE_FROM_JOBS or not cards:
        return
    queries = cards * specs
    lines = ["note: %d running jobs, about %d queries" % (jobs, queries)]
    if rate > 0 and queries / rate >= 5:
        secs = queries / rate
        lines[0] += ", ~%s at %g/s" % (format_duration(int(secs)), rate)
    print(lines[0] + ".", file=sys.stderr)
    print("      Rows print as they arrive; Ctrl-C to stop early.", file=sys.stderr)
    print("      Narrow with -p, -u or --min-elapsed to cut the query count.",
          file=sys.stderr)


def _running_chunks(jobs: dict[int, RunningJob], gpus: dict[str, Gpu],
                    jobids: list[str], specs: list[MetricSpec], requested,
                    client: PrometheusClient, timeout: float | None, workers: int,
                    folded: bool, host_specs, rate: float,
                    nodename: str | None = None) -> Iterator[Chunk]:
    """The running jobs' records and GPU figures, a batch at a time.

    With ``nodename``, the host figures are that node's alone, and none is filled from the
    whole job's Slurm accounting. Otherwise each batch has its Slurm host figures before it
    is yielded, since a caller renders it at once.
    """
    batches = ([jobids] if not folded else
               [jobids[i:i + RUNNING_JOBS_PER_CHUNK]
                for i in range(0, len(jobids), RUNNING_JOBS_PER_CHUNK)])
    if folded:
        _note_running_cost(len(jobs), len({g.jobid for g in gpus.values()}),
                           len(specs), rate)
    by_display = {job["jobid"]: raw for raw, job in jobs.items()}
    lost: dict[str, str] = {}
    hosts = host_stats_for(jobs, client, timeout, lost)
    if nodename:
        hosts = {raw: {host: fields for host, fields in found.items()
                       if _same_node(host, nodename)}
                 for raw, found in hosts.items()}
    records: dict[str, JobRecord] = {}
    dcgm_data: DcgmData = {}
    host = cpu.catalog()
    from_slurm = "slurm" in host.preference and not nodename
    override = host.resolved.source_of("CPU%") == "slurm"

    for batch in batches:
        raws = {by_display[jid] for jid in batch if jid in by_display}
        here = {raw: jobs[raw] for raw in raws}
        cards = {uuid: gpu for uuid, gpu in gpus.items() if gpu.jobid in raws}
        gpu_failed: dict[int, dict[str, str]] = {}
        metrics = (collect_averaged(client, here, cards, specs, timeout, workers, gpu_failed)
                   if folded else collect_instant(client, gpus, specs, timeout, gpu_failed))
        if not folded:
            here, cards = jobs, gpus
        records.update(running_records(here, cards, metrics, specs, client, timeout,
                                       hosts=hosts))
        lost_by_job = {job["jobid"]: dict(lost) for job in here.values()}
        if from_slurm:
            apply_slurm_host(records, batch, timeout, override=override, failed=lost_by_job)
        failed = {raw: dict(gpu_failed.get(raw, {})) for raw in here}
        for raw, job in here.items():
            failed[raw].update(figure_failures(records[job["jobid"]], lost_by_job[job["jobid"]]))
            dcgm.derived_failures(specs, failed[raw])
            warn_unknown(job["jobid"], failed[raw])
        per_job = aggregate_by_job(metrics, specs)
        per_gpu = per_gpu_by_node_minor(metrics, cards, specs)
        per_node = per_node_pooled(metrics, cards, specs)
        dcgm_data.update({
            job["jobid"]: JobGpuData(per_job.get(raw, {}), per_gpu.get(raw, {}),
                                     per_node.get(raw, {}), failed[raw])
            for raw, job in here.items()})
        yield batch, records, dcgm_data

    if not lost:
        _note_host_gap(records, jobids, host_specs)


def _resolve_running(request: Request, cfg: config.Config, timeout: float | None,
                     workers: int, specs: list[MetricSpec] | None,
                     nodename: str | None = None,
                     gpu_ids=(), host_specs=None) -> Resolved | None:
    found = _running_jobs(request, cfg, timeout)
    if found is None:
        return None
    selection, jobs = found

    client = client_from_config(cfg, timeout)
    gpus = discover_gpus(client, jobs, timeout)
    if nodename or gpu_ids:
        jobs, gpus = _narrow_running(jobs, gpus, nodename, gpu_ids, timeout)
    if not gpus:
        print("No GPU data in Prometheus for these jobs (CPU-only, or not yet scraped).",
              file=sys.stderr)

    requested = specs
    specs = specs or jobstats_specs()
    if requested:
        note_missing_gpu_join(jobs, gpus)
    jobids = sorted((job["jobid"] for job in jobs.values()),
                    key=lambda jid: job_sort_key({"jobid": jid}))
    folded = request.average
    return Resolved(_running_context(selection, jobs, gpus, requested, host_specs,
                                     average=folded, nodename=nodename, gpu_ids=gpu_ids),
                    _running_chunks(jobs, gpus, jobids, specs, requested, client, timeout,
                                    workers, folded, host_specs,
                                    cfg.max_queries_per_second, nodename=nodename),
                    folded=folded, total=len(jobids))


def sacct_selection(request: Request) -> Selection:
    start, end = request.starttime, request.endtime
    if request.days is not None:
        start, end = days_to_window(request.days)
    elif start and not end:
        end = end_of_day(start)
    if request.lastn is None or start or end:
        start = as_timestamp(start) or start or as_timestamp(DEFAULT_START)
        end = as_timestamp(end) or end or as_timestamp(DEFAULT_END)
    reset_floor_tally()
    floor = 0 if request.jobids else max(request.min_elapsed, 0)
    return Selection(user=request.user, jobids=list(request.jobids),
                     account=request.account, partition=request.partition,
                     state=request.state, lastn=request.lastn, days=request.days,
                     starttime=start, endtime=end,
                     all_users=request.all_users, min_elapsed=floor)


def _floor_excused(selection) -> str:
    floor = getattr(selection, "min_elapsed", 0)
    if floor <= 0:
        return ""
    _, dropped = floor_tally()
    if not dropped:
        return ""
    return ("\n  %d job(s) were excluded for running less than %s"
            "; --min-elapsed 0s includes them." % (dropped, format_duration(floor)))


def _fetch_selected(request: Request, selection: Selection, jobids: list[str],
                    timeout: float | None) -> dict[str, JobRecord]:
    if selection.jobids:
        starts: dict[str, list[int]] = {}
        records = fetch(jobids, timeout, bound=request.start, starts=starts)
        if request.start is not None:
            check_start(starts, request.start)
        note_other_jobs(starts)
        return records
    return fetch(jobids, timeout, bound=epoch(selection.window()[1]))


def _resolve_historical(request: Request, cfg: config.Config, timeout: float | None,
                        workers: int, specs: list[MetricSpec] | None,
                        nodename: str | None = None, gpu_ids=(),
                        host_specs=None) -> Resolved | None:
    narrowing = narrowing_pairs(nodename, gpu_ids)
    selection = sacct_selection(request)

    if not selection.jobids and not _walks_back(selection):
        return _resolve_streamed(request, selection, cfg, timeout, workers, specs,
                                 narrowing, nodename, gpu_ids, host_specs)

    jobids, desc = select_jobs(selection, timeout)
    if not jobids:
        print("No matching jobs for %s (%s).%s"
              % ("all users" if request.all_users else "user '%s'" % selection.user, desc,
                 _floor_excused(selection)),
              file=sys.stderr)
        return None

    limits.progress().update(total=len(jobids))
    if selection.jobids:
        records = _fetch_selected(request, selection, jobids, timeout)
        context = context_pairs(rows.build_context(selection, desc, records),
                                specs, host_specs,
                                average=request.average) + narrowing
        folded = not rows.any_unfinished(records) or request.average
        chunks: Iterator[tuple[list[str], dict[str, JobRecord]]] = iter([(jobids, records)])
    else:
        context = context_pairs(rows.build_context(selection, desc, {}),
                                specs, host_specs,
                                average=request.average) + narrowing
        folded = True
        chunks = fetch_chunks(jobids, timeout)

    return Resolved(context, _enrich(chunks, cfg, timeout, workers, specs,
                                     no_jobstats=request.no_jobstats,
                                     no_dcgm=request.no_dcgm,
                                     nodename=nodename, gpu_ids=gpu_ids,
                                     host_specs=host_specs, average=request.average,
                                     backend=store_backend(cfg, request)),
                    folded=folded, total=len(jobids))


def _walks_back(selection) -> bool:
    return (selection.lastn is not None
            and not selection.starttime and not selection.endtime)


NOTEWORTHY_QUERIES = 3000


def _projected_cost(ids: list[str], records: dict[str, JobRecord], slices: int,
                    specs: list[MetricSpec] | None, cfg: config.Config):
    if not specs or not ids or cfg.max_queries_per_second <= 0:
        return None
    with_gpus = sum(1 for jid in ids if jid in records and records[jid].gpus)
    if not with_gpus:
        return None
    jobs = len(ids) * slices
    gpu_jobs = with_gpus * slices
    per_job = len({dcgm.group_key(spec) for spec in specs})
    queries = gpu_jobs * per_job + min(gpu_jobs, _buckets(selection_span(slices)))
    return jobs, gpu_jobs, queries, queries / cfg.max_queries_per_second


def selection_span(slices: int) -> int:
    return slices * SLICE_SECONDS


def _buckets(span: int) -> int:
    return max(1, -(-span // dcgm.DISCOVERY_BUCKET_SECONDS))


def _note_cost(ids, records, selection, specs, cfg: config.Config) -> None:
    slices = len(window_slices(*selection.window()))
    projected = _projected_cost(ids, records, slices, specs, cfg)
    if projected is None:
        return
    jobs, gpu_jobs, queries, seconds = projected
    if queries < NOTEWORTHY_QUERIES:
        return
    about = "~%d" % jobs if slices > 1 else "%d" % jobs
    print("note: %s jobs, %s with GPUs: about %d Prometheus queries, ~%s at the"
          " configured %g queries/s.\n"
          "      --no-dcgm skips Prometheus entirely (jobstats columns only);"
          " [prometheus] max_queries_per_second\n"
          "      trades wall clock for load on the server. Or narrow the selection."
          % (about, "~%d" % gpu_jobs if slices > 1 else "%d" % gpu_jobs,
             queries, _duration(seconds), cfg.max_queries_per_second),
          file=sys.stderr)
    limit = limits.current()
    if limit.seconds > 0 and seconds > limit.seconds:
        print("      That is longer than --max-time %s, so the report will stop early: "
              "narrow -S/-E, or start with --no-dcgm."
              % format_duration(int(limit.seconds)), file=sys.stderr)


def _duration(seconds: float) -> str:
    if seconds < 90:
        return "%ds" % round(seconds)
    if seconds < 5400:
        return "%.1f min" % (seconds / 60)
    return "%.1f h" % (seconds / 3600)


def _resolve_streamed(request: Request, selection, cfg: config.Config,
                      timeout: float | None, workers: int,
                      specs: list[MetricSpec] | None, narrowing,
                      nodename: str | None, gpu_ids, host_specs) -> Resolved | None:
    desc = describe_window(selection)
    chunks = fetch_window(selection, timeout)
    first = next(chunks, None)
    if first is None:
        print("No matching jobs for %s (%s).%s"
              % ("all users" if request.all_users else "user '%s'" % selection.user, desc,
                 _floor_excused(selection)),
              file=sys.stderr)
        return None

    _note_cost(first[0], first[1], selection, specs, cfg)

    context = context_pairs(rows.build_context(selection, desc, {}),
                            specs, host_specs, average=request.average) + narrowing
    return Resolved(context,
                    _enrich(itertools.chain([first], chunks), cfg, timeout, workers, specs,
                            no_jobstats=request.no_jobstats,
                            no_dcgm=request.no_dcgm,
                            nodename=nodename, gpu_ids=gpu_ids,
                            host_specs=host_specs, average=request.average,
                            backend=store_backend(cfg, request)),
                    folded=True,
                    total=len(first[0]))


def store_backend(cfg: config.Config, request: "Request"):
    if request.no_store or request.running or not cfg.store.path:
        return None
    from .sources import StoreBackend
    return StoreBackend(cfg.store.path, nolock=cfg.store.nolock,
                        timeout=cfg.store.timeout,
                        sampling_period=config.effective_sampling_period(cfg),
                        requery_empty=getattr(request, "requery_empty", False))


def _owned(backend):
    """A context that closes ``backend`` however the work holding it ends; None holds nothing.

    A store backend starts archive worker processes as it is asked, and only closing it ends
    them, so its one user holds it in this context.
    """
    return contextlib.nullcontext() if backend is None else contextlib.closing(backend)


def _enrich(chunks, cfg: config.Config, timeout: float | None, workers: int,
            specs: list[MetricSpec] | None, no_jobstats: bool = False,
            nodename: str | None = None, gpu_ids=(),
            host_specs=None, average: bool = False, backend=None,
            no_dcgm: bool = False) -> Iterator[Chunk]:
    """The chunks with their GPU and host figures. ``backend`` is theirs to close.

    It is closed when the chunks run out, when one of them raises, and when the caller stops
    early, so no archive worker outlives the report that asked it. ``no_dcgm`` reads nothing
    from Prometheus, so a running job without a stored summary keeps blank columns.
    """
    with _owned(backend):
        client: PrometheusClient | None = None
        narrowing = bool(nodename or gpu_ids)
        matched = _Matched()
        limit = limits.current()
        for chunk_ids, records in chunks:
            if limit.expired():
                limit.mark_resume()
                limit.leave_out(len(chunk_ids))
                continue
            limits.progress().update(phase="measuring %d job(s)" % len(chunk_ids))
            if narrowing:
                chunk_ids = _narrow_records(records, chunk_ids, nodename, gpu_ids, timeout,
                                            matched)
                if not chunk_ids:
                    continue
            dcgm_data: DcgmData = {}
            gpu_jobs = [j for j in chunk_ids if j in records and records[j].gpus]
            if specs and gpu_jobs:
                if backend and not (nodename or gpu_ids):
                    dcgm_data = backend.summary(
                        [records[j] for j in gpu_jobs], specs)
                    gpu_jobs = [j for j in gpu_jobs if j not in dcgm_data]
            online = 0
            if specs and gpu_jobs:
                if client is None:
                    client = client_from_config(cfg, timeout)
                dcgm_data.update(compute_dcgm(records, gpu_jobs, specs, client, timeout,
                                              workers, nodename=nodename, gpu_ids=gpu_ids,
                                              average=average))
                online = len(gpu_jobs)
            limits.progress().update(measured=len(chunk_ids) - online)
            lost: dict[str, dict[str, str]] = {}
            if not no_dcgm:
                client = _fill_running(records, chunk_ids, cfg, timeout, workers, client,
                                       force=no_jobstats, average=average, failed=lost)
            cut = [jid for jid in chunk_ids if jid in limit.cut]
            if cut:
                limit.mark_resume()
                limit.leave_out(len(cut))
                chunk_ids = [jid for jid in chunk_ids if jid not in limit.cut]
                if not chunk_ids:
                    continue
            if narrowing:
                chunk_ids = _keep_named_cards(records, chunk_ids, dcgm_data, nodename, gpu_ids,
                                              matched)
                if not chunk_ids:
                    continue
            host = cpu.catalog()
            if "slurm" in host.preference and not nodename:
                apply_slurm_host(records, chunk_ids, timeout,
                                 override=host.resolved.source_of("CPU%") == "slurm",
                                 failed=lost)
            _note_fill_failures(records, chunk_ids, dcgm_data, lost)
            if no_dcgm:
                _note_unread_running(records, chunk_ids)
            elif not lost:
                _note_host_gap(records, chunk_ids, host_specs)
            limits.progress().clear()
            yield chunk_ids, records, dcgm_data
        if narrowing:
            matched.check(nodename, gpu_ids)


@dataclass
class _Matched:
    """What a node and GPU filter met across a finished selection, to name what it missed."""

    nodes: set = field(default_factory=set)
    on_node: bool = False
    used: set = field(default_factory=set)
    hit: set = field(default_factory=set)

    def check(self, nodename: str | None, gpu_ids) -> None:
        if nodename and not self.on_node:
            raise ScopeError("no data for node %r in this selection; it ran on: %s"
                             % (nodename, ", ".join(sorted(self.nodes)) or "(none)"))
        missing = [g for g in gpu_ids if str(g) not in self.hit]
        if missing:
            raise ScopeError("no data for GPU %s in this selection; it used: %s"
                             % (", ".join(repr(g) for g in missing),
                                ", ".join(sorted(self.used)) or "(none)"))


def _narrow_records(records, jobids, nodename: str | None, gpu_ids,
                    timeout: float | None = None, matched: _Matched | None = None,
                    ) -> list[str]:
    """Narrows each record of ``jobids`` to ``nodename`` and ``gpu_ids``, in ``records``.

    Returns the jobs that ran on ``nodename``, by their stored summary or their Slurm node
    list; without ``nodename``, every job. ``matched`` gathers the nodes the jobs ran on and
    the card ids their summaries hold there.
    """
    matched = _Matched() if matched is None else matched
    kept = []
    for jid in jobids:
        record = records.get(jid)
        if record is None:
            if not nodename:
                kept.append(jid)
            continue
        ran_on = jobstats.nodes_in(record.stats) | set(
            expand_nodelist(record.nodelist, timeout) if nodename else ())
        matched.nodes |= ran_on
        if nodename and not any(_same_node(node, nodename) for node in ran_on):
            continue
        matched.on_node = True
        kept.append(jid)
        known = jobstats.gpu_ids_in(record.stats)
        matched.used |= jobstats.gpu_ids_in(jobstats.narrow_stats(record.stats, nodename, ()))
        stats = jobstats.narrow_stats(record.stats, nodename, gpu_ids)
        nodes = "1" if nodename else str(len(jobstats.nodes_in(stats))) if stats else "0"
        records[jid] = replace(
            record, stats=stats, nodes=nodes,
            gpus=jobstats.gpu_count(stats) if record.gpus and known else record.gpus)
    return kept


def _keep_named_cards(records, jobids, dcgm_data: DcgmData, nodename: str | None, gpu_ids,
                      matched: _Matched) -> list[str]:
    """The jobs of ``jobids`` that hold one of ``gpu_ids``; every job when none is named.

    A job's cards on ``nodename`` are those of its stored or refilled summary and those its
    GPU series were read from, and its summary and GPU count are narrowed to them. A job
    whose summary held no card kept its whole count until here, so that its series were read.
    ``matched`` gathers every card id seen and every named one held.
    """
    kept = []
    for jid in jobids:
        record = records.get(jid)
        if record is None:
            if not gpu_ids:
                kept.append(jid)
            continue
        on_node = jobstats.narrow_stats(record.stats, nodename, ())
        record.stats = jobstats.narrow_stats(on_node, None, gpu_ids)
        series = dcgm_data.get(jid, JobGpuData()).per_gpu
        read = {str(minor) for _node, minor in series}
        held = jobstats.gpu_ids_in(record.stats) | read
        matched.used |= jobstats.gpu_ids_in(on_node) | read
        matched.hit |= held
        if gpu_ids and not held:
            continue
        if record.gpus:
            record.gpus = jobstats.gpu_count(record.stats) or len(series)
        kept.append(jid)
    return kept


def _note_fill_failures(records, jobids, dcgm_data: DcgmData,
                        lost: dict[str, dict[str, str]]) -> None:
    """Adds to each job's ``dcgm_data`` why a figure it has none of is unknown: a Prometheus or
    Slurm accounting query its summary is filled from failed, as ``lost`` gives by job and
    field. A figure the job's GPU queries already named keeps that reason."""
    for jid in jobids:
        if jid not in lost or jid not in records:
            continue
        found = JobGpuData(*dcgm_data.get(jid, ()))
        unknown = {header: why for header, why in figure_failures(records[jid], lost[jid]).items()
                   if header not in found.failed}
        if unknown:
            dcgm_data[jid] = found._replace(failed={**found.failed, **unknown})
            warn_unknown(jid, unknown)


def _fill_running(records, jobids, cfg, timeout, workers, client, force=False,
                  average=False, failed=None):
    if not any(j in records and needs_fill(records[j], force) for j in jobids):
        return client
    if client is None:
        try:
            client = client_from_config(cfg, timeout)
        except ScopeError:
            if force:
                raise ScopeError(
                    "--no-jobstats reads every metric from Prometheus, and no endpoint is\n"
                    "configured. Drop --no-jobstats to use the summary jobstats stored, or see\n"
                    "'sgpu scope probe' for how to configure one.")
            note_offline_gap(records, jobids)
            return None
    fill_running(records, jobids, client, timeout, workers, force, average, failed=failed)
    return client


def _note_unread_running(records, jobids) -> None:
    running = sum(1 for jid in jobids if jid in records and needs_fill(records[jid]))
    if running:
        print("note: %d running job(s) have no stored jobstats summary until they end, and\n"
              "      --no-dcgm reads nothing from Prometheus, so their utilization columns\n"
              "      are blank." % running, file=sys.stderr)


def _note_host_gap(records, jobids, host_specs) -> None:
    if host_specs and any(s.column in ("CPU%", "MEM%") for s in host_specs):
        note_missing_host_series(records, jobids)


def _note_gpu_series_gap(gpus, samples, specs) -> None:
    blind = sorted({g.host for uuid, g in gpus.items() if not samples.get(uuid)})
    if not blind:
        return
    jobs_hit = {g.jobid for uuid, g in gpus.items() if not samples.get(uuid)}
    leading = dcgm.catalog().resolved.leading_exporter()
    other = "dcgm" if leading == "nvml" else "nvml"
    print("note: %d of %d job(s) have no GPU metrics; no %s series covers their cards\n"
          "      on %s. They are absent from the series, and so from --stats and --eff\n"
          "      counts. Try --gpu-source %s, which reads a different exporter; 'sgpu scope\n"
          "      probe' reports which hosts each one covers."
          % (len(jobs_hit), len({g.jobid for g in gpus.values()}), leading,
             ", ".join(blind), other), file=sys.stderr)


@dataclass(frozen=True)
class Measurement:
    """A combined time series as numbers, with each job's runtime.

    Each of ``rows`` holds a sample by column: its stamp and its readings, under ``metrics``,
    as numbers or None where none was measured, its breaks, from a fresh fetch, as a set, and
    its other identifiers as text. ``failed`` gives, by job and header, why a query that a
    metric's readings rest on failed: that metric is unknown, not absent.
    """

    columns: list[str]
    metrics: list[str]
    rows: list[dict]
    runtimes: dict[str, JobRuntime]
    failed: dict[str, dict[str, str]] = field(default_factory=dict)


Failed = dict[str, dict[str, str]]


def _noting(series: Iterator[timeseries.JobSeries],
            failed: Failed) -> Iterator[timeseries.JobSeries]:
    for job in series:
        if job.failed:
            failed.setdefault(job.jobid, {}).update(job.failed)
        yield job


def _noted(failed: Failed, jobs: dict[int, RunningJob], lost: dict[int, dict[str, str]]) -> None:
    for raw, why in lost.items():
        failed.setdefault(jobs[raw]["jobid"], {}).update(why)


def measure_timeseries(request: Request, cfg: config.Config, timeout: float | None,
                       workers: int, specs: list[MetricSpec], step: int | None, *,
                       window: int | None, host_specs: list[cpu.CgroupSpec] | None,
                       uuids: bool = False, fresh: bool = False,
                       host_only: bool = False) -> Measurement | None:
    """The series a combined view of ``request`` shows, as numbers that are never rendered.

    They are fetched as ``emit_timeseries`` fetches them over ``window``, with a UUID column
    when ``uuids``, and only from scrapes within each step when ``fresh``, which also names
    the samples that do not continue from the samples a step before (see
    :func:`timeseries.combined_table`). None when no sample arrived and no query failed.
    """
    options = RenderOptions(combined=True, window=window, cgroup_specs=host_specs,
                            uuids=uuids, fresh_scrapes=fresh)
    kept: list[tuple[timeseries.SeriesTable, list[dict]]] = []
    failed: Failed = {}

    def keep(table: timeseries.SeriesTable) -> None:
        kept.append((table, table.records()))

    def running_combined(jobs, samples, gpus, collected) -> None:
        keep(timeseries.running_combined_table(jobs, samples, gpus, specs, collected,
                                               host_specs, host_only=host_only))

    def combined(series) -> None:
        keep(timeseries.combined_table(series, specs, host_specs, uuids, breaks=fresh,
                                       host_only=host_only))

    runtimes = _timeseries(request, cfg, timeout, workers, specs, step, options, None,
                           running_combined, combined, failed, host_only=host_only)
    if not kept or not (kept[0][1] or failed):
        return None
    table, rows = kept[0]
    return Measurement(table.headers, table.metrics, rows, runtimes, failed)


def emit_timeseries(request: Request, cfg: config.Config, timeout: float | None,
                    workers: int, specs: list[MetricSpec], step: int | None,
                    options: RenderOptions, out=None,
                    failed: Failed | None = None) -> dict[str, JobRuntime]:
    """Writes the series ``options`` asks for to ``out``, and gives each job's runtime.

    ``failed``, when given, gets by job and header why a query that a metric rests on failed,
    which the series written can only show as blank.
    """
    def running_combined(jobs, samples, gpus, collected) -> None:
        running_combined_timeseries(jobs, samples, gpus, specs, collected, options, out=out)

    def combined(series) -> None:
        combined_timeseries(series, specs, options, out=out)

    return _timeseries(request, cfg, timeout, workers, specs, step, options, out,
                       running_combined, combined, {} if failed is None else failed)


def _timeseries(request: Request, cfg: config.Config, timeout: float | None, workers: int,
                specs: list[MetricSpec], step: int | None, options: RenderOptions, out,
                running_combined, combined, failed: Failed,
                host_only: bool = False) -> dict[str, JobRuntime]:
    """Fetches the series ``options`` asks for; a combined one goes to the two callbacks.

    ``running_combined`` is given the running jobs, their cards' samples, the cards and the
    jobs' host series. ``combined`` is given the finished jobs' series as they are fetched,
    while their archive is open. Every other view is written to ``out``. Each query that
    failed is noted in ``failed`` by job and header.
    """
    if request.running:
        found = _running_jobs(request, cfg, timeout)
        if found is None:
            return {}
        _selection, jobs = found
        runtimes = {job["jobid"]: JobRuntime(job.get("elapsed_seconds"), True,
                                             job.get("start_epoch"))
                    for job in jobs.values()}
        client = client_from_config(cfg, timeout)
        lost: dict[int, dict[str, str]] = {}
        if not options.combined and options.view == "cpu":
            match = timeseries.UnitFilter(options.nodename)
            collected = timeseries.running_host(
                jobs, client, timeout, workers, window=options.window, step=step,
                host_specs=options.cgroup_specs, match=match, failed=lost)
            _noted(failed, jobs, lost)
            running_cpu_timeseries(
                collected, timeseries.running_host_order(jobs, collected), options, out=out)
            match.check()
            return runtimes
        gpus = discover_gpus(client, jobs, timeout)
        if options.nodename:
            kept = {u: g for u, g in gpus.items() if g.host == options.nodename}
            if not kept:
                raise no_such_node(options.nodename, {g.host for g in gpus.values()})
            gpus = kept
        if options.gpu_ids:
            gpus = _named_cards(gpus, options.gpu_ids)
        samples = collect_timeseries(client, jobs, gpus, specs, timeout, workers, step,
                                     window=options.window, failed=lost)
        _note_gpu_series_gap(gpus, samples, specs)
        if options.combined:
            collected = timeseries.running_host(
                jobs, client, timeout, workers, window=options.window, step=step,
                host_specs=options.cgroup_specs, warn=False, failed=lost)
            _noted(failed, jobs, lost)
            running_combined(jobs, samples, gpus, collected)
            return runtimes
        _noted(failed, jobs, lost)
        running_timeseries(jobs, samples, gpus, specs, options, out=out)
        return runtimes

    selection = sacct_selection(request)
    jobids, desc = select_jobs(selection, timeout)
    if not jobids:
        print("No matching jobs (%s)." % desc, file=sys.stderr)
        return {}
    records = _fetch_selected(request, selection, jobids, timeout)
    runtimes = {record.jobid: JobRuntime(record.duration, record.unfinished, record.start,
                                         None if record.unfinished else record.end)
                for record in records.values()}
    holder: list[PrometheusClient] = []

    def client():
        if not holder:
            holder.append(client_from_config(cfg, timeout))
        return holder[0]

    match = timeseries.UnitFilter(options.nodename, options.gpu_ids)
    with _owned(store_backend(cfg, request)) as backend:
        if not options.combined and options.view == "cpu":
            cpu_timeseries(
                _noting(timeseries.finished_host(jobids, records, client(), timeout,
                                                 window=options.window, step=step,
                                                 host_specs=options.cgroup_specs,
                                                 match=match), failed),
                options, out=out)
        elif options.combined:
            combined(_noting(_finished_series(backend, jobids, records, specs, client,
                                              timeout, options, step, match, with_host=True,
                                              host_only=host_only),
                             failed))
        else:
            dcgm_timeseries(
                _noting(_finished_series(backend, jobids, records, specs, client, timeout,
                                         options, step, match, with_host=False), failed),
                specs, options, out=out)
    match.check()
    return runtimes


def _finished_series(backend, jobids, records, specs, client, timeout, options, step,
                     match, with_host: bool, host_only: bool = False):
    narrowing = bool(options.nodename or options.gpu_ids)
    if backend is not None and not narrowing:
        backend.warm([records[jid] for jid in jobids if jid in records])
    for jid in jobids:
        record = records.get(jid)
        if backend is not None and record is not None and not narrowing:
            found = backend.series(
                record, specs, options.cgroup_specs if with_host else [],
                options.window, step)
            if found is not None:
                if found.gpus or (host_only and any(found.host.values())):
                    yield found
                else:
                    print("warn: job %s has no GPU samples" % jid, file=sys.stderr)
                continue
        yield from timeseries.finished_gpu(
                [jid], records, specs, client(), timeout, window=options.window,
                step=step, with_host=with_host,
                host_specs=options.cgroup_specs, match=match, fresh=options.fresh_scrapes,
                host_only=host_only)
