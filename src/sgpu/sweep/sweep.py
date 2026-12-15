"""The sweep stage: classify every running job of a partition, verify the wasteful ones, and
write the observations and a health snapshot for the later stages."""

import contextlib
import csv
import dataclasses
import errno
import json
import math
import os
import sys
import time
from collections.abc import Sequence

from sgpu import _cliutil
from sgpu.scope import config as jconfig
from sgpu.scope import job_eff, metrics, policy, report, running, slurm
from sgpu.scope.config import Thresholds
from sgpu.scope.cpu import CgroupSpec
from sgpu.scope.errors import ScopeError, TooManyRunningJobs
from sgpu.scope.select import JOBIDS, RUNNING, Request, measure_timeseries

from . import (
    allocation,
    disruption,
    health_gate,
    kill_jobs,
    preflight,
    scheduler,
    settings,
    status_page,
    storage_health,
    vocabulary,
)
from .records import load_toml, present, utcnow
from .vocabulary import GPU_WASTEFUL, QUALIFIER

WASTEFUL = "wasteful"

NO_DATA = "no-data"

ALIVE_WATTS = 5.0

SCHEMA_VERSION = 1


@dataclasses.dataclass
class Settings:
    partitions: tuple[str, ...] = ()
    window: str | None = None
    workers: int | None = None
    out_dir: str = "out"
    min_elapsed: str = "30m"
    min_idle: str | None = None
    idle_gpus: str = vocabulary.IDLE_ALL
    cpu_jobs: bool = False
    cpu_idle_count: int = 1

    def __post_init__(self) -> None:
        """Refuse a value of the wrong type or a duration that does not parse; None is unset."""
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if value is not None:
                setattr(self, field.name, _checked(field.name, value, field.name))


def _checked(key: str, value, name: str):
    """``value`` for the [sweep] ``key`` when it is well formed; refused as ``name`` if not."""
    if key == "partitions":
        return tuple(settings.names(name, value))
    if key == "workers":
        settings.bounded(name, value, "a whole number, 1 or more", 1, whole=True)
    elif key == "out_dir":
        if not isinstance(value, str) or not value.strip():
            raise settings.ConfigError("%s must name a directory, not %s"
                                       % (name, _cliutil.shown(value)))
    elif key == "idle_gpus":
        if not isinstance(value, str) or value not in vocabulary.IDLE_RULES:
            raise settings.ConfigError('%s must be "all" or "any", not %s'
                                       % (name, _cliutil.shown(value)))
    elif key == "cpu_jobs":
        settings.switch(name, value)
    elif key == "cpu_idle_count":
        settings.bounded(name, value, "a whole number, 1 or more", 1, whole=True)
    else:
        settings.duration(name, value, above=key == "window")
    return value


def with_flags(chosen: Settings, partition_flag: str = "--partition", **given) -> Settings:
    """``chosen`` with each [sweep] key ``given`` a flag's value, checked by the key's rules.

    A flag left out (None) keeps the configured value. Any other value is checked, so an empty
    or malformed one is refused under the flag's name and never falls back to the file.
    """
    flags = {"partitions": partition_flag, "window": "--window", "workers": "--workers",
             "out_dir": "--out"}
    for key, value in given.items():
        if value is not None:
            setattr(chosen, key, _checked(key, value, flags[key]))
    return chosen


def settings_of(table: dict) -> Settings:
    """``[sweep]`` of a whole configuration, each key checked; only a key left out is defaulted."""
    given = settings.table_of(table, "sweep")
    unknown = sorted(set(given) - {f.name for f in dataclasses.fields(Settings)})
    if unknown:
        raise ScopeError(
            "[sweep] does not know %s. Valid keys: %s"
            % (", ".join(_cliutil.redact_value(k) for k in unknown),
               ", ".join(f.name for f in dataclasses.fields(Settings))))
    return settings.section(table, "sweep", Settings)


def settings_from(path: str | None) -> Settings:
    return settings_of(load_toml(path or ""))


def load_settings(path: str | None, args) -> Settings:
    """[sweep] with the flags applied. [health] and every [health.PARTITION] table are checked
    too, so a table the sweep cannot use stops it before it reads anything."""
    chosen = with_flags(settings_from(path), partitions=args.partition, window=args.window,
                        workers=args.workers, out_dir=args.out)
    if not chosen.partitions:
        raise ScopeError(
            "no partitions to sweep: name them with --partition, or list them under\n"
            "[sweep] partitions in the config file.")
    health_gate.every_bounds()
    return chosen


@dataclasses.dataclass(frozen=True)
class Stage:
    """What one stage of a sweep fetches, and the cutoffs and window it judges a job by."""

    window: int | None
    thresholds: Thresholds | None = None
    host_specs: list[CgroupSpec] | None = None
    uuids: bool = False


def _options(cfg: jconfig.Config, window: int | None, verify: bool) -> Stage:
    return Stage(window=window, thresholds=cfg.timeslice_thresholds,
                 host_specs=list(cfg.metrics.host_summary), uuids=verify)


def identity_for(partition: str, min_elapsed: int,
                 timeout: float | None) -> dict[str, dict]:
    """squeue's account of each running job, by its displayed id, with its raw id as
    ``jobid_raw``: an element of a job array is displayed as ``<array id>_<index>``."""
    selection = running.RunningSelection(partition=partition, user=None,
                                         min_elapsed=min_elapsed)
    return {job["jobid"]: dict(job, jobid_raw=str(raw))
            for raw, job in running.fetch_jobs(selection, timeout).items()}


def sweep_partition(partition: str, cfg: jconfig.Config, specs, options: Stage,
                    workers: int, timeout: float | None, min_elapsed: int, host_only: bool = False):
    request = Request(mode=RUNNING, partition=partition, all_users=True, user=None,
                      min_elapsed=min_elapsed, average=True)
    with slurm.hints_for(slurm.CONFIGURED_HINTS):
        found = measure_timeseries(request, cfg, timeout, workers, specs, None,
                                   window=options.window, host_specs=options.host_specs,
                                   uuids=options.uuids, host_only=host_only)
    if found is None:
        return []
    return policy.classify_units(found.rows, found.columns, options, level="job",
                                 runtimes=found.runtimes, failed=found.failed).verdicts


def verdict_for(jobid: str, cfg: jconfig.Config, specs, options: Stage,
                workers: int, timeout: float | None, min_idle: int = 0, host_only: bool = False):
    """One job's verdict, lines and figures, measured afresh at the scrape interval.

    Each step keeps only a scrape from within that step, never one repeated from earlier. An
    idle run is timed from its first sample to its last, less one step for the skew between a
    scrape and its stamp, so the fetch reaches three scrape intervals further back than
    ``min_idle`` (or the window, if that is longer): a job idle throughout then shows strictly
    more than ``min_idle`` with one sample to spare, as when the newest scrape has not arrived
    yet. The verdict, its averages and its checks on how many samples arrived are judged on the
    window ``options`` names alone; the figures carry the whole fetch as their history, for the
    idle run. A query that failed is carried in the figures, which leaves the metric it was
    for unknown, not absent; with no sample at all it is refused by ScopeError.
    """
    step = jconfig.effective_sampling_period(cfg)
    request = Request(mode=JOBIDS, jobids=[jobid], average=True)
    with slurm.hints_for(slurm.CONFIGURED_HINTS):
        found = measure_timeseries(request, cfg, timeout, workers, specs, step,
                                   window=max(options.window or 0, min_idle) + 3 * step,
                                   host_specs=options.host_specs, uuids=options.uuids,
                                   fresh=True, host_only=host_only)
    if found is None:
        return None
    lost = {header: why for job in found.failed.values() for header, why in job.items()}
    data = policy.verify_window(found.rows, found.metrics, options,
                                windows=cfg.report.verify_windows,
                                window_end=int(time.time()), runtimes=found.runtimes, step=step,
                                failed=lost)
    if data is None:
        if lost:
            raise ScopeError("job %s: no sample arrived to judge, and %s"
                             % (jobid, "; ".join(lost.values())))
        return None
    return policy.job_verdict(data), report.verdict_lines(data), data


def _summary(lines: list[str]) -> str:
    wanted = [text.strip() for text in lines
              if text.strip() and not text.strip().startswith(("Graded", "Verdict:"))]
    return " | ".join(wanted)


def _metric_rows(data) -> list[dict]:
    out = []
    for one in data.figures:
        held = one.measured
        out.append({
            "unit": ":".join(str(part) for part in one.unit),
            "metric": one.metric,
            "model": one.model,
            "n": len(one.values),
            "expected": one.expected,
            "min": round(one.low, 1),
            "max": round(one.peak, 1),
            "mean": None if not one.means else (
                None if one.means[0] is None else round(one.means[0], 1)),
            "swing": None if one.swing is None else round(one.swing, 1),
            "below_share": None if one.share is None else round(one.share, 4),
            "idlemax_s": one.idlemax,
            "idle_s": None if held is None else held.idle,
            "active_s": None if held is None else held.active,
            "missing_s": None if held is None else held.missing,
            "shape": one.shape,
        })
    return out


@dataclasses.dataclass(frozen=True)
class CardIdle:
    """How long one allocated GPU has been idle up to now in every idle metric, or why that
    is unknown, with the same skew rule as :class:`IdleEvidence`."""

    unit: tuple[str, str]
    seconds: int | None
    problem: str = ""
    skew: int = 0

    def exceeds(self, required: int) -> bool:
        return self.seconds is not None and self.seconds - self.skew > required


@dataclasses.dataclass(frozen=True)
class IdleEvidence:
    """How long every allocated GPU of a job has been idle up to now, or why that is unknown.

    ``seconds`` is timed between sample stamps. Each sample may have been scraped up to
    ``skew`` seconds before its stamp, so the idle scrapes span at least ``seconds`` less
    ``skew``.
    """

    seconds: int | None
    problem: str = ""
    skew: int = 0
    cards: tuple[CardIdle, ...] = dataclasses.field(default=(), compare=False)

    def idle_units(self, required: int) -> tuple[tuple[str, str], ...]:
        """The sorted units of the cards whose own idle run exceeds ``required``."""
        return tuple(sorted(card.unit for card in self.cards if card.exceeds(required)))

    def exceeds(self, required: int) -> bool:
        """The idle policy boundary: ``seconds`` less the skew strictly longer than ``required``.

        The idle scrapes then span strictly longer than ``required`` whether the backend's range
        windows are open or closed at their start.
        """
        return self.seconds is not None and self.seconds - self.skew > required


def _unit_name(figure) -> str:
    return ":".join(str(part) for part in figure.unit)


def _idle_metrics(data) -> list[str]:
    """The metrics the idle run is judged on: the lead, then every other voting GPU metric
    measured with an idle cutoff, in catalog order."""
    voting = job_eff.classify_metrics(data.shown, data.thresholds, gpu_only=True)
    return [data.lead] + [m for m in metrics.in_catalog_order(voting)
                          if m != data.lead and any(f.limit is not None for f in data.on(m))]


def idle_evidence(data, alloc) -> IdleEvidence:
    """Unbroken idle time shared by every allocated GPU in every idle metric, ending at a
    fresh sample.

    The idle metrics are judged on each GPU apart, never as a mean over the job's GPUs, so a
    busy sample of any of them on any GPU ends the run (see :func:`_idle_metrics`). The
    evidence is the overlap of every idle metric's unbroken idle interval on every GPU: from
    the latest of their first idle samples to the earliest of their newest ones, so a GPU idle
    earlier or later than the others adds nothing.

    Unknown, never zero, when a query for a voting GPU metric failed, or every reading of one is
    invalid, as a metric left unknown rather than absent (absent, with no reading at all, it is
    left out), when the lead metric is missing or not a GPU metric, when the newest
    sample of an idle metric is stale on any GPU, when an idle metric has no valid sample on a
    GPU the lead covers, when the series do not cover exactly the GPUs Slurm allocated on the
    nodes it allocated, or when the allocation is MIG slices. The runs are read from the
    figures' history when they have one, the whole fetch, which reaches further back than the
    window the verdict is judged over. Each sample was scraped within its step before its
    stamp, so the evidence carries that step as its skew.
    """
    if data is not None and data.history is not None:
        data = data.history
    lost = [] if data is None else policy.unanswered(
        data, job_eff.classify_metrics(data.metrics, data.thresholds, gpu_only=True))
    if lost:
        return IdleEvidence(None, "%s, so activity on the job's GPUs cannot be ruled out"
                            % lost[0])
    lead = data.lead if data is not None else None
    if lead is None:
        return IdleEvidence(None, "no metric with an idle cutoff was measured")
    if not metrics.on_gpu(lead):
        return IdleEvidence(None, "the idle metric %s is not a GPU metric" % lead)
    voting = metrics.in_catalog_order(job_eff.classify_metrics(data.metrics, data.thresholds))
    blank = [m for m in voting[:voting.index(lead)] if metrics.on_gpu(m) and m not in data.shown]
    if blank:
        return IdleEvidence(None, "%s has no valid sample, so %s cannot stand in for it"
                            % (blank[0], lead))
    unread = policy.invalid(data, job_eff.classify_metrics(data.metrics, data.thresholds,
                                                           gpu_only=True))
    if unread:
        return IdleEvidence(None, "%s, so activity on the job's GPUs cannot be ruled out"
                            % unread[0])
    judged = _idle_metrics(data)
    for metric in judged:
        stale = sorted(_unit_name(f) for f in data.on(metric) if job_eff.STALE in f.flags)
        if stale:
            return IdleEvidence(None, "the newest %s sample is stale on %s"
                                % (metric, ", ".join(stale)))
    if alloc is None:
        return IdleEvidence(None, "Slurm accounting gave no allocation for the job")
    figures = data.on(lead)
    for metric in judged:
        held = {tuple(f.key) for f in data.on(metric)}
        lost = sorted(_unit_name(f) for f in figures if tuple(f.key) not in held)
        uncovered = (("%s has no valid sample on %s, so activity there cannot be ruled out"
                      % (metric, ", ".join(lost))) if lost
                     else allocation.uncovered(metric, data.on(metric), alloc))
        if uncovered:
            return IdleEvidence(None, uncovered)
    start = getattr(alloc, "start", None)
    if start is None:
        return IdleEvidence(None, "Slurm accounting gave no start time for the job")
    relied = [(metric, f) for metric in judged for f in data.on(metric)]
    timed = [_idle_interval(f, metric, start, data.newest - data.oldest) for metric, f in relied]
    grouped: dict[tuple[str, str], list] = {}
    for (_metric, f), held in zip(relied, timed):
        grouped.setdefault((policy.short_host(f.key[1]), str(f.key[2])), []).append((f, held))
    cards = []
    for unit, pairs in grouped.items():
        why = next((why for _f, (_held, why) in pairs if why), "")
        spans = [held for _f, (held, _why) in pairs if held is not None]
        if why or not spans:
            cards.append(CardIdle(unit, None, why))
            continue
        run = min(last for _first, last in spans) - max(first for first, _last in spans)
        cards.append(CardIdle(unit, max(0, run), skew=max(f.step for f, _held in pairs)))
    problem = next((why for _held, why in timed if why), "")
    if problem:
        return IdleEvidence(None, problem, cards=tuple(cards))
    intervals = [held for held, _why in timed if held is not None]
    shared = min(last for _first, last in intervals) - max(first for first, _last in intervals)
    return IdleEvidence(max(0, shared), skew=max(f.step for _metric, f in relied),
                        cards=tuple(cards))


def _idle_interval(figure, metric: str, start: int,
                   span: int) -> tuple[tuple[int, int] | None, str]:
    """One GPU's unbroken idle run in ``metric`` as its first and last stamps, or why it is
    unknown.

    The run ends at the newest stamp and is timed back to its first idle sample, but never to
    before the job's start, so no job can show more idle time than it has existed. An unknown
    reading outranks an idle one at the same stamp, as a busy one outranks both: it ends the
    run, and at the newest stamp it leaves the run unknown. A sample whose raw scrape, or the
    scrape of the job join that gives its GPU to the job, came more than a step and a half
    after the one before keeps its reading, busy or idle, but the run never reaches back past
    it. Figures that do not add up, with more samples than the cadence has room for or a run
    longer than the fetch, are refused too.
    """
    if figure.limit is None or not figure.pairs:
        return None, "%s has no samples to time idleness from" % metric
    unit = _unit_name(figure)
    readings = list(figure.pairs) + [(stamp, None) for stamp in figure.unknown]
    run = job_eff.trailing_idle(readings, figure.limit, figure.step, figure.breaks)
    if run is None:
        return None, "the newest %s sample on %s is not a valid reading" % (metric, unit)
    stamps = {s for s, _v in readings}
    if len(stamps) > figure.expected:
        return None, ("%s on %s has %d samples where its %ds cadence has room for %d"
                      % (metric, unit, len(stamps), figure.step, figure.expected))
    if run > span:
        return None, ("%s on %s reads %ds idle in a %ds fetch" % (metric, unit, run, span))
    last = max(stamps)
    return (max(last - run, start), last), ""


def idle_cpus(cpus: int, busy_cores: float) -> int:
    """The CPUs of a job proven idle when at most ``busy_cores`` of its cores are busy."""
    return max(0, cpus - math.floor(busy_cores / vocabulary.CPU_IDLE_BELOW))


@dataclasses.dataclass(frozen=True)
class CpuEvidence:
    """How long every node of a job has been below the wasteful CPU% edge, or why that is unknown."""

    seconds: int | None
    problem: str = ""
    busy_cores: float | None = None
    skew: int = 0

    def exceeds(self, required: int) -> bool:
        return self.seconds is not None and self.seconds - self.skew > required


def _busy_cores(data: policy.VerifyFetch, alloc: slurm.JobRecord) -> tuple[float | None, str]:
    """An upper bound of the job's busy cores over the judged window, or why there is none."""
    cpus = int(getattr(alloc, "cpus", 0) or 0)
    if cpus <= 0:
        return None, "Slurm accounting gave no CPU count for the job"
    means: dict[str, float] = {}
    for figure in data.on(policy.CPU_HEADER):
        if figure.mean is not None:
            node = jconfig.short_host(figure.key[1])
            means[node] = max(means.get(node, figure.mean), figure.mean)
    placed = [jconfig.short_host(node) for node in allocation.nodes(alloc)]
    if not placed or any(node not in means for node in placed):
        return None, ""
    return max(means[node] for node in placed) * cpus / 100, ""


def _cpu_run(data: policy.VerifyFetch | None, alloc: slurm.JobRecord | None) -> CpuEvidence:
    """The unbroken low-CPU run shared by every node of the job up to the newest scrape."""
    header = policy.CPU_HEADER
    if data is not None and data.history is not None:
        data = data.history
    lost = [] if data is None else policy.unanswered(data, [header])
    if lost:
        problem = lost[0] if header in lost[0] else "%s query failed: %s" % (header, lost[0])
        return CpuEvidence(None, "%s, so activity on the job's CPUs cannot be ruled out" % problem)
    unread = [] if data is None else policy.invalid(data, [header])
    if unread:
        problem = unread[0] if header in unread[0] else "every %s reading is %s" % (header, unread[0])
        return CpuEvidence(None, "%s, so activity on the job's CPUs cannot be ruled out"
                           % problem)
    figures = [] if data is None else data.on(header)
    if data is None or not figures:
        return CpuEvidence(None, "%s has no samples, so activity on the job's CPUs cannot be "
                           "ruled out" % header)
    stale = sorted(_unit_name(f) for f in figures if job_eff.STALE in f.flags)
    if stale:
        return CpuEvidence(None, "the newest %s sample is stale on %s" % (header, ", ".join(stale)))
    if alloc is None:
        return CpuEvidence(None, "Slurm accounting gave no allocation for the job")
    placed = [jconfig.short_host(node) for node in allocation.nodes(alloc)]
    if not placed:
        return CpuEvidence(None, "Slurm accounting gave no nodes for the job")
    held = {jconfig.short_host(f.key[1]) for f in figures}
    missing = [node for node in placed if node not in held]
    if missing:
        return CpuEvidence(None, "%s has no valid sample on %s, so activity there cannot be ruled out"
                           % (header, ", ".join(missing)))
    start = getattr(alloc, "start", None)
    if start is None:
        return CpuEvidence(None, "Slurm accounting gave no start time for the job")
    timed = [_idle_interval(f, header, start, data.newest - data.oldest) for f in figures]
    problem = next((why for _held, why in timed if why), "")
    if problem:
        return CpuEvidence(None, problem)
    intervals = [held for held, _why in timed if held is not None]
    shared = min(last for _first, last in intervals) - max(first for first, _last in intervals)
    return CpuEvidence(max(0, shared), skew=max(f.step for f in figures))


def cpu_evidence(data: policy.VerifyFetch | None, alloc: slurm.JobRecord | None) -> CpuEvidence:
    """The low-CPU run of the job's nodes and its busy cores, unknown rather than idle on missing data."""
    busy, lacking = (None, "") if data is None or alloc is None else _busy_cores(data, alloc)
    run = _cpu_run(data, alloc)
    if lacking:
        return CpuEvidence(None, lacking, busy, run.skew)
    return dataclasses.replace(run, busy_cores=busy)


UNMEASURED = IdleEvidence(None, "not measured")


UNSOUND = frozenset((job_eff.STALE, job_eff.SPARSE, job_eff.THIN))


def required_ceilings(thresholds) -> list[str]:
    """The voting metrics the policy caps, such as CPU%, whether or not any was measured."""
    capped = metrics.in_catalog_order(getattr(thresholds, "ceilings", None) or {})
    return job_eff.classify_metrics(capped, thresholds)


def unmeasured_ceilings(verdict, data, alloc=None) -> list[str]:
    """Capped voting metrics, such as CPU%, without a sound series on every node of the job.

    The policy names them, not the series: a metric whose samples are all missing leaves no
    series behind. The nodes come from the allocation, so a node no series mentions counts, and
    a series is sound when it is not stale, sparse or thin. Without one on every node a busy CPU
    cannot be ruled out, so the job cannot be ``wasteful``; ``gpu-wasteful`` judges the GPU
    metrics alone and is not affected.
    """
    if verdict is None or data is None:
        return []
    placed = allocation.nodes(alloc)
    out = []
    for metric in required_ceilings(getattr(data, "thresholds", None)):
        sound: dict[str, bool] = {}
        for figure in data.on(metric):
            node = jconfig.short_host(figure.key[1])
            sound[node] = sound.get(node, True) and not UNSOUND.intersection(figure.flags)
        if not placed or not all(sound.get(node) for node in placed):
            out.append(metric)
    return out


CPU_UNMEASURED = CpuEvidence(None, "not measured")


@dataclasses.dataclass(frozen=True)
class _Judgement:
    qualified: bool
    gpu_qualified: bool
    idle_short: bool
    gpus_idle: int | None
    idle_units: list[str]
    idle_now_s: int | None
    idle_evidence: str
    lines: list[str]
    extra: dict


def _cpu_judgement(unit, verdict, lines, alloc, kind: allocation.JobKind, cpu: CpuEvidence,
                   required: int, cpu_idle_count: int) -> _Judgement:
    """A CPU job's confirmation: wasteful in both stages, idle long enough, on enough idle CPUs."""
    withheld = verdict.withheld if verdict is not None else "no series"
    cpu_name = verdict.cpu_name if verdict is not None else ""
    cpus = int(getattr(alloc, "cpus", 0) or 0)
    gpus = int(getattr(alloc, "gpus", 0) or 0)
    busy = cpu.busy_cores
    idle = idle_cpus(cpus, busy) if cpus > 0 and busy is not None else None
    enough = cpu.exceeds(required)
    lines = list(lines)
    if not enough:
        measured = ("unmeasured (%s)" % cpu.problem if cpu.seconds is None
                    else report.format_span(cpu.seconds))
        lines.append("CPUs idle %s up to the newest scrape, more than %s required"
                     % (measured, report.format_span(required)))
    if idle is not None and idle < cpu_idle_count:
        lines.append("%d CPU(s) idle, %d required" % (idle, cpu_idle_count))
    if gpus > 0:
        lines.append("the allocation holds %d GPU(s), so the job is not judged as a CPU job" % gpus)
    if kind.gpu_nodes:
        lines.append("holds no GPU on the GPU nodes %s" % ", ".join(kind.gpu_nodes))
    cpu_qualified = bool(unit.cpu_label == WASTEFUL and cpu_name == WASTEFUL and not withheld
                         and enough and idle is not None and idle >= cpu_idle_count
                         and alloc is not None and gpus == 0)
    extra = {
        "job_kind": vocabulary.KIND_CPU,
        "cpu_label": unit.cpu_label,
        "cpu_verdict": cpu_name,
        "cpu_qualified": cpu_qualified,
        "cpu_busy_cores": None if busy is None else round(busy, 2),
        "cpus_idle": idle,
        "cpu_idle_count": cpu_idle_count,
        "cpu_idle_s": cpu.seconds,
    }
    return _Judgement(False, False, not enough, None, [], None, cpu.problem, lines, extra)


def build_record(unit, partition: str, run_id: str, verdict, lines, data,
                 identity: dict | None = None, *, window: str, alloc=None,
                 evidence: IdleEvidence = UNMEASURED, min_idle: str | None = None,
                 idle_gpus: str = vocabulary.IDLE_ALL, kind: allocation.JobKind | None = None,
                 cpu: CpuEvidence | None = None, cpu_idle_count: int = 1) -> dict:
    found = unit.found
    known = identity or {}
    label = unit.label
    name = verdict.name if verdict is not None else ""
    withheld = verdict.withheld if verdict is not None else "no series"
    required = jconfig.parse_duration(min_idle or window)
    if kind is not None and kind.kind == vocabulary.KIND_CPU:
        judged = _cpu_judgement(unit, verdict, lines, alloc, kind, cpu or CPU_UNMEASURED,
                                required, cpu_idle_count)
    else:
        judged = _gpu_judgement(unit, verdict, lines, data, alloc, evidence, required, idle_gpus)
        if kind is not None:
            judged.extra.update({
                "job_kind": vocabulary.KIND_GPU,
                "cpu_label": unit.cpu_label,
                "cpu_verdict": verdict.cpu_name if verdict is not None else "",
                "cpu_qualified": False,
                "cpu_busy_cores": None,
                "cpus_idle": None,
                "cpu_idle_count": None,
                "cpu_idle_s": None,
            })
    lines = judged.lines
    return {
        "schema": SCHEMA_VERSION,
        "run_id": run_id,
        "partition": partition,
        "jobid": unit.key[0],
        "jobid_raw": str(known.get("jobid_raw") or ""),
        "name": known.get("name", ""),
        "user": found.get("user") or known.get("user", "?"),
        "account": known.get("account", ""),
        "label": label,
        "verdict": name,
        "window": window,
        "withheld": withheld,
        "qualified": judged.qualified,
        "gpu_label": unit.gpu_label,
        "gpu_verdict": verdict.gpu_name if verdict is not None else "",
        "gpu_qualified": judged.gpu_qualified,
        "idle_rule": idle_gpus,
        "gpus_idle": judged.gpus_idle,
        "idle_units": judged.idle_units,
        "idle_now_s": judged.idle_now_s,
        "idle_evidence": judged.idle_evidence,
        "min_idle_s": required,
        "idle_short": judged.idle_short,
        "start_s": getattr(alloc, "start", None),
        "timelimit_s": getattr(alloc, "timelimit_s", None),
        "timelimit": getattr(alloc, "timelimit", "") or "",
        "cpus_alloc": int(getattr(alloc, "cpus", 0) or 0),
        "mem_alloc_bytes": int(getattr(alloc, "mem_bytes", 0) or 0),
        "gpus_alloc": int(getattr(alloc, "gpus", 0) or 0),
        "nodes": _as_int(getattr(alloc, "nodes", 0)),
        "summary": _summary(lines) if lines else "",
        "sweep_metrics": {m: round(v, 2) for m, v in sorted(unit.means.items())},
        "verdict_metrics": _metric_rows(data) if data is not None else [],
        "observed_at": run_id,
        **judged.extra,
    }


def _gpu_judgement(unit, verdict, lines, data, alloc, evidence: IdleEvidence, required: int,
                   idle_gpus: str) -> _Judgement:
    """A GPU job's confirmation from its idle cards and both stages' verdicts."""
    label = unit.label
    name = verdict.name if verdict is not None else ""
    withheld = verdict.withheld if verdict is not None else "no series"
    together = evidence.exceeds(required)
    card_labels = getattr(unit, "card_labels", None) or {}
    cards_idle = [u for u in evidence.idle_units(required) if card_labels.get(u) == WASTEFUL]
    any_rule = idle_gpus == vocabulary.IDLE_ANY
    card_ok = False
    if any_rule:
        if cards_idle and verdict is not None and not withheld and data is not None:
            card_ok = policy.job_verdict(data, units=cards_idle).gpu_name == WASTEFUL
        idle_short = not together and not card_ok
        if not together and cards_idle:
            lines = list(lines) + ["%d of %d GPUs idle for more than %s: %s"
                                   % (len(cards_idle), len(evidence.cards),
                                      report.format_span(required),
                                      ", ".join("%s:%s" % u for u in cards_idle))]
    else:
        idle_short = not together
    if idle_short and verdict is not None:
        measured = ("unmeasured (%s)" % evidence.problem if evidence.seconds is None
                    else report.format_span(evidence.seconds))
        lines = list(lines) + ["idle %s up to the newest scrape, more than %s required"
                               % (measured, report.format_span(required))]
    unmeasured = unmeasured_ceilings(verdict, data, alloc)
    if unmeasured and name == WASTEFUL and not card_ok:
        lines = list(lines) + ["%s not measured on every node of the job, so busy CPUs cannot "
                               "be ruled out: only gpu-wasteful can qualify" % "/".join(unmeasured)]
    gpu_label = unit.gpu_label
    gpu_name = verdict.gpu_name if verdict is not None else ""
    qualified = bool(label == WASTEFUL and name == WASTEFUL and not withheld
                     and not idle_short and not unmeasured)
    gpu_qualified = bool(gpu_label == WASTEFUL and gpu_name == WASTEFUL
                         and not withheld and not idle_short)
    whole = together
    if any_rule:
        qualified = bool(label == WASTEFUL and name == WASTEFUL and not withheld
                         and together and not unmeasured)
        gpu_qualified = bool(gpu_label == WASTEFUL and gpu_name == WASTEFUL
                             and not withheld and together)
        whole = qualified or gpu_qualified or (together and not card_ok)
        if card_ok and not qualified:
            lines = list(lines) + ["confirmed on its idle GPUs alone; CPU use is not read "
                                   "with idle_gpus = any"]
        qualified = qualified or card_ok
        gpu_qualified = gpu_qualified or card_ok
    gpus_idle = (None if not evidence.cards
                 else len(evidence.cards) if whole else len(cards_idle))
    named = sorted(card.unit for card in evidence.cards) if whole else cards_idle
    return _Judgement(qualified, gpu_qualified, idle_short, gpus_idle, ["%s:%s" % u for u in named],
                      evidence.seconds, evidence.problem, list(lines), {})


CSV_COLUMNS = ("run_id", "partition", "jobid", "name", "user", "account",
               "label", "verdict", "window", "gpu_verdict")

CONFIRMED = "wasteful"
UNCONFIRMED = "not-sure"
GPU_CONFIRMED = "gpu-wasteful"


def csv_verdict(record: dict) -> str:
    return CONFIRMED if record["qualified"] else UNCONFIRMED


def gpu_csv_verdict(record: dict) -> str:
    return GPU_CONFIRMED if record.get("gpu_qualified") else UNCONFIRMED


CSV_VERDICTS = {"verdict": csv_verdict, "gpu_verdict": gpu_csv_verdict}


class NotKept(OSError):
    """Observations never loaded could not be moved aside, so this run wrote none of its own."""


ORPHAN_NAMES = 100


def _move_aside(path: str, first: str) -> str:
    """Move ``path`` to ``first``, or to ``first.N`` for the lowest N whose name is free.

    Each name is claimed with O_EXCL before the move replaces the claim, so an orphan that
    exists, or that another sweep claims at the same moment, is never replaced.
    """
    for count in range(ORPHAN_NAMES):
        name = "%s.%d" % (first, count) if count else first
        try:
            os.close(os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        except FileExistsError:
            continue
        try:
            os.replace(path, name)
        except OSError:
            with contextlib.suppress(OSError):
                os.remove(name)
            raise
        return name
    raise FileExistsError(errno.EEXIST, "%d names for it are taken" % ORPHAN_NAMES, first)


def _keep_unloaded(path: str, run_id: str) -> None:
    """Move aside observations never loaded, so that this run's cannot replace them.

    Raises NotKept, with the file left where it is, when it cannot be moved, or when it cannot
    be looked up: a file that cannot be seen is never taken for no file.
    """
    try:
        if not present(path):
            return
    except OSError as exc:
        raise NotKept("%s could not be looked up (%s), so observations there that were never"
                      " loaded could not be kept. Nothing was written over it. Make it readable,"
                      " then sweep again" % (path, exc.strerror or exc)) from exc
    orphan = settings.orphan_of(path, run_id)
    try:
        orphan = _move_aside(path, orphan)
    except OSError as exc:
        raise NotKept("%s was never loaded and could not be kept as %s (%s). Nothing was written"
                      " over it. Load it, then sweep again:\n         sgpu sweep load-jobs %s"
                      % (path, orphan, exc.strerror or exc, path)) from exc
    print("sweep: %s was never loaded; kept as %s. Load it before it is forgotten:"
          "\n         sgpu sweep load-jobs %s"
          % (os.path.basename(path), os.path.basename(orphan), orphan), file=sys.stderr)


def health_snapshot(partition: str, run_id: str, window: str, units, identity: dict,
                    identity_ok: bool) -> dict:
    labels = [u.label for u in units]
    powers = [u.means.get("POWER_W") for u in units]
    reporting = [p for p in powers if p is not None]
    gpu_powers = policy.card_means(units, "POWER_W").values()
    return {
        "schema": SCHEMA_VERSION,
        "partition": partition,
        "run_id": run_id,
        "window": window,
        "swept_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "slurm_jobs": len(identity),
        "identity_ok": bool(identity_ok),
        "classified_jobs": len(units),
        "no_data_jobs": sum(1 for label in labels if label == NO_DATA),
        "measured_jobs": sum(1 for label in labels if label != NO_DATA),
        "power_units": len(reporting),
        "zero_power_units": sum(1 for p in reporting if p < ALIVE_WATTS),
        "power_gpus": len(gpu_powers),
        "zero_power_gpus": sum(1 for p in gpu_powers if p < ALIVE_WATTS),
        "wasteful_jobs": sum(1 for label in labels if label == WASTEFUL),
        "gpu_wasteful_jobs": sum(1 for u in units if u.gpu_label == WASTEFUL),
    }


def silent_nodes_of(units, identity: dict,
                    timeout: float | None) -> tuple[list[str], int, int]:
    """Nodes that run a GPU job but returned no metric for any job, how many run one, and how
    many GPU jobs have a node list that could not be expanded.

    ``timeout`` bounds scontrol, which expands a node list the local parser cannot. A job whose
    list expands to no node, as when scontrol fails or times out, is counted, so that the gate
    never takes the silent share over fewer nodes than run GPU jobs.
    """
    reporting = set()
    for unit in units:
        if unit.means:
            reporting.update(jconfig.short_host(n) for n in unit.found.get("nodes", ()))
    busy = set()
    unexpanded = 0
    for job in identity.values():
        if "gpu" not in str(job.get("gres", "")).lower():
            continue
        hosts = slurm.expand_nodelist(job.get("node", ""), timeout)
        if not hosts:
            unexpanded += 1
        busy.update(jconfig.short_host(n) for n in hosts)
    return sorted(busy - reporting), len(busy), unexpanded


def write_health(health: dict, out_dir: str, partition: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    target = settings.Layout(out_dir).health(partition)
    with open(target + ".tmp", "w") as handle:
        json.dump(health, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(target + ".tmp", target)
    return target


def write_artifacts(records: list[dict], out_dir: str, run_id: str,
                    partition: str) -> tuple[str, str]:
    """Raises NotKept, having written nothing, when observations never loaded cannot be kept."""
    os.makedirs(out_dir, exist_ok=True)
    layout = settings.Layout(out_dir)
    stem = layout.stem(partition)
    _keep_unloaded(layout.observations(partition), run_id)
    metric_names = sorted({m for r in records for m in r["sweep_metrics"]})

    csv_path = stem + ".csv"
    with open(csv_path + ".tmp", "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(list(CSV_COLUMNS) + metric_names)
        for record in records:
            cells = [CSV_VERDICTS[c](record) if c in CSV_VERDICTS else record[c]
                     for c in CSV_COLUMNS]
            writer.writerow(cells
                            + [record["sweep_metrics"].get(m, "") for m in metric_names])
    os.replace(csv_path + ".tmp", csv_path)

    json_path = stem + ".jsonl"
    with open(json_path + ".tmp", "w") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    os.replace(json_path + ".tmp", json_path)
    return csv_path, json_path


@dataclasses.dataclass
class Plan:
    cfg: jconfig.Config
    specs: list
    sweep_options: Stage
    verify_options: Stage
    workers: int
    timeout: float
    min_elapsed: int
    window_label: str
    min_idle: str
    run_id: str
    out_dir: str
    dry_run: bool = False
    no_write: bool = False
    idle_gpus: str = vocabulary.IDLE_ALL
    cpu_jobs: bool = False
    cpu_idle_count: int = 1


def plan_for(chosen: Settings, args, cfg: jconfig.Config | None = None) -> Plan:
    cfg = preflight.resolve() if cfg is None else cfg
    window_label = cfg.defaults.verdict_window if chosen.window is None else chosen.window
    window = jconfig.parse_duration(window_label)
    return Plan(
        cfg=cfg,
        specs=list(cfg.metrics.timeseries),
        sweep_options=_options(cfg, window, verify=False),
        verify_options=_options(cfg, window, verify=True),
        workers=chosen.workers or cfg.defaults.workers,
        timeout=cfg.defaults.timeout,
        min_elapsed=max(jconfig.parse_duration(chosen.min_elapsed), window),
        window_label=window_label,
        min_idle=window_label if chosen.min_idle is None else chosen.min_idle,
        run_id=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        out_dir=chosen.out_dir,
        dry_run=bool(args.dry_run),
        no_write=bool(getattr(args, "no_write", False)),
        idle_gpus=chosen.idle_gpus,
        cpu_jobs=chosen.cpu_jobs,
        cpu_idle_count=chosen.cpu_idle_count,
    )


def identities_for(partition: str, plan: Plan) -> tuple[dict, bool]:
    try:
        with slurm.hints_for(slurm.CONFIGURED_HINTS):
            return identity_for(partition, plan.min_elapsed, plan.timeout), True
    except ScopeError as exc:
        print("sweep: %s: identity lookup failed (%s); names and accounts will be"
              " blank" % (partition, exc), file=sys.stderr)
        return {}, False


def _as_int(value) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return 0


def allocations_for(jobids, plan: Plan) -> dict:
    """Allocations from sacct rather than squeue, whose memory figure is per node or per CPU.

    squeue --json adds the GPUs on each node of a running job, which accounting does not keep.
    """
    jobids = list(jobids)
    if not jobids:
        return {}
    try:
        with slurm.hints_for(slurm.CONFIGURED_HINTS):
            found = slurm.fetch(jobids, plan.timeout)
    except ScopeError as exc:
        print("sweep: allocation lookup failed (%s); rows carry no allocation" % exc,
              file=sys.stderr)
        return {}
    return allocation.with_placement(found, plan.timeout)


def verify_all(wasteful: list, partition: str, plan: Plan, identity: dict,
               kinds: dict[str, allocation.JobKind] | None = None) -> list[dict]:
    out = []
    allocations = allocations_for([u.key[0] for u in wasteful], plan)
    required = jconfig.parse_duration(plan.min_idle)
    for unit in wasteful:
        jobid = unit.key[0]
        kind = kinds.get(jobid) if kinds is not None else None
        on_host = kind is not None and kind.kind == vocabulary.KIND_CPU
        try:
            found = verdict_for(jobid, plan.cfg, plan.specs, plan.verify_options,
                                plan.workers, plan.timeout, required,
                                **({"host_only": True} if on_host else {}))
        except ScopeError as exc:
            print("  %s: verify failed: %s" % (jobid, exc), file=sys.stderr)
            found = None
        verdict, lines, data = found if found else (None, [], None)
        alloc = allocations.get(jobid)
        judged: dict = {} if kind is None else {"kind": kind}
        if on_host:
            judged.update(cpu=cpu_evidence(data, alloc), cpu_idle_count=plan.cpu_idle_count)
        else:
            judged.update(evidence=idle_evidence(data, alloc))
        out.append(build_record(unit, partition, plan.run_id, verdict, lines, data,
                                identity.get(jobid), window=plan.window_label, alloc=alloc,
                                min_idle=plan.min_idle, idle_gpus=plan.idle_gpus, **judged))
    return out


def recheck_plan(config_path: str | None = None) -> Plan:
    """A measurement plan for re-checking jobs, built from the same configuration as a sweep."""
    chosen = settings_from(settings.find_config(config_path))
    return plan_for(chosen, SweepStepArgs(config=config_path))


@dataclasses.dataclass(frozen=True)
class Evidence:
    """A re-measurement that still qualifies a job, and until when its telemetry is fresh.

    ``scraped`` is the earliest time at which the scrape behind the stalest newest sample the
    decision rests on may have been taken, a whole step before that sample's stamp, and
    ``limit`` how many seconds after that the sample stays fresh, as the verdict judges
    staleness.
    """

    scraped: int
    limit: int

    def expired(self, now: float) -> str | None:
        """Why the evidence no longer authorizes a cancellation at ``now``, or None while it does."""
        if now <= self.scraped + self.limit:
            return None
        return ("the re-measured telemetry went stale before the job could be canceled: its "
                "newest sample may have been scraped at %s, so it was fresh only until %s, "
                "and it is %s now"
                % (utcnow(self.scraped), utcnow(self.scraped + self.limit), utcnow(now)))


def _evidence(figures) -> Evidence:
    """The evidence of ``figures`` together: that of the one whose newest sample goes stale first."""
    return min((Evidence(max(stamp for stamp, _v in one.pairs) - one.step,
                         job_eff.freshness_limit(one.step)) for one in figures),
               key=lambda found: found.scraped + found.limit)


def recheck(record: dict, labels: list[str], plan: Plan) -> str | Evidence:
    """Re-measure one job just before it is canceled: why it no longer qualifies, or the
    :class:`Evidence` it still qualifies on.

    It qualifies only when its cards are, node by node, the GPUs Slurm indexes for it now, on
    nodes listed in [kill] gres_in_minor_order or held whole (see
    :func:`allocation.unmatched_indices`); warnings never ask for that. The evidence goes
    stale with the first series the decision rests on: each idle metric's on every GPU (see
    :func:`idle_evidence`), and the capped metrics', such as CPU%, on every node unless the
    job qualifies as gpu-wasteful.
    """
    if record.get("job_kind") == vocabulary.KIND_CPU:
        return _recheck_cpu(record, labels, plan)
    jobid = str(record["jobid"])
    required = max(jconfig.parse_duration(plan.min_idle),
                   _as_int(record.get("min_idle_s")))
    try:
        found = verdict_for(jobid, plan.cfg, plan.specs, plan.verify_options,
                            plan.workers, plan.timeout, required)
    except ScopeError as exc:
        return "re-measuring the job before canceling failed: %s" % exc
    if found is None:
        return "re-measuring the job before canceling found no telemetry"
    verdict, _lines, data = found
    alloc = allocations_for([jobid], plan).get(jobid)
    start = getattr(alloc, "start", None)
    if start != record.get("start_s"):
        return "the job's start time changed since it was observed"
    if start is None:
        return "Slurm accounting gave no start time for the job, so its runtime cannot be checked"
    ran = int(time.time()) - int(start)
    if ran <= plan.min_elapsed:
        return ("the job has run %s, not more than the runtime floor of %s (the longer of "
                "[sweep] min_elapsed and the window)"
                % (report.format_span(ran), report.format_span(plan.min_elapsed)))
    evidence = idle_evidence(data, alloc)
    if verdict.withheld:
        return "re-measured, the verdict is withheld (%s)" % verdict.withheld
    if not evidence.exceeds(required):
        return ("re-measured, it is not idle for more than %s: %s"
                % (report.format_span(required),
                   evidence.problem or "idle %s" % report.format_span(evidence.seconds)))
    unmeasured = unmeasured_ceilings(verdict, data, alloc)
    verdicts = {WASTEFUL: ("unconfirmed, %s not measured on every node" % "/".join(unmeasured)
                           if unmeasured else verdict.name),
                GPU_WASTEFUL: verdict.gpu_name}
    for name, failed in ((WASTEFUL, verdict.failed), (GPU_WASTEFUL, verdict.gpu_failed)):
        if failed:
            verdicts[name] = "unconfirmed, %s" % failed[0]
    if not any(verdicts.get(name) == WASTEFUL for name in labels if name in QUALIFIER):
        return ("re-measured, its verdict is %s, not wasteful"
                % "/".join(sorted({verdicts.get(name) or "?" for name in labels})))
    live = allocation.live_jobs([jobid], plan.timeout)
    if live is None:
        return ("squeue --json failed or gave an answer that could not be read, so the job's "
                "GPU indices are not known and the cards measured cannot be matched to the "
                "GPUs Slurm allocated")
    unmatched = allocation.unmatched_indices(data.lead, data.on(data.lead), live.get(jobid),
                                             kill_jobs.kill_settings().minor_ordered,
                                             plan.timeout)
    if unmatched:
        return "re-measured, %s" % unmatched
    held = data.history if data.history is not None else data
    relied = [one for metric in _idle_metrics(held) for one in held.on(metric)]
    if not (GPU_WASTEFUL in labels and verdict.gpu_name == WASTEFUL):
        relied += [one for metric in required_ceilings(getattr(data, "thresholds", None))
                   for one in data.on(metric)]
    return _evidence(relied)


def _recheck_cpu(record: dict, labels: list[str], plan: Plan) -> str | Evidence:
    """Re-measure one cpu kind job on its host rows: why it no longer qualifies, or its evidence."""
    if vocabulary.CPU_WASTEFUL not in labels:
        return "the round does not act on cpu-wasteful"
    jobid = str(record["jobid"])
    required = max(jconfig.parse_duration(plan.min_idle),
                   _as_int(record.get("min_idle_s")))
    try:
        found = verdict_for(jobid, plan.cfg, plan.specs, plan.verify_options,
                            plan.workers, plan.timeout, required, host_only=True)
    except ScopeError as exc:
        return "re-measuring the job before canceling failed: %s" % exc
    if found is None:
        return "re-measuring the job before canceling found no telemetry"
    verdict, _lines, data = found
    alloc = allocations_for([jobid], plan).get(jobid)
    start = getattr(alloc, "start", None)
    if start != record.get("start_s"):
        return "the job's start time changed since it was observed"
    if start is None:
        return "Slurm accounting gave no start time for the job, so its runtime cannot be checked"
    ran = int(time.time()) - int(start)
    if ran <= plan.min_elapsed:
        return ("the job has run %s, not more than the runtime floor of %s (the longer of "
                "[sweep] min_elapsed and the window)"
                % (report.format_span(ran), report.format_span(plan.min_elapsed)))
    if verdict.withheld:
        return "re-measured, the verdict is withheld (%s)" % verdict.withheld
    if verdict.cpu_name != WASTEFUL:
        return "re-measured, its CPU verdict is %s, not wasteful" % verdict.cpu_name
    evidence = cpu_evidence(data, alloc)
    if not evidence.exceeds(required):
        return ("re-measured, its CPUs are not idle for more than %s: %s"
                % (report.format_span(required),
                   evidence.problem or "idle %s" % report.format_span(evidence.seconds)))
    busy = evidence.busy_cores
    if busy is None:
        return "re-measured, the busy cores of the job are not known"
    if busy >= vocabulary.CPU_IDLE_BELOW:
        return ("re-measured, the job uses %.2f busy core(s), not below %s"
                % (busy, vocabulary.CPU_IDLE_BELOW))
    cpus = int(getattr(alloc, "cpus", 0) or 0)
    idle = idle_cpus(cpus, busy) if cpus > 0 else 0
    if cpus <= 0 or idle < plan.cpu_idle_count:
        return ("re-measured, %d CPU(s) are idle, fewer than the %d of [sweep] cpu_idle_count"
                % (idle, plan.cpu_idle_count))
    held = data.history if data.history is not None else data
    relied = held.on(policy.CPU_HEADER)
    if not relied:
        return "re-measured, CPU% has no series to rest on"
    return _evidence(relied)


INEFFICIENT = "inefficient"
CPU_COUNTERS = ("cpu_good_jobs", "cpu_bad_jobs", "cpu_small_jobs", "cpu_candidates",
                "cpu_qualified_jobs", "gpu_good_jobs", "gpu_bad_jobs", "good_jobs", "bad_jobs",
                "kind_refused_jobs")
NO_GPU_COUNT = ("the GRES of the job names no GPU, the job is on a GPU node, and squeue gave no GPU count "
                "for it, so its kind is not known")
NOT_LISTED = ("the GRES of the job names no GPU, the job is on a GPU node, and Slurm no longer lists it, "
              "so its kind is not known")


def _gpu_count(gres) -> int:
    total = 0
    for entry in str(gres or "").lower().replace("=", ":").split(","):
        fields = entry.split("(")[0].strip().split(":")
        if fields[0] in ("gpu", "gres/gpu"):
            total += int(fields[-1]) if fields[-1].isdigit() else 1
    return total


def _shared_gres(gres) -> list[str]:
    names: list[str] = []
    for entry in str(gres or "").lower().replace("=", ":").split(","):
        name = entry.split("(")[0].strip().split(":")[0].rpartition("/")[2]
        if name in allocation.SHARING and name not in names:
            names.append(name)
    return names


def _gpus_now(job: scheduler.JobNow) -> int | None:
    """The allocated GPUs of a listed job, or None when its squeue entry does not prove the count."""
    if job.gpus:
        return job.gpus
    detail = ",".join(job.gres_detail)
    if not job.cpus or _gpu_count(detail) or _shared_gres(detail):
        return None
    return 0


def _allocated_gpus(jobids: Sequence[str], timeout: float | None) -> dict[str, int | None] | None:
    """The GPU count of each of ``jobids`` that Slurm still lists (see _gpus_now), or None with no answer."""
    asked = scheduler.Scheduler(timeout=timeout) if timeout else scheduler.Scheduler()
    live = asked.jobs(jobids)
    if live is None:
        return None
    return {jobid: _gpus_now(job) for jobid, job in live.items()}


def job_kinds_of(identity: dict, timeout: float | None
                 ) -> tuple[dict[str, allocation.JobKind], dict[str, list[str]]]:
    """The kind of each job of ``identity`` and its short host names, from one node lookup."""
    hosts = {jobid: [jconfig.short_host(n)
                     for n in slurm.expand_nodelist(job.get("node", ""), timeout)]
             for jobid, job in identity.items()}
    every = sorted({host for found in hosts.values() for host in found})
    nodes = allocation.node_kinds(every, timeout) if every else {}
    counts = {jobid: _gpu_count(job.get("gres")) for jobid, job in identity.items()}
    shared = {jobid: [] if counts[jobid] else _shared_gres(job.get("gres"))
              for jobid, job in identity.items()}
    unsure = [jobid for jobid in identity
              if not counts[jobid] and not shared[jobid]
              and any(nodes.get(host) == vocabulary.KIND_GPU for host in hosts[jobid])]
    allocated = _allocated_gpus(unsure, timeout) if unsure else {}
    unknown = {}
    for jobid in unsure:
        count = allocated.get(jobid) if allocated is not None else None
        if count is not None:
            counts[jobid] = count
        elif allocated is not None and jobid not in allocated:
            unknown[jobid] = NOT_LISTED
        else:
            unknown[jobid] = NO_GPU_COUNT
    kinds = {}
    for jobid, job in identity.items():
        if not hosts[jobid]:
            kinds[jobid] = allocation.JobKind(
                problem="node list %r expands to no host" % str(job.get("node", "")))
        elif shared[jobid]:
            kinds[jobid] = allocation.JobKind(
                problem="the GRES of the job names %s and no GPU, so the job is not judged as"
                        " a CPU job" % ", ".join("gres/" + name for name in shared[jobid]))
        elif jobid in unknown:
            kinds[jobid] = allocation.JobKind(problem=unknown[jobid])
        else:
            kinds[jobid] = allocation.job_kind(counts[jobid], hosts[jobid], nodes)
    return kinds, hosts


def _level(label: str) -> str:
    if label in (NO_DATA, WASTEFUL):
        return ""
    return "bad" if label == INEFFICIENT else "good"


@dataclasses.dataclass
class KindRound:
    """The units of a partition round split by job kind, with the counters of the split."""

    carded: list
    cpu_units: list
    candidates: list
    refused: set[str]
    counts: dict[str, int]


def split_by_kind(units, identity: dict, kinds: dict[str, allocation.JobKind],
                  plan: Plan) -> KindRound:
    counts = dict.fromkeys(CPU_COUNTERS, 0)
    split = KindRound([], [], [], set(), counts)
    for unit in units:
        jobid = unit.key[0]
        kind = kinds.get(jobid)
        refused = jobid not in identity or kind is None or bool(kind.problem) or not kind.kind
        has_cards = bool(unit.found.get("gpus"))
        if refused:
            counts["kind_refused_jobs"] += 1
            split.refused.add(jobid)
        elif kind is not None and kind.kind == vocabulary.KIND_CPU:
            split.cpu_units.append(unit)
            _count_cpu_unit(unit, identity[jobid], plan, split)
            continue
        if not has_cards:
            continue
        split.carded.append(unit)
        if refused:
            continue
        for prefix, label in (("gpu_", unit.gpu_label), ("", unit.label)):
            level = _level(label)
            if level:
                counts["%s%s_jobs" % (prefix, level)] += 1
    return split


def _count_cpu_unit(unit, job: dict, plan: Plan, split: KindRound) -> None:
    counts = split.counts
    label = unit.cpu_label
    level = _level(label)
    if level:
        counts["cpu_%s_jobs" % level] += 1
        return
    if label != WASTEFUL:
        return
    cpus = _as_int(job.get("cpus"))
    mean = unit.means.get("CPU%")
    if cpus <= 0 or mean is None:
        return
    if idle_cpus(cpus, mean * cpus / 100.0) < plan.cpu_idle_count:
        counts["cpu_bad_jobs"] += 1
        counts["cpu_small_jobs"] += 1
        return
    counts["cpu_candidates"] += 1
    split.candidates.append(unit)


def cpu_host_keys(split: KindRound, identity: dict, kinds: dict[str, allocation.JobKind],
                  hosts: dict[str, list[str]], identity_ok: bool) -> dict:
    cpu_jobs = [jobid for jobid in identity
                if kinds.get(jobid) is not None and kinds[jobid].kind == vocabulary.KIND_CPU]
    out: dict = {
        "cpu_slurm_jobs": len(cpu_jobs),
        "cpu_measured_jobs": sum(1 for u in split.cpu_units if u.cpu_label != NO_DATA),
    }
    if identity_ok:
        busy = {host for jobid in cpu_jobs for host in hosts.get(jobid, ())}
        reporting = {jconfig.short_host(n) for u in split.cpu_units
                     if u.means.get("CPU%") is not None for n in u.found.get("nodes", ())}
        silent = sorted(busy - reporting)
        out.update(cpu_nodes_with_jobs=len(busy), cpu_silent_nodes=silent,
                   cpu_silent_node_count=len(silent))
    return out


def measure_partition(partition: str, plan: Plan
                      ) -> tuple[int, list[dict] | None, dict | None]:
    identity, identity_ok = identities_for(partition, plan)
    try:
        units = sweep_partition(partition, plan.cfg, plan.specs, plan.sweep_options,
                                plan.workers, plan.timeout, plan.min_elapsed,
                                **({"host_only": True} if plan.cpu_jobs else {}))
    except ScopeError as exc:
        if isinstance(exc, TooManyRunningJobs):
            problem = ("%d running jobs is more than [defaults] max_running_jobs (%d)"
                       % (exc.count, exc.limit))
            print("sweep: %s refused: %s, so none was measured.\n"
                  "  Raise that limit, or [sweep] min_elapsed to leave younger jobs out."
                  % (partition, problem), file=sys.stderr)
        else:
            problem = " ".join(str(exc).split())
            print("sweep: %s failed: %s" % (partition, exc), file=sys.stderr)
        if plan.dry_run:
            return 1, None, None
        return 1, [], unmeasured_health(partition, plan, identity, identity_ok, problem)

    kinds: dict[str, allocation.JobKind] | None = None
    split: KindRound | None = None
    gpu_identity = identity
    if plan.cpu_jobs:
        kinds, hosts = job_kinds_of(identity, plan.timeout)
        split = split_by_kind(units, identity, kinds, plan)
        units = split.carded
        gpu_identity = {jobid: job for jobid, job in identity.items()
                        if kinds[jobid].kind != vocabulary.KIND_CPU}

    wasteful = [u for u in units if u.label == WASTEFUL or u.gpu_label == WASTEFUL]
    gpu_only = [u for u in wasteful if u.label != WASTEFUL]
    partly = []
    if plan.idle_gpus == vocabulary.IDLE_ANY:
        partly = [u for u in units if u not in wasteful
                  and WASTEFUL in (getattr(u, "card_labels", None) or {}).values()]
        wasteful = wasteful + partly
    print("sweep: %s: %d job(s), %d wasteful, %d gpu-wasteful only%s%s"
          % (partition, len(units), len(wasteful) - len(gpu_only) - len(partly),
             len(gpu_only), (", %d partly idle" % len(partly)
                             if plan.idle_gpus == vocabulary.IDLE_ANY else ""),
             "" if split is None else _cpu_part(split)),
          file=sys.stderr)
    health = health_snapshot(partition, plan.run_id, plan.window_label, units, gpu_identity,
                             identity_ok)
    health["idle_rule"] = plan.idle_gpus
    candidates = wasteful if split is None else (
        [u for u in wasteful if u.key[0] not in split.refused] + split.candidates)
    if plan.dry_run:
        for unit in candidates:
            print("  would verify %s" % unit.key[0], file=sys.stderr)
        return 0, None, None

    health.update(disruption.snapshot(partition, jconfig.parse_duration(plan.window_label),
                                      plan.timeout))
    bounds = health_gate.bounds_for(partition)
    health.update(storage_health.snapshot(bounds.storage_paths, bounds.storage_timeout_s,
                                          bounds.storage_scan_procs,
                                          storage_health.configured_script(
                                              bounds.storage_script)))
    health.update(status_page.snapshot(partition, bounds.status))
    if identity_ok:
        silent, busy, unexpanded = silent_nodes_of(units, gpu_identity, plan.timeout)
        health.update(silent_nodes=silent, silent_node_count=len(silent),
                      nodes_with_jobs=busy, unexpanded_jobs=unexpanded)
    if split is None or kinds is None:
        records = verify_all(wasteful, partition, plan, identity)
    else:
        records = verify_all(candidates, partition, plan, identity, kinds)
        health.update(cpu_host_keys(split, identity, kinds, hosts, identity_ok))
        health.update(split.counts, cpu_idle_count=plan.cpu_idle_count)
        health["cpu_qualified_jobs"] = sum(1 for r in records if r.get("cpu_qualified"))
    health["qualified_jobs"] = sum(1 for r in records if r["qualified"])
    health["gpu_qualified_jobs"] = sum(1 for r in records if r["gpu_qualified"])
    health["either_qualified_jobs"] = sum(1 for r in records
                                          if r["qualified"] or r["gpu_qualified"])
    return 0, records, health


def _cpu_part(split: KindRound) -> str:
    wasteful = sum(1 for u in split.cpu_units if u.cpu_label == WASTEFUL)
    counts = split.counts
    return ("; cpu: %d job(s), %d wasteful, %d below the idle CPU count, %d kind refused"
            % (len(split.cpu_units), wasteful, counts["cpu_small_jobs"],
               counts["kind_refused_jobs"]))


def unmeasured_health(partition: str, plan: Plan, identity: dict, identity_ok: bool,
                      problem: str) -> dict:
    """The health snapshot of a partition the sweep could not measure, judged unhealthy.

    It replaces any older snapshot of the partition, so the gate and the kill stage refuse
    this run for ``problem``, one line, rather than judging another run's figures.
    """
    health = health_snapshot(partition, plan.run_id, plan.window_label, [], identity,
                             identity_ok)
    health.update(measured_ok=False, measure_problem=problem, qualified_jobs=0,
                  gpu_qualified_jobs=0, either_qualified_jobs=0, idle_rule=plan.idle_gpus)
    if plan.cpu_jobs:
        health.update(dict.fromkeys(CPU_COUNTERS, 0), cpu_idle_count=plan.cpu_idle_count)
    health.update(healthy=False, reasons=[health_gate.unmeasured(health)], notes=[])
    return health


def sweep_one_partition(partition: str, plan: Plan) -> int:
    started = time.time()
    status, records, health = measure_partition(partition, plan)
    if records is None:
        return status

    if plan.no_write:
        preview(partition, records, health, time.time() - started)
        return status

    try:
        written = (write_artifacts(records, plan.out_dir, plan.run_id, partition)
                   if records else None)
    except NotKept as exc:
        print("sweep: %s: %s\n       No observations and no health snapshot of this run were"
              " written for %s." % (partition, exc, partition), file=sys.stderr)
        return 1
    write_health(health, plan.out_dir, partition)
    print("sweep: %s: health: %d/%d jobs measured, %d of %d units at 0 W%s"
          % (partition, health["measured_jobs"], health["slurm_jobs"] or
             health["classified_jobs"], health["zero_power_units"],
             health["power_units"],
             "" if health["identity_ok"] else ", squeue failed"), file=sys.stderr)

    if written is None:
        print("sweep: %s: nothing to record" % partition, file=sys.stderr)
        return status
    print("sweep: %s: %d qualified of %d, %.0fs -> %s"
          % (partition, confirmed_jobs(health), len(records), time.time() - started,
             written[0]), file=sys.stderr)
    return status


def _brief(summary: str, width: int = 58) -> str:
    clauses = [part.strip() for part in summary.split("|") if part.strip()]
    if not clauses:
        return ""
    first = clauses[0]
    if len(first) > width:
        first = first[:width - 1].rstrip() + "…"
    return first if len(clauses) == 1 else "%s (+%d more unit(s))" % (first, len(clauses) - 1)


def _confirmed(record: dict) -> bool:
    """A job with no GPU is confirmed by its CPU class, each other job by the class of all metrics."""
    if record.get("job_kind") == vocabulary.KIND_CPU:
        return bool(record.get("cpu_qualified"))
    return bool(record["qualified"])


def preview(partition: str, records: list[dict], health: dict, seconds: float) -> None:
    from . import query

    idle = any(r.get("idle_rule") == "any" for r in records)
    headers = ["partition", "jobid", "user", "verdict", "confirmed"]
    if idle:
        headers.append("idle_gpus")
    headers.append("why")
    rows = [(r["partition"], r["jobid"], r["user"], r["verdict"],
             "yes" if _confirmed(r) else "no",
             *([("" if r.get("gpus_idle") is None
                 else "%s/%s" % (r["gpus_idle"], r["gpus_alloc"]))] if idle else []),
             _brief(r["summary"])) for r in records]
    query.show(rows, headers, as_csv=False)
    print("\n  %s: %d job(s), %d confirmed in %.0fs. Nothing written: no artifact, no"
          " health snapshot, nothing loaded."
          % (partition, len(records), confirmed_jobs(health), seconds))


def confirmed_jobs(health: dict) -> int:
    """The confirmed jobs of a round: those of the class of all metrics and those of the CPU class."""
    return int(health["qualified_jobs"]) + int(health.get("cpu_qualified_jobs") or 0)


def run(chosen: Settings, args) -> int:
    plan = plan_for(chosen, args)
    print("sweep: %d partition(s), window %s, workers %d, "
          "up to %g queries/s from this process"
          % (len(chosen.partitions), plan.window_label, plan.workers,
             plan.cfg.max_queries_per_second), file=sys.stderr)

    status = 0
    for partition in chosen.partitions:
        status = sweep_one_partition(partition, plan) or status
    return status


@dataclasses.dataclass(frozen=True)
class SweepStepArgs:
    partition: tuple[str, ...] | None = None
    window: str | None = None
    workers: int | None = None
    config: str | None = None
    out: str | None = None
    dry_run: bool = False
    no_write: bool = False


def run_from(args: SweepStepArgs) -> int:
    """The stand-alone step: a run that writes holds the round lock of its output directory.

    It holds it from before it measures until its last write, as a round does, and refuses
    with ``settings.Busy`` when another sweep or round holds it. ``sgpu sweep run`` calls
    :func:`sweep_one_partition` itself, under its own lock, and never comes through here.
    """
    try:
        chosen = load_settings(settings.find_config(args.config), args)
        with settings.round_lock(chosen.out_dir, active=not (args.dry_run or args.no_write)):
            return run(chosen, args)
    except ScopeError as exc:
        print("sweep: error: %s" % exc, file=sys.stderr)
        return 2


def main(argv=None) -> int:
    from sgpu.sweep import cli
    return cli.invoke(argv, command="sweep")
