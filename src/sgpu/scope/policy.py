"""How measured samples are judged: each unit's and each job's verdict, and the figures
behind it, apart from how a report shows them."""

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple, Optional, Protocol

from .. import _csvtable, _epoch
from . import cpu, metrics
from .config import Thresholds, short_host
from .dcgm import MODEL_KEY, gpu_minor_key, job_model
from .errors import ScopeError
from .job_eff import (
    NO_DATA,
    SUPPRESSING,
    YOUNG,
    IdleSince,
    JobRuntime,
    Measured,
    below_share,
    classify,
    classify_metrics,
    cutoff,
    distribution,
    full_scale,
    longest_idle,
    measured_time,
    median_swing,
    qualifiers,
    series_shape,
    tier_range,
    too_young,
    unceilinged,
    uncorroborated,
    went_idle,
)
from .models import GPU_LEVEL, NODE_LEVEL, TS_BREAKS, TS_ID_COLUMNS, TS_UUID
from .running import format_duration


class Judging(Protocol):
    """What a verdict is judged by: the cutoffs, and the window it is judged over."""

    @property
    def thresholds(self) -> Thresholds | None: ...

    @property
    def window(self) -> int | None: ...


cell_value = _csvtable.number


SENTINEL_FLOOR = 2.0 ** 47

PERCENT_CEILING = 1000.0


def unmeasured(cell) -> bool:
    """Whether ``cell`` holds no reading at all, as a metric that no series answered for leaves
    it: None, or blank text in a parsed CSV. Any other cell holds a reading, valid or not."""
    return cell is None or (isinstance(cell, str) and not cell.strip())


def sample_value(cell, metric: str) -> float | None:
    """A sample that can be believed, or None.

    Non-finite values, DCGM blank sentinels and impossible percentages are unknown samples:
    a reading that cannot be trusted must never count toward idle time.
    """
    value = cell_value(cell)
    if value is None or abs(value) >= SENTINEL_FLOOR:
        return None
    if metric.endswith("%") and not 0.0 <= value <= PERCENT_CEILING:
        return None
    return value


_DEFAULT_BANDS = Thresholds()


def thresholds_of(options: Judging) -> Thresholds:
    return options.thresholds or _DEFAULT_BANDS


def unit_order(key: tuple):
    return (key[0],
            key[1] if len(key) > 1 else "",
            gpu_minor_key(key[2] if len(key) > 2 else ""))


def unit_values(level: str, multi_job: bool, key: tuple, found: dict) -> tuple[str, ...]:
    jobid = key[0]
    if level == "job":
        return (jobid, str(len(found["nodes"])), str(len(found["gpus"])))
    job = (jobid,) if multi_job else ()
    if level == "node":
        return job + (key[1], str(len(found["gpus"])))
    return job + ("%s:%s" % (key[1], key[2]),)


class UnitVerdict(NamedTuple):
    label: str
    key: tuple
    found: dict
    means: dict[str, float]
    best_gpu: float
    withheld: str = ""
    gpu_label: str = ""
    card_labels: dict = {}
    cpu_label: str = ""


CPU_HEADER = "CPU%"


def cpu_tier(bands: Thresholds, value: float | None) -> str:
    """The tier of ``CPU%`` alone on the active edges, with no vote ceiling."""
    return bands.tier(CPU_HEADER, value) or NO_DATA


class Classified(NamedTuple):
    voting: list[str]
    reported: list[str]
    thresholds: Thresholds
    verdicts: list[UnitVerdict]


def _voted(means: dict[str, float], voting: list[str], bands: Thresholds,
           floor_readings: dict[str, float | None]):
    """Returns (judged, verdict). judged is kept because the carrier guard can blank it."""
    judged = {m: means[m] for m in metrics.in_catalog_order(voting) if m in means}
    carriers = unceilinged(bands, voting)
    if carriers and not any(m in judged for m in carriers):
        judged = {}
    if not voting:
        return judged, None
    return judged, classify(judged, bands, floor_readings, columns=voting)


UNANSWERED = "query failed"

UNREAD = "no valid reading"


def classify_units(rows: list[dict], columns: list[str], options: Judging,
                   level: str = "job",
                   runtimes: Mapping[str, JobRuntime] | None = None,
                   failed: Mapping[str, Mapping[str, str]] | None = None) -> Classified:
    """Each unit's verdict on its means.

    ``failed`` gives, by job and header, why a query failed. A unit of a job whose failed
    metric is one the verdict reads, a voting metric or a floor, is withheld as UNANSWERED,
    never judged on its other metrics. A unit whose rows hold readings of such a metric, none of
    them valid, is withheld as UNREAD: that metric is unknown, unlike one with no reading at
    all, which is absent and left out.
    """
    thresholds = thresholds_of(options)
    voting = classify_metrics(columns, thresholds)
    if not voting:
        raise ScopeError("no %-metrics in this series to classify")
    gpu_voting = classify_metrics(columns, thresholds, gpu_only=True)
    reported = [c for c in columns if c not in TS_ID_COLUMNS]
    groups = pool_samples(rows, reported, level)
    verdicts = []
    for key, found in groups.items():
        means = {m: sum(v) / len(v) for m, v in found["values"].items()}
        model = job_model({k: {MODEL_KEY: m} for k, m in found["models"].items()})
        bands = thresholds.for_model(model)
        floor_readings = {h: means.get(h) for h in bands.floors}
        judged, verdict = _voted(means, voting, bands, floor_readings)
        if verdict is None:
            verdict = NO_DATA
        _, gpu_verdict = _voted(means, gpu_voting, bands, floor_readings)
        if gpu_verdict is None:
            gpu_verdict = NO_DATA
        runtime = (runtimes or {}).get(key[0])
        withheld = (YOUNG if runtime is not None and too_young(
            runtime.elapsed, options.window, runtime.unfinished) else "")
        lost = (failed or {}).get(key[0], {})
        read = list(voting) + list(bands.floors)
        if any(h in lost for h in read):
            withheld = UNANSWERED
        elif any(h in found["seen"] and h not in found["values"] for h in read):
            withheld = UNREAD
        cpu_verdict = NO_DATA if CPU_HEADER in lost else cpu_tier(bands, means.get(CPU_HEADER))
        if withheld:
            verdict = NO_DATA
            gpu_verdict = NO_DATA
            cpu_verdict = NO_DATA
        card_labels = {} if withheld else _card_labels(found, means, gpu_voting, bands)
        gpu_only = [v for m, v in judged.items() if m != "CPU%"]
        best_gpu = max(gpu_only) if gpu_only else 0.0
        verdicts.append(UnitVerdict(verdict, key, found, means, best_gpu, withheld,
                                    gpu_verdict, card_labels, cpu_verdict))
    return Classified(voting, reported, thresholds, verdicts)


def _card_labels(found: dict, means: dict[str, float], gpu_voting: list[str],
                 bands: Thresholds) -> dict[tuple[str, str], str]:
    pooled: dict[tuple[str, str], dict[str, list]] = {}
    for (node, gpu), held in found["cards"].items():
        into = pooled.setdefault((short_host(node), str(gpu)), {})
        for metric, (total, count) in held.items():
            summed = into.setdefault(metric, [0.0, 0])
            summed[0] += total
            summed[1] += count
    host = set(cpu.catalog().headers)
    labels = {}
    for card, held in pooled.items():
        own = {m: v for m, v in means.items() if m in host}
        own.update({m: total / count for m, (total, count) in held.items()
                           if m not in host and count})
        floor_readings = {h: own.get(h) for h in bands.floors}
        _, label = _voted(own, gpu_voting, bands, floor_readings)
        labels[card] = label or NO_DATA
    return labels


def pool_samples(rows: list[dict], metrics: list[str], level: str) -> dict[tuple, dict]:
    """Each unit's believable samples per metric.

    ``cards`` keeps, for each (node, GPU) of the unit, each metric's sum and count before they
    are pooled, so a figure per GPU survives a unit of several. ``seen`` names each metric that
    a row of the unit holds a reading of, valid or not (see :func:`unmeasured`). A host row,
    one whose ``GPU`` cell is empty, counts its node and readings but names no GPU.
    """
    groups: dict[tuple, dict] = {}
    for row in rows:
        jobid, node = row.get("JOBID", "?"), row.get("NODE", "?")
        gpu = row.get("GPU", "?")
        key = {"gpu": (jobid, node, gpu), "node": (jobid, node)}.get(level, (jobid,))
        found = groups.setdefault(key, {"values": {}, "nodes": set(), "gpus": set(),
                                        "cards": {}, "user": row.get("USER", "?"),
                                        "models": {}, "seen": set()})
        found["nodes"].add(node)
        card: dict | None = None
        if not unmeasured(gpu):
            found["gpus"].add((node, gpu))
            card = found["cards"].setdefault((node, gpu), {})
            model = row.get("MODEL")
            if model:
                found["models"][(node, gpu)] = model
        for metric in metrics:
            if not unmeasured(row.get(metric)):
                found["seen"].add(metric)
            value = sample_value(row.get(metric), metric)
            if value is not None:
                found["values"].setdefault(metric, []).append(value)
                if card is not None:
                    held = card.setdefault(metric, [0.0, 0])
                    held[0] += value
                    held[1] += 1
    return groups


def card_means(units, metric: str) -> dict[tuple[str, str], float]:
    """Each distinct GPU's mean ``metric`` across ``units``, taken before any unit pools it.

    A GPU is its node's short name and its GPU column, so one that two jobs report counts once,
    with the samples of both.
    """
    pooled: dict[tuple[str, str], list] = {}
    for unit in units:
        for (node, gpu), held in unit.found.get("cards", {}).items():
            total = held.get(metric)
            if not total:
                continue
            into = pooled.setdefault((short_host(node), str(gpu)), [0.0, 0])
            into[0] += total[0]
            into[1] += total[1]
    return {card: total / count for card, (total, count) in pooled.items() if count}


def stamped_samples(rows: list[dict], metrics: list[str],
                    level: str = GPU_LEVEL) -> dict[tuple, dict]:
    """Each unit's believable samples per metric, and the stamps where a row held none.

    A row whose cell is blank or not a believable value leaves that stamp under ``unknown``
    for the metric, so a reading that cannot be trusted is kept as unknown, not dropped. A
    row that measured none of ``metrics``, None under each, holds no sample of them, as a
    row of its node's host readings at a stamp where the card had no sample: it leaves the
    unit no stamp, so a sample that never arrived stays missing, never idle. A row that names
    a metric under ``BREAKS`` leaves its stamp under ``breaks`` for it: that sample does not
    continue from the one a step before. ``seen`` names each metric that a row of the unit
    holds a reading of, valid or not (see :func:`unmeasured`).
    """
    groups: dict[tuple, dict] = {}
    for row in rows:
        if all(row.get(metric) is None for metric in metrics):
            continue
        jobid, node, gpu = row.get("JOBID", "?"), row.get("NODE", "?"), row.get("GPU", "?")
        card = (jobid, node, gpu) + ((row[TS_UUID],) if row.get(TS_UUID) else ())
        key = {"gpu": card, "node": (jobid, node)}.get(level, (jobid,))
        found = groups.setdefault(key, {"stamps": {}, "unknown": {}, "breaks": {},
                                        "user": row.get("USER", "?"), "models": {},
                                        "seen": set()})
        if row.get("MODEL"):
            found["models"][(node, gpu)] = row["MODEL"]
        epoch = epoch_of(row)
        if epoch is None:
            continue
        broken = row.get(TS_BREAKS) or ()
        for metric in metrics:
            if metric in broken:
                found["breaks"].setdefault(metric, set()).add(epoch)
            if not unmeasured(row.get(metric)):
                found["seen"].add(metric)
            value = sample_value(row.get(metric), metric)
            if value is None:
                found["unknown"].setdefault(metric, set()).add(epoch)
            else:
                found["stamps"].setdefault(metric, []).append((epoch, value))
    return groups


def epoch_of(row: dict) -> int | None:
    return _epoch.seconds(row.get("EPOCH"))


def last_window(rows: list[dict], seconds: int | None) -> list[dict]:
    """The rows within ``seconds`` of the newest stamp, both ends included; all without it."""
    stamps = [epoch_of(row) for row in rows]
    known = [stamp for stamp in stamps if stamp is not None]
    if not seconds or not known:
        return rows
    since = max(known) - seconds
    return [row for row, stamp in zip(rows, stamps) if stamp is None or stamp >= since]


def _row_stamps(found: dict) -> set[int]:
    return ({s for pairs in found["stamps"].values() for s, _v in pairs}
            | {s for held in found["unknown"].values() for s in held})


def sampling_step(stamps, default: int = 60) -> int:
    """The most common spacing of ``stamps``; on a tie the shortest, which reads more as missing."""
    ordered = sorted(set(stamps))
    gaps = [b - a for a, b in zip(ordered, ordered[1:]) if b > a]
    if not gaps:
        return default
    return min(set(gaps), key=lambda gap: (-gaps.count(gap), gap))


def verify_rungs(span: int, windows,
                 fetched: int | None = None) -> list[tuple[str, int | None]]:
    windowed = fetched is not None and span >= fetched
    rungs: list[tuple[str, int | None]] = [
        (format_duration(fetched) if windowed else "run", None)]
    cap = min(span, fetched) if windowed else span
    rungs += sorted(((label, seconds) for label, seconds in windows if seconds < cap),
                    key=lambda pair: pair[1], reverse=True)
    return rungs


def _one_per_stamp(pairs):
    seen: dict[int, float] = {}
    for stamp, value in pairs:
        seen.setdefault(stamp, value)
    return sorted(seen.items())


def _unit_cells(level: str, multi_job: bool, key: tuple,
                found: dict) -> tuple[str, ...]:
    if level == GPU_LEVEL:
        return unit_values(GPU_LEVEL, multi_job, key, found)
    return ((key[0],) if multi_job else ()) + (key[1],)


@dataclass(frozen=True)
class SeriesFigures:
    key: tuple
    level: str
    unit: tuple[str, ...]
    metric: str
    model: str
    bands: Thresholds
    step: int
    pairs: list[tuple[int, float]]
    limit: float | None
    values: list[float]
    peak: float
    low: float
    swing: float | None
    means: list[float | None]
    share: float | None
    idlemax: int | None
    shape: str
    missing: int
    expected: int
    measured: Optional["Measured"]
    stopped: Optional["IdleSince"]
    bins: list[tuple[str, int]]
    flags: list[str]
    unknown: frozenset[int] = frozenset()
    breaks: frozenset[int] = frozenset()

    @property
    def mean(self) -> float | None:
        return self.means[0] if self.means else None

    @property
    def scale(self) -> float | None:
        return full_scale(self.bands, self.metric, self.model)


@dataclass(frozen=True)
class VerifyFetch:
    """Each unit's figures for each metric, and how they were fetched.

    ``failed`` gives, by header, why a query that a metric's samples rest on failed. Such a
    metric is unknown, not absent, though it has no figures either. So is a metric of
    ``unread``, which gives why, by header: its rows hold readings of it, none of them valid. A
    metric whose rows hold no reading of it at all is absent.
    """

    level: str
    multi_job: bool
    metrics: list[str]
    thresholds: Thresholds
    step: int
    oldest: int
    newest: int
    span: int
    rungs: list[tuple[str, int | None]]
    figures: list[SeriesFigures]
    user: str = "?"
    window_end: int | None = None
    via: str = ""
    window: int | None = None
    runtimes: Mapping[str, JobRuntime] | None = None
    history: Optional["VerifyFetch"] = None
    failed: Mapping[str, str] = dataclasses.field(default_factory=dict)
    unread: Mapping[str, str] = dataclasses.field(default_factory=dict)

    def runtime(self, jobid: str) -> JobRuntime | None:
        return (self.runtimes or {}).get(jobid)

    @property
    def gaps(self) -> int:
        return sum(f.missing for f in self.figures)

    @property
    def shown(self) -> list[str]:
        seen = {f.metric for f in self.figures}
        return [m for m in self.metrics if m in seen]

    @property
    def lead(self) -> str | None:
        voting = classify_metrics(self.shown, self.thresholds)
        for header in metrics.in_catalog_order(voting):
            if any(f.metric == header and f.limit is not None for f in self.figures):
                return header
        return None

    @property
    def judged(self) -> list[str]:
        wanted = set(classify_metrics(self.shown, self.thresholds))
        wanted |= set(self.thresholds.floors)
        return [m for m in metrics.in_catalog_order(self.shown)
                if m in wanted and any(f.metric == m and f.limit is not None
                                       for f in self.figures)]

    def on(self, metric: str | None) -> list[SeriesFigures]:
        return [f for f in self.figures if f.metric == metric]


def unanswered(data: VerifyFetch, wanted) -> list[str]:
    """Why each metric of ``wanted`` that a failed query left unknown has no samples, in
    catalog order. A metric answered with no series is absent, not unknown, and not named."""
    return [data.failed[m] for m in metrics.in_catalog_order(set(wanted)) if m in data.failed]


def invalid(data: VerifyFetch, wanted) -> list[str]:
    """Why each metric of ``wanted`` whose every reading is invalid has no samples, in catalog
    order. Such a metric is unknown; one with no reading at all is absent, and not named."""
    return [data.unread[m] for m in metrics.in_catalog_order(set(wanted)) if m in data.unread]


def unknown(data: VerifyFetch, wanted) -> list[str]:
    """Why each metric of ``wanted`` is unknown, in catalog order: a failed query (see
    :func:`unanswered`) or readings none of which is valid (see :func:`invalid`)."""
    held = {**data.unread, **data.failed}
    return [held[m] for m in metrics.in_catalog_order(set(wanted)) if m in held]


def verify_figures(rows: list[dict], metrics: list[str], options: Judging,
                   windows=(), window_end: int | None = None,
                   runtimes: Mapping[str, JobRuntime] | None = None,
                   via: str = "", step: int | None = None,
                   failed: Mapping[str, str] | None = None) -> VerifyFetch | None:
    """Each unit's figures for each metric, or None when no believable sample arrived.

    ``step`` is the query step the rows were fetched at, each sample a scrape from within the
    step before its stamp. Given, it is the cadence every series is judged at, so a scrape that
    never arrived is missing rather than read as a slower scrape interval, and the newest
    sample is taken to be a whole step older than its stamp when judging whether it is stale.
    Without it each unit's cadence is inferred from the stamps of its rows. ``failed`` names
    the metrics a failed query left unknown, and a metric whose rows hold readings, none of
    them valid on any unit, is unknown too (see :class:`VerifyFetch`).
    """
    thresholds = thresholds_of(options)
    host = [m for m in metrics if m in set(cpu.catalog().headers)]
    per_gpu = [m for m in metrics if m not in set(host)]
    grouped = [(GPU_LEVEL, per_gpu, stamped_samples(rows, per_gpu, GPU_LEVEL)),
               (NODE_LEVEL, host, stamped_samples(rows, host, NODE_LEVEL))]
    units = [found for _lvl, _ms, groups in grouped for found in groups.values()]
    if not any(found["stamps"] for found in units):
        return None
    stamps = set().union(*map(_row_stamps, units))
    fetched = step
    step = fetched or sampling_step(stamps)
    newest, oldest = max(stamps), min(stamps)
    span = newest - oldest + step
    rungs = verify_rungs(span, windows or (), options.window)
    multi_job = len({key[0] for _lvl, _ms, groups in grouped for key in groups}) > 1

    figures = []
    for level, wanted, groups in grouped:
        for key in sorted(groups, key=unit_order):
            found = groups[key]
            model = job_model({k: {MODEL_KEY: m} for k, m in found["models"].items()})
            bands = thresholds.for_model(model)
            here = fetched or sampling_step(_row_stamps(found), default=step)
            expected = (newest - oldest) // here + 1
            runtime = (runtimes or {}).get(key[0])
            young = (False if runtime is None else
                     too_young(runtime.elapsed, options.window, runtime.unfinished))
            end = None if (runtime is not None and not runtime.unfinished) else window_end
            for metric in wanted:
                pairs = found["stamps"].get(metric)
                if not pairs:
                    continue
                if level == NODE_LEVEL:
                    pairs = _one_per_stamp(pairs)
                limit = cutoff(bands, metric, model)
                values = [v for _s, v in pairs]
                peak = max(values)
                means = [_rung_mean(pairs, newest, seconds) for _label, seconds in rungs]
                swing = median_swing(pairs, here)
                adjacent = sum(1 for (sa, _a), (sb, _b) in zip(pairs, pairs[1:])
                               if sb - sa <= here)
                breaks = frozenset(found["breaks"].get(metric, ()))
                figures.append(SeriesFigures(
                    key=key, level=level,
                    unit=_unit_cells(level, multi_job, key, found),
                    metric=metric, model=model, bands=bands, step=here, pairs=pairs,
                    limit=limit, values=values, peak=peak, low=min(values),
                    swing=swing, means=means,
                    share=below_share(values, limit),
                    idlemax=longest_idle(pairs, limit, here, breaks),
                    shape=series_shape(bands, metric, peak, means, limit),
                    missing=max(0, expected - len(pairs)), expected=expected,
                    measured=measured_time(pairs, limit, here, expected),
                    stopped=went_idle(pairs, limit, here, breaks=breaks),
                    bins=distribution(values, bands, metric, model),
                    flags=qualifiers(len(pairs), expected, min(values), peak, swing,
                                     adjacent, limit,
                                     newest_age=(None if end is None
                                                 else end - max(s for s, _v in pairs)
                                                 + (fetched or 0)),
                                     step=here, young=young),
                    unknown=frozenset(found["unknown"].get(metric, ())), breaks=breaks))
    if not figures:
        return None
    seen = {m for found in units for m in found["seen"]}
    shown = {f.metric for f in figures}
    unread = {m: "every %s reading is invalid" % m for m in metrics
              if m in seen and m not in shown}
    return VerifyFetch(
        level=GPU_LEVEL, multi_job=multi_job, metrics=list(metrics),
        thresholds=thresholds, step=step, oldest=oldest, newest=newest, span=span,
        rungs=rungs, figures=figures, window_end=window_end,
        window=options.window, runtimes=runtimes, via=via, failed=dict(failed or {}),
        unread=unread,
        user=next((found["user"] for _lvl, _ms, groups in grouped
                   for found in groups.values() if found.get("user")), "?"))


def verify_window(rows: list[dict], metrics: list[str], options: Judging,
                  windows=(), window_end: int | None = None,
                  runtimes: Mapping[str, JobRuntime] | None = None,
                  step: int | None = None,
                  failed: Mapping[str, str] | None = None) -> VerifyFetch | None:
    """The figures of the window ``options`` names, with the whole fetch as their ``history``.

    A fetch can reach further back than that window, as the sweep's does to time a long idle
    run. Every average, band and check on how many samples arrived is then judged on the
    window alone, ending at the newest sample, and only the idle run reads the whole fetch.
    """
    whole = verify_figures(rows, metrics, options, windows, window_end, runtimes, step=step,
                           failed=failed)
    recent = last_window(rows, options.window)
    if whole is None or len(recent) == len(rows):
        return whole
    data = verify_figures(recent, metrics, options, windows, window_end, runtimes, step=step,
                          failed=failed)
    return None if data is None else dataclasses.replace(data, history=whole)


class JobVerdict(NamedTuple):
    name: str
    label: str
    judged: dict[str, float]
    bands: Thresholds
    floors: list[str]
    withheld: str
    gpu_name: str = ""
    doubts: list[str] = []
    failed: list[str] = []
    gpu_failed: list[str] = []
    cpu_name: str = ""


def job_verdict(data: VerifyFetch, units=None) -> JobVerdict:
    """The verdict on each GPU metric's mean pooled over every GPU, which one busy GPU may not
    lift (the sweep's idle evidence judges each GPU apart), and on each host metric's mean on
    its busiest node, so that one busy node lifts it.

    A verdict is no-data when a metric it votes on, or a floor, is unknown because a query for
    it failed or every reading of it is invalid (see :func:`unknown`): ``failed`` says why for
    the verdict and ``gpu_failed`` for the GPU verdict, which no host metric but a floor is
    read for.

    ``units``, a collection of (short node name, GPU), pools each GPU metric's mean over the
    figures of those cards only; every other figure is read over the whole job.
    """
    host = set(cpu.catalog().headers)
    chosen = None if units is None else set(units)

    def counted(f: SeriesFigures) -> bool:
        return (chosen is None or f.metric in host
                or (short_host(f.key[1]), str(f.key[2])) in chosen)

    means = {}
    for metric in data.shown:
        values = [v for f in data.on(metric) if counted(f) for v in f.values]
        if values:
            means[metric] = sum(values) / len(values)
    voting = classify_metrics(data.shown, data.thresholds)
    gpu_voting = classify_metrics(data.shown, data.thresholds, gpu_only=True)
    model = job_model({f.key: {MODEL_KEY: f.model} for f in data.figures if f.model})
    bands = data.thresholds.for_model(model)
    floor_readings = {h: means.get(h) for h in bands.floors}
    busiest = {m: max(sum(f.values) / len(f.values) for f in data.on(m))
               for m in data.shown if m in host and (m in voting or m == CPU_HEADER)}
    judged, name = _voted({**means, **busiest}, voting, bands, floor_readings)
    name = name or NO_DATA
    _, gpu_name = _voted(means, gpu_voting, bands, floor_readings)
    gpu_name = gpu_name or NO_DATA
    cpu_name = cpu_tier(bands, busiest.get(CPU_HEADER))
    flags = {flag for f in data.on(data.lead) for flag in f.flags}
    withheld = next((f for f in SUPPRESSING if f in flags), "")
    cpu_flags = {flag for f in data.on(CPU_HEADER) for flag in f.flags}
    if withheld:
        name = NO_DATA
        gpu_name = NO_DATA
    if withheld or any(flag in cpu_flags for flag in SUPPRESSING):
        cpu_name = NO_DATA
    floors = list(data.thresholds.floors)
    failed = unknown(data, classify_metrics(data.metrics, data.thresholds) + floors)
    gpu_failed = unknown(data, classify_metrics(data.metrics, data.thresholds,
                                                gpu_only=True) + floors)
    if failed:
        name = NO_DATA
    if gpu_failed:
        gpu_name = NO_DATA
    if unknown(data, [CPU_HEADER]):
        cpu_name = NO_DATA
    label = ("" if name == NO_DATA
             else tier_range(name, bands, metrics.in_catalog_order(judged)))
    return JobVerdict(
        name=name, label=label, judged=judged, bands=bands,
        floors=[h for h, v in floor_readings.items() if v is not None],
        withheld=withheld, gpu_name=gpu_name, doubts=uncorroborated(means, bands),
        failed=failed, gpu_failed=gpu_failed, cpu_name=cpu_name)


def _rung_mean(pairs, newest: int, seconds: int | None) -> float | None:
    chosen = [v for s, v in pairs if seconds is None or s > newest - seconds]
    return sum(chosen) / len(chosen) if chosen else None
