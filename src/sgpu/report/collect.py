import io
import time
from collections.abc import Sequence
from typing import NamedTuple

from sgpu import _csvtable, _epoch
from sgpu.scope import config as jconfig

from . import window as _window

SERIES_IDENTITY = _csvtable.SERIES_IDS


class Series(NamedTuple):
    jobid: str
    node: str
    gpu: str
    model: str
    metric: str
    stamps: list[int]
    values: list[float | None]


class Measurement(NamedTuple):
    averaged_text: str
    averaged_jobs: int
    series: list[Series]
    stats_text: str
    palette: tuple[int, ...]
    context: list[tuple[str, str]]
    source_note: str
    store_note: str
    slice_note: str
    fetched_at: int


def _request(selection, cfg):
    from sgpu.scope.select import JOBIDS, Request

    mode = selection.mode
    if selection.jobids and not selection.explicit_mode:
        mode = JOBIDS
    kwargs = dict(
        mode=mode,
        jobids=list(selection.jobids),
        user=selection.user,
        all_users=selection.all_users,
        account=selection.account,
        partition=selection.partition,
        no_store=selection.no_store,
        requery_empty=selection.requery_empty,
        average=True,
    )
    for name in ("days", "lastn", "starttime", "endtime"):
        value = getattr(selection, name, None)
        if value is not None:
            kwargs[name] = value
    state = selection.state or getattr(getattr(cfg, "defaults", None), "state", None)
    if state:
        kwargs["state"] = state
    if selection.min_elapsed:
        kwargs["min_elapsed"] = jconfig.parse_duration(selection.min_elapsed)
    if (selection.mode == "finished" and not selection.jobids
            and selection.days is None and selection.lastn is None
            and not selection.starttime and not selection.endtime):
        kwargs["days"] = getattr(getattr(cfg, "defaults", None), "days", None)
    return Request(**kwargs)


SHOW_GATES = {
    "table": ((), False, False),
    "plot": (("efficiency",), True, True),
    "both": (None, True, False),
}


def _render_options(cfg, selection, folded: bool):
    from sgpu.scope.config import parse_duration
    from sgpu.scope.report import ALL_METRICS_IDS, RenderOptions, resolve_show

    sections, plot_avgeff, _footer_only = SHOW_GATES[selection.show]
    return RenderOptions(
        view="all",
        show_dcgm=True,
        show_ids=resolve_show(set(ALL_METRICS_IDS)) if selection.all_metrics else (),
        color=True,
        thresholds=cfg.thresholds,
        time_weighted=folded,
        plot_avgeff=plot_avgeff,
        sections=cfg.report.sections if sections is None else sections,
        cgroup_specs=list(cfg.metrics.host_extended if selection.all_metrics
                          else cfg.metrics.host_summary),
        worst_jobs=cfg.defaults.worst_jobs,
        long_running=parse_duration(cfg.defaults.long_running))


def _timeout(selection, cfg) -> float | None:
    """The limit on each Slurm call: the flag, else [defaults] timeout; 0 sets none.

    Prometheus calls keep [defaults] timeout when this is None, as the client resolves it.
    """
    value = selection.timeout if selection.timeout is not None else cfg.defaults.timeout
    return value if value and value > 0 else None


def _averaged(request, cfg, selection, timeout):
    from sgpu.scope import rows as _rows
    from sgpu.scope import select as _select
    from sgpu.scope.models import JOB_LEVEL
    from sgpu.scope.report import SummaryRenderer

    specs = list(cfg.metrics.extended if selection.all_metrics else cfg.metrics.summary)
    host = list(cfg.metrics.host_extended if selection.all_metrics
                else cfg.metrics.host_summary)
    resolved = _select.resolve(request, cfg, timeout, selection.workers,
                              specs, host_specs=host)
    if resolved is None:
        return "", [], 0
    out: list = []
    for chunk_ids, records, dcgm_data in resolved.chunks:
        out.extend(_rows.build_rows(chunk_ids, records, dcgm_data, JOB_LEVEL))
    if not out:
        return "", resolved.context, 0
    options = _render_options(cfg, selection, resolved.folded)
    _sections, _plot, footer_only = SHOW_GATES[selection.show]
    buf = io.StringIO()
    renderer = SummaryRenderer([], options, buf, specs=specs, footer_only=footer_only)
    renderer.add(out)
    renderer.finish()
    return buf.getvalue(), resolved.context, len(out)


def _series(request, cfg, selection, slice_, timeout):
    from sgpu.scope.report import RenderOptions
    from sgpu.scope.select import emit_timeseries

    specs = list(cfg.metrics.extended if selection.all_metrics else cfg.metrics.timeseries)
    cgroup = list(cfg.metrics.host_extended if selection.all_metrics
                  else cfg.metrics.host_timeseries)
    options = RenderOptions(
        view="all",
        csv=True,
        header=True,
        combined=True,
        cgroup_specs=cgroup,
        thresholds=getattr(cfg, "timeslice_thresholds", None),
        color=False,
    )
    buf = io.StringIO()
    runtimes = emit_timeseries(request, cfg, timeout, selection.workers,
                               specs, selection.step, options, out=buf)
    text = buf.getvalue()
    if not text.strip():
        return [], [], []
    return _read_csv(text, slice_, runtimes, int(time.time()))


def _job_spans(rows: list[dict], runtimes, now: int | None) -> dict[str, tuple[int, int]]:
    """Each job's run as (start, end), which every one of its cards is sliced against.

    The scheduler's start and end are used where it gave them, and a job still running ends
    at ``now``. Only a bound it did not give falls back to the job's own samples, taken across
    all of its cards.
    """
    stamps: dict[str, list[int]] = {}
    for row in rows:
        stamp = _int(row.get("EPOCH"))
        if stamp is not None:
            stamps.setdefault(row.get("JOBID", ""), []).append(stamp)
    spans = {}
    for jobid, seen in stamps.items():
        runtime = runtimes.get(jobid)
        start = runtime.start if runtime is not None else None
        end = runtime.end if runtime is not None else None
        if end is None and runtime is not None and runtime.unfinished:
            end = now
        start = min(seen) if start is None else start
        end = max(seen) if end is None else end
        spans[jobid] = (start, max(start, end))
    return spans


def _read_csv(text: str, slice_: _window.Slice, runtimes=None, now: int | None = None):
    """The series and rows of the combined CSV ``text`` that ``slice_`` keeps.

    The slice is measured from each job's start and end in ``runtimes``, by job id, so a card
    whose samples begin late or stop early is cut at the same moments as the job's others.
    """
    from sgpu.scope.plot import parse_csv

    try:
        columns, rows = parse_csv(io.StringIO(text))
    except Exception:
        return [], [], []
    if "EPOCH" not in columns:
        return [], [], []
    metrics = [c for c in columns if c not in SERIES_IDENTITY]

    buckets: dict[tuple[str, str, str, str], list[dict]] = {}
    for row in rows:
        key = (row.get("JOBID", ""), row.get("NODE", ""), row.get("GPU", ""),
               row.get("MODEL", ""))
        buckets.setdefault(key, []).append(row)

    series: list[Series] = []
    kept_rows: list[dict] = []
    spans = _job_spans(rows, runtimes or {}, now)
    for (jobid, node, gpu, model), unit_rows in buckets.items():
        span = spans.get(jobid)
        if span is None:
            continue
        low, high = (None, None) if slice_.whole else slice_.bounds(*span)
        kept = [r for r in unit_rows if _within(_int(r.get("EPOCH")), low, high)]
        if not kept:
            continue
        kept_rows.extend(kept)
        stamps = [_int(r.get("EPOCH")) or 0 for r in kept]
        for metric in metrics:
            series.append(Series(jobid=jobid, node=node, gpu=gpu, model=model, metric=metric,
                                 stamps=stamps,
                                 values=[_float(r.get(metric)) for r in kept]))
    return series, kept_rows, columns


def _stats(rows: list[dict], columns: list[str], cfg, selection) -> str:
    from sgpu.scope.plot import metric_cols
    from sgpu.scope.report import RenderOptions, timeseries_stats

    if not rows:
        return ""
    metrics = metric_cols(columns)
    if not metrics:
        return ""
    options = RenderOptions(
        view="all", csv=False, header=True, color=True,
        thresholds=getattr(cfg, "timeslice_thresholds", None))
    buf = io.StringIO()
    for level in STATS_LEVELS:
        heading = STATS_HEADINGS[level]
        print("%s\n%s" % (heading, "-" * len(heading)), file=buf)
        timeseries_stats(rows, metrics, options, out=buf, level=level)
        print("", file=buf)
    return buf.getvalue()


STATS_LEVELS = ("gpu", "node")

STATS_HEADINGS = {"gpu": "Per GPU", "node": "Per node"}


_float = _csvtable.number


def _within(stamp: int | None, low: int | None, high: int | None) -> bool:
    if stamp is None:
        return False
    return (low is None or low <= stamp) and (high is None or stamp <= high)


def _int(text: str) -> int | None:
    return _epoch.seconds(text)


def measure(selection, config_path: str | None = None) -> Measurement:
    from sgpu.scope import config as _config
    from sgpu.scope import sources
    from sgpu.scope.report import store_note as _store_note
    from sgpu.scope.slurm import SCOPE_HINTS, hints_for

    cfg = _config.load_config(config_path)
    slice_ = _window.parse(selection.ts)
    request = _request(selection, cfg)
    timeout = _timeout(selection, cfg)
    sources.reset_tally()

    averaged_text = ""
    averaged_jobs = 0
    context: list[tuple[str, str]] = []
    series: list[Series] = []
    stats_text = ""
    with hints_for(SCOPE_HINTS):
        if selection.data in ("averaged", "full"):
            averaged_text, context, averaged_jobs = _averaged(request, cfg, selection, timeout)
        if selection.data in ("series", "full"):
            series, rows, columns = _series(request, cfg, selection, slice_, timeout)
            stats_text = _stats(rows, columns, cfg, selection)

    served, live = sources.tally()
    note = (_store_note(served, live, sources.served_from() or cfg.store.path,
                        sources.why()) if (served or live) else "")
    return Measurement(
        averaged_text=averaged_text, averaged_jobs=averaged_jobs,
        series=series, stats_text=stats_text,
        palette=tuple(getattr(getattr(cfg, "plot", None), "palette", ()) or ()),
        context=context,
        source_note=_source_line(context),
        store_note=note,
        slice_note=_window.describe(slice_),
        fetched_at=int(time.time()))


def _source_line(context: Sequence[tuple[str, str]]) -> str:
    for label, value in context or ():
        if str(label).strip().rstrip(":").lower() == "source":
            return str(value)
    return ""
