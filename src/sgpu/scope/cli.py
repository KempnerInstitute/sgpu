import contextlib
import dataclasses
import io
import json
import math
import os
import re
import sys
import textwrap
import time
import types

import click
import typer
from typer.core import TyperCommand, TyperGroup

from sgpu import _cliutil, _epoch

from . import config, dcgm, jsonout, limits, plot, policy, probe, report, rows
from .errors import ScopeError
from .job_eff import CATEGORY_WORDS
from .models import GPU_LEVEL, JOB_LEVEL, NODE_LEVEL
from .report import (
    ALL_METRICS_IDS,
    SHOW_ALL,
    SHOW_KEYWORDS,
    DetailRenderer,
    RenderOptions,
    SummaryRenderer,
    describe,
    describe_dcgm,
    resolve_show,
    timeseries_eff,
    timeseries_stats,
    verify_report,
)
from .report import (
    elapsed_note as report_elapsed_note,
)
from .report import (
    store_note as report_store_note,
)
from .running import format_duration, parse_duration
from .select import FINISHED, JOBIDS, RUNNING, Request, emit_timeseries, resolve
from .slurm import SCOPE_HINTS, default_user, hints_for

MODES = (RUNNING, FINISHED)
UTILITIES = ("plot", "describe", "config", "probe")

_JOBID_IGNORES = (
    ("-D/--days", "days"), ("-N/--lastn", "lastn"),
    ("-S/--starttime", "starttime"), ("-E/--endtime", "endtime"),
    ("-p/--partition", "partition"), ("-u/--user", "user"),
    ("-a/--all-users", "all_users"), ("-A/--account", "account"),
    ("-t/--state", "state"),
    ("--min-elapsed", "min_elapsed"),
)

RETIRED = {
    "doctor": "probe",
    "summary": "the default (sgpu scope finished ...)",
    "detail": "--per-gpu",
    "dcgm": "--all-metrics",
    "live": "running",
}

RETIRED_FLAGS = {
    "--dcgm": "--all-metrics (or --gpu-source dcgm to pick the source)",
    "--ext": "--all-metrics",
    "--no-blob": "--no-jobstats",
    "--stats-per-node": "--stats node",
    "--stats-per-job": "--stats job",
    "--all-categories": "--eff all",
    "--avg": "--runtime-avg",
    "--validate": "--gpu-source nvml against --gpu-source dcgm, and --verify's SWING "
                  "column to see whether either mean is reproducible",
}

_WINDOW_FLAGS = ("-D", "--days", "-N", "--lastn", "-S", "--starttime",
                 "-E", "--endtime", "-t", "--state")

AXES = ("which jobs", "granularity", "columns", "when", "output")

_DESC = (
    "Slurm job efficiency and GPU utilization reporting.\n"
    "\n"
    "  sgpu scope [running|finished|JOBID...]\n"
    "             %s\n"
    "\n"
    "One row per job by default, for the jobs running right now."
    % " ".join("[%s]" % axis for axis in AXES))

_EPILOG = (
    "examples:\n"
    "  sgpu scope                             your running jobs\n"
    "  sgpu scope -j <jobid>                  one job, running or finished\n"
    "  sgpu scope -p <partition>              your jobs on one partition\n"
    "  sgpu scope finished -D 2               your last 2 days\n"
    "  sgpu scope finished -S 2026-08-01      from an explicit start date\n"
    "  sgpu scope -j <jobid> --plot_ts        chart its series, one panel per metric\n"
    "  sgpu scope -j <jobid> --plot_ts_overlay  the same series overlaid, one panel per GPU\n"
    "\n"
    "Flags and JOBIDs may be given in any order.")

_TOP_EPILOG = (
    _EPILOG + "\n"
    "\n"
    "Flags live under the command, grouped by axis under a mode:\n"
    "  sgpu scope probe -h          check what this cluster exposes before reporting on it\n"
    "  sgpu scope finished -h       the flags for a report over a past window\n"
    "  sgpu scope <anything> -h     narrowed to what that command can use")


@dataclasses.dataclass(frozen=True)
class ReportOptions:
    """Every reporting flag. Field names match the Click parameter names."""

    mode: str = RUNNING
    explicit_mode: bool = False
    jobids: tuple[str, ...] = ()
    jobids_opt: tuple[str, ...] | None = None
    start: str | None = None
    days: int | None = None
    lastn: int | None = None
    starttime: str | None = None
    endtime: str | None = None
    min_elapsed: str | None = None
    partition: str | None = None
    user: str | None = None
    all_users: bool = False
    account: str | None = None
    state: str | None = None
    category: str | None = None
    per_job: bool = False
    per_node: bool = False
    per_gpu: bool = False
    verify: object = False
    ts: object = False
    plot_ts: object = False
    plot_ts_overlay: object = False
    verify_full: bool = False
    stats: str | None = None
    eff: object = False
    nodename: str | None = None
    gpuid: str | None = None
    view: str | None = None
    gpu_source: str | None = None
    all_metrics: bool = False
    no_jobstats: bool = False
    no_store: bool = False
    requery_empty: bool = False
    show: str | None = None
    no_dcgm: bool = False
    runtime_avg: bool = False
    instant: bool = False
    step: int | None = None
    no_plot: bool = False
    explain: bool = False
    group: bool = False
    header: bool = True
    csv: bool = False
    json: bool = False
    argv: tuple[str, ...] = ()
    no_color: bool = False
    timeout: float | None = None
    max_time: str | None = None
    workers: int | None = None
    config_path: str | None = None


def normalize(opts: "ReportOptions") -> "ReportOptions":
    """Fold ``--plot_ts_overlay``, reclaim a JOBID, then apply the ``--ts`` implication, in that order."""
    if opts.plot_ts_overlay is not False:
        opts = dataclasses.replace(opts, plot_ts=opts.plot_ts_overlay)
    opts = reclaim_jobid_after_ts(opts)
    if opts.plot_ts:
        if opts.csv:
            raise ScopeError("%s draws a chart; drop --csv, or drop %s to keep the CSV"
                             % (_plot_flag(opts), _plot_flag(opts)))
        opts = dataclasses.replace(opts, ts=True)
    return opts


def _selects_a_window(argv) -> bool:
    """Whether these arguments name a past window, i.e. imply sacct."""
    return any(arg.split("=")[0] in _WINDOW_FLAGS for arg in argv)


def default_mode(argv) -> str:
    """A past-window flag means ``finished``, else ``running``.

    Keyed on flag names: option values look like JOBIDs.
    """
    return FINISHED if _selects_a_window(argv) else RUNNING


def mode_was_explicit(argv) -> bool:
    """Whether the user named the mode. Changes how explicit JOBIDs are read."""
    return bool(argv) and argv[0] in MODES


def _was_given(args, dest: str) -> bool:
    """Whether ``dest`` carries a value the user supplied, rather than its default."""
    value = getattr(args, dest, None)
    return value is not None and value is not False and value != ""


_GRANULARITY = ("per_job", "per_node", "per_gpu", "verify", "ts", "plot_ts",
                "plot_ts_overlay")

_EXCLUSIVE = (_GRANULARITY, ("runtime_avg", "instant"), ("cpu", "gpu"),
              ("all_users", "user"), ("no_dcgm", "no_jobstats"),
              ("days", "lastn"), ("days", "starttime"), ("days", "endtime"))


def _inert_dests(args) -> set:
    """The options this invocation would reject or silently ignore.

    ``cpu`` and ``gpu`` stand for the two views, which share the ``view`` dest.
    """
    jobids = bool(args.jobids or args.jobids_opt)
    named_running = args.mode == RUNNING and args.explicit_mode
    running = named_running or (args.mode == RUNNING and not jobids)
    plot = bool(args.plot_ts or args.plot_ts_overlay)
    series = bool(args.ts) or plot
    typed = {dest for group in _EXCLUSIVE for dest in group if _was_given(args, dest)}
    typed.update({args.view} & {"cpu", "gpu"})
    hide = set()
    if named_running or len(args.jobids) + len(args.jobids_opt or ()) != 1:
        hide.add("start")
    for group in _EXCLUSIVE:
        if typed.intersection(group):
            hide.update(set(group) - typed)
    if jobids:
        hide.update(dest for _, dest in _JOBID_IGNORES)
    if named_running or (not jobids and (args.runtime_avg or args.instant)):
        hide.update(dest for _, _, dest in _FINISHED_ONLY)
        hide.add("state")
    if running:
        hide.add("no_dcgm")
    elif not jobids:
        hide.update(("runtime_avg", "instant"))
    if named_running or not jobids:
        hide.add("verify")
    if not args.verify:
        hide.add("verify_full")
    if series or args.verify:
        hide.update(("no_dcgm", "no_plot"))
    if args.no_dcgm:
        hide.update(("ts", "plot_ts", "plot_ts_overlay", "verify"))
    if plot or not args.ts:
        hide.update(("stats", "eff"))
    if (plot or args.ts) and not args.eff:
        hide.add("category")
    plain = args.ts and not (plot or args.stats or args.eff)
    if plot or plain:
        hide.add("csv")
    if args.csv or args.verify or plain:
        hide.add("no_color")
    if args.csv:
        hide.update(("plot_ts", "plot_ts_overlay", "no_plot"))
    hide.update(dest for dest, _flag, _why in _dropped(args))
    if "csv" in hide or args.csv or plot or (args.ts and not args.stats) or args.group or args.eff:
        hide.add("json")
    if args.json:
        hide.update(("csv", "plot_ts", "plot_ts_overlay", "eff", "verify_full",
                     "group", "header", "no_color"))
        if not args.stats:
            hide.add("ts")
    return hide


def _dropped(args) -> list[tuple[str, str, str]]:
    """``(dest, flag, why)`` for each option this invocation takes and then leaves unused.

    The help hides each one and the run names it on standard error.
    """
    series = bool(args.ts or args.plot_ts or args.plot_ts_overlay)
    table = not (series or args.verify)
    summary = table and not (args.per_node or args.per_gpu)
    running = args.mode == RUNNING and (args.explicit_mode
                                        or not (args.jobids or args.jobids_opt))
    out = []
    if running:
        out += [(dest, flag, "a running job is never read from the archive")
                for dest, flag in (("no_store", "--no-store"),
                                   ("requery_empty", "--requery-empty"))]
    if running or not table:
        out.append(("no_jobstats", "--no-jobstats",
                    "only a finished-job table reads the stored jobstats summary"))
    if not table:
        out += [(dest, flag, "a series keeps every scrape, not one figure per job")
                for dest, flag in (("runtime_avg", "--runtime-avg"), ("instant", "--instant"))]
    if table:
        out.append(("step", "--step", "only a series is sampled at a step"))
    else:
        out.append(("show", "--show", "a series or a verdict has no identity columns"))
    if args.csv or args.json or not summary:
        out.append(("explain", "--explain",
                    "the full legend is printed under the summary table only"))
    unpooled = _why_not_pooled(args, summary)
    if unpooled:
        out.append(("group", "--group", unpooled))
    if args.view == "cpu":
        out.append(("gpu_source", "--gpu-source", "--cpu shows no GPU column"))
    if args.per_node or args.per_gpu or args.verify or args.plot_ts or args.plot_ts_overlay:
        out.append(("category", "--category",
                    "only the per-job table and --ts --eff are filtered by category"))
    if running or not table:
        out.append(("max_time", "--max-time",
                    "only a table of finished or named jobs stops early at the limit"))
    return out


def _why_not_pooled(args, summary: bool) -> str:
    """Why ``--group`` would leave the per-job rows as they are, or ""."""
    if args.jobids or args.jobids_opt:
        return "job IDs are never pooled"
    if not summary:
        return "only the per-job table is pooled"
    if args.csv:
        return "--csv writes the per-job rows"
    if not _group_keys(args):
        return "the other flags already pin every key it pools by"
    return ""


def _note_dropped(args) -> None:
    for dest, flag, why in _dropped(args):
        if _was_given(args, dest):
            print("note: %s; ignoring %s" % (why, flag), file=sys.stderr)


def _comma_words(value: str | None) -> list[str]:
    return [word.strip().lower() for word in (value or "").split(",") if word.strip()]


def _categories(value: str | None) -> frozenset[str]:
    """The tier labels that ``--category`` names, refusing a word it does not know."""
    words = _comma_words(value)
    unknown = [word for word in words if word not in CATEGORY_WORDS]
    if unknown:
        raise ScopeError("--category has no %s; it takes %s"
                         % (", ".join(sorted(set(unknown))), ", ".join(CATEGORY_WORDS)))
    return frozenset(label for word in words for label in CATEGORY_WORDS[word])


_HELP_SPLIT = "\x00"


def resolve_argv(argv):
    """Normalize ``argv`` to ``[mode, ...]``, inserting the inferred mode word."""
    if not argv:
        return [RUNNING]
    first = argv[0]
    if first in ("-h", "--help", "--version") or first in MODES or first in UTILITIES:
        return list(argv)
    return [default_mode(argv)] + list(argv)


def _apply_config(args) -> config.Config:
    path = getattr(args, "config_path", None)
    source = getattr(args, "gpu_source", None)
    if path or source:
        config.set_config(config.load_config(path=path, gpu_source=source))
    cfg = config.get_config()
    report.set_palette(cfg.palette)
    return cfg


def _timeout(args, cfg: config.Config):
    if args.timeout is not None and not math.isfinite(args.timeout):
        raise ScopeError("--timeout must be a finite number of seconds, not %s; 0 removes the "
                         "limit on the Slurm commands" % args.timeout)
    if args.timeout is not None and args.timeout < 0:
        raise ScopeError("--timeout cannot be negative; 0 removes the limit on the Slurm "
                         "commands")
    value = args.timeout if args.timeout is not None else cfg.defaults.timeout
    return value if value and value > 0 else None


def _check_step(args) -> None:
    if args.step is not None and args.step < 0:
        raise ScopeError("--step cannot be negative; 0, like leaving it out, lets sgpu scope "
                         "choose the step")


def _workers(args, cfg: config.Config) -> int:
    value = args.workers if args.workers is not None else cfg.defaults.workers
    if value < 1:
        raise ScopeError("--workers must be a positive integer")
    return value


_FINISHED_ONLY = (("-D/--days", "-D", "days"), ("-N/--lastn", "-N", "lastn"),
                  ("-S/--starttime", "-S", "starttime"),
                  ("-E/--endtime", "-E", "endtime"))


def _show_ids(value: str | None) -> tuple[str, ...]:
    """``--show``'s comma list, validated against the render layer's vocabulary.

    Named back rather than silently dropped: a typo'd column is one the reader then
    goes looking for in the output, and "--show has no acount" beats a table that
    quietly lacks one. The same choice ``[metrics]`` makes about its unknown keys.
    """
    if not value:
        return ()
    wanted = _comma_words(value)
    known = set(SHOW_KEYWORDS) | {SHOW_ALL}
    unknown = [word for word in wanted if word not in known]
    if unknown:
        raise ScopeError(
            "--show has no %s; it takes %s, or '%s' for all of them but name"
            % (", ".join(sorted(set(unknown))), ", ".join(SHOW_KEYWORDS),
               SHOW_ALL))
    return resolve_show(wanted)


def _min_elapsed(args, cfg: config.Config, mode: str = RUNNING) -> int:
    """The runtime floor in seconds: the flag if given, else the configured default for the mode."""
    if args.jobids or args.jobids_opt:
        return 0
    if args.min_elapsed is not None:
        return parse_duration(args.min_elapsed)
    value, key = cfg.defaults.min_elapsed_for(mode)
    try:
        return parse_duration(value)
    except ScopeError as exc:
        raise ScopeError("[defaults] %s in the config file is invalid: %s" % (key, exc))


def _max_time(args, cfg: config.Config) -> int:
    """The limit on the whole report in seconds, 0 for none: the flag if given, else the config."""
    if args.max_time is not None:
        return parse_duration(args.max_time)
    try:
        return parse_duration(cfg.defaults.max_time)
    except ScopeError as exc:
        raise ScopeError("[defaults] max_time in the config file is invalid: %s" % exc)


def build_request(args, cfg: config.Config | None = None) -> Request:
    """Validate the flag combination and build the :class:`Request`."""
    cfg = cfg or config.get_config()
    jobids = list(args.jobids) + list(args.jobids_opt or [])
    retired = [j for j in jobids if str(j) in RETIRED]
    if retired:
        first = str(retired[0])
        raise ScopeError(
            "'%s' was renamed; use '%s'" % (first, RETIRED[first]) if first == "doctor"
            else "'%s' is no longer a subcommand; use %s" % (first, RETIRED[first]))
    listy = [j for j in jobids if "," in str(j)]
    if listy:
        hint = (" Did you mean --gpuid %s? --gpu selects the GPU columns and takes no"
                " value." % listy[0]) if args.view == "gpu" else ""
        raise ScopeError("%s is not a job ID: job IDs have no commas.%s"
                            % (", ".join(repr(j) for j in listy), hint))
    running_ids = jobids and args.mode == RUNNING and args.explicit_mode
    mode = args.mode if (running_ids or not jobids) else JOBIDS

    bound = None
    if args.start is not None:
        if mode != JOBIDS or len(jobids) != 1:
            raise ScopeError("--start picks one job of a job ID, so it needs exactly one job ID and no "
                             "'running'")
        bound = _epoch.utc_bound(args.start)
        if bound is None:
            raise ScopeError(
                "--start takes a UTC instant (e.g. 2026-03-04T15:00:00Z) or a date "
                "(e.g. 2026-03-04); got %s" % _cliutil.shown(args.start))

    if mode == RUNNING:
        for flag, short, attr in _FINISHED_ONLY:
            if getattr(args, attr, None) is not None:
                raise ScopeError(
                    "%s selects a past window, which does not apply to running jobs.\n"
                    "Use 'sgpu scope finished %s ...', or drop the flag." % (flag, short))
        if args.state is not None:
            raise ScopeError("-t/--state does not apply to running jobs (all are RUNNING)")
    elif (args.runtime_avg or args.instant) and mode != JOBIDS:
        flag = "--runtime-avg" if args.runtime_avg else "--instant"
        raise ScopeError(
            "%s applies to running jobs only; a finished job's metrics are always "
            "averaged over its runtime, there being no newer scrape to read." % flag)

    if args.days is not None:
        if args.days <= 0:
            raise ScopeError("-D/--days must be a positive integer")
        if args.lastn is not None:
            raise ScopeError("-D/--days cannot be combined with -N/--lastn")
        if args.starttime or args.endtime:
            raise ScopeError("-D/--days sets the window; do not also pass -S/-E")
    if args.lastn is not None and args.lastn <= 0:
        raise ScopeError("-N/--lastn must be a positive integer")
    if args.all_users and args.user:
        raise ScopeError("-a/--all-users and -u/--user are mutually exclusive")
    if args.no_dcgm and args.no_jobstats:
        raise ScopeError(
            "--no-dcgm and --no-jobstats are opposites: --no-jobstats reads every metric\n"
            "from Prometheus, --no-dcgm reads none from it. Together they leave nothing\n"
            "to report. Pick the one you meant.")
    if args.no_dcgm and mode == RUNNING:
        raise ScopeError(
            "--no-dcgm reads nothing from Prometheus, and a running job has no stored\n"
            "jobstats summary until it ends, so every figure for it comes from Prometheus.\n"
            "Use --no-dcgm with finished jobs ('sgpu scope finished --no-dcgm'), or drop it.")
    if args.no_dcgm and (args.ts or args.verify):
        raise ScopeError(
            "--no-dcgm reads nothing from Prometheus, and %s reads a per-scrape series.\n"
            "Drop --no-dcgm; --cpu narrows the series to the host columns."
            % ("--verify" if args.verify else _plot_flag(args) if args.plot_ts else "--ts"))

    if jobids:
        ignored = [name for name, dest in _JOBID_IGNORES if _was_given(args, dest)]
        if ignored:
            print("sgpu scope: note: explicit JOBIDs given; ignoring %s" % ", ".join(ignored),
                  file=sys.stderr)

    user = None
    if not jobids and not args.all_users:
        user = args.user or default_user()
        if not user:
            raise ScopeError("could not determine the current user from $USER; "
                                "pass -u/--user or -a/--all-users")

    days = args.days
    if mode == FINISHED and days is None and args.lastn is None \
            and not args.starttime and not args.endtime:
        days = cfg.defaults.days

    return Request(
        mode=mode, jobids=jobids, start=bound,
        days=days, lastn=args.lastn, starttime=args.starttime, endtime=args.endtime,
        state=args.state or cfg.defaults.state, user=user, all_users=args.all_users,
        account=args.account, partition=args.partition,
        min_elapsed=_min_elapsed(args, cfg, mode),
        average=not args.instant,
        no_jobstats=args.no_jobstats,
        no_dcgm=args.no_dcgm,
        no_store=args.no_store,
        requery_empty=args.requery_empty,
    )


def _want_color(args) -> bool:
    """Tint only a terminal table. $NO_COLOR, --csv and --no-color win; $FORCE_COLOR forces it."""
    if args.csv or args.no_color or os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


_JOBID_RE = re.compile(r"^\d+([_.]\w+)*$", re.ASCII)


def _plot_flag(args) -> str:
    """Which chart flag the user typed. handle_report folds the overlay into plot_ts."""
    return ("--plot_ts_overlay" if args.plot_ts_overlay is not False
            else "--plot_ts")


def _ts_value(args) -> tuple[str, object]:
    """``(flag, value)`` for the --ts family. The overlay is checked first: it is also in plot_ts."""
    if args.plot_ts_overlay not in (None, False, True):
        return "--plot_ts_overlay", args.plot_ts_overlay
    if args.plot_ts not in (None, False, True):
        return "--plot_ts", args.plot_ts
    if args.verify not in (None, False, True):
        return "--verify", args.verify
    return "--ts", args.ts


def reclaim_jobid_after_ts(args: "ReportOptions") -> "ReportOptions":
    """A JOBID after ``--ts`` is still a JOBID: a window always has a unit, a job ID never does."""
    flag, value = _ts_value(args)
    if value in (None, False, True) or not _JOBID_RE.match(str(value)):
        return args
    changes = {"jobids": tuple(args.jobids) + (str(value),)}
    for dest in {"--ts": ["ts"], "--plot_ts": ["plot_ts"],
                 "--verify": ["verify"],
                 "--plot_ts_overlay": ["plot_ts", "plot_ts_overlay"]}[flag]:
        changes[dest] = True
    print("sgpu scope: note: read %r after %s as a job ID; a window needs a unit, "
          "e.g. %s 60m" % (str(value), flag, flag), file=sys.stderr)
    return dataclasses.replace(args, **changes)


def _ts_window(args, cfg: config.Config | None = None) -> int | None:
    """Window in seconds, or ``None`` for the whole run. --eff and --verify default to verdict_window."""
    flag, value = _ts_value(args)
    if value in (None, False, True):
        if not (args.verify or args.eff):
            return None
        window = (cfg.defaults.verdict_window if cfg is not None
                  else config.DEFAULT_VERDICT_WINDOW)
        return parse_duration(window)
    try:
        return parse_duration(value)
    except ScopeError:
        raise ScopeError(
            "%s takes a duration with a unit, e.g. %s 1h or %s 90m (got %r)"
            % (flag, flag, flag, value))


def _emitted_series(text: str):
    """``(columns, rows)`` from an emitted series, or ``None`` when it is empty."""
    columns, rows = plot.parse_csv(io.StringIO(text))
    return (columns, rows) if rows else None


def _eff_timeseries(text: str, options, level: str, show_all: bool,
                    runtimes=None, failed=None) -> None:
    """Categories of the series; ``failed`` gives, by job and header, why a query failed."""
    found = _emitted_series(text)
    if found:
        timeseries_eff(found[1], found[0], options, level=level, show_all=show_all,
                       runtimes=runtimes, failed=failed)


def _verify_series(text: str, options, cfg, window_end=None, runtimes=None,
                   failed=None, argv=(), warnings=None) -> None:
    """Verdict on the series. ``runtimes`` lets a job younger than its window be refused, and
    ``failed``, by job and header, withholds a verdict that reads a metric whose query failed."""
    found = _emitted_series(text)
    if found or failed or options.json:
        from .sources import via as served_via
        columns, rows = found or ([], [])
        if options.json:
            lost = {header: why for job in (failed or {}).values() for header, why in job.items()}
            data = policy.verify_figures(
                rows, plot.metric_cols(columns), options, cfg.report.verify_windows,
                window_end, runtimes, served_via(), failed=lost)
            verdict = None if data is None else policy.job_verdict(data)
            if data is None:
                print("no samples to verify" + "".join("; %s" % why for why in lost.values()),
                      file=sys.stderr)
            _write_json(jsonout.verify_document(data, verdict, argv,
                                               warnings if warnings is not None else []))
            return
        verify_report(rows, plot.metric_cols(columns), options,
                      windows=cfg.report.verify_windows, window_end=window_end,
                      runtimes=runtimes, via=served_via(), failed=failed)


def _stats_timeseries(text: str, options, level: str, argv=(), warnings=None) -> None:
    found = _emitted_series(text)
    if options.json:
        columns, rows = found or ([], [])
        lead, table = report.timeseries_stats_table(rows, plot.metric_cols(columns), level)
        if not table:
            print("No samples to summarize.", file=sys.stderr)
        _write_json(jsonout.stats_document(lead, table, argv,
                                          warnings if warnings is not None else []))
        return
    if found:
        timeseries_stats(found[1], plot.metric_cols(found[0]), options, level=level)


def _plot_timeseries(text: str, args, window: int | None = None) -> None:
    """Chart the series ``--plot_ts`` emitted.

    ``window`` is the span collected, so the title matches the data.
    """
    found = _emitted_series(text)
    if not found:
        return
    rows = found[1]
    jobids = sorted({r.get("JOBID") for r in rows if r.get("JOBID")})
    if len(jobids) > 1:
        raise ScopeError(
            "%s charts one job; this selection has %d (%s%s). Pick one with -j JOBID."
            % (_plot_flag(args), len(jobids), ", ".join(jobids[:4]),
               ", ..." if len(jobids) > 4 else ""))
    overlay = args.plot_ts_overlay is not False
    nodes = sorted({r.get("NODE") for r in rows if r.get("NODE")})
    if len(nodes) > 1 and not overlay:
        raise ScopeError(
            "--plot_ts charts one node; this job ran on %d: %s. Add --nodename=NODE,"
            " or use --plot_ts_overlay for a row per node."
            % (len(nodes), ", ".join(nodes)))
    where = nodes[0] if len(nodes) == 1 else ("%d nodes" % len(nodes) if nodes else "?")
    print("job %s  %s%s" % (jobids[0], where,
                            "  last %s" % format_duration(window) if window else ""))
    plot.run(plot.default_args(kind="line", by="gpu" if overlay else "metric",
                               columns=True, no_color=args.no_color, all_=True),
             fobj=io.StringIO(text))


class _JsonConflict(ScopeError):
    exit_code = 2


class _StderrTee:
    def __init__(self, stream, warnings):
        self.stream = stream
        self.warnings = warnings
        self.pending = ""

    def write(self, text):
        result = self.stream.write(text)
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            self.warnings.append(line)
        return result

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _write_json(doc) -> None:
    if isinstance(sys.stderr, _StderrTee) and sys.stderr.pending:
        doc["warnings"].append(sys.stderr.pending)
        sys.stderr.pending = ""
    json.dump(doc, sys.stdout, allow_nan=False)
    sys.stdout.write("\n")


def handle_report(args) -> None:
    """Run the report; with --json, refuse other output modes and tee stderr into the warnings."""
    if not args.json:
        _handle_report(args)
        return
    warnings = []
    stderr = sys.stderr
    tee = _StderrTee(stderr, warnings)
    sys.stderr = tee
    try:
        if _was_given(args, "verify_full"):
            raise _JsonConflict("the JSON document already holds every figure of the verdict; drop --full")
        for dest in ("csv", "plot_ts", "plot_ts_overlay", "eff", "group", "ts"):
            if dest == "ts" and args.stats:
                continue
            if _was_given(args, dest):
                flag = "--" + dest.replace("_", "-")
                raise _JsonConflict("--json cannot be combined with %s; drop %s for JSON, "
                                    "or drop --json" % (flag, flag))
        _handle_report(args, warnings)
    finally:
        sys.stderr = stderr


def _handle_report(args, warnings=None) -> None:
    """Select jobs, then render at the chosen granularity."""
    args = normalize(args)
    cfg = _apply_config(args)
    request = build_request(args, cfg)
    timeout = _timeout(args, cfg)
    workers = _workers(args, cfg)
    _check_step(args)

    if args.eff and not args.ts:
        raise ScopeError("--eff sorts a time series into efficiency categories; add "
                            "--ts (optionally with a window, e.g. --ts 10m)")
    if args.eff not in (False, True, "all"):
        raise ScopeError("--eff takes no value, or 'all' to list the "
                            "'good' jobs too; got %r" % (args.eff,))
    if args.stats and not args.ts:
        raise ScopeError("--stats summarizes a time series; add --ts (optionally with "
                            "a window, e.g. --ts 1h)")
    if args.verify_full and not args.verify:
        raise ScopeError("--full shows every metric --verify's verdict was taken over; "
                            "add --verify (optionally with a window, e.g. --verify 2h)")
    if args.stats and args.plot_ts:
        print("note: the chart already prints min/mean/max/last; ignoring --stats",
              file=sys.stderr)
    if args.eff and args.plot_ts:
        print("note: %s draws the series; ignoring --eff" % _plot_flag(args),
              file=sys.stderr)
    categories = _categories(args.category)
    if categories and args.ts and not (args.eff or args.plot_ts):
        raise ScopeError("--category filters a --ts series only with --eff; add --eff, "
                         "or drop --ts for the per-job table")
    if any(dest == "category" for dest, _flag, _why in _dropped(args)):
        categories = frozenset()
    _note_dropped(args)
    view = args.view or "all"
    show_dcgm = view in ("all", "gpu")
    specs = list(cfg.metrics.extended if args.all_metrics else cfg.metrics.summary)
    no_dcgm = args.no_dcgm
    if no_dcgm:
        specs = []
    show_ids = _show_ids(args.show)
    if args.all_metrics:
        show_ids = resolve_show(set(show_ids) | set(ALL_METRICS_IDS))
    ts_cpu_only = view == "cpu"
    ts_combined = view == "all" and not args.all_metrics
    if ts_cpu_only and not args.all_metrics:
        specs_for_ts = [s for s in specs if s.key not in dcgm.PEAK_OF]
    else:
        specs_for_ts = specs
    ts_specs = [] if no_dcgm else (specs_for_ts if ts_cpu_only else list(
        cfg.metrics.extended if args.all_metrics else cfg.metrics.timeseries))
    options = RenderOptions(
        view=view, show_dcgm=show_dcgm, csv=args.csv, json=args.json, header=args.header,
        show_ids=show_ids,
        plot_avgeff=not args.no_plot,
        nodename=args.nodename, gpu_ids=tuple(plot.gpu_list(args.gpuid)) if args.gpuid else (),
        window=_ts_window(args, cfg), verify_full=args.verify_full,
        color=_want_color(args), combined=ts_combined,
        worst_jobs=cfg.defaults.worst_jobs,
        long_running=parse_duration(cfg.defaults.long_running),
        sections=cfg.report.sections,
        legend=config.LEGEND_FULL if args.explain else cfg.report.legend,
        cgroup_specs=(list(cfg.metrics.host_extended if args.all_metrics
                           else cfg.metrics.host_timeseries if args.ts or args.verify
                           else cfg.metrics.host_summary)
                      if view in ("all", "cpu") else None),
        thresholds=(cfg.timeslice_thresholds if (args.ts or args.verify)
                    else cfg.thresholds),
        categories=categories)

    if args.verify:
        if request.mode != JOBIDS:
            raise ScopeError(
                "--verify checks the jobs you name; use -j JOBID (or give the IDs "
                "directly).\n"
                "It fetches every scrape of each job's series, which a window or "
                "partition selection should not do.")
        buffer = io.StringIO()
        failed: dict = {}
        with contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext():
            runtimes = emit_timeseries(request, cfg, timeout, workers, ts_specs, args.step,
                                       options, out=buffer, failed=failed)
        _verify_series(buffer.getvalue(), options, cfg, window_end=int(time.time()),
                       runtimes=runtimes, failed=failed, argv=args.argv, warnings=warnings)
        return

    if args.ts:
        if not (args.plot_ts or args.stats or args.eff):
            emit_timeseries(request, cfg, timeout, workers, ts_specs, args.step, options)
            return
        buffer = io.StringIO()
        failed = {}
        with contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext():
            runtimes = emit_timeseries(request, cfg, timeout, workers, ts_specs, args.step,
                                       options, out=buffer, failed=failed)
        if args.plot_ts:
            _plot_timeseries(buffer.getvalue(), args, options.window)
        elif args.eff:
            _eff_timeseries(buffer.getvalue(), options, args.stats or "job",
                            args.eff == "all", runtimes=runtimes, failed=failed)
        else:
            _stats_timeseries(buffer.getvalue(), options, args.stats, argv=args.argv, warnings=warnings)
        return

    dropped = {dest for dest, _flag, _why in _dropped(args)}
    max_time = 0 if "max_time" in dropped else _max_time(args, cfg)
    with limits.report_limits(max_time) as limit:
        with contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext():
            selected = resolve(request, cfg, timeout, workers, specs if show_dcgm else None,
                               nodename=args.nodename, gpu_ids=options.gpu_ids,
                               host_specs=options.cgroup_specs)
        if selected is None and args.json:
            selected = types.SimpleNamespace(context=[], chunks=[], folded=False, total=0)
        if selected is not None:
            _render_table(args, request, cfg, options, selected, specs, categories, limit,
                          warnings=warnings)
    if limit.stopped:
        if not args.json:
            print(_stopped_note(limit, args), file=sys.stderr)
        raise SystemExit(3)


def _render_table(args, request, cfg, options, selected, specs, categories, limit,
                  warnings=None) -> None:
    options = dataclasses.replace(
        options, time_weighted=selected.folded)
    buffer = io.StringIO() if options.json else None
    if options.json:
        options = dataclasses.replace(options, csv=True, header=True)
    level = (NODE_LEVEL if args.per_node else GPU_LEVEL if args.per_gpu else JOB_LEVEL)
    def provenance():
        return _store_line(cfg, options)
    def footer():
        return _floor_line(request, options,
                           left_out=getattr(renderer, "left_out", 0) + limit.not_measured)
    context = selected.context
    if categories and level == JOB_LEVEL:
        context = list(context) + [("Category", ", ".join(_comma_words(args.category)))]
    renderer = (SummaryRenderer(context, options, out=buffer, specs=specs,
                                group_by=_group_by(args), provenance=provenance,
                                footer=footer)
                if level == JOB_LEVEL
                else DetailRenderer(selected.context, options, out=buffer, level=level, specs=specs,
                                    total=selected.total, provenance=provenance,
                                    footer=footer))
    jobs = {}
    for chunk_ids, records, dcgm_data in selected.chunks:
        built = rows.build_rows(chunk_ids, records, dcgm_data, level)
        if options.json:
            jobs.update((job.jobid, job) for job in built)
        renderer.add(built)
    renderer.finish()
    if options.json:
        from .slurm import floor_tally
        missing_range = _stopped_note(limit, args) if limit.stopped else None
        if missing_range:
            print(missing_range, file=sys.stderr)
        excluded = {"runtime_floor": floor_tally()[1],
                    "category": renderer.left_out if level == JOB_LEVEL else 0,
                    "not_measured": limit.not_measured}
        doc = jsonout.table_document(
            buffer.getvalue(), jobs, getattr(renderer, "graded", {}), level, list(args.argv),
            excluded, limit.stopped, missing_range, warnings if warnings is not None else [])
        _write_json(doc)


def _day(stamp: str) -> str:
    return stamp[:10] if stamp.endswith("T00:00:00") else stamp


def _stopped_note(limit, args) -> str:
    """What --max-time left out of the report and what covers the rest, for standard error."""
    parts = []
    if limit.not_measured:
        parts.append("%d job(s) not measured" % limit.not_measured)
    if limit.unread_slices:
        parts.append("%d day(s) of the window not read" % limit.unread_slices)
    first = ("note: stopped at --max-time %s: %s, so this report covers part of the selection."
             % (format_duration(int(limit.seconds)), " and ".join(parts)))
    hints = []
    if limit.resume_from:
        option = "-S %s" % _day(limit.resume_from)
        if limit.window_end:
            option += " -E %s" % _day(limit.window_end)
        hints.append((option, "the days not covered; keep the other options"))
    if not args.no_dcgm:
        hints.append(("--no-dcgm", "jobstats columns only, no Prometheus; usually seconds"))
        hints.append(("--no-dcgm --csv",
                      "list the jobs first, then measure the ones you need: "
                      "sgpu scope JOBID ..."))
    if args.all_users:
        hints.append(("-u, -p or -A", "a user, partition or account instead of -a"))
    if args.jobids or args.jobids_opt:
        hints.append(("fewer job IDs", "split the list over several calls"))
    hints.append(("--max-time 2h", "more time; --max-time 0s sets no limit"))
    width = max(len(option) for option, _text in hints)
    return "\n".join([first, "  To cover the rest:"]
                     + ["    %-*s  %s" % (width, option, text) for option, text in hints])


GROUP_KEYS = {"account": ("partition", "user"), "user": ("partition",)}


def _group_by(args) -> tuple[str, ...]:
    """Keys to pool by, or () for the per-job table.

    Pooling is opt-in via --group; job IDs are never pooled.
    """
    if args.jobids or args.jobids_opt or not getattr(args, "group", False):
        return ()
    return _group_keys(args)


def _group_keys(args) -> tuple[str, ...]:
    """What ``--group`` pools by: ``-A`` by partition then user, else by partition, less what is pinned."""
    which = "account" if args.account else "user"
    pinned = {"partition"} if args.partition else set()
    if args.account and args.user:
        pinned.add("user")
    return tuple(k for k in GROUP_KEYS[which] if k not in pinned)


def _floor_line(request, options, left_out: int = 0) -> str:
    """What the runtime floor removed from this selection, or "". Evaluated after the chunks are drained."""
    if getattr(options, "csv", False):
        return ""
    from .slurm import floor_tally
    kept, dropped = floor_tally()
    return report_elapsed_note(request.min_elapsed, kept - left_out, dropped)


def _store_line(cfg, options) -> str:
    """The archive's share of the rendered report, or "". Called from finish(), once the tally is complete."""
    if getattr(options, "csv", False):
        return ""
    from . import sources
    served, live = sources.tally()
    if not (served or live):
        return ""
    return report_store_note(served, live,
                             sources.served_from() or cfg.store.path, sources.why())


def handle_plot(args) -> None:
    _apply_config(args)
    plot.run(args)


def handle_describe(args) -> None:
    cfg = _apply_config(args)
    if args.metrics or args.all_metrics:
        wide = cfg.metrics.extended
        describe_dcgm(list(wide if args.all_metrics else cfg.metrics.summary),
                      extended=wide)
    else:
        describe()


def _refuse_probe_conflicts(args) -> None:
    """Refuse a probe flag that the chosen check would otherwise ignore."""
    if args.init and args.full:
        raise ScopeError(
            "--full adds detail to --metrics and --coverage; --init writes the detected "
            "values only.\nEvery other setting, at its built-in default:\n"
            "  sgpu scope config --example")


def handle_probe(args) -> None:
    _refuse_probe_conflicts(args)
    if args.init:
        try:
            cfg = _apply_config(args)
        except ScopeError:
            env = {k: v for k, v in os.environ.items() if k != config.CONFIG_ENV}
            config.set_config(config.load_config(env=env))
            cfg = config.get_config()
    else:
        cfg = _apply_config(args)
    _reclaim_probe_target(args)
    status = probe.run(sys.stdout, cfg, args.config_path, cfg.defaults.timeout,
                        metrics=args.metrics is not None,
                        toml=args.toml is not None,
                        init=args.init, full=args.full,
                        coverage=args.coverage,
                        jobid=args.metrics or args.toml or None)
    if status:
        raise SystemExit(status)


_OPTIONAL = {
    "verify":          (True,  False, ("--verify",)),
    "ts":              (True,  False, ("--ts",)),
    "plot_ts":         (True,  False, ("--plot-ts", "--plot_ts")),
    "plot_ts_overlay": (True,  False, ("--plot-ts-overlay", "--plot_ts_overlay")),
    "stats":           ("gpu", None,  ("--stats",)),
    "eff":             (True,  False, ("--eff",)),
    "coverage":        ("",    None,  ("--coverage",)),
    "metrics":         ("",    None,  ("--metrics",)),
    "toml":            ("",    None,  ("--toml",)),
}

_REPORT_TRI = ("verify", "ts", "plot_ts", "plot_ts_overlay", "stats", "eff")
_PROBE_TRI = ("coverage", "metrics", "toml")


_PROBE_TAKES_A_TARGET = tuple((_OPTIONAL[d][2][0], d) for d in _PROBE_TRI)


def _reclaim_probe_target(args) -> None:
    """Give a trailing bare word to the one probe check written without a value.

    Ambiguous or absent: refused.
    """
    target = getattr(args, "target", None)
    if not target:
        return
    bare = [flag for flag, dest in _PROBE_TAKES_A_TARGET if getattr(args, dest, None) == ""]
    if len(bare) == 1:
        setattr(args, dict(_PROBE_TAKES_A_TARGET)[bare[0]], target)
        args.target = None
        return
    if not bare and getattr(args, "init", False):
        raise ScopeError(
            "%r names nothing on its own. --init narrows its metrics to a job named "
            "with --metrics:\n  sgpu scope probe --init --metrics %s" % (target, target))
    if not bare:
        raise ScopeError(
            "%r names nothing on its own. Add the check it belongs to.\n"
            "For that partition's host coverage:\n"
            "  sgpu scope probe --coverage %s\n"
            "For what the server carries for that job:\n"
            "  sgpu scope probe --metrics %s"
            % (target, target, target))
    raise ScopeError(
        "%r could belong to %s; write it beside the one you mean, e.g. '%s %s'"
        % (target, " or ".join(bare), bare[0], target))


def handle_config(args) -> None:
    if args.example:
        sys.stdout.write(config.example_config_text())
        return
    path = config.resolve_config_path(args.config_path)
    if args.path:
        print(_cliutil.redact_value(path))
        return
    cfg = config.load_config(args.config_path)
    exists = _cliutil.config_present(path, ScopeError)
    print("config path: %s%s" % (_cliutil.redact_value(path),
                                 "" if exists else " (not present; using built-in defaults)"))
    _print_endpoint(cfg)
    for view, bands in (("summary", cfg.thresholds),
                        ("timeslice", cfg.timeslice_thresholds)):
        print()
        _print_bands(view, bands)
    print()
    print("[metrics]")
    for view in config.VIEWS:
        specs = list(getattr(cfg.metrics, view)) + list(getattr(cfg.metrics, "host_" + view))
        print("  %-11s %s" % (view, " ".join(s.header for s in specs)))
    print("  --per-gpu keeps its own fixed four: %s"
          % " ".join(dcgm.catalog().headers))
    print()
    print("[colors]")
    for role in config.COLOR_ROLES:
        print("  %-13s %s" % (role, cfg.palette.colors[role]))
    print()
    print("[defaults]")
    shown = sorted(vars(cfg.defaults).items())
    width = max(13, max(len(key) for key, _v in shown))
    for key, value in shown:
        print("  %-*s %s" % (width, key,
                             _cliutil.redact_value(value) if value != "" else "(unset)"))
    print()
    print("[report]")
    print("  %-13s %s" % ("sections", " ".join(cfg.report.sections)))
    print()
    print("[plot]")
    print("  %-13s %s" % ("metrics", " ".join(cfg.plot.metrics)))
    print("  %-13s %s" % ("palette", " ".join(str(c) for c in cfg.plot.palette)))
    print("  %-13s %s" % ("max_rows", cfg.plot.max_rows))
    print("  %-13s %s" % ("panels", cfg.plot.panels))
    print()
    print("print an example with: sgpu scope config --example")


def _print_endpoint(cfg) -> None:
    """The endpoint, redacted, and which source supplied it.

    Always through redact_url: the URL may embed a token.
    """
    try:
        url, scrape = config.resolve_prometheus(cfg)
    except ScopeError as exc:
        print("prometheus:  %s" % _cliutil.redact_path(str(exc).splitlines()[0]))
        print("             run 'sgpu scope probe' for the three ways to set it")
        return
    print("prometheus:  %s" % config.redact_url(url))
    source = config.endpoint_source(cfg)
    print("             %sscrape %ds"
          % ("from %s, " % _cliutil.redact_value(source) if source else "", scrape))


def _print_bands(view: str, bands) -> None:
    """One view's resolved band table: edges by metric, after inheriting the default."""
    print("[thresholds.%s]" % view)
    rows = [("default", bands.edges())]
    rows += [(header, bands.edges(header)) for header in sorted(bands.by_metric)]
    name_width = max([len(name) for name, _edges in rows] + [len("metric")])
    widths = [max(len(key), max(len("%g" % r[i]) for _n, r in rows))
              for i, key in enumerate(config.EDGE_KEYS)]

    def line(name, cells):
        return "  %-*s  %s" % (name_width, name,
                               "  ".join(c.rjust(widths[i]) for i, c in enumerate(cells)))

    print(line("metric", config.EDGE_KEYS))
    for name, edges in rows:
        print(line(name, ["%g" % edge for edge in edges]))
    print("  POWER_W is a watt floor, not a band: red below %g W, green above."
          % bands.power_w)
    if bands.power_w_by_model:
        for model, floor in sorted(bands.power_w_by_model.items()):
            print("    %s: %g W" % (model, floor))


_LEGACY_TABLE = "SCOPE"


def _refuse_stale_env(tool, table, argv):
    """Print and return 2 when a pre-consolidation name is still in use alone."""
    from sgpu import _legacy
    return _legacy.refuse_stale(tool, table, argv, config.legacy_config_pairs)


_PROG = "sgpu scope"

_OPTIONAL_VALUE = dict(
    [(mode, {flag: _cliutil.ANY for dest in _REPORT_TRI
             for flag in _OPTIONAL[dest][2]}) for mode in MODES]
    + [("probe", {flag: _cliutil.ANY for dest in _PROBE_TRI
                  for flag in _OPTIONAL[dest][2]})])


def _optional_value_for(argv) -> dict:
    """The pre-pass table for the command ``argv`` names, empty for one that has none.

    ``argv`` has already been through :func:`resolve_argv`, so its first token is the
    command word, which is what makes a per-command table reachable from a group-level
    hook that runs before Click has resolved the subcommand.
    """
    return _OPTIONAL_VALUE.get(argv[0] if argv else "", {})

_STATS_LEVELS = ("gpu", "node", "job")


_stats = _cliutil.choice_callback("level", _STATS_LEVELS)


def _tri(raw, dest):
    """Bare, absent or given, per the flag's :data:`_OPTIONAL` record."""
    bare, absent, _spellings = _OPTIONAL[dest]
    return _cliutil.value_of(raw, bare=bare, absent=absent)


def _retired_option(spelling: str):
    """One hidden eager flag per retired spelling. UsageError keeps exit 2 at parse time."""

    def callback(ctx, param, value):
        if value and not ctx.resilient_parsing:
            raise _cliutil.UsageError("%s is no longer a flag; use %s"
                                   % (spelling, RETIRED_FLAGS[spelling]))
        return value

    return typer.Option(False, spelling, hidden=True, is_eager=True,
                        expose_value=False, callback=callback,
                        help="retired; use %s" % RETIRED_FLAGS[spelling])


def _one_of(opts: "ReportOptions", *fields) -> None:
    """Mutually exclusive flags. Click has no group for this."""
    _cliutil.exclusive([("--" + f.replace("_", "-"), _was_given(opts, f))
                        for f in fields])


_DEST_OF = {"csv_": "csv", "noheader": "header"}

_HELP_ARGV = "sgpu.scope.help_argv"
_HELP_DETAIL = "sgpu.scope.help_detail"


class ScopeReportCommand(TyperCommand):
    """``running``/``finished`` help, minus the flags this invocation rules out."""

    def format_epilog(self, ctx, formatter):
        """Keeps the examples line breaks."""
        _cliutil.write_raw(formatter, self.epilog, indent=2)

    def parse_args(self, ctx, args):
        ctx.meta[_HELP_ARGV] = list(args)
        rest = super().parse_args(ctx, args)
        opts = _options_from_click(ctx, ctx.params)
        _one_of(opts, *_GRANULARITY)
        _one_of(opts, "runtime_avg", "instant")
        _cliutil.exclusive([("--cpu", ctx.params.get("cpu")),
                            ("--gpu", ctx.params.get("gpu"))])
        return rest

    def _inert(self, ctx):
        """The dests this invocation would reject or silently ignore."""
        argv = [a for a in ctx.meta.get(_HELP_ARGV, ())
                if a not in ("-h", "--help", "--help-all")]
        try:
            parser = self.make_parser(ctx)
            values, _extra, _order = parser.parse_args(list(argv))
            for param in self.get_params(ctx):
                if param.name in values and type(values[param.name]).__name__ != "Sentinel":
                    values[param.name] = param.type_cast_value(ctx, values[param.name])
        except Exception:
            return frozenset()
        try:
            opts = _options_from_click(ctx, values)
        except Exception:
            return frozenset()
        return frozenset(_inert_dests(opts))

    def format_options(self, ctx, formatter):
        detail = bool(ctx.meta.get(_HELP_DETAIL))
        inert = frozenset() if detail else self._inert(ctx)
        hidden, by_axis = [], {axis: [] for axis in AXES}
        by_axis["options"] = []
        for param in self.get_params(ctx):
            record = param.get_help_record(ctx)
            if record is None:
                continue
            if _DEST_OF.get(param.name, param.name) in inert:
                hidden.append(_flag_name_of(param))
                continue
            text = record[1]
            summary, _, full = text.partition(_HELP_SPLIT)
            shown = ("%s %s" % (summary, full)).strip() if detail else summary
            axis = _AXIS_OF.get(param.name, "options")
            by_axis.setdefault(axis, []).append(
                (record[0], shown))
        for axis, entries in by_axis.items():
            if entries:
                with formatter.section(axis):
                    formatter.write_dl(entries, col_max=34)
        if hidden:
            formatter.write_paragraph()
            text = ("hiding %d option(s) these flags rule out: %s."
                    % (len(hidden), ", ".join(sorted(hidden))))
            width = max(40, (formatter.width or 80) - formatter.current_indent - 2)
            for line in textwrap.wrap(text, width, break_on_hyphens=False,
                                      break_long_words=False):
                formatter.write("%s%s\n" % (" " * (formatter.current_indent + 2), line))
            formatter.write_paragraph()
            formatter.write_text("Pass --help-all for the full list.")

    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except ScopeError as exc:
            print("%s: error: %s" % (_PROG, exc), file=sys.stderr)
            raise typer.Exit(getattr(exc, "exit_code", 1))


def _flag_name_of(param) -> str:
    """The long spelling of a Click parameter, for naming it in prose."""
    longs = [o for o in getattr(param, "opts", ()) if o.startswith("--")]
    return longs[0] if longs else (param.opts[0] if param.opts else param.name)


_AXIS_OF = {
    "start": "which jobs",
    "jobids": "which jobs", "jobids_opt": "which jobs", "days": "which jobs",
    "lastn": "which jobs", "starttime": "which jobs", "endtime": "which jobs",
    "min_elapsed": "which jobs", "partition": "which jobs", "user": "which jobs",
    "all_users": "which jobs", "account": "which jobs", "state": "which jobs",
    "category": "which jobs",
    "group": "granularity",
    "explain": "output",
    "per_job": "granularity", "per_node": "granularity", "per_gpu": "granularity",
    "verify": "granularity", "ts": "granularity", "plot_ts": "granularity",
    "plot_ts_overlay": "granularity", "verify_full": "granularity",
    "stats": "granularity", "eff": "granularity", "nodename": "granularity",
    "gpuid": "granularity",
    "cpu": "columns", "gpu": "columns", "gpu_source": "columns",
    "all_metrics": "columns", "no_jobstats": "columns", "show": "columns",
    "no_store": "columns", "requery_empty": "columns",
    "no_dcgm": "columns",
    "runtime_avg": "when", "instant": "when", "step": "when",
    "no_plot": "output", "noheader": "output", "csv_": "output", "json": "output",
    "no_color": "output", "timeout": "output", "max_time": "output", "workers": "output",
}


def _options_from_click(ctx, values: dict) -> "ReportOptions":
    """Build ReportOptions from Click's parsed values, for a command or the narrowing pre-parse."""
    values = {k: v for k, v in values.items()
              if type(v).__name__ != "Sentinel"}
    fields = {f.name for f in dataclasses.fields(ReportOptions)}
    out = {k: v for k, v in values.items() if k in fields}
    for dest in _REPORT_TRI:
        if dest in values:
            out[dest] = _tri(values.get(dest), dest)
    jobids = values.get("jobids")
    out["jobids"] = tuple(jobids) if jobids else ()
    opt = values.get("jobids_opt")
    out["jobids_opt"] = tuple(opt) if opt else None
    out["header"] = not values.get("noheader", False)
    out["csv"] = bool(values.get("csv_", False))
    if values.get("cpu"):
        out["view"] = "cpu"
    elif values.get("gpu"):
        out["view"] = "gpu"
    out["mode"] = ctx.info_name if ctx.info_name in MODES else RUNNING
    out["explicit_mode"] = bool(ctx.meta.get(_EXPLICIT_MODE))
    if isinstance(ctx.obj, list):
        out["argv"] = tuple(ctx.obj)
    return ReportOptions(**out)


def _report(ctx: typer.Context, values: dict) -> None:
    handle_report(_options_from_click(ctx, values))


_EXPLICIT_MODE = "sgpu.scope.explicit_mode"


class ScopeCommand(TyperCommand):
    """Utility commands: splits the summary/detail help marker so it never reaches the terminal."""

    def format_options(self, ctx, formatter):
        detail = bool(ctx.meta.get(_HELP_DETAIL))
        rows = []
        for param in self.get_params(ctx):
            record = param.get_help_record(ctx)
            if record is None:
                continue
            summary, _, full = record[1].partition(_HELP_SPLIT)
            rows.append((record[0],
                         ("%s %s" % (summary, full)).strip() if detail else summary))
        if rows:
            with formatter.section("options"):
                formatter.write_dl(rows, col_max=34)


class ScopeGroup(TyperGroup):
    """A JOBID where Click wants a subcommand. The mode word is inserted before Click parses."""

    def format_help_text(self, ctx, formatter):
        """Keeps the hand-aligned usage sketch; Click would rewrap it."""
        _cliutil.write_raw(formatter, self.help, indent=2)

    def format_epilog(self, ctx, formatter):
        """Keeps the examples line breaks."""
        _cliutil.write_raw(formatter, self.epilog, indent=2)

    def parse_args(self, ctx, args):
        if args and args[0] in ("--version", "-V", "--help", "-h"):
            return super().parse_args(ctx, args)
        ctx.meta[_EXPLICIT_MODE] = mode_was_explicit(args)
        resolved = resolve_argv(args)
        rewritten = _cliutil.insert_bare_values(resolved, _optional_value_for(resolved))
        return super().parse_args(ctx, rewritten)


def _help_all(ctx, _param, value):
    """``--help-all``: the same page with nothing hidden and every detail shown."""
    if not value or ctx.resilient_parsing:
        return
    ctx.meta[_HELP_DETAIL] = True
    click.echo(ctx.get_help())
    ctx.exit()


app = typer.Typer(
    cls=ScopeGroup, name="scope",
    help=_DESC,
    epilog=_TOP_EPILOG,
    rich_markup_mode=None, add_completion=False, pretty_exceptions_enable=False,
    context_settings={"help_option_names": ["-h", "--help"], "max_content_width": 100},
)


@app.callback()
def _root(
    _version_flag: bool = typer.Option(False, "--version", is_eager=True,
                                       expose_value=False, callback=_cliutil.version_callback,
                                       help="print the version and exit"),
) -> None:
    """Nothing here: the work belongs to the modes."""


def _report_command(name: str, blurb: str):
    """Registers one report command. ``running`` is the inner decorator, so it is listed first."""
    return app.command(name=name, cls=ScopeReportCommand, help=blurb,
                       epilog=_EPILOG,
                       options_metavar=" ".join("[%s]" % a for a in AXES))


@_report_command("finished", "finished jobs (default window: the last day)")
@_report_command("running", "jobs running right now (the default)")
def report_command(
    ctx: typer.Context,
    jobids: list[str] | None = typer.Argument(
        None, metavar="JOBID", help="specific job IDs, running or finished"),
    config_path: str | None = typer.Option(
        None, "-c", "--config", metavar="PATH",
        help="path to a sgpu scope config file\x00overrides $SGPU_SCOPE_CONFIG"),
    jobids_opt: list[str] | None = typer.Option(
        None, "-j", "--jobid", metavar="JOBID",
        help="a job ID (repeatable; alternative to the positional JOBID)"),
    start: str | None = typer.Option(
        None, "--start", metavar="WHEN",
        help="with one job ID: the job of that ID started at or before WHEN\x00"
        "a UTC instant (e.g. 2026-03-04T15:00:00Z) or a date (e.g. 2026-03-04, "
        "its whole UTC day); default: the newest job of the ID "),
    days: int | None = typer.Option(
        None, "-D", "--days", metavar="N",
        help="finished: jobs in the last N days, N 1 or more (default: 1)"),
    lastn: int | None = typer.Option(
        None, "-N", "--lastn", metavar="N",
        help="finished: the most recent N jobs, N 1 or more"),
    starttime: str | None = typer.Option(
        None, "-S", "--starttime", metavar="TIME",
        help="finished: window start\x00e.g. 2026-07-15 or 2026-07-15T09:00:00; "
        "without -E, that day alone "),
    endtime: str | None = typer.Option(
        None, "-E", "--endtime", metavar="TIME",
        help="finished: window end, same format as -S"),
    min_elapsed: str | None = typer.Option(
        None, "--min-elapsed", metavar="DURATION",
        help="only jobs that ran longer than this\x00default from config: [defaults] "
        "min_elapsed (30m), or running_min_elapsed for running jobs when set; "
        "e.g. '5m', '2h', '0s' for no floor. "
        "Explicit JOBIDs are exempt "),
    partition: str | None = typer.Option(
        None, "-p", "--partition",
        help="narrow to this partition"),
    user: str | None = typer.Option(
        None, "-u", "--user",
        help="user (default: current user, $USER)"),
    all_users: bool = typer.Option(
        False, "-a", "--all-users",
        help="every user's jobs, not just yours\x00the default is the current user "
        "($USER); refused with -u "),
    account: str | None = typer.Option(
        None, "-A", "--account",
        help="narrow to this account"),
    state: str | None = typer.Option(
        None, "-t", "--state", metavar="STATE",
        help="finished: which endings to include\x00completed (default), failed, "
        "timeout, canceled, or all; comma-separated, e.g. -t "
        "failed,timeout "),
    category: str | None = typer.Option(
        None, "--category", metavar="LIST",
        help="only jobs graded in these categories\x00comma-separated: wasteful, "
        "inefficient, needs-improvement, average, good, no-data, or bad for wasteful "
        "and inefficient together. Filters the per-job table, whose pooled row, counts "
        "and problem jobs then cover those jobs alone, and --ts --eff "),
    per_job: bool = typer.Option(
        False, "--per-job",
        help="one row per job (the default)"),
    per_node: bool = typer.Option(
        False, "--per-node",
        help="one row per node\x00with its GPU figures pooled across the cards it "
        "holds (16 rows where --per-gpu gives 128) "),
    per_gpu: bool = typer.Option(
        False, "--per-gpu",
        help="one row per GPU, with node name and GPU number"),
    verify: str | None = typer.Option(
        None, "--verify", metavar="WINDOW",
        help="check one job before acting on it\x00whether it is idle and wasteful, "
        "and since when: a line per voting metric and a verdict by the same "
        "rule the rest of the report grades on. --full adds a timeline, the "
        "measured active and idle split, and where the time went by band. "
        "Takes an optional window, the last part of the run to judge: a whole "
        "number and a unit (s, m, h or d), such as 90m or 2h. Without one, the "
        "window is [defaults] verdict_window of the config (180m unless set), "
        "not the whole run "),
    ts: str | None = typer.Option(
        None, "--ts", metavar="WINDOW",
        help="the per-scrape time series as CSV\x00pipes to 'sgpu scope plot'. "
        "Takes an optional window, a whole number and a unit (s, m, h or d): "
        "'--ts 1h' is the last hour of the run. Without one, the series covers "
        "the whole run, except with --eff "),
    plot_ts: str | None = typer.Option(
        None, "--plot-ts", "--plot_ts", metavar="WINDOW",
        help="chart that series, one panel per metric\x00one column per GPU. Takes "
        "the same optional window. Needs --nodename on a multi-node job "),
    plot_ts_overlay: str | None = typer.Option(
        None, "--plot-ts-overlay", "--plot_ts_overlay", metavar="WINDOW",
        help="the same series overlaid, one panel per GPU\x00every metric on a "
        "shared axis, one row per node, so a multi-node job needs no "
        "--nodename. Answers 'did these move together', where --plot_ts "
        "answers 'how did this one move'. Watts are omitted (they cannot "
        "share an axis with percentages) and each panel legends its own "
        "metrics "),
    verify_full: bool = typer.Option(
        False, "--full",
        help="--verify: report every voting metric in full\x00a timeline and an "
        "idle split for each instead of one line, where the time went by band, "
        "and the per-rung ladder with the legend that reads it: the whole of "
        "the evidence the verdict was reached from "),
    stats: str | None = typer.Option(
        None, "--stats", metavar="LEVEL", callback=_stats,
        help="--ts: summarize the series instead of writing it\x00min/mean/max/last "
        "per metric over the window, per GPU (default), or pooled per "
        "'node', or across the whole job "),
    eff: str | None = typer.Option(
        None, "--eff", metavar="all",
        help="--ts: group the jobs into efficiency categories\x00wasteful, "
        "inefficient, needs improvement, average, good, by each one's "
        "best metric. The cutoffs are per metric and come from "
        "[thresholds.timeslice] in your config; each heading states the "
        "ones it used. '--eff all' lists the 'good' jobs too, instead of "
        "counting them. Without a window, --ts --eff covers [defaults] "
        "verdict_window of the config (180m unless set), not the whole run as a "
        "plain --ts does; give --ts one, such as --ts 6h, to grade another span "),
    nodename: str | None = typer.Option(
        None, "--nodename", "--node", metavar="NODE",
        help="report only this node\x00narrows any view, including the summary, "
        "whose numbers are recomputed over it "),
    gpuid: str | None = typer.Option(
        None, "--gpuid", metavar="IDS",
        help="only these GPUs, comma-separated\x00--gpuid 0,1; ids are per node. "
        "Same spelling as --gpuid of 'sgpu scope plot' "),
    gpu_source: str | None = typer.Option(
        None, "--gpu-source", metavar="SOURCE",
        help="where the GPU numbers come from\x00jobstats, dcgm or nvml, comma- "
        "separated for an order (default from [gpu] source). Each column "
        "takes its own best available source, so naming one promotes it "
        "rather than dropping what it cannot serve. Naming it here also "
        "outranks the summary jobstats stored "),
    all_metrics: bool = typer.Option(
        False, "--all-metrics",
        help="every metric the chosen source publishes\x00not just the default "
        "columns: the GPU profiling block (clocks, temps, PCIe, NVLink, ...) and, in a "
        "table, the ACCOUNT, QOS and WAIT columns. With --cpu it adds those three "
        "columns to the table, and to a --ts series every host metric, such as "
        "CPU_USER%, CPU_SYS%, CACHE% and MEM_USED% "),
    runtime_avg: bool = typer.Option(
        False, "--runtime-avg",
        help="running: average over the job's runtime\x00the default; this only "
        "says so explicitly "),
    instant: bool = typer.Option(
        False, "--instant",
        help="running: the newest scrape instead\x00one query per metric however "
        "many jobs, against one per job per metric, so this is the fast "
        "one; a bursty job then reads as whatever it was doing that second "),
    no_jobstats: bool = typer.Option(
        False, "--no-jobstats",
        help="read CPU%/MEM%/GPU%/GMEM% from Prometheus always\x00even for "
        "finished jobs, instead of the summary jobstats stored in sacct's "
        "AdminComment (slower; use to compare the two, or where jobstats is "
        "not deployed) "),
    no_store: bool = typer.Option(
        False, "--no-store",
        help="measure online, never from the local archive\x00the finished-job store is "
        "read first where it holds a job whole. This forces the metrics backend "
        "instead, which is how you compare the two: the same command with and "
        "without this flag must print the same numbers "),
    requery_empty: bool = typer.Option(
        False, "--requery-empty",
        help="ask the endpoint again about runs the archive says have no samples\x00off by "
        "default, because the answer cannot have changed: the collector asked after the "
        "settle delay, and Prometheus does not grow samples for a window after the fact; "
        "retention only ever removes them. Use this where you suspect the archive recorded "
        "an emptiness that was really an exporter outage "),
    show: str | None = typer.Option(
        None, "--show", metavar="LIST",
        help="extra identity columns, comma-separated\x00account, qos, name, cluster, "
        "wait (the time from eligible to start), or 'all' for every one of them but "
        "name. Added after USER on the per-job table "
        "and to --csv; on --per-gpu/--per-node they name the job's block "
        "rather than repeating down it. These are wide (an account runs "
        "to 23 characters), which is why they are asked for rather than "
        "always shown. 'all' leaves out the job name, which is free text "
        "and usually the longest of them; ask for it by name "),
    no_dcgm: bool = typer.Option(
        False, "--no-dcgm",
        help="finished or named jobs: drop the GPU columns Prometheus serves\x00leaving "
        "what sacct already carried: CPU%/MEM%/GPU%/GMEM% come from the stored "
        "jobstats summary, so the report costs no queries at all. A running job has "
        "no stored summary until it ends: running mode refuses this flag, and a "
        "named running job's utilization columns stay blank. Refused with --ts, "
        "--plot-ts and --verify, which read a per-scrape series. The exact opposite "
        "of --no-jobstats, and the one lever that makes a wide selection "
        "cheap rather than merely slower "),
    no_plot: bool = typer.Option(
        False, "--no-plot",
        help="omit the efficiency-bars section (shown by default)"),
    explain: bool = typer.Option(
        False, "--explain",
        help="the full legend under the summary table: what JOBS totals, what the band "
             "glyphs mean, and what a low USED with no BAD jobs says. Short by default"),
    group: bool = typer.Option(
        False, "--group",
        help="one pooled row per group instead of the per-job rows: -u groups by "
             "partition, -A by partition then user. Costs the streaming listing, since a "
             "group's row cannot be written until its last job is in"),
    csv_: bool = typer.Option(
        False, "--csv",
        help="machine-readable output (pipe to 'sgpu scope plot')"),
    json: bool = typer.Option(
        False, "--json",
        help="write one JSON document (schema sgpu.scope/1) instead of the table"),
    no_color: bool = typer.Option(
        False, "--no-color",
        help="never tint utilization cells (also respects $NO_COLOR)"),
    step: int | None = typer.Option(
        None, "--step", metavar="SECONDS",
        help="--ts: sample interval, 0 or more\x00default and 0: the scrape interval, "
        "widened on long jobs to stay under Prometheus' point cap "),
    timeout: float | None = typer.Option(
        None, "--timeout",
        help="seconds per sacct/squeue/Prometheus call\x00default: [defaults] timeout "
        "(60). 0 removes the limit on the Slurm commands only; Prometheus calls "
        "then keep [defaults] timeout, or 60 when that is 0 too "),
    max_time: str | None = typer.Option(
        None, "--max-time", metavar="DURATION",
        help="stop a finished-job or job-ID table after this long, e.g. 10m\x00default: "
        "[defaults] max_time (0s, no limit). The jobs measured by then are shown; a note "
        "on stderr says what was left out, and the exit status is 3 "),
    workers: int | None = typer.Option(
        None, "--workers",
        help="max concurrent Prometheus queries\x00default from config; the queries "
        "are I/O-bound so >1 helps "),
    cpu: bool = typer.Option(False, "--cpu", help="the CPU/memory column set\x00in a "
                             "series (--ts, --plot-ts, --verify), the host columns alone"),
    gpu: bool = typer.Option(False, "--gpu", help="the GPU column set\x00in a series "
                             "(--ts, --plot-ts, --verify), the GPU columns alone, without "
                             "the host's CPU% and MEM%"),
    noheader: bool = typer.Option(False, "-n", "--noheader",
                                  help="omit the header row"),
    _help_all_flag: bool = typer.Option(False, "--help-all", is_eager=True,
                                        expose_value=False, callback=_help_all,
                                        help="every option, including those the current "
                                             "flags rule out"),
    _retired_0: bool = _retired_option('--all-categories'),
    _retired_1: bool = _retired_option('--avg'),
    _retired_2: bool = _retired_option('--dcgm'),
    _retired_3: bool = _retired_option('--ext'),
    _retired_4: bool = _retired_option('--no-blob'),
    _retired_5: bool = _retired_option('--stats-per-job'),
    _retired_6: bool = _retired_option('--stats-per-node'),
    _retired_7: bool = _retired_option('--validate'),
) -> None:
    _report(ctx, dict(ctx.params, jobids=jobids, cpu=cpu, gpu=gpu,
                      noheader=noheader, csv_=csv_))


def plot_defaults() -> dict:
    """Every ``plot`` option's default, keyed by the attribute :func:`plot.run` reads."""
    root = typer.main.get_command(app)
    command = root.get_command(click.Context(root), "plot")
    return {param.name: param.default
            for param in command.params if not isinstance(param, click.Option)
            or not param.is_eager}


def _ns(values: dict, **extra):
    """The parsed values as an attribute bag, with probe's tri-state flags resolved."""
    merged = dict(values)
    merged.update(extra)
    for dest in _PROBE_TRI:
        if dest in merged:
            merged[dest] = _tri(merged.get(dest), dest)
    return types.SimpleNamespace(**merged)


def _choice_parser(choices: tuple[str, ...]):
    """A Typer parser that accepts only ``choices``, as click.Choice did before Typer 0.29."""
    def parse(value: str) -> str:
        if value not in choices:
            raise typer.BadParameter("%r is not one of %s" % (value, ", ".join(choices)))
        return value
    return parse


def _choices(choices: tuple[str, ...]) -> str:
    return "[%s]" % "|".join(choices)


@app.command("plot", cls=ScopeCommand, help="render '--csv' output as a terminal chart")
def plot_command(
    ctx: typer.Context,
    config_path: str | None = typer.Option(
        None, "-c", "--config", metavar="PATH",
        help="path to a sgpu scope config file\x00overrides $SGPU_SCOPE_CONFIG"),
    file: str | None = typer.Argument(
        None,
        help="CSV file (default: stdin)"),
    file_opt: str | None = typer.Option(
        None, "-f", "--file",
        help="CSV file (alternative to the positional arg)"),
    kind: str = typer.Option(
        "auto", "--kind", parser=_choice_parser(plot.KINDS), metavar=_choices(plot.KINDS),
        help="chart type (default: auto-detect from the CSV columns)"),
    metric: str | None = typer.Option(
        None, "--metric",
        help="metric column for hist (one) or line (comma-separated)"),
    node: str | None = typer.Option(
        None, "--node",
        help="plot only this node (where the CSV has a NODE column)"),
    gpuid: str | None = typer.Option(
        None, "--gpuid", "--gpu", metavar="IDS",
        help="plot only these GPU indices, comma-separated (where the CSV has a "
        "GPU column). With --by metric, each one named here becomes a "
        "column: --gpuid 0,1,2,3 gives four side by side "),
    all_: bool = typer.Option(
        False, "--all",
        help="line: draw every metric, not just the default set"),
    marker: str = typer.Option(
        "braille", "--marker", parser=_choice_parser(plot.MARKERS), metavar=_choices(plot.MARKERS),
        help="line marker (default braille = thin lines; hd = thick blocks; dot "
        "= sparse) "),
    by: str = typer.Option(
        "gpu", "--by", parser=_choice_parser(plot.FACETS), metavar=_choices(plot.FACETS),
        help="line: facet by 'gpu' (default; one panel per GPU, all metrics on a "
        "shared axis) or 'metric' (one panel per metric, own y-axis) "),
    columns: bool = typer.Option(
        False, "--columns",
        help="line + --by metric: one panel per GPU side by side, instead of "
        "overlaying them (what naming several in --gpu also does) "),
    compact: bool = typer.Option(
        False, "--compact",
        help="line: one braille sparkline row per metric, instead of full-height "
        "panels "),
    title: str | None = typer.Option(
        None, "--title",
        help="override the chart title"),
    width: int | None = typer.Option(
        None, "--width",
        help="plot width in chars (plotext charts)"),
    height: int | None = typer.Option(
        None, "--height",
        help="plot height in chars (plotext charts)"),
    max_rows: int | None = typer.Option(
        None, "--max-rows",
        help="heatmap row cap (default 40, or [plot] max_rows)"),
    no_color: bool = typer.Option(
        False, "--no-color",
        help="disable color (also respects $NO_COLOR)"),
) -> None:
    """Draw a chart from a CSV this tool wrote."""
    handle_plot(_ns(ctx.params))


@app.command("describe", cls=ScopeCommand, help="describe the columns and metrics")
def describe_command(
    ctx: typer.Context,
    config_path: str | None = typer.Option(
        None, "-c", "--config", metavar="PATH",
        help="path to a sgpu scope config file\x00overrides $SGPU_SCOPE_CONFIG"),
    metrics: bool = typer.Option(
        False, "--metrics",
        help="describe the GPU metric catalog instead of the columns"),
    all_metrics: bool = typer.Option(
        False, "--all-metrics",
        help="the full catalog (implies --metrics)"),
) -> None:
    handle_describe(_ns(ctx.params))


@app.command("config", cls=ScopeCommand, help="show the config path or print an example")
def config_command(
    ctx: typer.Context,
    config_path: str | None = typer.Option(
        None, "-c", "--config", metavar="PATH",
        help="path to a sgpu scope config file\x00overrides $SGPU_SCOPE_CONFIG"),
    example: bool = typer.Option(
        False, "--example",
        help="print an example config file to stdout"),
    path: bool = typer.Option(
        False, "--path",
        help="print the config path sgpu scope would read"),
) -> None:
    handle_config(_ns(ctx.params))


@app.command("probe", cls=ScopeCommand,
             help="check what this cluster exposes and whether sgpu scope can read it")
def probe_command(
    ctx: typer.Context,
    config_path: str | None = typer.Option(
        None, "-c", "--config", metavar="PATH",
        help="path to a sgpu scope config file\x00overrides $SGPU_SCOPE_CONFIG"),
    metrics: str | None = typer.Option(
        None, "--metrics", metavar="JOBID",
        help="also list the metrics the server carries for a job, by family (a "
        "recent single-GPU job if none is named); with --full, each one's "
        "current value as the server returns it "),
    toml: str | None = typer.Option(
        None, "--toml", metavar="JOBID",
        help="print the discovered metrics as an editable [metrics] block, to "
        "append to a config file "),
    init: bool = typer.Option(
        False, "--init",
        help="write a config for this site from what was detected (only if none "
        "exists; otherwise prints it). With --metrics JOBID, the metric views are "
        "narrowed to what that job carries "),
    full: bool = typer.Option(
        False, "--full",
        help="more detail: with --coverage, the hosts whose job-to-card mapping is "
        "wrong; with --metrics, each series' current value. Refused with --init "),
    coverage: str | None = typer.Option(
        None, "--coverage", metavar="PARTITION",
        help="which hosts publish the series behind each column, and what is "
        "missing. With a PARTITION, compared against that partition's own "
        "nodes and the absent ones are named "),
    target: str | None = typer.Argument(
        None, metavar="PARTITION|JOBID",
        help="the partition or job the chosen check applies to, for writing it "
        "after the flag instead of beside it "),
) -> None:
    handle_probe(_ns(ctx.params))


def parse_argv(argv):
    """Parse argv as :func:`main` does, without running anything. ``normalize`` is not applied."""
    resolved = resolve_argv(list(argv))
    args = _cliutil.insert_bare_values(resolved, _optional_value_for(resolved))
    root = typer.main.get_command(app)
    parent = click.Context(root, info_name=_PROG)
    parent.meta[_EXPLICIT_MODE] = mode_was_explicit(list(argv))
    name = args[0]
    command = root.get_command(parent, name)
    if command is None:
        raise _cliutil.UsageError("No such command %r." % name)
    try:
        ctx = command.make_context(name, list(args[1:]), parent=parent)
    except _cliutil.USAGE_ERRORS as exc:
        _die(exc.format_message(), exc.exit_code or 2)
    if name in MODES:
        return _options_from_click(ctx, ctx.params)
    return _ns(ctx.params)


def main(argv=None) -> None:
    """``argv`` to exit status: 2 for a usage error, 1 for a handler error, 3 for a report
    that --max-time stopped early.

    ``standalone_mode=False`` keeps a normal return.
    """
    args = sys.argv[1:] if argv is None else list(argv)
    status = _refuse_stale_env(_PROG, _LEGACY_TABLE, args)
    if status:
        sys.exit(status)
    command = typer.main.get_command(app)
    try:
        with hints_for(SCOPE_HINTS):
            code = command.main(args=args, prog_name=_PROG, standalone_mode=False, obj=list(args))
    except _cliutil.USAGE_ERRORS as exc:
        _die(exc.format_message(), exc.exit_code or 2)
    except _cliutil.EXITS as exit_:
        sys.exit(int(exit_.exit_code))
    except _cliutil.CLICK_EXCEPTIONS as exc:
        _die(exc.format_message(), exc.exit_code)
    except ScopeError as exc:
        _die(str(exc), getattr(exc, "exit_code", 1))
    except _cliutil.ABORTS:
        sys.exit(1)
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except Exception:
            pass
        return
    if code is not None:
        sys.exit(code)


def _die(message: str, status: int) -> None:
    """One line on stderr, then exit. Click's usage block would bury it."""
    print("%s: error: %s" % (_PROG, message), file=sys.stderr)
    sys.exit(status)
