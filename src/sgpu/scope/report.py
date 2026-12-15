import csv
import dataclasses
import io
import itertools
import math
import os
import re
import shutil
import sys
import textwrap
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from .. import _csvtable
from . import dcgm, metrics
from .config import (
    BUCKET_OF,
    DEFAULT_LONG_RUNNING,
    DEFAULT_WORST_JOBS,
    LEGEND_FULL,
    LEGEND_OFF,
    LEGEND_SHORT,
    POWER_HEADER,
    REPORT_SECTIONS,
    Palette,
    Thresholds,
    parse_duration,
)
from .cpu import CgroupSpec, chosen_specs
from .dcgm import (
    DESCRIPTIONS,
    MODEL_KEY,
    MetricSpec,
    applicable_derived,
    columns_for,
    format_by_header,
    format_number,
    gpu_minor_key,
    job_model,
)
from .errors import ScopeError
from .job_eff import (
    ALIASED,
    BURSTY,
    CATEGORIES,
    DECLINING,
    FLAT_IDLE,
    MIN_SAMPLES,
    NO_DATA,
    STALE,
    STEADY,
    THIN,
    YOUNG,
    JobRuntime,
    bucket,
    bucket_edges,
    classify_description,
    classify_metrics,
    concurrent_idle,
    cutoff,
    grade_of,
    idle_stamps,
    tier_criteria,
    tier_range,
    uncorroborated,
)
from .jobstats import GIB, UNIT_HEADERS, bytes_to_gb
from .models import GPU_LEVEL, NODE_LEVEL, TS_ID_COLUMNS, JobRow, ReportContext
from .policy import (
    UNANSWERED,
    UNREAD,
    JobVerdict,
    SeriesFigures,
    VerifyFetch,
    cell_value,
    classify_units,
    epoch_of,
    job_verdict,
    pool_samples,
    thresholds_of,
    unit_order,
    unit_values,
    verify_figures,
)
from .running import Gpu, RunningJob, build_columns, format_duration, format_elapsed
from .timeseries import SeriesTable, combined_table, running_combined_table, running_gpus

LONG_RUNNING = parse_duration(DEFAULT_LONG_RUNNING)


@dataclass(frozen=True)
class Column:
    header: str
    fmt: str
    group: str
    index: int | None = None


SUMMARY_COLUMNS: list[Column] = [
    Column("JOBID", "{:<12}", "id"),
    Column("USER", "{:<12}", "id"),
    Column("STATE", "{:<9}", "id"),
    Column("NODE", "{:<5}", "jobstats"),
    Column("CPU%", "{:<6}", "cpu"),
    Column("MEM%", "{:<6}", "cpu"),
    Column("#GPU", "{:<5}", "gpu"),
    Column("GPU%", "{:<6}", "gpu"),
    Column("GMEM%", "{:<7}", "gpu"),
    Column("SM_ACT%", "{:<8}", "dcgm"),
    Column("TENSOR%", "{:<8}", "dcgm"),
    Column("DRAM%", "{:<7}", "dcgm"),
    Column("POWER_W", "{:<8}", "dcgm"),
    Column("RUNTIME", "{:<12}", "id"),
    Column("PARTITION", "{:<16}", "id"),
    Column("GPU_TYPE", "{:<9}", "gpu"),
]

FIXED_POSITION_HEADERS: tuple[str, ...] = ("GPU%", "GMEM_GB", "GMEM_TOTAL_GB", "GMEM%")


def format_span(seconds: int) -> str:
    if seconds < 60:
        return "%ds" % seconds
    minutes, hours = seconds // 60, seconds // 3600
    if hours < 1:
        return "%dm" % minutes
    if hours < 24:
        return "%dh%02dm" % (hours, minutes % 60)
    return "%dd%02dh" % (hours // 24, hours % 24)


EXTRA_ID_COLUMNS: dict[str, tuple[Column, str, Callable[[Any], str] | None]] = {
    "account": (Column("ACCOUNT", "{:<20}", "id"), "account", None),
    "qos": (Column("QOS", "{:<15}", "id"), "qos", None),
    "name": (Column("NAME", "{:<16}", "id"), "name", None),
    "cluster": (Column("CLUSTER", "{:<10}", "id"), "cluster", None),
    "wait": (Column("WAIT", "{:<8}", "id"), "queue_wait", format_span),
}

ALL_METRICS_IDS: tuple[str, ...] = ("account", "qos", "wait")

SHOW_KEYWORDS: tuple[str, ...] = tuple(EXTRA_ID_COLUMNS)
SHOW_ALL = "all"

SHOW_ALL_KEYWORDS: tuple[str, ...] = tuple(k for k in SHOW_KEYWORDS if k != "name")


def resolve_show(chosen) -> tuple[str, ...]:
    wanted = set(chosen or ())
    if SHOW_ALL in wanted:
        wanted.update(SHOW_ALL_KEYWORDS)
    return tuple(key for key in SHOW_KEYWORDS if key in wanted)


def extra_id_columns(chosen) -> list[Column]:
    return [EXTRA_ID_COLUMNS[key][0] for key in resolve_show(chosen)]


def extra_id_cells(job, chosen) -> dict[str, str]:
    cells = {}
    for key in resolve_show(chosen):
        column, attribute, form = EXTRA_ID_COLUMNS[key]
        value = getattr(job, attribute, None)
        if value is None or value == "":
            cells[column.header] = "-"
        else:
            cells[column.header] = form(value) if form else str(value)
    return cells


_GPU_MODEL_ALIASES: tuple[tuple[str, ...], ...] = (
    ("rtx", "6000", "RTX6K"),
)

_GPU_TOKEN = re.compile(r"[a-z]+\d+[a-z]*")


def short_gpu_model(model: str | None) -> str:
    text = str(model or "").strip().lower()
    if not text:
        return ""
    for *needles, short in _GPU_MODEL_ALIASES:
        if all(n in text for n in needles):
            return short
    found = _GPU_TOKEN.search(text)
    if found:
        return found.group(0).upper()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_").upper()[:11]


def _block_column(header: str, index: int | None = None) -> Column:
    return Column(header, "{:<%d}" % max(7, len(header) + 1), "dcgm", index)


def summary_columns(specs: list[MetricSpec] | None = None, show=()) -> list[Column]:
    extra = extra_id_columns(show)
    block = ([] if specs is None else
             [_block_column(header) for _key, header, _dec in columns_for(specs)
              if header not in FIXED_POSITION_HEADERS])
    out: list[Column] = []
    for col in SUMMARY_COLUMNS:
        if col.group == "dcgm":
            if specs is None:
                out.append(col)
                continue
            out.extend(block)
            block = []
        else:
            out.append(col)
        if col.header == "USER":
            out.extend(extra)
    return out


_UNIT_COLUMN = {GPU_LEVEL: Column("GPU", "{:<4}", "gpu", 1),
                NODE_LEVEL: Column("#GPU", "{:<5}", "gpu", 1)}

_PREFIX_DISPLAY = {
    "CPU%":     ("{:<7}", "cpu"),
    "CPU-MEM":  ("{:<16}", "cpu"),
    "GPU%":     ("{:<7}", "gpu"),
    "GPU-MEM":  ("{:<16}", "gpu"),
    "GMEM%":    ("{:<7}", "gpu"),
}

_NODE_INDEX = 0
_GPU_INDEX = 1
_FIRST_CELL = 2

_RUNTIME_INDEX = _FIRST_CELL + len(UNIT_HEADERS)
_RUNTIME_COLUMN = Column("RUNTIME", "{:<12}", "id", _RUNTIME_INDEX)


def detail_prefix(level: str = GPU_LEVEL) -> tuple[Column, ...]:
    return ((Column("NODE", "{:<16}", "id", _NODE_INDEX),
             _UNIT_COLUMN.get(level, _UNIT_COLUMN[GPU_LEVEL]))
            + tuple(Column(header, *_PREFIX_DISPLAY[header], _FIRST_CELL + i)
                    for i, header in enumerate(UNIT_HEADERS)))


def detail_gpu_headers() -> list[str]:
    return [h for h in dcgm.catalog().headers if h not in FIXED_POSITION_HEADERS]


def detail_columns(level: str = GPU_LEVEL) -> list[Column]:
    block = [_block_column(header, _RUNTIME_INDEX + 1 + offset)
             for offset, header in enumerate(detail_gpu_headers())]
    return list(detail_prefix(level)) + block + [_RUNTIME_COLUMN]

SUMMARY_DESCRIPTIONS: list[tuple[str, str, str]] = [
    ("CPU%", "summary (cgroup CPU-seconds)",
     "Average CPU-core utilization: 100 x CPU-seconds used / (elapsed x allocated cores). "
     "100% means every allocated core was busy for the whole job."),
    ("MEM%", "summary (cgroup RSS)",
     "Peak host (CPU) memory used / memory allocated, as a percent."),
    ("GPU%", "summary (nvidia_gpu_duty_cycle)",
     "GPU duty cycle averaged over the job's GPUs: fraction of time at least one kernel ran. "
     "Coarse: says the GPU was occupied in time, not how hard. Use SM_ACT%/OCC% (gpu view) for that."),
    ("GMEM%", "summary (nvidia_gpu_memory_used)",
     "Peak GPU memory used / total, summed over the job's GPUs. A high-water mark, not a time-average."),
    ("SM_ACT%", "DCGM_FI_PROF_SM_ACTIVE (gpu view)",
     "Fraction of time at least one warp was resident on an SM, averaged across all SMs. Low while "
     "GPU% is high means the GPU was barely loaded (parked / underfed)."),
    ("OCC%", "DCGM_FI_PROF_SM_OCCUPANCY (gpu view)",
     "SM occupancy: fraction of warp slots filled, averaged over SMs and time. Low occupancy means "
     "kernels under-fill the GPU: small launches, or register / shared-memory limits."),
    ("TENSOR%", "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE (gpu view)",
     "Fraction of time the tensor-core pipe was active. High only for mixed-precision matmul work "
     "(fp16/bf16/tf32); ~0 means the tensor cores sat idle."),
    ("DRAM%", "DCGM_FI_PROF_DRAM_ACTIVE (gpu view)",
     "Fraction of time the device-memory (HBM) interface was busy. High while SM_ACT% is low suggests "
     "the job is memory-bound."),
    ("POWER_W", "DCGM_FI_DEV_POWER_USAGE (gpu view)",
     "Mean board power draw over the run, in watts. Near-idle watts mean the GPU was not really working."),
]


_SGR = dict(Palette().sgr())
_RESET = "\033[0m"


def set_palette(palette: "Palette") -> None:
    _SGR.clear()
    _SGR.update(palette.sgr())
_ESC_RE = re.compile(r"\033\[[0-9;]*m")


@dataclass
class RenderOptions:
    view: str = "all"
    show_dcgm: bool = False
    csv: bool = False
    json: bool = False
    header: bool = True
    show_ids: tuple[str, ...] = ()
    time_weighted: bool = False
    nodename: str | None = None
    gpu_ids: tuple[str, ...] = ()
    plot_avgeff: bool = True
    window: int | None = None
    verify_full: bool = False
    color: bool = False
    thresholds: Optional["Thresholds"] = None
    worst_jobs: int = DEFAULT_WORST_JOBS
    long_running: int = LONG_RUNNING
    sections: tuple[str, ...] = REPORT_SECTIONS
    legend: str = LEGEND_SHORT
    combined: bool = False
    uuids: bool = False
    cgroup_specs: list["CgroupSpec"] | None = None
    fresh_scrapes: bool = False
    categories: frozenset[str] = frozenset()


def no_such_node(nodename: str, seen) -> ScopeError:
    return ScopeError("no rows for node %r in this selection; it ran on: %s"
                         % (nodename, ", ".join(sorted(seen)) or "(none)"))


_SHARE_HEADER = "%"


def cell_band(options: "RenderOptions", header: str, cell, model: str = "") -> str:
    if not options.color or options.thresholds is None:
        return ""
    value = cell_value(cell)
    if value is None:
        return ""
    return options.thresholds.for_model(model).grade(header, value)


GROUP_HEADER = "GROUP"

BAND_GLYPH = {"green": "\u2591", "yellow": "\u2592", "red": "\u2588"}

BAND_ORDER = ("green", "yellow", "red")

BAR_WIDTH = 34


def bar_lines(items, indent: str = "  ") -> list[str]:
    if not items:
        return []
    items = [one if len(one) == 4 else tuple(one) + ("",) for one in items]
    label_width = max(len(label) for label, _v, _b, _t in items)
    trailing = max(len(text) for _l, _v, _b, text in items)
    out = []
    for label, value, band, text in items:
        filled = max(0, min(BAR_WIDTH, int(round(value / 100.0 * BAR_WIDTH))))
        if value > 0 and filled == 0:
            filled = 1
        run = "\u2588" * filled
        value_text = "<1%" if 0 < value < 0.5 else "%d%%" % round(value)
        out.append(("%s%*s  %4s  %s%s%s" % (
            indent, label_width, label, value_text,
            tint(run, band) if run else run,
            "\u2591" * (BAR_WIDTH - filled),
            ("  %*s" % (trailing, text)) if trailing else "")).rstrip())
    return out


MAX_CHART_COLUMNS = 4
PIPED_CHART_WIDTH = 116


def print_provenance(provenance, out) -> None:
    if provenance is None:
        return
    note = provenance()
    if note:
        print(note, file=out)


def print_footer(footer, out) -> None:
    if footer is None:
        return
    note = footer()
    if note:
        print(note, file=out)


def terminal_width(out, default: int = PIPED_CHART_WIDTH) -> int:
    if not getattr(out, "isatty", lambda: False)():
        return default
    width = shutil.get_terminal_size((default, 24)).columns
    return width if width > 0 else default


def in_columns(blocks: list[list[str]], columns: int | None = None,
               gap: int = 3, available: int = PIPED_CHART_WIDTH) -> list[str]:
    blocks = [b for b in blocks if b]
    if not blocks:
        return []
    width = max(len(_ESC_RE.sub("", line)) for block in blocks for line in block)
    if columns is None:
        columns = max(1, min(MAX_CHART_COLUMNS, (available + gap) // (width + gap)))
    if columns < 2 or len(blocks) < 2:
        return [line for block in blocks for line in block]
    out = []
    for start in range(0, len(blocks), columns):
        row = blocks[start:start + columns]
        for index in range(max(len(b) for b in row)):
            cells = []
            for block in row:
                line = block[index] if index < len(block) else ""
                cells.append(line + " " * (width - len(_ESC_RE.sub("", line))))
            out.append((" " * gap).join(cells).rstrip())
    return out


def tint(text: str, role: str) -> str:
    escape = _SGR.get(role, "") if role else ""
    return escape + text + _RESET if escape else text


STRIP_GAP = " "
STRIP_IDLE = "."
STRIP_BLOCKS = "▂▃▄▅▆▇█"
STRIP_RAMP = STRIP_GAP + STRIP_IDLE + STRIP_BLOCKS
MIN_STRIP_CELLS = 20

_TICK_STEPS = (60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400)


def strip_level(mean: float | None, peak: float | None,
                limit: float | None, scale: float | None) -> int:
    if mean is None or not scale:
        return 0
    if limit is not None and (peak is None or peak < limit):
        return 1
    return max(2, min(8, 1 + int(round(mean / scale * 7))))


def level_strip(means, peaks, limit: float | None, scale: float | None,
                options: Optional["RenderOptions"] = None, header: str = "",
                model: str = "") -> str:
    cells = []
    for mean, peak in zip(means, peaks):
        level = strip_level(mean, peak, limit, scale)
        band = "" if (options is None or level == 0) else cell_band(
            options, header, mean, model)
        cells.append((STRIP_RAMP[level], band))
    out = []
    for band, group in itertools.groupby(cells, key=lambda cell: cell[1]):
        text = "".join(char for char, _band in group)
        out.append(tint(text, band) if band else text)
    return "".join(out)


def strip_cells(width: int, label_width: int, span: int, step: int,
                indent: int = 2) -> int:
    room = max(MIN_STRIP_CELLS, width - label_width - indent)
    return max(1, min(room, span // max(1, step) + 1))


def strip_axis(edges, indent: int = 0) -> list[str]:
    if not edges:
        return []
    start, end = edges[0][0], edges[-1][1]
    cell = max(1, (end - start) // len(edges))
    every = next((s for s in _TICK_STEPS if s >= 10 * cell), _TICK_STEPS[-1])
    rule = ["─"] * len(edges)
    labels = [" "] * len(edges)
    stamp = start - start % every
    while stamp <= end:
        if stamp >= start:
            at = next((i for i, (lo, hi) in enumerate(edges) if lo <= stamp < hi),
                      len(edges) - 1)
            rule[at] = "┬"
            text = time.strftime("%H:%M", time.localtime(stamp))
            if at + len(text) <= len(labels):
                labels[at:at + len(text)] = list(text)
        stamp += every
    pad = " " * indent
    return [pad + "".join(rule), (pad + "".join(labels)).rstrip()]


def fmt_context(label: str, value: str) -> str:
    return "  %-11s%s" % (label + ":", value)


def cols_for(columns: list[Column], view: str, dcgm: bool = False) -> list[Column]:
    gpu_views = ("all", "gpu")
    out = []
    for col in columns:
        group = col.group
        if (group in ("id", "jobstats")
                or (group == "cpu" and view in ("all", "cpu"))
                or (group == "gpu" and view in gpu_views)
                or (group == "dcgm" and dcgm and view in gpu_views)):
            out.append(col)
    return out


def narrowing_pairs(nodename: str | None, gpu_ids) -> list[tuple[str, str]]:
    pairs = []
    if nodename:
        pairs.append(("Node", "%s only" % nodename))
    if gpu_ids:
        pairs.append(("GPUs", "%s only (per node)" % ", ".join(str(g) for g in gpu_ids)))
    return pairs


def known_pairs(labelled: list[tuple[str, tuple[str, ...]]]) -> list[tuple[str, str]]:
    return [(label, ", ".join(values)) for label, values in labelled if values]


def context_pairs(context: ReportContext,
                  specs: list | None = None,
                  host_specs: list | None = None,
                  average: bool = False) -> list[tuple[str, str]]:
    if context.explicit_jobids:
        user_val = ", ".join(context.owners) or "(explicit job IDs)"
        pairs = [("User", user_val)]
        pairs += known_pairs([("Account", context.accounts),
                              ("Partition", context.partitions)])
        pairs.append(("Select", context.desc))
        return (pairs + source_pair(specs, host_specs=host_specs)
                + sampled_pair(specs, context.unfinished, average, host_specs))
    pairs = [("User", context.user),
             ("Account", context.account),
             ("Partition", context.partition)]
    pairs.append(("Select", context.desc))
    if context.window:
        pairs.append(("Window", context.window))
    return (pairs + source_pair(specs, host_specs=host_specs)
            + sampled_pair(specs, context.unfinished, average, host_specs))


def gpu_source_line(specs: list | None = None, have_jobstats: bool = True,
                    host_specs: list | None = None, via: str = "") -> str:
    from . import cpu, dcgm
    from . import source as source_module
    if specs is None and not host_specs:
        return ""
    host, gpu = cpu.catalog(), dcgm.catalog()
    gpu_resolution = (gpu.resolved if have_jobstats
                      else source_module.resolve(gpu.metrics, gpu.preference))
    if specs == [] and have_jobstats:
        specs = [spec for spec in gpu.metrics
                 if spec.column in set(dict(gpu_resolution.by_source()).get("jobstats", ()))]
    per_source: dict[str, list[str]] = {}
    for resolution, wanted in (
            (host.resolved if have_jobstats else source_module.resolve(
                host.candidates, host.preference), host_specs),
            (gpu_resolution, specs)):
        if not wanted:
            continue
        shown = {spec.column for spec in wanted}
        for name, columns in resolution.by_source():
            kept = [c for c in columns if c in shown]
            if kept:
                per_source.setdefault(name, []).extend(kept)
    suffix = " (%s)" % via if via else ""
    return ";  ".join("%s <- %s%s" % (" ".join(columns), name, suffix)
                      for name, columns in per_source.items())


def _archive_names(path) -> str:
    entries = [path] if isinstance(path, str) else list(path or ())
    names = []
    for entry in entries:
        name = os.path.basename(str(entry).rstrip("/")) or str(entry)
        if name not in names:
            names.append(name)
    return ", ".join(names)


def elapsed_note(floor: int, kept: int, dropped: int) -> str:
    if floor <= 0:
        return ""
    shown = "%d job(s) shown" % kept
    if dropped:
        excluded = "%d shorter excluded" % dropped
    else:
        excluded = "none were shorter"
    return ("Runtime floor: %s; %s, %s.\n"
            "  --min-elapsed 0s to include them, or e.g. --min-elapsed 2h to raise it."
            % (format_duration(floor), shown, excluded))


def store_note(served: int, live: int, path, why: str = "") -> str:
    if not path:
        return ""
    named = _archive_names(path)
    total = served + live
    if why and not served:
        return ("Store: unavailable (%s); all %d GPU job(s) measured online. "
                "Use --no-store to skip it without waiting." % (why, total))
    trouble = " (%s)" % why if why else ""
    if served and not live:
        return "Store: all %d GPU job(s) from the archive %s%s" % (total, named, trouble)
    if served:
        return ("Store: %d of %d GPU job(s) from the archive %s; %d measured online%s"
                % (served, total, named, live, trouble))
    return ("Store: nothing archived for the %d GPU job(s) here; all measured online (%s)"
            % (total, named))


def source_pair(specs, have_jobstats: bool = True,
                host_specs: list | None = None,
                via: str = "") -> list[tuple[str, str]]:
    line = gpu_source_line(specs, have_jobstats, host_specs, via)
    return [("Source", line)] if line else []


RUNTIME_AVG_FLAG = "--runtime-avg"


def sampled_pair(specs, unfinished: bool, average: bool,
                 host_specs: list | None = None) -> list[tuple[str, str]]:
    if not specs:
        return []
    folded = "averaged over each job's whole runtime"
    if not unfinished or average:
        return [("Sampled", "GPU metrics " + folded)]
    text = ("GPU metrics at their most recent scrape, not averaged; add %s for the"
            " runtime mean" % RUNTIME_AVG_FLAG)
    if host_specs:
        text += "; CPU%/MEM% cumulative either way"
    return [("Sampled", text)]


def averaging_note(folded: bool, pooled: bool = True, short: bool = False) -> str:
    subject = "each job's" if pooled else "this job's"
    if folded:
        if short:
            return ("Averaged over %s whole runtime%s."
                    % (subject, ", pooled by resource-time" if pooled else ""))
        across = (" Pooled across jobs by resource-time, so a 10-hour job weighs ten"
                  " times a 1-hour one." if pooled else " USED is resource-time.")
        return ("Averaged over time: every value above is %s mean over its whole"
                " runtime.%s" % (subject, across))
    if short:
        return ("Not averaged over time: %s most recent scrape. Add %s for runtime means."
                % (subject, RUNTIME_AVG_FLAG))
    across = (" Pooled across jobs by the cores/GB/GPUs each holds now, not by time."
              if pooled else "")
    return ("Not averaged over time: every value above is %s most recent scrape, as of"
            " now.%s Add %s for runtime means."
            % (subject, across, RUNTIME_AVG_FLAG))


def bars_note(folded: bool, pooled: bool = True) -> str:
    if folded:
        return ("bars are the USED share above, averaged over %s whole runtime"
                % ("each job's" if pooled else "the job's"))
    return ("bars are the USED share above at the most recent scrape; add %s to average"
            " over time" % RUNTIME_AVG_FLAG)


def verdict_note() -> str:
    return ("Graded on the most recent scrape, not the whole run; add %s to grade the"
            " runtime mean." % RUNTIME_AVG_FLAG)


def exporter_prefix_cells(values) -> dict[str, str]:
    out: dict[str, str] = {}
    from_jobstats = dcgm.catalog().resolved.from_jobstats
    duty = values.get("GPU%")
    if "GPU%" not in from_jobstats and duty is not None:
        out["GPU%"] = format_by_header("GPU%", duty) + "%"
    if "GMEM_GB" not in from_jobstats:
        used, total = values.get("GMEM_GB"), values.get("GMEM_TOTAL_GB")
        if used is not None and total is not None:
            out["GPU-MEM"] = "%s/%s" % (bytes_to_gb(used * GIB), bytes_to_gb(total * GIB))
            if total:
                out["GMEM%"] = "%.1f%%" % (100.0 * used / total)
    return out


def detail_row_cells(unit, values, runtime: str = "-") -> tuple:
    by_header = {**unit.cells, **exporter_prefix_cells(values)}
    return ((unit.node, unit.unit)
            + tuple(by_header.get(h, "-") for h in UNIT_HEADERS)
            + (runtime,)
            + tuple(format_by_header(h, values.get(h))
                    for h in detail_gpu_headers()))


_RESOURCES = {
    "CPU%": ("Core-hours", "Cores", "cpu", "cpu"),
    "MEM%": ("GB-hours", "GB", "mem", "mem"),
    None: ("GPU-hours", "GPUs", "GPU", "gpu"),
}


WORST_METRICS = metrics.headers_with_role(metrics.WORST)


def _worst_slug(header: str) -> str:
    return metrics.label(header)


JOBSTATS_KEYS: tuple[tuple[str, str], ...] = (
    ("cpu", "CPU%"), ("mem", "MEM%"), ("gpu", "GPU%"), ("gmem", "GMEM%"))
JOBSTATS_HEADERS: tuple[str, ...] = tuple(header for _key, header in JOBSTATS_KEYS)


def _jobstats_value(job_metrics, header: str) -> float | None:
    return job_metrics.value(header) if job_metrics is not None else None


def _resource_of(header: str, hours: bool):
    hourly, counted, name, key = _RESOURCES.get(header, _RESOURCES[None])
    if key == "mem":
        scale = GIB * 3600.0 if hours else float(GIB)
        unit = "GBh" if hours else "GB"
    else:
        scale = 3600.0 if hours else 1.0
        unit = "h" if hours else ""
    return (hourly if hours else counted, unit, scale,
            "Used/%s-hr:" % name if hours else "Used/%s:" % name,
            "UsedPer%sHour" % name.upper() if hours else "UsedPer%s" % name.upper(),
            key)


class EfficiencyTally:
    WORST = DEFAULT_WORST_JOBS

    def __init__(self, header: str, thresholds: "Thresholds", label: str,
                 unit: str, scale: float = 1.0, row: str = "Used/GPU:",
                 csv_row: str = "UsedPerGPU", weight_key: str = "gpu",
                 absolute: bool = False, value_unit: str = "%",
                 worst: int | None = None) -> None:
        self.header = header
        self.thresholds = thresholds
        self.label = label
        self.unit = unit
        self.scale = scale
        self.weight_key = weight_key
        self.row = row
        self.csv_row = csv_row
        self.absolute = absolute
        self.value_unit = value_unit
        self.bands = {band: [0, 0.0] for band in ("red", "yellow", "green")}
        self.used = 0.0
        self.total = 0.0
        self.waste_total = 0.0

    def add(self, jobid: str, user: str, value: float | None, weight: float,
            runtime: str = "-", duration: int | None = None,
            model: str = "") -> None:
        band = self.band_of(value, model)
        if not band or weight <= 0:
            return
        self.bands[band][0] += 1
        self.bands[band][1] += weight
        wasted = self.waste_of(value, weight, model)
        self.used += weight - wasted
        self.total += weight
        self.waste_total += wasted

    def is_wasteful(self, value: float | None, model: str = "") -> bool:
        if value is None:
            return False
        return (value < self.cutoff(model) if self.absolute else
               value < self.thresholds.edge("wasteful", self.header))

    def waste_of(self, value: float, weight: float, model: str = "") -> float:
        if self.absolute:
            return weight if value < self.cutoff(model) else 0.0
        return (1 - value / 100.0) * weight

    def cutoff(self, model: str = "") -> float | None:
        return self.thresholds.for_model(model).power_w

    def graded(self) -> int:
        return sum(count for count, _weight in self.bands.values())

    def band_of(self, value: float | None, model: str = "") -> str:
        return self.thresholds.for_model(model).grade(self.header, value)

    def pooled_band(self) -> str:
        header = self.header if self.header.endswith("%") else _SHARE_HEADER
        return self.thresholds.grade(header, self.pooled())

    def idle(self) -> float:
        return self.total - self.used

    def pooled(self) -> float | None:
        return 100.0 * self.used / self.total if self.total else None

    def _amount(self, weight: float) -> str:
        scale, unit = self._unit()
        value = weight / scale
        if 0 < value < 0.05:
            return "<0.1" + unit
        return ("%.1f" % value).removesuffix(".0") + unit

    def _unit(self) -> tuple[float, str]:
        if self.unit.startswith("GB") and self.total / self.scale >= 10000:
            return self.scale * 1024.0, "TB" + self.unit[2:]
        return self.scale, self.unit

    def band_segments(self, width: int = BAR_WIDTH) -> list[tuple[str, int]]:
        total = self.graded()
        counts = [(band, self.bands[band][0]) for band in BAND_ORDER]
        parts = [(band, n) for band, n in counts if n]
        if not total or not parts:
            return []
        if total <= width:
            return parts
        scaled = [[band, max(1, int(n * width / total)), (n * width / total) % 1.0]
                  for band, n in parts]
        short = width - sum(one[1] for one in scaled)
        for index in sorted(range(len(scaled)), key=lambda i: -scaled[i][2])[:max(0, short)]:
            scaled[index][1] += 1
        while short < 0:
            biggest = max(range(len(scaled)), key=lambda i: scaled[i][1])
            if scaled[biggest][1] <= 1:
                break
            scaled[biggest][1] -= 1
            short += 1
        return [(band, cells) for band, cells, _fraction in scaled]

    def stat_row(self) -> list[tuple[str, str]]:
        used_pct = round(self.pooled()) if self.pooled() is not None else 0
        share = "%d%%" % used_pct
        floor = self.cutoff() if self.absolute else None
        if floor is not None:
            share = "%s >%gW" % (share, floor)
        row = [(self.header, ""),
               ("%s (%s)" % (self._amount(self.used), share), self.pooled_band()),
               ("%d" % self.graded(), "")]
        for band in ("green", "yellow", "red"):
            row.append(("%d" % self.bands[band][0], band))
        return row

    def csv_cells(self) -> list[str]:
        cells = ["metric=%s" % self.header,
                 "allocated=%s" % self._amount(self.total),
                 "used=%s" % self._amount(self.used),
                 "idle=%s" % self._amount(self.idle())]
        for band in ("red", "yellow", "green"):
            jobs, weight = self.bands[band]
            cells.append("%s=%d" % (band, jobs))
            cells.append("%s-amount=%s" % (band, self._amount(weight)))
        return cells


class SummaryRenderer:
    def __init__(self, context: list[tuple[str, str]], options: RenderOptions, out=None,
                 specs: list[MetricSpec] | None = None,
                 footer_only: bool = False, group_by: Sequence[str] = (),
                 provenance: Callable[[], str] | None = None,
                 footer: Callable[[], str] | None = None) -> None:
        self.out = out or sys.stdout
        self.options = options
        self.context = context
        self.provenance = provenance
        self.footer = footer
        self._width: int | None = None
        self.footer_only = footer_only
        self._specs = specs
        self.group_by = tuple(group_by or ())
        self._groups: dict[tuple, SummaryRenderer] = {}
        self.columns = cols_for(summary_columns(specs, options.show_ids), options.view,
                                options.show_dcgm)
        self.headers = [c.header for c in self.columns]
        self.dcgm_headers = [c.header for c in self.columns if c.group == "dcgm"]
        self.writer = csv.writer(self.out, lineterminator="\n") if options.csv else None
        self.count = 0
        self.left_out = 0
        if options.json:
            self.graded: dict[str, tuple[str, tuple[str, ...]]] = {}
        self.sums = {key: [0, 0] for key in ("cpu", "mem", "gpu", "gmem")}
        self.sums_dcgm = {header: [0.0, 0] for header in self.dcgm_headers}
        self.weighted = {key: [0.0, 0.0] for key in ("cpu", "mem", "gpu", "gmem")}
        self.weightable = {spec.header for spec in (specs or [])
                           if spec.agg == "mean" and spec.header in self.dcgm_headers}
        if specs is None:
            self.weightable = set(self.dcgm_headers)
        self.weighted_dcgm = {header: [0.0, 0.0] for header in self.weightable}
        self.temperature_jobs = 0
        self.temperature_value: float | None = None
        self.temperature_max: float | None = None
        self.temperature_max_job = ""
        self.gpu_counts = set()
        self.durations = set()
        self.gpu_total = 0
        self.unweighted = 0
        self.no_jobstats = 0
        self.waste: dict[str, tuple] = {}
        self.models: dict[str, str] = {}
        thresholds = thresholds_of(options)
        hours = options.time_weighted
        self.tallies = {header: EfficiencyTally(header, thresholds,
                                               *_resource_of(header, hours),
                                               worst=options.worst_jobs)
                        for header in self.headers if header.endswith("%")}
        if "POWER_W" in self.headers:
            self.tallies["POWER_W"] = EfficiencyTally(
                "POWER_W", thresholds, *_resource_of("POWER_W", hours),
                absolute=True, value_unit="W", worst=options.worst_jobs)
        self._resolved = tuple(dict.fromkeys(
            (*JOBSTATS_HEADERS, *self.dcgm_headers, *self.tallies)))
        self._started = False
        self._last_values: dict[str, float] = {}
        self._last_model: str = ""
        self._last_failed: list[str] = []
        self.query_failed = 0

    def _line(self, row: dict, color: bool = True, columns=None) -> str:
        cells = []
        for col in (columns or self.columns):
            text = col.fmt.format(str(row.get(col.header, "")))
            band = (self._band(col.header, row.get(col.header),
                               self.models.get(row.get("JOBID", ""), ""))
                    if color else "")
            cells.append(tint(text, band))
        return " ".join(cells)

    def _band(self, header: str, cell, model: str = "") -> str:
        return cell_band(self.options, header, cell, model)

    def _start(self) -> None:
        if self._started:
            return
        self._started = True
        if self.footer_only or not self.options.header:
            return
        if self.options.csv:
            for label, value in self.context:
                self.writer.writerow([label, value])
            self.writer.writerow(self.headers)
        else:
            for label, value in self.context:
                print(fmt_context(label, value), file=self.out)
            if self.group_by:
                return
            header_line = self._line({c.header: c.header for c in self.columns},
                                     color=False)
            print(header_line, file=self.out)
            print("-" * len(header_line), file=self.out)

    def _group_key(self, job: JobRow, depth: int) -> tuple:
        return tuple(str(getattr(job, name, "") or "(none)")
                     for name in self.group_by[:depth])

    def _group_for(self, job: JobRow, depth: int) -> "SummaryRenderer":
        key = self._group_key(job, depth)
        child = self._groups.get(key)
        if child is None:
            child = SummaryRenderer(
                [], self.options, io.StringIO(), specs=self._specs, footer_only=True)
            self._groups[key] = child
        return child

    def _grouped_table(self, total_label: str = "Used:") -> list[str]:
        if not self._groups:
            return []
        labels = {}
        for key in self._groups:
            labels[key] = "  " * (len(key) - 1) + key[-1]
        width = max([len(GROUP_HEADER)] + [len(t) for t in labels.values()])
        columns = [dataclasses.replace(self.columns[0], header=GROUP_HEADER,
                                       fmt="{:<%d}" % width)] + list(self.columns[1:])

        header = self._line({c.header: c.header for c in columns}, color=False,
                            columns=columns)
        lines = [header, "-" * len(header)]
        for key in sorted(self._groups):
            row = dict(self._groups[key].pooled_row())
            row[GROUP_HEADER] = labels[key]
            lines.append(self._line(row, columns=columns))
        used = dict(self.pooled_row())
        used[GROUP_HEADER] = total_label
        lines.append(self._line(used, columns=columns))
        return lines

    def pooled_row(self) -> dict[str, str]:
        row = {c.header: "" for c in self.columns}
        for key, header in (("cpu", "CPU%"), ("mem", "MEM%"),
                            ("gpu", "GPU%"), ("gmem", "GMEM%")):
            total, n = self.weighted[key]
            row[header] = str(round(total / n)) if n else "-"
        if self.options.show_dcgm:
            for header in self.dcgm_headers:
                if header in self.weightable:
                    total, n = self.weighted_dcgm[header]
                else:
                    total, n = self.sums_dcgm[header]
                row[header] = format_by_header(header, total / n) if n else "-"
        return row

    def _value_of(self, job: JobRow, header: str) -> float | None:
        """``header``'s one value for ``job``: what its cell shows, the sums pool and the tallies grade.

        An exporter the source preference chose for the column wins over the stored summary. A
        value that is not a finite number, NaN or an infinity, is unknown, so it is neither
        pooled nor graded.
        """
        exporter = self.options.show_dcgm
        if header in self.dcgm_headers:
            value = job.measured.get(header) if exporter else None
        elif exporter and header in job.overrides:
            value = job.overrides[header]
        else:
            value = _jobstats_value(job.metrics, header)
        return value if value is None or math.isfinite(value) else None

    def _unanswered(self, job: JobRow, effective: Mapping[str, float | None]) -> list[str]:
        """Why each metric the job's grade reads, a voting metric or a floor, is unknown: its
        query failed and no other source gave its figure."""
        thresholds = thresholds_of(self.options)
        read = set(classify_metrics(list(self.tallies), thresholds)) | set(thresholds.floors)
        return [job.failed[h] for h in metrics.in_catalog_order(list(self.tallies))
                if h in read and h in job.failed and effective.get(h) is None]

    def _weights(self, job: JobRow) -> dict[str, float]:
        if not job.found:
            return {"cpu": 0.0, "mem": 0.0, "gpu": 0.0, "gmem": 0.0}
        cores, memory, gpus = job.cores, job.memory, job.gpus
        if not self.options.time_weighted:
            return {"cpu": float(cores), "mem": float(memory),
                    "gpu": float(gpus), "gmem": float(gpus)}
        seconds = job.duration
        if not seconds or seconds <= 0:
            self.unweighted += 1
            return {"cpu": 0.0, "mem": 0.0, "gpu": 0.0, "gmem": 0.0}
        self.durations.add(seconds)
        return {"cpu": cores * seconds, "mem": memory * seconds,
                "gpu": gpus * seconds, "gmem": gpus * seconds}

    def _note_waste(self, jid: str, user: str, values: dict[str, float],
                    weights: dict[str, float], runtime: str = "-",
                    duration: int | None = None, model: str = "") -> None:
        wasted, red = {}, set()
        for header, tally in self.tallies.items():
            value, weight = values.get(header), weights[tally.weight_key]
            if value is None or weight <= 0:
                continue
            wasted[header] = tally.waste_of(value, weight, model)
            if tally.is_wasteful(value, model):
                red.add(header)
        if red:
            self.waste[jid] = (wasted, user, frozenset(red), dict(values),
                               runtime, duration, model)

    GPU_SIDE = tuple(h for h in WORST_METRICS if h != "CPU%")

    GPU_VOTES = tuple(h for h in GPU_SIDE if h != POWER_HEADER)

    def _wasteful_sides(self) -> tuple[list[tuple], list[tuple], list[tuple]]:
        gpu_side = {h for h in self.GPU_VOTES if h in self.tallies}
        cpu_only, gpu_only, both = [], [], []
        for jid, (wasted, user, red, values, runtime, duration,
                  model) in self.waste.items():
            bad_cpu = "CPU%" in red
            bad_gpu = bool(gpu_side) and gpu_side <= red
            if not (bad_cpu or bad_gpu):
                continue
            share = 0.0
            for header in red:
                tally = self.tallies.get(header)
                if tally is not None and tally.waste_total > 0:
                    share += wasted.get(header, 0.0) / tally.waste_total
            row = (share, user, jid, values, runtime, duration, model)
            (both if bad_cpu and bad_gpu else cpu_only if bad_cpu else gpu_only).append(row)
        for group in (cpu_only, gpu_only, both):
            group.sort(key=lambda item: (-item[0], item[2]))
        return cpu_only, gpu_only, both

    def _side_rows(self, heading: str, rows: list[tuple], criteria: str = "") -> list[str]:
        if not rows:
            return ["%s (0): %s" % (heading, criteria)]
        columns = ("CPU%",) + self.GPU_SIDE
        headers = ("USER", "JOBID") + columns + ("RUNTIME",)
        table = []
        for _share, user, jid, values, runtime, duration, _model in rows:
            cells = [user, jid]
            cells += ["-" if values.get(h) is None else "%d" % round(values[h])
                      for h in columns]
            cells.append(runtime)
            table.append((cells, (duration or 0) > self.options.long_running))
        widths = [max(len(headers[i]), max(len(c[0][i]) for c in table))
                  for i in range(len(headers))]
        last = len(widths) - 1
        out = ["%s (%d): %s" % (heading, len(rows), criteria)]
        out.append("  " + "  ".join(
            h if i == last else h.ljust(widths[i]) for i, h in enumerate(headers)))
        for cells, long_running in table:
            padded = [c if i == last else c.ljust(widths[i]) for i, c in enumerate(cells)]
            rest = "  ".join(padded[1:])
            if self.options.color:
                rest = tint(rest, "long_running" if long_running else "wasteful")
            out.append("  " + padded[0] + "  " + rest)
        return out

    def _floor_text(self, thresholds, models) -> str:
        """Per-model floor. A mixed selection prints no single number."""
        seen = {thresholds.for_model(m).floor_of(POWER_HEADER) for m in (models or {""})}
        seen.discard(None)
        if len(seen) == 1:
            return "%gW" % seen.pop()
        return "its model's floor"

    def _criteria(self, headers: tuple[str, ...], join: str = ", ",
                  models: Sequence[str] = ()) -> str:
        thresholds = thresholds_of(self.options)
        parts = []
        for header in headers:
            if header == POWER_HEADER:
                parts.append("%s < %s" % (_worst_slug(header),
                                          self._floor_text(thresholds, models)))
                continue
            unit = self.tallies[header].value_unit if header in self.tallies else "%"
            parts.append("%s < %g%s" % (_worst_slug(header),
                                        thresholds.edge("wasteful", header), unit))
        return join.join(parts)

    def _category_of(self, job: JobRow, values: dict[str, float], unknown: list[str]) -> str:
        """The grade the one-job Efficiency line gives, or no-data where it gives none."""
        if not job.has_summary or unknown:
            return NO_DATA
        graded = self._graded(values, job.model)
        return graded[0] if graded and graded[0] else NO_DATA

    def add(self, rows: list[JobRow]) -> None:
        self._start()
        options = self.options
        do_dcgm = options.show_dcgm
        if options.view == "gpu":
            rows = [r for r in rows if r.gpus]
        for job in rows:
            effective = {header: self._value_of(job, header) for header in self._resolved}
            values = {header: effective[header] for header in self.tallies
                      if effective[header] is not None}
            unknown = self._unanswered(job, effective) if job.has_summary else []
            if (options.categories
                    and self._category_of(job, values, unknown) not in options.categories):
                self.left_out += 1
                continue
            self.count += 1
            temperature = effective.get("TEMP_C")
            if temperature is not None:
                self.temperature_jobs += 1
                self.temperature_value = temperature
            peak = effective.get("TEMPmax_C")
            if peak is not None and (self.temperature_max is None or peak > self.temperature_max):
                self.temperature_max = peak
                self.temperature_max_job = job.jobid
            if options.json:
                category = self._category_of(job, values, unknown)
                graded = self._graded(values, job.model) if category != NO_DATA else None
                self.graded[job.jobid] = (category, tuple(graded.ballot) if graded else ())
            row = {
                "JOBID": job.jobid,
                "USER": job.user,
                "STATE": job.state,
                "NODE": job.nodes,
                "#GPU": str(job.gpus) if job.gpus else "-",
                "RUNTIME": job.runtime,
                "PARTITION": job.partition or "-",
                "GPU_TYPE": short_gpu_model(job.gpu_model) or "-",
            }
            row.update(extra_id_cells(job, self.options.show_ids))
            weights = self._weights(job)
            if not job.has_summary:
                for col in JOBSTATS_HEADERS:
                    row[col] = "-"
            else:
                for key, col in JOBSTATS_KEYS:
                    value = effective[col]
                    if do_dcgm and col in job.overrides:
                        row[col] = format_by_header(col, value)
                    else:
                        row[col] = "-" if value is None else str(value)
                    if value is not None:
                        self.sums[key][0] += value
                        self.sums[key][1] += 1
                        if weights[key]:
                            self.weighted[key][0] += value * weights[key]
                            self.weighted[key][1] += weights[key]
                        if key == "gpu" and job.gpus:
                            self.gpu_total += job.gpus
                            self.gpu_counts.add(job.gpus)
            if do_dcgm:
                for header in self.dcgm_headers:
                    value = effective[header]
                    row[header] = format_by_header(header, value)
                    if value is not None:
                        self.sums_dcgm[header][0] += value
                        self.sums_dcgm[header][1] += 1
                        if weights["gpu"] and header in self.weightable:
                            self.weighted_dcgm[header][0] += value * weights["gpu"]
                            self.weighted_dcgm[header][1] += weights["gpu"]
            if not job.has_summary:
                self.no_jobstats += 1
            else:
                self.models[job.jobid] = job.model
                self._last_values, self._last_model = values, job.model
                self._last_failed = unknown
                for header, tally in self.tallies.items():
                    tally.add(job.jobid, job.user, values.get(header),
                              weights[tally.weight_key], job.runtime,
                              job.duration, model=job.model)
                if unknown:
                    self.query_failed += 1
                else:
                    self._note_waste(job.jobid, job.user, values, weights,
                                     job.runtime, job.duration, model=job.model)
            if self.group_by and not options.csv:
                for depth in range(1, len(self.group_by) + 1):
                    self._group_for(job, depth).add([job])
                continue
            if self.footer_only:
                continue
            if options.csv:
                self.writer.writerow([row[h] for h in self.headers])
            else:
                print(self._line(row), file=self.out)
        self.out.flush()

    def finish(self) -> None:
        self._start()
        options = self.options
        if self.count == 0:
            if options.header and not options.csv and self.left_out:
                print("  (no job in this selection is graded %s; %d left out)"
                      % (", ".join(sorted(options.categories)), self.left_out), file=self.out)
            elif options.header and not options.csv:
                print("  (no GPU jobs in this selection)", file=self.out)
            if not self.footer_only:
                print_footer(self.footer, self.out)
            return
        alone = self.count == 1

        used_row = self.pooled_row()
        temperature_mean = (format_by_header("TEMP_C", self.temperature_value) if alone
                            else used_row.get("TEMP_C", "-"))
        if temperature_mean in ("", "-") and self.sums_dcgm.get("TEMP_C", [0, 0])[1]:
            total, n = self.sums_dcgm["TEMP_C"]
            temperature_mean = format_by_header("TEMP_C", total / n)
        temperature_max = format_by_header("TEMP_C", self.temperature_max)

        stats = [self.tallies[h] for h in self.headers
                 if h in self.tallies and self.tallies[h].total]
        lead = next((t for t in (self.tallies.get("GPU%"), self.tallies.get("CPU%"))
                     if t is not None and t.total), None)
        if lead is None and stats:
            lead = stats[0]
        counts = ["cpu-jobs=%d" % self.sums["cpu"][1]]
        if options.view != "cpu":
            counts.append("gpu-jobs=%d" % self.sums["gpu"][1])
            if self.gpu_total:
                counts.append("gpus=%d" % self.gpu_total)
        if self.unweighted:
            counts.append("no-runtime=%d" % self.unweighted)
        if self.no_jobstats:
            counts.append("no-jobstats=%d" % self.no_jobstats)
        if self.query_failed:
            counts.append("query-failed=%d" % self.query_failed)
        if self.left_out:
            counts.append("left-out=%d" % self.left_out)

        def padded(label, cells):
            return ([label] + cells + [""] * len(self.headers))[:len(self.headers)]

        if options.csv:
            if not alone:
                used_row["JOBID"] = lead.csv_row if lead else "Used"
                self.writer.writerow([used_row[h] for h in self.headers])
            for one in stats:
                self.writer.writerow(padded("Stat" + one.header, one.csv_cells()))
            if self.temperature_jobs:
                self.writer.writerow(padded("StatTEMP_C", [
                    "metric=TEMP_C", "mean=%s" % temperature_mean,
                    "max=%s" % (temperature_max if self.temperature_max is not None else ""),
                    "max-job=%s" % self.temperature_max_job, "jobs=%d" % self.temperature_jobs]))
            if alone:
                return
            columns = ("CPU%",) + self.GPU_SIDE
            cpu_only, gpu_only, both = self._wasteful_sides()
            for label, group in (("CpuOnly", cpu_only), ("GpuOnly", gpu_only),
                                 ("WastefulAll", both)):
                for _share, user, jid, values, runtime, _duration, _model in group:
                    self.writer.writerow(padded(label, [user, jid] + [
                        "" if values.get(h) is None else "%d" % round(values[h])
                        for h in columns] + [runtime]))
            self.writer.writerow(padded("Jobs", counts))
        else:
            if self.group_by:
                for line in self._grouped_table(lead.row if lead else "Used:"):
                    print(line, file=self.out)
            used_row["JOBID"] = lead.row if lead else "Used:"
            if not (alone or self.group_by):
                print(self._line(used_row), file=self.out)
            summary = self._stat_table(stats, pooled=not alone)
            if self.temperature_jobs:
                temperature = "GPU temperature: mean %s C, max %s" % (
                    temperature_mean, temperature_max)
                if self.temperature_max is not None:
                    temperature += " C"
                    if not alone:
                        temperature += " (job %s)" % self.temperature_max_job
                if not alone:
                    temperature += ", over %d jobs" % self.temperature_jobs
                if summary:
                    summary.append("")
                summary.append(temperature)

            problems = []
            if not alone:
                cpu_only, gpu_only, both = self._wasteful_sides()

                def edges(group):
                    models = [row[6] for row in group]
                    return (self._criteria(("CPU%",), models=models),
                            self._criteria(self.GPU_VOTES, join=" and ", models=models))

                built = [("CPU only", cpu_only,
                          "%s, GPU measures not all wasteful" % edges(cpu_only)[0]),
                         ("GPU only", gpu_only,
                          "%s, CPU fine" % edges(gpu_only)[1]),
                         ("Wasteful CPU and GPU", both,
                          "%s and %s" % edges(both))]
                if any(group for _h, group, _c in built):
                    for heading, group, criteria in built:
                        block = self._side_rows(heading, group, criteria)
                        if problems:
                            problems.append("")
                        problems.extend(block)
                if problems:
                    problems.append("")
                problems.append("Jobs: %s" % "  ".join(counts))

            if not self.footer_only:
                print_provenance(self.provenance, self.out)

            built = {"metrics": ("Summary by metric", summary),
                     "efficiency": ("Average efficiency  (filled = used, gray = idle)",
                                    self._bar_lines(stats, pooled=not alone)),
                     "problems": ("Problem jobs", problems)}
            self._print_sections([built[name] for name in options.sections])
            if alone and (self._last_values or self._last_failed):
                self._print_efficiency()
        if not self.footer_only:
            print_footer(self.footer, self.out)

    def _graded(self, values: dict[str, float], model: str):
        """``(verdict, ballot, thresholds, floor_readings)`` for one job, or None with no ballot."""
        return grade_of(values, model, thresholds_of(self.options))

    def _print_efficiency(self) -> None:
        if self._last_failed:
            print(file=self.out)
            print("Efficiency: unknown: %s. A metric whose query failed is unknown, not absent, "
                  "so no grade is given without it." % "; ".join(self._last_failed),
                  file=self.out)
            return
        options = self.options
        graded = self._graded(self._last_values, self._last_model)
        if graded is None:
            return
        verdict, ballot, thresholds, floor_readings = graded
        categories = CATEGORIES
        judged = metrics.in_catalog_order(ballot)
        role = next((r for n, r in categories if n == verdict), "")
        label = tier_range(verdict, thresholds, judged)
        floors_applied = [h for h, v in floor_readings.items() if v is not None]
        desc = classify_description(judged, floors_applied, thresholds)
        text = ("Efficiency: %s (%s)" % (verdict, label) if label
               else "Efficiency: %s" % verdict)
        print(file=self.out)
        print("Graded %s." % desc, file=self.out)
        if not options.time_weighted:
            print(verdict_note(), file=self.out)
        print(tint(text, role) if options.color and role else text, file=self.out)
        for line in _doubt_lines(uncorroborated(self._last_values, thresholds)):
            print(line, file=self.out)

    STAT_HEADERS = ("METRIC", "USED", "JOBS", "GOOD", "OK", "BAD", "BANDS")

    STAT_CUTOFFS = ("GOOD above %(yellow)g%%, OK above %(red)g%%, BAD otherwise;")
    STAT_PER_METRIC = "each metric's own OK/GOOD edges: %s;"
    STAT_LEGEND = (
        "JOBS is how many jobs reported the metric and GOOD/OK/BAD sum to it, so the"
        " total differs per row wherever coverage does. Banded by %(cutoffs)s POWER_W is"
        " GOOD above %(power)g W and BAD below, never OK.",
        "BANDS draws those counts, %(glyphs)s: one cell per job while they fit,"
        " shares of the bar above that, and a band with any jobs at all keeps a cell.",
        "USED is the resource-time that did work, over what was allocated;"
        " for POWER_W, the time spent above that watt floor.",
        "the counts locate the waste and USED measures it: no BAD jobs but a low USED"
        " means every job wastes a little, rather than a few jobs wasting a lot",
    )
    STAT_LEGEND_SHORT = (
        "%(averaging)s Banded by %(cutoffs)s with a %(power)g W floor for POWER_W.",
        "--explain says how to read the columns and the bands.",
    )
    LEGEND_WIDTH = 128

    MIN_BAND_BAR = 3

    MIN_LAYOUT = 40

    def _fits(self, ceiling: int) -> int:
        if self._width is None:
            self._width = terminal_width(self.out, default=0)
        width = self._width or ceiling
        return min(ceiling, max(self.MIN_LAYOUT, width))

    def _cutoff_phrase(self, thresholds: "Thresholds", headers: list[str]) -> str:
        graded = [h for h in headers if h.endswith("%")]
        pairs = {h: (thresholds.edge("inefficient", h), thresholds.edge("improvement", h))
                 for h in graded}
        if len(set(pairs.values())) <= 1:
            bad, not_bad = (pairs[graded[0]] if graded
                            else (thresholds.edge("inefficient", ""),
                                  thresholds.edge("improvement", "")))
            return self.STAT_CUTOFFS % {"red": bad, "yellow": not_bad}
        each = ", ".join("%s %g/%g" % (h, bad, not_bad)
                         for h, (bad, not_bad) in pairs.items())
        return self.STAT_PER_METRIC % each

    def _legend(self, headers: list[str] | None = None,
                pooled: bool = True) -> list[str]:
        mode = self.options.legend
        if mode == LEGEND_OFF:
            return []
        thresholds = thresholds_of(self.options)
        values = {"cutoffs": self._cutoff_phrase(thresholds, headers or []),
                  "power": thresholds.power_w,
                  "glyphs": ", ".join("%s %s" % (BAND_GLYPH[band], band.upper())
                                      for band in BAND_ORDER)}
        if mode == LEGEND_FULL:
            lines_wanted = [line for line in self.STAT_LEGEND
                            if self._wants_bands() or "%(glyphs)s" not in line]
            legend = [averaging_note(self.options.time_weighted, pooled)] \
                + [line % values for line in lines_wanted]
        else:
            values["averaging"] = averaging_note(self.options.time_weighted, pooled,
                                                 short=True)
            legend = [line % values for line in self.STAT_LEGEND_SHORT]
        room = max(self.MIN_LAYOUT, self._fits(self.LEGEND_WIDTH) - 2)
        lines = []
        for line in legend:
            lines.extend(textwrap.wrap(line, room, subsequent_indent="  ",
                                       break_on_hyphens=False) or [""])
        return lines

    def _print_sections(self, sections: list[tuple[str, list[str]]]) -> None:
        number = 0
        for title, lines in sections:
            if not lines:
                continue
            number += 1
            print(file=self.out)
            if self.options.header:
                heading = "%d. %s" % (number, title)
                print(heading, file=self.out)
                width = max([len(_ESC_RE.sub("", ln)) for ln in lines] + [len(heading)])
                print("-" * width, file=self.out)
            for line in lines:
                print(line, file=self.out)

    def _bar_lines(self, stats: list["EfficiencyTally"],
                   pooled: bool = True) -> list[str]:
        if not self.options.plot_avgeff or self.options.csv:
            return []
        bars = self._eff_bars(stats)
        if bars and self.options.header:
            width = max(len(_ESC_RE.sub("", line)) for line in bars)
            note = ["  " + line for line in
                    textwrap.wrap(bars_note(self.options.time_weighted, pooled),
                                  max(40, width - 2), subsequent_indent="  ",
                                  break_on_hyphens=False)]
            bars = note + bars
        return bars

    def _eff_bars(self, stats: list["EfficiencyTally"]) -> list[str]:
        items = []
        for one in stats:
            used = one.pooled()
            if used is not None and not one.absolute:
                items.append((one.header, used,
                              one.band_of(used) if self.options.color else ""))
        return bar_lines(items)

    def _wants_bands(self) -> bool:
        return bool(self.options.plot_avgeff) and not self.options.csv

    def _stat_headers(self) -> tuple[str, ...]:
        return (self.STAT_HEADERS if self._wants_bands()
                else tuple(h for h in self.STAT_HEADERS if h != "BANDS"))

    def _band_bar(self, tally: "EfficiencyTally", width: int = BAR_WIDTH) -> str:
        segments = tally.band_segments(width)
        if not segments:
            return ""
        colour = self.options.color
        return "".join(tint(BAND_GLYPH[band] * cells, band if colour else "")
                       for band, cells in segments)

    def _stat_table(self, stats: list["EfficiencyTally"],
                    pooled: bool = True) -> list[str]:
        if not stats:
            return []
        rows = [one.stat_row() for one in stats]
        headers = self._stat_headers()
        widths = [max(len(headers[i]), max(len(r[i][0]) for r in rows))
                  for i in range(len(rows[0]))]
        if self._wants_bands():
            text = sum(widths) + 2 * len(widths)
            room = self._fits(BAR_WIDTH + text) - text
            bar = min(BAR_WIDTH, room)
            if bar >= self.MIN_BAND_BAR:
                for one, row in zip(stats, rows):
                    row.append((self._band_bar(one, bar), ""))
                widths.append(max(len(headers[-1]),
                                  max(len(r[-1][0]) for r in rows)))
            else:
                headers = tuple(h for h in headers if h != "BANDS")
        out = []
        last = len(widths) - 1
        if self.options.header:
            out.append("  ".join(h if i == last else h.ljust(widths[i])
                                 for i, h in enumerate(headers)))
        for row in rows:
            cells = []
            for i, ((text, band), width) in enumerate(zip(row, widths)):
                cell = text if i == last else text.ljust(width)
                cells.append(tint(cell, band if self.options.color else ""))
            out.append("  ".join(cells))
        if self.options.header:
            out.extend("  " + line
                       for line in self._legend([one.header for one in stats], pooled))
        return out


class DetailRenderer:
    def __init__(self, context: list[tuple[str, str]], options: RenderOptions, out=None,
                 level: str = GPU_LEVEL, specs: list[MetricSpec] | None = None,
                 total: int = 1,
                 provenance: Callable[[], str] | None = None,
                 footer: Callable[[], str] | None = None) -> None:
        self.out = out or sys.stdout
        self.options = options
        self.context = context
        self.level = level
        self.total = total
        self.provenance = provenance
        self.footer = footer
        self.aggregate = (SummaryRenderer(context, options, self.out, specs=specs,
                                          footer_only=True)
                          if total > 1 and not options.csv else None)
        self.columns = cols_for(detail_columns(level), options.view, options.show_dcgm)
        self.writer = csv.writer(self.out, lineterminator="\n") if options.csv else None
        self.count = 0
        self.nodes_seen = set()
        self.matched = 0
        self._started = False

    def _line(self, cells, model: str = "") -> str:
        return " ".join(
            tint(c.fmt.format(str(cells[c.index])),
                 cell_band(self.options, c.header, cells[c.index], model))
            for c in self.columns)

    def _header_line(self) -> str:
        return " ".join(c.fmt.format(c.header) for c in self.columns)

    def _start(self) -> None:
        if self._started:
            return
        self._started = True
        if not self.options.header:
            return
        if self.options.csv:
            for label, value in self.context:
                self.writer.writerow([label, value])
            self.writer.writerow(
                ["JOBID"] + [c.header for c in extra_id_columns(self.options.show_ids)]
                + [c.header for c in self.columns])
        else:
            for label, value in self.context:
                print(fmt_context(label, value), file=self.out)
            print(file=self.out)

    def _rows_for(self, job: JobRow):
        node_level = self.level == NODE_LEVEL
        all_units = job.node_rows if node_level else job.gpu_rows
        if not self.options.show_dcgm:
            def values_for(_unit):
                return {}
        elif node_level:
            def values_for(unit):
                return job.per_node.get(unit.node, {})
        else:
            def values_for(unit):
                return job.per_gpu.get((unit.node, str(unit.unit)), {})
        self.nodes_seen.update(u.node for u in all_units)
        units = ([u for u in all_units if u.node == self.options.nodename]
                 if self.options.nodename else all_units)
        rows = [detail_row_cells(u, values_for(u), job.runtime) for u in units]
        self.matched += len(rows)
        return rows

    def add(self, rows: list[JobRow]) -> None:
        self._start()
        options = self.options
        if options.view == "gpu":
            rows = [r for r in rows if r.gpus]
        self.count += len(rows)
        if options.csv:
            for job in rows:
                extra = extra_id_cells(job, options.show_ids)
                lead = [job.jobid] + [extra[c.header]
                                      for c in extra_id_columns(options.show_ids)]
                for row in self._rows_for(job):
                    self.writer.writerow(lead + [row[c.index] for c in self.columns])
        else:
            for job in rows:
                extra = extra_id_cells(job, options.show_ids)
                print("Job %s  [%s]  %s%s"
                      % (job.jobid, job.state, job.name,
                         "".join("  %s" % extra[c.header]
                                 for c in extra_id_columns(options.show_ids))),
                      file=self.out)
                unit_rows = self._rows_for(job)
                if not unit_rows:
                    print("  (no jobstats data)\n", file=self.out)
                    continue
                header_line = self._header_line()
                print("  " + header_line, file=self.out)
                print("  " + "-" * len(header_line), file=self.out)
                for row in unit_rows:
                    print("  " + self._line(row, job.model), file=self.out)
                if self.aggregate is None:
                    for line in self._unit_charts(unit_rows):
                        print(line, file=self.out)
                print(file=self.out)
        if self.aggregate is not None:
            self.aggregate.add(rows)
        self.out.flush()

    def _unit_charts(self, rows) -> list[str]:
        if not self.options.plot_avgeff or self.options.csv or not rows:
            return []
        metrics = [c for c in self.columns
                   if c.header.endswith("%") and c.header not in ("GPU",)]
        if not metrics:
            return []
        nodes = list(dict.fromkeys(row[_NODE_INDEX] for row in rows))
        by_gpu = len(nodes) == 1 and self.level != NODE_LEVEL
        if by_gpu:
            groups = [("GPU %s" % row[_GPU_INDEX], [row]) for row in rows]
            title = "Efficiency by GPU on %s" % nodes[0]
        else:
            groups = [(node, [r for r in rows if r[_NODE_INDEX] == node])
                      for node in nodes]
            title = "Efficiency by node"
        blocks = []
        for label, members in groups:
            items = []
            for col in metrics:
                values = [v for v in (cell_value(r[col.index]) for r in members)
                          if v is not None]
                if not values:
                    continue
                mean = sum(values) / len(values)
                items.append((col.header, mean,
                              cell_band(self.options, col.header, mean)))
            if items:
                blocks.append(["    " + label] + bar_lines(items, indent="      "))
        if not blocks:
            return []
        return ["", "  %s  (filled = used, gray = idle)" % title] + in_columns(
            blocks, available=terminal_width(self.out))

    def finish(self) -> None:
        self._start()
        if self.options.nodename and not self.matched:
            raise no_such_node(self.options.nodename, self.nodes_seen)
        if self.count == 0 and not self.options.csv:
            print("(no GPU jobs in this selection)", file=self.out)
            return
        print_provenance(self.provenance, self.out)
        if self.aggregate is not None:
            self.aggregate.finish()
        print_footer(self.footer, self.out)


def summarize(rows: list[JobRow], context: list[tuple[str, str]],
              options: RenderOptions, out=None) -> None:
    renderer = SummaryRenderer(context, options, out)
    renderer.add(rows)
    renderer.finish()


def detail(rows: list[JobRow], context: list[tuple[str, str]],
           options: RenderOptions, out=None) -> None:
    renderer = DetailRenderer(context, options, out, total=len(rows))
    renderer.add(rows)
    renderer.finish()


def _csv_reading(value: float | None, decimals: int) -> str:
    """A reading as a series CSV cell: empty where none was measured, and ``nan`` where the
    reading was not a finite number, which is unknown rather than absent."""
    if value is not None and not math.isfinite(value):
        return _csvtable.INVALID
    return format_number(value, decimals, missing="")


def dcgm_timeseries(collected, specs: list[MetricSpec], options: RenderOptions,
                    out=None) -> None:
    out = out or sys.stdout
    columns = columns_for(specs)
    writer = csv.writer(out, lineterminator="\n")
    wrote_header = False

    def write(row) -> None:
        nonlocal wrote_header
        if options.header and not wrote_header:
            writer.writerow(TS_ID_COLUMNS
                            + [header for _key, header, _dec in columns])
            wrote_header = True
        writer.writerow(row)

    for job in collected:
        rows = []
        for uuid, (node, minor, model) in job.gpus.items():
            samples = job.gpu.get(uuid, {})
            for stamp in sorted(samples):
                cells = samples[stamp]
                rows.append((node, gpu_minor_key(minor), stamp,
                             [job.jobid, job.user, stamp,
                              time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stamp)),
                              node, minor, model]
                             + [_csv_reading(cells.get(h), d) for _k, h, d in columns]))
        for _, _, _, row in sorted(rows, key=lambda x: (x[0], x[1], x[2])):
            write(row)


def _cgroup_cells(cells: dict, specs: list[CgroupSpec]) -> list[str]:
    return [_csv_reading(cells.get(spec.header), spec.decimals) for spec in specs]


def cpu_timeseries(collected, options: RenderOptions, out=None) -> None:
    out = out or sys.stdout
    writer = csv.writer(out, lineterminator="\n")
    cgroup = chosen_specs(options.cgroup_specs)
    wrote_header = False

    def write(row) -> None:
        nonlocal wrote_header
        if options.header and not wrote_header:
            writer.writerow(TS_ID_COLUMNS + [spec.header for spec in cgroup])
            wrote_header = True
        writer.writerow(row)

    for job in collected:
        rows = []
        for host in job.hosts:
            for stamp in sorted(job.host.get(host, {})):
                rows.append((host, stamp,
                             [job.jobid, job.user, stamp,
                              time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stamp)),
                              host, "", ""]
                             + _cgroup_cells(job.host[host][stamp], cgroup)))
        for _, _, row in sorted(rows, key=lambda x: (x[0], x[1])):
            write(row)


def _write_table(table: SeriesTable, options: RenderOptions, out=None,
                 header_first: bool = False) -> None:
    """``table`` as CSV, each reading rounded as its column says.

    With ``options.header`` the header comes before the first row, or before any row at all
    when ``header_first``.
    """
    writer = csv.writer(out or sys.stdout, lineterminator="\n")
    named = len(table.ids)
    decimals = [dec for _header, dec in table.values]
    pending = options.header
    if pending and header_first:
        writer.writerow(table.headers)
        pending = False
    for row in table.rows:
        if pending:
            writer.writerow(table.headers)
            pending = False
        writer.writerow(row[:named] + [_csv_reading(value, dec)
                                       for value, dec in zip(row[named:], decimals)])


def combined_timeseries(collected, specs: list[MetricSpec], options: RenderOptions,
                        out=None) -> None:
    _write_table(combined_table(collected, specs, options.cgroup_specs, options.uuids),
                 options, out)


_REDUCER_NAME = {"avg": "mean", "max": "peak", "delta": "delta"}


TS_STAT_TAIL = ("METRIC", "N", "MIN", "MEAN", "MAX", "LAST")


def unit_headers(level: str, multi_job: bool) -> tuple[str, ...]:
    if level == "job":
        return ("JOBID", "NODES", "GPUS")
    job = ("JOBID",) if multi_job else ()
    return job + (("NODE", "GPUS") if level == "node" else ("NODE:GPU",))


def timeseries_eff(rows: list[dict], columns: list[str], options: "RenderOptions",
                        out=None, level: str = "job", show_all: bool = False,
                        runtimes: Mapping[str, JobRuntime] | None = None,
                        failed: Mapping[str, Mapping[str, str]] | None = None) -> None:
    """Each unit sorted into its efficiency category; one whose job had a query fail for a
    metric its verdict reads is no-data, as is one where such a metric has no valid reading
    and one younger than the window."""
    out = out or sys.stdout
    found = classify_units(rows, columns, options, level, runtimes, failed)
    voting, reported, thresholds, verdicts = found
    if options.categories:
        verdicts = [v for v in verdicts if v.label in options.categories]
        show_all = show_all or "good" in options.categories
    unit = {"gpu": "GPUs", "node": "nodes"}.get(level, "jobs")

    categories = CATEGORIES
    categories = categories + ((NO_DATA, NO_DATA),)

    rank_key = ((lambda v: v.best_gpu) if any(m != "CPU%" for m in voting)
                else (lambda v: v.key))

    if options.csv:
        writer = csv.writer(out, lineterminator="\n")
        if options.header:
            writer.writerow(["JOBID", "USER"] + reported + ["LABEL"])
        order = {name: i for i, (name, _c) in enumerate(categories)}
        for one in sorted(verdicts, key=lambda v: (order[v[0]], rank_key(v))):
            writer.writerow([one.key[0], one.found["user"]]
                            + ["%.1f" % one.means[m] if m in one.means else ""
                               for m in reported]
                            + [one.label])
        out.flush()
        return

    if options.header:
        desc = classify_description(
            voting, [h for h in thresholds.floors if h in columns], thresholds)
        if options.categories:
            desc += "; only " + ", ".join(sorted(options.categories))
        print("  %d %s, %s" % (len(verdicts), unit, desc), file=out)
        print(file=out)

    multi_job = len({r.get("JOBID", "?") for r in rows}) > 1
    extra_headers = tuple(h for h in ("POWER_W",) if h not in voting)
    aged = bool(runtimes)
    ident = ("USER", "RUNTIME") if aged else ("USER",)
    headers = unit_headers(level, multi_job) + ident + tuple(voting) + extra_headers

    def cells_for(key, found, means) -> tuple[str, ...]:
        named = (found["user"],)
        if aged:
            runtime = runtimes.get(key[0])
            named += (format_elapsed(runtime.elapsed if runtime else None),)
        return (unit_values(level, multi_job, key, found) + named
                + tuple("%.1f" % means[m] if m in means else "-" for m in voting)
                + tuple("%.0f" % means[h] if h in means else "-" for h in extra_headers))

    table = {id(v): cells_for(v[1], v[2], v[3]) for v in verdicts}
    widths = [max(len(headers[i]), max((len(c[i]) for c in table.values()), default=0))
              for i in range(len(headers))]
    text_cols = len(unit_headers(level, multi_job)) + len(ident)

    def row_text(cells) -> str:
        return "  ".join(c.ljust(widths[i]) if i < text_cols else c.rjust(widths[i])
                         for i, c in enumerate(cells)).rstrip()

    by_name: dict[str, list] = {}
    for verdict in verdicts:
        by_name.setdefault(verdict[0], []).append(verdict)
    for name, role in categories:
        found = by_name.get(name, [])
        if not found:
            continue
        if name == NO_DATA:
            young = sum(1 for v in found if v.withheld == YOUNG)
            unanswered = sum(1 for v in found if v.withheld == UNANSWERED)
            unread = sum(1 for v in found if v.withheld == UNREAD)
            kinds = [(n, text) for n, text in ((young, "younger than the window"),
                                               (unanswered, "a query failed"),
                                               (unread, UNREAD),
                                               (len(found) - young - unanswered - unread,
                                                "not measured")) if n]
            reason = (kinds[0][1] if len(kinds) == 1
                      else ", ".join("%d %s" % kind for kind in kinds))
            heading = "%s (%s)  %d %s" % (name, reason, len(found), unit)
        else:
            heading = "%s (%s)  %d %s" % (name, tier_criteria(name, voting, thresholds),
                                          len(found), unit)
        print("  " + (tint(heading, role) if options.color else heading), file=out)
        if name == "good" and not show_all:
            print("    (--eff all to list them)", file=out)
            continue
        if options.header:
            print("    " + row_text(headers), file=out)
        for verdict in sorted(found, key=rank_key):
            print("    " + row_text(table[id(verdict)]), file=out)
        print(file=out)
    out.flush()


def timeseries_stats_table(rows: list[dict], metrics: list[str], level: str = "gpu") -> tuple:
    """The lead headers and computed statistics for each unit and metric."""
    groups = pool_samples(sorted(rows, key=lambda row: epoch_of(row) or 0), metrics, level)

    multi_job = len({r.get("JOBID", "?") for r in rows}) > 1
    lead = unit_headers(level, multi_job)

    table = []
    for key, found in sorted(groups.items(), key=lambda item: unit_order(item[0])):
        model = job_model({k: {MODEL_KEY: m} for k, m in found["models"].items()})
        for metric in metrics:
            values = found["values"].get(metric)
            if not values:
                continue
            mean = sum(values) / len(values)
            table.append((unit_values(level, multi_job, key, found), metric, len(values),
                          min(values), mean, max(values), values[-1], model))
    return lead, table


def timeseries_stats(rows: list[dict], metrics: list[str], options: "RenderOptions",
                     out=None, level: str = "gpu") -> None:
    """Each unit's N, MIN, MEAN, MAX and LAST per metric, LAST being its newest reading."""
    out = out or sys.stdout
    lead, table = timeseries_stats_table(rows, metrics, level)
    headers = lead + TS_STAT_TAIL
    if not table:
        print("No samples to summarize.", file=sys.stderr)
        return

    cells = [tuple(label) + (metric, str(n), "%.1f" % low, "%.1f" % mean,
                             "%.1f" % high, "%.1f" % last)
             for label, metric, n, low, mean, high, last, _model in table]
    if options.csv:
        writer = csv.writer(out, lineterminator="\n")
        if options.header:
            writer.writerow(headers)
        for row in cells:
            writer.writerow(list(row))
        out.flush()
        return

    text_cols = len(lead) + 1
    widths = [max(len(headers[i]), max(len(r[i]) for r in cells))
              for i in range(len(headers))]
    mean_at = len(lead) + 3
    if options.header:
        print("  " + "  ".join(h.ljust(widths[i]) if i < text_cols else h.rjust(widths[i])
                               for i, h in enumerate(headers)), file=out)
    for row, entry in zip(cells, table):
        painted = [cell.ljust(widths[i]) if i < text_cols else cell.rjust(widths[i])
                   for i, cell in enumerate(row)]
        painted[mean_at] = tint(painted[mean_at],
                                cell_band(options, entry[1], entry[4], entry[7]))
        print("  " + "  ".join(painted).rstrip(), file=out)
    out.flush()


def running_timeseries(jobs: dict[int, RunningJob], samples: dict[str, dict[int, dict]],
                    gpus: dict[str, Gpu], specs: list[MetricSpec],
                    options: RenderOptions, out=None) -> None:
    out = out or sys.stdout
    columns = build_columns(specs)
    derived = applicable_derived(specs)
    writer = csv.writer(out, lineterminator="\n")
    if options.header:
        writer.writerow(TS_ID_COLUMNS
                        + [header for _k, header, _d in columns])

    for job, gpu in running_gpus(jobs, gpus):
        if gpu is None:
            continue
        for epoch in sorted(samples.get(gpu.uuid, {})):
            values = samples[gpu.uuid][epoch]
            for column in derived:
                values[column.key] = column.fn(values)
            writer.writerow(
                [job["jobid"], job.get("user", "?"), epoch,
                 time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch)),
                 gpu.host, gpu.csv_id, gpu.model]
                + [_csv_reading(values.get(key), dec) for key, _h, dec in columns])


def running_cpu_timeseries(collected, order, options: RenderOptions, out=None) -> None:
    out = out or sys.stdout
    writer = csv.writer(out, lineterminator="\n")
    cgroup = chosen_specs(options.cgroup_specs)
    wrote_header = False

    for raw_jobid in order:
        job = collected[raw_jobid]
        rows = []
        for host in job.hosts:
            for stamp in sorted(job.host.get(host, {})):
                rows.append((host, stamp,
                             [job.jobid, job.user, stamp,
                              time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stamp)),
                              host, "", ""]
                             + _cgroup_cells(job.host[host][stamp], cgroup)))
        for _, _, row in sorted(rows, key=lambda x: (x[0], x[1])):
            if options.header and not wrote_header:
                writer.writerow(TS_ID_COLUMNS + [spec.header for spec in cgroup])
                wrote_header = True
            writer.writerow(row)


def running_combined_timeseries(jobs: dict[int, RunningJob],
                                samples: dict[str, dict[int, dict]],
                                gpus: dict[str, Gpu], specs: list[MetricSpec],
                                collected, options: RenderOptions, out=None) -> None:
    _write_table(running_combined_table(jobs, samples, gpus, specs, collected,
                                        options.cgroup_specs),
                 options, out, header_first=True)


def describe(out=None) -> None:
    out = out or sys.stdout
    print("sgpu scope columns. CPU/MEM/GPU/GMEM come from the jobstats summary"
          " in sacct (no network);", file=out)
    print("the DCGM columns (gpu view) come from Prometheus. For the full per-GPU", file=out)
    print("GPU catalog, run 'sgpu scope describe --metrics' (or --all-metrics for all %d).\n"
          % len(dcgm.catalog().all_specs), file=out)
    for header, source, text in SUMMARY_DESCRIPTIONS:
        print("  %-9s %s" % (header, source), file=out)
        for wrapped in textwrap.wrap(text, width=74):
            print("      " + wrapped, file=out)
        print(file=out)


def describe_dcgm(specs: list[MetricSpec], out=None, extended=None) -> None:
    out = out or sys.stdout
    reducer_name = _REDUCER_NAME
    widest = list(dcgm.catalog().all_specs if extended is None else extended)
    is_widest = {s.key for s in specs} >= {s.key for s in widest}
    shown = [s for s in specs if s.show]
    derived = applicable_derived(specs)
    print("DCGM GPU metrics. Each value is time-averaged over the job's [start,end]", file=out)
    print("window. Showing %d of %d metrics (%s). [reduce] = how the window is collapsed.\n"
          % (len(shown) + len(derived), len(widest),
             "all" if is_widest else "default; --all-metrics for the rest"), file=out)
    for spec in shown:
        print("  %-12s %-38s [reduce: %s]" % (spec.header, spec.metric,
              reducer_name.get(spec.reducer, spec.reducer)), file=out)
        for wrapped in textwrap.wrap(DESCRIPTIONS.get(spec.header, "(no description)"), width=74):
            print("      " + wrapped, file=out)
        print(file=out)
    for column in derived:
        print("  %-12s %-38s [reduce: -]" % (column.header, column.source), file=out)
        for wrapped in textwrap.wrap(DESCRIPTIONS.get(column.header, "(no description)"), width=74):
            print("      " + wrapped, file=out)
        print(file=out)


VERIFY_TAIL = ("BELOW", "IDLEMAX", "SHAPE")


def _ladder_lines(data: VerifyFetch) -> list[str]:
    headers = unit_headers(data.level, data.multi_job) + (
        "METRIC", "N", "MIN", "MAX", "SWING") + tuple(
        label for label, _s in data.rungs) + VERIFY_TAIL
    table = []
    for one in data.figures:
        cells = list(one.unit) + [
            one.metric, len(one.values), "%.1f" % one.low, "%.1f" % one.peak,
            "-" if one.swing is None else "%.1f" % one.swing]
        cells += ["-" if m is None else "%.1f" % m for m in one.means]
        cells += ["-" if one.share is None else "%d%%" % round(100 * one.share),
                  "-" if one.idlemax is None else format_span(one.idlemax), one.shape]
        table.append([str(c) for c in cells])
    widths = [max(len(row[i]) for row in [list(headers)] + table) + 2
              for i in range(len(headers))]
    lines = []
    for row in [list(headers), None] + table:
        if row is None:
            lines.append("-" * (sum(widths) - 2))
            continue
        lines.append("".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
    return lines


def _ladder_legend(data: VerifyFetch) -> list[str]:
    lines = []
    if data.gaps:
        lines.append("  %d scrape(s) missing from these series; the shares above are "
                     "of measured samples," % data.gaps)
        lines.append("    and a gap breaks an idle stretch rather than extending it")
    lines.append("  SWING = median change between consecutive scrapes. Approaching "
                 "MAX-MIN, the metric moves")
    lines.append("    faster than it is sampled and no mean of it is reproducible; "
                 "compare MAX and the shape,")
    lines.append("    not the rung means, and expect a different --gpu-source to "
                 "disagree by several points.")
    lines.append("  BELOW = share of samples under the metric's own cutoff; IDLEMAX = "
                 "the longest unbroken run")
    lines.append("    under it, with a gap breaking the run rather than extending it. "
                 "flat-idle is the only")
    lines.append("    shape that says nothing ever ran. Cutoffs: %s"
                 % _cutoff_summary(data.thresholds, data.shown))
    return lines


def _clock(stamp: int) -> str:
    return time.strftime("%H:%M", time.localtime(stamp))


def _fetch_lines(data: VerifyFetch) -> list[str]:
    shown = data.on(data.lead)
    jobs = ", ".join(sorted({f.key[0] for f in data.figures}))
    model = job_model({f.key: {MODEL_KEY: f.model} for f in data.figures if f.model})
    lines = ["  %-10s%s  %s  %d unit(s)%s"
             % ("Job:", jobs, data.user, len({f.key for f in shown}),
                "  " + model if model else "")]
    ages = [(one, data.runtime(one)) for one in sorted({f.key[0] for f in data.figures})]
    known = [(one, rt.elapsed) for one, rt in ages if rt is not None and rt.elapsed]
    if known:
        if len(known) == 1:
            elapsed = known[0][1]
            said = format_elapsed(elapsed) + (
                "   (window covers the last %s)" % format_span(data.span)
                if elapsed > data.span else "")
        else:
            said = ", ".join("%s %s" % (one, format_elapsed(e)) for one, e in known)
        lines.append("  %-10s%s" % ("Runtime:", said))
    lines.append("  %-10s%s .. %s   %s" % ("Window:", _clock(data.oldest),
                                           _clock(data.newest), format_span(data.span)))
    measured = sum(len(f.values) for f in shown)
    expected = sum(f.expected for f in shown)
    lines.append("  %-10s%d expected at %ds; %d measured (%d%%)%s"
                 % ("Samples:", expected, data.step, measured,
                    round(100.0 * measured / expected) if expected else 100,
                    "" if measured >= expected else
                    ", %d missing, and every figure below is of what arrived"
                    % (expected - measured)))
    return lines


def _strip_lines(data: VerifyFetch, options: "RenderOptions", width: int,
                 metric: str | None = None) -> list[str]:
    lead = metric or data.lead
    shown = data.on(lead) if lead else []
    if not shown or shown[0].scale is None:
        return []
    label_width = max(len(" ".join(f.unit)) for f in shown)
    cells = strip_cells(width, max(label_width, 8), data.newest - data.oldest,
                        data.step)
    edges = bucket_edges(data.oldest, data.newest, cells)
    limit = shown[0].limit
    lines = ["%s  (idle below %g, drawn against 0-%g)"
             % (lead, limit, shown[0].scale) if limit is not None else lead]
    for one in shown:
        means = bucket(one.pairs, data.oldest, data.newest, cells)
        peaks = bucket(one.pairs, data.oldest, data.newest, cells, reduce=max)
        lines.append("  %-*s  %s" % (
            label_width, " ".join(one.unit),
            level_strip(means, peaks, one.limit, one.scale, options, lead, one.model)))
    axis = strip_axis(edges, indent=label_width + 4)
    if axis:
        axis[0] = "  %-*s%s" % (label_width, "cell " + format_span(
            max(1, (data.newest - data.oldest) // cells)), axis[0][label_width + 2:])
        lines += axis
    return lines


def _measured_lines(data: VerifyFetch, metric: str | None = None) -> list[str]:
    lead = metric or data.lead
    shown = [f for f in data.on(lead) if f.measured is not None]
    if not shown:
        return []
    label_width = max(max(len(" ".join(f.unit)) for f in shown), 8)
    lines = ["  %-*s  %9s  %9s       %9s       %s"
             % (label_width, "", "MEASURED", "ACTIVE", "IDLE", "LONGEST IDLE")]
    for one in shown:
        held = one.measured
        total = held.idle + held.active
        lines.append("  %-*s  %9s  %9s %3d%%  %9s %3d%%  %s" % (
            label_width, " ".join(one.unit), format_span(total), format_span(held.active),
            round(100.0 * held.active / total) if total else 0,
            format_span(held.idle), round(100.0 * held.idle / total) if total else 0,
            "none" if not one.idlemax else format_span(one.idlemax)))
    if len(shown) > 1:
        together = concurrent_idle(
            [idle_stamps(f.pairs, f.limit) for f in shown], data.step)
        wasted = sum(f.measured.idle for f in shown) / 3600.0
        allocated = sum(f.measured.idle + f.measured.active for f in shown) / 3600.0
        lines.append("  every unit idle at the same scrape for %s of %s; %.1f of %.1f "
                     "unit-hours idle" % (format_span(together), format_span(data.span), wasted,
                                          allocated))
    return lines


def _metrics_table(data: VerifyFetch) -> list[str]:
    if not data.judged:
        return []
    rows = []
    for metric in data.judged:
        shown = data.on(metric)
        values = [v for f in shown for v in f.values]
        if not values:
            continue
        one = shown[0]
        longest = max((f.idlemax or 0) for f in shown)
        held = [f.measured for f in shown if f.measured is not None]
        active = sum(m.active for m in held)
        idle = sum(m.idle for m in held)
        rows.append([
            metric, "%d %s" % (len(shown), "host" if one.level == NODE_LEVEL else "GPU"),
            str(len(values)), "%.1f" % min(values), "%.1f" % max(values),
            "%.1f" % (sum(values) / len(values)),
            format_span(active), format_span(idle),
            "none" if not longest else format_span(longest), worst_shape(shown)])
    if not rows:
        return []
    headers = ["METRIC", "UNITS", "N", "MIN", "MAX", "MEAN", "ACTIVE", "IDLE",
               "IDLEMAX", "SHAPE"]
    widths = [max(len(r[i]) for r in [headers] + rows) + 2 for i in range(len(headers))]
    lines = ["  The metrics the verdict was taken over  (ACTIVE/IDLE are measured time, "
             "summed over units)"]
    for row in [headers] + rows:
        lines.append("    " + "".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
    return lines


def worst_shape(figures: list[SeriesFigures]) -> str:
    order = (NO_DATA, FLAT_IDLE, DECLINING, BURSTY)
    found = {f.shape for f in figures}
    return next((name for name in order if name in found), STEADY)


def _distribution_lines(data: VerifyFetch, options: "RenderOptions") -> list[str]:
    lines = []
    for metric in data.judged:
        block = _one_distribution(data, options, metric)
        if block:
            lines += block
    if not lines:
        return []
    return ["  Time by band, per metric  (the cutoffs the verdict is taken on)"] + lines


def _one_distribution(data: VerifyFetch, options: "RenderOptions",
                      metric: str) -> list[str]:
    shown = data.on(metric)
    if not shown or not shown[0].bins:
        return []
    totals: dict[str, int] = {}
    for one in shown:
        for name, count in one.bins:
            totals[name] = totals.get(name, 0) + count
    measured = sum(totals.values())
    if not measured:
        return []
    step = shown[0].step
    top, count = max(totals.items(), key=lambda pair: pair[1])
    if count / measured >= 0.95:
        return ["    %-8s %d%% %s, %s; nothing measured in any other band"
                % (metric, round(100.0 * count / measured), top, format_span(count * step))]
    items = []
    for name, held in totals.items():
        band = BUCKET_OF.get(name, "") if options.color else ""
        items.append((name, 100.0 * held / measured, band, format_span(held * step)))
    return ["    %s" % metric] + bar_lines(items, indent="      ")


def verdict_lines(data: VerifyFetch, color: bool = False) -> list[str]:
    lead = data.lead
    found = job_verdict(data)
    lines = []
    if found.judged:
        lines.append("Graded %s." % classify_description(
            metrics.in_catalog_order(found.judged), found.floors, found.bands))
    if found.failed:
        lines.append("No verdict: %s. A metric whose query failed is unknown, not absent, as is "
                     "one with no valid reading, so no verdict is given without it."
                     % "; ".join(found.failed))
    elif found.withheld:
        lines.append(_withheld_sentence(data, found))
    else:
        role = next((r for n, r in CATEGORIES if n == found.name), "")
        text = ("Verdict: %s (%s)" % (found.name, found.label) if found.label
                else "Verdict: %s" % found.name)
        shown = data.on(lead)
        dead = [f for f in shown if f.shape == FLAT_IDLE]
        if dead and len(shown) > 1:
            text += "; %d of %d units never cleared %g" % (
                len(dead), len(shown), shown[0].limit)
        lines.append(tint(text, role) if color and role else text)
        lines.extend(_doubt_lines(found.doubts))
        if any(ALIASED in f.flags for f in shown):
            lines.append("  on a mean that is not reproducible; read MIN/MAX and the "
                         "idle split above, or --full for the time by band")
        if any(STALE in f.flags for f in shown):
            lines.append("  and only up to the newest scrape that arrived (see below)")
    units = data.on(lead)
    width = max([len(" ".join(f.unit)) for f in units] + [8]) + 2
    for one in units:
        lines.append("  %-*s%s" % (width, " ".join(one.unit),
                                   _unit_sentence(data, one)))
    return lines


def _doubt_lines(doubts: list[str]) -> list[str]:
    return [line for doubt in doubts
            for line in textwrap.wrap("note: " + doubt, 88, initial_indent="  ",
                                      subsequent_indent="        ")]


def _withheld_sentence(data: VerifyFetch, found: JobVerdict) -> str:
    lead = data.lead
    one = next(iter(data.on(lead)), None)
    if found.withheld == YOUNG:
        runtime = data.runtime(one.key[0])
        return ("No verdict: the job has run %s of the %s window this was judged over. "
                "Nothing is graded over a window the job has not covered: a job still "
                "loading data or compiling kernels reads idle, and that is not waste. "
                "Wait, or ask for a window it has run."
                % (format_span(runtime.elapsed), format_span(data.window)))
    if found.withheld == THIN:
        return ("No verdict: %d scrape(s) over %s. Nothing is graded on fewer than %d, "
                "about %s at this %ds scrape, because below that the measured idle "
                "share turns on one sample."
                % (one.expected, format_span(data.span), MIN_SAMPLES,
                   format_span(MIN_SAMPLES * data.step), data.step))
    return ("No verdict: %d of %d expected scrapes arrived (%d%%). A verdict over less "
            "than half a window describes the minority of it; check the exporter "
            "before reading the figures above as the job's behavior."
            % (len(one.values), one.expected,
               round(100.0 * len(one.values) / one.expected)))


def _unit_sentence(data: VerifyFetch, one: SeriesFigures) -> str:
    metric, limit = one.metric, one.limit
    aliased = ALIASED in one.flags
    if STALE in one.flags:
        return ("last measured at %s, %s before the end of the window; whether it is "
                "idle now is not measured"
                % (_clock(max(s for s, _v in one.pairs)),
                   format_span(data.window_end - max(s for s, _v in one.pairs))))
    if one.shape == FLAT_IDLE:
        return ("never ran: no %s sample reached %g anywhere in this window (peak %.1f)"
                % (metric, limit, one.peak))
    if one.stopped is not None:
        return ("ran, then stopped: last sustained work at %s, idle at every scrape "
                "since (%s, through the newest at %s)"
                % (_clock(one.stopped.at), format_span(one.stopped.seconds),
                   _clock(max(s for s, _v in one.pairs))))
    if aliased:
        return ("flapping: %s moves a median of %.1f between %ds scrapes over a "
                "%.1f-point range, so no mean of it is reproducible; read the idle "
                "split, not the mean"
                % (metric, one.swing, one.step, one.peak - one.low))
    if one.shape == DECLINING:
        stated = ", ".join("%s %.1f" % (label, mean)
                           for (label, _s), mean in zip(data.rungs, one.means)
                           if mean is not None)
        return "declining: %s" % stated
    if one.shape == BURSTY:
        return ("bursty: %s peaked at %.1f and was below %g at %d%% of scrapes; "
                "longest idle %s"
                % (metric, one.peak, limit, round(100 * (one.share or 0)),
                   format_span(one.idlemax or 0)))
    return ("working: %s %.1f, never below %g, still working at the newest scrape (%s)"
            % (metric, one.mean or 0.0, limit,
               _clock(max(s for s, _v in one.pairs))))


def verify_sources(data: VerifyFetch) -> list[dict]:
    """The sources of the fetched verification metrics, in catalog order."""
    sources = []
    for source, columns in dcgm.catalog().resolved.by_source():
        from_here = [c for c in columns if c in data.metrics]
        if from_here:
            sources.append({"source": source, "columns": from_here, "via": data.via})
    return sources


def _source_lines(data: VerifyFetch) -> list[str]:
    suffix = " (%s)" % data.via if data.via else ""
    return ["  %s <- %s%s" % (" ".join(source["columns"]), source["source"], suffix)
            for source in verify_sources(data)]


def _verify_csv(data: VerifyFetch, options: "RenderOptions", out) -> None:
    writer = csv.writer(out, lineterminator="\n")
    found = job_verdict(data)
    rungs = [label for label, _s in data.rungs]
    if options.header:
        writer.writerow(["JOBID", "USER", "NODE", "GPU", "METRIC", "MODEL", "N",
                         "EXPECTED", "MIN", "MAX", "SWING"] + rungs
                        + ["BELOW", "IDLEMAX_S", "IDLE_S", "ACTIVE_S", "MISSING_S",
                           "WENT_IDLE", "SHAPE", "FLAGS", "VERDICT"])
    for one in data.figures:
        held = one.measured
        writer.writerow(
            [one.key[0], data.user, one.key[1] if len(one.key) > 1 else "",
             one.key[2] if len(one.key) > 2 else "", one.metric, one.model,
             len(one.values), one.expected, "%.1f" % one.low, "%.1f" % one.peak,
             "" if one.swing is None else "%.1f" % one.swing]
            + ["" if m is None else "%.1f" % m for m in one.means]
            + ["" if one.share is None else "%.4f" % one.share,
               "" if one.idlemax is None else one.idlemax,
               "" if held is None else held.idle,
               "" if held is None else held.active,
               "" if held is None else held.missing,
               "" if one.stopped is None else one.stopped.at,
               one.shape, " ".join(one.flags), found.name])


def verify_report(rows: list[dict], metrics: list[str], options: "RenderOptions",
                  out=None, windows=(), window_end: int | None = None,
                  runtimes: Mapping[str, JobRuntime] | None = None,
                  via: str = "", failed: Mapping[str, Mapping[str, str]] | None = None) -> None:
    """The verdict on ``rows``. ``failed`` gives, by job and header, why a query failed, which
    withholds the verdict when it reads that metric (see :func:`verdict_lines`)."""
    out = out or sys.stdout
    lost = {header: why for job in (failed or {}).values() for header, why in job.items()}
    data = verify_figures(rows, metrics, options, windows, window_end, runtimes, via,
                          failed=lost)
    if data is None:
        print("no samples to verify" + "".join("; %s" % why for why in lost.values()),
              file=out)
        return
    if options.csv:
        return _verify_csv(data, options, out)
    width = terminal_width(out)
    blocks = [_fetch_lines(data)]
    if options.verify_full:
        for metric in data.judged:
            blocks += [_strip_lines(data, options, width, metric),
                       _measured_lines(data, metric)]
        blocks += [_distribution_lines(data, options),
                   _ladder_lines(data), _ladder_legend(data)]
    else:
        blocks.append(_metrics_table(data))
    blocks += [_source_lines(data), verdict_lines(data, options.color)]
    for lines in blocks:
        if not lines:
            continue
        for line in lines:
            print(line, file=out)
        print(file=out)


def _cutoff_summary(thresholds, metrics) -> str:
    parts = []
    for metric in metrics:
        limit = cutoff(thresholds, metric)
        if limit is not None:
            parts.append("%s <%g" % (metric, limit))
    return ", ".join(parts) or "none configured"
