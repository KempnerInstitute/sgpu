import csv
import os
import shutil
import sys
import types

from .. import _cliutil, _csvtable, _epoch
from .._braille import braille_spark
from . import config
from .dcgm import gpu_minor_key
from .errors import ScopeError
from .report import BAR_WIDTH, cell_value, in_columns, terminal_width

ID_COLS = {"JOBID", "USER", "STATE", "NAME", "NODES", "GPUS", "NODE", "GPU",
           "#GPU", "DUR_S", "RUNTIME", "EPOCH", "TIME", "MODEL", "UUID"}

MIN_PANEL = 28
OVERLAY_MIN_PANEL = 46
GRID_GAP = 2

PLOTTABLE = 1e300

TS_ALIASES = [("GPU%", "DUTY%")]


def heat_max_rows() -> int:
    return config.get_config().plot.max_rows


def panel_cap() -> int:
    return config.get_config().plot.panels


def palette() -> list:
    return list(config.get_config().plot.palette)


def gpu_list(spec) -> list:
    return [part.strip() for part in str(spec).split(",") if part.strip()]


def ts_defaults(columns) -> list:
    chosen = [m for m in config.get_config().plot.metrics if m in columns]
    for preferred, superseded in TS_ALIASES:
        if preferred in chosen and superseded in chosen:
            chosen.remove(superseded)
    return chosen


def drawable(values) -> bool:
    """Whether plotext can scale these numbers; its arithmetic overflows above about 1e306."""
    return all(-PLOTTABLE <= value <= PLOTTABLE for value in values)


def load_libs():
    try:
        import plotext as plt
        from rich.console import Console
        from rich.table import Table
        from rich.text import Text
        return plt, Console, Table, Text
    except ImportError as exc:
        raise ScopeError(
            "plotting needs plotext and rich (missing: %s).\n"
            "Install sgpu with its [plot] extra, or: pip install plotext rich"
            % getattr(exc, "name", exc))


def parse_csv(fobj):
    columns, rows = _csvtable.read(fobj)
    if columns is None:
        raise ScopeError(
            "no 'JOBID' header row found; is this 'sgpu scope <view> --csv' output? "
            "(do not pass -n, so the header is included)")
    return columns, rows


def _read_capture(fobj, name: str):
    try:
        return parse_csv(fobj)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ScopeError("%s is not 'sgpu scope <view> --csv' output: %s" % (name, exc))


def to_float(value):
    return cell_value(value)


def metric_cols(columns):
    return [c for c in columns if c not in ID_COLS]


def is_pct(header):
    return header.endswith("%")


def grade(header, value, thresholds, palette=None):
    bucket = thresholds.grade(header, value)
    if not bucket:
        return "white"
    return (palette or config.Palette()).for_bucket(bucket) or "white"


def detect_kind(columns):
    if "EPOCH" in columns and "TIME" in columns:
        return "line"
    if {"NODE", "GPU"} <= set(columns):
        return "heat"
    return "summary"


def render_bars(columns, rows, args, Console, Text, thresholds, palette=None):
    console = Console(no_color=args.no_color)
    mcols = metric_cols(columns)
    title = args.title or ("utilization" + (" (mean of %d jobs)" % len(rows) if len(rows) > 1 else
                           ("  %s" % rows[0].get("JOBID", "")) if rows else ""))
    console.print("[bold]%s[/bold]" % title) if not args.no_color else print(title)
    width = BAR_WIDTH
    for col in mcols:
        values = [to_float(r.get(col)) for r in rows]
        values = [v for v in values if v is not None]
        if not values:
            continue
        value = sum(values) / len(values)
        if is_pct(col):
            filled = max(0, min(width, int(round(value / 100.0 * width))))
            text = Text()
            text.append("%9s " % col)
            text.append("█" * filled, style=grade(col, value, thresholds, palette))
            text.append("░" * (width - filled), style="grey37")
            text.append(" %5.1f%%" % value)
            console.print(text)
        else:
            console.print("%9s  %g" % (col, value))


def render_hist(columns, rows, args, plt):
    mcols = [c for c in metric_cols(columns) if is_pct(c)]
    metric = args.metric or next((m for m in ("GPU%", "CPU%") if m in mcols),
                                 (mcols[0] if mcols else None))
    if not metric:
        raise ScopeError("no percentage metric column to histogram (try --metric)")
    if metric not in columns:
        raise ScopeError("metric %r not in CSV columns: %s"
                            % (metric, ", ".join(metric_cols(columns))))
    values = [to_float(r.get(metric)) for r in rows]
    values = [v for v in values if v is not None]
    if not values:
        raise ScopeError("no numeric values for %s" % metric)
    plt.clear_figure()
    plt.theme("clear")
    if args.width and args.height:
        plt.plotsize(args.width, args.height)
    plt.hist(values, bins=min(15, max(5, len(set(values)))))
    plt.xlim(0, 100)
    plt.title(args.title or ("%s distribution (%d jobs)" % (metric, len(values))))
    plt.xlabel(metric)
    plt.ylabel("jobs")
    plt.show()


def render_heat(columns, rows, args, Console, Table, Text, thresholds, palette=None):
    console = Console(no_color=args.no_color)
    mcols = metric_cols(columns)
    per_gpu = {"NODE", "GPU"} <= set(columns)
    label_hdr = "NODE:GPU" if per_gpu else "JOBID"
    capped = rows[:args.max_rows]
    base = "per-GPU metrics" if per_gpu else "per-job metrics"
    table = Table(title=args.title or (base + (" (first %d of %d)" % (args.max_rows, len(rows))
                                       if len(rows) > args.max_rows else "")),
                  header_style="bold")
    table.add_column(label_hdr, no_wrap=True)
    for col in mcols:
        table.add_column(col, justify="right")
    for row in capped:
        label = ("%s:%s" % (row.get("NODE", "?"), row.get("GPU", "?"))) if per_gpu \
            else row.get("JOBID", "?")
        cells = [label]
        for col in mcols:
            raw = row.get(col, "-")
            value = to_float(raw)
            if value is not None and is_pct(col) and not args.no_color:
                cells.append(Text(raw, style="black on %s"
                                  % grade(col, value, thresholds, palette)))
            else:
                cells.append(raw)
        table.add_row(*cells)
    console.print(table)
    if len(rows) > args.max_rows:
        print("note: showing %d of %d rows; narrow the selection or raise --max-rows"
              % (args.max_rows, len(rows)), file=sys.stderr)


def render_line(columns, rows, args, plt, Console):
    console = Console(no_color=args.no_color)
    shared_axis = args.by == "gpu"
    mcols = [c for c in metric_cols(columns)
             if is_pct(c) or (not shared_axis and c in ("POWER_W",))]
    if args.all_:
        cpu_first = [c for c in ("CPU%", "MEM%") if c in mcols]
        metrics = cpu_first + [c for c in mcols if c not in cpu_first]
    elif args.metric:
        metrics = [m for m in args.metric.split(",") if m in columns]
        if not metrics:
            raise ScopeError("none of --metric in CSV")
    else:
        metrics = ts_defaults(columns) or mcols[:4]

    t0 = min((_epoch.seconds(r.get("EPOCH")) for r in rows
              if _epoch.seconds(r.get("EPOCH")) is not None), default=None)
    gpus = {}
    for row in rows:
        epoch = _epoch.seconds(row.get("EPOCH"))
        if epoch is None:
            continue
        gpus.setdefault((row.get("NODE", "?"), row.get("GPU", "?")), []).append((epoch, row))
    if not gpus or t0 is None:
        raise ScopeError("no timestamped samples (need the output of a --ts report with --csv)")
    for samples in gpus.values():
        samples.sort(key=lambda x: x[0])
    keys = sorted(gpus, key=lambda key: (key[0], gpu_minor_key(key[1])))
    nodes = sorted({n for n, _ in keys})
    jid = rows[0].get("JOBID", "?")
    base = args.title or ("job %s  DCGM over time" % jid)
    colours = palette()
    mcolor = {m: colours[i % len(colours)] for i, m in enumerate(metrics)}
    gpu_ids = sorted({g for _, g in keys}, key=gpu_minor_key)
    gcolor = {g: colours[i % len(colours)] for i, g in enumerate(gpu_ids)}

    def pkw(color):
        kw = {"marker": args.marker}
        if not args.no_color:
            kw["color"] = color
        return kw

    def series(samples, metric):
        xs, ys = [], []
        for epoch, row in samples:
            value = to_float(row.get(metric))
            if value is not None:
                xs.append((epoch - t0) / 60.0)
                ys.append(value)
        return (xs, ys) if ys else (None, None)

    def cap(items, what):
        limit = panel_cap()
        if len(items) > limit:
            print("note: showing %d of %d %s; narrow with --metric/--node/--gpu"
                  % (limit, len(items), what), file=sys.stderr)
        return items[:limit]

    width = args.width or shutil.get_terminal_size((100, 30)).columns or 100

    def build(specs, title, ylabel, height, size=None):
        plt.clear_figure()
        plt.theme("clear")
        plt.plotsize(size or width, height)
        for label, color, samples, metric in specs:
            xs, ys = series(samples, metric)
            if not ys:
                continue
            if not (drawable(xs) and drawable(ys)):
                print("note: %s is left out of the plot: its values are too large to draw"
                      % (label or metric), file=sys.stderr)
                continue
            kw = pkw(color) if label is None else dict(pkw(color), label=label)
            plt.plot(xs, ys, **kw)
        plt.title(title)
        plt.xlabel("minutes since start")
        plt.ylabel(ylabel)
        return plt.build().splitlines()

    def figure(specs, title, ylabel, height):
        print("\n".join(build(specs, title, ylabel, height)))
        print()

    def grid(metric, gpu_keys, height):
        available = terminal_width(sys.stdout, default=width) if args.width is None else width
        want = len(gpu_keys)
        fit = max(1, (available + GRID_GAP) // (MIN_PANEL + GRID_GAP))
        ncols = min(want, fit)
        panel = (available - GRID_GAP * (ncols - 1)) // ncols
        blocks = [build([(None, gcolor[g], gpus[(n, g)], metric)],
                        n if not g or g == "?" else "gpu%s" % g, "", height, size=panel)
                  for n, g in gpu_keys]
        print(metric)
        for line in in_columns(blocks, columns=ncols, gap=GRID_GAP, available=available):
            print(line)
        print()
        return ncols

    def overlay_grid(node, gpu_keys, drawn, height):
        available = terminal_width(sys.stdout, default=width) if args.width is None else width
        shown = cap(gpu_keys, "GPUs on %s" % node)
        fit = max(1, (available + GRID_GAP) // (OVERLAY_MIN_PANEL + GRID_GAP))
        ncols = min(len(shown), fit)
        panel = (available - GRID_GAP * (ncols - 1)) // ncols
        blocks = [build([(m, mcolor[m], gpus[(n, g)], m) for m in drawn],
                        n if not g or g == "?" else "gpu%s" % g, "", height, size=panel)
                  for n, g in shown]
        print(node)
        for line in in_columns(blocks, columns=ncols, gap=GRID_GAP, available=available):
            print(line)
        print()

    if args.compact:
        multi = len(keys) > 1

        def lab(node, gpu, metric):
            return ("%s gpu%s %-8s" % (node, gpu, metric)) if multi else ("%-8s" % metric)

        label_width = max((len(lab(n, g, m)) for n, g in keys for m in metrics), default=8)
        spark_cells = max(12, width - label_width - 30)
        print(base)
        for node, gpu in keys:
            for metric in metrics:
                _, ys = series(gpus[(node, gpu)], metric)
                if not ys:
                    continue
                spark, lo, hi = braille_spark(ys, spark_cells)
                text = ("  %-*s ┤%s  (%g-%g, mean %.1f)" % (
                    label_width, lab(node, gpu, metric), spark, lo, hi, sum(ys) / len(ys))
                    if spark else "  %-*s ┤-" % (label_width, lab(node, gpu, metric)))
                console.print(text, style="color(%d)" % mcolor[metric], markup=False, highlight=False)
        return

    multinode = len(nodes) > 1
    n_keys, n_metrics = len(keys), len(metrics)
    lines_are_gpus = False
    stat_metrics = metrics
    as_columns = (not multinode and n_keys > 1
                  and (args.columns or len(gpu_list(args.gpuid or "")) > 1))
    overlaid_columns = args.by == "gpu" and args.columns and n_metrics > 1

    if overlaid_columns:
        lines_are_gpus = False
        dropped = [c for c in metric_cols(columns) if c not in mcols]
        if dropped:
            print("note: %s omitted because watts cannot share an axis with percentages"
                  " (--plot_ts gives each metric its own panel)" % ", ".join(dropped),
                  file=sys.stderr)
        height = args.height or max(10, len(metrics) + 5)
        for node in cap(nodes, "nodes"):
            overlay_grid(node, [(n, g) for n, g in keys if n == node], metrics, height)
    elif multinode:
        metric = metrics[0]
        stat_metrics = [metric]
        lines_are_gpus = True
        if n_metrics > 1:
            print("note: multi-node view charts one metric (%s); use --node NODE to see all metrics "
                  "for a node" % metric, file=sys.stderr)
        for node in cap(nodes, "nodes"):
            figure([("gpu%s" % g, gcolor[g], gpus[(node, g)], metric)
                    for g in gpu_ids if (node, g) in gpus],
                   "%s  %s" % (node, metric), metric, args.height or 9)
    elif n_metrics == 1:
        metric = metrics[0]
        stat_metrics = [metric]
        lines_are_gpus = n_keys > 1
        if as_columns:
            grid(metric, cap(keys, "GPUs"), args.height or 12)
        elif n_keys > 1:
            figure([("gpu%s" % g, gcolor[g], gpus[(n, g)], metric) for n, g in keys],
                   "%s - %s" % (metric, base), metric, args.height or 15)
        else:
            figure([(metric, mcolor[metric], gpus[keys[0]], metric)], base, metric, args.height or 15)
    elif args.by == "gpu":
        for key in cap(keys, "GPUs"):
            figure([(m, mcolor[m], gpus[key], m) for m in metrics],
                   "%s gpu%s" % key, "value", args.height or 10)
    elif as_columns:
        lines_are_gpus = True
        panels = cap(keys, "GPUs")
        for metric in cap(metrics, "metrics"):
            grid(metric, panels, args.height or 10)
    else:
        lines_are_gpus = n_keys > 1
        for metric in cap(metrics, "metrics"):
            if n_keys > 1:
                figure([("gpu%s" % g, gcolor[g], gpus[(n, g)], metric) for n, g in keys],
                       metric, metric, args.height or 10)
            else:
                figure([(metric, mcolor[metric], gpus[keys[0]], metric)], metric, metric,
                       args.height or 10)

    console.rule("min / mean / max / last", style="dim", characters="-")
    for key in keys:
        tag = ("%s gpu%s  " % key) if len(keys) > 1 else ""
        for metric in stat_metrics:
            _, ys = series(gpus[key], metric)
            if not ys:
                continue
            line = "  %s%-9s min %6.1f   mean %6.1f   max %6.1f   last %6.1f" % (
                tag, metric, min(ys), sum(ys) / len(ys), max(ys), ys[-1])
            color = gcolor[key[1]] if lines_are_gpus else mcolor[metric]
            console.print(line, style="color(%d)" % color, markup=False, highlight=False)


KINDS = ("auto", "bars", "heat", "hist", "line")
MARKERS = ("braille", "dot", "hd", "fhd")
FACETS = ("metric", "gpu")


def default_args(**overrides):
    from sgpu.scope import cli
    args = types.SimpleNamespace(**cli.plot_defaults())
    for name, value in overrides.items():
        setattr(args, name, value)
    return args


def run(args, fobj=None) -> None:
    if os.environ.get("NO_COLOR"):
        args.no_color = True

    path = args.file_opt or args.file
    if fobj is None and path:
        try:
            opened = open(path, newline="")
        except OSError as exc:
            raise ScopeError("cannot open %s: %s" % (_cliutil.redact_path(path),
                                                     _cliutil.redact_path(exc.strerror or exc)))
        with opened:
            columns, rows = _read_capture(opened, _cliutil.redact_path(path))
    else:
        if fobj is None:
            if sys.stdin.isatty():
                raise ScopeError(
                    "no input: pipe 'sgpu scope <view> --csv' in, or pass a CSV file.")
            fobj = sys.stdin
        columns, rows = _read_capture(fobj, "the input")
    if not rows:
        raise ScopeError("no data rows in the CSV (empty selection?).")

    cfg = config.get_config()
    thresholds = (cfg.timeslice_thresholds if detect_kind(columns) == "line"
                  else cfg.thresholds)
    palette = cfg.palette

    if args.node is not None:
        if "NODE" not in columns:
            print("note: --node ignored (no NODE column in this CSV)", file=sys.stderr)
        else:
            available = sorted({r.get("NODE") for r in rows if r.get("NODE")})
            rows = [r for r in rows if r.get("NODE") == args.node]
            if not rows:
                raise ScopeError("no rows for node %r. Available: %s"
                                    % (args.node, ", ".join(available)))
    if args.gpuid is not None:
        if "GPU" not in columns:
            print("note: --gpu ignored (no GPU column in this CSV)", file=sys.stderr)
        else:
            available = sorted({str(r.get("GPU")) for r in rows if r.get("GPU") not in (None, "")})
            wanted = gpu_list(args.gpuid)
            missing = [g for g in wanted if g not in available]
            if missing:
                raise ScopeError("no rows for GPU %s. Available: %s"
                                    % (", ".join(repr(g) for g in missing), ", ".join(available)))
            rows = [r for r in rows if str(r.get("GPU")) in set(wanted)]

    if getattr(args, "max_rows", None) is None:
        args.max_rows = heat_max_rows()

    kind = args.kind
    if kind == "auto":
        detected = detect_kind(columns)
        kind = ("bars" if len(rows) == 1 else "hist") if detected == "summary" else detected

    if kind == "line" and not ("EPOCH" in columns and "TIME" in columns):
        raise ScopeError("--kind line needs a time series: the output of a --ts report with --csv")
    if kind == "hist" and len(rows) == 1:
        print("note: histogram needs multiple jobs; showing bars instead", file=sys.stderr)
        kind = "bars"

    plt, Console, Table, Text = load_libs()
    if kind == "bars":
        render_bars(columns, rows, args, Console, Text, thresholds, palette)
    elif kind == "hist":
        render_hist(columns, rows, args, plt)
    elif kind == "heat":
        render_heat(columns, rows, args, Console, Table, Text, thresholds, palette)
    elif kind == "line":
        render_line(columns, rows, args, plt, Console)
