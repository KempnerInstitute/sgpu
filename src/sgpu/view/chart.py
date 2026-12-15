import dataclasses
from collections.abc import Iterable, Sequence

from sgpu.view import stats, tree

CAP = 12

PLOTTABLE = 1e300

PALETTE: tuple[int, ...] = (196, 46, 33, 208, 201, 51, 226, 129, 244, 39)


@dataclasses.dataclass(frozen=True)
class Run:
    xs: tuple[float, ...]
    ys: tuple[float, ...]

    def __len__(self) -> int:
        return len(self.xs)


@dataclasses.dataclass(frozen=True)
class Series:
    label: str
    color: int
    runs: tuple[Run, ...]


@dataclasses.dataclass(frozen=True)
class ChartData:
    metric: str
    title: str
    series: tuple[Series, ...]
    shown: int
    total: int
    ylim: tuple[float, float] | None = None

    @property
    def is_empty(self) -> bool:
        return not self.series

    @property
    def capped(self) -> bool:
        return self.total > self.shown


def drawable(values: Iterable[float]) -> bool:
    """Whether plotext can scale these numbers; its arithmetic overflows above about 1e306."""
    return all(-PLOTTABLE <= value <= PLOTTABLE for value in values)


def leaf_units(node) -> list[tuple[str, Sequence]]:
    if isinstance(node, tree.GpuNode):
        return [(node.label, node.gpu_samples)]

    if isinstance(node, tree.HostNode):
        out: list[tuple[str, Sequence]] = [(gpu.label, gpu.gpu_samples) for gpu in node.gpus]
        if node.host_samples:
            out.append(("host", node.host_samples))
        return out

    if isinstance(node, tree.JobNode):
        out = []
        for host in node.hosts:
            out.extend(("%s:%s" % (host.node, gpu.gpu), gpu.gpu_samples) for gpu in host.gpus)
            if host.host_samples:
                out.append(("%s:host" % host.node, host.host_samples))
        return out

    if isinstance(node, tree.UserNode):
        out = []
        for job in node.jobs:
            out.extend(("%s %s" % (job.jobid, label), samples)
                       for label, samples in leaf_units(job))
        return out

    if isinstance(node, tree.Tree):
        out = []
        for user in node.users:
            out.extend(("%s/%s" % (user.user, label), samples)
                       for label, samples in leaf_units(user))
        return out

    return []


def split_runs(pairs: Sequence[tuple[int, float | None]],
               origin: int) -> tuple[Run, ...]:
    runs: list[Run] = []
    xs: list[float] = []
    ys: list[float] = []

    for epoch, value in pairs:
        if value is None:
            if xs:
                runs.append(Run(tuple(xs), tuple(ys)))
                xs, ys = [], []
            continue
        xs.append((epoch - origin) / 60.0)
        ys.append(value)

    if xs:
        runs.append(Run(tuple(xs), tuple(ys)))
    return tuple(runs)


def is_percent(metric: str) -> bool:
    return metric.strip().endswith("%")


def y_limits(metric: str, values: Sequence[float]) -> tuple[float, float] | None:
    if not values:
        return None
    low, high = min(values), max(values)

    if is_percent(metric):
        return (0.0, 100.0) if high <= 100.0 else (0.0, high * 1.05)

    if high == low:
        if high > 0:
            return (0.0, high * 1.2)
        if high == 0:
            return (0.0, 1.0)
        return (high * 1.2, 0.0)

    return None


def chart_data(node, metric: str, cap: int = CAP,
               palette: Sequence[int] | None = None) -> ChartData:
    units = leaf_units(node)

    prepared: list[tuple[str, list[tuple[int, float | None]]]] = []
    left_out = 0
    for label, samples in units:
        pairs = stats.points(samples, metric)
        if not any(value is not None for _epoch, value in pairs):
            continue
        if drawable(epoch for epoch, _value in pairs) and drawable(
                value for _epoch, value in pairs if value is not None):
            prepared.append((label, pairs))
        else:
            left_out += 1

    if not prepared:
        title = ("%s: %d left out, too large to plot" % (metric, left_out) if left_out
                 else "%s: nothing reported" % metric)
        return ChartData(metric=metric, title=title, series=(), shown=0, total=0)

    origin = min(epoch for _label, pairs in prepared for epoch, _v in pairs)

    hues = tuple(palette) if palette else PALETTE
    total = len(prepared)
    kept = prepared[:max(1, cap)]
    series = tuple(
        Series(label=label, color=hues[index % len(hues)],
               runs=split_runs(pairs, origin))
        for index, (label, pairs) in enumerate(kept))

    title = metric
    if total > len(kept):
        title = "%s  (showing %d of %d units)" % (metric, len(kept), total)
    if left_out:
        title = "%s  (%d left out: too large to plot)" % (title, left_out)

    plotted = [y for line in series for run in line.runs for y in run.ys]
    return ChartData(metric=metric, title=title, series=series,
                     shown=len(kept), total=total,
                     ylim=y_limits(metric, plotted))


try:
    from textual_plotext import PlotextPlot
except ImportError:
    PlotextPlot = None


if PlotextPlot is not None:

    class UnitChart(PlotextPlot):
        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            self._view_data: ChartData | None = None

        def show(self, data: ChartData) -> None:
            self._view_data = data
            plt = self.plt
            plt.clear_figure()

            if not data.is_empty:
                for line in data.series:
                    if not all(drawable(run.xs) and drawable(run.ys) for run in line.runs):
                        continue
                    for position, run in enumerate(line.runs):
                        plt.plot(list(run.xs), list(run.ys),
                                 marker="braille", color=line.color,
                                 **({"label": line.label} if position == 0 else {}))
                if data.ylim is not None and drawable(data.ylim):
                    plt.ylim(*data.ylim)
                plt.xlabel("minutes since start")
                plt.ylabel(data.metric)

            plt.title(data.title)
            self.refresh()

        @property
        def data(self) -> ChartData | None:
            return self._view_data
