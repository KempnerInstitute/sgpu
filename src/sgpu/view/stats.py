import dataclasses
import time
from collections.abc import Iterable

from sgpu.view.tree import MISSING, Value, _Missing, format_value


@dataclasses.dataclass(frozen=True)
class Stat:
    n: int
    minimum: Value
    mean: Value
    maximum: Value
    last: Value

    @property
    def reported(self) -> bool:
        return self.n > 0

    def cells(self) -> tuple[str, str, str, str, str]:
        return (str(self.n),
                format_value(self.minimum), format_value(self.mean),
                format_value(self.maximum), format_value(self.last))


NOTHING = Stat(n=0, minimum=MISSING, mean=MISSING, maximum=MISSING, last=MISSING)


def stats_for(node, metric: str) -> Stat:
    pairs: list[tuple[int, float]] = []
    for sample in node.samples():
        value = sample.value(metric)
        if isinstance(value, _Missing):
            continue
        pairs.append((sample.epoch if sample.epoch is not None else -1, value))

    if not pairs:
        return NOTHING

    values = [value for _epoch, value in pairs]
    latest = max(pairs, key=lambda pair: pair[0])[1]
    return Stat(n=len(values),
                minimum=min(values),
                mean=sum(values) / len(values),
                maximum=max(values),
                last=latest)


def stats_table(node, metrics: Iterable[str]) -> list[tuple[str, Stat]]:
    return [(metric, stats_for(node, metric)) for metric in metrics]


HEADERS = ("METRIC", "MIN", "MEAN", "MAX", "LAST")


def table_lines(node, metrics: Iterable[str], label_width: int = 10) -> list[str]:
    rows = stats_table(node, metrics)
    fmt = "%-*s %7s %7s %7s %7s"
    out = [fmt % (label_width, *HEADERS)]
    for metric, stat in rows:
        _n, low, mean, high, last = stat.cells()
        out.append(fmt % (label_width, metric, low, mean, high, last))
    note = coverage_note(node, metrics)
    if note:
        out.append(note)
    return out


def coverage_note(node, metrics: Iterable[str]) -> str:
    total = node.sample_count
    partial = []
    for metric in metrics:
        stat = stats_for(node, metric)
        if stat.n and stat.n < total:
            partial.append("%s %d/%d" % (metric, stat.n, total))
    return ("partial: " + ", ".join(partial)) if partial else ""


def points(samples: Iterable, metric: str) -> list[tuple[int, float | None]]:
    out: list[tuple[int, float | None]] = []
    for sample in samples:
        if sample.epoch is None:
            continue
        value = sample.value(metric)
        out.append((sample.epoch, None if isinstance(value, _Missing) else value))
    out.sort(key=lambda pair: pair[0])
    return out


def series(node, metric: str) -> list[tuple[int, float | None]]:
    return points(node.samples(), metric)


def span_seconds(node) -> int | None:
    epochs = [sample.epoch for sample in node.samples() if sample.epoch is not None]
    if len(epochs) < 2:
        return 0 if epochs else None
    return max(epochs) - min(epochs)


def window(node) -> tuple[int, int] | None:
    epochs = [sample.epoch for sample in node.samples() if sample.epoch is not None]
    if not epochs:
        return None
    return min(epochs), max(epochs)


def format_window(bounds: tuple[int, int] | None) -> str:
    if bounds is None:
        return "-"
    first, last = bounds
    zone = time.strftime("%Z", time.localtime(last))
    if first == last:
        return "%s %s" % (time.strftime("%H:%M:%S", time.localtime(first)), zone)
    same_day = (time.strftime("%Y-%m-%d", time.localtime(first))
                == time.strftime("%Y-%m-%d", time.localtime(last)))
    if same_day:
        return "%s-%s %s" % (time.strftime("%H:%M:%S", time.localtime(first)),
                             time.strftime("%H:%M:%S", time.localtime(last)), zone)
    return "%s-%s %s" % (time.strftime("%m-%dT%H:%M:%S", time.localtime(first)),
                         time.strftime("%m-%dT%H:%M:%S", time.localtime(last)), zone)


def format_stamp(epoch: int | None) -> str:
    if epoch is None:
        return "-"
    return "%s %s" % (time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch)),
                      time.strftime("%Z", time.localtime(epoch)))


def format_duration(seconds: int | None) -> str:
    if seconds is None:
        return "-"
    seconds = int(seconds)
    if seconds < 0:
        return "-"
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    if days:
        return "%d-%02d:%02d:%02d" % (days, hours, minutes, secs)
    if hours:
        return "%02d:%02d:%02d" % (hours, minutes, secs)
    return "%02d:%02d" % (minutes, secs)


def spark_values(node, metric: str) -> list[float | None]:
    return [value for _epoch, value in series(node, metric)]
