import dataclasses
import math
from collections.abc import Iterable, Sequence

from sgpu.view import tree as jtree
from sgpu.view.tree import MISSING, Value, _Missing, format_value

BAR_WIDTH = 34

BANDS = ("GOOD", "OK", "BAD")

Span = tuple[str, str]
Line = list[Span]


def plain(lines: Sequence[Line]) -> list[str]:
    return ["".join(text for text, _style in line) for line in lines]


def line_width(line: Line) -> int:
    return sum(len(text) for text, _style in line)


def jobs_under(node) -> list["jtree.JobNode"]:
    if isinstance(node, jtree.Tree):
        return [job for user in node.users for job in user.jobs]
    if isinstance(node, jtree.UserNode):
        return list(node.jobs)
    if isinstance(node, jtree.JobNode):
        return [node]
    return []


def job_ids_under(node) -> list[str]:
    return [job.jobid for job in jobs_under(node)]


@dataclasses.dataclass(frozen=True)
class Bar:
    metric: str
    value: Value
    jobs: int
    percent: bool

    @property
    def filled(self) -> int:
        if isinstance(self.value, _Missing) or not self.percent or not math.isfinite(self.value):
            return 0
        return max(0, min(BAR_WIDTH, int(round(float(self.value) / 100.0 * BAR_WIDTH))))


def is_percent(metric: str) -> bool:
    return metric.strip().endswith("%")


def bars(node, metrics: Iterable[str]) -> list[Bar]:
    from sgpu.view import stats

    group = jobs_under(node)
    out: list[Bar] = []
    for metric in metrics:
        per_job = []
        for job in group:
            stat = stats.stats_for(job, metric)
            if stat.reported:
                per_job.append(float(stat.mean))
        value: Value = (sum(per_job) / len(per_job)) if per_job else MISSING
        out.append(Bar(metric=metric, value=value, jobs=len(per_job),
                       percent=is_percent(metric)))
    return out


def bar_spans(rows: Sequence[Bar], colors=None, label_width: int = 9) -> list[Line]:
    out: list[Line] = []
    for bar in rows:
        head = ("%*s  " % (label_width, bar.metric), "")
        if isinstance(bar.value, _Missing) or not math.isfinite(bar.value):
            out.append([head, ("-", "")])
        elif bar.percent:
            style = colors.for_value(bar.metric, float(bar.value)) if colors else ""
            out.append([head,
                        ("█" * bar.filled, style),
                        ("░" * (BAR_WIDTH - bar.filled), ""),
                        ("  %5.1f%%" % float(bar.value), style)])
        else:
            out.append([head, (format_value(bar.value), "")])
    return out


def bar_lines(rows: Sequence[Bar], label_width: int = 9) -> list[str]:
    return plain(bar_spans(rows, None, label_width))


@dataclasses.dataclass(frozen=True)
class MetricCounts:
    metric: str
    used: Value
    jobs: int
    good: int
    ok: int
    bad: int

    def cells(self) -> tuple[str, str, str, str, str]:
        return (format_value(self.used), str(self.jobs),
                str(self.good), str(self.ok), str(self.bad))


HEADERS = ("METRIC", "USED", "JOBS", "GOOD", "OK", "BAD")


def metric_counts(node, metrics: Iterable[str], verdicts) -> list[MetricCounts]:
    from sgpu.view import stats

    wanted = set(job_ids_under(node))
    group = [job for job in jobs_under(node)]
    out: list[MetricCounts] = []

    for metric in metrics:
        tally = {band: 0 for band in BANDS}
        values: list[float] = []
        for job in group:
            stat = stats.stats_for(job, metric)
            if not stat.reported:
                continue
            values.append(float(stat.mean))
            band = verdicts.band_for(job.jobid, metric) if verdicts else None
            if band in tally:
                tally[band] += 1
        used: Value = (sum(values) / len(values)) if values else MISSING
        out.append(MetricCounts(metric=metric, used=used, jobs=len(values),
                                good=tally["GOOD"], ok=tally["OK"], bad=tally["BAD"]))
    assert wanted or not group
    return out


def counts_spans(rows: Sequence[MetricCounts], colors=None,
                 label_width: int = 10) -> list[Line]:
    out: list[Line] = [[("%-*s %7s" % (label_width, HEADERS[0], HEADERS[1]), "")]]
    for band in BANDS:
        out[0].append((" %5s" % band, colors.for_band(band) if colors else ""))
    out[0].insert(1, (" %5s" % HEADERS[2], ""))

    for row in rows:
        used, jobs, good, ok, bad = row.cells()
        line: Line = [("%-*s %7s %5s" % (label_width, row.metric, used, jobs), "")]
        for band, count in zip(BANDS, (good, ok, bad)):
            style = colors.for_band(band) if colors and count != "0" else ""
            line.append((" %5s" % count, style))
        out.append(line)
    return out


@dataclasses.dataclass(frozen=True)
class Offender:
    """A job of the ranking. ``reason`` says why its label is no-data because a metric it reads
    is unknown, and is shown beside it."""

    jobid: str
    user: str
    label: str
    rank: Value
    graded: bool
    reason: str = ""

    @property
    def shown(self) -> str:
        if not self.reason:
            return self.label
        return "%s (%s)" % (self.label, self.reason)


def offenders(node, verdicts, limit: int = 12) -> list[Offender]:
    if verdicts is None:
        return []

    rows: list[Offender] = []
    for job in jobs_under(node):
        label = verdicts.label_for(job.jobid)
        if label is None:
            continue
        rank = verdicts.rank_for(job.jobid)
        rows.append(Offender(jobid=job.jobid, user=job.user, label=label,
                             rank=MISSING if rank is None else rank,
                             graded=label != verdicts.NO_DATA,
                             reason=verdicts.reason_for(job.jobid)))

    rows.sort(key=lambda row: (
        0 if row.graded else 1,
        float(row.rank) if not isinstance(row.rank, _Missing) else 0.0,
        row.jobid))
    return rows[:limit]


def offender_spans(rows: Sequence[Offender], colors=None,
                   rank_metric: str = "") -> list[Line]:
    out: list[Line] = [[("%-14s %-10s %7s  %s"
                         % ("JOBID", "USER", rank_metric or "RANK", "LABEL"), "")]]
    for row in rows:
        rank = ("%7.1f" % float(row.rank)) if not isinstance(row.rank, _Missing) \
            else "%7s" % "-"
        style = colors.for_label(row.label) if colors else ""
        out.append([("%-14s %-10s %s  " % (row.jobid, row.user, rank), ""),
                    (row.shown, style)])
    return out


TWO_COLUMN_WIDTH = 104


def side_by_side(left: Sequence[Line], right: Sequence[Line], gap: int = 4) -> list[Line]:
    if not right:
        return list(left)
    if not left:
        return list(right)
    pad = max((line_width(line) for line in left), default=0) + gap
    height = max(len(left), len(right))
    out: list[Line] = []
    for index in range(height):
        head: Line = list(left[index]) if index < len(left) else []
        tail: Line = list(right[index]) if index < len(right) else []
        filler = pad - line_width(head)
        merged = head + ([(" " * filler, "")] if filler > 0 and tail else []) + tail
        out.append(merged)
    return out


def summary_spans(node, metrics: Iterable[str], verdicts, colors=None,
                  limit: int = 12, width: int = 0) -> list[Line]:
    group = jobs_under(node)
    metrics = list(metrics)

    if not group:
        return [[("No jobs in this selection.", "")], [("", "")],
                [("A summary describes a group; move the cursor to a job, a user,", "")],
                [("or the root of the tree.", "")]]

    left: list[Line] = [
        [("utilization (mean of %d job%s)"
          % (len(group), "" if len(group) == 1 else "s"), "")],
        [("", "")]]
    left.extend(bar_spans(bars(node, metrics), colors))

    if verdicts is None:
        left.append([("", "")])
        left.append([("by metric: needs sgpu scope for the GOOD/OK/BAD thresholds", "")])
        left.append([("  (they are site policy in sgpu scope's config, not arithmetic)", "")])
        return left

    left.append([("", "")])
    left.extend(counts_spans(metric_counts(node, metrics, verdicts), colors))
    left.append([("", "")])
    for note in ("GOOD/OK/BAD sum to JOBS. Utilization is",
                 "bimodal, so the counts say more than the",
                 "mean above them."):
        left.append([(note, "")])

    right: list[Line] = []
    ranked = offenders(node, verdicts, limit)
    if ranked:
        right = [[("worst first", "")], [("", "")]]
        right.extend(offender_spans(ranked, colors, verdicts.rank_metric))
        remaining = len(group) - len(ranked)
        if remaining > 0:
            right.append([("... %d more job%s"
                           % (remaining, "" if remaining == 1 else "s"), "")])

    if width and width >= TWO_COLUMN_WIDTH:
        return side_by_side(left, right)
    return left + ([[("", "")]] + right if right else [])


def summary_lines(node, metrics: Iterable[str], verdicts,
                  limit: int = 12, width: int = 0) -> list[str]:
    return plain(summary_spans(node, metrics, verdicts, None, limit, width))
