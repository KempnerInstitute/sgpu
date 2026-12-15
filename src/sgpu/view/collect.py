from __future__ import annotations

import dataclasses
import io
import sys
import time
from collections.abc import Mapping

from sgpu import _csvtable


@dataclasses.dataclass(frozen=True)
class Selection:
    mode: str = "running"
    explicit_mode: bool = False
    jobids: tuple[str, ...] = ()
    user: str | None = None
    all_users: bool = False
    account: str | None = None
    partition: str | None = None
    days: int | None = None
    lastn: int | None = None
    starttime: str | None = None
    endtime: str | None = None
    state: str | None = None
    min_elapsed: int | None = None
    window: int | None = None
    step: int | None = None
    all_metrics: bool = False
    timeout: float | None = None
    workers: int = 8

    @property
    def summary(self) -> str:
        if self.jobids:
            return "jobs " + ",".join(self.jobids)
        bits = []
        if self.partition:
            bits.append("partition %s" % self.partition)
        if self.account:
            bits.append("account %s" % self.account)
        if self.all_users:
            bits.append("all users")
        elif self.user:
            bits.append("user %s" % self.user)
        bits.append(self.mode)
        if self.mode == "finished":
            if self.starttime:
                bits.append("from %s%s" % (self.starttime,
                                           " to %s" % self.endtime if self.endtime else ""))
            elif self.lastn:
                bits.append("last %d job%s" % (self.lastn, "" if self.lastn == 1 else "s"))
            elif self.days:
                bits.append("last %d day%s" % (self.days, "" if self.days == 1 else "s"))
            if self.state:
                bits.append("state %s" % self.state)
        if self.min_elapsed:
            bits.append("min %dm" % (self.min_elapsed // 60))
        return " ".join(bits)


@dataclasses.dataclass(frozen=True)
class Fetch:
    """The series of a selection. ``failed`` gives, by job and header, why a query that a
    metric rests on failed: its blank cells are unknown, not absent."""

    columns: tuple[str, ...]
    rows: tuple[Mapping[str, str], ...]
    fetched_at: int
    selection: str = ""
    failed: Mapping[str, Mapping[str, str]] = dataclasses.field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.rows

    def age(self, now: int | None = None) -> int:
        return max(0, (int(time.time()) if now is None else now) - self.fetched_at)


def _request(selection: Selection, cfg=None):
    from sgpu.scope.select import Request

    kwargs = dict(
        mode=selection.mode,
        jobids=list(selection.jobids),
        user=selection.user,
        all_users=selection.all_users,
        account=selection.account,
        partition=selection.partition,
        days=selection.days,
        lastn=selection.lastn,
        starttime=selection.starttime,
        endtime=selection.endtime,
    )
    defaults = getattr(cfg, "defaults", None)

    if selection.min_elapsed is not None:
        kwargs["min_elapsed"] = selection.min_elapsed
    elif not selection.jobids and hasattr(defaults, "min_elapsed_for"):
        from sgpu.scope.config import parse_duration
        from sgpu.scope.errors import ScopeError
        value, key = defaults.min_elapsed_for(selection.mode)
        try:
            kwargs["min_elapsed"] = parse_duration(value)
        except ScopeError as exc:
            raise ScopeError("[defaults] %s in sgpu scope's config is invalid: %s"
                             % (key, exc))

    state = selection.state or getattr(defaults, "state", None)
    if state:
        kwargs["state"] = state

    if (selection.mode == "finished" and not selection.jobids
            and selection.days is None and selection.lastn is None
            and not selection.starttime and not selection.endtime):
        kwargs["days"] = getattr(defaults, "days", None)

    return Request(**kwargs)


def _options(cfg, selection: Selection):
    from sgpu.scope.report import RenderOptions

    specs = list(cfg.metrics.extended if selection.all_metrics else cfg.metrics.timeseries)
    cgroup = list(cfg.metrics.host_extended if selection.all_metrics
                  else cfg.metrics.host_timeseries)
    options = RenderOptions(
        view="all",
        csv=True,
        header=True,
        combined=True,
        window=selection.window,
        cgroup_specs=cgroup,
        thresholds=getattr(cfg, "timeslice_thresholds", None),
        color=False,
    )
    return options, specs


def _call_limit(selection: Selection, cfg) -> float:
    """Seconds each Slurm and Prometheus call of a fetch may take, never unlimited.

    ``[select] timeout``, else ``[defaults] timeout`` of scope.toml, else that key's default.
    """
    from sgpu.scope.config import DEFAULT_TIMEOUT

    for seconds in (selection.timeout, cfg.defaults.timeout):
        if seconds and seconds > 0:
            return seconds
    return DEFAULT_TIMEOUT


MORE_TIME = "allow more time with [select] timeout in view.toml."

SACCT_TIMEOUT = "narrow the selection, or " + MORE_TIME

SQUEUE_TIMEOUT = "the Slurm controller may be busy; try again, or " + MORE_TIME

SACCT_NOT_STARTED = "if the argument list is too long, narrow the selection with -N, -D, or -S/-E."


def _series(request, cfg, limit: float, selection: Selection, specs, options,
            failed: dict) -> str:
    from sgpu.scope.select import emit_timeseries
    from sgpu.scope.slurm import Hints, hints_for

    buf = io.StringIO()
    with hints_for(Hints(sacct_timeout=SACCT_TIMEOUT, squeue_timeout=SQUEUE_TIMEOUT,
                         sacct_not_started=SACCT_NOT_STARTED)):
        emit_timeseries(request, cfg, limit, selection.workers,
                        specs, selection.step, options, out=buf, failed=failed)
    return buf.getvalue()


def fetch(selection: Selection, config_path: str | None = None) -> Fetch:
    from sgpu.scope import config
    from sgpu.scope.errors import NoRunningJob

    cfg = config.load_config(config_path)
    limit = _call_limit(selection, cfg)
    options, specs = _options(cfg, selection)
    request = _request(selection, cfg)

    failed: dict = {}
    try:
        text = _series(request, cfg, limit, selection, specs, options, failed)
    except NoRunningJob:
        if selection.mode != "running" or not selection.jobids or selection.explicit_mode:
            raise
        print("sgpu view: %s not running; reading the historical view instead"
              % ", ".join(selection.jobids), file=sys.stderr)
        selection = dataclasses.replace(selection, mode="finished")
        failed = {}
        text = _series(_request(selection, cfg), cfg, limit, selection, specs, options, failed)
    stamp = int(time.time())

    if not text.strip():
        return Fetch(columns=(), rows=(), fetched_at=stamp, selection=selection.summary,
                     failed=failed)

    columns, rows = parse(text)
    return Fetch(columns=tuple(columns), rows=tuple(rows),
                 fetched_at=stamp, selection=selection.summary, failed=failed)


class NotJobscopeCsv(ValueError):
    pass


def parse(text: str) -> tuple[list[str], list[dict[str, str]]]:
    if not text.strip():
        return [], []

    columns, rows = _csvtable.read(io.StringIO(text))
    if columns is None:
        raise NotJobscopeCsv(
            "no 'JOBID' header row found; is this `sgpu scope --ts --csv` output? "
            "(do not pass -n, so the header is included)")
    return columns, rows


@dataclasses.dataclass(frozen=True)
class Verdicts:
    NO_DATA = "no-data"

    labels: Mapping[str, str]
    means: Mapping[str, Mapping[str, float]]
    bands: Mapping[str, Mapping[str, str]]
    ranks: Mapping[str, float]
    voting: tuple[str, ...]
    rank_metric: str = "GPU%"
    reasons: Mapping[str, str] = dataclasses.field(default_factory=dict)

    def label_for(self, jobid: str) -> str | None:
        return self.labels.get(jobid)

    def reason_for(self, jobid: str) -> str:
        """Why the job's label is no-data because a metric it reads is unknown, as a query
        that failed or no valid reading, or ""."""
        return self.reasons.get(jobid, "")

    def band_for(self, jobid: str, metric: str) -> str | None:
        return self.bands.get(jobid, {}).get(metric)

    def rank_for(self, jobid: str) -> float | None:
        return self.ranks.get(jobid)


_BAND_OF_STYLE = {"green": "GOOD", "yellow": "OK", "red": "BAD"}


def _bucket_of(thresholds, metric: str, value: float) -> str:
    if thresholds is None:
        return ""
    try:
        bucket = thresholds.grade(metric, value)
    except Exception:
        return ""
    return _BAND_OF_STYLE.get(bucket or "", "")


def classify(fetch: Fetch, config_path: str | None = None) -> Verdicts | None:
    if fetch.is_empty:
        return None
    try:
        from sgpu.scope import config
        from sgpu.scope.policy import UNANSWERED, UNREAD
        from sgpu.scope.report import RenderOptions, classify_units
    except Exception:
        return None

    try:
        cfg = config.load_config(config_path)
        thresholds = getattr(cfg, "timeslice_thresholds", None)
        options = RenderOptions(csv=True, header=True, combined=True,
                               thresholds=thresholds)
        classified = classify_units(list(fetch.rows), list(fetch.columns),
                                    options, level="job", failed=fetch.failed)
    except Exception:
        return None

    read = set(classified.voting) | set(classified.thresholds.floors)
    labels, means, bands, ranks, reasons = {}, {}, {}, {}, {}
    for verdict in classified.verdicts:
        jobid = verdict.key[0] if verdict.key else ""
        if not jobid:
            continue
        labels[jobid] = verdict.label
        if verdict.withheld == UNANSWERED:
            reasons[jobid] = "a query failed: " + "; ".join(
                why for header, why in fetch.failed[jobid].items() if header in read)
        elif verdict.withheld == UNREAD:
            reasons[jobid] = UNREAD
        means[jobid] = dict(verdict.means)
        ranks[jobid] = verdict.best_gpu
        bands[jobid] = {}
        for metric, value in verdict.means.items():
            if value is None:
                continue
            bucket = _bucket_of(thresholds, metric, value)
            if bucket:
                bands[jobid][metric] = bucket

    if not labels:
        return None
    return Verdicts(labels=labels, means=means, bands=bands, ranks=ranks,
                    voting=tuple(classified.voting), reasons=reasons)


class Colors:
    BAND_BUCKET = {"GOOD": "green", "OK": "yellow", "BAD": "red"}

    def __init__(self, palette, thresholds, plot_palette, grade) -> None:
        self._palette = palette
        self._thresholds = thresholds
        self._grade = grade
        self.chart_palette: tuple[int, ...] = tuple(plot_palette)

    def for_label(self, label: str) -> str:
        try:
            return self._palette.for_tier(label) or ""
        except Exception:
            return ""

    def for_value(self, metric: str, value: float) -> str:
        try:
            return self._grade(metric, value, self._thresholds, self._palette) or ""
        except Exception:
            return ""

    def for_band(self, band: str) -> str:
        bucket = self.BAND_BUCKET.get(band)
        if not bucket:
            return ""
        try:
            return self._palette.for_bucket(bucket) or ""
        except Exception:
            return ""


def colors(config_path: str | None = None) -> Colors | None:
    try:
        from sgpu.scope import config, plot
    except Exception:
        return None
    try:
        cfg = config.load_config(config_path)
        return Colors(palette=cfg.palette,
                      thresholds=getattr(cfg, "timeslice_thresholds", None),
                      plot_palette=getattr(getattr(cfg, "plot", None), "palette", ())
                      or PLOT_PALETTE_FALLBACK,
                      grade=plot.grade)
    except Exception:
        return None


PLOT_PALETTE_FALLBACK: tuple[int, ...] = (196, 46, 33, 208, 201, 51, 226, 129, 244, 39)


def slurm_facts_by_job(selection: Selection) -> dict[str, dict[str, str]]:
    if selection.mode != "running":
        return {}

    cmd = ["squeue", "-h", "-o", "%i|%M|%P", "--states=RUNNING"]
    if selection.jobids:
        cmd += ["-j", ",".join(selection.jobids)]
    else:
        if selection.user:
            cmd += ["-u", selection.user]
        if selection.partition:
            cmd += ["-p", selection.partition]
        if selection.account:
            cmd += ["-A", selection.account]

    try:
        import subprocess
        done = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=selection.timeout or 30)
    except Exception:
        return {}
    if done.returncode != 0:
        return {}

    out: dict[str, dict[str, str]] = {}
    for line in done.stdout.splitlines():
        parts = line.split("|")
        if len(parts) >= 3 and parts[0].strip():
            out[parts[0].strip()] = {"elapsed": parts[1].strip(),
                                     "partition": parts[2].strip()}
    return out
