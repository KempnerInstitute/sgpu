import calendar
import contextlib
import math
import os
import re
import sqlite3
import struct
import sys
import time
import zlib
from collections.abc import Collection, Iterable, Mapping, Sequence
from importlib import resources
from typing import NamedTuple

from sgpu import _cliutil
from sgpu._epoch import formatted as _formatted
from sgpu._epoch import read_time

from . import dcgm
from .errors import ScopeError

NOLOCK_ENV = "SGPU_SCOPE_STORE_NOLOCK"

SCHEMA_VERSION = "1"

UNITS_VERSION = 2
RESCALED: dict[str, float] = {"nvlink": 1073.741824}
ZERO_MISSING = frozenset({"memtemp"})

LATER_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("scrape_windows", "presence", "TEXT NOT NULL DEFAULT ''"),
    ("archived_jobs", "nodes", "INTEGER NOT NULL DEFAULT 0"),
    ("scrape_windows", "host_points", "INTEGER NOT NULL DEFAULT 0"),
    ("scrape_windows", "host_kept_points", "INTEGER NOT NULL DEFAULT 0"),
    ("scrape_windows", "host_foreign_points", "INTEGER NOT NULL DEFAULT 0"),
    ("scrape_windows", "host_stale_points", "INTEGER NOT NULL DEFAULT 0"),
    ("scrape_windows", "runs_empty", "INTEGER NOT NULL DEFAULT 0"),
    ("archived_jobs", "qos", "TEXT NOT NULL DEFAULT ''"),
    ("archived_jobs", "submitted_at", "INTEGER"),
    ("archived_jobs", "eligible_at", "INTEGER"),
    ("scrape_windows", "runs_thin", "INTEGER NOT NULL DEFAULT 0"),
    ("archived_jobs", "series_at", "TEXT NOT NULL DEFAULT ''"),
    ("archived_jobs", "timelimit_s", "INTEGER"),
    ("archived_jobs", "timelimit", "TEXT NOT NULL DEFAULT ''"),
    ("archived_jobs", "cpus_alloc", "INTEGER NOT NULL DEFAULT 0"),
    ("archived_jobs", "mem_alloc_bytes", "INTEGER NOT NULL DEFAULT 0"),
    ("scrape_windows", "covered_from", "INTEGER"),
    ("scrape_windows", "covered_until", "INTEGER"),
    ("archived_jobs", "metrics", "TEXT NOT NULL DEFAULT ''"),
    ("archived_jobs", "expired_at", "TEXT NOT NULL DEFAULT ''"),
    ("scrape_windows", "runs_kept", "INTEGER NOT NULL DEFAULT 0"),
    ("gpu_scrapes", "units_version", "INTEGER NOT NULL DEFAULT 1"),
    ("host_scrapes", "units_version", "INTEGER NOT NULL DEFAULT 1"),
    ("job_metrics", "units_version", "INTEGER NOT NULL DEFAULT 1"),
)

MEMORY = ":memory:"

COMPRESS_MIN = 256

ENCODINGS = ("f4", "f4z", "f8", "f8z", "gone")


class StoreError(ScopeError):
    pass

def encode(values: Sequence[float], wide: bool = False) -> tuple[str, bytes]:
    """``values`` as an encoding tag and the blob it names: 8-byte floats when ``wide``, else
    4-byte ones, deflated when that is smaller.

    A series that holds a finite value beyond the 4-byte range, which 4 bytes would turn into
    an infinity, is written at 8 bytes too, so that the value is kept.
    """
    if not wide:
        try:
            raw = struct.pack("<%df" % len(values), *values)
        except OverflowError:
            wide = True
    if wide:
        raw = struct.pack("<%dd" % len(values), *values)
    tag = "f8" if wide else "f4"
    if len(raw) >= COMPRESS_MIN:
        packed = zlib.compress(raw, 6)
        if len(packed) < len(raw):
            return tag + "z", packed
    return tag, raw


def decode(encoding: str, blob: bytes | None, expected: int) -> list[float] | None:
    if encoding == "gone":
        return None
    if encoding not in ENCODINGS:
        raise StoreError("unknown series encoding %r (known: %s)"
                         % (encoding, ", ".join(ENCODINGS)))
    raw = zlib.decompress(blob) if encoding.endswith("z") else (blob or b"")
    code = "d" if encoding.startswith("f8") else "f"
    width = 8 if code == "d" else 4
    if len(raw) != expected * width:
        raise StoreError(
            "series holds %d sample(s) but the row says %d; refusing a row that "
            "disagrees with itself" % (len(raw) // width, expected))
    return list(struct.unpack("<%d%s" % (expected, code), raw))


def is_gap(value: float) -> bool:
    return math.isnan(value)


def corrected(metric: str, value: float | None, units_version: int) -> float | None:
    """Correct archived units and missing sensor readings without changing stored values."""
    if value is None or (metric in ZERO_MISSING and value == 0):
        return None
    if units_version < 2 and metric in RESCALED:
        return value * RESCALED[metric]
    return value


def needs_nolock(path: str, configured: bool | None = None) -> bool:
    """$SGPU_SCOPE_STORE_NOLOCK, then the configured value, then the filesystem rule."""
    raw = os.environ.get(NOLOCK_ENV)
    if raw not in (None, ""):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if configured is not None:
        return bool(configured)
    return _cliutil.nolock_by_path(path)


def schema_sql() -> str:
    return resources.files("sgpu.scope").joinpath("store.sql").read_text()


def _add_later_columns(db: sqlite3.Connection) -> None:
    for table, column, decl in LATER_COLUMNS:
        have = {row[1] for row in db.execute("PRAGMA table_info(%s)" % table)}
        if column and column not in have:
            db.execute("ALTER TABLE %s ADD COLUMN %s %s" % (table, column, decl))
            if (table, column) == ("archived_jobs", "series_at"):
                _seed_series_at(db)


def _seed_series_at(db: sqlite3.Connection) -> None:
    db.execute("UPDATE archived_jobs SET series_at = collected_at WHERE collected_at <> ''")


def connect(path: str, nolock: bool | None = None,
            read_only: bool = False) -> sqlite3.Connection:
    """A connection the caller owns and closes; `with` on it is a transaction and closes nothing.

    One that fails while it is being set up is closed here.
    """
    db = _open(path, nolock, read_only)
    try:
        _prepare(db, path == MEMORY, read_only)
    except BaseException:
        db.close()
        raise
    return db


def _open(path: str, nolock: bool | None, read_only: bool) -> sqlite3.Connection:
    if path == MEMORY:
        return sqlite3.connect(MEMORY, timeout=60)
    nolock = needs_nolock(path, nolock)
    if read_only or nolock:
        return sqlite3.connect(_cliutil.sqlite_uri(path, read_only, nolock), uri=True, timeout=60)
    return sqlite3.connect(os.path.abspath(path), timeout=60)


def _prepare(db: sqlite3.Connection, memory: bool, read_only: bool) -> None:
    if not memory:
        db.execute("PRAGMA busy_timeout=60000")
        if read_only:
            return
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA cache_size=-65536")
    db.executescript(schema_sql())
    _add_later_columns(db)
    db.commit()


def grid_of(db: sqlite3.Connection) -> tuple[int, int, str] | None:
    found = dict(db.execute(
        "SELECT name, value FROM store_meta WHERE name IN "
        "('window_seconds', 'step', 'cluster')"))
    if len(found) < 3:
        return None
    return int(found["window_seconds"]), int(found["step"]), found["cluster"]


def pin_grid(db: sqlite3.Connection, window_seconds: int, step: int,
             cluster: str) -> None:
    have = grid_of(db)
    if have is not None and have != (window_seconds, step, cluster):
        raise StoreError(
            "this store was built on window=%ds step=%ds cluster=%s and is being written "
            "with window=%ds step=%ds cluster=%s. Fragments from two grids overlap and "
            "cannot be reconciled: a reader stitching them would count scrapes twice. "
            "Restore the original setting, or collect into a new store."
            % (have[0], have[1], have[2], window_seconds, step, cluster))
    rows = (("schema_version", SCHEMA_VERSION), ("window_seconds", str(window_seconds)),
            ("step", str(step)), ("cluster", cluster))
    db.executemany(_cliutil.upsert("store_meta", ("name", "value"), ("name",)), rows)


class Job(NamedTuple):
    jobid_raw: int
    run_start: int
    jobid: str
    state: str
    partition: str = ""
    user: str = ""
    account: str = ""
    qos: str = ""
    gpu_model: str = ""
    gpus_alloc: int = 0
    nodes: int = 0
    submitted_at: int | None = None
    eligible_at: int | None = None
    started_at: int | None = None
    ended_at: int | None = None
    elapsed_s: int | None = None
    timelimit_s: int | None = None
    timelimit: str = ""
    cpus_alloc: int = 0
    mem_alloc_bytes: int = 0


class Card(NamedTuple):
    jobid_raw: int
    run_start: int
    uuid: str
    node: str = ""
    minor: str = ""
    model: str = ""
    mig: bool = False


class Fragment(NamedTuple):
    jobid_raw: int
    run_start: int
    level: str
    unit: str
    metric: str
    first_stamp: int
    values: Sequence[float]
    wide: bool = False


class NodeAlloc(NamedTuple):
    jobid_raw: int
    run_start: int
    node: str
    cpus: int = 0
    total_memory: int = 0


class Folded(NamedTuple):
    arrived: int
    total: float | None
    minimum: float | None
    maximum: float | None
    first: float | None
    last: float | None


def _as_gaps(values: Sequence[float]) -> list[float]:
    """``values`` with each one that is not a finite number made a gap (NaN).

    Prometheus can answer ``+Inf`` or ``-Inf``, which is no reading the archive can hold, and
    folding both would leave no sum at all.
    """
    return [v if math.isfinite(v) else math.nan for v in values]


def fold(values: Sequence[float]) -> Folded:
    """The finite values among ``values``, counted and summarized."""
    real = [v for v in values if math.isfinite(v)]
    if not real:
        return Folded(0, None, None, None, None, None)
    return Folded(len(real), math.fsum(real), min(real), max(real), real[0], real[-1])


_COUNTERS = ("runs_found", "runs_stored", "runs_skipped", "runs_empty", "runs_failed",
             "runs_thin", "runs_kept")
_WINDOW_COLUMNS = (
    "cluster", "window_start", "window_seconds", "step", "metrics", "partitions",
    "status", "collected_at", "attempts", "jobs", "gpus", "fragments",
) + _COUNTERS + ("host_filter", "presence", "detail", "covered_from", "covered_until")
_JOB_COLUMNS = (
    "cluster", "jobid_raw", "run_start", "jobid", "state", "partition", "user", "account",
    "qos", "gpu_model", "gpus_alloc", "nodes", "submitted_at", "eligible_at", "started_at",
    "ended_at", "elapsed_s", "timelimit_s", "timelimit", "cpus_alloc", "mem_alloc_bytes",
    "first_seen", "last_seen", "collected_at", "series_at", "metrics", "expired_at",
)
_CARD_COLUMNS = ("cluster", "jobid_raw", "run_start", "uuid", "node", "minor", "model",
                 "mig")
_NODE_COLUMNS = ("cluster", "jobid_raw", "run_start", "node", "cpus", "total_memory")
_FRAGMENT_TAIL = (
    "step", "first_stamp", "last_stamp", "expected", "arrived",
    "min", "max", "sum", "value_first", "value_last", "encoding", "series", "units_version",
)
_FRAGMENT_TABLE = {
    "gpu": ("gpu_scrapes", ("cluster", "jobid_raw", "run_start", "uuid", "metric")),
    "host": ("host_scrapes", ("cluster", "jobid_raw", "run_start", "node", "metric")),
}
_METRIC_COLUMNS = (
    "cluster", "jobid_raw", "run_start", "level", "unit", "metric", "ended_at", "value",
    "samples", "expected", "total", "min", "max", "value_first", "value_last",
    "first_stamp", "last_stamp", "closed_at", "units_version",
)


class Figure(NamedTuple):
    level: str
    unit: str
    metric: str
    value: float | None


def card_place(node: str, minor: str) -> str:
    """The unit of a GPU figure: its card's node and minor number, as scope keys its figures."""
    return "%s/%s" % (node, minor)


_NO_COVERAGE: tuple = (0, 0, None, None, None, None, None, None, None)


def _pooled(parts: Sequence[tuple]) -> tuple | None:
    """Several cards' coverage as one: counts and totals add and the extremes widen.

    A first or last value belongs to one card, so a pooled row has neither.
    """
    if not parts:
        return None
    totals = [p[2] for p in parts if p[2] is not None]
    return (sum(p[0] for p in parts), sum(p[1] for p in parts),
            math.fsum(totals) if totals else None,
            min((p[3] for p in parts if p[3] is not None), default=None),
            max((p[4] for p in parts if p[4] is not None), default=None),
            None, None, min(p[7] for p in parts), max(p[8] for p in parts))


def _coverage(db: sqlite3.Connection, cluster: str, job: Job,
              figures: Sequence[Figure]) -> list[tuple]:
    """The coverage behind each figure, from the run's stored samples.

    Samples name a card by UUID, while a GPU figure names it by node and minor number and a
    node figure pools the cards of its node, so both are matched through the run's archived
    cards. A node and minor number that several cards share names none of them. A host figure
    is a cgroup count, such as ``cpus``, and no series: a host series that a site metric of the
    same name stores is not behind it, so it has no coverage.
    """
    run = (cluster, job.jobid_raw, job.run_start)
    columns = ("metric, arrived, expected, sum, min, max, value_first, value_last, "
               "first_stamp, last_stamp")
    where = "WHERE cluster = ? AND jobid_raw = ? AND run_start = ?"
    by_card: dict[str, dict[str, tuple]] = {}
    for row in db.execute("SELECT uuid, %s FROM gpu_scrapes %s" % (columns, where), run):
        by_card.setdefault(row[1], {})[row[0]] = tuple(row[2:])
    at_place: dict[str, list[str]] = {}
    on_node: dict[str, list[str]] = {}
    for uuid, node, minor in db.execute(
            "SELECT uuid, node, minor FROM archived_gpus %s" % where, run):
        at_place.setdefault(card_place(node, minor), []).append(uuid)
        on_node.setdefault(node, []).append(uuid)
    out = []
    for fig in figures:
        cards = by_card.get(fig.metric, {})
        if fig.level == "job":
            seen = _pooled(list(cards.values()))
        elif fig.level == "node":
            seen = _pooled([cards[uuid] for uuid in on_node.get(fig.unit, ()) if uuid in cards])
        elif fig.level == "gpu":
            held = at_place.get(fig.unit, [])
            seen = cards.get(held[0]) if len(held) == 1 else None
        else:
            seen = None
        out.append(seen or _NO_COVERAGE)
    return out


_STAMP = "%Y-%m-%dT%H:%M:%SZ"


def _now() -> str:
    return time.strftime(_STAMP, time.gmtime())


OWING = ("partial", "failed")


class Pass(NamedTuple):
    """One collection pass as scrape_windows records it: the run ends it covered, and its scope."""
    status: str
    began: int
    until: int | None
    partitions: frozenset[str]
    metrics: frozenset[str]
    collected_at: str


_PASS_COLUMNS = ("status", "window_start", "covered_from", "covered_until", "partitions",
                 "metrics", "collected_at")


def _pass_select(db: sqlite3.Connection) -> str:
    """The pass columns to select; one an older shard lacks reads as NULL."""
    have = {row[1] for row in db.execute("PRAGMA table_info(scrape_windows)")}
    return ", ".join(column if column in have else "NULL AS %s" % column
                     for column in _PASS_COLUMNS)


def _names(text: str | None) -> frozenset[str]:
    return frozenset(name for name in (text or "").split(",") if name)


GPU_METRIC = "gpu:"
HOST_METRIC = "host:"


def scoped_metrics(gpu: Iterable[str], host: Iterable[str]) -> list[str]:
    """The metrics a pass asked for, as scrape_windows records them: each key with its catalog.

    The GPU and host catalogs share keys such as ``mem``, so a bare key would not say which.
    """
    return ([GPU_METRIC + key for key in dict.fromkeys(gpu)]
            + [HOST_METRIC + key for key in dict.fromkeys(host)])


def recorded_apart(names: Collection[str]) -> bool:
    """Whether a recorded metric list names each key with its catalog.

    Lists written before did not, and named every GPU catalog metric whatever was asked for.
    """
    return bool(names) and all(name.startswith((GPU_METRIC, HOST_METRIC)) for name in names)


def asked_metrics(text: str | None) -> tuple[frozenset[str], frozenset[str]] | None:
    """The GPU and the host metrics a recorded pass asked for; None for a list that does not say."""
    names = _names(text)
    if not recorded_apart(names):
        return None
    return _keys_of(names, GPU_METRIC), _keys_of(names, HOST_METRIC)


def _keys_of(names: frozenset[str], prefix: str) -> frozenset[str]:
    return frozenset(name[len(prefix):] for name in names if name.startswith(prefix))


def proven_metrics(recorded: str | None, gpu_held: Iterable[str],
                   host_held: Iterable[str]) -> tuple[set[str], set[str]]:
    """The GPU and the host metrics a stored run is known to have been asked for.

    That is the list its own collection recorded, which names the metrics Prometheus answered
    without samples too, and every metric the run holds. A run stored before runs recorded
    their list proves only what it holds.
    """
    gpu, host = set(gpu_held), set(host_held)
    found = asked_metrics(recorded)
    if found is not None:
        gpu |= found[0]
        host |= found[1]
    gpu.update(peak for peak, mean in dcgm.PEAK_OF.items() if mean in gpu)
    return gpu, host


def _epoch(stamp: str | None) -> int | None:
    found = read_time(stamp, _STAMP)
    return None if found is None else calendar.timegm(found)


def _pass(status: str, window_start: int, covered_from: int | None,
          covered_until: int | None, partitions: str | None, metrics: str | None,
          collected_at: str | None) -> Pass:
    """A recorded pass. Without a recorded interval it starts at its window, and a failed or
    partial one is taken to reach its collection time, the latest it could have looked."""
    until = covered_until
    if until is None and status in OWING:
        until = _epoch(collected_at)
    return Pass(status, window_start if covered_from is None else covered_from, until,
                _names(partitions), _names(metrics), collected_at or "")


def covers(done: Pass, owed: Pass) -> bool:
    """Whether the complete pass `done` looked at every run that `owed` may have left behind.

    That needs its interval to contain the other's and its partitions and metrics to include
    the other's. A metric list written before lists recorded each key's catalog named the
    whole GPU catalog whatever was asked for, so a pass whose list records them is not held to
    it. A complete pass with no recorded interval covers nothing.
    """
    return (done.status == "complete" and done.until is not None and owed.until is not None
            and done.began <= owed.began and done.until >= owed.until
            and owed.partitions <= done.partitions
            and (owed.metrics <= done.metrics
                 or (recorded_apart(done.metrics) and not recorded_apart(owed.metrics))))


def owing_since(db: sqlite3.Connection, cluster: str, oldest: int) -> int | None:
    """The window of the oldest failed or partial pass from `oldest` on that no later complete
    pass covers."""
    rows = db.execute("SELECT %s FROM scrape_windows WHERE cluster = ?" % _pass_select(db),
                      (cluster,)).fetchall()
    passes = [(row[1], _pass(*row)) for row in rows]
    done = [one for _start, one in passes if one.status == "complete"]
    left = [start for start, one in passes
            if one.status in OWING and start >= oldest
            and not any(other.collected_at > one.collected_at and covers(other, one)
                        for other in done)]
    return min(left) if left else None


def _with(names: Sequence[str], more: frozenset[str]) -> list[str]:
    return list(names) + sorted(more - set(names))


def mark_window(db: sqlite3.Connection, cluster: str, window_start: int,
                window_seconds: int, step: int, metrics: Sequence[str],
                partitions: Sequence[str], status: str, counters: Mapping[str, int],
                presence: str, jobs: int = 0, gpus: int = 0, fragments: int = 0,
                host_filter: str = "", detail: str = "",
                covered: tuple[int, int] | None = None) -> None:
    """Record a pass over the runs that ended within `covered`, under its aligned start.

    Every pass that starts in one window shares its row, so a failed or partial pass already
    recorded there stays owing unless this pass is complete and covers it. A complete pass
    that does not cover it leaves its interval and scope as they were; another failed or
    partial pass widens them to cover both.
    """
    unknown = sorted(set(counters) - set(_COUNTERS))
    if unknown:
        raise StoreError(
            "no column for counter %s; scrape_windows records %s. A counter without a "
            "column is silently zero, and a zero reads as a clean pass."
            % (", ".join(unknown), ", ".join(_COUNTERS)))
    stamp = _now()
    began, until = covered if covered is not None else (None, None)
    with db:
        before = db.execute(
            "SELECT attempts, detail, %s FROM scrape_windows WHERE cluster = ? "
            "AND window_start = ?" % _pass_select(db), (cluster, window_start)).fetchone()
        if before is not None:
            owed = _pass(*before[2:])
            this = _pass(status, window_start, began, until, ",".join(partitions),
                         ",".join(metrics), stamp)
            if owed.status in OWING and not covers(this, owed):
                if status in OWING:
                    partitions = _with(partitions, owed.partitions)
                    metrics = _with(metrics, owed.metrics)
                    began = min(this.began, owed.began)
                    until = (None if this.until is None or owed.until is None
                             else max(this.until, owed.until))
                else:
                    status, began, until = "partial", owed.began, owed.until
                    partitions, metrics = sorted(owed.partitions), sorted(owed.metrics)
                detail = detail or before[1]
        row = (cluster, window_start, window_seconds, step, ",".join(metrics),
               ",".join(partitions), status, stamp,
               (before[0] + 1) if before else 1, jobs, gpus, fragments,
               ) + tuple(counters.get(name, 0) for name in _COUNTERS) + (
               host_filter, presence, detail, began, until)
        db.execute(_cliutil.upsert("scrape_windows", _WINDOW_COLUMNS,
                                   ("cluster", "window_start")), row)


def write_run(db: sqlite3.Connection, cluster: str, job: Job, step: int,
              cards: Sequence[Card] = (), nodes: Sequence[NodeAlloc] = (),
              fragments: Sequence[Fragment] = (), figures: Sequence[Figure] = (),
              series: bool = True,
              complete: bool = True, metrics: Sequence[str] = ()) -> None:
    """Store one run. ``metrics`` is what its collection asked for, as scoped_metrics gives it.

    It adds and updates rows and deletes none; a run Prometheus answered without samples is
    stored by :func:`write_empty`.
    """
    stamp = _now()
    serialised = complete and series
    with db:
        _put_job(db, _job_row(cluster, job, stamp, stamp if complete else "",
                              stamp if serialised else "",
                              ",".join(metrics) if serialised else "", ""))
        db.executemany(
            _cliutil.upsert("archived_gpus", _CARD_COLUMNS,
                            ("cluster", "jobid_raw", "run_start", "uuid")),
            [(cluster, c.jobid_raw, c.run_start, c.uuid, c.node, c.minor, c.model,
              int(c.mig)) for c in cards])
        db.executemany(
            _cliutil.upsert("archived_nodes", _NODE_COLUMNS,
                            ("cluster", "jobid_raw", "run_start", "node")),
            [(cluster, n.jobid_raw, n.run_start, n.node, n.cpus, n.total_memory)
             for n in nodes])
        for level in ("gpu", "host"):
            table, keys = _FRAGMENT_TABLE[level]
            rows = []
            for frag in fragments:
                if frag.level != level:
                    continue
                values = _as_gaps(frag.values)
                folded = fold(values)
                expected = len(values)
                encoding, blob = encode(values, wide=frag.wide)
                rows.append((cluster, frag.jobid_raw, frag.run_start, frag.unit,
                             frag.metric, step, frag.first_stamp,
                             frag.first_stamp + (expected - 1) * step,
                             expected, folded.arrived,
                             folded.minimum, folded.maximum, folded.total,
                             folded.first, folded.last, encoding, blob, UNITS_VERSION))
            if rows:
                rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4]))
                db.executemany(_cliutil.upsert(table, keys + _FRAGMENT_TAIL, keys), rows)
        if figures:
            rows = [(cluster, job.jobid_raw, job.run_start, fig.level, fig.unit, fig.metric,
                     job.ended_at, fig.value) + seen + (stamp, UNITS_VERSION)
                    for fig, seen in zip(figures, _coverage(db, cluster, job, figures))]
            db.executemany(
                _cliutil.upsert("job_metrics", _METRIC_COLUMNS,
                                ("cluster", "jobid_raw", "run_start", "level", "unit",
                                 "metric")), rows)


RunKey = tuple[str, int, int]

Row = tuple[object, ...]


def _job_row(cluster: str, job: Job, stamp: str, collected_at: str, series_at: str,
             metrics: str, expired_at: str) -> Row:
    """The archived_jobs row of ``job``, in the order of _JOB_COLUMNS."""
    return (cluster, job.jobid_raw, job.run_start, job.jobid, job.state, job.partition,
            job.user, job.account, job.qos, job.gpu_model, job.gpus_alloc, job.nodes,
            job.submitted_at, job.eligible_at, job.started_at, job.ended_at, job.elapsed_s,
            job.timelimit_s, job.timelimit, job.cpus_alloc, job.mem_alloc_bytes,
            stamp, stamp, collected_at, series_at, metrics, expired_at)


def _put_job(db: sqlite3.Connection, row: Row) -> None:
    db.execute(_cliutil.upsert("archived_jobs", _JOB_COLUMNS, _RUN_KEY), row)


_MARKS = ("first_seen", "collected_at", "series_at", "metrics")

EMPTY = "empty"
REPLACED = "replaced"
EXPIRED = "expired"
KEPT = "kept"


class Emptied(NamedTuple):
    """What :func:`write_empty` did: ``outcome`` is EMPTY, REPLACED, EXPIRED or KEPT, and
    ``earlier`` is the ``series_at`` of the collection whose rows it deleted or kept, or ""."""
    outcome: str
    earlier: str


def write_empty(db: sqlite3.Connection, cluster: str, job: Job, metrics: Sequence[str] = (),
                held: bool = True) -> Emptied:
    """Store a run whose series were asked for and that Prometheus answered with no GPU samples.

    ``held`` says whether the server still held the run's whole window when it answered. When
    it did, the answer is authoritative: the rows an earlier collection stored for the run are
    deleted (REPLACED), and the run is stored without samples (EMPTY when it had none). When it
    did not, as for a run past the server's retention, the answer says nothing of the run: the
    rows stored for it are kept, and so are the markers of the collection that stored them,
    while its identity, ``last_seen`` and ``expired_at`` are written (KEPT). A run that holds
    no rows is then stored without samples and marked expired (EXPIRED). One transaction.
    """
    stamp = _now()
    run: RunKey = (cluster, job.jobid_raw, job.run_start)
    listed = ",".join(metrics)
    with db:
        stored = _holds(db, run)
        marks = _marks_of(db, [run]) if stored else []
        earlier = str(marks[0][_MARKS.index("series_at")]) if marks else ""
        if stored and not held:
            _put_job(db, _job_row(cluster, job, stamp, "", "", "", stamp))
            _restore_marks(db, marks)
            return Emptied(KEPT, earlier)
        if stored:
            for table in _RUN_TABLES:
                _delete_runs(db, table, [run])
        _put_job(db, _job_row(cluster, job, stamp, stamp, stamp, listed,
                              "" if held else stamp))
    if not held:
        return Emptied(EXPIRED, "")
    return Emptied(REPLACED, earlier) if stored else Emptied(EMPTY, "")


def _holds(db: sqlite3.Connection, run: RunKey) -> bool:
    """Whether ``db`` holds a row of ``run`` in a table below archived_jobs."""
    return any(db.execute("SELECT 1 FROM %s WHERE %s LIMIT 1" % (table, _RUN_WHERE),
                          run).fetchone() is not None
               for table in _RUN_TABLES)


def _marks_of(db: sqlite3.Connection, runs: Iterable[RunKey]) -> list[Row]:
    """The collection markers of these runs, each followed by its key, as
    :func:`_restore_marks` takes them; a run with no archived_jobs row has none."""
    out = []
    for run in runs:
        row = db.execute("SELECT %s FROM archived_jobs WHERE %s"
                         % (", ".join(_MARKS), _RUN_WHERE), run).fetchone()
        if row is not None:
            out.append(tuple(row) + tuple(run))
    return out


def _restore_marks(db: sqlite3.Connection, marks: Sequence[Row]) -> None:
    db.executemany("UPDATE archived_jobs SET %s WHERE %s"
                   % (", ".join("%s = ?" % column for column in _MARKS), _RUN_WHERE), marks)


def collected_runs(db: sqlite3.Connection, cluster: str,
                   runs: Sequence[tuple[int, int]],
                   require_series: bool = True) -> set:
    if not runs:
        return set()
    marker = "series_at" if require_series else "collected_at"
    wanted = set(runs)
    found = set()
    ids = sorted({raw for raw, _ in runs})
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        for row in db.execute(
                "SELECT jobid_raw, run_start FROM archived_jobs WHERE cluster = ? "
                "AND %s <> '' AND jobid_raw IN (%s)"
                % (marker, ", ".join("?" * len(chunk))), [cluster, *chunk]):
            if (row[0], row[1]) in wanted:
                found.add((row[0], row[1]))
    return found


_RUN_CHUNK = 500


def _of_runs(db: sqlite3.Connection, cluster: str, keys: Collection[tuple[int, int]],
             sql: str) -> Iterable[tuple[tuple[int, int], object]]:
    """Each run in `keys` that `sql` finds, with the value it selects for it.

    `sql` selects jobid_raw, run_start and one value, and takes the cluster and a list of raw
    job ids.
    """
    ids = sorted({raw for raw, _ in keys})
    for at in range(0, len(ids), _RUN_CHUNK):
        chunk = ids[at:at + _RUN_CHUNK]
        for raw, run_start, value in db.execute(sql % ", ".join("?" * len(chunk)),
                                                [cluster, *chunk]):
            if (raw, run_start) in keys:
                yield (raw, run_start), value


_HELD_SQL = ("SELECT DISTINCT jobid_raw, run_start, metric FROM %s WHERE cluster = ? "
             "AND jobid_raw IN (%%s)%s")


def covered_runs(db: sqlite3.Connection, cluster: str, runs: Sequence[tuple[int, int]],
                 gpu: Collection[str], host: Collection[str]) -> set:
    """The runs whose series are stored and proven to cover these GPU and host metrics.

    A run covers what proven_metrics proves for it. A run stored without cards was answered
    with no GPU samples at all, which no metric list changes, so it covers every metric.
    """
    wanted = set(runs)
    recorded = dict(_of_runs(
        db, cluster, wanted, "SELECT jobid_raw, run_start, metrics FROM archived_jobs "
        "WHERE cluster = ? AND series_at <> '' AND jobid_raw IN (%s)"))
    need_gpu, need_host = set(gpu), set(host)

    def enough(proven: tuple[set[str], set[str]]) -> bool:
        return need_gpu <= proven[0] and need_host <= proven[1]

    found = {key for key, text in recorded.items()
             if enough(proven_metrics(str(text), (), ()))}
    short = set(recorded) - found
    if not short:
        return found
    carded = {key for key, _one in _of_runs(
        db, cluster, short, "SELECT DISTINCT jobid_raw, run_start, 1 FROM archived_gpus "
        "WHERE cluster = ? AND jobid_raw IN (%s)")}
    held: dict[tuple[int, int], tuple[set[str], set[str]]] = {}
    for table, extra, catalog in (("gpu_scrapes", "", 0),
                                  ("job_metrics", " AND level = 'job'", 0),
                                  ("host_scrapes", "", 1)):
        for key, metric in _of_runs(db, cluster, short, _HELD_SQL % (table, extra)):
            held.setdefault(key, (set(), set()))[catalog].add(str(metric))
    for key in short:
        gpu_held, host_held = held.get(key, (set(), set()))
        if key not in carded or enough(proven_metrics(str(recorded[key]), gpu_held,
                                                      host_held)):
            found.add(key)
    return found


_MERGE_TABLES: tuple[str, ...] = (
    "archived_metrics", "scrape_windows", "archived_jobs", "archived_gpus",
    "archived_nodes", "gpu_scrapes", "host_scrapes", "job_metrics",
)

_MERGE_CHUNK = 2000

_KEEP: dict[str, str] = {
    "scrape_windows": " WHERE scrape_windows.status NOT IN (%s)"
                      % ", ".join("'%s'" % status for status in OWING),
}

_MERGE_KEYS: dict[str, tuple[str, ...]] = {
    "archived_metrics": ("metric",),
    "scrape_windows": ("cluster", "window_start"),
    "archived_jobs": ("cluster", "jobid_raw", "run_start"),
    "archived_gpus": ("cluster", "jobid_raw", "run_start", "uuid"),
    "archived_nodes": ("cluster", "jobid_raw", "run_start", "node"),
    "gpu_scrapes": ("cluster", "jobid_raw", "run_start", "uuid", "metric"),
    "host_scrapes": ("cluster", "jobid_raw", "run_start", "node", "metric"),
    "job_metrics": ("cluster", "jobid_raw", "run_start", "level", "unit", "metric"),
}


_RUN_TABLES: tuple[str, ...] = (
    "archived_gpus", "archived_nodes", "gpu_scrapes", "host_scrapes", "job_metrics",
)

_RUN_KEY = ("cluster", "jobid_raw", "run_start")

_RUN_WHERE = " AND ".join("%s = ?" % column for column in _RUN_KEY)

_DELETE_CHUNK = 2000


def _delete_runs(db: sqlite3.Connection, table: str, runs: Sequence[Row]) -> None:
    delete = "DELETE FROM %s WHERE %s" % (table, _RUN_WHERE)
    for at in range(0, len(runs), _DELETE_CHUNK):
        db.executemany(delete, runs[at:at + _DELETE_CHUNK])


def _replace_runs(target: sqlite3.Connection, source: sqlite3.Connection,
                  table: str) -> int:
    """Delete from `target` the runs that `source` holds rows for in `table`, and only those.

    Nothing is committed here: the caller's transaction publishes the deletion together with
    the rows that replace it.
    """
    runs = source.execute("SELECT DISTINCT %s FROM %s" % (", ".join(_RUN_KEY), table)).fetchall()
    _delete_runs(target, table, runs)
    return len(runs)


def _empty_answers(source: sqlite3.Connection) -> tuple[set[RunKey], set[RunKey]]:
    """The runs whose series a part asked for and that it holds no row of, in two sets.

    In the first, the server still held the run's window when it answered, so the empty answer
    replaces what the shard holds. In the second, it no longer did, or the part is too old to
    record which, so the answer says nothing of the run.
    """
    have = {row[1] for row in source.execute("PRAGMA table_info(archived_jobs)")}
    if not have:
        return set(), set()
    holding: set[Row] = set()
    for table in _RUN_TABLES:
        columns = {row[1] for row in source.execute("PRAGMA table_info(%s)" % table)}
        if set(_RUN_KEY) <= columns:
            holding.update(tuple(row) for row in source.execute(
                "SELECT DISTINCT %s FROM %s" % (", ".join(_RUN_KEY), table)))
    recorded = "expired_at" in have
    authoritative: set[RunKey] = set()
    unsure: set[RunKey] = set()
    for cluster, raw, run_start, expired in source.execute(
            "SELECT cluster, jobid_raw, run_start, %s FROM archived_jobs WHERE %s <> ''"
            % ("expired_at" if recorded else "''",
               "series_at" if "series_at" in have else "collected_at")):
        run = (cluster, raw, run_start)
        if run not in holding:
            (authoritative if recorded and not expired else unsure).add(run)
    return authoritative, unsure


def months_in(path: str, nolock: bool | None = None) -> set:
    with contextlib.closing(connect(path, nolock=nolock, read_only=True)) as db:
        months = {_formatted("%Y-%m", row[0], utc=True)
                  for row in db.execute(
                      "SELECT DISTINCT ended_at FROM archived_jobs WHERE ended_at IS NOT NULL")}
    return {month for month in months if month}


def merge_into(target: sqlite3.Connection, part: str,
               nolock: bool | None = None) -> dict[str, int]:
    """Fold a part into `target` as one transaction, and say what it moved.

    A run's completion markers in archived_jobs and the rows that replace its samples commit
    together, so a merge that fails or is killed part way leaves the shard as it was. A failed
    or partial pass the shard records keeps its row: a part's pass in the same window is not
    known to cover it, and the next collect that does clears it.

    A run the part holds rows for has the shard's rows replaced table by table. A run whose
    series the part asked for and holds no row of has every row the shard holds for it deleted
    when the server still held its window, and none when it did not or the part does not say:
    those rows then keep the markers of the collection that stored them. The result counts
    the rows of each table, and under ``runs_emptied`` and ``runs_kept`` the runs of each kind
    that the shard held rows for.
    """
    theirs = None
    with contextlib.closing(connect(part, nolock=nolock, read_only=True)) as source:
        theirs = grid_of(source)
        if theirs is None:
            raise StoreError(
                "%s records no grid: it was never written to, or was written by something that "
                "did not pin one. Refusing to copy it blindly." % part)
        ours = grid_of(target)
        if ours is not None and ours != theirs:
            raise StoreError(
                "%s was built on window=%ds step=%ds cluster=%s; the shard is window=%ds "
                "step=%ds cluster=%s. Fragments from two grids overlap and cannot be "
                "reconciled." % ((part,) + theirs + ours))
        moved: dict[str, int] = {}
        with target:
            if ours is None:
                pin_grid(target, theirs[0], theirs[1], theirs[2])
            authoritative, unsure = _empty_answers(source)
            emptied = [run for run in sorted(authoritative) if _holds(target, run)]
            kept = [run for run in sorted(unsure) if _holds(target, run)]
            marks = _marks_of(target, kept)
            for table in _RUN_TABLES:
                _delete_runs(target, table, emptied)
            for table in _MERGE_TABLES:
                columns = [row[1] for row in source.execute("PRAGMA table_info(%s)" % table)]
                if not columns:
                    continue
                select = list(columns)
                if table == "archived_jobs" and "series_at" not in columns:
                    columns = columns + ["series_at"]
                    select = select + ["collected_at"]
                if table == "archived_jobs" and "metrics" not in columns:
                    columns = columns + ["metrics"]
                    select = select + ["''"]
                if table in ("gpu_scrapes", "host_scrapes", "job_metrics") and "units_version" not in columns:
                    columns = columns + ["units_version"]
                    select = select + ["1"]
                keys = _MERGE_KEYS.get(table)
                if table in _RUN_TABLES and set(_RUN_KEY) <= set(columns):
                    _replace_runs(target, source, table)
                if keys is None or not set(keys) <= set(columns):
                    print("warn: %s in %s has no usable key; merging it may reset columns the "
                          "part does not carry" % (table, os.path.basename(part)),
                          file=sys.stderr)
                    statement = "INSERT OR REPLACE INTO %s (%s) VALUES (%s)" % (
                        table, ", ".join(columns), ", ".join("?" * len(columns)))
                else:
                    statement = _cliutil.upsert(table, columns, keys) + _KEEP.get(table, "")
                cursor = source.execute("SELECT %s FROM %s" % (", ".join(select), table))
                count = 0
                while True:
                    rows = cursor.fetchmany(_MERGE_CHUNK)
                    if not rows:
                        break
                    target.executemany(statement, rows)
                    count += len(rows)
                moved[table] = count
            _restore_marks(target, marks)
            moved["runs_emptied"] = len(emptied)
            moved["runs_kept"] = len(kept)
    return moved


UNFINISHED = ("RUNNING", "PENDING", "SUSPENDED")

_JOB_FIELDS = (
    "jobid", "jobid_raw", "run_start", "state", "partition", "user", "account", "qos",
    "gpu_model", "gpus_alloc", "nodes", "submitted_at", "eligible_at", "started_at",
    "ended_at", "elapsed_s", "timelimit_s", "timelimit", "cpus_alloc", "mem_alloc_bytes",
)


def select_jobs(db: sqlite3.Connection, cluster: str, user: str | None = None,
                partition: str | None = None, jobids: Sequence[str] | None = None,
                began: int | None = None, ended: int | None = None,
                lastn: int | None = None,
                limit: int | None = None) -> list[dict[str, object]]:
    """The finished jobs the filters select, newest first, at most ``lastn`` or ``limit``.

    Named ``jobids`` are asked in batches, so that no statement binds more than 999 values,
    the most an SQLite build before 3.32 takes. The rows of all batches are then ordered and
    cut as the one statement would order and cut them; its order is total, since a run is
    one row.
    """
    where = ["cluster = ?", "ended_at IS NOT NULL",
             "state NOT IN (%s)" % ", ".join("?" * len(UNFINISHED))]
    params: list[object] = [cluster, *UNFINISHED]
    if user:
        where.append("user = ?")
        params.append(user)
    if partition:
        where.append("partition = ?")
        params.append(partition)
    if began is not None:
        where.append("ended_at >= ?")
        params.append(began)
    if ended is not None:
        where.append("ended_at <= ?")
        params.append(ended)
    cap = lastn if lastn is not None else limit
    capped = [] if cap is None else [int(cap)]
    head = "SELECT %s FROM archived_jobs WHERE %s" % (", ".join(_JOB_FIELDS), " AND ".join(where))
    tail = (" ORDER BY ended_at DESC, jobid_raw DESC, run_start DESC"
            + (" LIMIT ?" if capped else ""))
    if not jobids:
        return [dict(zip(_JOB_FIELDS, row)) for row in db.execute(head + tail, params + capped)]
    named = list(dict.fromkeys(str(j) for j in jobids))
    size = 999 - len(params) - len(capped)
    rows: list = []
    for at in range(0, len(named), size):
        chunk = named[at:at + size]
        rows += db.execute(head + " AND jobid IN (%s)" % ", ".join("?" * len(chunk)) + tail,
                           params + chunk + capped).fetchall()
    order = [_JOB_FIELDS.index(name) for name in ("ended_at", "jobid_raw", "run_start")]
    rows.sort(key=lambda row: [row[at] for at in order], reverse=True)
    if capped and capped[0] >= 0:
        rows = rows[:capped[0]]
    return [dict(zip(_JOB_FIELDS, row)) for row in rows]


_SHARD_RE = re.compile(r"^series-(\d{4})(?:-(\d{2}))?\.sqlite3$", re.ASCII)

GRANULARITIES = ("month", "year")


class Shard(NamedTuple):
    path: str
    name: str
    began: int
    ended: int


def _month_bounds(year: int, month: int | None) -> tuple[int, int]:
    if month is None:
        return (calendar.timegm((year, 1, 1, 0, 0, 0, 0, 0, 0)),
                calendar.timegm((year + 1, 1, 1, 0, 0, 0, 0, 0, 0)))
    nxt = (year + 1, 1) if month == 12 else (year, month + 1)
    return (calendar.timegm((year, month, 1, 0, 0, 0, 0, 0, 0)),
            calendar.timegm((nxt[0], nxt[1], 1, 0, 0, 0, 0, 0, 0)))


def shard_name(stamp: int, granularity: str = "month") -> str:
    if granularity not in GRANULARITIES:
        raise StoreError("unknown shard granularity %r (known: %s)"
                         % (granularity, ", ".join(GRANULARITIES)))
    parts = time.gmtime(stamp)
    if granularity == "year":
        return "series-%04d.sqlite3" % parts.tm_year
    return "series-%04d-%02d.sqlite3" % (parts.tm_year, parts.tm_mon)


def shards_in(directory: str) -> list[Shard]:
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    found = []
    for name in names:
        match = _SHARD_RE.match(name)
        if not match:
            continue
        year = int(match.group(1))
        month = int(match.group(2)) if match.group(2) else None
        began, ended = _month_bounds(year, month)
        found.append(Shard(os.path.join(directory, name), name, began, ended))
    return sorted(found, key=lambda s: s.began, reverse=True)
