import dataclasses
import glob
import json
import os
import re
import sqlite3
import sys
import time
from collections.abc import Iterable
from importlib import resources

from sgpu import _cliutil, _lockprobe

from . import settings


def schema_sql() -> str:
    return resources.files(__package__).joinpath("schema.sql").read_text()

LOADED_SUFFIX = settings.LOADED_SUFFIX

OBSERVATION_COLUMNS = ("run_id", "partition", "jobid", "name", "user", "account",
                       "label", "verdict", "withheld", "qualified", "summary",
                       "observed_at", "gpu_label", "gpu_verdict", "gpu_qualified",
                       "timelimit_s", "timelimit", "cpus_alloc", "mem_alloc_bytes",
                       "gpus_alloc", "nodes", "start_s", "idle_now_s", "min_idle_s",
                       "idle_evidence", "jobid_raw", "idle_rule", "gpus_idle",
                       "idle_units", "job_kind", "cpu_label", "cpu_verdict", "cpu_qualified",
                       "cpu_busy_cores", "cpus_idle", "cpu_idle_count", "cpu_idle_s")

METRIC_COLUMNS = ("run_id", "partition", "jobid", "unit", "metric", "model", "n",
                  "expected", "min", "max", "mean", "swing", "below_share",
                  "idlemax_s", "idle_s", "active_s", "missing_s", "shape")


LATER_COLUMNS = (
    ("sweep_runs", "verdict_window", "TEXT NOT NULL DEFAULT ''"),
    ("job_actions", "source", "TEXT NOT NULL DEFAULT ''"),
    ("job_observations", "gpu_label", "TEXT NOT NULL DEFAULT ''"),
    ("job_observations", "gpu_verdict", "TEXT NOT NULL DEFAULT ''"),
    ("job_observations", "gpu_qualified",
     "INTEGER NOT NULL DEFAULT 0 CHECK (gpu_qualified IN (0, 1))"),
    ("sweep_health", "gpu_wasteful_jobs", "INTEGER NOT NULL DEFAULT 0"),
    ("sweep_health", "gpu_qualified_jobs", "INTEGER NOT NULL DEFAULT 0"),
    ("job_observations", "timelimit_s", "INTEGER"),
    ("job_observations", "timelimit", "TEXT NOT NULL DEFAULT ''"),
    ("job_observations", "cpus_alloc", "INTEGER NOT NULL DEFAULT 0"),
    ("job_observations", "mem_alloc_bytes", "INTEGER NOT NULL DEFAULT 0"),
    ("job_observations", "gpus_alloc", "INTEGER NOT NULL DEFAULT 0"),
    ("job_observations", "nodes", "INTEGER NOT NULL DEFAULT 0"),
    ("job_actions", "outcome", "TEXT NOT NULL DEFAULT ''"),
    ("job_observations", "start_s", "INTEGER"),
    ("job_observations", "idle_now_s", "INTEGER"),
    ("job_observations", "min_idle_s", "INTEGER"),
    ("job_observations", "idle_evidence", "TEXT NOT NULL DEFAULT ''"),
    ("sweep_health", "judged_labels", "TEXT NOT NULL DEFAULT ''"),
    ("sweep_health", "problem_nodes", "TEXT NOT NULL DEFAULT ''"),
    ("sweep_health", "silent_nodes", "TEXT NOT NULL DEFAULT ''"),
    ("job_actions", "attempt", "TEXT NOT NULL DEFAULT ''"),
    ("sweep_health", "power_gpus", "INTEGER"),
    ("sweep_health", "zero_power_gpus", "INTEGER"),
    ("job_observations", "jobid_raw", "TEXT NOT NULL DEFAULT ''"),
    ("job_actions", "jobid_raw", "TEXT NOT NULL DEFAULT ''"),
    ("sweep_health", "snapshot", "TEXT NOT NULL DEFAULT ''"),
    ("job_observations", "idle_rule", "TEXT NOT NULL DEFAULT ''"),
    ("job_observations", "gpus_idle", "INTEGER"),
    ("job_observations", "idle_units", "TEXT NOT NULL DEFAULT ''"),
    ("sweep_health", "idle_rule", "TEXT NOT NULL DEFAULT ''"),
    ("job_observations", "job_kind", "TEXT NOT NULL DEFAULT ''"),
    ("job_observations", "cpu_label", "TEXT NOT NULL DEFAULT ''"),
    ("job_observations", "cpu_verdict", "TEXT NOT NULL DEFAULT ''"),
    ("job_observations", "cpu_qualified",
     "INTEGER NOT NULL DEFAULT 0 CHECK (cpu_qualified IN (0, 1))"),
    ("job_observations", "cpu_busy_cores", "REAL"),
    ("job_observations", "cpus_idle", "INTEGER"),
    ("job_observations", "cpu_idle_count", "INTEGER"),
    ("job_observations", "cpu_idle_s", "INTEGER"),
    ("sweep_health", "cpu_good_jobs", "INTEGER NOT NULL DEFAULT 0"),
    ("sweep_health", "cpu_bad_jobs", "INTEGER NOT NULL DEFAULT 0"),
    ("sweep_health", "cpu_small_jobs", "INTEGER NOT NULL DEFAULT 0"),
    ("sweep_health", "cpu_candidates", "INTEGER NOT NULL DEFAULT 0"),
    ("sweep_health", "cpu_qualified_jobs", "INTEGER NOT NULL DEFAULT 0"),
    ("sweep_health", "gpu_good_jobs", "INTEGER NOT NULL DEFAULT 0"),
    ("sweep_health", "gpu_bad_jobs", "INTEGER NOT NULL DEFAULT 0"),
    ("sweep_health", "good_jobs", "INTEGER NOT NULL DEFAULT 0"),
    ("sweep_health", "bad_jobs", "INTEGER NOT NULL DEFAULT 0"),
    ("sweep_health", "kind_refused_jobs", "INTEGER NOT NULL DEFAULT 0"),
    ("sweep_health", "cpu_idle_count", "INTEGER"),
)

LATER_INDEXES = (
    "CREATE INDEX IF NOT EXISTS obs_gpu_qualified"
    " ON job_observations (gpu_qualified, observed_at)",
    "CREATE INDEX IF NOT EXISTS obs_cpu_qualified"
    " ON job_observations (cpu_qualified, observed_at)",
    "CREATE INDEX IF NOT EXISTS act_jobid_raw ON job_actions (jobid_raw)",
    "CREATE INDEX IF NOT EXISTS obs_jobid_raw ON job_observations (jobid_raw)",
)


def _add_later_columns(db: sqlite3.Connection) -> None:
    for table, column, decl in LATER_COLUMNS:
        present = {row[1] for row in db.execute("PRAGMA table_info(%s)" % table)}
        if column not in present:
            db.execute("ALTER TABLE %s ADD COLUMN %s %s" % (table, column, decl))
    for statement in LATER_INDEXES:
        db.execute(statement)


def _statements_on(table: str) -> list[str]:
    """The schema's statements that create ``table`` and then its indexes."""
    return [statement.strip() for statement in schema_sql().split(";")
            if re.search(r"\b(?:TABLE IF NOT EXISTS|ON) %s\b" % table, statement)]


ACTION_KEY = ("jobid", "start_s", "action", "source")


def _action_key(db: sqlite3.Connection) -> tuple[str, ...]:
    return tuple(row[1] for row in sorted(db.execute("PRAGMA table_info(job_actions)"),
                                          key=lambda row: row[5]) if row[5])


_STARTED_RUN = ("COALESCE((SELECT o.start_s FROM job_observations AS o"
                " WHERE o.run_id = a.run_id AND o.partition = a.partition"
                " AND o.jobid = a.jobid), 0)")


def _key_actions(db: sqlite3.Connection) -> None:
    """Rebuilds a job_actions table whose key is not ACTION_KEY.

    A requeued job keeps its id, and Slurm reuses ids once its counter wraps, so a row is
    about one run of a job; a notice row is also about one thing, its source, so that a
    cancellation notice keeps its own delivery record beside an earlier warning. A table
    from before start_s gives each row the start time of the observation it was decided on,
    or 0 when that observation is not stored. The rebuilt table gets the schema's indexes and
    the LATER_INDEXES on it. The rebuild is one transaction: the store is rebuilt whole or left
    as it was.
    """
    if _action_key(db) == ACTION_KEY:
        return
    table, *indexes = _statements_on("job_actions")
    indexes += [statement for statement in LATER_INDEXES
                if re.search(r"\bON job_actions\b", statement)]
    db.execute("BEGIN IMMEDIATE")
    try:
        if _action_key(db) != ACTION_KEY:
            columns = [row[1] for row in db.execute("PRAGMA table_info(job_actions)")]
            values = ["a." + column for column in columns]
            if "start_s" not in columns:
                columns.append("start_s")
                values.append(_STARTED_RUN)
            db.execute("ALTER TABLE job_actions RENAME TO job_actions_before")
            db.execute(table)
            db.execute("INSERT INTO job_actions (%s) SELECT %s FROM job_actions_before AS a"
                       % (", ".join(columns), ", ".join(values)))
            db.execute("DROP TABLE job_actions_before")
            for statement in indexes:
                db.execute(statement)
    except BaseException:
        db.rollback()
        raise
    db.commit()


def connect(path: str, nolock: bool = False) -> sqlite3.Connection:
    """The store at ``path``, created when missing; a refused ``[store] mode`` creates nothing."""
    mode = settings.store_mode()
    if nolock:
        db = sqlite3.connect(_cliutil.sqlite_uri(path, nolock=True), uri=True, timeout=60)
    else:
        db = sqlite3.connect(path, timeout=60)
    try:
        db.execute("PRAGMA busy_timeout=60000")
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(schema_sql())
        _add_later_columns(db)
        view = db.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'view' AND name = 'repeat_offenders'"
        ).fetchone()
        if view and "start_s" not in view[0]:
            statement = next(part for part in schema_sql().split(";")
                             if "CREATE VIEW IF NOT EXISTS repeat_offenders" in part)
            db.execute("DROP VIEW repeat_offenders")
            db.execute(statement)
        db.commit()
        _key_actions(db)
        _cliutil.apply_mode(path, mode)
    except BaseException:
        db.close()
        raise
    return db


def _upsert(table: str, columns: Iterable[str], keys: Iterable[str]) -> str:
    return _cliutil.upsert(table, list(columns), list(keys))


_COUNTS = ("cpus_alloc", "mem_alloc_bytes", "gpus_alloc", "nodes")

_NULLABLE_INTS = ("timelimit_s", "start_s", "idle_now_s", "min_idle_s", "gpus_idle", "cpus_idle",
                  "cpu_idle_count", "cpu_idle_s")

_FLAGS = ("qualified", "gpu_qualified", "cpu_qualified")

_NULLABLE_REALS = ("cpu_busy_cores",)

_TEXTS = ("job_kind", "cpu_label", "cpu_verdict")

_SQLITE_INTEGER = 2 ** 63


def _whole(record: dict, column: str) -> int | None:
    """The field as a whole number from 0 up to what SQLite holds, or None when absent or null.

    A negative number, a fraction, an infinity, NaN, a boolean or text raises ValueError
    instead of being stored, rounded or read as 0.
    """
    value = record.get(column)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if value is None or (type(value) is int and 0 <= value < _SQLITE_INTEGER):
        return value
    raise ValueError("job %s: %s is %r, not a whole number of 0 or more"
                     % (record.get("jobid"), column, value))


def _flag(record: dict, column: str) -> int:
    """The flag as 0 or 1; ``qualified`` is required and an absent ``gpu_qualified`` is false."""
    value = record[column] if column == "qualified" else record.get(column, False)
    if not isinstance(value, bool):
        raise ValueError("job %s: %s is %r, not true or false"
                         % (record.get("jobid"), column, value))
    return int(value)


def _real(record: dict, column: str) -> float | None:
    """The field as a finite number of 0 or more, or None when absent or null."""
    value = record.get(column)
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            number = float("inf")
        if 0 <= number < float("inf"):
            return number
    raise ValueError("job %s: %s is %r, not a finite number of 0 or more"
                     % (record.get("jobid"), column, value))


def _text(record: dict, column: str) -> str:
    value = record.get(column, "")
    if not isinstance(value, str):
        raise ValueError("job %s: %s is %r, not text" % (record.get("jobid"), column, value))
    return value


def _cell(record: dict, column: str):
    if column in _COUNTS:
        return _whole(record, column) or 0
    if column in _NULLABLE_INTS:
        return _whole(record, column)
    if column in _FLAGS:
        return _flag(record, column)
    if column in _NULLABLE_REALS:
        return _real(record, column)
    if column in _TEXTS:
        return _text(record, column)
    if column == "idle_units":
        units = record.get(column)
        return json.dumps(sorted(units), sort_keys=True) if units else ""
    return record.get(column, "")


def load_file(db: sqlite3.Connection, path: str) -> tuple[int, int]:
    with open(path) as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records:
        return 0, 0

    observations: list[tuple] = []
    sweep_metrics: list[tuple] = []
    metric_rows: list[tuple] = []
    for record in records:
        observations.append(tuple(_cell(record, c) for c in OBSERVATION_COLUMNS))
        key = (record["run_id"], record["partition"], record["jobid"])
        for metric, mean in record.get("sweep_metrics", {}).items():
            sweep_metrics.append(key + (metric, mean))
        for row in record.get("verdict_metrics", []):
            metric_rows.append(key + tuple(row.get(c) for c in METRIC_COLUMNS[3:]))

    first = records[0]
    run = (first["run_id"], first["partition"], os.path.abspath(path),
           time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), len(records),
           sum(1 for r in records if r["qualified"]), first.get("window", ""))

    with db:
        db.execute(_upsert("sweep_runs",
                           ("run_id", "partition", "source_file", "loaded_at",
                            "jobs", "qualified", "verdict_window"),
                           ("run_id", "partition")), run)
        db.executemany(_upsert("job_observations", OBSERVATION_COLUMNS,
                               ("run_id", "partition", "jobid")), observations)
        db.executemany(_upsert("observation_sweep_metrics",
                               ("run_id", "partition", "jobid", "metric", "mean"),
                               ("run_id", "partition", "jobid", "metric")),
                       sweep_metrics)
        db.executemany(_upsert("observation_metrics", METRIC_COLUMNS,
                               ("run_id", "partition", "jobid", "unit", "metric")),
                       metric_rows)
    return len(observations), len(metric_rows)


def counts(db: sqlite3.Connection) -> dict[str, int]:
    return {table: db.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0]
            for table in ("sweep_runs", "job_observations",
                          "observation_sweep_metrics", "observation_metrics")}


@dataclasses.dataclass(frozen=True)
class LoadJobsArgs:
    files: tuple[str, ...] = ()
    db: str = ""
    nolock: bool = False


def run_from(args: "LoadJobsArgs") -> int:
    store = args.db or settings.layout().db

    paths = sorted({p for pattern in args.files for p in glob.glob(pattern)})
    if not paths:
        print("load: no files matched", file=sys.stderr)
        return 1

    if not (args.nolock or settings.needs_nolock(store)):
        home = os.path.dirname(os.path.abspath(store))
        if os.path.isdir(home):
            try:
                _lockprobe.check(home)
            except (_lockprobe.Stalled, _lockprobe.Refused, ValueError) as exc:
                raise settings.ConfigError(_lockprobe.explain(home, exc)) from exc

    db = connect(store, args.nolock)
    try:
        before = counts(db)
        loaded = 0
        failed: list[str] = []
        for path in paths:
            try:
                obs, metrics = load_file(db, path)
            except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
                print("load: %s failed: %s: %s"
                      % (os.path.basename(path), type(exc).__name__,
                         _cliutil.redact_path(str(exc))), file=sys.stderr)
                failed.append(path)
                continue
            loaded += 1
            done = path + LOADED_SUFFIX
            try:
                os.replace(path, done)
            except OSError as exc:
                print("load: %s loaded but could not be marked (%s); it will be"
                      " re-loaded next time, which changes nothing"
                      % (os.path.basename(path), _cliutil.redact_path(exc.strerror or exc)),
                      file=sys.stderr)
            print("load: %s; %d observation(s), %d metric row(s) -> %s"
                  % (os.path.basename(path), obs, metrics,
                     os.path.basename(done)), file=sys.stderr)
        after = counts(db)
        print("load: %d file(s) into %s" % (loaded, store), file=sys.stderr)
        for table in sorted(after):
            delta = after[table] - before[table]
            print("  %-28s %7d rows (%+d)" % (table, after[table], delta),
                  file=sys.stderr)
    finally:
        db.close()

    if failed:
        print("load: %d file(s) failed and their runs are not stored: %s"
              % (len(failed), ", ".join(os.path.basename(p) for p in failed)),
              file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    from sgpu.sweep import cli
    return cli.invoke(argv, command="load-jobs")
