import dataclasses
import glob
import json
import os
import sqlite3
import sys

from sgpu import _cliutil

from . import health_gate, load_store, round_gate, settings
from .decision import ACTION_COLUMNS, Decision, whole
from .records import read_jsonl
from .vocabulary import ATTEMPTED, MAYBE_SENT

ROUND_SUFFIX = ".round.json"

ROUND_COLUMNS = ("run_id", "decided_at", "healthy", "reasons", "unchecked", "partitions_judged",
                 "partitions_refused", "classified_jobs", "confirmed_jobs", "snapshot")

CHECK_COLUMNS = ("run_id", "partition", "check_name", "scope", "outcome", "message")

WORST_FIRST = (health_gate.REFUSED, health_gate.UNCHECKED, health_gate.NOTE, health_gate.PASS)

HEALTH_COLUMNS = ("run_id", "partition", "swept_at", "window", "slurm_jobs",
                  "classified_jobs", "measured_jobs", "no_data_jobs", "wasteful_jobs",
                  "qualified_jobs", "gpu_wasteful_jobs", "gpu_qualified_jobs",
                  "power_units", "zero_power_units", "power_gpus", "zero_power_gpus",
                  "identity_ok",
                  "coverage", "healthy", "reasons", "notes",
                  "judged_labels", "problem_nodes", "silent_nodes", "snapshot",
                  "idle_rule",
                  "cpu_good_jobs", "cpu_bad_jobs", "cpu_small_jobs", "cpu_candidates",
                  "cpu_qualified_jobs", "gpu_good_jobs", "gpu_bad_jobs", "good_jobs",
                  "bad_jobs", "kind_refused_jobs", "cpu_idle_count")


def load_health(db: sqlite3.Connection, path: str) -> int:
    """Stores one health snapshot, its counts and verdict as columns and the whole snapshot,
    so that the kill stage can judge a stored run again. Raises ValueError, storing nothing,
    when the file is not a JSON object, its ``healthy`` flag is neither absent nor true or
    false, or the gate would refuse it as malformed (:func:`health_gate.malformed`), with the
    gate's reasons."""
    with open(path) as handle:
        health = json.load(handle)
    if not isinstance(health, dict):
        raise ValueError("health snapshot is not a JSON object: %s" % path)
    wrong = health_gate.malformed(health)
    if wrong:
        raise ValueError("health snapshot %s: %s" % (path, "; ".join(wrong)))
    if not health.get("run_id") or not health.get("partition"):
        raise KeyError("health snapshot has no run_id/partition: %s" % path)

    row = []
    for column in HEALTH_COLUMNS:
        value = health.get(column)
        if column == "snapshot":
            value = json.dumps(health, sort_keys=True, separators=(",", ":"))
        elif column in ("identity_ok", "healthy"):
            if value is not None and not isinstance(value, bool):
                raise ValueError("health snapshot %s: %s is %s, not true or false"
                                 % (path, column, json.dumps(value)))
            value = None if value is None else int(value)
        elif column in ("reasons", "notes"):
            value = "\n".join(value or [])
        elif column == "judged_labels":
            value = ",".join(value or [])
        elif column in ("problem_nodes", "silent_nodes"):
            value = json.dumps(value, sort_keys=True) if value else ""
        elif column == "coverage":
            value = None if value is None else float(value)
        elif column in ("power_gpus", "zero_power_gpus", "cpu_idle_count"):
            value = None if value is None else int(value)
        elif value is None:
            value = "" if column in ("window", "idle_rule") else 0
        row.append(value)

    with db:
        db.executemany(load_store._upsert("sweep_health", HEALTH_COLUMNS,
                                           ("run_id", "partition")), [tuple(row)])
        db.execute("DELETE FROM health_checks WHERE run_id = ? AND partition = ?",
                   (health["run_id"], health["partition"]))
        db.executemany(load_store._upsert("health_checks", CHECK_COLUMNS,
                                           CHECK_COLUMNS[:3]),
                       _check_rows(health))
    return 1


def _check_rows(health: dict) -> list[tuple]:
    """One row for each check name of the snapshot: its messages and its worst outcome."""
    merged: dict[str, dict] = {}
    for entry in health.get("checks") or []:
        one = merged.setdefault(entry["check"], {"scope": entry["scope"], "messages": [],
                                                 "outcome": entry["outcome"]})
        if entry["message"]:
            one["messages"].append(entry["message"])
        if WORST_FIRST.index(entry["outcome"]) < WORST_FIRST.index(one["outcome"]):
            one["outcome"] = entry["outcome"]
    return [(health["run_id"], health["partition"], name, one["scope"], one["outcome"],
             "\n".join(one["messages"])) for name, one in merged.items()]


def load_round(db: sqlite3.Connection, path: str) -> int:
    """Stores one round record by run id; ValueError, storing nothing, when it is malformed."""
    with open(path) as handle:
        record = json.load(handle)
    if not isinstance(record, dict):
        raise ValueError("round record is not a JSON object: %s" % path)
    wrong = round_gate.malformed(record)
    if wrong:
        raise ValueError("round record %s: %s" % (path, "; ".join(wrong)))
    row = (record["run_id"], record["decided_at"], int(record["healthy"]),
           "\n".join(record["reasons"]), ",".join(record["unchecked"]),
           record["partitions_judged"], record["partitions_refused"],
           record["classified_jobs"], record["confirmed_jobs"],
           json.dumps(record, sort_keys=True, separators=(",", ":")))
    with db:
        db.execute(load_store._upsert("round_health", ROUND_COLUMNS, ("run_id",)), row)
    return 1


_UNCERTAIN = ", ".join("'%s'" % word for word in (ATTEMPTED,) + MAYBE_SENT)

_REPLACES = (
    " WHERE CASE"
    " WHEN excluded.status = 'done' AND job_actions.status = 'done'"
    " AND excluded.action = 'kill' AND job_actions.start_s <> 0"
    " THEN excluded.decided_at < job_actions.decided_at"
    " WHEN excluded.status = 'done' THEN 1"
    " WHEN job_actions.status = 'done' THEN 0"
    " WHEN excluded.attempt <> '' AND excluded.attempt = job_actions.attempt"
    " THEN job_actions.outcome IN ({u})"
    " WHEN job_actions.outcome IN ({u}) THEN 0"
    " WHEN excluded.outcome IN ({u}) THEN 1"
    " ELSE excluded.decided_at >= job_actions.decided_at END").format(u=_UNCERTAIN)

_STARTED = ("SELECT start_s FROM job_observations"
            " WHERE run_id = ? AND partition = ? AND jobid = ?")


def _with_runs(db: sqlite3.Connection, decisions: list[Decision]) -> list[Decision]:
    """The decisions, each naming the run of the job it is about.

    A record written before decisions carried the job's start time names none; the stored
    observation it was decided on does. Without that observation, or with a stored start that
    is not a whole number (see :func:`whole`), the start stays 0.
    """
    for one in decisions:
        if not one.start_s:
            found = db.execute(_STARTED, (one.run_id, one.partition, one.jobid)).fetchone()
            if found and found[0]:
                one.start_s = whole(found[0])
    return decisions


def load_file(db: sqlite3.Connection, path: str) -> int:
    """Loads one decision or notice file, a row replacing the stored row with its key.

    A ``done`` row gives way only to another ``done`` row. A kill's ``done`` row of a run whose
    start time is known gives way only to an earlier one, so the first confirmation of a
    cancellation keeps its ``attempt`` id and time in whatever order files are loaded, and a
    second confirmation of it never makes its notice due again. A row whose cancellation or notice
    may have taken effect (outcome ``attempted``, ``sending`` or ``unknown``) gives way only to
    a ``done`` row or to the answer of the same attempt, which carries its ``attempt`` id; a
    record with no attempt id, such as a selection or a preview, never settles it, even one
    decided in the same second. A definite answer never gives way to the record its own attempt
    wrote before it. Any other row gives way to one that may have taken effect, and otherwise
    to a row decided no earlier. Loading files out of order, or one file again, therefore never
    loses a record that a job was canceled or told, or may have been. A row that repeats an
    earlier decision of its round about the same job run (``repeats`` set) stays in the file and
    is not loaded, so the first decision of that run stands.
    """
    records = read_jsonl(path)
    if not records:
        return 0

    decided = [one for one in Decision.from_records(records) if not one.repeats]
    rows = [one.row() for one in _with_runs(db, decided)]

    with db:
        db.executemany(load_store._upsert("job_actions", ACTION_COLUMNS, load_store.ACTION_KEY)
                       + _REPLACES, rows)
    return len(rows)


def counts(db: sqlite3.Connection) -> dict[str, int]:
    out = {status: count for status, count in db.execute(
        "SELECT status, COUNT(*) FROM job_actions GROUP BY status ORDER BY status")}
    out["health rows"] = db.execute("SELECT COUNT(*) FROM sweep_health").fetchone()[0]
    out["round rows"] = db.execute("SELECT COUNT(*) FROM round_health").fetchone()[0]
    out["check rows"] = db.execute("SELECT COUNT(*) FROM health_checks").fetchone()[0]
    return out


@dataclasses.dataclass(frozen=True)
class LoadActionsArgs:
    files: tuple[str, ...] = ()
    db: str = ""
    nolock: bool = False


def run_from(args: "LoadActionsArgs") -> int:
    """The stand-alone step: it holds the round lock of the output directory while it reads and
    renames the files, so it never takes a record file that a round or an armed send is still
    writing, and is refused with ``settings.Busy`` while one holds the lock. A round loads
    through :func:`load_held`, under the lock it holds already."""
    with settings.round_lock(settings.layout().base, store=args.db or settings.layout().db):
        return load_held(args)


def load_held(args: "LoadActionsArgs") -> int:
    """Loads and marks the files of ``args``, for a caller that holds the round lock."""
    store = args.db or settings.layout().db

    paths = sorted({p for pattern in args.files for p in glob.glob(pattern)})
    if not paths:
        print("load-actions: no files matched; nothing was decided", file=sys.stderr)
        return 0

    db = load_store.connect(store, args.nolock)
    try:
        before = counts(db)
        loaded, rows, failed = 0, 0, []
        for path in paths:
            try:
                if path.endswith(".health.json"):
                    count = load_health(db, path)
                elif path.endswith(ROUND_SUFFIX):
                    count = load_round(db, path)
                else:
                    count = load_file(db, path)
            except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
                print("load-actions: %s failed: %s: %s"
                      % (os.path.basename(path), type(exc).__name__,
                         _cliutil.redact_path(str(exc))), file=sys.stderr)
                failed.append(path)
                continue
            loaded += 1
            rows += count
            done = path + load_store.LOADED_SUFFIX
            try:
                os.replace(path, done)
            except OSError as exc:
                print("load-actions: %s loaded but could not be marked (%s); it will be"
                      " re-loaded next time, which changes nothing"
                      % (os.path.basename(path), _cliutil.redact_path(exc.strerror or exc)),
                      file=sys.stderr)
            print("load-actions: %s; %d row(s) -> %s"
                  % (os.path.basename(path), count, os.path.basename(done)),
                  file=sys.stderr)

        after = counts(db)
        print("load-actions: %d file(s), %d row(s) into %s" % (loaded, rows, store),
              file=sys.stderr)
        for status in sorted(set(before) | set(after)):
            delta = after.get(status, 0) - before.get(status, 0)
            print("  %-10s %7d rows (%+d)" % (status, after.get(status, 0), delta),
                  file=sys.stderr)
    finally:
        db.close()

    if failed:
        print("load-actions: %d file(s) failed and were left unloaded" % len(failed),
              file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    from sgpu.sweep import cli
    return cli.invoke(argv, command="load-actions")
