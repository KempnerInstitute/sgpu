"""One decision for a round, from the health snapshots of its partitions."""

import dataclasses
import json
import os
import sqlite3
import statistics
import sys
from collections.abc import Sequence

from . import health_gate, query, records, settings
from .health_gate import CLUSTER, NOTE, OUTCOMES, PASS, REFUSED, UNCHECKED
from .vocabulary import CPU_WASTEFUL, WASTEFUL

SCHEMA = 1

POOLED = "pooled_share"

CPU_POOLED = "cpu_pooled_share"

NO_GPU_CLASS = "the round acts on no GPU class"

FILE_NAME = "idle.round.json"

UNJUDGED = "unjudged"

CHECK_KEYS = ("check", "scope", "outcome", "message")

NO_SNAPSHOT = "no partition of this round has a health snapshot, so the round cannot be judged"

CLUSTER_CHECKS = tuple(name for name, scope, _check in health_gate.NAMED_CHECKS
                       if scope == CLUSTER)


def pooled_history(db, column: str, before: str,
                   idle_rule: str = "all") -> tuple[float | None, int]:
    """Median pooled column share of runs of idle_rule preceding the given run, and how many."""
    if db is None:
        return None, 0
    expression = health_gate.counted(db, column)
    if expression is None:
        return None, 0
    rows = db.execute(
        "SELECT SUM(%s), SUM(h.classified_jobs) FROM sweep_health h WHERE h.run_id < ?"
        " AND %s = ?"
        " GROUP BY h.run_id HAVING SUM(h.classified_jobs) > 0"
        " ORDER BY h.run_id DESC LIMIT %d"
        % (expression, health_gate.history_rule(db), health_gate.HISTORY_RUNS),
        (before, idle_rule)).fetchall()
    shares = [counted / float(classified) for counted, classified in rows]
    return (statistics.median(shares) if shares else None), len(shares)


def cpu_pooled_history(db, before: str, cpu_idle_count: int | None) -> tuple[float | None, int]:
    """Median pooled CPU share of earlier runs with this cpu_idle_count, and how many."""
    needed = {"cpu_qualified_jobs", "cpu_idle_count", "cpu_good_jobs", "cpu_bad_jobs",
              "cpu_candidates"}
    if db is None or not needed <= health_gate._columns(db, "sweep_health"):
        return None, 0
    rows = db.execute(
        "SELECT SUM(h.cpu_qualified_jobs), SUM(%s) FROM sweep_health h WHERE h.run_id < ?"
        " AND h.cpu_idle_count IS ?"
        " GROUP BY h.run_id HAVING SUM(%s) > 0"
        " ORDER BY h.run_id DESC LIMIT %d"
        % (health_gate.CPU_BASE, health_gate.CPU_BASE, health_gate.HISTORY_RUNS),
        (before, cpu_idle_count)).fetchall()
    shares = [counted / float(base) for counted, base in rows]
    return (statistics.median(shares) if shares else None), len(shares)


def _count(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _idle_count(snapshot: dict) -> int | None:
    value = snapshot.get("cpu_idle_count")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _cpu_base(snapshot: dict) -> int:
    return sum(_count(snapshot.get(key))
               for key in ("cpu_good_jobs", "cpu_bad_jobs", "cpu_candidates"))


def _name(snapshot: dict) -> str:
    named = snapshot.get("partition")
    return named if isinstance(named, str) and named else "?"


def _state(snapshot: dict) -> str:
    healthy = snapshot.get("healthy")
    if not isinstance(healthy, bool):
        return UNJUDGED
    return "healthy" if healthy else "unhealthy"


def _entries(snapshot: dict) -> list[dict]:
    found = snapshot.get("checks")
    if not isinstance(found, list):
        return []
    return [one for one in found
            if isinstance(one, dict) and isinstance(one.get("check"), str)
            and one.get("outcome") in OUTCOMES]


def _grouped(snapshots: Sequence[dict], name: str) -> list[dict]:
    """One entry of check ``name`` for each distinct outcome and message, in first-seen order."""
    found: dict[tuple[str, str], list[str]] = {}
    for snapshot in snapshots:
        for one in _entries(snapshot):
            if one["check"] != name:
                continue
            message = one.get("message")
            partitions = found.setdefault(
                (one["outcome"], message if isinstance(message, str) else ""), [])
            if _name(snapshot) not in partitions:
                partitions.append(_name(snapshot))
    return [{"check": name, "scope": CLUSTER, "outcome": outcome, "message": message,
             "partitions": partitions} for (outcome, message), partitions in found.items()]


def _pooled(classified: int, confirmed: int, bounds: health_gate.HealthBounds,
            median: float | None, runs: int, partitions: list[str]) -> dict:
    outcome, message = PASS, ""
    if not classified:
        outcome, message = NOTE, "no jobs were classified in this round"
    elif median is None or runs < bounds.min_history_runs:
        outcome = UNCHECKED
        message = ("no round history yet: %d run(s) recorded, %d needed"
                   % (runs, bounds.min_history_runs))
    elif median > 0 and confirmed / classified > median * bounds.max_history_jump:
        share = confirmed / classified
        outcome = REFUSED
        message = ("confirmed share %.0f%% over all partitions is %.1fx the median of %.0f%% "
                   "over %d runs" % (share * 100, share / median, median * 100, runs))
    return {"check": POOLED, "scope": CLUSTER, "outcome": outcome, "message": message,
            "partitions": partitions}


def _cpu_pooled(snapshots: Sequence[dict], bounds: health_gate.HealthBounds,
                median: float | None, runs: int, partitions: list[str]) -> dict:
    base = sum(_cpu_base(one) for one in snapshots)
    confirmed = sum(_count(one.get("cpu_qualified_jobs")) for one in snapshots)
    outcome, message = PASS, ""
    if not base:
        outcome, message = NOTE, "no CPU jobs were judged in this round"
    elif confirmed / base > bounds.max_confirmed_share:
        outcome = REFUSED
        message = ("%d of %d CPU jobs confirmed wasteful over all partitions (%.0f%%, allowed "
                   "%.0f%% here)" % (confirmed, base, confirmed * 100.0 / base,
                                    bounds.max_confirmed_share * 100))
    elif len({_idle_count(one) for one in snapshots}) > 1:
        outcome = UNCHECKED
        message = "the snapshots hold different CPU idle counts, so no CPU history is pooled"
    elif median is None or runs < bounds.min_history_runs:
        outcome = UNCHECKED
        message = ("no CPU round history yet: %d run(s) recorded, %d needed"
                   % (runs, bounds.min_history_runs))
    elif median > 0 and confirmed / base > median * bounds.max_history_jump:
        share = confirmed / base
        outcome = REFUSED
        message = ("CPU confirmed share %.0f%% over all partitions is %.1fx the median of %.0f%% "
                   "over %d runs" % (share * 100, share / median, median * 100, runs))
    return {"check": CPU_POOLED, "scope": CLUSTER, "outcome": outcome, "message": message,
            "partitions": partitions}


def decide(snapshots: Sequence[dict], bounds: health_gate.HealthBounds,
           median: float | None = None, runs: int = 0, labels: Sequence[str] | None = None,
           history: str = "", *, cpu_median: float | None = None, cpu_runs: int = 0) -> dict:
    """The round's record: healthy when no rule of the round refuses it."""
    reasons = [history] if history else []
    run_ids = sorted({one["run_id"] for one in snapshots
                      if isinstance(one.get("run_id"), str) and one["run_id"]})
    if not snapshots:
        reasons.append(NO_SNAPSHOT)
    elif len(run_ids) > 1:
        reasons.append("the snapshots name runs %s, so they are not one round"
                       % ", ".join(run_ids))
    states = {_name(one): _state(one) for one in snapshots}
    if snapshots and all(state == UNJUDGED for state in states.values()):
        reasons.append("no partition of run %s was judged (health-gate did not run), so the "
                       "round cannot be judged" % (", ".join(run_ids) or "?"))
    checks = []
    for name in CLUSTER_CHECKS:
        for entry in _grouped(snapshots, name):
            checks.append(entry)
            if entry["outcome"] == REFUSED:
                reasons.append("%s (in %s)" % (entry["message"], ", ".join(entry["partitions"])))
    counter = health_gate.counter_for(labels)
    classified = sum(_count(one.get("classified_jobs")) for one in snapshots)
    confirmed = sum(_count(one.get(counter)) for one in snapshots)
    acted = health_gate.acted_on(labels)
    cpu = CPU_WASTEFUL in acted
    if any(name != CPU_WASTEFUL for name in acted):
        pooled = _pooled(classified, confirmed, bounds, median, runs, list(states))
    else:
        classified = sum(_cpu_base(one) for one in snapshots)
        pooled = {"check": POOLED, "scope": CLUSTER, "outcome": NOTE, "message": NO_GPU_CLASS,
                  "partitions": list(states)}
    pooled_checks = [pooled]
    if cpu:
        pooled_checks.append(_cpu_pooled(snapshots, bounds, cpu_median, cpu_runs, list(states)))
    for entry in pooled_checks:
        checks.append(entry)
        if entry["outcome"] == REFUSED:
            reasons.append(entry["message"])
    ran = {entry["check"] for entry in checks if entry["outcome"] in (PASS, REFUSED, NOTE)}
    unchecked = [name for name in CLUSTER_CHECKS + (POOLED,) + ((CPU_POOLED,) if cpu else ())
                 if name not in ran]
    reasons.extend("%s is in [health] required_checks but did not run in any partition" % name
                   for name in unchecked if name in bounds.required_checks)
    record = {
        "schema": SCHEMA,
        "run_id": run_ids[0] if len(run_ids) == 1 else "",
        "decided_at": records.utcnow(),
        "healthy": not reasons,
        "reasons": reasons,
        "unchecked": unchecked,
        "partitions": states,
        "partitions_judged": sum(state != UNJUDGED for state in states.values()),
        "partitions_refused": sum(state == "unhealthy" for state in states.values()),
        "classified_jobs": classified,
        "confirmed_jobs": confirmed,
        "history_median": median,
        "history_runs": runs,
        "judged_labels": sorted(labels) if labels else [WASTEFUL],
        "checks": checks,
    }
    if cpu:
        record.update(cpu_history_median=cpu_median, cpu_history_runs=cpu_runs)
    return record


def malformed(record: dict) -> list[str]:
    """Why a round record cannot be used; empty when it can."""
    why = []
    if record.get("schema") != SCHEMA:
        why.append("schema is %s, not %d" % (json.dumps(record.get("schema")), SCHEMA))
    run_id = record.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        why.append("run_id is %s, not a run id" % json.dumps(run_id))
    if not isinstance(record.get("healthy"), bool):
        why.append("healthy is %s, not true or false" % json.dumps(record.get("healthy")))
    reasons = record.get("reasons")
    if not isinstance(reasons, list) or not all(isinstance(one, str) for one in reasons):
        why.append("reasons is not a list of text")
    decided_at = record.get("decided_at")
    if not isinstance(decided_at, str) or not decided_at:
        why.append("decided_at is %s, not a time" % json.dumps(decided_at))
    for name in ("partitions_judged", "partitions_refused", "classified_jobs", "confirmed_jobs"):
        value = record.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            why.append("%s is %s, not a count" % (name, json.dumps(value)))
    unchecked = record.get("unchecked")
    if not isinstance(unchecked, list) or not all(isinstance(one, str) for one in unchecked):
        why.append("unchecked is not a list of text")
    partitions = record.get("partitions")
    if not isinstance(partitions, dict) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in partitions.items()):
        why.append("partitions is not an object of text to text")
    labels = record.get("judged_labels")
    if not isinstance(labels, list) or not all(isinstance(one, str) for one in labels):
        why.append("judged_labels is not a list of text")
    found = record.get("checks", [])
    if not isinstance(found, list):
        why.append("checks is not a list")
        found = []
    for one in found:
        if not isinstance(one, dict) or not all(isinstance(one.get(key), str)
                                                for key in CHECK_KEYS):
            why.append("a check is not an object with the text keys check, scope, outcome and "
                       "message")
        elif one["outcome"] not in OUTCOMES:
            why.append("a check has outcome %s, not one of %s"
                       % (json.dumps(one["outcome"]), ", ".join(OUTCOMES)))
    return why


def _snapshot_at(path: str) -> tuple[dict, str]:
    found, unreadable = health_gate.read_snapshot(path)
    if unreadable:
        stem = os.path.basename(path)
        found = {"partition": stem[len("idle_"):-len(".health.json")]
                 if stem.startswith("idle_") and stem.endswith(".health.json") else stem}
        return found, unreadable
    return found, ""


def _judged(snapshots: Sequence[dict], db, labels: Sequence[str] | None, history: str) -> dict:
    run_ids = {one["run_id"] for one in snapshots
               if isinstance(one.get("run_id"), str) and one["run_id"]}
    idle_rules = {one.get("idle_rule", "all") for one in snapshots
                  if isinstance(one.get("idle_rule", "all"), str)}
    acted = health_gate.acted_on(labels)
    median, runs = (pooled_history(db, health_gate.counter_for(labels), next(iter(run_ids)),
                                  next(iter(idle_rules)))
                    if len(run_ids) == 1 and len(idle_rules) == 1
                    and any(name != CPU_WASTEFUL for name in acted) else (None, 0))
    idle_counts = {_idle_count(one) for one in snapshots}
    cpu_median, cpu_runs = (cpu_pooled_history(db, next(iter(run_ids)), next(iter(idle_counts)))
                            if len(run_ids) == 1 and len(idle_counts) == 1
                            and CPU_WASTEFUL in acted else (None, 0))
    return decide(snapshots, health_gate.bounds_for(""), median, runs, labels, history,
                  cpu_median=cpu_median, cpu_runs=cpu_runs)


def _write(out: str, record: dict) -> None:
    records.write_atomic(out, json.dumps(record, indent=2, sort_keys=True) + "\n")


def gate(paths: Sequence[str], out: str, db=None, labels: Sequence[str] | None = None,
         history: str = "") -> dict:
    """An unreadable snapshot stays unjudged; a write OSError is raised and leaves no partial file."""
    record = _judged([_snapshot_at(path)[0] for path in paths], db, labels, history)
    _write(out, record)
    return record


def stored_snapshots(db, run_id: str) -> list[dict]:
    """``healthy`` comes from the row (absent if NULL); [] only when the table or a column is missing."""
    try:
        rows = db.execute("SELECT partition, healthy, snapshot FROM sweep_health"
                          " WHERE run_id = ? ORDER BY partition", (run_id,)).fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc) or "no such column" in str(exc):
            return []
        raise
    found = []
    for partition, healthy, text in rows:
        snapshot = query._snapshot_of(text)
        snapshot.setdefault("partition", partition)
        if healthy is None:
            snapshot.pop("healthy", None)
        else:
            snapshot["healthy"] = bool(healthy)
        found.append(snapshot)
    return found


def read_beside(path: str) -> dict | None:
    """The round record beside ``path`` or its ``.last`` copy; None if neither, {} if not a JSON object."""
    folder = os.path.dirname(path)
    for name in (FILE_NAME, FILE_NAME + settings.LOADED_SUFFIX):
        candidate = os.path.join(folder, name)
        if not records.present(candidate):
            continue
        try:
            with open(candidate) as handle:
                found = json.load(handle)
        except (OSError, ValueError):
            return {}
        return found if isinstance(found, dict) else {}
    return None


def report(record: dict) -> None:
    print("round-gate: run %s; %s" % (record["run_id"] or "?",
                                      "healthy" if record["healthy"] else "unhealthy"),
          file=sys.stderr)
    for reason in record["reasons"]:
        print("  refused: %s" % reason, file=sys.stderr)
    if record["unchecked"]:
        print("  unchecked: %s" % ", ".join(record["unchecked"]), file=sys.stderr)


@dataclasses.dataclass(frozen=True)
class RoundGateArgs:
    snapshots: tuple[str, ...] = ()
    db: str = ""
    out: str = ""
    run: str = ""


def run_from(args: "RoundGateArgs") -> int:
    db, unread = health_gate.history_store(args.db or settings.layout().db)
    unreadable: list[tuple[str, str]] = []
    try:
        labels = health_gate.gate_labels()
        if args.run:
            failed = ""
            try:
                snapshots = stored_snapshots(db, args.run) if db is not None else []
            except sqlite3.Error as exc:
                snapshots = []
                failed = ("the stored snapshots of run %s could not be read (%s)"
                          % (args.run, exc))
            history = "; ".join(one for one in (failed, unread) if one)
            record = _judged(snapshots, db, labels, history)
            record["run_id"] = record["run_id"] or args.run
        else:
            snapshots = []
            for path in args.snapshots:
                found, message = _snapshot_at(path)
                snapshots.append(found)
                if message:
                    unreadable.append((path, message))
            record = _judged(snapshots, db, labels, unread)
    finally:
        if db is not None:
            db.close()
    try:
        _write(args.out, record)
    except OSError as exc:
        print("round-gate: the round record was not written (%s); nothing may act on this round"
              % (exc.strerror or exc), file=sys.stderr)
        return 1
    report(record)
    for path, message in unreadable:
        print("  unreadable: %s: %s" % (path, message), file=sys.stderr)
    return 0


def main(argv=None) -> int:
    from sgpu.sweep import cli
    return cli.invoke(argv, command="round-gate")
