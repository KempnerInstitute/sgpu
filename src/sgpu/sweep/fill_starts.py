import dataclasses
import sqlite3
import sys
from collections.abc import Callable
from datetime import datetime, timezone

from sgpu import _cliutil
from sgpu.scope import slurm
from sgpu.scope.errors import ScopeError

from . import load_actions, load_store, settings


@dataclasses.dataclass(frozen=True)
class Plan:
    observations_to_fill: int
    actions_to_fill: int
    observations: tuple[tuple[int, int], ...]
    actions: tuple[tuple[int, int], ...]
    collisions: int
    job_ids_asked: int
    unknown_ids: int
    unresolved: tuple[str, ...]

    @property
    def observations_filled(self) -> int:
        return len(self.observations)

    @property
    def actions_filled(self) -> int:
        return len(self.actions)

    @property
    def observations_unresolved(self) -> int:
        return self.observations_to_fill - self.observations_filled

    @property
    def actions_unresolved(self) -> int:
        return self.actions_to_fill - self.actions_filled


def _utc(stamp: str) -> float | None:
    try:
        return datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except (TypeError, ValueError):
        return None


def plan(db: sqlite3.Connection, run: Callable[..., str | None] | None = None) -> Plan:
    observations = db.execute(
        "SELECT rowid, jobid, observed_at FROM job_observations"
        " WHERE start_s IS NULL OR start_s = 0").fetchall()
    actions = db.execute(
        "SELECT rowid, jobid, decided_at, action, source FROM job_actions WHERE start_s = 0").fetchall()
    ids = sorted({row[1] for row in observations + actions})
    runner = run if run is not None else slurm.run_capture
    records: dict[str, list[tuple[int, int | None]]] = {jobid: [] for jobid in ids}
    known: set[str] = set()
    for offset in range(0, len(ids), 200):
        chunk = ids[offset:offset + 200]
        out = runner(["sacct", "-D", "-X", "-n", "-P", "-o", "JobID,Start,End",
                      "-j", ",".join(chunk)], 30.0, "sacct", soft=True)
        if out is None:
            raise ScopeError("sacct failed")
        for line in out.splitlines():
            fields = line.strip().split("|")
            if len(fields) < 3:
                continue
            jobid, start, end = (field.strip() for field in fields[:3])
            if jobid not in chunk:
                continue
            known.add(jobid)
            began, ended = slurm.epoch(start), slurm.epoch(end)
            if began is not None and began > 0 and (ended is not None or end in ("", "Unknown")):
                records[jobid].append((began, ended))
    filled_observations = []
    filled_actions = []
    unresolved = set()
    collisions = 0
    for rowid, jobid, stamp in observations:
        at = _utc(stamp)
        if at is None:
            unresolved.add(jobid)
            continue
        matches = [start for start, end in records[jobid]
                   if start <= at and (end is None or at <= end)]
        if len(matches) == 1:
            filled_observations.append((rowid, matches[0]))
        else:
            unresolved.add(jobid)
    for rowid, jobid, stamp, action, source in actions:
        at = _utc(stamp)
        if at is None:
            unresolved.add(jobid)
            continue
        matches = [start for start, end in records[jobid] if start <= at]
        if not matches:
            unresolved.add(jobid)
            continue
        start = max(matches)
        filled_actions.append((rowid, start))
        collisions += bool(db.execute(
            "SELECT 1 FROM job_actions WHERE jobid = ? AND start_s = ? AND action = ? AND source = ?",
            (jobid, start, action, source)).fetchone())
    return Plan(len(observations), len(actions), tuple(filled_observations), tuple(filled_actions),
                collisions, len(ids), len(set(ids) - known), tuple(sorted(unresolved)))


def apply(db: sqlite3.Connection, plan: Plan) -> None:
    db.execute("BEGIN IMMEDIATE")
    try:
        for rowid, start in plan.observations:
            changed = db.execute("UPDATE job_observations SET start_s = ?"
                                 " WHERE rowid = ? AND (start_s IS NULL OR start_s = 0)",
                                 (start, rowid))
            if changed.rowcount != 1:
                raise ValueError("fill-starts: observation changed since planning")
        columns = [row[1] for row in db.execute("PRAGMA table_info(job_actions)")]
        upsert = load_store._upsert("job_actions", columns, load_store.ACTION_KEY) + load_actions._REPLACES
        for rowid, start in plan.actions:
            row = db.execute("SELECT %s FROM job_actions WHERE rowid = ? AND start_s = 0"
                             % ", ".join(columns), (rowid,)).fetchone()
            if row is None:
                raise ValueError("fill-starts: action changed since planning")
            values = dict(zip(columns, row))
            values["start_s"] = start
            exists = db.execute(
                "SELECT 1 FROM job_actions WHERE jobid = ? AND start_s = ? AND action = ? AND source = ?",
                tuple(values[key] for key in load_store.ACTION_KEY)).fetchone()
            if exists:
                db.execute(upsert, tuple(values[column] for column in columns))
                db.execute("DELETE FROM job_actions WHERE rowid = ?", (rowid,))
            else:
                db.execute("UPDATE job_actions SET start_s = ? WHERE rowid = ?", (start, rowid))
        db.commit()
    except BaseException:
        db.rollback()
        raise


def _has_starts(db: sqlite3.Connection) -> bool:
    return all("start_s" in {row[1] for row in db.execute("PRAGMA table_info(%s)" % table)}
               for table in ("job_observations", "job_actions"))


def run_from(path: str = "", write: bool = False) -> int:
    store = path or settings.layout().db
    nolock = settings.needs_nolock(store)
    try:
        db = sqlite3.connect(_cliutil.sqlite_uri(store, read_only=True, nolock=nolock), uri=True)
        try:
            if not _has_starts(db):
                print("fill-starts: the store has no start_s columns yet; the next sweep round"
                      " adds them", file=sys.stderr)
                return 1
            planned = plan(db)
        finally:
            db.close()
        if write:
            with settings.round_lock(settings.layout().base, store=store):
                db = load_store.connect(store, nolock)
                try:
                    apply(db, planned)
                finally:
                    db.close()
    except ScopeError:
        print("fill-starts: sacct failed; nothing written", file=sys.stderr)
        return 1
    except (sqlite3.Error, OSError, ValueError):
        print("fill-starts: store could not be read or updated", file=sys.stderr)
        return 1
    print("fill-starts: %s" % ("write" if write else "dry run"))
    print("observations: %d to fill, %d filled, %d unresolved" % (
        planned.observations_to_fill, planned.observations_filled, planned.observations_unresolved))
    print("actions: %d to fill, %d filled, %d unresolved, %d key collisions" % (
        planned.actions_to_fill, planned.actions_filled, planned.actions_unresolved, planned.collisions))
    print("job ids: %d asked, %d not known to sacct" % (planned.job_ids_asked, planned.unknown_ids))
    if planned.unresolved:
        print("unresolved")
        for jobid in planned.unresolved[:20]:
            print("  %s" % jobid)
    return 0


def main(argv=None) -> int:
    from sgpu.sweep import cli
    return cli.invoke(argv, command="fill-starts")
