"""The kill stage: decide which confirmed jobs to cancel, revalidate each against Slurm and
fresh telemetry, and cancel only when every check passes and execution is armed."""

import collections
import contextlib
import dataclasses
import json
import os
import sqlite3
import sys
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from sgpu import _cliutil
from sgpu.scope import config as jconfig
from sgpu.scope.config import parse_duration
from sgpu.scope.errors import ScopeError
from sgpu.scope.slurm import expand_nodelist

from . import allocation, decision, disruption, health_gate, query, round_gate, settings, status_page
from .decision import Decision
from .load_store import LOADED_SUFFIX
from .records import Journal, epoch_of, listed, present, read_jsonl, stamp, utcnow
from .scheduler import CANCELLED, JobNow, Scheduler
from .vocabulary import (
    ATTEMPTED,
    CONFIRMED,
    CPU_WASTEFUL,
    DONE,
    FAILED,
    KIND_CPU,
    KIND_GPU,
    LABEL_KIND,
    LABELS,
    NO_SECOND_SOURCE,
    PLANNED,
    QUALIFIER,
    SELECTED,
    SKIPPED,
    WASTEFUL,
)

DEFAULT_MAX_KILLS = 20

CANCELS_JOBS = False

CPU_SECOND_SOURCE = False

REFUSED = ("sgpu %s does not cancel jobs: %s is refused; run the kill stage as a dry run to "
           "record its decisions.")

if TYPE_CHECKING:
    from .sweep import Evidence

Recheck = Callable[[dict, list[str]], "str | Evidence"]


class TooMany(Exception):
    pass


class Disabled(Exception):
    """A request to cancel jobs in a release that does not cancel them."""


def refusal(flag: str) -> str | None:
    """Why ``flag``, which would cancel jobs, is refused, or None when this release cancels.

    :data:`CANCELS_JOBS` is the only switch. It is off in this release, and no setting,
    environment variable or flag turns it on: canceling is built and tested against a faked
    Slurm, and waits for a live test in a later release.
    """
    if CANCELS_JOBS:
        return None
    from sgpu import __version__
    return REFUSED % (__version__, flag)


def refuses(execute: bool, flag: str = "execute", who: str = "kill-jobs") -> bool:
    """Whether ``execute`` is refused in this release; when it is, says so on stderr.

    Every helper that could cancel asks this first, before it reads an artifact, a store or
    Slurm, so a refused request ends the same way however its inputs look.
    """
    said = refusal(flag) if execute else None
    if said:
        print("%s: %s" % (who, said), file=sys.stderr)
    return said is not None


@dataclasses.dataclass
class KillSettings:
    never_kill: list[str] = dataclasses.field(default_factory=list)
    max_kills: int = DEFAULT_MAX_KILLS
    labels: list[str] = dataclasses.field(default_factory=list)
    run: str = ""
    gres_in_minor_order: list[str] = dataclasses.field(default_factory=list)
    only: settings.Selector = dataclasses.field(default_factory=settings.Selector)
    never: settings.Selector = dataclasses.field(default_factory=settings.Selector)
    cpu_grace: str = "24h"

    def __post_init__(self) -> None:
        settings.text("run", self.run)
        settings.duration("cpu_grace", self.cpu_grace, above=True)
        settings.bounded("max_kills", self.max_kills, "a whole number of jobs, 0 or more", 0,
                         whole=True)
        settings.hostnames("gres_in_minor_order", self.gres_in_minor_order)

    @property
    def minor_ordered(self) -> frozenset[str]:
        """The nodes whose GRES list an administrator has verified to be in minor order."""
        return settings.hostnames("gres_in_minor_order", self.gres_in_minor_order)


def kill_settings(partition: str = "") -> KillSettings:
    return settings.section(settings.config(), "kill", KillSettings, partition)


def every_kill_settings() -> dict[str, KillSettings]:
    """[kill] and each [kill.PARTITION] table, checked as :func:`kill_settings` checks one,
    by partition ("" for [kill] itself)."""
    return settings.every_section(settings.config(), "kill", KillSettings)


def per_partition_cap(partition: str) -> int:
    return int(settings.pick(None, "SGPU_SWEEP_MAX_KILLS",
                             kill_settings(partition).max_kills, DEFAULT_MAX_KILLS,
                             coerce=settings.as_int))


LABELS_ENV = "SGPU_SWEEP_KILL_LABELS"


def kill_labels(partition: str = "", flag: list[str] | None = None) -> list[str]:
    """Verdicts to act on. Unset means [wasteful]. This key widens, so unknown words are refused."""
    chosen = settings.pick(list(flag or []), LABELS_ENV,
                           kill_settings(partition).labels, [WASTEFUL],
                           coerce=settings.as_list)
    unknown = [name for name in chosen if name not in LABELS]
    if unknown:
        raise settings.ConfigError(
            "[kill] labels: %s is not a verdict the kill stage knows. Choose from %s."
            % (", ".join(_cliutil.shown(n) for n in unknown), ", ".join(LABELS)))
    if CPU_WASTEFUL in chosen and not _cpu_jobs():
        raise settings.ConfigError("[kill] labels: 'cpu-wasteful' needs [sweep] cpu_jobs = true")
    return list(dict.fromkeys(chosen))


def _cpu_jobs() -> bool:
    from .sweep import settings_of
    return settings_of(settings.config()).cpu_jobs is True


def kind_of(record: dict) -> str:
    """The kind of the job of ``record``: a record with no kind is of a GPU job."""
    return KIND_CPU if record.get("job_kind") == KIND_CPU else KIND_GPU


def selects(record: dict, name: str) -> bool:
    return bool(record.get(QUALIFIER[name])) and kind_of(record) == LABEL_KIND[name]


def never_kill(configured: list[str] | None = None) -> list[str]:
    """The names never to cancel: the file's list, and SGPU_SWEEP_NEVER_KILL added to it."""
    if configured is None:
        configured = kill_settings().never_kill
    added = settings.as_list(os.environ.get("SGPU_SWEEP_NEVER_KILL", ""))
    return list(dict.fromkeys(list(configured or []) + added))


GATE_SKIPPED = "health gate skipped by --skip-health-gate"

CHECKED_AGAIN = "the health snapshot reads healthy but fails the gate's checks now: %s"


UNREAD_SNAPSHOT = ("the health snapshot %s could not be looked up or read (%s), so nothing may "
                   "be canceled on it")


def health_for(artifact: str) -> tuple[dict | None, str]:
    """The health snapshot beside the observations at ``artifact``, or its loaded copy when it
    does not exist, and why it cannot be used.

    (None, "") when neither exists. When one cannot be looked up or read, or holds JSON that is
    not an object, (None, a reason that names the file and the error): a snapshot that cannot
    be looked up is not taken for none, so no copy stands in for it.
    """
    stem = artifact
    for suffix in (".jsonl.last", ".jsonl"):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    for path in (stem + ".health.json", stem + ".health.json" + LOADED_SUFFIX):
        try:
            if not present(path):
                continue
            with open(path) as handle:
                found = json.load(handle)
        except (OSError, ValueError) as exc:
            return None, _cliutil.redact_path(
                UNREAD_SNAPSHOT % (path, "%s: %s" % (type(exc).__name__, exc)))
        if not isinstance(found, dict):
            return None, UNREAD_SNAPSHOT % (_cliutil.redact_path(path),
                                            "it holds JSON that is not an object")
        return found, ""
    return None, ""


MIXED = ("the observations are of %s; one health snapshot is of one run of one partition, so "
         "none can stand for them all")

UNNAMED = ("the observations do not say which run and partition they are of (expected run_id "
           "and partition), so no health snapshot can be matched to them")


def batch_block(records: list[dict]) -> str | None:
    """Why ``records`` cannot be canceled on together, or None.

    One sweep writes the observations of one run of one partition, and the health snapshot of
    that run and partition is the only one that can stand for them. Observations of several
    runs or partitions, or that name no run or no partition, are refused.
    """
    named: list[tuple] = []
    for record in records:
        one = (record.get("run_id"), record.get("partition"))
        if one not in named:
            named.append(one)
    if len(named) > 1:
        shown = ["run %s in partition %s" % one for one in named[:3]]
        if len(named) > 3:
            shown.append("%d more" % (len(named) - 3))
        return MIXED % ("%s and %s" % (", ".join(shown[:-1]), shown[-1]))
    if named and not all(isinstance(part, str) and part for part in named[0]):
        return UNNAMED
    return None


def other_round(health: dict, run_id: str, partition: str) -> str | None:
    """Why ``health`` is not the snapshot of run ``run_id`` of ``partition``, or None.

    An empty ``run_id`` or ``partition`` is not compared. Nor is a snapshot whose run or
    partition is neither a string nor absent: :func:`health_gate.malformed` refuses it with
    the field named, as the gate does.
    """
    if any(health.get(key) is not None and not isinstance(health.get(key), str)
           for key in ("run_id", "partition")):
        return None
    if run_id and health.get("run_id") != run_id:
        return ("the health snapshot is of run %s, but these jobs were observed in run %s"
                % (health.get("run_id") or "(none)", run_id))
    if partition and health.get("partition") != partition:
        return ("the health snapshot is of partition %s, but these jobs were observed in "
                "partition %s" % (health.get("partition") or "(none)", partition))
    return None


UNCOUNTED = ("the observations hold %d job(s) confirmed %s, but the health snapshot's %s is %s, "
             "so the confirmed share the gate bounded understates the jobs that would be "
             "canceled")


def uncounted(records: list[dict], health: dict | None, labels: list[str]) -> str | None:
    """Why the snapshot's count of confirmed jobs cannot stand for ``records``, or None.

    The gate bounds the share of classified jobs confirmed under the labels a round acts on,
    as the snapshot counts them (see :func:`health_gate.counter_for`). A sweep counts them in
    the observations it writes, so the two agree. Observations that hold more such jobs, each
    job once, than the snapshot counts would be canceled beyond the share the gate bounded.
    """
    wanted = health_gate.acted_on(labels)
    sides = ([name for name in wanted if name != CPU_WASTEFUL],
             [name for name in wanted if name == CPU_WASTEFUL])
    for names in sides:
        if not names:
            continue
        confirmed = {str(record.get("jobid")) for record in records
                     if any(selects(record, name) for name in names)}
        column = health_gate.counter_for(names)
        counted = (health or {}).get(column)
        if not (isinstance(counted, int) and not isinstance(counted, bool)
                and len(confirmed) <= counted):
            return UNCOUNTED % (len(confirmed), " or ".join(names), column,
                                json.dumps(counted, default=repr))
    return None


def health_block(health: dict | None, stale_ok: bool = False,
                 labels: list[str] | None = None, skip: bool = False,
                 run_id: str = "", partition: str = "") -> str | None:
    """Why nothing may be canceled on ``health``, or None.

    ``run_id`` and ``partition`` are those of the observations: a snapshot of another run or
    another partition is refused (see :func:`other_round`), since its bounds, its evidence and
    the window it judged are not theirs. A refusal that names no run, as health-gate writes
    over a snapshot file it cannot read, is reported with the gate's reasons rather than as a
    snapshot of another run. A snapshot that reads healthy is checked again with
    :func:`health_gate.malformed` before any field of it is read, so one edited after it was
    judged is refused with the gate's reasons. Then it is judged again with
    :func:`health_gate.judged_again`, under the bounds the gate takes for its partition, so
    one that lacks evidence the gate's checks read, or whose evidence the gate would refuse,
    is refused however it reads. ``skip`` lifts the gate's verdict and that judgment, but not
    the type check, since the rest of the kill stage reads the snapshot too, and not the match
    of a snapshot that names a run or a partition.
    """
    if skip:
        wrong = health_gate.malformed(health) if health else []
        if wrong:
            return ("the health snapshot fails the gate's checks, which --skip-health-gate does "
                    "not lift: %s" % "; ".join(wrong))
        if health and (health.get("run_id") or health.get("partition")):
            return other_round(health, run_id, partition)
        return None
    if health is None:
        return ("no health snapshot for this sweep: canceling requires one, so that a "
                "round nobody could measure cannot be acted on")
    if "healthy" not in health:
        return "health snapshot was never judged (health-gate did not run)"
    if not isinstance(health["healthy"], bool):
        return ("health snapshot is malformed: its healthy flag is %s, not true or false, so it "
                "cannot say that the round was healthy"
                % json.dumps(health["healthy"], default=repr))
    refusal = not health["healthy"] and not health.get("run_id")
    other = None if refusal else other_round(health, run_id, partition)
    if other:
        return other
    if not health["healthy"]:
        reasons = health.get("reasons") or ["unhealthy"]
        return "health gate refused: %s" % "; ".join(
            str(one) for one in (reasons if isinstance(reasons, list) else [reasons]))
    wrong = health_gate.malformed(health)
    if wrong:
        return CHECKED_AGAIN % "; ".join(wrong)
    wanted = sorted(labels or [WASTEFUL])
    judged = sorted(health.get("judged_labels") or [WASTEFUL])
    if not set(wanted) <= set(judged):
        return ("health gate judged %s but this round would cancel %s; re-run health-gate "
                "with the same [kill] labels so the confirmed share it bounds is the share "
                "being acted on" % (", ".join(judged), ", ".join(wanted)))
    bounds = health_gate.bounds_for(health.get("partition", ""))
    old = None if stale_ok else health_gate.stale(health, bounds)
    if old:
        return old
    wrong = health_gate.judged_again(health, bounds)
    return CHECKED_AGAIN % "; ".join(wrong) if wrong else None


NO_ROUND = ("no round decision for this sweep: canceling requires one, so that a round nobody "
            "judged cannot be acted on")


def round_block(verdict: dict | None, run_id: str = "", skip: bool = False) -> str | None:
    """Why nothing may be canceled on the round record ``verdict`` of run ``run_id``, or None."""
    if skip:
        return None
    if verdict is None:
        return NO_ROUND
    wrong = round_gate.malformed(verdict)
    if wrong:
        return "the round decision is malformed: %s" % "; ".join(wrong)
    if run_id and verdict["run_id"] != run_id:
        return "the round decision is of run %s, not of run %s" % (verdict["run_id"], run_id)
    if not verdict["healthy"]:
        return "round gate refused: %s" % "; ".join(verdict["reasons"] or ["unhealthy"])
    return None


def kill_gate(partition: str = "") -> settings.Gate:
    """The allowlist and never-lists; a partition's never_kill adds to the [kill] list.

    Every [kill.PARTITION] table is checked first, whichever partition is asked for, so a
    table the stage cannot use, such as a misspelled [kill.never], refuses the selection.
    """
    every_kill_settings()
    configured = kill_settings(partition)
    names = list(configured.never_kill)
    if partition:
        names = list(kill_settings().never_kill) + names
    return settings.Gate(stage="kill", only=configured.only,
                         never=configured.never.plus(never_kill(names)),
                         only_required=True)


def avoid_nodes(health: dict | None) -> dict[str, list[str]]:
    """Nodes the sweep saw in trouble (Slurm reasons, restarts) or silent (no metrics); none
    from a snapshot :func:`health_gate.malformed` refuses, on which nothing is canceled."""
    health = health if health and not health_gate.malformed(health) else {}
    out = {n: list(r) for n, r in (health.get("problem_nodes") or {}).items()}
    for node in health.get("silent_nodes") or []:
        out.setdefault(node, []).append("no GPU metrics")
    return out


RESTARTS_UNKNOWN = ("the health snapshot does not say when the window it judged began (it needs "
                    "swept_at and window), so a node that booted or restarted slurmd since then "
                    "could not be ruled out")


def restart_cutoff(health: dict | None) -> int | None:
    """When the window the sweep judged began: the snapshot's ``swept_at`` less its ``window``.

    A node that booted or started slurmd at or after it rules out canceling its jobs at every
    node check of the kill stage, as it counted in the snapshot, so a restart reported after
    the snapshot counts too. None when the snapshot does not say.
    """
    health = health or {}
    end = epoch_of(health.get("swept_at"))
    try:
        window = parse_duration(health.get("window") or "")
    except ScopeError:
        return None
    return None if end is None else end - window


STALE_NOW = ("the health snapshot went stale before the job could be canceled: the sweep behind "
             "it ran at %s and it is %s now, so its age is %s; re-sweep before canceling on it")


@dataclasses.dataclass(frozen=True)
class SnapshotAge:
    """The age bound :func:`health_gate.stale` puts on a health snapshot, kept for the last
    check before each scancel: ``limit`` seconds after ``swept``; ``past`` says which bound."""

    swept: int
    limit: int
    past: str

    @classmethod
    def of(cls, health: dict) -> "SnapshotAge":
        """The bound of ``health``, a snapshot :func:`health_gate.stale` passed. One that does
        not say when it ran counts as swept at the epoch, which no bound allows."""
        limit, past = health_gate.evidence_limit(
            health, health_gate.bounds_for(health.get("partition", "")))
        return cls(epoch_of(health.get("swept_at", "")) or 0, parse_duration(limit), past % limit)

    def expired(self, now: float) -> str | None:
        """Why the snapshot no longer authorizes a cancellation at ``now``, or None while it does."""
        if now - self.swept <= self.limit:
            return None
        return STALE_NOW % (utcnow(self.swept), utcnow(now), self.past)


def node_reasons(partition: str, live: dict[str, JobNow],
                 avoid: dict[str, list[str]] | None = None,
                 since: int | None = None) -> dict[str, str] | None:
    """jobid -> why a node it runs on rules out canceling it. None when node state is unknown.

    Every node of a job must be one that sinfo lists for the partition and scontrol describes:
    a node Slurm says nothing about rules the job out, because its state is not known. A node
    that booted or started slurmd at or after ``since`` rules its jobs out too.
    """
    found = disruption.node_states(partition, 60, since)
    if not found.listed or not found.answered:
        return None
    problems = {node: list(why) for node, why in found.problems.items()}
    for node, why in (avoid or {}).items():
        problems.setdefault(node, []).extend(why)
    out: dict[str, str] = {}
    for jobid, job in live.items():
        hosts = expand_nodelist(job.nodelist, 60)
        if not hosts:
            out[jobid] = ("the job's nodes (%r) could not be listed, so their state could not "
                          "be checked" % job.nodelist)
            continue
        unlisted = sorted(set(hosts) - found.listed)
        if unlisted:
            out[jobid] = ("sinfo does not list %s in partition %s, so the state of the job's "
                          "nodes could not be checked" % (", ".join(unlisted), partition))
            continue
        hit = sorted(n for n in hosts if n in problems)
        if hit:
            out[jobid] = ("runs on a node with a problem: %s; the job may be stalled by the "
                          "node, not idle"
                          % ", ".join("%s (%s)" % (n, "; ".join(problems[n][:2])) for n in hit))
    return out


PARTLY_IDLE = "%d of %d GPUs are idle; a job that uses part of its GPUs is not canceled"


def revalidate(record: dict, job: JobNow | None, gate: settings.Gate) -> str | None:
    """Why the job as Slurm reports it now is not the job that was observed idle, if it is not."""
    cpu = kind_of(record) == KIND_CPU
    idle = record.get("gpus_idle")
    alloc = decision.whole(record.get("gpus_alloc") or record.get("alloc_gpus"))
    if not cpu and idle is not None and decision.whole(idle) < alloc:
        return PARTLY_IDLE % (decision.whole(idle), alloc)
    if job is None:
        return "Slurm no longer lists the job, so there is nothing to cancel"
    if not job.running:
        return "the job is %s now, not RUNNING" % ("+".join(job.states) or "in no known state")
    if job.heterogeneous:
        return ("the job is a component of heterogeneous job %d, and canceling one component "
                "is not supported" % job.het_job_id)
    if job.array_problem:
        return job.array_problem
    observed_user = str(record.get("user") or "")
    if not observed_user or observed_user != job.user:
        return "the job belongs to %r now and to %r when observed" % (job.user, observed_user)
    observed_partition = str(record.get("partition") or "")
    if observed_partition != job.partition:
        return ("the job runs in partition %r now and ran in %r when observed"
                % (job.partition, observed_partition))
    observed_account = str(record.get("account") or "")
    if observed_account and observed_account != job.account:
        return ("the job is charged to %r now and was charged to %r when observed"
                % (job.account, observed_account))
    start = record.get("start_s")
    if start is None:
        return ("the observation does not record when the job started, so a requeue since "
                "cannot be ruled out; sweep again before canceling")
    if job.start != decision.whole(start):
        return ("the job started at %s and the observation was of a start at %s, so it was "
                "requeued or restarted since" % (job.start, start))
    if cpu:
        return _cpu_revalidate(record, job, gate)
    gpus = decision.whole(record.get("gpus_alloc") or record.get("alloc_gpus"))
    if gpus <= 0 or job.gpus != gpus:
        return "the job holds %d GPU(s) now and held %d when observed" % (job.gpus, gpus)
    nodes = decision.whole(record.get("nodes"))
    if nodes <= 0 or job.nodes != nodes:
        return "the job spans %d node(s) now and spanned %d when observed" % (job.nodes, nodes)
    return gate.blocks(partition=job.partition, account=job.account, user=job.user)


def _cpu_revalidate(record: dict, job: JobNow, gate: settings.Gate) -> str | None:
    if job.gpus > 0:
        return "the job holds %d GPU(s) now and was observed as a CPU job" % job.gpus
    cpus = decision.whole(record.get("cpus_alloc"))
    if cpus <= 0 or job.cpus != cpus:
        return "the job holds %d CPU(s) now and held %d when observed" % (job.cpus, cpus)
    nodes = decision.whole(record.get("nodes"))
    if nodes <= 0 or job.nodes != nodes:
        return "the job spans %d node(s) now and spanned %d when observed" % (job.nodes, nodes)
    hosts = [jconfig.short_host(host) for host in expand_nodelist(job.nodelist, 60)]
    if not hosts:
        return ("the job's nodes (%r) could not be listed, so it is not known whether the job "
                "runs on a GPU node" % job.nodelist)
    kind = allocation.job_kind(0, hosts, allocation.node_kinds(hosts, 60))
    if kind.problem:
        return "%s, so it is not known whether the job runs on a GPU node" % kind.problem
    if kind.gpu_nodes:
        return ("the job runs on GPU node %s; a CPU job on a GPU node is not canceled"
                % kind.gpu_nodes[0])
    return gate.blocks(partition=job.partition, account=job.account, user=job.user)


NO_EVIDENCE = ("the live re-measurement did not say until when its telemetry is fresh, so it "
               "does not authorize a cancellation")

NO_RECHECK = ("no live re-measurement was available, and stored evidence alone does not "
              "authorize a cancellation")

HETEROGENEOUS = ("the job is a component of a heterogeneous job, and canceling one component "
                 "is not supported")

SLURM_UNKNOWN = ("the job's current state in Slurm is not known (squeue --json failed or gave "
                 "an answer that could not be read), so it was not canceled")

INTENT = ("scancel %s may have been sent; the round stopped before its outcome was recorded, "
          "so check the job with sacct")

UNCHECKED = ("the checks before canceling could not finish (%s: %s), so it was not "
             "canceled")

UNRESOLVED = ("%s has no confirmed outcome%s, so it is not sent again; check the job with "
              "sacct and cancel it by hand if it must stop")

REPEATED = ("the same job run, %s, was decided earlier in this round: %s with outcome %s (%s); "
            "it is not sent another scancel")

Attempts = dict[tuple[str, int], tuple[str, str]]


_HISTORY = ("jobid", "start_s", "action", "status", "decided_at", "target", "outcome")

OLDER_STORE = ("the store's job_actions table has no %s column, so its earlier scancels cannot be "
               "read; a store written by an earlier sgpu gains start_s and outcome when load-jobs "
               "or load-actions next writes to it")


def _stored_rows(path: str) -> list[dict[str, object]]:
    """The store's kill rows that bear on an earlier scancel: those with outcome ``attempted``,
    with status ``done`` or with an ``attempt`` id.

    A store with no job_actions table has recorded no decision, so it has none. Raises
    ValueError when the table lacks a column these rows are read from, as the table of a store
    written by an earlier sgpu can: one of its rows may be a scancel whose outcome is unknown.
    """
    db = sqlite3.connect(_cliutil.sqlite_uri(path, read_only=True,
                                             nolock=settings.needs_nolock(path)), uri=True)
    try:
        columns = {row[1] for row in db.execute("PRAGMA table_info(job_actions)")}
        if not columns:
            return []
        missing = [name for name in _HISTORY if name not in columns]
        if missing:
            raise ValueError(OLDER_STORE % " or ".join(missing))
        attempt = "attempt" if "attempt" in columns else "''"
        rows = db.execute("SELECT jobid, start_s, target, decided_at, %s, status, outcome"
                          " FROM job_actions WHERE action = ?"
                          " AND (outcome = ? OR status = ? OR %s <> '')" % (attempt, attempt),
                          (decision.KILL, ATTEMPTED, DONE))
        names = ("jobid", "start_s", "target", "decided_at", "attempt", "status", "outcome")
        return [dict(zip(names, row)) for row in rows]
    finally:
        db.close()


NO_WARNING = "no warning sent"

WARNED_RECENTLY = "warned less than %s ago"

UNWARNED = "the notice history was not read, so a warning to the owner is not known"

UNREAD_NOTICES = "the notice history could not be read (%s: %s), so a warning to the owner is not known"


def warned_block(first: str | None, grace: str, now: float) -> str | None:
    """Why the owner of a CPU job was not warned long enough ago, or None."""
    sent = epoch_of(first) if first else None
    if sent is None:
        return NO_WARNING
    if now - sent < parse_duration(grace):
        return WARNED_RECENTLY % grace
    return None


def _run_of(record: dict) -> tuple[str, int]:
    return str(record.get("jobid")), decision.whole(record.get("start_s"))


def notice_check(store: str, grace: str, records: list[dict]) -> Callable[[dict], str | None]:
    """The refusal of each CPU record of ``records`` from the notice history in ``store``."""
    if not os.path.exists(store):
        return lambda record: NO_WARNING
    now = time.time()
    try:
        with contextlib.closing(sqlite3.connect(
                _cliutil.sqlite_uri(store, read_only=True, nolock=settings.needs_nolock(store)),
                uri=True)) as db:
            found = {_run_of(record): warned_block(query.first_warning(db, *_run_of(record)),
                                                   grace, now)
                     for record in records}
    except (OSError, sqlite3.Error) as exc:
        failed = UNREAD_NOTICES % (type(exc).__name__, exc)
        return lambda record: failed
    return lambda record: found.get(_run_of(record), NO_WARNING)


def unresolved(store: str, out_dir: str) -> Attempts:
    """Each job run an earlier scancel may have canceled: (target, decided_at) by (name, start_s).

    A run is its exact scancel target and its start time. Its names are that target and every
    job id its attempted rows were observed under, so the raw id of an array element and its
    ``<array id>_<index>`` target both find it. The rows are the store's kill rows with outcome
    ``attempted`` or status ``done`` and those of the decision files in ``out_dir`` that are
    not loaded yet, and the order they are read in does not matter, as it does not for the
    store: a ``done`` row of the run settles every attempt of it, and the answer that carries
    an attempt's own ``attempt`` id settles that attempt; any other row, even one decided in
    the same second, leaves it unknown. A run with an attempt still unknown is named with the
    earliest such attempt. A row that repeats an earlier decision of its round (see
    :class:`Decision`) is read as the store reads it: not at all. Only a store or a directory
    that does not exist holds no rows. Raises OSError, ValueError or sqlite3.Error when the
    store or a decision file cannot be looked up or read, or ``out_dir`` cannot be listed.
    """
    rows = _stored_rows(store) if store and present(store) else []
    for path in listed(out_dir, "kills_*.jsonl"):
        rows.extend(one for one in read_jsonl(path)
                    if one.get("action", decision.KILL) == decision.KILL
                    and not one.get("repeats"))
    asked: dict[tuple[str, int], list[tuple[str, str]]] = {}
    answered: set[tuple[tuple[str, int], str]] = set()
    done: set[tuple[str, int]] = set()
    names: dict[tuple[str, int], tuple[str, int]] = {}
    for one in rows:
        jobid, start = str(one.get("jobid", "")), decision.start_of(one.get("start_s"))
        run = (str(one.get("target") or jobid), start)
        attempt = str(one.get("attempt") or "")
        if one.get("outcome") == ATTEMPTED:
            asked.setdefault(run, []).append((str(one.get("decided_at", "")), attempt))
            names[(jobid, start)] = run
        elif one.get("status") == DONE:
            done.add(run)
        elif attempt:
            answered.add((run, attempt))
    pending: Attempts = {}
    for run, attempts in asked.items():
        unknown = [at for at, attempt in attempts if (run, attempt) not in answered]
        if unknown and run not in done:
            pending[run] = (run[0], min(unknown))
    pending.update((name, pending[run]) for name, run in names.items() if run in pending)
    return pending


NODES_UNKNOWN = ("the state of the job's nodes could not be read (sinfo failed, or scontrol "
                 "show node described none of them), so it was not canceled")

NODES_UNKNOWN_NOW = ("the state of the job's nodes could not be read again just before "
                     "canceling (sinfo failed, or scontrol show node described none of them), "
                     "so it was not canceled")

STATUS_NOW = "%s (checked again just before canceling)"


def status_block(partition: str) -> str | None:
    """Why the status page refuses canceling jobs of ``partition`` now, or None.

    The answer it judges is never older than :data:`status_page.CACHE_SECONDS`; an older one is
    read again. A page that cannot be read refuses only when [health.status] is required.
    """
    return status_page.live_block(partition, health_gate.bounds_for(partition).status)


def other_run(job: JobNow, start: int, target: str) -> str:
    """Why ``job``, as Slurm shows it now, is not the run an earlier scancel of ``target`` was
    sent to, the one started at ``start`` (0 when not known), or "" when it is.

    A run is its job id, its start time and its exact scancel target, such as ``90_3`` for an
    element of a job array. A heterogeneous component is never sent a scancel, so a job that
    is one now is another run. A run whose start time is not known cannot be told apart from
    a later one.
    """
    if job.target != target or job.heterogeneous:
        named = job.target or "job %s, which has no single scancel target" % job.jobid
        if job.heterogeneous:
            named += " in heterogeneous job %d" % job.het_job_id
        return "Slurm now gives job id %s to %s, not to %s" % (job.jobid, named, target)
    if not start:
        return "the earlier scancel does not record which run of the job it was sent to"
    if job.start != start:
        return "that run has ended; Slurm shows another run of the job now"
    return ""


def _placed(job: JobNow) -> tuple[frozenset[str], frozenset[tuple[str, str]]]:
    hosts = expand_nodelist(job.nodelist, 60)
    return frozenset(hosts), frozenset(zip(hosts, job.gres_detail))


def moved(before: JobNow | None, after: JobNow) -> str | None:
    """Why the allocation Slurm reports now is not the one whose nodes were checked, if it is not.

    The nodes are compared as sets, so the same nodes written another way are the same, and the
    GPU detail squeue gives for each node must not have changed either.
    """
    if before is None:
        return "Slurm did not list the job when its nodes were checked"
    if _placed(before) == _placed(after):
        return None
    return ("Slurm placed the job on %s (%s) when its nodes were checked and on %s (%s) just "
            "before canceling, so the allocation that was checked is not the one that would be "
            "canceled" % (before.nodelist, "; ".join(before.gres_detail) or "no GPU detail",
                          after.nodelist, "; ".join(after.gres_detail) or "no GPU detail"))


def _checked(record: dict, jobid: str, listed: JobNow | None, nodes: dict[str, str],
             gate: settings.Gate, wanted: list[str],
             recheck: Recheck | None) -> "str | Evidence":
    """Why the job must not be canceled, or the evidence its live re-measurement passed on.

    These checks come before the intent to cancel is recorded: the job as Slurm listed it at
    the start of the round, the state of its nodes then, and the re-measurement.
    """
    if "+" in jobid:
        return HETEROGENEOUS
    reason = revalidate(record, listed, gate) or nodes.get(jobid)
    if reason:
        return reason
    measured = recheck(record, wanted) if recheck is not None else NO_RECHECK
    if isinstance(measured, str) or measured is None:
        return measured or NO_EVIDENCE
    return measured


def _final(record: dict, jobid: str, listed: JobNow, measured: "Evidence",
           gate: settings.Gate, scheduler: Scheduler, partition: str = "",
           avoid: dict[str, list[str]] | None = None,
           since: int | None = None,
           snapshot_age: SnapshotAge | None = None,
           status: Callable[[], str | None] | None = None) -> tuple[str | None, JobNow | None]:
    """Why the job must not be canceled after all, or the job as Slurm reports it just before
    scancel.

    These checks come after the intent to cancel is on disk, since writing it can take any
    time. The node check comes first, since it asks Slurm several times: the state of the nodes
    of the job as ``listed`` is read again, because a node can fail while earlier jobs are
    measured, and their node list is expanded. Then ``status``, when given, judges the status
    page again (see :func:`status_block`), because a component can fail meanwhile too. Only
    then is Slurm asked about the job again, because a requeue can happen while the job is
    measured, the intent is written or its nodes are read: the job must still pass
    :func:`revalidate`, be the run the intent names (job id, start time and exact scancel
    target), and hold the nodes and GPUs that were checked. Last,
    at one reading of the clock, the health snapshot must still be within ``snapshot_age``,
    when given, and the telemetry the re-measurement passed on must still be fresh.
    """
    fresh = node_reasons(partition or listed.partition, {jobid: listed}, avoid, since)
    if fresh is None:
        return NODES_UNKNOWN_NOW, None
    if fresh.get(jobid):
        return fresh[jobid], None
    page = status() if status is not None else None
    if page:
        return STATUS_NOW % page, None
    now = scheduler.jobs([jobid])
    if now is None:
        return SLURM_UNKNOWN, None
    job = now.get(jobid)
    reason = revalidate(record, job, gate)
    if reason or job is None:
        return reason, job
    reason = listed.other_run(job) or moved(listed, job)
    if reason:
        return reason, job
    moment = time.time()
    stale = snapshot_age.expired(moment) if snapshot_age is not None else None
    return stale or measured.expired(moment), job


def decide(records: list[dict], spare: list[str] | None = None,
           execute: bool = False, max_kills: int = DEFAULT_MAX_KILLS,
           blocked: str | None = None,
           labels: list[str] | None = None,
           avoid: dict[str, list[str]] | None = None,
           scheduler: Scheduler | None = None,
           recheck: Recheck | None = None,
           journal: Callable[[Decision], None] | None = None,
           attempted: Attempts | None = None,
           since: int | None = None,
           snapshot_age: SnapshotAge | None = None,
           status: Callable[[], str | None] | None = None,
           warned: Callable[[dict], str | None] | None = None) -> list[Decision]:
    """Every judged job's decision, each passed to ``journal`` as soon as it is made.

    Before the final checks of a job that passed the others, ``journal`` also gets an
    attempted row naming the exact scancel target, so a round that stops between the scancel
    and its answer still leaves a record of the attempt. When a final check then refuses (see
    :func:`_final`), no scancel is sent, and the decision is a skipped row that carries the
    same ``attempt`` id, which settles the attempt as not sent. A job run gets at most one
    such attempt in a round: a later row of it, under any of its ids, is recorded skipped,
    with outcome ``attempted`` while the first attempt's outcome is unknown. A job run in
    ``attempted``, which an earlier scancel may have canceled, is never sent another one: when
    Slurm now shows that run CANCELLED it is recorded ``done``, and otherwise ``skipped`` with
    the outcome still ``attempted``, so a later decision never overwrites the uncertainty.
    A node that booted or started slurmd at or after ``since`` (see :func:`restart_cutoff`)
    rules out its jobs at each node check; :func:`decide_records` executes only with one.
    ``snapshot_age`` is the age bound of the health snapshot the round acts on. It is applied
    before each job's re-measurement, so a job the snapshot no longer stands for costs no query
    and no attempted row, and again by the last final check, so a snapshot that ages past it
    while the round runs cancels nothing from then on; :func:`decide_records` gives it unless
    the bound was lifted.
    ``status`` says why the status page refuses a cancellation now, or None. :func:`_final`
    asks it again for each job, and :func:`decide_records` gives it.
    Raises :class:`Disabled` for ``execute`` in a release that does not cancel jobs.
    """
    refused = refusal("execute") if execute else None
    if refused:
        raise Disabled(refused)
    partition = str(records[0].get("partition") or "") if records else ""
    gate = settings.Gate.of(spare, "kill") if spare is not None else kill_gate(partition)
    note = journal or (lambda _one: None)
    decided_at = utcnow()
    wanted = list(labels) if labels else [WASTEFUL]

    def notice(record: dict) -> str | None:
        if kind_of(record) != KIND_CPU:
            return None
        if warned is not None:
            return warned(record)
        return UNWARNED if execute else None

    judged = [(r, gate.blocks(partition=r.get("partition", ""),
                              account=r.get("account", ""),
                              user=r.get("user", "")) or notice(r))
              for r in records
              if any(selects(r, name) for name in wanted)]

    def row(record: dict, status: str, detail: str, outcome: str,
            attempt: str = "", target: str | None = None) -> Decision:
        return decision.for_job(record, decision.KILL, status, detail, decided_at,
                                target=target, outcome=outcome, attempt=attempt)

    def kept(one: Decision) -> Decision:
        note(one)
        return one

    earlier = attempted or {}

    def prior(record: dict, job: JobNow | None = None) -> tuple[int, str, str] | None:
        """(start, target, decided_at) of an earlier scancel of the record's job run whose
        outcome is unknown; the start is 0 when that scancel does not record it.

        The run is looked up by the record's job id and, once Slurm lists the job, by the job
        id and exact target Slurm gives it, so the raw id of an array element and its
        ``<array id>_<index>`` name find the same scancel.
        """
        names = [str(record["jobid"])] + ([job.jobid, job.target] if job is not None else [])
        for start in (decision.start_of(record.get("start_s")), 0):
            for name in names:
                if (name, start) in earlier:
                    return (start,) + earlier[(name, start)]
        return None

    def carried(record: dict, attempt: tuple[int, str, str], why: str | None = None,
                job: JobNow | None = None, answered: bool = False) -> Decision:
        start, target, decided_at = attempt
        said = "the scancel of %s at %s" % (target, decided_at)
        other = "" if job is None else other_run(job, start, target)
        if job is not None and not other and CANCELLED in job.states:
            return row(record, DONE, "%s took effect: Slurm shows the job %s"
                       % (said, "+".join(job.states)), CONFIRMED, target=target)
        if why:
            seen = " (and this round would not cancel it: %s)" % why
        elif other:
            seen = " (%s)" % other
        elif job is not None:
            seen = " (Slurm shows it %s now)" % ("+".join(job.states) or "in no known state")
        elif answered:
            seen = " (Slurm no longer lists it)"
        else:
            seen = ""
        return row(record, SKIPPED, UNRESOLVED % (said, seen), ATTEMPTED, target=target)

    this_round: dict[tuple[str, int], Decision] = {}

    def repeated(record: dict, job: JobNow | None) -> Decision | None:
        """The row of a job run this round already recorded an intent to cancel, or None.

        The run is found as :func:`prior` finds one, by the record's job id and the job id and
        exact target Slurm gives the job, with the record's start time.
        """
        start = decision.start_of(record.get("start_s"))
        names = [str(record["jobid"])] + ([job.jobid, job.target] if job is not None else [])
        first = next((this_round[(name, start)] for name in names
                      if (name, start) in this_round), None)
        if first is None:
            return None
        if first.outcome == ATTEMPTED:
            said = "the scancel of %s earlier in this round" % first.target
            again = row(record, SKIPPED, UNRESOLVED % (said, ""), ATTEMPTED, target=first.target)
        else:
            again = row(record, SKIPPED, REPEATED % (first.target, first.status, first.outcome,
                                                     first.detail), SKIPPED, target=first.target)
        return dataclasses.replace(again, repeats=first.attempt)

    if not execute:
        return [kept(carried(r, sent, why) if (sent := prior(r))
                     else row(r, SKIPPED, why, SKIPPED) if why
                     else row(r, PLANNED, NO_SECOND_SOURCE if kind_of(r) == KIND_CPU else "",
                              SELECTED))
                for r, why in judged]
    if blocked:
        return [kept(carried(r, sent, why or blocked) if (sent := prior(r))
                     else row(r, SKIPPED, why or blocked, SKIPPED))
                for r, why in judged]
    pending = sorted({str(r["jobid"]) for r, why in judged if not why and prior(r)})
    selected = [r for r, why in judged if not why and not prior(r)]
    capped = [r for r in selected if CPU_SECOND_SOURCE or kind_of(r) != KIND_CPU]
    if len(capped) > max_kills:
        raise TooMany(
            "%d jobs qualify and the cap is %d, so none were canceled. That many at "
            "once usually means the exporters stopped reporting and every job reads "
            "as idle; check a few by hand, then --max-kills %d if it is real."
            % (len(capped), max_kills, len(capped)))

    scheduler = scheduler or Scheduler()
    asked = [str(r["jobid"]) for r in selected] + pending
    live = scheduler.jobs(asked) if asked else {}
    unknown = None
    nodes: dict[str, str] = {}
    if live is None:
        unknown = SLURM_UNKNOWN
    else:
        chosen = {jobid: job for jobid, job in live.items() if jobid not in pending}
        if chosen:
            partition = str(selected[0].get("partition", ""))
            found = node_reasons(partition, chosen, avoid, since)
            if found is None:
                unknown = NODES_UNKNOWN
            else:
                nodes = found

    out = []
    for record, why in judged:
        jobid = str(record["jobid"])
        listed = None if why or live is None else live.get(jobid)
        sent = prior(record, listed)
        if sent:
            out.append(kept(carried(record, sent, why, listed,
                                    answered=live is not None and not why)))
            continue
        again = repeated(record, listed)
        if again:
            out.append(kept(again))
            continue
        before = None if live is None else live.get(jobid)
        try:
            stale = snapshot_age.expired(time.time()) if snapshot_age is not None else None
            checked = why or unknown or stale or _checked(record, jobid, before, nodes, gate,
                                                          wanted, recheck)
        except Exception as exc:
            checked = UNCHECKED % (type(exc).__name__, exc)
        if isinstance(checked, str) or before is None:
            out.append(kept(row(record, SKIPPED,
                                checked if isinstance(checked, str) else SLURM_UNKNOWN,
                                SKIPPED)))
            continue
        if kind_of(record) == KIND_CPU and not CPU_SECOND_SOURCE:
            out.append(kept(row(record, PLANNED, NO_SECOND_SOURCE, SELECTED)))
            continue
        attempt = decision.new_attempt()
        note(row(record, FAILED, INTENT % before.target, ATTEMPTED, attempt, before.target))
        try:
            reason, job = _final(record, jobid, before, checked, gate, scheduler, partition,
                                 avoid, since, snapshot_age, status)
        except Exception as exc:
            reason, job = UNCHECKED % (type(exc).__name__, exc), None
        if reason or job is None:
            answer = row(record, SKIPPED, reason or SLURM_UNKNOWN, SKIPPED, attempt,
                         before.target)
        else:
            result = scheduler.cancel(job)
            answer = row(record, DONE if result.outcome == CONFIRMED else FAILED,
                         result.detail, result.outcome, attempt, job.target)
        start = decision.start_of(record.get("start_s"))
        this_round.update(((name, start), answer)
                          for name in (jobid, before.jobid, before.target))
        out.append(kept(answer))
    return out


def decisions_path(out_dir: str, partition: str, run_id: str) -> str:
    """A new file per round and partition, so a later round never replaces an earlier record."""
    return os.path.join(out_dir, "kills_%s_%s_%s-%s.jsonl" % (
        partition or "unknown", stamp(run_id) or "norun", stamp(utcnow()),
        os.urandom(4).hex()))


def decide_one(path: str, out_dir: str, execute: bool = False,
               max_kills: int | None = None,
               labels: list[str] | None = None,
               recheck: Recheck | None = None,
               skip_health: bool = False,
               store: str | None = None) -> tuple[int, str | None]:
    """Decide the artifact at ``path``; ``execute`` in a release that does not cancel jobs is
    refused with status 2 before the artifact is read."""
    if refuses(execute):
        return 2, None
    if not os.path.exists(path):
        print("kill-jobs: no %s: nothing was loaded for it, so nothing is decided"
              % os.path.basename(path), file=sys.stderr)
        return 1, None
    health, unread = health_for(path)
    return decide_records(read_jsonl(path), health, out_dir,
                          execute=execute, max_kills=max_kills,
                          named=os.path.basename(path), labels=labels, recheck=recheck,
                          skip_health=skip_health, store=store, unread_health=unread,
                          verdict=round_gate.read_beside(path))


def warned_by(partition: str, records: list[dict], wanted: Sequence[str],
              store: str | None = None) -> Callable[[dict], str | None] | None:
    """The warning check of the CPU records that ``wanted`` selects, or None when it selects none."""
    cpu_records = [r for r in records
                   if kind_of(r) == KIND_CPU and any(selects(r, name) for name in wanted)]
    if not cpu_records:
        return None
    return notice_check(settings.layout().db if store is None else store,
                        kill_settings(partition).cpu_grace, cpu_records)


def decide_records(records: list[dict], health: dict | None, out_dir: str,
                   execute: bool = False, max_kills: int | None = None,
                   named: str = "", stale_ok: bool = False,
                   labels: list[str] | None = None,
                   recheck: Recheck | None = None,
                   scheduler: Scheduler | None = None,
                   skip_health: bool = False,
                   store: str | None = None,
                   unread_health: str = "",
                   verdict: dict | None = None) -> tuple[int, str | None]:
    """Decide ``records`` of one run and partition, and write the decisions to a new file in ``out_dir``."""
    if refuses(execute):
        return 2, None
    every_kill_settings()
    partition = records[0].get("partition", "") if records else ""
    run_id = str(records[0].get("run_id") or "") if records else ""
    cap = max_kills if max_kills is not None else per_partition_cap(partition)
    wanted = kill_labels(partition, labels)
    blocked = ((batch_block(records)
                or unread_health
                or health_block(health, stale_ok=stale_ok, labels=wanted, skip=skip_health,
                                run_id=run_id, partition=str(partition or ""))
                or round_block(verdict, run_id=run_id, skip=skip_health)
                or (None if skip_health else uncounted(records, health, wanted)))
               if execute else None)
    if execute and not blocked:
        blocked = status_block(partition)
    since = restart_cutoff(health)
    if execute and not blocked and since is None:
        blocked = RESTARTS_UNKNOWN
    aged = (SnapshotAge.of(health) if execute and not blocked and health is not None
            and not (stale_ok or skip_health) else None)
    attempted: Attempts = {}
    try:
        attempted = unresolved(settings.layout().db if store is None else store, out_dir)
    except (OSError, ValueError, sqlite3.Error, settings.ConfigError) as exc:
        unread = ("earlier cancellations could not be read (%s: %s), so one that may have "
                  "canceled these jobs already cannot be ruled out" % (type(exc).__name__, exc))
        if execute:
            blocked = blocked or unread
        else:
            print("kill-jobs: %s: %s" % (partition or named, unread), file=sys.stderr)
    if blocked:
        print("kill-jobs: %s: not canceling: %s"
              % (partition or named, blocked), file=sys.stderr)
    if wanted != [WASTEFUL]:
        print("kill-jobs: %s: acting on %s"
              % (partition or named, ", ".join(wanted)), file=sys.stderr)
    journal = Journal(decisions_path(out_dir, partition, run_id))
    warned = warned_by(partition, records, wanted, store)

    def keep(one: Decision) -> None:
        if execute and skip_health:
            one = dataclasses.replace(one, detail="; ".join(
                part for part in (GATE_SKIPPED, one.detail) if part))
        journal.write(one.to_dict())

    try:
        decisions = decide(records, execute=execute, max_kills=cap, blocked=blocked,
                           labels=wanted, avoid=avoid_nodes(health), scheduler=scheduler,
                           recheck=recheck, journal=keep, attempted=attempted, since=since,
                           snapshot_age=aged, status=lambda: status_block(partition),
                           warned=warned)
    except TooMany as exc:
        print("kill-jobs: %s refused: %s" % (named, exc), file=sys.stderr)
        return 1, None
    except Exception as exc:
        print("kill-jobs: %s: stopped after %d recorded decision(s): %s: %s"
              % (named, journal.lines, type(exc).__name__, exc), file=sys.stderr)
        return 1, (journal.path if journal.lines else None)
    finally:
        journal.close()
    counts = collections.Counter(d.status for d in decisions)
    held = sorted({d.jobid for d in decisions if d.status == SKIPPED and d.outcome == ATTEMPTED})
    if held:
        print("kill-jobs: %s: an earlier scancel of job %s has no confirmed outcome, so it was "
              "not sent again; check with sacct" % (partition or named, ", ".join(held)),
              file=sys.stderr)
    if not decisions:
        print("kill-jobs: %s: no confirmed jobs, nothing to decide"
              % named, file=sys.stderr)
        return 0, None
    print("kill-jobs: %s: %s -> %s"
          % (named,
             ", ".join("%d %s" % (n, s) for s, n in sorted(counts.items())),
             os.path.basename(journal.path)), file=sys.stderr)
    return (1 if counts.get(FAILED) else 0), journal.path


def run(paths: list[str], out_dir: str, execute: bool = False,
        max_kills: int | None = None,
        labels: list[str] | None = None,
        recheck: Recheck | None = None,
        skip_health: bool = False) -> int:
    """Decide each artifact in ``paths``, returning the worst status; ``execute`` in a release
    that does not cancel jobs is refused with status 2 before any path is read."""
    if refuses(execute):
        return 2
    status = 0
    for path in paths:
        status = decide_one(path, out_dir, execute, max_kills, labels, recheck,
                            skip_health)[0] or status
    return status


@dataclasses.dataclass(frozen=True)
class KillJobsArgs:
    artifacts: tuple[str, ...] = ()
    out: str = ""
    execute: bool = False
    max_kills: int | None = None
    labels: tuple[str, ...] = ()
    skip_health: bool = False


def live_recheck() -> Recheck:
    """Re-measure each job from Prometheus just before it is canceled.

    When no measurement plan can be built here, every cancellation is refused with the reason.
    """
    from sgpu.scope.errors import ScopeError

    from . import sweep

    try:
        plan = sweep.recheck_plan()
    except (ScopeError, settings.ConfigError, OSError, ValueError) as exc:
        problem = "could not prepare a live re-measurement (%s)" % exc

        def refuse(record: dict, labels: list[str]) -> str:
            return problem

        return refuse

    def recheck(record: dict, labels: list[str]) -> "str | Evidence":
        return sweep.recheck(record, labels, plan)

    return recheck


def run_from(args: KillJobsArgs) -> int:
    if refuses(args.execute, "--execute"):
        return 2
    if args.skip_health and not args.execute:
        print("kill-jobs: --skip-health-gate changes only what --execute does, and "
              "--execute was not given. Nothing was decided.", file=sys.stderr)
        return 2
    recheck = None
    if args.execute:
        print("kill-jobs: --execute: jobs will be canceled (cap and health bounds are "
              "per partition)", file=sys.stderr)
        if args.skip_health:
            print("kill-jobs: --skip-health-gate: the health gate is not consulted this "
                  "round", file=sys.stderr)
        recheck = live_recheck()
    with settings.round_lock(settings.layout().base, active=args.execute,
                             store=settings.layout().db):
        return run(args.artifacts, args.out, args.execute, args.max_kills,
                   list(args.labels), recheck, args.skip_health)


def main(argv=None) -> int:
    from sgpu.sweep import cli
    return cli.invoke(argv, command="kill-jobs")
