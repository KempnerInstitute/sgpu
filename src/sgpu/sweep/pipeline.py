import contextlib
import dataclasses
import os
import shlex
import signal
import sys
import threading
from collections.abc import Callable, Sequence

from . import (
    decision,
    email_user,
    health_gate,
    kill_jobs,
    load_actions,
    load_store,
    query,
    records,
    requeues,
    round_gate,
    settings,
    user_group,
)
from .settings import DRY, EXECUTE, TEST
from .vocabulary import (
    CPU_WASTEFUL,
    DECIDED,
    DONE,
    FAILED,
    KILLED,
    NOTIFIABLE,
    NOTIFY,
    PLANNED,
    QUALIFIER,
    WARNINGS,
)

SWEEP, KILL, EMAIL = "sweep", "kill", "email"
STAGES = (SWEEP, KILL, EMAIL)

PARTITIONED = frozenset((SWEEP, KILL))
ACTING = frozenset((KILL, EMAIL))


RUN_ENV = "SGPU_SWEEP_RUN"
NOTIFY_ENV = "SGPU_SWEEP_NOTIFY"


@dataclasses.dataclass
class Round:
    layout: settings.Layout
    partitions: tuple[str, ...]
    stages: frozenset[str]
    kill: str
    email: str
    batch: str
    nolock: bool
    since: str
    load_timeout: int
    config_file: str
    window: str
    workers: int | None
    no_write: bool = False
    rehearsal: bool = False
    runs: tuple[str, ...] = ()
    notify: tuple[str, ...] = ()
    resend: bool = False
    stale_ok: bool = False
    skip_health: bool = False
    store: dict | None = None
    status: int = 0
    killed: list[str] = dataclasses.field(default_factory=list)
    unsure: list[str] = dataclasses.field(default_factory=list)
    plan: object = None
    jobscope: object = None
    recheck: object = None
    verdict: dict | None = None
    verdicts: dict[str, dict | None] = dataclasses.field(default_factory=dict)
    notice_evidence: list[dict] = dataclasses.field(default_factory=list)

    def fail(self) -> None:
        self.status = 1


class LoadTimeout(Exception):
    pass


@contextlib.contextmanager
def time_limit(seconds: int, grace: int = 30):
    if (not seconds or not hasattr(signal, "SIGALRM")
            or threading.current_thread() is not threading.main_thread()):
        yield
        return

    def fired(*_signal):
        raise LoadTimeout("no answer after %ds" % seconds)

    previous = signal.signal(signal.SIGALRM, fired)
    signal.setitimer(signal.ITIMER_REAL, seconds, grace)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def guarded(round: Round, what: str, call: Callable, default, limit: bool = True):
    """Runs one step and reports its failure instead of raising.

    ``limit`` bounds the step by the load timeout. The kill step is not bounded that way: an
    alarm between a scancel and its record would lose the record, and every call it makes
    carries its own timeout.
    """
    try:
        with time_limit(round.load_timeout if limit else 0):
            return call()
    except LoadTimeout:
        print("\n%s timed out after %ds. A store on a file system whose lock daemon hangs"
              " looks like this; SGPU_SWEEP_NOLOCK=1 opens it without locking."
              % (what, round.load_timeout), file=sys.stderr)
    except SystemExit as exc:
        print("%s refused its own arguments (exit %s); that is a bug in the pipeline,"
              " not in your config." % (what, exc.code), file=sys.stderr)
    except Exception as exc:
        print("%s failed: %s: %s" % (what, type(exc).__name__, exc), file=sys.stderr)
    round.fail()
    return default


def load(round: Round, what: str, loader, paths: Sequence[str]) -> bool:
    argv = list(paths) + ["--db", round.layout.db]
    if round.nolock:
        argv.append("--nolock")
    return _loaded(round, what, guarded(round, what, lambda: loader(argv), 1))


def load_records(round: Round, what: str, paths: Sequence[str]) -> bool:
    """Loads decision, notice and health files under the round lock this round holds, which the
    stand-alone ``load-actions`` takes itself."""
    held = load_actions.LoadActionsArgs(files=tuple(paths), db=round.layout.db,
                                        nolock=round.nolock)
    return _loaded(round, what, guarded(round, what, lambda: load_actions.load_held(held), 1))


def _loaded(round: Round, what: str, code) -> bool:
    if code == 0:
        return True
    print("%s failed (exit %s). The files in %s still hold it; load them before the next"
          " sweep overwrites them." % (what, code, round.layout.base), file=sys.stderr)
    round.fail()
    return False


@dataclasses.dataclass(frozen=True)
class _SweepArgs:
    partition: tuple[str, ...]
    out: str
    window: str | None
    workers: int | None
    dry_run: bool = False
    no_write: bool = False


def _allocated_cpus() -> int | None:
    try:
        return int(os.environ["SLURM_CPUS_PER_TASK"])
    except (KeyError, ValueError):
        return None


def plan_for(round: Round):
    from . import sweep
    shim = _SweepArgs(partition=round.partitions, out=round.layout.base,
                      window=round.window or None, workers=round.workers,
                      no_write=round.no_write)
    chosen = sweep.load_settings(settings.find_config(), shim)
    if not chosen.workers:
        chosen.workers = _allocated_cpus()
    return sweep.plan_for(chosen, shim, round.jobscope)


def measure(round: Round, partition: str) -> bool:
    from . import sweep

    if sweep.sweep_one_partition(partition, round.plan):
        print("sweep: %s failed; loading whatever it wrote" % partition, file=sys.stderr)
        round.fail()

    if round.no_write:
        return False

    unloaded = round.layout.unloaded(partition)
    loaded = False
    if unloaded:
        loaded = load(round, "LOAD", load_store.main, unloaded)
    else:
        say("load-jobs: %s; nothing confirmed, nothing to load" % partition)

    snapshot = round.layout.health(partition)
    if not (loaded or os.path.exists(snapshot)):
        return False
    gated = guarded(round, "GATE",
                    lambda: health_gate.main([snapshot, "--db", round.layout.db]), 1) == 0
    return loaded and gated


def round_verdict(round: Round) -> dict | None:
    """Judges the round from the health snapshots that exist and writes its record."""
    paths = [path for path in (round.layout.health(name) for name in round.partitions)
             if os.path.exists(path)]

    def decide() -> dict:
        db, unread = health_gate.history_store(round.layout.db)
        try:
            return round_gate.gate(paths, round.layout.round_file(), db,
                                   health_gate.gate_labels(), unread)
        finally:
            if db is not None:
                db.close()

    record = guarded(round, "ROUND-GATE", decide, None)
    if record is not None:
        round_gate.report(record)
        round.verdict = record
    return record


def load_round(round: Round) -> None:
    if round.verdict is None:
        return
    load_records(round, "LOAD-ROUND", [round.layout.round_file()])


def load_health(round: Round, partition: str) -> None:
    snapshot = round.layout.health(partition)
    if os.path.exists(snapshot):
        load_records(round, "LOAD-HEALTH", [snapshot])


@contextlib.contextmanager
def _opened(round: Round):
    db = query.connect(round.layout.db)
    try:
        yield db
    finally:
        db.close()


def _from_store(round: Round) -> dict[str, tuple[list[dict], dict | None]]:
    out: dict[str, tuple[list[dict], dict | None]] = {}
    with _opened(round) as db:
        runs, complaints = query.resolve_runs(db, list(round.runs), "job_observations")
        for complaint in complaints:
            print("kill-jobs: %s" % complaint, file=sys.stderr)
        if not runs:
            return out
        for record in query.observed(db, runs, ""):
            out.setdefault(record["partition"], ([], None))[0].append(record)
        for partition, (found, _) in list(out.items()):
            out[partition] = (found, query.health_rows(db, [found[0]["run_id"]], partition))
        for found, _ in out.values():
            for run_id in {one["run_id"] for one in found}:
                round.verdicts[run_id] = query.round_row(db, run_id)
    return out


def recheck_for(round: Round):
    """The live re-measurement a canceling round applies, built once per round."""
    if round.kill != EXECUTE:
        return None
    if round.recheck is None:
        if round.plan is not None:
            from . import sweep
            plan = round.plan

            def recheck(record, labels):
                return sweep.recheck(record, labels, plan)

            round.recheck = recheck
        else:
            round.recheck = kill_jobs.live_recheck()
    return round.recheck


def _act_on_run(round: Round, partition: str) -> tuple[int, str | None]:
    if kill_jobs.refuses(round.kill == EXECUTE, "--kill execute", "run"):
        return 2, None
    if round.store is None:
        return 1, None
    if not round.store:
        return 1, None
    records, health = round.store.get(partition, ([], None))
    if not records:
        say("kill-jobs: %s; nothing observed in that run, nothing to decide" % partition)
        return 0, None
    return kill_jobs.decide_records(
        records, health, round.layout.actions, execute=round.kill == EXECUTE,
        max_kills=kill_jobs.per_partition_cap(partition),
        named="%s run %s" % (partition, records[0]["run_id"]),
        stale_ok=round.stale_ok, recheck=recheck_for(round),
        skip_health=round.skip_health, store=round.layout.db,
        verdict=round.verdicts.get(records[0]["run_id"]))


def act(round: Round, partition: str) -> None:
    if kill_jobs.refuses(round.kill == EXECUTE, "--kill execute", "run"):
        round.status = 2
        return
    if round.runs:
        status, decided = guarded(round, "KILL", lambda: _act_on_run(round, partition),
                                  (1, None), limit=False)
    else:
        artifact = round.layout.stored(round.layout.observations(partition))
        if not os.path.exists(artifact) and not round.layout.unloaded(partition):
            say("kill-jobs: %s; nothing loaded for it, nothing to decide" % partition)
            return
        status, decided = guarded(
            round, "KILL",
            lambda: kill_jobs.decide_one(artifact, round.layout.actions,
                                         execute=round.kill == EXECUTE,
                                         recheck=recheck_for(round),
                                         skip_health=round.skip_health,
                                         store=round.layout.db),
            (1, None), limit=False)
    if status:
        round.fail()
    if decided is None:
        return
    loaded = load_records(round, "LOAD-KILLS", [decided])
    try:
        where = decided if records.present(decided) else round.layout.stored(decided)
        cancelled = not loaded and _any_cancelled(where)
    except (OSError, ValueError) as exc:
        print("kill-jobs: %s could not be looked up or read after it was written (%s: %s), so "
              "whether it records cancellations cannot be told"
              % (decided, type(exc).__name__, exc), file=sys.stderr)
        round.unsure.append(decided)
        round.fail()
        return
    if loaded:
        round.killed.append(where)
        return
    if cancelled:
        print("LOAD-KILLS failed but jobs were CANCELLED; notifying their owners anyway."
              " The store is missing these rows; load %s before the next round."
              % where, file=sys.stderr)
        round.killed.append(where)


def _any_cancelled(path: str) -> bool:
    """Whether the decision file at ``path`` records a cancellation; raises OSError or
    ValueError when it cannot be read, since a cancellation may be in it."""
    return any(record.get("status") == DONE for record in records.read_jsonl(path))


def _cautioned(decisions: list[decision.Decision],
               lineage: requeues.Lineage) -> list[decision.Decision]:
    """The decisions, each about a job accounting could not place carrying that caveat.

    Such a job is told, since an earlier notice may have been about another job, and its
    notice record says why.
    """
    for one in decisions:
        reason = lineage.unanswered.get(one.jobid)
        if reason:
            one.caveat = requeues.UNSURE % (one.jobid, reason)
    return decisions


def pending_kills(round: Round) -> list[decision.Decision]:
    if not os.path.exists(round.layout.db):
        print("email-users: no store at %s; nothing has been decided yet"
              % round.layout.db, file=sys.stderr)
        return []
    lineage = requeues.Lineage()

    def ask():
        with _opened(round) as db:
            runs, complaints = query.resolve_runs(db, list(round.runs), "job_actions")
            for complaint in complaints:
                print("email-users: %s" % complaint, file=sys.stderr)
            if round.runs and not runs:
                round.fail()
                return []
            since = "" if runs else round.since
            unsent = not _selected(round)
            if round.notify and round.notify[0] in WARNINGS:
                rows, headers = query.pending_notices(
                    db, since, runs=runs, unsent=unsent, source=KILLED, statuses=(DONE,),
                    lineage=lineage)
                ended = decision.Decision.from_records(dict(zip(headers, row))
                                                       for row in rows)
                gone = [(one.jobid, one.user, one.start_s, one.jobid_raw) for one in ended]
                warned: list[dict] = []
                given: set[tuple] = set()
                for source in round.notify:
                    for row in query.wasteful(db, runs, since, unsent, column=QUALIFIER[source],
                                              source=source, lineage=lineage, canceled=gone):
                        job = (str(row["jobid"]), str(row["user"]),
                               decision.start_of(row.get("start_s")),
                               str(row.get("jobid_raw") or ""))
                        if job not in given:
                            given.add(job)
                            warned.append(row)
                round.notice_evidence = warned
                return ended + [decision.for_job(record, decision.KILL, PLANNED, "",
                                                 records.utcnow()) for record in warned]
            told = round.notify[0] if round.notify else DECIDED
            rows, headers = query.pending_notices(
                db, since, runs=runs, unsent=unsent, source=told,
                statuses=(DONE,) if told == KILLED else NOTIFIABLE, lineage=lineage)
        return decision.Decision.from_records(dict(zip(headers, row)) for row in rows)

    return _cautioned(guarded(round, "PENDING", ask, []), lineage)


def untold(round: Round, decisions: list[decision.Decision]) -> list[decision.Decision]:
    """Drops jobs whose owners already have a notice, except jobs canceled this round.

    A dry kill decides the same idle job every round, so without this its owner would be mailed
    every round. A cancellation happens once and is always told, even to an owner warned by an
    earlier dry round. When the store cannot say who was told, only cancellations are. A notice
    covers a job on the terms of query.same_job: the same run, under either id of an element of
    a job array, or an earlier run of the same owner's job that Slurm's accounting puts in the
    job's lineage of restarts.
    """
    asked = [(one.jobid, one.user, one.start_s, one.jobid_raw) for one in decisions
             if one.notifiable and one.status != DONE]
    if not asked or _selected(round):
        return decisions
    lineage = requeues.Lineage()

    def ask() -> set[tuple[str, str, int]]:
        if not records.present(round.layout.db):
            return set()
        with _opened(round) as db:
            return set().union(*(query.notified(db, asked, source, lineage)
                                 for source in round.notify))

    told = guarded(round, "PENDING", ask, None)
    if told is None:
        say("the store could not say who was already told; only jobs canceled this round "
            "are notified")
        return [one for one in decisions if one.status == DONE]
    if told:
        say("%d job(s) already have a notice recorded; their owners are not mailed again"
            % len(told))
    return _cautioned([one for one in decisions
                       if one.status == DONE
                       or (one.jobid, one.user, one.start_s, one.jobid_raw) not in told],
                      lineage)


def _decisions_of(grouped: dict) -> list[decision.Decision]:
    return [decision.for_job(job, decision.EMAIL, job.get("status", ""), "", "",
                             partition=group["partition"], user=entry["user"])
            for entry in grouped["users"] for group in entry["partitions"]
            for job in group["jobs"]]


def held_notices(round: Round,
                 decisions: list[decision.Decision]) -> dict[tuple[str, str], str]:
    """Held text per refused run and partition of the uncanceled decisions; all if the store is unread."""
    pairs = sorted({(one.run_id, one.partition) for one in decisions if one.status != DONE})
    if not pairs:
        return {}

    def ask() -> dict[tuple[str, str], str] | None:
        if not records.present(round.layout.db):
            return None
        with _opened(round) as db:
            return email_user.held_refused(db, pairs)

    found = guarded(round, "PENDING", ask, None)
    return email_user.held_unread(pairs) if found is None else found


def grouping(round: Round) -> dict | None:
    if KILL in round.stages:
        if not round.killed:
            say("no confirmed jobs this round; nobody to notify")
            return None
        decided = untold(round, user_group.read_decisions(round.killed))
        return user_group.group(decided, round.batch)

    pending = pending_kills(round)
    scope = _scope(round)
    if not pending:
        say("no kill decision %s is waiting for a notice" % scope)
        return None
    print("email-users: %d %s %s%s"
          % (len(pending),
             ("confirmed-%s job(s)" % ", ".join(round.notify)
              if round.notify and round.notify[0] in WARNINGS
              else "kill decision(s)"),
             scope,
             "" if _selected(round) else " have no notice recorded"), file=sys.stderr)
    grouped = user_group.group(pending, round.batch)
    evidence = {(row["partition"], row["user"], row["jobid"], row["run_id"]): row
                for row in round.notice_evidence}
    for entry in grouped["users"]:
        for group in entry["partitions"]:
            for job in group["jobs"]:
                row = evidence.get((group["partition"], entry["user"], job["jobid"],
                                    job["run_id"]))
                if row is not None and job.get("status") != DONE:
                    job.update(gpus_idle=row.get("gpus_idle"), idle_rule=row.get("idle_rule", ""),
                               gpus_alloc=row.get("alloc_gpus", row.get("gpus_alloc")),
                               cpus_idle=row.get("cpus_idle"), cpus_alloc=row.get("cpus_alloc"),
                               cpu_idle_s=row.get("cpu_idle_s"), cpu_idle_count=row.get("cpu_idle_count"))
    return grouped


def _scope(round: Round) -> str:
    if round.runs:
        return "in run %s" % ", ".join(round.runs)
    return "in the last %s" % round.since


UNSURE = ("email-users did not run: the kill decisions in %s could not be read, so the owners "
          "of jobs they canceled cannot be told now. No notice is dropped: the notices stay "
          "owed. Once the file can be read and is loaded (sgpu sweep load-actions %s --db %s), "
          "a round with --email and without --kill sends them.")


def notify(round: Round) -> None:
    if round.unsure:
        print(UNSURE % (", ".join(round.unsure), " ".join(map(shlex.quote, round.unsure)),
                        shlex.quote(round.layout.db)), file=sys.stderr)
        round.fail()
        return
    grouped = grouping(round)
    if grouped is None:
        return
    if not grouped["users"]:
        say("nothing notifiable this round; nobody to notify")
        return

    user_group.write_group(grouped, round.layout.actions)

    execute = settings.arms(round.email)
    if execute:
        where = email_user.check_audience(round.email)
        print("email-users: --email %s; mail will be sent %s, via %s"
              % (round.email,
                 "to %s and nobody else" % where if where else "to the users themselves",
                 email_user.transport()), file=sys.stderr)
        problem = email_user.transport_problem()
        if problem:
            print("email-users: this transport cannot send: %s" % problem, file=sys.stderr)
            round.fail()

    recipients = email_user.load_recipients(None)
    held = held_notices(round, _decisions_of(grouped))
    written = guarded(round, "EMAIL", lambda: _compose(round, grouped, recipients,
                                                       round.email, held), None, limit=False)
    if written:
        load_records(round, "LOAD-EMAIL", [written])
    else:
        guarded(round, "LOAD-LEFTOVER", lambda: recover(round), [], limit=False)


def _unloaded(round: Round) -> list[str]:
    return sorted(path for pattern in ("kills_*.jsonl", "email_*.jsonl")
                  for path in records.listed(round.layout.actions, pattern))


def recover(round: Round) -> list[str]:
    """Loads decision and notice records that an earlier step wrote but did not load.

    Returns the files still unloaded afterwards. Until they are loaded, the store cannot say
    what they decided or sent, so a round must not act on it. Raises OSError when the
    directory that holds them cannot be listed: it may hold such a file.
    """
    left = _unloaded(round)
    if not left:
        return []
    say("loading %d record file(s) left unloaded: %s"
        % (len(left), ", ".join(os.path.basename(path) for path in left)))
    if load_records(round, "LOAD-LEFTOVER", left):
        return []
    return _unloaded(round)


HELD = ("kill-jobs and email-users did not run: %d record file(s) are not in the store, so it"
        " cannot say what they decided or sent:\n  %s\nLoad them, then run the round again:\n"
        "  sgpu sweep load-actions %s --db %s")

UNLISTED = ("kill-jobs and email-users did not run: %s could not be listed (%s), so record files"
            " in it that are not in the store cannot be ruled out, and the store cannot say what"
            " they decided or sent. Make it readable, then run the round again.")


def held(round: Round) -> bool:
    """Whether the round must neither cancel nor mail, after loading what an earlier step left
    unloaded: some of it is still unloaded, or its directory cannot be listed."""
    try:
        left = recover(round)
    except OSError as exc:
        print(UNLISTED % (round.layout.actions, exc.strerror or exc), file=sys.stderr)
        round.fail()
        return True
    if left:
        print(HELD % (len(left), "\n  ".join(left), " ".join(map(shlex.quote, left)),
                      shlex.quote(round.layout.db)), file=sys.stderr)
        round.fail()
    return bool(left)


def _compose(round: Round, grouped: dict, recipients: dict, mode: str,
             held: dict[tuple[str, str], str] | None = None) -> str | None:
    records_out, written = email_user.send_recorded(
        grouped, recipients, round.layout.notices, round.layout.actions, mode=mode,
        source=round.notify, held=held)
    composed = email_user.composed_messages(records_out)
    print("email-users: %d message(s) for %d job(s) -> %s"
          % (composed, len(records_out), os.path.basename(written or "")),
          file=sys.stderr)
    missing, excluded, stopped = email_user.skipped_reasons(records_out)
    if missing:
        print("email-users: no address for %s; recorded as skipped"
              % ", ".join(missing), file=sys.stderr)
    if excluded:
        print("email-users: %s outside [mail.only]/[mail.never]; not written to"
              % ", ".join(excluded), file=sys.stderr)
    if stopped:
        print("email-users: notices for %s held by the health gate; recorded as skipped"
              % ", ".join(stopped), file=sys.stderr)
    failed = sorted({r.user for r in records_out if r.status == FAILED})
    if failed:
        print("email-users: failed for %s; see sgpu sweep query actions --status failed"
              % ", ".join(failed), file=sys.stderr)
        round.fail()
    return written


def rehearse(round: Round) -> int:
    bounds = health_gate.bounds_for
    decisions: list[decision.Decision] = []
    judged_labels = health_gate.gate_labels()
    snapshots: list[dict] = []

    for partition in round.partitions:
        announce(partition)
        status, records, health = guarded(
            round, "SWEEP", lambda: sweep_measure(round, partition), (1, None, None))
        if status:
            round.fail()
        if records is None:
            continue

        checks = health_gate.examined(
            health, bounds(partition), [("this rehearsal's measurements", records)],
            labels=judged_labels)
        healthy, reasons, notes = health_gate.verdict_of(checks)
        health.update(checks=checks, healthy=healthy, reasons=reasons, notes=notes,
                      judged_labels=sorted(judged_labels))
        snapshots.append(health)
        sweep_preview(partition, records, health)
        if not healthy:
            say("  health gate would refuse this partition: %s" % "; ".join(reasons))

        if KILL in round.stages:
            mine = guarded(round, "KILL",
                           lambda: rehearsed_decisions(partition, records), None)
            if mine is None:
                continue
            decisions += mine
            _show_decisions(mine)

    record = round_gate.decide(snapshots, bounds(""), labels=judged_labels)
    if not record["healthy"]:
        say("round gate would refuse this round: %s" % "; ".join(record["reasons"]))
    if record["unchecked"]:
        say("round gate: not checked: %s" % ", ".join(record["unchecked"]))

    if EMAIL in round.stages:
        announce("notices")
        if not decisions:
            say("no confirmed jobs this round; nobody to notify")
        else:
            grouped = user_group.group(decisions, round.batch)
            written = guarded(round, "EMAIL", lambda: email_user.notify(
                grouped, email_user.load_recipients(None), round.layout.notices,
                mode=DRY, file_them=False), [])
            _show_notices(written or [])

    say("\nNothing was written: no artifact, no health snapshot, no decision file, no"
        " notice,\nand nothing loaded. Drop --no-write to make this round real.")
    return round.status


def rehearsed_decisions(partition: str, records: list[dict]) -> list[decision.Decision]:
    """What the kill stage of a dry round would decide for ``records``, canceling nothing.

    It decides on the partition's ``[kill] labels`` as a dry round does. The health gate does
    not hold these decisions back, since only a round that cancels applies its verdict;
    :func:`rehearse` reports a refusal of the gate on its own line.
    """
    wanted = kill_jobs.kill_labels(partition)
    return kill_jobs.decide(records, execute=False,
                            max_kills=kill_jobs.per_partition_cap(partition),
                            labels=wanted,
                            warned=kill_jobs.warned_by(partition, records, wanted))


def sweep_measure(round: Round, partition: str):
    from . import sweep
    return sweep.measure_partition(partition, round.plan)


def sweep_preview(partition: str, records, health) -> None:
    from . import sweep
    sweep.preview(partition, records, health, 0.0)


def _show_decisions(decisions) -> None:
    if not decisions:
        say("  kill-jobs: nothing confirmed, nothing to decide")
        return
    rows = [(d.jobid, d.user, d.status, d.detail or "") for d in decisions]
    query.show(rows, ["jobid", "user", "would be", "why"], as_csv=False)


def _show_notices(written) -> None:
    rows = [(d.user, d.jobid, d.status, d.target or "", d.detail or "") for d in written]
    query.show(rows, ["user", "jobid", "would be", "to", "why"], as_csv=False)
    people = len({d.user for d in written})
    say("  %d job(s) across %d user(s); %d would reach somebody"
        % (len(written), people, sum(1 for d in written if d.target)))


SUMMARY = """
SELECT action, status, COUNT(*) AS jobs, COUNT(DISTINCT user) AS users
  FROM job_actions
 WHERE decided_at >= ?
 GROUP BY action, status
 ORDER BY action, status
"""


def say(text: str = "") -> None:
    print(text)
    sys.stdout.flush()


def announce(title: str) -> None:
    say("\n=== %s %s" % (title, "=" * max(1, 70 - len(title))))


def banner(round: Round) -> None:
    say("stages  : %s" % ", ".join(name for name in STAGES if name in round.stages))
    say("config  : %s" % (round.config_file or "<none: built-in defaults>"))
    say("health  : %s"
        % (settings.find_health_config() or "<none: [health] of the config above>"))
    say("store   : %s" % round.layout.db)
    if round.nolock:
        say("          loading with --nolock: this mount cannot lock")
    say("actions : %s" % round.layout.actions)
    say("notices : %s" % round.layout.notices)
    say("batch   : %s" % round.batch)
    if round.no_write:
        say("writing : nothing; %s: no artifact, no health snapshot, no store."
            % ("a bare `run` is a rehearsal" if round.rehearsal else "--no-write"))
        say("          The store is not read either. %s"
            % ("The decisions and notices asked for\n          are made in memory and "
               "shown below; none is recorded, filed or sent."
               if round.stages & ACTING else "Nothing is decided or sent."))
        if round.rehearsal:
            say("          Name a stage to record: `run --sweep`, and --kill/--email to act.")
    elsewhere = email_user.redirect_to()
    audience = (" -> %s" % elsewhere
                if round.email == TEST and EMAIL in round.stages else "")
    say("mode    : kill=%s email=%s%s%s"
          % (_mode_word(round, KILL), _mode_word(round, EMAIL),
             " via %s" % email_user.transport() if EMAIL in round.stages else "",
             audience))
    if elsewhere and round.email != TEST:
        say("          [mail] test_email is set to %s: `--email test` sends there,"
            "\n          and `--email execute` is refused while it is." % elsewhere)
    if round.skip_health:
        say("          --skip-health-gate: the health gate is not consulted")


def _mode_word(round: Round, stage: str) -> str:
    if stage not in round.stages:
        return "off"
    mode = round.kill if stage == KILL else round.email
    return mode.upper() if settings.arms(mode) else DRY


def report(round: Round) -> None:
    if round.no_write:
        return
    announce("summary")
    if not os.path.exists(round.layout.db):
        say("  nothing has been loaded yet; no store at %s" % round.layout.db)
        return

    def ask():
        with _opened(round) as db:
            return query.query(db, SUMMARY, [round.batch])

    rows, headers = guarded(round, "SUMMARY", ask, ([], []))
    if headers:
        query.show(rows, headers, as_csv=False)
    say()
    say("  what it decided : sgpu sweep query actions --by-user --since %s" % round.batch)
    say("  who keeps back  : sgpu sweep query offenders --since 24h")
    if round.status:
        say("  something failed above; exit %d" % round.status)


def run_round(round: Round) -> int:
    """Run the round's stages; an execute kill in a release that does not cancel jobs is
    refused with status 2 before the round measures, loads or locks anything."""
    if kill_jobs.refuses(round.kill == EXECUTE, "--kill execute", "run"):
        return 2
    if round.no_write:
        return _run_round(round)
    try:
        round.layout.ensure()
    except OSError as exc:
        print("run: the output directories under %s, or the directory of the store %s, could"
              " not be made and forced to disk (%s).\n     Nothing was run."
              % (round.layout.base, round.layout.db, exc), file=sys.stderr)
        return 1
    with settings.round_lock(round.layout.base, store=round.layout.db):
        return _run_round(round)


def _run_round(round: Round) -> int:
    banner(round)

    if SWEEP in round.stages:
        from . import preflight
        status, round.jobscope = guarded(round, "PREFLIGHT", preflight.check, (1, None))
        if status:
            return 1
        round.plan = guarded(round, "PLAN", lambda: plan_for(round), None)
        if round.plan is None:
            return round.status or 1

    if round.no_write:
        return rehearse(round)

    stopped = held(round) if round.stages & ACTING else False

    if round.stages & PARTITIONED:
        if KILL in round.stages and round.runs:
            if os.path.exists(round.layout.db):
                round.store = guarded(round, "OBSERVED", lambda: _from_store(round), {})
            else:
                print("kill-jobs: no store at %s; nothing has been observed yet"
                      % round.layout.db, file=sys.stderr)
                round.store = None
        if SWEEP in round.stages:
            ready = {}
            for partition in round.partitions:
                announce(partition)
                ready[partition] = measure(round, partition)
            round_verdict(round)
            for partition in round.partitions:
                if ready[partition] and KILL in round.stages and not stopped:
                    announce(partition)
                    act(round, partition)
                load_health(round, partition)
            load_round(round)
        else:
            for partition in round.partitions:
                announce(partition)
                if KILL in round.stages and not stopped:
                    act(round, partition)

    if EMAIL in round.stages and not stopped:
        announce("notices")
        notify(round)

    report(round)
    return round.status


def _runs(args, kill, mail, stages: frozenset[str]) -> tuple[str, ...]:
    named = tuple(query.commas(args.run))
    if named:
        return named
    section = "kill" if KILL in stages else "mail" if EMAIL in stages else ""
    if not section:
        return ()
    value = settings.pick(None, RUN_ENV, kill.run if section == "kill" else mail.run, "",
                          coerce=settings.as_list)
    if args.sweep is not None:
        if value:
            print("run: [%s] run = %r ignored; --sweep is making new observations."
                  % (section, value), file=sys.stderr)
        return ()
    return tuple(settings.as_list(value) if isinstance(value, str) else value)


def _notify(args, mail, cpu_jobs: bool = False) -> tuple[str, ...]:
    value = settings.pick(args.notify, NOTIFY_ENV, mail.notify, DECIDED)
    given = value if isinstance(value, list) else str(value).split(",")
    words = [word for word in (str(one).strip().lower() for one in given) if word]
    for word in words:
        if word not in NOTIFY:
            raise settings.ConfigError(
                "[mail] notify: %r is not a notice source. Valid: %s"
                % (word, ", ".join(NOTIFY)))
    chosen = set(words) or {DECIDED}
    if len(chosen) > 1:
        for word in words:
            if word not in WARNINGS:
                raise settings.ConfigError(
                    "[mail] notify: %r stands alone; a list may hold only %s"
                    % (word, ", ".join(WARNINGS)))
    if CPU_WASTEFUL in chosen and not cpu_jobs:
        raise settings.ConfigError(
            "[mail] notify: %r needs [sweep] cpu_jobs = true" % CPU_WASTEFUL)
    if len(chosen) == 1:
        return tuple(chosen)
    return tuple(word for word in WARNINGS if word in chosen)


def _partitions(args, kill, stages: frozenset[str]) -> tuple[str, ...]:
    configured = settings.partitions(args.sweep or ())
    if not configured and KILL in stages and SWEEP not in stages:
        return tuple(kill.only.partitions)
    return configured


def _load_timeout(args, store: settings.StoreSettings) -> int:
    value = settings.pick(args.load_timeout, "SGPU_SWEEP_LOAD_TIMEOUT", store.load_timeout, 600,
                          coerce=settings.as_int)
    settings.bounded("--load-timeout or $SGPU_SWEEP_LOAD_TIMEOUT", value,
                     "a whole number of seconds, 0 or more", 0, whole=True)
    return value


def resolve(args) -> Round:
    from . import sweep

    if args.config:
        os.environ[settings.CONFIG_ENV] = args.config
        settings._CONFIG_CACHE.clear()

    table = settings.config()
    sweep.with_flags(sweep.settings_of(table), window=args.window, workers=args.workers)
    stages = frozenset(name for name in STAGES if getattr(args, name) is not None)
    rehearsal = not stages
    if rehearsal or SWEEP in stages:
        health_gate.every_bounds()
    kill = DRY if args.kill is None else args.kill
    email = DRY if args.email is None else args.email
    store = settings.section(table, "store", settings.StoreSettings)
    mail = settings.section(table, "mail", email_user.MailSettings)
    kill_cfg = settings.every_section(table, "kill", kill_jobs.KillSettings)[""]
    layout = settings.layout(table, args.base, args.db)
    since = settings.pick(args.since, "SGPU_SWEEP_SINCE", mail.since, "24h")
    if EMAIL in stages:
        query.since_instant(since, "--since ($SGPU_SWEEP_SINCE, [mail] since)")
    return Round(
        layout=layout,
        partitions=_partitions(args, kill_cfg, stages),
        stages=stages or frozenset([SWEEP]),
        kill=kill,
        email=email,
        batch=records.utcnow(),
        nolock=settings.needs_nolock(layout.db),
        since=since,
        load_timeout=_load_timeout(args, store),
        config_file=settings.find_config(),
        window=args.window or "",
        workers=args.workers,
        no_write=bool(args.no_write) or rehearsal,
        rehearsal=rehearsal,
        runs=_runs(args, kill_cfg, mail, stages),
        notify=_notify(args, mail, sweep.settings_of(table).cpu_jobs),
        resend=bool(args.resend),
        stale_ok=bool(args.stale_ok),
        skip_health=bool(args.skip_health_gate),
    )


def _selected(round: Round) -> bool:
    return round.resend


def run_from(args) -> int:
    if kill_jobs.refuses(args.kill == EXECUTE, "--kill execute", "run"):
        return 2
    if args.stray:
        print("run: %r is not something this takes. Partition names go after --sweep:\n"
              "       sgpu sweep run --sweep %s\n"
              "     Nothing was run."
              % (args.stray[0], " ".join(args.stray)), file=sys.stderr)
        return 2

    armed = [mode for mode in (args.kill, args.email) if mode and settings.arms(mode)]
    if args.no_write and armed:
        print("run: --no-write cannot be combined with `%s`. Canceling a job or sending"
              "\n     mail while recording neither would leave the only record of it nowhere."
              "\n     Nothing was run." % armed[0], file=sys.stderr)
        return 2
    email_only = [name for name, given in (("--notify", args.notify),
                                           ("--resend", args.resend)) if given]
    if email_only and args.email is None:
        print("run: %s select what --email notices about, and --email was not asked for."
              "\n     Nothing was run." % ", ".join(email_only), file=sys.stderr)
        return 2
    if args.run and args.kill is None and args.email is None:
        print("run: --run selects which observations --kill and --email act on, and neither"
              "\n     was asked for. Nothing was run.", file=sys.stderr)
        return 2
    if args.sweep is not None and args.run:
        print("run: --run names observations already in the store, and --sweep is making new"
              "\n     ones. Drop one of them. Nothing was run.", file=sys.stderr)
        return 2
    if args.stale_ok and (not args.run or args.kill is None):
        print("run: --stale-ok lifts the age bound on a named run's evidence, and it is --kill"
              "\n     that reads it. It needs both, and no --run or no --kill was given."
              "\n     Nothing was run.", file=sys.stderr)
        return 2
    if args.skip_health_gate and args.kill != EXECUTE:
        print("run: --skip-health-gate changes only what `--kill execute` does, and"
              "\n     --kill execute was not given. Nothing was run.", file=sys.stderr)
        return 2
    if args.resend and not args.run:
        print("run: --resend needs --run. It turns off the record that stops somebody being"
              "\n     mailed twice about one job, and `re-send everything ever decided` is"
              "\n     nobody's intent. Nothing was run.", file=sys.stderr)
        return 2

    if args.no_write and args.sweep is None:
        print("run: --no-write needs --sweep: the stages hand off in memory, so there is"
              "\n     nothing for --kill or --email to work from. Nothing was run.",
              file=sys.stderr)
        return 2

    try:
        round = resolve(args)
    except Exception as exc:
        if type(exc).__name__ == "ScopeError":
            print("run: error: %s" % exc, file=sys.stderr)
            return 2
        raise
    if not round.partitions and round.stages & PARTITIONED:
        where = round.config_file or "sweep.toml (start from examples/generic/sweep.toml)"
        extra = ("\n     A --kill round takes [kill.only] partitions instead, when that"
                 " names any." if KILL in round.stages else "")
        print("no partitions: name them after --sweep, or list them under [sweep] partitions"
              "\n     in %s%s" % (where, extra), file=sys.stderr)
        return 2

    if EMAIL in round.stages:
        email_user.check_audience(round.email)
    return run_round(round)


def main(argv=None) -> int:
    from sgpu.sweep import cli
    return cli.invoke(argv, command="run")
