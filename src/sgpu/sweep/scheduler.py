"""Current Slurm state of the jobs a round is about to cancel, and the cancellation itself.

Every call is an argument list with a timeout. Job state is read with ``squeue --json`` so that
no field a job owner controls, such as the job name, can be mistaken for another field.
"""

import dataclasses
import json
import re
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from . import exits
from .vocabulary import ATTEMPTED, CONFIRMED, FAILED

RUNNING = "RUNNING"

CANCELLED = "CANCELLED"

NO_VALUE = 0xFFFFFFFE

TIMEOUT = 60.0

CONFIRM_ATTEMPTS = 5

CONFIRM_PAUSE = 2.0

_JOBID = re.compile(r"^[0-9]+(_[0-9]+)?$")

_TARGET = re.compile(r"^[0-9]+(_[0-9]+)?$")

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@+-]*$")

_GPUS = re.compile(r"(?:^|,)gres/gpu=([0-9]+)(?:,|$)")
_CPUS = re.compile(r"(?:^|,)cpu=([0-9]+)(?:,|$)")

UNASKED = "squeue could not be asked"

UNREAD = "squeue's answer could not be read: %s"


class Malformed(ValueError):
    """A field of an squeue entry that cannot be read: a number that is neither a whole number
    nor unset, a number whose ``set`` or ``infinite`` is not true or false, or a state that is
    not a list of state names."""


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _integer(entry: Mapping[str, Any], field: str) -> int | None:
    """The numeric field ``field`` of an squeue entry, or None when Slurm leaves it unset.

    Unset is an absent or null field, ``set`` false, ``infinite`` true, or a value of
    :data:`NO_VALUE` or more. Any other value must be a JSON integer of 0 or more: a fraction,
    an infinity, NaN, text, a bool or a negative number raises :class:`Malformed`, since
    reading it as a nearby whole number could name another job, another run of it or another
    allocation. In the object form, ``set`` and ``infinite`` must be true or false and
    ``number`` a JSON integer, set or not, so that the text "false" never reads as set.
    """
    raw = entry.get(field)
    if raw is None:
        return None
    value = raw
    if isinstance(raw, Mapping):
        given, endless = raw.get("set", False), raw.get("infinite", False)
        if not isinstance(given, bool) or not isinstance(endless, bool):
            raise Malformed("%s as %s, whose set or infinite is not true or false"
                            % (field, json.dumps(raw)))
        value = raw.get("number")
        if not given or endless:
            if "number" in raw and not _whole(value):
                raise Malformed("%s as %s, which is not a whole number"
                                % (field, json.dumps(raw)))
            return None
    if not _whole(value) or value < 0:
        raise Malformed("%s as %s, which is not a whole number" % (field, json.dumps(raw)))
    return None if value >= NO_VALUE else value


def _states(value: Any) -> tuple[str, ...]:
    """``job_state``: a list of state names, or one name; no state when it is absent or empty.

    Any other value, or a list member that is not a name, such as null, a number or "",
    raises :class:`Malformed`, since leaving that member out could read a job that is
    changing state as RUNNING alone.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        return (value.upper(),) if value else ()
    if isinstance(value, list) and all(isinstance(item, str) and item for item in value):
        return tuple(item.upper() for item in value)
    raise Malformed("job_state as %s, which is not a list of states" % json.dumps(value))


def _details(value: Any) -> tuple[str, ...]:
    """``gres_detail``: one string per allocated node, empty for a node without GRES.

    Anything else is no detail at all, so a format this does not know is never misread.
    """
    if not isinstance(value, list):
        return ()
    if not all(item is None or isinstance(item, str) for item in value):
        return ()
    return tuple(str(item or "") for item in value)


@dataclasses.dataclass(frozen=True)
class JobNow:
    """One job as slurmctld reports it now."""

    jobid: str
    states: tuple[str, ...] = ()
    user: str = ""
    account: str = ""
    partition: str = ""
    start: int | None = None
    nodes: int = 0
    nodelist: str = ""
    gpus: int = 0
    array_job_id: int | None = 0
    array_task_id: int | None = None
    het_job_id: int = 0
    gres_detail: tuple[str, ...] = ()
    cpus: int = 0

    @property
    def running(self) -> bool:
        """RUNNING and nothing else: any further state flag means the job is changing state."""
        return self.states == (RUNNING,)

    @property
    def heterogeneous(self) -> bool:
        return self.het_job_id != 0

    @property
    def array_problem(self) -> str:
        """Why Slurm's account of the job's array membership names no single job, or "".

        squeue reports a plain job as array 0 with no element index, and an element of an array
        as the array's id with the element's index. Anything else is incomplete or inconsistent,
        and the bare array id it could fall back to cancels every element of the array.
        """
        if self.array_job_id is None:
            return "squeue did not say whether the job is an element of a job array"
        if self.array_job_id and self.array_task_id is None:
            return ("squeue names job array %d but not the element's index, and the bare array "
                    "id would cancel every element of the array" % self.array_job_id)
        if not self.array_job_id and self.array_task_id is not None:
            return ("squeue gives the element index %d but no job array, so the job's identity "
                    "is inconsistent" % self.array_task_id)
        return ""

    @property
    def target(self) -> str:
        """The scancel argument that names this job and no other, or "" when there is none.

        A running array element is canceled as ``<array id>_<index>``: the bare array id
        would cancel every element of the array. A job whose array membership is incomplete or
        inconsistent (see :attr:`array_problem`) has no target.
        """
        if self.array_job_id and self.array_task_id is not None:
            return "%d_%d" % (self.array_job_id, self.array_task_id)
        if self.array_job_id == 0 and self.array_task_id is None:
            return self.jobid
        return ""

    def other_run(self, now: "JobNow") -> str:
        """Why ``now`` is not this run of this job, or "" when it is.

        A run is its job id, its start time and its exact scancel target, with the heterogeneous
        job it is a component of. A requeue keeps the job id and starts the job again, and Slurm
        can give a job id that is free again to an unrelated job. A run whose start time is not
        known cannot be told apart from a later one.
        """
        if (now.jobid, now.target, now.het_job_id) != (self.jobid, self.target, self.het_job_id):
            return "Slurm now gives job id %s to %s, not to %s" % (
                self.jobid, _named(now), _named(self))
        if self.start is None:
            return ("the run of job %s that was asked about has no known start time, so Slurm's "
                    "answer cannot be shown to be about that run" % self.jobid)
        if now.start != self.start:
            return ("Slurm shows another run of job %s now, started at %s, not the run started "
                    "at %s" % (self.jobid, now.start, self.start))
        return ""


def _named(job: JobNow) -> str:
    name = job.target or "job %s, which has no single scancel target" % job.jobid
    if job.het_job_id:
        return "%s in heterogeneous job %d" % (name, job.het_job_id)
    return name


def job_from(entry: Mapping[str, Any]) -> JobNow | None:
    """The job an squeue entry describes, or None when it names no valid job id.

    Raises :class:`Malformed` when its start time, node count, array id, element index or
    heterogeneous job id is neither a whole number nor unset (see :func:`_integer`), or its
    state is not a list of state names (see :func:`_states`).
    """
    try:
        jobid = _integer(entry, "job_id")
    except Malformed:
        return None
    if jobid is None or jobid <= 0:
        return None
    gpus = _GPUS.search(str(entry.get("tres_alloc_str") or ""))
    cpus = _CPUS.search(str(entry.get("tres_alloc_str") or ""))
    return JobNow(
        jobid=str(jobid),
        states=_states(entry.get("job_state")),
        user=str(entry.get("user_name") or ""),
        account=str(entry.get("account") or ""),
        partition=str(entry.get("partition") or ""),
        start=_integer(entry, "start_time"),
        nodes=_integer(entry, "node_count") or 0,
        nodelist=str(entry.get("nodes") or ""),
        gpus=int(gpus.group(1)) if gpus else 0,
        array_job_id=_integer(entry, "array_job_id"),
        array_task_id=_integer(entry, "array_task_id"),
        het_job_id=_integer(entry, "het_job_id") or 0,
        gres_detail=_details(entry.get("gres_detail")),
        cpus=int(cpus.group(1)) if cpus else 0,
    )


@dataclasses.dataclass(frozen=True)
class Cancelled:
    """What one cancellation attempt established.

    ``outcome`` is ``confirmed`` when Slurm showed the run that was asked about CANCELLED, or
    no longer listed the job, after scancel accepted the request or may have; ``attempted`` when
    scancel accepted it, or did not answer in time or was stopped before it answered (see
    :func:`exits.stopped`) and so may have, but Slurm did not show that, or showed another run
    under the job id; and ``failed`` when scancel could not be started or refused.
    """

    outcome: str
    detail: str


class Scheduler:
    """squeue and scancel for the kill stage.

    Without ``run``, every call goes through ``subprocess.run`` as it is when the call is made,
    never as it was when this module was imported, so whatever replaces it, such as the test
    suite's guard against real Slurm commands, sees the call.
    """

    def __init__(self, run: Callable[..., Any] | None = None, timeout: float = TIMEOUT,
                 sleep: Callable[[float], None] = time.sleep,
                 attempts: int = CONFIRM_ATTEMPTS, pause: float = CONFIRM_PAUSE) -> None:
        self._run = run
        self.timeout = timeout
        self._sleep = sleep
        self.attempts = max(1, attempts)
        self.pause = pause

    def _call(self, argv: list[str]) -> Any:
        run: Callable[..., Any] = self._run if self._run is not None else subprocess.run
        return run(argv, capture_output=True, text=True, timeout=self.timeout)

    def jobs(self, jobids: Iterable[str]) -> dict[str, JobNow] | None:
        """Live jobs among ``jobids``, keyed as asked. None when Slurm could not be asked or
        its answer could not be read (see :meth:`answer`).

        A job id is either a raw id or ``<array id>_<index>`` for one element of an array.
        """
        return self.answer(jobids)[0]

    def answer(self, jobids: Iterable[str]) -> tuple[dict[str, JobNow] | None, str]:
        """:meth:`jobs`, with why its answer is None, or "" when it is not.

        An entry that is not an object, names no valid job id or gives a field that cannot be
        read (see :func:`job_from`), or an entry of an asked job that gives it no state, makes
        the whole answer unreadable: it may be the asked job, so leaving it out would read as
        Slurm no longer listing that job.
        """
        wanted = sorted({str(j) for j in jobids if _JOBID.match(str(j))},
                        key=lambda j: tuple(int(part) for part in j.split("_")))
        if not wanted:
            return {}, ""
        try:
            proc = self._call(["squeue", "--json", "--jobs=" + ",".join(wanted)])
        except (OSError, subprocess.SubprocessError):
            return None, UNASKED
        if proc.returncode != 0:
            return ({}, "") if "Invalid job id" in (proc.stderr or "") else (None, UNASKED)
        try:
            payload = json.loads(proc.stdout or "")
        except ValueError:
            return None, UNREAD % "it is not JSON"
        entries = payload.get("jobs") if isinstance(payload, Mapping) else None
        if not isinstance(entries, list):
            return None, UNREAD % "it has no list of jobs"
        found: dict[str, JobNow] = {}
        for number, entry in enumerate(entries, 1):
            if not isinstance(entry, Mapping):
                return None, UNREAD % ("entry %d is not an object" % number)
            try:
                job = job_from(entry)
            except Malformed as exc:
                return None, UNREAD % ("entry %d gives %s" % (number, exc))
            if job is None:
                return None, UNREAD % ("entry %d names no valid job id" % number)
            keys = {job.jobid, job.target} & set(wanted)
            if keys and not job.states:
                return None, UNREAD % ("it gives job %s no state" % job.jobid)
            for key in keys:
                found[key] = job
        return found, ""

    def cancel_argv(self, job: JobNow) -> list[str] | None:
        """scancel restricted by every filter the decision was made under, or None."""
        if not _TARGET.match(job.target):
            return None
        filters = [("--partition", job.partition), ("--user", job.user)]
        if job.account:
            filters.append(("--account", job.account))
        if any(not _NAME.match(value) for _flag, value in filters):
            return None
        return (["scancel", "--state=" + RUNNING]
                + ["%s=%s" % pair for pair in filters] + [job.target])

    def cancel(self, job: JobNow) -> Cancelled:
        argv = self.cancel_argv(job)
        if argv is None:
            return Cancelled(FAILED, "refused to build a scancel command for job %s: %s"
                             % (job.jobid, job.array_problem or "its target or a filter value "
                                "is not a plain Slurm name"))
        try:
            proc = self._call(argv)
        except subprocess.TimeoutExpired:
            return self.confirm(job, "scancel %s did not answer within %gs, so Slurm may have "
                                     "accepted it" % (job.target, self.timeout))
        except (OSError, subprocess.SubprocessError) as exc:
            return Cancelled(FAILED, "scancel could not be run: %s" % exc)
        how = exits.stopped(proc.returncode)
        if how:
            return self.confirm(job, "scancel %s %s, so Slurm may have accepted it"
                                % (job.target, how))
        if proc.returncode != 0:
            said = " ".join((proc.stderr or proc.stdout or "").split())
            return Cancelled(FAILED, said or "scancel exited %d" % proc.returncode)
        return self.confirm(job)

    def confirm(self, job: JobNow, sent: str = "") -> Cancelled:
        """Wait, a bounded number of times, for Slurm to show this run of the job canceled or
        the job gone.

        Any other state, such as PENDING after a requeue, is not a confirmed cancellation. Nor
        is any state of another run under the job id (see :meth:`JobNow.other_run`): once Slurm
        shows one, the wait ends and the outcome stays unknown. ``sent`` says how the request
        ended when scancel did not exit 0.
        """
        seen = ""
        for attempt in range(self.attempts):
            if attempt:
                self._sleep(self.pause)
            now, problem = self.answer([job.jobid])
            if now is None:
                seen = problem
                continue
            current = now.get(job.jobid)
            if current is None:
                return Cancelled(CONFIRMED, "canceled %s; Slurm no longer lists it" % job.target)
            other = job.other_run(current)
            if other:
                return Cancelled(ATTEMPTED, "%s, but %s, so whether that run was canceled is "
                                            "not known"
                                 % (sent or "scancel %s exited 0" % job.target, other))
            if CANCELLED in current.states:
                return Cancelled(CONFIRMED, "canceled %s; now %s"
                                 % (job.target, "+".join(current.states)))
            seen = "now %s" % ("+".join(current.states) or "in no known state")
        return Cancelled(ATTEMPTED, "%s, but Slurm did not show the job canceled (%s)"
                         % (sent or "scancel %s exited 0" % job.target, seen))
