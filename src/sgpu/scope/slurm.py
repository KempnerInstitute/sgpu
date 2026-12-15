import contextlib
import contextvars
import getpass
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .. import _epoch, _whole
from . import config, limits
from .errors import ScopeError, SlurmFailed, SlurmTimeout
from .jobstats import (
    MalformedSummary,
    decode_admin_comment,
    gpu_model_from_tres,
    gpu_sharing_from_tres,
    gpu_types_from_tres,
    gpus_from_tres,
)
from .units import alloc_of, timelimit_seconds

TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S"

SLURM_TIME_FORMAT = "standard"

STATE_GROUPS = {
    "completed": ("COMPLETED",),
    "failed": ("FAILED", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL"),
    "timeout": ("TIMEOUT", "DEADLINE"),
    "canceled": ("CANCELLED", "PREEMPTED", "REVOKED"),
}
STATE_NAMES = {**{group[0].lower(): name for name, group in STATE_GROUPS.items()},
               **{name: name for name in STATE_GROUPS}}
FINISHED_STATES = tuple(state for group in STATE_GROUPS.values() for state in group)
LIVE_STATES = ("running", "pending", "suspended", "requeued")

DEFAULT_STATE = config.DEFAULT_STATE

DEFAULT_LOOKBACK_DAYS = 30
DEFAULT_START = "now-%ddays" % DEFAULT_LOOKBACK_DAYS
DEFAULT_END = "now"


def states_for(spec: str | None) -> tuple[str, ...]:
    if spec in (None, "", "all"):
        return FINISHED_STATES
    chosen: list[str] = []
    for name in str(spec).split(","):
        name = name.strip().lower()
        if not name:
            continue
        if name in LIVE_STATES:
            raise ScopeError(
                "-t %s is not a finished state; use 'sgpu scope running' for live jobs"
                % name)
        if name not in STATE_NAMES:
            raise ScopeError(
                "unknown -t value %r: choose from %s, or 'all' (comma-separated)"
                % (name, ", ".join(sorted(STATE_GROUPS))))
        chosen.extend(state for state in STATE_GROUPS[STATE_NAMES[name]]
                      if state not in chosen)
    if not chosen:
        raise ScopeError("-t needs at least one state")
    return tuple(chosen)

JOBID_ARG_LIMIT = 16384
JOBS_PER_CHUNK = 200
NOTE_EVERY = 4096

FETCH_FIELDS = ("JobID,State,JobName,Elapsed,NNodes,AllocTRES,"
                "Start,End,JobIDRaw,Cluster,User,Account,Partition,QOS,"
                "Submit,Eligible,Timelimit,NodeList,AdminComment")

FETCH_FIELD_COUNT = FETCH_FIELDS.count(",") + 1

FETCH_DELIMITER = "\x1f"

FETCH_FORMAT = ("--delimiter=" + FETCH_DELIMITER, "-o", FETCH_FIELDS)

_FETCH_NAMES = tuple(FETCH_FIELDS.split(","))

_FETCH_FORMS = {
    "JobID": (re.compile(r"\d+(?:_(?:\d+|\[[^\]\s]+\]))?(?:\+\d+)?", re.ASCII), "a job ID"),
    "State": (re.compile(r"[A-Z][A-Z_]*(?: by \S+)?"), "a job state"),
    "Elapsed": (re.compile(r"(?:(?:\d+-)?\d+:\d\d:\d\d|INVALID)?", re.ASCII), "a duration"),
    "NNodes": (re.compile(r"\d*", re.ASCII), "a node count"),
    "AllocTRES": (re.compile(r"(?:[^=,\s]+=[^=,\s]+(?:,[^=,\s]+=[^=,\s]+)*)?"),
                  "a TRES list"),
    "JobIDRaw": (re.compile(r"\d+", re.ASCII), "a job ID"),
}

_FETCH_TIMES = ("Start", "End", "Submit", "Eligible")

_NO_TIME = ("", "Unknown", "None")

SLICE_SECONDS = 86400

STREAM_CHUNK = 25

UNFINISHED_STATES = ("PENDING", "RUNNING", "SUSPENDED", "REQUEUED")

LARGE_SELECTION = 5000


@dataclass(frozen=True)
class Hints:
    """What a tool tells its user to change when a Slurm command it runs does not answer.

    ``sacct_timeout`` and ``squeue_timeout`` follow a timeout of that command, and
    ``sacct_not_started`` an sacct that could not be started. An empty one adds no hint.
    """

    sacct_timeout: str = ""
    squeue_timeout: str = ""
    sacct_not_started: str = ""

    def after_timeout(self, command: str) -> str:
        return {"sacct": self.sacct_timeout, "squeue": self.squeue_timeout}.get(command, "")

    def after_start_failure(self, command: str) -> str:
        return self.sacct_not_started if command == "sacct" else ""


NO_HINTS = Hints()

_HINTS: contextvars.ContextVar[Hints] = contextvars.ContextVar("slurm_hints", default=NO_HINTS)


@contextlib.contextmanager
def hints_for(hints: Hints) -> Iterator[None]:
    """Within the block, a Slurm command in this thread that times out or cannot start ends
    its error with ``hints``, the calling tool's own advice; outside any block, with none."""
    token = _HINTS.set(hints)
    try:
        yield
    finally:
        _HINTS.reset(token)

SCOPE_HINTS = Hints(
    sacct_timeout=(
        "the selection likely spans too many jobs for\n"
        "sacct to return in time. Narrow it (in increasing order of help):\n"
        "  -N N             fewer jobs   - your most recent N (e.g. -N 50)\n"
        "  -D N             fewer days   - the last N days     (e.g. -D 3)\n"
        "  -S DATE -E DATE  a narrow explicit window (best), e.g.\n"
        "                   -S 2026-05-26 -E 2026-06-02\n"
        "Or raise/disable the cap with --timeout SECONDS (--timeout 0 disables it)."),
    squeue_timeout=(
        "the Slurm controller did not answer squeue in time, so\n"
        "no running job could be read. Try again later, or raise/disable the cap with\n"
        "--timeout SECONDS (--timeout 0 disables it)."),
    sacct_not_started=(
        "if the argument list is too long,\n"
        "narrow the selection with -N, -D, or -S/-E."),
)

CONFIGURED_LIMIT = "raise [defaults] timeout in scope.toml (0 removes the limit)."

CONFIGURED_HINTS = Hints(
    sacct_timeout="try again later, or " + CONFIGURED_LIMIT,
    squeue_timeout="the Slurm controller may be busy; try again later, or " + CONFIGURED_LIMIT,
)


@dataclass
class Selection:
    user: str | None
    jobids: list[str] = field(default_factory=list)
    account: str | None = None
    partition: str | None = None
    state: str = DEFAULT_STATE
    lastn: int | None = None
    days: int | None = None
    starttime: str | None = None
    endtime: str | None = None
    all_users: bool = False
    min_elapsed: int = 0

    def window(self) -> tuple[str, str]:
        return (self.starttime or DEFAULT_START, self.endtime or DEFAULT_END)


@dataclass
class JobRecord:
    jobid: str
    state: str
    name: str
    runtime: str
    nodes: str
    gpus: int
    stats: dict
    start: int | None
    end: int
    duration: int | None
    jobid_raw: str
    cluster: str
    user: str
    account: str = ""
    partition: str = ""
    qos: str = ""
    gpu_model: str = ""
    submitted: int | None = None
    eligible: int | None = None
    cpus: int = 0
    mem_bytes: int = 0
    timelimit: str = ""
    timelimit_s: int | None = None
    nodelist: str = ""
    gpu_types: tuple[str, ...] = ()
    gpu_sharing: tuple[str, ...] = ()
    gpus_by_node: dict[str, int] | None = None

    @property
    def queue_wait(self) -> int | None:
        if self.start is None or self.eligible is None:
            return None
        return max(self.start - self.eligible, 0)

    @property
    def unfinished(self) -> bool:
        return self.state.upper().startswith(UNFINISHED_STATES)


def default_user() -> str | None:
    user = os.environ.get("USER")
    if not user:
        try:
            user = getpass.getuser()
        except Exception:
            user = None
    return user


def format_window(start: str, end: str) -> str:
    def show(value):
        found = _epoch.read_time(value, TIMESTAMP_FORMAT) or _epoch.read_time(value, "%Y-%m-%d")
        return str(value) if found is None else time.strftime("%Y-%m-%d %H:%M", found)

    return "%s .. %s" % (show(start), show(end))


def days_to_window(days: int) -> tuple[str, str]:
    return day_slice(days, 0)


def day_slice(from_days: int, to_days: int) -> tuple[str, str]:
    now = time.time()
    return (time.strftime(TIMESTAMP_FORMAT, time.localtime(now - from_days * 86400)),
            time.strftime(TIMESTAMP_FORMAT, time.localtime(now - to_days * 86400)))


_RELATIVE = re.compile(r"^now(?:\s*-\s*(\d+)\s*(second|minute|hour|day|week)s?)?$",
                       re.I | re.ASCII)
_BARE_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$", re.ASCII)
_UNIT_SECONDS = {"second": 1, "minute": 60, "hour": 3600, "day": 86400, "week": 604800}


def as_timestamp(value: str | None, now: float | None = None) -> str | None:
    if not value:
        return None
    text = value.strip()
    if epoch(text) is not None:
        return text
    at = time.time() if now is None else now
    found = _RELATIVE.match(text)
    if found:
        if found.group(1):
            at -= int(found.group(1)) * _UNIT_SECONDS[found.group(2).lower()]
        return time.strftime(TIMESTAMP_FORMAT, time.localtime(at))
    found = _BARE_DATE.match(text)
    if found:
        return "%sT00:00:00" % text
    return None


def window_slices(start: str, end: str) -> list[tuple[str, str]]:
    first, last = epoch(start), epoch(end)
    if first is None or last is None:
        print("warn: cannot measure the window %s .. %s, so it goes to sacct in one query. "
              "slurmdbd does not answer a wide one." % (start, end), file=sys.stderr)
        return [(start, end)]
    if last <= first:
        return [(start, end)]
    def stamp(at: int) -> str:
        return time.strftime(TIMESTAMP_FORMAT, time.localtime(at))

    slices, at = [], first
    while at < last:
        nxt = min(at + SLICE_SECONDS, last)
        slices.append((stamp(at), stamp(nxt)))
        at = nxt
    return slices


def end_of_day(start: str) -> str | None:
    found = _epoch.read_time(start, TIMESTAMP_FORMAT) or _epoch.read_time(start, "%Y-%m-%d")
    if found is None:
        return None
    nxt = datetime(found.tm_year, found.tm_mon, found.tm_mday) + timedelta(days=1)
    return nxt.strftime(TIMESTAMP_FORMAT)


def epoch(value: str) -> int | None:
    """``value``, a time as sacct writes it, in epoch seconds; None for ``Unknown`` and for
    other text that :func:`sgpu._epoch.read_time` does not read in TIMESTAMP_FORMAT."""
    found = _epoch.read_time(value, TIMESTAMP_FORMAT)
    if found is None:
        return None
    try:
        return int(time.mktime(found))
    except (OverflowError, ValueError):
        return None


def query_jobid(jobid: str) -> str:
    return jobid.split("_", 1)[0] if "_[" in jobid else jobid


def chunk_jobids(ids: list[str], limit: int,
                 max_count: int | None = None) -> list[list[str]]:
    chunks: list[list[str]] = []
    current: list[str] = []
    joined = 0
    for jobid in ids:
        added = len(jobid) + (1 if current else 0)
        if current and (joined + added > limit
                        or (max_count is not None and len(current) >= max_count)):
            chunks.append(current)
            current, joined = [], 0
            added = len(jobid)
        current.append(jobid)
        joined += added
    if current:
        chunks.append(current)
    return chunks


def slurm_environment() -> dict[str, str]:
    """This process's environment, with SLURM_TIME_FORMAT set to the form TIMESTAMP_FORMAT reads.

    Slurm prints every timestamp as SLURM_TIME_FORMAT says, and an inherited value such as
    ``relative`` gives timestamps that no parser here can read.
    """
    return dict(os.environ, SLURM_TIME_FORMAT=SLURM_TIME_FORMAT)


def _hinted(hint: str) -> str:
    return "; " + hint if hint else "."


def run_capture(cmd: list[str], timeout: float | None, what: str,
                soft: bool = False) -> str | None:
    """``cmd``'s output, with every Slurm timestamp in TIMESTAMP_FORMAT whatever the caller set.

    A timeout or a failure to start ends its error with the hints of :func:`hints_for`.
    """
    command, hints = os.path.basename(cmd[0]), _HINTS.get()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 universal_newlines=True, start_new_session=True,
                                 env=slurm_environment())
    except FileNotFoundError:
        raise ScopeError("command not found: %s" % cmd[0])
    except OSError as exc:
        if soft:
            return None
        raise ScopeError("%s could not be started (%s)%s"
                         % (what, exc, _hinted(hints.after_start_failure(command))))
    try:
        out, err = proc.communicate(timeout=timeout if timeout and timeout > 0 else None)
    except subprocess.TimeoutExpired as expired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            proc.communicate(timeout=5)
        except Exception:
            pass
        if soft:
            return None
        raise SlurmTimeout("%s timed out after %gs%s"
                           % (what, expired.timeout, _hinted(hints.after_timeout(command))))
    if proc.returncode != 0:
        if soft:
            return None
        raise SlurmFailed("%s failed (exit %d): %s"
                          % (what, proc.returncode, (err or "").strip()))
    return out


_HOSTLIST: dict[str, tuple[str, ...]] = {}

_RANGE_GROUP = re.compile(r"^([^\[\]]*)\[([0-9,\-]+)\]([^\[\]]*)$")


def _split_hosts(text: str) -> list[str]:
    parts, depth, current = [], 0, []
    for char in text:
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
        if char == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    parts.append("".join(current))
    return [p for p in parts if p]


def _expand_ranges(text: str) -> tuple[str, ...] | None:
    hosts: list[str] = []
    for entry in _split_hosts(text):
        if "[" not in entry:
            hosts.append(entry)
            continue
        match = _RANGE_GROUP.match(entry)
        if match is None:
            return None
        prefix, body, suffix = match.groups()
        for item in body.split(","):
            low, dash, high = item.partition("-")
            if not _whole.is_digits(low) or (dash and not _whole.is_digits(high)):
                return None
            if not dash:
                hosts.append(prefix + low + suffix)
                continue
            start, end = int(low), int(high)
            if end < start:
                return None
            hosts.extend(prefix + str(n).zfill(len(low)) + suffix
                         for n in range(start, end + 1))
    return tuple(hosts)


def hostlist(text: str) -> tuple[str, ...] | None:
    """The hosts that a Slurm hostlist such as ``gpu[01-04,07]`` names, expanded without asking
    Slurm, or None for a form that only ``scontrol show hostnames`` expands."""
    return _expand_ranges(text)


def expand_nodelist(nodelist: str, timeout: float | None = None) -> tuple[str, ...]:
    text = (nodelist or "").strip()
    if not text or text in ("(null)", "None", "n/a"):
        return ()
    if "[" not in text:
        return tuple(part for part in text.split(",") if part)
    if text in _HOSTLIST:
        return _HOSTLIST[text]
    parsed = _expand_ranges(text)
    if parsed is not None:
        _HOSTLIST[text] = parsed
        return parsed
    out = run_capture(["scontrol", "show", "hostnames", text], timeout,
                      "scontrol show hostnames", soft=True)
    hosts = tuple((out or "").split())
    if hosts:
        _HOSTLIST[text] = hosts
    return hosts


def _window_filters(selection: Selection, start: str, end: str) -> list[str]:
    cmd = ["sacct", "-X", "-S", start, "-E", end]
    cmd += ["-a"] if selection.all_users else ["-u", selection.user]
    if selection.account:
        cmd += ["-A", selection.account]
    if selection.partition:
        cmd += ["-r", selection.partition]
    cmd += ["-s", ",".join(states_for(selection.state))]
    return cmd


_FLOOR_TALLY = {"kept": 0, "dropped": 0}


def reset_floor_tally() -> None:
    _FLOOR_TALLY["kept"] = _FLOOR_TALLY["dropped"] = 0


def note_floor(kept: bool) -> None:
    _FLOOR_TALLY["kept" if kept else "dropped"] += 1


def floor_tally() -> tuple[int, int]:
    return _FLOOR_TALLY["kept"], _FLOOR_TALLY["dropped"]


def passes_floor(seconds: int | None, floor: int) -> bool:
    kept = floor <= 0 or seconds is None or seconds >= floor
    note_floor(kept)
    return kept


def _select_cmd(selection: Selection, start: str, end: str) -> list[str]:
    return _window_filters(selection, start, end) + [
        "--noheader", "-P", "-o", "JobID,State,ElapsedRaw"]


def _window_fetch_cmd(selection: Selection, start: str, end: str) -> list[str]:
    return _window_filters(selection, start, end) + [
        "--noheader", "-P", "--units=G", *FETCH_FORMAT]


def _query_ids(selection: Selection, start: str, end: str,
               timeout: float | None) -> list[str]:
    out = run_capture(_select_cmd(selection, start, end), timeout, "sacct query")
    ids = []
    floor = selection.min_elapsed
    for line in out.splitlines():
        parts = line.split("|", 2)
        if len(parts) < 2 or parts[1].upper().startswith(UNFINISHED_STATES):
            continue
        elapsed: int | None = None
        if len(parts) == 3:
            try:
                elapsed = int(parts[2].strip())
            except ValueError:
                elapsed = None
        if not passes_floor(elapsed, floor):
            continue
        ids.append(parts[0])
    return ids


def _query_lastn(selection: Selection, timeout: float | None) -> list[str]:
    ids: list[str] = []
    seen = set()
    for day in range(DEFAULT_LOOKBACK_DAYS):
        start, end = day_slice(day + 1, day)
        try:
            found = _query_ids(selection, start, end, timeout)
        except ScopeError:
            if not ids:
                raise
            break
        ids[:0] = [jid for jid in found if jid not in seen]
        seen.update(found)
        selection.starttime = start
        selection.endtime = selection.endtime or end
        if len(ids) >= selection.lastn:
            break
    return ids


def describe_window(selection: Selection) -> str:
    if selection.days is not None:
        desc = "last %d day%s" % (selection.days, "s" if selection.days != 1 else "")
    else:
        desc = format_window(*selection.window())
    if selection.state != "all":
        desc += ", %s" % selection.state
    return desc


def select_jobs(selection: Selection, timeout: float | None) -> tuple[list[str], str]:
    if selection.jobids:
        return list(selection.jobids), "%d job ID(s)" % len(selection.jobids)

    narrowings = _narrowings(selection)

    if selection.lastn is not None and not selection.starttime and not selection.endtime:
        ids = _query_lastn(selection, timeout)
    else:
        ids = _query_ids(selection, *selection.window(), timeout=timeout)

    if selection.lastn is not None:
        ids = ids[-selection.lastn:]
        desc = "last %d job%s" % (selection.lastn,
                                  "s" if selection.lastn != 1 else "")
        if selection.state != "all":
            desc += ", %s" % selection.state
    else:
        desc = describe_window(selection)
    _note_if_broad(ids, narrowings)
    return ids, desc


def _narrowings(selection: Selection) -> list[str]:
    if selection.lastn is not None:
        return ["a smaller -N"]
    offers = []
    if not selection.partition:
        offers.append("-p PARTITION")
    if selection.days is None and not (selection.starttime or selection.endtime):
        offers.append("-D 1 for a single day")
    elif (selection.days or 0) > 1 or selection.starttime or selection.endtime:
        offers.append("a shorter window")
    offers.append("-N to take only the newest N")
    return offers


def _note_if_broad(ids: list[str], narrowings: list[str]) -> None:
    if len(ids) < LARGE_SELECTION:
        return
    print("note: %d jobs is a broad selection; all of them stay in memory until the"
          " run ends, so this will be slow.%s"
          % (len(ids), " Narrow it with %s." % _joined(narrowings) if narrowings else ""),
          file=sys.stderr)


def _joined(items: list[str]) -> str:
    if len(items) < 2:
        return "".join(items)
    return "%s or %s" % (", ".join(items[:-1]), items[-1])


def _unreadable(parts: list[str]) -> str | None:
    """Why a line of sacct's FETCH_FIELDS answer, split at FETCH_DELIMITER, is not a record, or
    None when it is one."""
    jobid = parts[0] if _FETCH_FORMS["JobID"][0].fullmatch(parts[0]) else ""
    which = "the sacct record of job %s" % jobid if jobid else "a line of sacct's answer"
    if len(parts) != FETCH_FIELD_COUNT:
        return "%s has %d fields, not %d" % (which, len(parts), FETCH_FIELD_COUNT)
    fields = dict(zip(_FETCH_NAMES, parts))
    for name, (form, what) in _FETCH_FORMS.items():
        if not form.fullmatch(fields[name]):
            return "%s: %s is not %s" % (which, name, what)
    for name in _FETCH_TIMES:
        if fields[name] not in _NO_TIME and epoch(fields[name]) is None:
            return "%s: %s is not a time" % (which, name)
    return None


def unreadable_note(problems: list[str]) -> str:
    """``problems`` from :func:`_parse_fetch_lines` in one line: how many, and the first few."""
    shown = "; ".join(problems[:3])
    if len(problems) > 3:
        shown += "; and %d more" % (len(problems) - 3)
    return "%d sacct record(s) could not be read and are left out: %s" % (len(problems), shown)


def note_unreadable(problems: list[str]) -> None:
    if problems:
        print("note: %s" % unreadable_note(problems), file=sys.stderr)


def _summary_of(jobid: str, admin_comment: str) -> dict:
    """The job's jobstats summary; a malformed one is left out, with a note that names the job."""
    try:
        return decode_admin_comment(admin_comment)
    except MalformedSummary as exc:
        print("note: job %s: its jobstats summary is left out, because %s" % (jobid, exc),
              file=sys.stderr)
        return {}


def _fetch_records(out: str) -> tuple[list[JobRecord], list[str]]:
    """Each record of sacct's FETCH_FIELDS answer in output order, and why each other line is
    not one.

    sacct escapes nothing, so a job name or admin comment that holds the field delimiter moves
    every field after it. sacct's default ``|`` is common in both, so FETCH_FORMAT asks for
    FETCH_DELIMITER, the ASCII unit separator. A line whose field count or field forms are not
    the ones FETCH_FIELDS asks for is still refused whole rather than read with its fields
    moved. Only a newline ends a line, since a job name may hold other line breaks.
    """
    records = []
    problems = []
    for line in out.split("\n"):
        if not line.strip():
            continue
        parts = line.split(FETCH_DELIMITER)
        problem = _unreadable(parts)
        if problem:
            problems.append(problem)
            continue
        (jobid, state, name, elapsed, nnodes, alloc_tres,
         start, end, jobid_raw, cluster, user, account, partition, qos,
         submit, eligible, timelimit, nodelist, admin) = parts
        start_epoch = epoch(start)
        end_epoch = epoch(end) or int(time.time())
        alloc = alloc_of(alloc_tres)
        records.append(JobRecord(
            jobid=jobid,
            state=(state.split() or ["?"])[0],
            name=name or "?",
            runtime=elapsed or "-",
            nodes=nnodes or "-",
            gpus=gpus_from_tres(alloc_tres),
            stats=_summary_of(jobid, admin),
            start=start_epoch,
            end=end_epoch,
            duration=(max(end_epoch - start_epoch, 1) if start_epoch else None),
            jobid_raw=jobid_raw,
            cluster=cluster,
            user=user or "?",
            account=account,
            partition=partition,
            qos=qos,
            gpu_model=gpu_model_from_tres(alloc_tres),
            gpu_types=gpu_types_from_tres(alloc_tres),
            gpu_sharing=gpu_sharing_from_tres(alloc_tres),
            submitted=epoch(submit),
            eligible=epoch(eligible),
            cpus=alloc.cpus,
            mem_bytes=alloc.mem_bytes,
            timelimit=timelimit,
            timelimit_s=timelimit_seconds(timelimit),
            nodelist=nodelist,
        ))
    return records, problems


def _parse_fetch_lines(out: str, records: dict[str, JobRecord]) -> list[str]:
    """Add readable records by JobID, replacing earlier records, and return the problems."""
    found, problems = _fetch_records(out)
    for record in found:
        records[record.jobid] = record
    return problems


def _when(record: JobRecord) -> int:
    return record.start or record.submitted or 0


def note_other_jobs(starts: dict[str, list[int]]) -> None:
    for jobid, values in starts.items():
        if len(values) <= 1:
            continue
        kept, others = values[0], sorted(values[1:], reverse=True)
        count = len(others)
        shown = ", ".join(_epoch.formatted("%Y-%m-%d %H:%M %Z", start)
                          if start else "start unknown" for start in others)
        if others[0]:
            shown = "started " + shown
        commands = ["  sgpu scope %s --start %s"
                    % (jobid, _epoch.formatted("%Y-%m-%dT%H:%M:%SZ", start, utc=True))
                    for start in others if start]
        see = ("; see %s with" % ("them" if len(commands) > 1 else "it")) if commands else ""
        print("note: job ID %s also names %d %s job%s (%s)%s"
              % (jobid, count, "older" if all(start < kept for start in others) else "other",
                 "s" if count > 1 else "", shown, see),
              file=sys.stderr)
        for command in commands:
            print(command, file=sys.stderr)


def check_start(starts: dict[str, list[int]], bound: int) -> None:
    for jobid, values in starts.items():
        if values[0] > bound:
            shown = ", ".join(_epoch.formatted("%Y-%m-%dT%H:%M:%SZ", start, utc=True)
                              if start else "0" for start in sorted(values, reverse=True))
            raise ScopeError(
                "job ID %s has no job started at or before %s; --start takes one of: %s"
                % (jobid, _epoch.formatted("%Y-%m-%dT%H:%M:%SZ", bound, utc=True)
                   if bound else "0", shown))


def fetch_window(selection: Selection, timeout: float | None,
                 ) -> Iterator[tuple[list[str], dict[str, JobRecord]]]:
    slices = window_slices(*selection.window())
    if len(slices) > 1:
        print("note: querying %d day-slices of the window, one sacct call each"
              % len(slices), file=sys.stderr)
    seen: set = set()
    limit = limits.current()
    if slices:
        limit.window_end = slices[-1][1]
    for index, (start, end) in enumerate(slices):
        limit.current_slice = start
        if limit.expired():
            limit.unread_slices = len(slices) - index
            limit.mark_resume()
            return
        if len(slices) > 1:
            limits.progress().update(phase="reading Slurm, day %d of %d"
                                     % (index + 1, len(slices)))
        out = run_capture(_window_fetch_cmd(selection, start, end), timeout,
                          "sacct query", soft=True)
        if out is None:
            print("note: no data for %s; that span is missing from this report."
                  " Narrow the window or raise --timeout to include it."
                  % format_window(start, end), file=sys.stderr)
            continue
        found: dict[str, JobRecord] = {}
        note_unreadable(_parse_fetch_lines(out, found))
        ids = [jid for jid, record in found.items()
               if jid not in seen and not record.unfinished
               and passes_floor(record.duration or 0, selection.min_elapsed)]
        if not ids:
            continue
        seen.update(ids)
        for at in range(0, len(ids), STREAM_CHUNK):
            batch = ids[at:at + STREAM_CHUNK]
            yield batch, {jid: found[jid] for jid in batch}


def fetch_chunks(jobids: list[str], timeout: float | None,
                 bound: int | None = None, starts: dict[str, list[int]] | None = None,
                 ) -> Iterator[tuple[list[str], dict[str, JobRecord]]]:
    if not jobids:
        return

    query_ids, seen = [], set()
    for jobid in jobids:
        base = query_jobid(jobid)
        if base not in seen:
            seen.add(base)
            query_ids.append(base)

    chunks = chunk_jobids(query_ids, JOBID_ARG_LIMIT, JOBS_PER_CHUNK)
    if len(chunks) > 1:
        print("note: %d jobs selected; fetching sacct data in %d batches"
              % (len(query_ids), len(chunks)), file=sys.stderr)
    records: dict[str, JobRecord] = {}
    queried: set = set()
    pos, done = 0, 0
    limit = limits.current()
    for i, chunk in enumerate(chunks, 1):
        if limit.expired():
            limit.leave_out(len(jobids) - pos)
            return
        if len(chunks) > 1:
            limits.progress().update(phase="reading Slurm, batch %d of %d" % (i, len(chunks)))
        out = run_capture(
            ["sacct", "-j", ",".join(chunk), "-D", "-X", "-P", "-n", "--units=G", *FETCH_FORMAT],
            timeout, "sacct query")
        found, problems = _fetch_records(out)
        note_unreadable(problems)
        grouped: dict[str, list[JobRecord]] = {}
        for record in found:
            grouped.setdefault(record.jobid, []).append(record)
        for jobid, group in grouped.items():
            ordered = sorted(reversed(group), key=_when, reverse=True)
            kept = next((record for record in ordered
                         if bound is None or _when(record) <= bound), ordered[0])
            records[jobid] = kept
            if starts is not None:
                starts[jobid] = [_when(kept)] + [_when(record) for record in ordered
                                                 if record is not kept]
        queried.update(chunk)
        done += len(chunk)
        if len(chunks) > 1 and (done // NOTE_EVERY > (done - len(chunk)) // NOTE_EVERY
                                or i == len(chunks)):
            print("note: batch %d/%d done (%d/%d jobs)"
                  % (i, len(chunks), done, len(query_ids)), file=sys.stderr)
        ready: list[str] = []
        while pos < len(jobids) and query_jobid(jobids[pos]) in queried:
            requested = jobids[pos]
            base = query_jobid(requested)
            if requested not in records and base in records:
                records[requested] = records[base]
            ready.append(requested)
            pos += 1
        yield ready, records


def fetch(jobids: list[str], timeout: float | None, bound: int | None = None,
          starts: dict[str, list[int]] | None = None) -> dict[str, JobRecord]:
    records: dict[str, JobRecord] = {}
    for _ready, chunk_records in fetch_chunks(jobids, timeout, bound=bound, starts=starts):
        records = chunk_records
    return records
