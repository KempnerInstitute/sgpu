import re
import sys
import time
from typing import NamedTuple

from sgpu import _whole
from sgpu._epoch import read_time
from sgpu.scope.errors import ScopeError
from sgpu.scope.slurm import run_capture

_FIELD = re.compile(r"(\w+)=(\S*)")


def _fields(line: str) -> dict[str, str]:
    """The first value of each key on a ``scontrol -o`` line.

    scontrol escapes nothing, and it prints the free text of a node's Reason, Comment and Extra,
    and of a reservation's Comment, after every field read here, so a ``Key=`` inside that text
    never replaces the field itself.
    """
    fields: dict[str, str] = {}
    for key, value in _FIELD.findall(line):
        fields.setdefault(key, value)
    return fields


_OUT_OF_SERVICE = ("DOWN", "DRAIN", "FAIL", "INVAL")

_BAD_NOW = _OUT_OF_SERVICE + ("DRNG", "UNK", "NO_RESPOND", "MAINT", "BOOT", "REBOOT",
                              "POWER_DOWN", "POWERING_DOWN")

_BAD_SUFFIX = tuple("*$@^!%")

_BAD_FLAGS = frozenset((
    "DOWN", "DRAIN", "DRAINING", "DRAINED", "FAIL", "FAILING", "NOT_RESPONDING", "MAINT",
    "MAINTENANCE", "POWER_DOWN", "POWERING_DOWN", "REBOOT_REQUESTED", "REBOOT_ISSUED",
    "INVALID_REG", "UNKNOWN", "ERROR"))

_FLAG_SUFFIXES = "*~#!%$@^-"

SINFO_STATES = frozenset((
    "ALLOC", "ALLOCATED", "BLOCKED", "BOOT", "COMP", "COMPLETING", "DOWN", "DRAIN", "DRAINED",
    "DRAINING", "DRNG", "FAIL", "FAILG", "FAILING", "FUTR", "FUTURE", "IDLE", "INVAL", "MAINT",
    "MIX", "MIXED", "NO_RESPOND", "PLANNED", "PLND", "POWER_DOWN", "POWERED_DOWN",
    "POWERING_DOWN", "POWERING_UP", "REBOOT", "REBOOT_ISSUED", "REBOOT_REQUESTED", "RESERVED",
    "RESV", "UNK", "UNKNOWN"))

NODE_STATE_WORDS = frozenset((
    "ALLOCATED", "BLOCKED", "CLOUD", "COMPLETING", "DOWN", "DRAIN", "DRAINED", "DRAINING",
    "DYNAMIC", "DYNAMIC_FUTURE", "DYNAMIC_NORM", "ERROR", "EXTERNAL", "FAIL", "FAILING",
    "FUTURE", "IDLE", "INVALID_REG", "MAINT", "MAINTENANCE", "MIXED", "NOT_RESPONDING",
    "PLANNED", "POWER_DOWN", "POWERED_DOWN", "POWERING_DOWN", "POWERING_UP", "REBOOT_ISSUED",
    "REBOOT_REQUESTED", "RESERVED", "UNKNOWN"))


def _base(word: str, suffixes: str = _FLAG_SUFFIXES) -> str:
    """``word`` without the one flag character Slurm may append to a state, such as ``*``."""
    return word[:-1] if word[-1:] and word[-1:] in suffixes else word


def known_state(state: str) -> bool:
    """Whether a state from ``sinfo`` ``%t`` or ``%T`` is one of :data:`SINFO_STATES`, in
    either case, with at most one flag character after it (``+`` included, as in ``alloc+``)."""
    return _base(state.strip().upper(), _FLAG_SUFFIXES + "+") in SINFO_STATES


def _epoch(text: str) -> int | None:
    found = read_time(text, "%Y-%m-%dT%H:%M:%S")
    return None if found is None else int(time.mktime(found))


def _stamp(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(epoch))


NO_RESERVATIONS = "No reservations in the system"


def parse_reservations(text: str) -> list[dict] | None:
    """MAINT reservations only, or None when the answer cannot be read. ``end`` is None when
    Slurm gives none, meaning still in force.

    Every line must be a reservation record or Slurm's ``No reservations in the system``, and
    an answer with neither cannot be read. A record without ``Flags`` does not show whether it
    is a maintenance window, and a MAINT one without a readable ``StartTime`` does not show when
    it begins, so either makes the answer unreadable rather than being left out of it.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    out = []
    for line in lines:
        if line == NO_RESERVATIONS:
            continue
        fields = _fields(line)
        if not fields.get("ReservationName") or "Flags" not in fields:
            return None
        if "MAINT" not in fields["Flags"].split(","):
            continue
        start = _epoch(fields.get("StartTime", ""))
        if start is None:
            return None
        out.append({"name": fields["ReservationName"], "start": start,
                    "end": _epoch(fields.get("EndTime", ""))})
    return out


def parse_events(text: str, nodes, since: int) -> list[str] | None:
    """Nodes that went out of service at or after ``since``, or None when the answer cannot be
    read. Events that began earlier are ignored.

    Each line of ``sacctmgr -n -P show event format=NodeName,Start,End,State`` is one record. A
    record of the cluster itself names no node, and a record of a node not among ``nodes`` is
    not about them, so both are left out. A record of a node among ``nodes`` must have the four
    fields, a ``Start`` that is a date and a ``State`` that :func:`known_state` knows, as
    sacctmgr prints the node's state in the form sinfo does: without them it does not show
    whether or when that node went out of service, so it makes the answer unreadable rather
    than being left out of it. An empty answer is an empty event history.
    """
    hit = set()
    for line in text.splitlines():
        parts = line.split("|")
        if not parts[0] or parts[0] not in nodes:
            continue
        start = _epoch(parts[1]) if len(parts) == 4 else None
        if start is None or not known_state(parts[3]):
            return None
        if start < since:
            continue
        if parts[3].upper().startswith(_OUT_OF_SERVICE):
            hit.add(parts[0])
    return sorted(hit)


def is_bad_state(state: str) -> bool:
    state = state.strip().upper()
    return state.startswith(_BAD_NOW) or state.endswith(_BAD_SUFFIX)


def parse_node_states(text: str) -> dict[str, str]:
    states = {}
    for line in text.splitlines():
        name, _, rest = line.strip().partition("|")
        state = rest.partition("|")[0]
        if name and state:
            states[name] = state
    return states


UNKNOWN_STATE = "sinfo gave state %s, not a Slurm node state sgpu knows, so its state is not known"


def parse_sinfo_reasons(text: str) -> dict[str, list[str]]:
    """Node -> reasons from ``sinfo -N -o '%N|%t|%E'``. A Slurm Reason of ``none`` is no reason,
    and a state that is not :func:`known_state` is a reason, since the node's state is not known."""
    out: dict[str, list[str]] = {}
    for line in text.splitlines():
        parts = line.strip().split("|", 2)
        if len(parts) < 2 or not parts[0] or not parts[1]:
            continue
        name, state = parts[0], parts[1]
        reason = parts[2].strip() if len(parts) > 2 else ""
        found = []
        if not known_state(state):
            found.append(UNKNOWN_STATE % state)
        elif is_bad_state(state):
            found.append("state %s" % state)
        if reason and reason.lower() not in ("none", "(null)"):
            found.append("reason: %s" % reason)
        if found:
            out[name] = found
    return out


_RESTARTS = ("BootTime", "SlurmdStartTime")


def _records(text: str, nodes):
    """The fields of each ``scontrol -o show node`` record of a node among ``nodes``."""
    for line in text.splitlines():
        fields = _fields(line)
        if fields.get("NodeName") in nodes:
            yield fields


def _state_words(fields: dict[str, str]) -> list[str]:
    return fields.get("State", "").upper().split("+")


def unreadable(fields: dict[str, str], since: int | None) -> list[str]:
    """The fields of a node record that the node check reads but cannot: State always, and
    BootTime and SlurmdStartTime when restarts at or after ``since`` count.

    A State is read only when each of its ``+``-joined words, less one flag character such as
    ``*``, is in :data:`NODE_STATE_WORDS`: a word sgpu does not know leaves the state unknown.
    """
    known = all(_base(word) in NODE_STATE_WORDS for word in _state_words(fields))
    missing = [] if known else ["State"]
    if since is not None:
        missing += [key for key in _RESTARTS if _epoch(fields.get(key, "")) is None]
    return missing


UNUSABLE = "scontrol show node gave no usable %s for it, so its state is not known"


def parse_scontrol_nodes(text: str, nodes, since: int | None) -> dict[str, list[str]]:
    """Nodes with a bad State flag, a boot or slurmd start at or after ``since``, or a record
    without a field the check reads (see :func:`unreadable`)."""
    out: dict[str, list[str]] = {}
    for fields in _records(text, nodes):
        found = []
        flags = sorted({word for word in _state_words(fields)
                        if _base(word) in _BAD_FLAGS or word.endswith(_BAD_SUFFIX)})
        if flags:
            found.append("flags %s" % "+".join(flags))
        if since is not None:
            for key in _RESTARTS:
                at = _epoch(fields.get(key, ""))
                if at is not None and at >= since:
                    found.append("%s %s" % (key, fields[key]))
        missing = unreadable(fields, since)
        if missing:
            others = ", ".join(missing[:-1])
            found.append(UNUSABLE % ("%s or %s" % (others, missing[-1]) if others
                                     else missing[-1]))
        if found:
            out.setdefault(fields["NodeName"], []).extend(found)
    return out


UNDESCRIBED = "scontrol show node gave no record of it, so its state is not known"


class NodeStates(NamedTuple):
    """A partition's nodes as Slurm describes them: their problems, the nodes sinfo listed, and
    whether scontrol answered for them."""

    problems: dict[str, list[str]]
    listed: frozenset[str]
    answered: bool


def described(text: str, nodes, since: int | None = None) -> set[str]:
    """The nodes among ``nodes`` that ``scontrol -o show node`` output has a usable record for:
    one in which :func:`unreadable` finds every field the check reads."""
    return {fields["NodeName"] for fields in _records(text, nodes)
            if not unreadable(fields, since)}


def node_states(partition: str, timeout: float | None, since: int | None = None) -> NodeStates:
    """The partition's nodes and their problems now. Slurm is the only source.

    The answer counts only when sinfo lists nodes and scontrol describes at least one of them
    in a usable record: an empty scontrol answer, or one whose records all lack a field the
    check reads, is no answer. A listed node scontrol does not describe, or describes without
    a field the check reads, is a problem node, because its state is not known.
    """
    try:
        listed = run_capture(["sinfo", "-h", "-N", "-p", partition, "-o", "%N|%t|%E"],
                             timeout, "sinfo", soft=True)
    except ScopeError:
        return NodeStates({}, frozenset(), False)
    states = parse_node_states(listed or "")
    if not states:
        return NodeStates({}, frozenset(), False)
    names = frozenset(states)
    problems = parse_sinfo_reasons(listed or "")
    try:
        detail = run_capture(["scontrol", "-o", "show", "node", ",".join(sorted(states))],
                             timeout, "scontrol show node", soft=True)
    except ScopeError:
        detail = None
    if not described(detail or "", names, since):
        return NodeStates(problems, names, False)
    for name, found in parse_scontrol_nodes(detail or "", names, since).items():
        problems.setdefault(name, []).extend(found)
    for name in sorted(names - {fields["NodeName"] for fields in _records(detail or "", names)}):
        problems.setdefault(name, []).append(UNDESCRIBED)
    return NodeStates(problems, names, True)


def node_problems(partition: str, timeout: float | None,
                  since: int | None = None) -> tuple[dict[str, list[str]], int, bool]:
    """(node -> reasons, nodes in the partition, answered), as :func:`node_states` finds them."""
    found = node_states(partition, timeout, since)
    return found.problems, len(found.listed), found.answered


def parse_sdiag(text: str) -> dict[str, int | None]:
    """Main scheduler figures. The first ``Last cycle`` is the main loop; backfill's comes later."""
    out: dict[str, int | None] = {"agent_queue": None, "last_cycle_us": None}
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip().split(" ")[0]
        if not _whole.is_digits(value):
            continue
        if key == "Agent queue size" and out["agent_queue"] is None:
            out["agent_queue"] = int(value)
        elif key == "Last cycle" and out["last_cycle_us"] is None:
            out["last_cycle_us"] = int(value)
    return out


def scheduler_load(timeout: float | None) -> dict:
    try:
        out = run_capture(["sdiag"], timeout, "sdiag", soft=True)
    except ScopeError:
        out = None
    got = parse_sdiag(out or "")
    return {"sched_ok": out is not None and got["last_cycle_us"] is not None,
            "sched_agent_queue": got["agent_queue"],
            "sched_last_cycle_us": got["last_cycle_us"]}


_PING = re.compile(r"Slurmctld\([^()\s]+\) at \S+ is (\S+)")


def controllers_up(text: str) -> bool:
    """Whether an ``scontrol ping`` answer reports every slurmctld UP.

    Each line must read ``Slurmctld(MODE) at HOST is STATE``, and there must be one: an empty
    answer, or a line in another form, leaves the state of slurmctld unknown.
    """
    found = [_PING.fullmatch(line.strip()) for line in text.splitlines() if line.strip()]
    return bool(found) and all(one is not None and one.group(1) == "UP" for one in found)


def slurm_latency(timeout: float | None) -> tuple[float | None, bool]:
    started = time.monotonic()
    try:
        out = run_capture(["scontrol", "ping"], timeout, "scontrol ping", soft=True)
    except ScopeError:
        out = None
    elapsed = time.monotonic() - started
    return elapsed, out is not None and controllers_up(out)


def maint_reservations(timeout: float | None) -> tuple[list[dict], bool]:
    """The MAINT reservations, and whether ``scontrol show reservation`` gave an answer that
    could be read (see :func:`parse_reservations`)."""
    try:
        out = run_capture(["scontrol", "-o", "show", "reservation"], timeout,
                          "scontrol show reservation", soft=True)
    except ScopeError:
        out = None
    found = None if out is None else parse_reservations(out)
    return ([], False) if found is None else (found, True)


def partition_disruption(partition: str, start: int, end: int,
                         timeout: float | None) -> tuple[int, int, bool]:
    """(nodes that went out of service in [start, end], nodes in the partition, answered).

    It is not answered when sinfo or sacctmgr fails, sinfo lists no node, or sacctmgr gives a
    record of a listed node that cannot be read (see :func:`parse_events`).
    """
    try:
        listed = run_capture(["sinfo", "-h", "-N", "-p", partition, "-o", "%N"], timeout,
                             "sinfo", soft=True)
        events = run_capture(["sacctmgr", "-n", "-P", "show", "event",
                              "start=%s" % _stamp(start), "end=%s" % _stamp(end),
                              "format=NodeName,Start,End,State"],
                             timeout, "sacctmgr show event", soft=True)
    except ScopeError:
        return 0, 0, False
    nodes = {line.strip() for line in (listed or "").splitlines() if line.strip()}
    if listed is None or events is None or not nodes:
        return 0, len(nodes), False
    down = parse_events(events, nodes, start)
    if down is None:
        return 0, len(nodes), False
    return len(down), len(nodes), True


def snapshot(partition: str, window_s: int, timeout: float | None,
             now: float | None = None) -> dict:
    end = int(time.time() if now is None else now)
    reservations, reservation_ok = maint_reservations(timeout)
    disrupted, total, disruption_ok = partition_disruption(partition, end - window_s, end,
                                                           timeout)
    problems, now_total, now_ok = node_problems(partition, timeout, end - window_s)
    latency, slurm_ok = slurm_latency(timeout)
    if not reservation_ok:
        print("sweep: %s: scontrol show reservation failed or gave an answer that could not "
              "be read; the gate will refuse" % partition, file=sys.stderr)
    if not disruption_ok:
        print("sweep: %s: node events could not be read; the gate will refuse"
              % partition, file=sys.stderr)
    return {
        "window_end": end,
        "maint_reservations": reservations,
        "reservation_ok": reservation_ok,
        "partition_nodes": total,
        "disrupted_nodes": disrupted,
        "disruption_ok": disruption_ok,
        "nodes_now_ok": now_ok,
        "nodes_now_total": now_total,
        "unhealthy_nodes_now": len(problems),
        "problem_nodes": {n: r[:3] for n, r in sorted(problems.items())},
        "slurm_ok": slurm_ok,
        "slurm_latency_s": latency,
        **scheduler_load(timeout),
    }
