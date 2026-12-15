"""The nodes and GPUs Slurm allocated to a job, which the sweep checks its series against.

Idle evidence counts only when the series of each idle metric, the lead and every other voting
GPU metric measured, are exactly the job's GPUs (see :func:`uncovered`): on each allocated node
as many cards as Slurm placed there, each card under one UUID, none of them a MIG device and none
shared with other jobs through ``gres/shard`` or ``gres/mps``. Every idle metric must also have
valid samples on each card the lead covers. The cards are the ones the site's job-to-GPU join
names. Measuring and warning do not compare Slurm's ``IDX`` in ``gres_detail`` with them: it is
a position in the node's GRES list, not a device's minor number. The kill stage does, just
before each cancellation (:func:`unmatched_indices`), and refuses it on every node where the
comparison does not prove which cards are the job's.
"""

import collections
import dataclasses
import re
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

from sgpu import _whole
from sgpu.scope import config as jconfig
from sgpu.scope import slurm
from sgpu.scope.errors import ScopeError
from sgpu.scope.timeseries import MIG_PREFIX

from .scheduler import TIMEOUT, JobNow, Scheduler

MIG_PROFILE = re.compile(r"[0-9]+g\.[0-9]+gb", re.IGNORECASE)

SHARING = ("mps", "shard")

_ENTRY = re.compile(r"([^,()]+)\(([^()]*)\)")

_INDEXES = re.compile(r"^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$")

_NODE_NAME = re.compile(r"^NodeName=(\S+)")

_CFG_TRES = re.compile(r"(?:^|\s)CfgTRES=(\S*)")

_TRES_GPUS = re.compile(r"(?:^|,)gres/gpu=([0-9]+)(?:,|$)")


class Placement(NamedTuple):
    """What squeue --json says of a job's GPUs: how many on each node, their types, and sharing."""

    per_node: dict[str, int] | None
    types: tuple[str, ...]
    sharing: tuple[str, ...]


def _hosts(listed: str) -> list[str]:
    try:
        return [jconfig.short_host(node) for node in slurm.expand_nodelist(listed, 60)]
    except ScopeError:
        return []


def nodes(alloc) -> list[str]:
    """The short names of the nodes Slurm allocated to the job, or [] when they cannot be listed."""
    return _hosts(str(getattr(alloc, "nodelist", "") or ""))


def _gpus_on(detail: str) -> tuple[int | None, set[str], set[str]]:
    """The GPUs one node's ``gres_detail`` places, their types, and the sharing GRES it names.

    The count is None when an entry is not of a form Slurm writes, ``gpu:TYPE:2(IDX:0-1)``,
    ``gpu:2(IDX:0,3)`` or ``gpu(CNT:2)``.
    """
    entries = _ENTRY.findall(detail)
    if ",".join("%s(%s)" % entry for entry in entries) != detail:
        return None, set(), set()
    count: int | None = 0
    types: set[str] = set()
    sharing: set[str] = set()
    for head, inside in entries:
        name, *rest = head.split(":")
        if name in SHARING:
            sharing.add(name)
        if name != "gpu":
            continue
        if inside.startswith("CNT:") and _whole.is_digits(inside[4:]):
            number, kinds = int(inside[4:]), rest
        elif inside.startswith("IDX:") and rest and _whole.is_digits(rest[-1]):
            number, kinds = int(rest[-1]), rest[:-1]
        else:
            count = None
            continue
        types.update(kinds)
        if count is not None:
            count += number
    return count, types, sharing


def placement(nodelist: str, details) -> Placement:
    """Read squeue's ``gres_detail``, one entry for each node of ``nodelist`` in its order.

    The per-node counts are None unless there is one understood entry for every node.
    """
    hosts = _hosts(nodelist)
    found = [_gpus_on(str(detail)) for detail in details]
    types = tuple(sorted({kind for _count, kinds, _shared in found for kind in kinds}))
    sharing = tuple(sorted({name for _count, _kinds, shared in found for name in shared}))
    counts = [count for count, _kinds, _shared in found]
    if not counts or len(counts) != len(hosts) or None in counts:
        return Placement(None, types, sharing)
    per_node: collections.Counter = collections.Counter()
    for host, count in zip(hosts, counts):
        per_node[host] += count
    return Placement(dict(per_node), types, sharing)


def _indices_on(detail: str) -> frozenset[int] | None:
    """The indices of the GPUs one node's ``gres_detail`` places, as in ``gpu:TYPE:2(IDX:0-1)``.

    None when a GPU entry lists no indices, as ``gpu(CNT:2)`` and ``IDX:N/A`` do, lists a
    different number of them than its count, repeats one, or is not of a form Slurm writes.
    """
    entries = _ENTRY.findall(detail)
    if ",".join("%s(%s)" % entry for entry in entries) != detail:
        return None
    found: set[int] = set()
    for head, inside in entries:
        name, *rest = head.split(":")
        if name != "gpu":
            continue
        listed = inside[4:] if inside.startswith("IDX:") else ""
        if not rest or not _whole.is_digits(rest[-1]) or not _INDEXES.match(listed):
            return None
        mine: set[int] = set()
        for part in listed.split(","):
            low, _, high = part.partition("-")
            mine.update(range(int(low), int(high or low) + 1))
        if len(mine) != int(rest[-1]) or mine & found:
            return None
        found |= mine
    return frozenset(found)


def indices(nodelist: str, details) -> dict[str, frozenset[int]] | None:
    """Slurm's GPU indices on each node of ``nodelist``, from squeue's ``gres_detail``, or None.

    None unless there is one entry for every node, in its order, and each lists the indices of
    all of its GPUs. A node without GPUs has an empty entry and no indices.
    """
    hosts = _hosts(nodelist)
    found = [_indices_on(str(detail)) for detail in details]
    if not hosts or len(found) != len(hosts):
        return None
    out: dict[str, frozenset[int]] = {}
    for host, listed in zip(hosts, found):
        if listed is None or host in out:
            return None
        out[host] = listed
    return out


def _numbers(values) -> str:
    return ",".join(str(one) for one in sorted(values)) or "none"


def configured_gpus(hosts, timeout: float | None) -> dict[str, int]:
    """The GPUs Slurm counts on each of ``hosts``, by short name: ``gres/gpu`` in the
    ``CfgTRES`` of ``scontrol -o show node``.

    A node that scontrol gives no record of, no such count for, or two different counts for is
    left out. The first ``CfgTRES=`` of a record is read: scontrol prints a node's free text, its
    Reason, Comment and Extra, after that field.
    """
    seen: dict[str, set[int]] = {}
    for node, records in _cfg_tres(hosts, timeout).items():
        found = [_TRES_GPUS.search(tres) for tres in records]
        seen[node] = {int(gpus.group(1)) for gpus in found if gpus}
    return {node: counts.pop() for node, counts in seen.items() if len(counts) == 1}


def _cfg_tres(hosts: Iterable[str], timeout: float | None) -> dict[str, list[str]]:
    """The first ``CfgTRES`` of each record ``scontrol -o show node`` gives for ``hosts``."""
    asked = list(hosts)
    if not asked:
        return {}
    try:
        out = slurm.run_capture(["scontrol", "-o", "show", "node", ",".join(asked)], timeout,
                                "scontrol show node", soft=True)
    except ScopeError:
        out = None
    found: dict[str, list[str]] = collections.defaultdict(list)
    for line in (out or "").splitlines():
        name, tres = _NODE_NAME.match(line), _CFG_TRES.search(line)
        if name and tres:
            found[jconfig.short_host(name.group(1))].append(tres.group(1))
    return dict(found)


def _kind_of(tres: str) -> str | None:
    """"gpu" or "cpu" for one ``CfgTRES``, or None when it is not a list of ``NAME=VALUE``."""
    items = [item.partition("=") for item in tres.split(",")]
    if not tres or any(not name or not sep for name, sep, _value in items):
        return None
    counts = [value for name, _sep, value in items
              if name == "gres/gpu" or name.startswith("gres/gpu:")]
    if not all(_whole.is_digits(value) for value in counts):
        return None
    return "gpu" if any(int(value) > 0 for value in counts) else "cpu"


def node_kinds(hosts: Iterable[str], timeout: float | None) -> dict[str, str]:
    """"gpu" or "cpu" for each of ``hosts`` whose node record scontrol gives, by short name."""
    out: dict[str, str] = {}
    for node, records in _cfg_tres(hosts, timeout).items():
        kinds = {_kind_of(tres) for tres in records}
        kind = kinds.pop() if len(kinds) == 1 else None
        if kind is not None:
            out[node] = kind
    return out


@dataclasses.dataclass(frozen=True)
class JobKind:
    """Whether a job is a GPU job or a CPU job, its GPU nodes, or why the kind is not known."""

    kind: str = ""
    gpu_nodes: tuple[str, ...] = ()
    problem: str = ""


def job_kind(gpus: int, hosts: Sequence[str], kinds: Mapping[str, str]) -> JobKind:
    """The kind of a job holding ``gpus`` GPUs on ``hosts``, from the kinds of its nodes."""
    for host in hosts:
        if host not in kinds:
            return JobKind(problem="no node record for %s" % host)
    gpu_nodes = tuple(host for host in dict.fromkeys(hosts) if kinds[host] == "gpu")
    if gpus <= 0:
        return JobKind("cpu", gpu_nodes)
    if not gpu_nodes:
        return JobKind(problem="Slurm allocated %d GPU(s) to the job, and none of its nodes %s is "
                               "a GPU node (gres/gpu in CfgTRES)" % (gpus, ", ".join(hosts)))
    return JobKind("gpu", gpu_nodes)


def _unproven(placed: dict[str, frozenset[int]], ordered: frozenset[str],
              timeout: float | None) -> str:
    """Why, on some node of the job, equal indices and minor numbers may still be another job's
    cards, or "" when no node leaves that open."""
    unsure = sorted(node for node, held in placed.items() if held and node not in ordered)
    if not unsure:
        return ""
    counted = configured_gpus(unsure, timeout)
    for node in unsure:
        held, count = placed[node], counted.get(node)
        if count is None:
            return ("%s is not in [kill] gres_in_minor_order, and scontrol show node gave no "
                    "GPU count for it (gres/gpu in CfgTRES), so it is not known whether the job "
                    "holds all of its GPUs" % node)
        if held != frozenset(range(count)):
            return ("on %s the job holds GPU indices %s of the %d GPUs Slurm counts there, and "
                    "the node is not in [kill] gres_in_minor_order, so an index may not be the "
                    "minor number of its card and the cards measured may be another job's"
                    % (node, _numbers(held), count))
    return ""


def unmatched_indices(lead: str, figures, job: JobNow | None,
                      ordered: frozenset[str] = frozenset(), timeout: float | None = None) -> str:
    """Why the cards the series come from are not shown, node by node, to be the GPUs Slurm
    allocated to the job, or "" when they are.

    A card's series names its minor number, and Slurm's ``IDX`` is the GPU's position in the
    node's GRES list. On every node of the job the two sets must be equal, and equal sets prove
    that the cards are the job's only where an index is the minor number of the GPU at that
    position: on a node in ``ordered``, whose GRES list an administrator has verified to be in
    minor order, or on a node where the job holds every GPU Slurm counts, so that no card there
    is another job's. Any other node refuses. The kill stage asks this before it cancels, and
    warnings do not.
    """
    if job is None:
        return "squeue --json does not describe the job, so its GPU indices cannot be read"
    placed = indices(job.nodelist, job.gres_detail)
    if placed is None:
        return ("squeue --json gives no list of GPU indices for every node of the job "
                "(gres_detail), so the cards measured cannot be matched to the GPUs Slurm "
                "allocated")
    cards, problem = _cards(lead, figures)
    if problem:
        return problem
    minors: dict[str, set[int]] = collections.defaultdict(set)
    for node, minor in cards:
        if not _whole.is_digits(minor):
            return "%s names card %s:%s, which is not a minor number" % (lead, node, minor)
        minors[node].add(int(minor))
    for node in sorted(set(placed) | set(minors)):
        held, read = placed.get(node, frozenset()), minors.get(node, set())
        if held != read:
            return ("on %s Slurm's GPU indices are %s and the series come from minor numbers %s; "
                    "an index is a position in the node's GRES list, so the cards measured may "
                    "not be the job's" % (node, _numbers(held), _numbers(read)))
    return _unproven(placed, ordered, timeout)


def live_jobs(jobids, timeout: float | None) -> dict[str, JobNow] | None:
    """The jobs as squeue --json shows them now, or None when Slurm could not be asked."""
    return Scheduler(run=subprocess.run, timeout=timeout or TIMEOUT).jobs(jobids)


def with_placement(records: dict, timeout: float | None) -> dict:
    """The records, each running job's completed with what squeue --json says of its GPUs.

    Accounting does not keep the GPUs on each node. A record squeue does not describe keeps no
    per-node counts, which :func:`uncovered` treats as Slurm not having said.
    """
    live = live_jobs(list(records), timeout) or {}
    out = dict(records)
    for jobid, record in records.items():
        job = live.get(str(jobid))
        if job is None or not job.gres_detail:
            continue
        found = placement(job.nodelist, job.gres_detail)
        out[jobid] = dataclasses.replace(
            record, gpus_by_node=found.per_node,
            gpu_types=tuple(sorted(set(record.gpu_types) | set(found.types))),
            gpu_sharing=tuple(sorted(set(record.gpu_sharing) | set(found.sharing))))
    return out


def _cards(lead: str, figures) -> tuple[set[tuple[str, str]], str]:
    """The (node, minor) of each card the series come from, or why the cards are not clear."""
    uuids: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    places: dict[str, set[tuple[str, str]]] = collections.defaultdict(set)
    for figure in figures:
        key = tuple(figure.key)
        card = (jconfig.short_host(key[1]), str(key[2]))
        uuid = str(key[3]) if len(key) > 3 else ""
        if not uuid:
            return set(), ("%s on %s:%s names no card UUID, so the card cannot be identified"
                           % (lead, card[0], card[1]))
        if uuid.startswith(MIG_PREFIX):
            return set(), ("%s comes from MIG device %s, whose attribution is not verified"
                           % (lead, uuid))
        uuids[card].add(uuid)
        places[uuid].add(card)
    for card, named in sorted(uuids.items()):
        if len(named) > 1:
            return set(), "%s names card %s:%s by %d UUIDs" % (lead, card[0], card[1], len(named))
    for uuid, seen in sorted(places.items()):
        if len(seen) > 1:
            return set(), ("%s reports card %s from %s"
                           % (lead, uuid, " and ".join("%s:%s" % one for one in sorted(seen))))
    return set(uuids), ""


def _spread(lead: str, cards: set[tuple[str, str]], placed: set[str], allocated: int,
            by_node) -> str:
    """Why the cards on some node are not the ones Slurm placed there, or ""."""
    if by_node is None:
        if len(placed) > 1:
            return ("Slurm gave no GPU count per node for the job's %d nodes (gres_detail in "
                    "squeue --json), so its series cannot be matched to each node's GPUs"
                    % len(placed))
        return ""
    seen = collections.Counter(node for node, _minor in cards)
    wanted = {jconfig.short_host(node): count for node, count in by_node.items()}
    if set(wanted) - placed:
        return ("Slurm places the job's GPUs on %s, outside its node list"
                % ", ".join(sorted(set(wanted) - placed)))
    if sum(wanted.values()) != allocated:
        return ("Slurm places %d GPU(s) across the job's nodes, and accounting lists %d"
                % (sum(wanted.values()), allocated))
    for node in sorted(placed):
        if seen[node] != wanted.get(node, 0):
            return ("%s covers %d GPU(s) on %s, where Slurm placed %d of the job's"
                    % (lead, seen[node], node, wanted.get(node, 0)))
    return ""


def uncovered(lead: str, figures, alloc) -> str:
    """Why the series of ``lead``, one idle metric, are not exactly the GPUs Slurm allocated,
    or "" if they are.

    The count per node comes from squeue --json. Without it only a job on one node is placed
    exactly, all of its GPUs being on that node, so a job on several nodes is refused.
    """
    named = (str(getattr(alloc, "gpu_model", "") or ""),) + tuple(getattr(alloc, "gpu_types", ()))
    if any(MIG_PROFILE.search(str(one)) for one in named):
        return "the job holds MIG slices, whose attribution is not verified"
    sharing = tuple(getattr(alloc, "gpu_sharing", ()) or ())
    if sharing:
        return ("the job shares GPUs through %s, so no card's series is the job's alone"
                % ", ".join("gres/%s" % name for name in sharing))
    allocated = int(getattr(alloc, "gpus", 0) or 0)
    if allocated <= 0:
        return "Slurm accounting lists no GPU allocated to the job"
    cards, problem = _cards(lead, figures)
    if problem:
        return problem
    if len(cards) != allocated:
        return "%s covers %d GPU(s) and the job holds %d" % (lead, len(cards), allocated)
    listed = str(getattr(alloc, "nodelist", "") or "")
    placed = set(nodes(alloc))
    if not placed:
        return "the job's node list %r could not be expanded" % listed
    outside = sorted({node for node, _minor in cards} - placed)
    if outside:
        return ("%s samples come from %s, outside the job's nodes %s"
                % (lead, ", ".join(outside), listed))
    return _spread(lead, cards, placed, allocated, getattr(alloc, "gpus_by_node", None))
