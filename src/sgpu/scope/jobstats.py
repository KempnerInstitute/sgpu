import base64
import gzip
import json
import math
import re

from .. import _whole
from .models import JobMetrics, Measure, UnitRow
from .units import parse_tres

GIB = 1024 ** 3

SOURCE = "jobstats"

CPU_CELL = "CPU%"
CPU_MEM_CELL = "CPU-MEM"
GPU_CELL = "GPU%"
GPU_MEM_CELL = "GPU-MEM"
GMEM_CELL = "GMEM%"
UNIT_HEADERS: tuple[str, ...] = (CPU_CELL, CPU_MEM_CELL, GPU_CELL, GPU_MEM_CELL,
                                 GMEM_CELL)

_UNKNOWN_CELL = "-"

_NO_GPU = {GPU_CELL: "-", GPU_MEM_CELL: "-", GMEM_CELL: "-"}

_ROUNDING = {"cpus": 0, "total_time": 1, "used_memory": 0, "total_memory": 0,
             "gpu_utilization": 1, "gpu_used_memory": 0, "gpu_total_memory": 0}

HOST_FIGURES = ("cpus", "total_time", "used_memory", "total_memory")

_GPU_MAPS = ("gpu_utilization", "gpu_used_memory", "gpu_total_memory")

_FIGURE_LIMIT = 2 ** 63


def store_as(field: str, value: float):
    """``value`` rounded as a stored summary keeps ``field``.

    A value that is not finite, NaN or an infinity from Prometheus, is unknown: it is kept as
    it is, never rounded, and every reader of the summary takes it as unknown.
    """
    if not math.isfinite(value):
        return value
    decimals = _ROUNDING.get(field, 1)
    return int(round(value)) if decimals == 0 else round(value, decimals)


class MalformedSummary(ValueError):
    """A ``JS1:`` summary that does not decode, or is not in the shape its readers take."""


def _figure_problem(value) -> str:
    """Why ``value`` is not a figure the summary's readers take, or "" when it is.

    NaN and the infinities are figures, which every reader takes as unknown. A number beyond
    the 64-bit range of the counters behind a summary is not one.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "is not a number"
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return "is out of range" if abs(value) >= _FIGURE_LIMIT else ""


def _node_problem(info) -> str:
    if not isinstance(info, dict):
        return "a node is not an object"
    for field in HOST_FIGURES:
        problem = _figure_problem(info[field]) if field in info else ""
        if problem:
            return "a node's %s %s" % (field, problem)
    for field in _GPU_MAPS:
        by_gpu = info.get(field, {})
        if not isinstance(by_gpu, dict):
            return "a node's %s is not an object" % field
        for value in by_gpu.values():
            problem = _figure_problem(value)
            if problem:
                return "a GPU's %s %s" % (field, problem)
    return ""


def _shape_problem(stats) -> str:
    """Why decoded ``stats`` are not in the shape the summary's readers take, or "" when they are.

    Keys that no reader takes are allowed.
    """
    if not isinstance(stats, dict):
        return "it is not a JSON object"
    problem = _figure_problem(stats["total_time"]) if "total_time" in stats else ""
    if problem:
        return "total_time " + problem
    nodes = stats.get("nodes", {})
    if not isinstance(nodes, dict):
        return "nodes is not an object"
    return next(filter(None, map(_node_problem, nodes.values())), "")


def decode_admin_comment(admin_comment) -> dict:
    """The jobstats summary that ``admin_comment`` holds, or ``{}`` when it holds none.

    Raises MalformedSummary for a ``JS1:`` payload that does not decode, or whose shape is not
    the one every reader of a summary takes, so no reader meets one.
    """
    text = str(admin_comment)
    if not admin_comment or text in ("JS1:Short", "JS1:None") or not text.startswith("JS1:"):
        return {}
    try:
        stats = json.loads(gzip.decompress(base64.b64decode(text[4:])))
    except Exception:
        raise MalformedSummary("its payload does not decode") from None
    problem = _shape_problem(stats)
    if problem:
        raise MalformedSummary(problem)
    return stats


def gpus_from_tres(alloc_tres) -> int:
    """The untyped ``gres/gpu`` count, or 0 when AllocTRES names none or no whole number."""
    return _whole.count(parse_tres(alloc_tres).get("gres/gpu")) or 0


def gpu_types_from_tres(alloc_tres) -> tuple[str, ...]:
    """Every GPU type the allocation names, such as ``a100`` or a MIG profile."""
    return tuple(sorted(set(re.findall(r"gres/gpu:([^=,]+)=", str(alloc_tres)))))


def gpu_model_from_tres(alloc_tres) -> str:
    models = gpu_types_from_tres(alloc_tres)
    return models[0] if len(models) == 1 else ""


def gpu_sharing_from_tres(alloc_tres) -> tuple[str, ...]:
    """The GPU-sharing GRES the allocation names, ``mps`` or ``shard``, each once."""
    return tuple(sorted(set(re.findall(r"gres/(mps|shard)(?=[=:])", str(alloc_tres)))))


def bytes_to_gb(num_bytes: float) -> str:
    return "{:.1f}".format(num_bytes / GIB).rstrip("0").rstrip(".") + "GB"


def _known(*values) -> bool:
    """Whether none of ``values`` is NaN or an infinity.

    A stored summary is JSON, which can hold them, but such a value is unknown, never a
    reading.
    """
    return not any(isinstance(value, float) and not math.isfinite(value) for value in values)


def _measured(figures: dict, *fields: str) -> tuple | None:
    """``figures``' values for ``fields``, or None when one is missing, NaN or an infinity."""
    if any(field not in figures for field in fields):
        return None
    values = tuple(figures[field] for field in fields)
    return values if _known(*values) else None


def _percent_cell(value: float) -> str:
    return "%.1f%%" % value if math.isfinite(value) else _UNKNOWN_CELL


def _memory_cell(held: tuple | None) -> str:
    if held is None:
        return _UNKNOWN_CELL
    return "%s/%s" % (bytes_to_gb(held[0]), bytes_to_gb(held[1]))


def _share_cell(held: tuple | None) -> str:
    if held is None or not held[1]:
        return _UNKNOWN_CELL
    return _percent_cell(100 * held[0] / held[1])


def _node_cells(info: dict, runtime: float) -> tuple[str, str]:
    """The node's CPU% and CPU-MEM cells, each ``-`` unless the node holds both figures it is
    worked out from."""
    cpu = _measured(info, "total_time", "cpus")
    if cpu is None or not _known(runtime) or not (runtime and cpu[1]):
        eff_cell = _UNKNOWN_CELL
    else:
        eff_cell = _percent_cell(100 * cpu[0] / runtime / cpu[1])
    return eff_cell, _memory_cell(_measured(info, "used_memory", "total_memory"))


def _cards_of(info: dict) -> dict:
    """Each GPU that one of the node's GPU figures names, with the figures it holds."""
    maps = {field: info.get(field) or {} for field in _GPU_MAPS}
    cards = dict.fromkeys(card for by_card in maps.values() for card in by_card)
    return {card: {field: by_card[card] for field, by_card in maps.items() if card in by_card}
            for card in cards}


def _gpu_util(cards: dict) -> float | None:
    """The mean utilization of ``cards``, or None unless every one holds a finite one."""
    held = [_measured(figures, "gpu_utilization") for figures in cards.values()]
    values = [one[0] for one in held if one is not None]
    if not held or len(values) < len(held):
        return None
    return sum(values) / len(values)


def _gpu_memory(cards: dict) -> tuple | None:
    """The GPU memory used and in total over ``cards``, or None unless every one holds both."""
    held = [_measured(figures, "gpu_used_memory", "gpu_total_memory")
            for figures in cards.values()]
    pairs = [one for one in held if one is not None]
    if not held or len(pairs) < len(held):
        return None
    return sum(one[0] for one in pairs), sum(one[1] for one in pairs)


def jobstats_per_node(stats: dict) -> list[UnitRow]:
    rows: list[UnitRow] = []
    if not stats or "nodes" not in stats:
        return rows
    runtime = stats.get("total_time", 0) or 0
    for node, info in stats["nodes"].items():
        eff_cell, cpu_mem = _node_cells(info, runtime)
        host = {CPU_CELL: eff_cell, CPU_MEM_CELL: cpu_mem}
        cards = _cards_of(info)
        if not cards:
            rows.append(UnitRow(node, "0", {**host, **_NO_GPU}))
            continue
        util, memory = _gpu_util(cards), _gpu_memory(cards)
        rows.append(UnitRow(node, str(len(cards)), {
            **host,
            GPU_CELL: _UNKNOWN_CELL if util is None else "%g%%" % round(util, 1),
            GPU_MEM_CELL: _memory_cell(memory),
            GMEM_CELL: _share_cell(memory)}))
    return rows


def _capacity_total(nodes: list[dict], field: str):
    """``field`` summed over ``nodes``, or 0, which counts as unknown, when one is not finite."""
    values = [node.get(field, 0) or 0 for node in nodes]
    return sum(values) if _known(*values) else 0


def jobstats_capacity(stats: dict) -> tuple[int, int]:
    if not stats or "nodes" not in stats:
        return 0, 0
    nodes = list(stats["nodes"].values())
    return _capacity_total(nodes, "cpus"), _capacity_total(nodes, "total_memory")


def narrow_stats(stats: dict, nodename: str | None = None, gpu_ids=()) -> dict:
    if not stats or "nodes" not in stats or not (nodename or gpu_ids):
        return stats
    wanted = {str(g) for g in gpu_ids}
    nodes = {}
    for host, node in stats["nodes"].items():
        if nodename and host != nodename:
            continue
        if wanted:
            node = dict(node)
            for name in _GPU_MAPS:
                if name in node:
                    node[name] = {m: v for m, v in node[name].items() if str(m) in wanted}
        nodes[host] = node
    return dict(stats, nodes=nodes) if nodes else {}


def gpu_ids_in(stats: dict) -> set:
    return {str(m) for node in (stats or {}).get("nodes", {}).values()
            for name in _GPU_MAPS for m in node.get(name, {})}


def gpu_count(stats: dict) -> int:
    """The GPUs the summary names on each node, whichever of their figures names them."""
    return sum(len(_cards_of(node)) for node in (stats or {}).get("nodes", {}).values())


def nodes_in(stats: dict) -> set:
    return set((stats or {}).get("nodes", {}))


def _not_a_number(what: str) -> Measure:
    return Measure.unmeasured("the stored summary's %s is not a finite number" % what)


def _whole_percent(value: float, what: str) -> Measure:
    """``value`` as a whole-percent reading, or unknown when the figures it comes from give no
    finite number, such as a near-zero allocation."""
    return Measure.reading(round(value)) if math.isfinite(value) else _not_a_number(what)


_FIELD_NAMES = {"total_time": "CPU time", "cpus": "core count", "used_memory": "memory use",
                "total_memory": "memory allocation", "gpu_utilization": "GPU utilization",
                "gpu_used_memory": "GPU memory use", "gpu_total_memory": "GPU memory total"}


def _lacking(units: dict, *fields: str) -> str:
    """Why a figure worked out from ``fields`` over ``units`` is unknown: the first of them that
    a unit lacks, or "" when every unit holds them all."""
    for unit, figures in units.items():
        for field in fields:
            if field not in figures:
                return "the stored summary has no %s for %s" % (_FIELD_NAMES[field], unit)
    return ""


def _host_nodes(nodes: dict) -> dict:
    """The nodes that hold a host figure, which CPU% and MEM% are worked out over.

    A node that holds GPU figures alone, as next to the ``(slurm)`` entry that carries the
    job's host totals from Slurm accounting, is part of neither.
    """
    return {name: info for name, info in nodes.items()
            if any(field in info for field in HOST_FIGURES)}


def _cpu_measure(hosts: dict, runtime: float) -> Measure:
    lacking = _lacking(hosts, "total_time", "cpus")
    if lacking:
        return Measure.unmeasured(lacking)
    cpu_time = sum(info["total_time"] for info in hosts.values())
    cpus = sum(info["cpus"] for info in hosts.values())
    if not _known(runtime, cpu_time, cpus):
        return _not_a_number("elapsed time, CPU time or core count")
    if runtime and cpus:
        return _whole_percent(100 * cpu_time / runtime / cpus,
                              "CPU time over elapsed time and core count")
    return Measure.unmeasured(
        "the stored summary has no %s" % ("elapsed time" if not runtime else "core count"))


def _memory_measure(hosts: dict) -> Measure:
    lacking = _lacking(hosts, "used_memory", "total_memory")
    if lacking:
        return Measure.unmeasured(lacking)
    used = sum(info["used_memory"] for info in hosts.values())
    total = sum(info["total_memory"] for info in hosts.values())
    if not _known(used, total):
        return _not_a_number("memory use or allocation")
    if total:
        return _whole_percent(100 * used / total, "memory use over allocation")
    return Measure.unmeasured("the stored summary has no memory allocation")


def _gpu_util_measure(cards: dict) -> Measure:
    lacking = _lacking(cards, "gpu_utilization")
    if lacking:
        return Measure.unmeasured(lacking)
    utils = [figures["gpu_utilization"] for figures in cards.values()]
    if not _known(*utils):
        return _not_a_number("GPU utilization")
    return Measure.reading(round(sum(utils) / len(utils)))


def _gpu_memory_measure(cards: dict) -> Measure:
    lacking = _lacking(cards, "gpu_used_memory", "gpu_total_memory")
    if lacking:
        return Measure.unmeasured(lacking)
    used = sum(figures["gpu_used_memory"] for figures in cards.values())
    total = sum(figures["gpu_total_memory"] for figures in cards.values())
    if not _known(used, total):
        return _not_a_number("GPU memory use or total")
    if total:
        return _whole_percent(100 * used / total, "GPU memory use over total")
    return Measure.unmeasured("the stored summary has no GPU memory total")


def jobstats_metrics(stats: dict, gpus: int | None = None) -> JobMetrics:
    """The job's CPU%, MEM%, GPU% and GMEM% from its stored summary.

    A figure is a reading only when every node or GPU it covers holds each value it is worked
    out from. It is unknown, never a reading of zero, when one of them is missing, and unknown
    when one is NaN or an infinity. A value stored as zero is a reading.
    """
    if not stats or "nodes" not in stats:
        return JobMetrics({}, source=SOURCE)

    nodes = stats["nodes"]
    hosts = _host_nodes(nodes)
    found = {"CPU%": _cpu_measure(hosts, stats.get("total_time", 0) or 0),
             "MEM%": _memory_measure(hosts)}

    if gpus == 0:
        absent = Measure.not_applicable("CPU-only job")
        found["GPU%"], found["GMEM%"] = absent, absent
        return JobMetrics(found, source=SOURCE)

    cards = {"GPU %s on %s" % (card, node): figures
             for node, info in nodes.items() for card, figures in _cards_of(info).items()}
    if not cards:
        no_gpu_data = Measure.unmeasured("no GPU samples in the stored summary")
        found["GPU%"], found["GMEM%"] = no_gpu_data, no_gpu_data
    else:
        found["GPU%"], found["GMEM%"] = _gpu_util_measure(cards), _gpu_memory_measure(cards)
    return JobMetrics(found, source=SOURCE)


def jobstats_detail(stats: dict) -> list[UnitRow]:
    rows: list[UnitRow] = []
    if not stats or "nodes" not in stats:
        return rows
    runtime = stats.get("total_time", 0) or 0
    for node, info in stats["nodes"].items():
        eff_cell, cpu_mem = _node_cells(info, runtime)
        host = {CPU_CELL: eff_cell, CPU_MEM_CELL: cpu_mem}
        cards = _cards_of(info)
        if not cards:
            rows.append(UnitRow(node, "-", {**host, **_NO_GPU}))
        for gpu in sorted(cards, key=str):
            one = {gpu: cards[gpu]}
            util, memory = _gpu_util(one), _gpu_memory(one)
            rows.append(UnitRow(node, str(gpu), {
                **host,
                GPU_CELL: _UNKNOWN_CELL if util is None else "%g%%" % util,
                GPU_MEM_CELL: _memory_cell(memory),
                GMEM_CELL: _share_cell(memory)}))
    return rows
