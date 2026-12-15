from dataclasses import dataclass

from .. import _whole
from .slurm import epoch, run_capture
from .units import alloc_of, parse_duration, parse_size, parse_tres

FIELDS = ("JobID", "TotalCPU", "UserCPU", "SystemCPU", "CPUTime", "MaxRSS", "ReqMem",
          "NNodes", "NCPUS", "AllocTRES", "TRESUsageInTot", "ConsumedEnergyRaw", "Start")

SKIP_STEPS = (".extern",)


def gpus_from_tres(alloc_tres: str) -> int:
    return alloc_of(alloc_tres).gpus


@dataclass(frozen=True)
class SlurmMetrics:
    jobid: str
    gpus: int
    cpu_pct: float | None = None
    mem_pct: float | None = None
    gpu_pct: float | None = None
    gpu_mem_bytes: float | None = None
    energy_j: float | None = None
    used_mem_bytes: float | None = None
    max_rss_bytes: float | None = None
    req_mem_bytes: float | None = None
    total_cpu_s: float | None = None
    cpu_time_s: float | None = None


def _allocated_memory(alloc_tres: str, req_mem: str, ncpus: str, nnodes: str) -> float | None:
    """The job's whole memory allocation in bytes: AllocTRES mem, else ReqMem scaled by its unit.

    ReqMem ending in c is per CPU and ending in n is per node; such a request without the count
    it scales by has no total.
    """
    allocated = parse_size(parse_tres(alloc_tres).get("mem", ""))
    if allocated:
        return allocated
    text = str(req_mem or "").strip()
    requested = parse_size(text)
    per = {"c": ncpus, "n": nnodes}.get(text[-1:].lower())
    if requested is None or per is None:
        return requested
    count = _whole.count(per)
    return requested * count if count else None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if not numerator and numerator != 0:
        return None
    if not denominator:
        return None
    return 100.0 * numerator / denominator


def _from_rows(jobid: str, alloc: list[str], steps: list[list[str]]) -> SlurmMetrics:
    idx = {name: i for i, name in enumerate(FIELDS)}

    def field(row, name):
        return row[idx[name]] if row and idx[name] < len(row) else ""

    gpus = gpus_from_tres(field(alloc, "AllocTRES"))
    cpu_time = parse_duration(field(alloc, "CPUTime"))
    total_cpu = parse_duration(field(alloc, "TotalCPU"))
    req_mem = _allocated_memory(field(alloc, "AllocTRES"), field(alloc, "ReqMem"),
                                field(alloc, "NCPUS"), field(alloc, "NNodes"))

    rss_values = [parse_size(field(row, "MaxRSS")) for row in steps]
    max_rss = max([v for v in rss_values if v is not None], default=None)

    used_mem = gpu_util = gpu_mem = disk = None
    for row in steps:
        tres = parse_tres(field(row, "TRESUsageInTot"))
        for key, current in (("mem", used_mem), ("gres/gpuutil", gpu_util),
                             ("gres/gpumem", gpu_mem), ("fs/disk", disk)):
            raw = tres.get(key)
            if raw is None:
                continue
            value = parse_size(raw)
            if value is None:
                continue
            best = value if current is None else max(current, value)
            if key == "mem":
                used_mem = best
            elif key == "gres/gpuutil":
                gpu_util = best
            elif key == "gres/gpumem":
                gpu_mem = best
            else:
                disk = best

    energy = None
    for row in [alloc] + steps:
        raw = field(row, "ConsumedEnergyRaw").strip()
        if raw and raw not in ("0",):
            try:
                energy = max(energy or 0.0, float(raw))
            except ValueError:
                pass

    return SlurmMetrics(
        jobid=jobid,
        gpus=gpus,
        cpu_pct=_ratio(total_cpu, cpu_time),
        mem_pct=_ratio(used_mem, req_mem),
        gpu_pct=(gpu_util / gpus) if (gpu_util is not None and gpus) else None,
        gpu_mem_bytes=(gpu_mem / gpus) if (gpu_mem is not None and gpus) else None,
        energy_j=energy,
        used_mem_bytes=used_mem,
        max_rss_bytes=max_rss,
        req_mem_bytes=req_mem,
        total_cpu_s=total_cpu,
        cpu_time_s=cpu_time,
    )


def collect(jobids: list[str], timeout: float | None,
            starts: dict[str, int | None] | None = None) -> dict[str, SlurmMetrics]:
    """Each job's accounting figures. A query that times out or fails raises ScopeError."""
    if not jobids:
        return {}
    out = run_capture(["sacct", "-j", ",".join(str(j) for j in jobids),
                       "-D", "--noheader", "-P", "-o", ",".join(FIELDS)],
                      timeout, "sacct accounting query")
    if not out:
        return {}

    groups: dict[str, list[tuple[int | None, list[str], list[list[str]]]]] = {}
    for line in out.splitlines():
        if not line.strip():
            continue
        row = line.split("|")
        base, dot, step = row[0].partition(".")
        if dot and ("." + step) in SKIP_STEPS:
            continue
        if dot:
            if base in groups:
                groups[base][-1][2].append(row)
        else:
            start = epoch(row[len(FIELDS) - 1]) if len(row) >= len(FIELDS) else None
            groups.setdefault(base, []).append((start, row, []))
    result = {}
    for jobid, candidates in groups.items():
        named = starts is not None and jobid in starts
        target = starts.get(jobid) if named else None
        _start, alloc, steps = max(
            reversed(candidates),
            key=lambda group: (named and group[0] == target,
                               group[0] if group[0] is not None else -1))
        result[jobid] = _from_rows(jobid, alloc, steps)
    return result


def for_job(jobid: str, timeout: float | None) -> SlurmMetrics | None:
    return collect([jobid], timeout).get(jobid)
