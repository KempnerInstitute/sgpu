import sys
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

from .cpu import SUMMARY_FIELDS as HOST_COLUMNS
from .cpu import host_stats, summary_failures
from .errors import ScopeError
from .jobstats import HOST_FIGURES, jobstats_metrics
from .nvml import SUMMARY_FIELDS as GPU_COLUMNS
from .nvml import per_gpu_stats
from .prometheus import Fetch, PrometheusClient, failure
from .slurm import JobRecord


def stats_dict(duration: int, *node_maps: dict[str, dict]) -> dict:
    nodes: dict[str, dict] = {}
    for node_map in node_maps:
        for node, fields in node_map.items():
            nodes.setdefault(node, {}).update(fields)
    return {"total_time": duration, "nodes": nodes} if nodes else {}


def synthesize_stats(record: JobRecord, client: PrometheusClient,
                     timeout: float | None = None,
                     average: bool = False,
                     failed: dict[str, str] | None = None) -> dict:
    """The job's stats from Prometheus, asked as one fetch (see :class:`Fetch`). A host or GPU
    query that fails adds why to ``failed``, when given, under its field."""
    if not (record.jobid_raw and record.duration and record.duration > 0):
        return {}
    client = Fetch(client)
    maps = [host_stats(record.jobid_raw, record.duration, record.end, client, timeout, failed)]
    if record.gpus:
        maps.append(per_gpu_stats(record.jobid_raw, record.duration, record.end,
                                  client, timeout,
                                  instant=record.unfinished and not average, failed=failed))
    return stats_dict(record.duration, *maps)


def needs_fill(record: JobRecord, force: bool = False) -> bool:
    return bool(force or (record.state == "RUNNING" and not record.stats))


def fill_running(records: dict[str, JobRecord], jobids, client: PrometheusClient,
                 timeout: float | None = None, workers: int = 1,
                 force: bool = False, average: bool = False,
                 failed: dict[str, dict[str, str]] | None = None) -> int:
    """Fills the summary of each job of ``jobids`` that needs one from Prometheus; the count
    filled. ``failed``, when given, gets by job and field why a query failed."""
    pending = [records[jid] for jid in jobids
               if jid in records and needs_fill(records[jid], force)]
    if not pending:
        return 0
    lost: dict[str, dict[str, str]] = {record.jobid: {} for record in pending}

    def synthesized(record: JobRecord) -> tuple[JobRecord, dict]:
        return record, synthesize_stats(record, client, timeout, average, lost[record.jobid])

    if workers > 1 and len(pending) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(pending))) as pool:
            results = list(pool.map(synthesized, pending))
    else:
        results = [synthesized(record) for record in pending]
    filled = 0
    for record, stats in results:
        if stats:
            record.stats = stats
            filled += 1
    if failed is not None:
        failed.update({jid: why for jid, why in lost.items() if why})
    return filled


def slurm_host_map(metrics, duration: int) -> dict[str, dict]:
    fields = {}
    if metrics.total_cpu_s is not None and metrics.cpu_time_s:
        cores = metrics.cpu_time_s / duration if duration else 0
        if cores:
            fields["total_time"] = metrics.total_cpu_s
            fields["cpus"] = int(round(cores))
    if metrics.used_mem_bytes is not None and metrics.req_mem_bytes:
        fields["used_memory"] = metrics.used_mem_bytes
        fields["total_memory"] = metrics.req_mem_bytes
    return {SLURM_NODE: fields} if fields else {}


SLURM_NODE = "(slurm)"


def accounted(metrics, record: JobRecord) -> bool:
    return bool(metrics.total_cpu_s)


def apply_slurm_host(records: dict[str, JobRecord], jobids,
                     timeout: float | None = None, override: bool = False,
                     failed: dict[str, dict[str, str]] | None = None) -> int:
    """Gives each record of ``jobids`` that Slurm accounting is asked for its host figures;
    the count given.

    ``failed``, when given, gets by job and host field why the accounting query failed. That
    reason replaces an earlier one when ``override`` makes Slurm the one source of the fields;
    otherwise it is given only to the fields that have no reason yet.
    """
    from . import extra_metric
    pending = [jid for jid in jobids if jid in records
               and (override or not has_host_fields(records[jid]))]
    if not pending:
        return 0
    try:
        found = extra_metric.collect(pending, timeout,
                                     starts={jid: records[jid].start for jid in pending})
    except (ScopeError, OSError, ValueError) as exc:
        found = {}
        if failed is not None:
            why = "the Slurm accounting query failed: %s" % failure(exc)
            for jid in pending:
                lost = failed.setdefault(jid, {})
                for field in HOST_FIGURES:
                    if override or field not in lost:
                        lost[field] = why
    filled = 0
    for jid in pending:
        record, metrics = records[jid], found.get(jid)
        nodes = ({} if metrics is None or not accounted(metrics, record)
                 else slurm_host_map(metrics, record.duration or 0))
        if not nodes and not override:
            continue
        stats = dict(record.stats or {})
        stats.setdefault("total_time", record.duration or 0)
        merged = {node: dict(fields) for node, fields
                  in (stats.get("nodes") or {}).items()}
        if override:
            for fields in merged.values():
                for key in HOST_FIGURES:
                    fields.pop(key, None)
            merged = {node: fields for node, fields in merged.items() if fields}
        merged.update(nodes)
        stats["nodes"] = merged
        record.stats = stats
        filled += 1 if nodes else 0
    return filled


SUMMARY_COLUMNS = {**HOST_COLUMNS, **GPU_COLUMNS}


def figure_failures(record: JobRecord, lost: Mapping[str, str]) -> dict[str, str]:
    """By summary column, why ``record`` has no figure for it: a host or GPU query it is
    worked out from failed, as ``lost`` gives by field, and no other source, such as Slurm
    accounting, gave the record that figure."""
    if not lost:
        return {}
    known = jobstats_metrics(record.stats, record.gpus).known()
    return {header: why for header, why in summary_failures(lost, SUMMARY_COLUMNS).items()
            if header not in known}


def has_host_fields(record: JobRecord) -> bool:
    """Whether a node of the record's summary holds a host figure, which jobstats then works
    CPU% and MEM% out over, so that Slurm's totals for the whole job are not added beside it."""
    for node in ((record.stats or {}).get("nodes") or {}).values():
        if any(key in node for key in HOST_FIGURES):
            return True
    return False


def note_missing_host_series(records: dict[str, JobRecord], jobids) -> None:
    blind = [jid for jid in jobids if jid in records
             and records[jid].state == "RUNNING"
             and not has_host_fields(records[jid])]
    if not blind:
        return
    print("note: %d running job(s) have no CPU%%/MEM%%: no cgroup_* series covers them.\n"
          "      A running job has no stored summary (Slurm writes it at job end), so those\n"
          "      columns can only come from the cgroup exporter. Run 'sgpu scope probe' to\n"
          "      see how many hosts it reports on." % len(blind), file=sys.stderr)


def note_offline_gap(records: dict[str, JobRecord], jobids) -> None:
    running = [jid for jid in jobids
               if jid in records and records[jid].state == "RUNNING" and not records[jid].stats]
    if running:
        print("note: %d running job(s) have no stored utilization summary yet, and no Prometheus\n"
              "      endpoint is configured to reconstruct it, so their utilization columns are\n"
              "      blank. See 'sgpu scope config'." % len(running), file=sys.stderr)
