from collections.abc import Mapping, Sequence

from . import dcgm
from .dcgm import JobGpuData, job_model
from .jobstats import (
    jobstats_capacity,
    jobstats_detail,
    jobstats_metrics,
    jobstats_per_node,
)
from .models import GPU_LEVEL, NODE_LEVEL, JobRow, ReportContext
from .slurm import JobRecord, Selection, format_window


def _overrides(measured: Mapping[str, float]) -> dict[str, float]:
    catalog = dcgm.catalog()
    return {header: value for header, value in measured.items()
            if header in catalog.spec_by_header
            and header not in catalog.resolved.from_jobstats
            and value is not None}


def build_row(jobid: str, record: JobRecord | None,
              found: JobGpuData = None, level: str | None = None) -> JobRow:
    found = found if found is not None else JobGpuData()
    gpus = record.gpus if record else 0
    stats = record.stats if record else None
    cores, memory = jobstats_capacity(stats)
    measured = found.overall or {}
    per_gpu = found.per_gpu or {}
    return JobRow(
        jobid=jobid,
        user=record.user if record else "?",
        state=record.state if record else "?",
        nodes=record.nodes if record else "-",
        name=record.name if record else "?",
        runtime=record.runtime if record else "-",
        account=record.account if record else "",
        qos=record.qos if record else "",
        partition=record.partition if record else "",
        cluster=record.cluster if record else "",
        queue_wait=record.queue_wait if record else None,
        gpu_model=(record.gpu_model if record else "") or job_model(per_gpu),
        gpus=gpus,
        duration=record.duration if record else None,
        start=record.start if record else None,
        end=record.end if record and not record.unfinished else None,
        found=record is not None,
        cores=cores,
        memory=memory,
        metrics=jobstats_metrics(stats, gpus),
        gpu_rows=(tuple(jobstats_detail(stats))
                  if level in (None, GPU_LEVEL) else ()),
        node_rows=(tuple(jobstats_per_node(stats))
                   if level in (None, NODE_LEVEL) else ()),
        measured=measured,
        overrides=_overrides(measured),
        per_gpu=per_gpu,
        per_node=found.per_node or {},
        model=job_model(per_gpu),
        failed=found.failed or {},
    )


def build_rows(jobids: Sequence[str], records: Mapping[str, JobRecord],
               dcgm_data: Mapping, level: str | None = None) -> list[JobRow]:
    return [build_row(jid, records.get(jid),
                      JobGpuData(*dcgm_data.get(jid, ())), level)
            for jid in jobids]


def any_unfinished(records: Mapping[str, JobRecord]) -> bool:
    return any(record.unfinished for record in records.values())


def build_context(selection: Selection, desc: str,
                  records: Mapping[str, JobRecord]) -> ReportContext:
    if selection.jobids:
        return ReportContext(
            desc=desc,
            owners=tuple(sorted({r.user for r in records.values() if r.user})),
            accounts=tuple(sorted({r.account for r in records.values() if r.account})),
            partitions=tuple(sorted({r.partition for r in records.values() if r.partition})),
            explicit_jobids=True,
            unfinished=any_unfinished(records),
        )
    dated = selection.days is not None or selection.lastn is not None
    return ReportContext(
        desc=desc,
        user=selection.user or "(all users)",
        account=selection.account or "(all accounts)",
        partition=selection.partition or "(all partitions)",
        window=format_window(*selection.window()) if dated else "",
    )
