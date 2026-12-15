import contextlib
import fnmatch
import io
import math
import re
import sys
import time
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from sgpu import _cliutil, _whole
from sgpu.scope import config, cpu, dcgm, running, slurm, store, timeseries
from sgpu.scope.errors import ScopeError
from sgpu.scope.prometheus import Fetch, PrometheusClient, failure


def known_partitions(timeout: float | None) -> list[str]:
    out = slurm.run_capture(["sinfo", "-h", "-o", "%R"], timeout, "sinfo", soft=True)
    return sorted({line.strip() for line in (out or "").splitlines() if line.strip()})


def resolve_partitions(patterns: Sequence[str], known: Sequence[str]) -> list[str]:
    out: list[str] = []
    for pattern in patterns:
        matched = fnmatch.filter(known, pattern) if any(
            ch in pattern for ch in "*?[") else ([pattern] if pattern in known else [])
        for name in matched:
            if name not in out:
                out.append(name)
    return out


def metric_keys(cfg) -> list[str]:
    """The GPU and host metrics a pass asks Prometheus for, as scrape_windows records them."""
    return store.scoped_metrics((spec.key for spec in cfg.metrics.extended),
                                (spec.key for spec in cfg.metrics.host_extended))


def _stamp(epoch: int) -> str:
    return time.strftime(slurm.TIMESTAMP_FORMAT, time.localtime(epoch))


REQUEUED = "REQUEUED"

SACCT_HINTS = slurm.Hints(
    sacct_timeout="raise the cap with --sacct-timeout SECONDS (--sacct-timeout 0 disables it).")


def user_runs(user: str | None, began: int, ended: int,
              partitions: Sequence[str], timeout: float | None,
              all_users: bool = False, unreadable: list[str] | None = None) -> list[object]:
    cmd = ["sacct", "-X", "-D", "-P", "--noheader", "--units=G",
           "-s", ",".join(slurm.FINISHED_STATES + (REQUEUED,)),
           "-S", _stamp(began), "-E", _stamp(ended)]
    cmd += ["-a"] if all_users else ["-u", user or ""]
    if partitions:
        cmd += ["-r", ",".join(partitions)]
    cmd += slurm.FETCH_FORMAT
    with slurm.hints_for(SACCT_HINTS):
        out = slurm.run_capture(cmd, timeout, "sacct")
    return _ended_gpu_runs(out or "", unreadable)


def _ended_gpu_runs(out: str, unreadable: list[str] | None = None) -> list[object]:
    """The ended GPU runs in sacct's FETCH_FIELDS answer.

    Why each line that is not a record could not be read goes to ``unreadable``, or to stderr
    when it is None.
    """
    runs = []
    problems: list[str] = []
    for line in out.split("\n"):
        holder: dict[str, object] = {}
        problems += slurm._parse_fetch_lines(line, holder)
        runs.extend(holder.values())
    if unreadable is None:
        slurm.note_unreadable(problems)
    else:
        unreadable.extend(problems)
    return [r for r in runs if getattr(r, "gpus", 0)
            and (r.state == REQUEUED or not r.unfinished) and r.start and r.end]


JOBS_PER_SACCT = 200


def runs_of_jobs(jobids: Sequence[str], timeout: float | None,
                 unreadable: list[str] | None = None) -> list[object]:
    """Every ended GPU run of these jobs, one per placement.

    No `-s`: with `-j` it drops jobs outside the default window. ``unreadable`` is as for
    :func:`_ended_gpu_runs`.
    """
    seen: dict[tuple[int, int], object] = {}
    ids = list(dict.fromkeys(str(j).strip() for j in jobids if str(j).strip()))
    for at in range(0, len(ids), JOBS_PER_SACCT):
        cmd = ["sacct", "-X", "-D", "-P", "--noheader", "--units=G",
               "-j", ",".join(ids[at:at + JOBS_PER_SACCT]), *slurm.FETCH_FORMAT]
        with slurm.hints_for(SACCT_HINTS):
            out = slurm.run_capture(cmd, timeout, "sacct")
        for record in _ended_gpu_runs(out or "", unreadable):
            seen.setdefault((int(record.jobid_raw), record.start), record)
    return sorted(seen.values(), key=lambda r: (r.end, int(r.jobid_raw)))


class RunData(NamedTuple):
    job: store.Job
    cards: list[store.Card]
    nodes: list[store.NodeAlloc]
    fragments: list[store.Fragment]
    figures: list[store.Figure]
    step: int


def header_keys(specs: Sequence, host_specs: Sequence = (),
                derived: Sequence = ()) -> dict[str, str]:
    out = {}
    for group in (specs, host_specs, derived):
        for spec in group:
            header = getattr(spec, "header", "")
            key = getattr(spec, "key", "")
            if header and key:
                out[header] = key
    return out


def fragments_from_series(samples: Mapping[str, Mapping[int, Mapping[str, float]]],
                          level: str, jobid_raw: int, run_start: int, first: int,
                          step: int, end: int,
                          by_header: Mapping[str, str]) -> list[store.Fragment]:
    """Each unit's series of each metric on the run's grid. A reading that is unknown (NaN)
    is a gap, as one that never arrived is: a metric with no other reading has no series."""
    cells = max(0, (end - first) // step) + 1
    building: dict[tuple[str, str], list[float]] = {}
    for unit, by_stamp in samples.items():
        for stamp, values in by_stamp.items():
            index = (int(stamp) - first) // step
            if index < 0 or index >= cells or (int(stamp) - first) % step:
                continue
            for header, value in values.items():
                key = by_header.get(header)
                if not key or value is None:
                    continue
                reading = float(value)
                if math.isnan(reading):
                    continue
                row = building.get((unit, key))
                if row is None:
                    row = building[(unit, key)] = [float("nan")] * cells
                row[index] = reading
    return [store.Fragment(jobid_raw=jobid_raw, run_start=run_start, level=level,
                           unit=unit, metric=key, first_stamp=first, values=values,
                           wide=key in WIDE_KEYS)
            for (unit, key), values in sorted(building.items())]


WIDE_KEYS = ("energy",)


def figures_from_summary(overall: Mapping[str, float],
                         per_gpu: Mapping[tuple[str, str], Mapping[str, float]],
                         per_node: Mapping[str, Mapping[str, float]],
                         host: Mapping[str, Mapping[str, float]],
                         by_header: Mapping[str, str]) -> list[store.Figure]:
    """The summary's figures; an unknown one (see :func:`sgpu._whole.sample`), such as NaN or
    an infinity Prometheus answered, is None, stored as NULL, never a figure."""
    out = []
    for header, value in (overall or {}).items():
        key = by_header.get(header)
        if key:
            out.append(store.Figure("job", "", key, _whole.sample(value)))
    for (node, minor), values in (per_gpu or {}).items():
        for header, value in values.items():
            key = by_header.get(header)
            if key:
                out.append(store.Figure("gpu", store.card_place(node, minor), key,
                                        _whole.sample(value)))
    for node, values in (per_node or {}).items():
        for header, value in values.items():
            key = by_header.get(header)
            if key:
                out.append(store.Figure("node", node, key, _whole.sample(value)))
    for node, values in (host or {}).items():
        for field, value in values.items():
            out.append(store.Figure("host", node, field, _whole.sample(value)))
    return out


def _count(value) -> int:
    """``value`` as a whole number, or 0, as for one never reported, when it is unknown."""
    number = _whole.sample(value)
    return 0 if number is None else int(number)


def node_allocs(jobid_raw: int, run_start: int,
                host: Mapping[str, Mapping[str, float]]) -> list[store.NodeAlloc]:
    return [store.NodeAlloc(jobid_raw=jobid_raw, run_start=run_start, node=node,
                            cpus=_count(values.get("cpus")),
                            total_memory=_count(values.get("total_memory")))
            for node, values in sorted((host or {}).items())]


def job_of(record) -> store.Job:
    return store.Job(
        jobid_raw=int(record.jobid_raw), run_start=record.start, jobid=record.jobid,
        state=record.state, partition=record.partition or "",
        user=record.user or "", account=record.account or "",
        qos=getattr(record, "qos", "") or "",
        gpu_model=record.gpu_model or "", gpus_alloc=record.gpus or 0,
        nodes=_int(record.nodes),
        submitted_at=getattr(record, "submitted", None),
        eligible_at=getattr(record, "eligible", None),
        started_at=record.start, ended_at=record.end,
        elapsed_s=record.duration,
        timelimit_s=getattr(record, "timelimit_s", None),
        timelimit=getattr(record, "timelimit", "") or "",
        cpus_alloc=_int(getattr(record, "cpus", 0)),
        mem_alloc_bytes=_int(getattr(record, "mem_bytes", 0)))


def _answered(client, failures: int, record) -> None:
    """Raise when a request failed since `failures` was read, though a lower layer swallowed it."""
    failed = client.failures - failures
    if failed:
        raise ScopeError(
            "job %s not collected: %d Prometheus request(s) failed, the last with %s. It stays "
            "due, so the next collect asks again"
            % (record.jobid, failed, _cliutil.redact_credentials(client.last_failure)))


def run_grid(record, step: int) -> tuple[int, int]:
    """The first stamp and the step of a run's stored series, on an archive whose step is `step`.

    A run longer than 10,000 steps is stored at the smallest step that fits it in 10,000
    samples, which is what one range query can return.
    """
    return running.range_window(record.start, record.end, None, step, None)


def fetch_run(client, record, specs: Sequence, host_specs: Sequence,
              timeout: float | None, step: int) -> RunData | None:
    """The run's series and figures at the archive's step, or None when Prometheus holds no GPU samples.

    A failed or refused request raises ScopeError instead, so an outage is not archived as a
    run without samples, and so does a join that names the run only on series the cluster
    matcher of ``[site] cluster_label`` leaves out. The run is one fetch (see :class:`Fetch`).
    """
    failures = client.failures
    fetch = Fetch(client)
    jid = record.jobid
    first, step = run_grid(record, step)
    with contextlib.redirect_stderr(io.StringIO()):
        found = next(iter(timeseries.finished_gpu(
            [jid], {jid: record}, list(specs), fetch, timeout, step=step,
            with_host=True, host_specs=list(host_specs))), None)
    if found is None:
        hidden = dcgm.cluster_mismatch(record, fetch, timeout)
        _answered(client, failures, record)
        if hidden:
            raise ScopeError("job %s not collected: %s. It stays due, so the next collect asks "
                             "again" % (record.jobid, hidden))
        return None
    cards = [{"uuid": uuid, "node": node, "minor": minor, "model": model}
             for uuid, (node, minor, model) in sorted(found.gpus.items())]
    summary = dcgm.dcgm_for_job(record, list(specs), fetch, timeout, gpus_found=cards,
                                average=True)
    host = cpu.host_stats(record.jobid_raw, record.duration, record.end, fetch, timeout)
    _answered(client, failures, record)

    gpu_headers = header_keys(specs, (), dcgm.applicable_derived(list(specs)))
    host_headers = header_keys((), host_specs)
    fragments = fragments_from_series(found.gpu, "gpu", record.jobid_raw, record.start,
                                      first, step, record.end, gpu_headers)
    fragments += fragments_from_series(found.host, "host", record.jobid_raw, record.start,
                                       first, step, record.end, host_headers)
    return RunData(
        job=job_of(record),
        cards=[store.Card(jobid_raw=int(record.jobid_raw), run_start=record.start,
                          uuid=card["uuid"], node=card["node"], minor=card["minor"],
                          model=card["model"], mig="." in str(card["minor"]))
               for card in cards],
        nodes=node_allocs(int(record.jobid_raw), record.start, host),
        fragments=fragments,
        figures=figures_from_summary(summary.overall, summary.per_gpu, summary.per_node,
                                     host, gpu_headers),
        step=step)


def window_held(client: PrometheusClient, record: slurm.JobRecord,
                timeout: float | None) -> bool:
    """Whether Prometheus still holds the whole window of ``record``, which :func:`fetch_run`
    answered without samples.

    It does when a series that GPU discovery reads, the join of ``[site] gpu_job_join`` under
    the cluster matcher, or ``gpu_job_label_series`` when ``gpu_job_label`` is set, has a sample
    at the run's start. Retention, by age or by size, removes a server's oldest data first, so
    a server with a sample there holds all that follows. A gap in scraping at that moment reads
    as not held, which keeps what is stored. A query that fails raises ScopeError, so the run
    stays due.
    """
    selectors = ["%s{%s}" % (config.gpu_join(), config.cluster_matcher(record.cluster))]
    if config.gpu_job_label():
        selectors.append(config.gpu_job_label_series())
    for selector in selectors:
        try:
            found = client.query("count(%s)" % selector, record.start, timeout)
        except Exception as exc:
            raise ScopeError(
                "job %s not collected: Prometheus answered no GPU samples for it, and asking "
                "whether Prometheus still holds the run failed: %s. It stays due, so the next "
                "collect asks again" % (record.jobid, failure(exc))) from exc
        if found:
            return True
    return False


def _int(value) -> int:
    """A count Slurm reported, or 0, which the archive reads as unknown, when it is no whole
    number."""
    return _whole.count(value) or 0


SACCT_SLICE_SECONDS = 7 * 86400


def sacct_slices(began: int, ended: int,
                 width: int = SACCT_SLICE_SECONDS) -> list[tuple[int, int]]:
    if ended < began:
        return []
    out = []
    cursor = began
    while cursor <= ended:
        stop = min(cursor + width, ended)
        out.append((cursor, stop))
        if stop >= ended:
            break
        cursor = stop + 1
    return out


def runs_ending_in(began: int, ended: int, partitions: Sequence[str],
                   timeout: float | None, width: int = SACCT_SLICE_SECONDS,
                   report_failures: bool = False):
    seen = {}
    failures = 0
    for slice_began, slice_ended in sacct_slices(began, ended, width):
        unreadable: list[str] = []
        try:
            found = user_runs(None, slice_began, slice_ended, partitions, timeout,
                              all_users=True, unreadable=unreadable)
        except ScopeError as exc:
            failures += 1
            print("sgpu store: sacct %s..%s failed: %s"
                  % (_stamp(slice_began), _stamp(slice_ended), exc), file=sys.stderr)
            continue
        if unreadable:
            failures += 1
            print("sgpu store: sacct %s..%s: %s"
                  % (_stamp(slice_began), _stamp(slice_ended),
                     slurm.unreadable_note(unreadable)), file=sys.stderr)
        for record in found:
            if not (began <= record.end <= ended):
                continue
            seen.setdefault((int(record.jobid_raw), record.start), record)
    runs = sorted(seen.values(), key=lambda r: (r.end, int(r.jobid_raw)))
    return (runs, failures) if report_failures else runs


def month_range(month: str) -> tuple[int, int]:
    text = str(month).strip()
    if not re.fullmatch(r"\d{4}-\d{2}", text, re.ASCII):
        raise ScopeError("--month wants YYYY-MM (got %r)" % month)
    year, mon = int(text[:4]), int(text[5:])
    if not 1 <= mon <= 12:
        raise ScopeError("--month %s: %d is not a month" % (month, mon))
    began, nxt = store._month_bounds(year, mon)
    return began, nxt - 1


def month_slices(month: str, width: int = SACCT_SLICE_SECONDS) -> list[tuple[int, int]]:
    began, ended = month_range(month)
    return sacct_slices(began, ended, width)


def slice_of(month: str, number: int,
             width: int = SACCT_SLICE_SECONDS) -> tuple[int, int] | None:
    if number < 1:
        raise ScopeError("--slice is 1-based (got %r)" % number)
    every = month_slices(month, width)
    return every[number - 1] if number <= len(every) else None


