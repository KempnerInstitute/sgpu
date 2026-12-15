import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from .. import _epoch, _whole
from . import config, source
from . import dcgm as _dcgm
from .cpu import host_stats_many
from .dcgm import (
    MODEL_KEY,
    MetricSpec,
    applicable_derived,
    columns_for,
    ownership_clip,
    window_query,
)
from .errors import NoRunningJob, ScopeError, SlurmFailed
from .job_ave_stats import stats_dict
from .ownership import job_id, note_malformed
from .prometheus import Fetch, PrometheusClient, failure, warn_unknown
from .slurm import JobRecord, expand_nodelist, note_floor, run_capture

RunningJob = dict[str, Any]
RunningMetrics = dict[int, dict[str, dict[str, float | None]]]

SQUEUE_FORMAT = "%A|%i|%u|%N|%g|%b|%C|%S|%a|%P|%j"

SQUEUE_FIELD_COUNT = SQUEUE_FORMAT.count("|") + 1

class Gpu(NamedTuple):
    uuid: str
    jobid: int
    host: str
    minor: int
    label: str
    model: str = ""

    @property
    def csv_id(self) -> str:
        return self.label.split(" ", 1)[1]


@dataclass
class RunningSelection:
    jobids: list[str] = field(default_factory=list)
    partition: str | None = None
    account: str | None = None
    user: str | None = None
    min_elapsed: int = 600

    def describe(self) -> str:
        if self.jobids:
            return "%d job ID(s)" % len(self.jobids)
        parts = ["running"]
        if self.min_elapsed > 0:
            parts.append("longer than %s" % format_duration(self.min_elapsed))
        return ", ".join(parts)

    def describe_filters(self) -> str:
        if self.jobids:
            return self.describe()
        parts = ["user %s" % self.user if self.user else "all users"]
        if self.account:
            parts.append("account %s" % self.account)
        if self.partition:
            parts.append("partition %s" % self.partition)
        return ", ".join(parts + [self.describe()])

    def widening_hints(self) -> list[str]:
        hints = []
        if self.min_elapsed > 0:
            hints.append("set --min-elapsed 0s to include jobs that just started")
        if self.account:
            hints.append("drop -A to search every account")
        if self.partition:
            hints.append("drop -p to search every partition")
        return hints


def default_running_specs() -> list[MetricSpec]:
    return list(_dcgm.catalog().default_specs)


def extended_running_specs() -> list[MetricSpec]:
    return default_running_specs() + [
        s for s in _dcgm.catalog().all_specs if s.group == "all" and s.reducer != "delta"]


parse_duration = config.parse_duration

format_duration = config.format_duration


def parse_start_time(start_time: str) -> tuple[int | None, int | None]:
    started = _epoch.read_time(start_time, "%Y-%m-%dT%H:%M:%S")
    if started is None:
        return None, None
    epoch = int(time.mktime(started))
    return epoch, int(time.time()) - epoch


def parse_squeue(stdout: str) -> dict[int, RunningJob]:
    jobs: dict[int, RunningJob] = {}
    for line in stdout.strip().split("\n"):
        if not line or line.startswith("JOBID"):
            continue
        parts = line.split("|", SQUEUE_FIELD_COUNT - 1)
        if len(parts) < SQUEUE_FIELD_COUNT:
            continue
        (raw_id, disp_id, user, nodelist, group, gres, cpus, start_time,
         account, partition, name) = parts
        try:
            raw_jobid = int(raw_id)
        except ValueError:
            continue
        start_epoch, elapsed = parse_start_time(start_time)
        jobs[raw_jobid] = {
            "jobid": disp_id,
            "user": user,
            "node": nodelist,
            "group": group,
            "name": name,
            "gres": gres,
            "cpus": cpus,
            "account": account,
            "partition": partition,
            "start_time": start_time,
            "start_epoch": start_epoch,
            "elapsed_seconds": elapsed,
        }
    return jobs


def job_sort_key(job: RunningJob) -> tuple[int, int]:
    base, _, index = str(job["jobid"]).partition("_")
    try:
        base_n = int(base)
    except ValueError:
        return (sys.maxsize, 0)
    try:
        index_n = int(index) if index else -1
    except ValueError:
        index_n = -1
    return (base_n, index_n)


def fetch_jobs(selection: RunningSelection, timeout: float | None) -> dict[int, RunningJob]:
    """The running jobs squeue lists for ``selection``.

    A named job that squeue refuses with a failed exit is not running. A squeue that does not
    answer within ``timeout`` is an error, never a sign that the named jobs have finished.
    """
    cmd = ["squeue", "-h", "-o", SQUEUE_FORMAT]
    if selection.jobids:
        cmd += ["-j", ",".join(selection.jobids)]
        try:
            out = run_capture(cmd, timeout, "squeue query")
        except SlurmFailed:
            out = None
        jobs = parse_squeue(out) if out else {}
        if not jobs:
            raise NoRunningJob(
                "no running job matches %s.\nIf it has already finished, the historical "
                "views cover it: sgpu scope -j %s" % (", ".join(selection.jobids),
                                                    selection.jobids[0]))
        return jobs

    cmd += ["-t", "RUNNING"]
    if selection.partition:
        cmd += ["-p", selection.partition]
    if selection.account:
        cmd += ["-A", selection.account]
    if selection.user:
        cmd += ["-u", selection.user]
    jobs = parse_squeue(run_capture(cmd, timeout, "squeue query") or "")
    return filter_by_elapsed(jobs, selection.min_elapsed)


def filter_by_elapsed(jobs: dict[int, RunningJob], min_seconds: int) -> dict[int, RunningJob]:
    kept = {}
    for raw_jobid, job in jobs.items():
        elapsed = job["elapsed_seconds"]
        if elapsed is None:
            print("note: no usable start time for job %s" % job["jobid"], file=sys.stderr)
            note_floor(False)
            continue
        if elapsed > min_seconds:
            kept[raw_jobid] = job
        note_floor(elapsed > min_seconds)
    return kept


def gpu_labels(found: list[tuple[str, int, str, int]]) -> dict[str, str]:
    siblings = defaultdict(list)
    for uuid, jobid, host, minor in found:
        if uuid.startswith("MIG-"):
            siblings[(jobid, host, minor)].append(uuid)

    labels = {}
    for uuid, jobid, host, minor in found:
        if not uuid.startswith("MIG-"):
            labels[uuid] = "GPU %d" % minor
            continue
        peers = sorted(siblings[(jobid, host, minor)])
        labels[uuid] = ("MIG %d.%d" % (minor, peers.index(uuid))
                        if len(peers) > 1 else "MIG %d" % minor)
    return labels


def discover_gpus(client: PrometheusClient, jobs: dict[int, RunningJob],
                  timeout: float | None) -> dict[str, Gpu]:
    try:
        series = client.query(config.gpu_join(), int(time.time()), timeout)
    except Exception as exc:
        raise ScopeError("could not read GPU ownership from Prometheus: %s" % exc)

    found = []
    misplaced = 0
    malformed = []
    for entry in series:
        labels = entry.get("metric", {})
        uuid = labels.get("uuid")
        minor = labels.get("minor_number")
        if not uuid or minor is None:
            continue
        try:
            jobid = job_id(entry["value"][1])
        except (KeyError, TypeError, IndexError):
            continue
        if jobid is None:
            malformed.append(uuid)
            continue
        if jobid not in jobs:
            continue
        host = config.host_of(labels)
        if not _on_job_nodes(jobs[jobid], host, timeout):
            misplaced += 1
            continue
        try:
            found.append((uuid, jobid, host, int(minor), labels.get("name", "")))
        except ValueError:
            continue

    note_malformed(config.gpu_join(), malformed)
    if misplaced:
        print("note: ignored %d GPU(s) that claimed a job Slurm places on another node;\n"
              "      %s disagrees with the job's node list, so those cards would have\n"
              "      reported another job's work. Run 'sgpu scope probe --coverage' to check\n"
              "      whether that mapping is stale." % (misplaced, config.gpu_join()),
              file=sys.stderr)

    claimed = {jobid for _u, jobid, *_rest in found}
    unclaimed = {raw for raw in jobs if raw not in claimed}
    recovered, unlabelled = _fallback_gpus(client, jobs, unclaimed, timeout)
    note_malformed("the %s label" % config.gpu_job_label(), unlabelled)
    if recovered:
        print("note: %d job(s) resolved through the %s label instead; %s named no card "
              "for them.\n      Both mappings are live; this one answered."
              % (len({f[1] for f in recovered}), config.gpu_job_label(),
                 config.gpu_join()), file=sys.stderr)
        found.extend(recovered)

    display = gpu_labels([f[:4] for f in found])
    return {uuid: Gpu(uuid, jobid, host, minor, display[uuid], model)
            for uuid, jobid, host, minor, model in found}


def _fallback_gpus(client: PrometheusClient, jobs: dict[int, RunningJob], unclaimed: set,
                   timeout: float | None) -> tuple[list[tuple], list[str]]:
    """The cards the job label gives to ``unclaimed`` jobs, and the cards whose label is no job id."""
    label = config.gpu_job_label()
    if not (label and unclaimed):
        return [], []
    series = config.gpu_job_label_series()
    try:
        rows = client.query('%s{%s!=""}' % (series, label), int(time.time()), timeout)
    except Exception:
        return [], []
    out = []
    malformed = []
    for entry in rows:
        labels = entry.get("metric", {})
        gpu = _dcgm.gpu_from_series(labels)
        if gpu is None:
            continue
        jobid = job_id(labels.get(label))
        if jobid is None:
            malformed.append(gpu["uuid"])
            continue
        if jobid not in unclaimed:
            continue
        if not _on_job_nodes(jobs[jobid], gpu["node"], timeout):
            continue
        try:
            out.append((gpu["uuid"], jobid, gpu["node"], int(gpu["minor"]), gpu["model"]))
        except ValueError:
            continue
    return out, malformed


_JOB_NODES: dict[str, frozenset] = {}


def _on_job_nodes(job: RunningJob, host: str, timeout: float | None) -> bool:
    nodelist = str(job.get("node") or "")
    if nodelist not in _JOB_NODES:
        _JOB_NODES[nodelist] = frozenset(
            config.short_host(node) for node in expand_nodelist(nodelist, timeout))
    allowed = _JOB_NODES[nodelist]
    return not allowed or config.short_host(host) in allowed


def requested_gpus(job: RunningJob) -> bool:
    return "gpu" in str(job.get("gres") or "").lower()


def note_missing_gpu_join(jobs: dict[int, RunningJob], gpus: dict[str, "Gpu"]) -> None:
    served = {gpu.jobid for gpu in gpus.values()}
    blind = [job for raw, job in jobs.items()
             if requested_gpus(job) and raw not in served]
    if not blind:
        return
    label = config.gpu_job_label()
    mappings = ("Neither %s nor the %s label names these jobs.\n"
                "      Run 'sgpu scope probe --coverage' to see whether those mappings are "
                "stale." % (config.gpu_join(), label) if label else
                "%s is the only job-to-card mapping, and nothing in it names these jobs.\n"
                "      Run 'sgpu scope probe --coverage' to see whether that mapping is stale."
                % config.gpu_join())
    print("note: %d running job(s) hold GPUs that no card reports; every GPU column is\n"
          "      blank for them, which is a gap in the telemetry and not an idle job.\n"
          "      %s" % (len(blind), mappings), file=sys.stderr)


def _uuid_regex(uuids) -> str:
    return "^(" + "|".join(uuids) + ")$"


def _store(results: RunningMetrics, gpus: dict[str, Gpu], spec: MetricSpec,
           series: list[dict], jobid: int | None = None) -> None:
    for entry in series:
        uuid = entry["metric"].get(spec.uuid_label)
        gpu = gpus.get(uuid)
        if gpu is None:
            continue
        if jobid is not None and gpu.jobid != jobid:
            continue
        try:
            reading = _whole.sample(entry["value"][1])
        except (KeyError, IndexError, TypeError):
            reading = None
        results[gpu.jobid][uuid][spec.key] = _dcgm.scaled(spec, reading)


def _summary_failed(failed: dict[int, dict[str, str]] | None, jobid: int, spec: MetricSpec,
                    exc: Exception) -> None:
    if failed is not None:
        failed.setdefault(jobid, {})[spec.header] = ("the %s summary query failed: %s"
                                                     % (spec.header, failure(exc)))


def collect_instant(client: PrometheusClient, gpus: dict[str, Gpu],
                    specs: list[MetricSpec], timeout: float | None,
                    failed: dict[int, dict[str, str]] | None = None) -> RunningMetrics:
    """Each card's newest reading of each metric. A query that fails adds why to ``failed``,
    when given, by job and header, for every job of ``gpus``."""
    results: RunningMetrics = defaultdict(lambda: defaultdict(dict))
    regex = _uuid_regex(gpus)
    fetch = Fetch(client)
    for spec in specs:
        query = '%s{%s=~"%s"}' % (spec.metric, spec.uuid_label, regex)
        try:
            series = fetch.query(query, int(time.time()), timeout)
        except Exception as exc:
            for jobid in sorted({gpu.jobid for gpu in gpus.values()}):
                _summary_failed(failed, jobid, spec, exc)
            continue
        _store(results, gpus, spec, series)
    add_derived(results, specs)
    return results


def collect_averaged(client: PrometheusClient, jobs: dict[int, RunningJob],
                     gpus: dict[str, Gpu], specs: list[MetricSpec],
                     timeout: float | None, workers: int,
                     failed: dict[int, dict[str, str]] | None = None) -> RunningMetrics:
    """Each card's mean of each metric over its job's run, a fetch per job (see
    :class:`Fetch`). A query that fails adds why to ``failed``, when given, by job and
    header."""
    results: RunningMetrics = defaultdict(lambda: defaultdict(dict))
    by_job = defaultdict(list)
    for uuid, gpu in gpus.items():
        by_job[gpu.jobid].append(uuid)

    tasks = []
    for jobid, uuids in by_job.items():
        window = jobs[jobid].get("elapsed_seconds")
        if not window or window <= 0:
            print("note: skipping average for job %s: unknown runtime" % jobs[jobid]["jobid"],
                  file=sys.stderr)
            continue
        for spec in specs:
            tasks.append((jobid, uuids, window, spec))
    if not tasks:
        return results
    fetches = {jobid: Fetch(client) for jobid in by_job}

    def run(task):
        jobid, uuids, window, spec = task
        query = window_query(spec, uuids, window, clip=clip_to_job(spec, jobid, uuids))
        try:
            return task, fetches[jobid].query(query, int(time.time()), timeout), None
        except Exception as exc:
            return task, [], exc

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(tasks)))) as pool:
        for task, series, lost in pool.map(run, tasks):
            jobid, _uuids, _window, spec = task
            if lost is not None:
                _summary_failed(failed, jobid, spec, lost)
            _store(results, gpus, spec, series, jobid=jobid)

    add_derived(results, specs)
    return results


def clip_to_job(spec: MetricSpec, raw_jobid: int, uuids=()) -> str | None:
    return ownership_clip(spec.uuid_label, raw_jobid, uuids)


def add_derived(results: RunningMetrics, specs: list[MetricSpec]) -> None:
    derived = applicable_derived(specs)
    if not derived:
        return
    for per_gpu in results.values():
        for values in per_gpu.values():
            for column in derived:
                values[column.key] = column.fn(values)


def timeseries_step(elapsed: int, sampling_period: int,
                    requested: int | None = None) -> int:
    if requested:
        return max(1, requested)
    return max(sampling_period, elapsed // 10000 + 1)


def range_window(start: int, end: int, window: int | None, sampling_period: int,
                 requested: int | None = None) -> tuple[int, int]:
    begin = max(start, end - window) if window else start
    step = timeseries_step(end - begin, sampling_period, requested)
    if window:
        begin = start + ((begin - start) // step) * step
    return begin, step


def collect_timeseries(client: PrometheusClient, jobs: dict[int, RunningJob],
                       gpus: dict[str, Gpu], specs: list[MetricSpec],
                       timeout: float | None, workers: int,
                       step: int | None = None,
                       window: int | None = None,
                       failed: dict[int, dict[str, str]] | None = None
                       ) -> dict[str, dict[int, dict]]:
    """Each card's samples by stamp, a fetch per job (see :class:`Fetch`). A query that fails
    is warned about, and added to ``failed``, when given, by job and header.

    A reading that is not a number is kept as NaN, an invalid reading, where no series of the
    card gave a number at that stamp, so a metric answered with no valid reading is told apart
    from one that no series answered for, which has no cell. A number always wins over NaN.
    """
    by_job = defaultdict(list)
    for gpu in gpus.values():
        by_job[gpu.jobid].append(gpu)

    tasks = []
    for jobid, job_gpus in by_job.items():
        job = jobs[jobid]
        start, elapsed = job.get("start_epoch"), job.get("elapsed_seconds")
        if not start or not elapsed or elapsed <= 0:
            print("note: skipping timeseries for job %s: unknown runtime" % job["jobid"],
                  file=sys.stderr)
            continue
        regex = _uuid_regex(g.uuid for g in job_gpus)
        end = start + elapsed
        start, span = range_window(start, end, window, client.sampling_period, step)
        for spec in specs:
            tasks.append((jobid, regex, start, end, span, spec))

    samples: dict[str, dict[int, dict]] = defaultdict(lambda: defaultdict(dict))
    if not tasks:
        return samples
    fetches = {jobid: Fetch(client) for jobid in by_job}

    def run(task):
        jobid, regex, start, end, span, spec = task
        query = '%s{%s=~"%s"}' % (spec.metric, spec.uuid_label, regex)
        try:
            return task, fetches[jobid].query_range(query, start, end, span, timeout), ""
        except Exception as exc:
            return task, [], failure(exc)

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(tasks)))) as pool:
        for task, results, lost in pool.map(run, tasks):
            jobid, _regex, _start, _end, _span, spec = task
            if lost:
                why = {spec.header: "the %s range query failed: %s" % (spec.header, lost)}
                warn_unknown(jobs[jobid]["jobid"], why)
                if failed is not None:
                    failed.setdefault(jobid, {}).update(why)
            for series in results:
                uuid = series["metric"].get(spec.uuid_label)
                gpu = gpus.get(uuid)
                if gpu is None or gpu.jobid != jobid:
                    continue
                for stamp, raw in series.get("values", []):
                    epoch, reading = _epoch.instant(stamp), _whole.sample(raw)
                    if epoch is None:
                        continue
                    value = _dcgm.scaled(spec, reading)
                    if value is None:
                        samples[uuid][epoch].setdefault(spec.key, math.nan)
                    else:
                        samples[uuid][epoch][spec.key] = value
    return samples


build_columns = columns_for


def aggregate_by_job(metrics: RunningMetrics, specs: list[MetricSpec],
                     ) -> dict[int, dict[str, float | None]]:
    per_job: dict[int, dict[str, float | None]] = {}
    derived = applicable_derived(specs)
    for raw_jobid, by_uuid in metrics.items():
        keyed: dict[str, float | None] = {}
        for spec in specs:
            values = [v[spec.key] for v in by_uuid.values()
                      if v.get(spec.key) is not None]
            if not values:
                continue
            keyed[spec.key] = (sum(values) if spec.agg == "sum"
                               else max(values) if spec.agg == "max"
                               else sum(values) / len(values))
        for column in derived:
            computed = column.fn(keyed)
            if computed is not None:
                keyed[column.key] = computed
        headed = by_header(keyed, specs)
        headed.update({d.header: keyed[d.key] for d in derived if d.key in keyed})
        per_job[raw_jobid] = headed
    return per_job


def by_header(keyed: dict, specs: list[MetricSpec]) -> dict[str, float | None]:
    return {spec.header: keyed[spec.key] for spec in specs if spec.key in keyed}


def per_gpu_by_node_minor(metrics: RunningMetrics, gpus: dict[str, Gpu],
                          specs: list[MetricSpec],
                          ) -> dict[int, dict[tuple[str, str], dict[str, float | None]]]:
    derived = applicable_derived(specs)
    out: dict[int, dict[tuple[str, str], dict[str, float | None]]] = defaultdict(dict)
    for uuid, gpu in gpus.items():
        keyed = metrics.get(gpu.jobid, {}).get(uuid)
        if not keyed:
            continue
        values = by_header(keyed, specs)
        values.update({d.header: keyed[d.key] for d in derived if d.key in keyed})
        values[MODEL_KEY] = gpu.model
        out[gpu.jobid][(gpu.host, str(gpu.minor))] = values
    return out


def per_node_pooled(metrics: RunningMetrics, gpus: dict[str, Gpu],
                    specs: list[MetricSpec],
                    ) -> dict[int, dict[str, dict[str, float | None]]]:
    by_job_node: dict[int, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    models: dict[tuple[int, str], set] = defaultdict(set)
    for uuid, gpu in gpus.items():
        keyed = metrics.get(gpu.jobid, {}).get(uuid)
        if not keyed:
            continue
        by_job_node[gpu.jobid][gpu.host][uuid] = by_header(keyed, specs)
        models[(gpu.jobid, gpu.host)].add(gpu.model)

    out: dict[int, dict[str, dict[str, float | None]]] = defaultdict(dict)
    for jobid, nodes in by_job_node.items():
        for host, per_uuid in nodes.items():
            pooled = _dcgm.pool_and_derive(per_uuid, specs, list(per_uuid))
            seen = models[(jobid, host)]
            pooled[MODEL_KEY] = next(iter(seen)) if len(seen) == 1 else ""
            out[jobid][host] = pooled
    return out


def host_stats_for(jobs: dict[int, RunningJob], client: PrometheusClient,
                   timeout: float | None = None,
                   failed: dict[str, str] | None = None) -> dict[int, dict]:
    at = int(time.time())
    elapsed_by_job = {raw: job["elapsed_seconds"] for raw, job in jobs.items()
                      if (job.get("elapsed_seconds") or 0) > 0}
    return host_stats_many(elapsed_by_job, at, client, timeout, failed)


def running_records(jobs: dict[int, RunningJob], gpus: dict[str, Gpu],
                 metrics: RunningMetrics, specs: list[MetricSpec],
                 client: PrometheusClient,
                 timeout: float | None = None,
                 hosts: dict[int, dict] | None = None) -> dict[str, JobRecord]:
    gpus_per_job: dict[int, list[Gpu]] = defaultdict(list)
    for gpu in gpus.values():
        gpus_per_job[gpu.jobid].append(gpu)

    if hosts is None:
        hosts = host_stats_for(jobs, client, timeout)

    records: dict[str, JobRecord] = {}
    for raw_jobid, job in jobs.items():
        elapsed = job.get("elapsed_seconds")
        start = job.get("start_epoch")
        stats = stats_dict(elapsed or 0, hosts.get(raw_jobid, {}),
                           _gpu_node_map(gpus_per_job[raw_jobid],
                                         metrics.get(raw_jobid, {})))
        records[job["jobid"]] = JobRecord(
            jobid=job["jobid"],
            state="RUNNING",
            name=job.get("name", "?"),
            runtime=format_elapsed(elapsed),
            nodes=str(len({g.host for g in gpus_per_job[raw_jobid]}) or 1),
            gpus=len(gpus_per_job[raw_jobid]),
            stats=stats,
            start=start,
            end=(start + elapsed) if start and elapsed else int(time.time()),
            duration=elapsed,
            jobid_raw=str(raw_jobid),
            cluster="",
            user=job.get("user", "?"),
            account=job.get("account", ""),
            partition=job.get("partition", ""),
            nodelist=str(job.get("node") or ""),
        )
    return records


def _gpu_node_map(job_gpus: list[Gpu], by_uuid: dict[str, dict]) -> dict[str, dict]:
    nodes: dict[str, dict] = {}
    for gpu in job_gpus:
        values = by_uuid.get(gpu.uuid, {})
        for column, jobstats_field in source.JOBSTATS_COLUMNS.items():
            spec = _dcgm.catalog().spec_by_header.get(column)
            if spec is None:
                continue
            value = values.get(spec.key)
            if value is None:
                continue
            if spec.scale and spec.scale != 1:
                value = value / spec.scale
            nodes.setdefault(gpu.host, {}).setdefault(jobstats_field, {})[str(gpu.minor)] = value
    return nodes


def format_elapsed(seconds: int | None) -> str:
    if not seconds or seconds < 0:
        return "-"
    days, rest = divmod(int(seconds), 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    stamp = "%02d:%02d:%02d" % (hours, minutes, secs)
    return "%d-%s" % (days, stamp) if days else stamp
