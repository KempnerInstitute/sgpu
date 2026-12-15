import dataclasses
import math
from collections.abc import Iterable, Mapping, Sequence

from sgpu import _csvtable, _epoch

ID_COLUMNS: tuple[str, ...] = _csvtable.SERIES_IDS


class _Missing:
    __slots__ = ()

    def __repr__(self) -> str:
        return "MISSING"

    def __bool__(self) -> bool:
        return False


MISSING = _Missing()

Value = float | _Missing


def cell_value(raw: str | None) -> Value:
    """A reading, or MISSING for an absent, unparsable or nonfinite (NaN, infinite) cell."""
    value = _csvtable.number(raw)
    return MISSING if value is None else value


def metric_columns(columns: Sequence[str]) -> tuple[str, ...]:
    return tuple(c for c in columns if c not in ID_COLUMNS)


def _gpu_key(gpu: str) -> tuple:
    parts = gpu.split(".")
    try:
        return (0,) + tuple(int(p) for p in parts)
    except ValueError:
        return (1, gpu)


def _epoch_key(sample: "SampleNode") -> tuple[int, int]:
    return (0, sample.epoch) if sample.epoch is not None else (1, 0)


@dataclasses.dataclass(frozen=True)
class SampleNode:
    epoch: int | None
    time: str
    cells: Mapping[str, str]

    @property
    def label(self) -> str:
        return self.time or (str(self.epoch) if self.epoch is not None else "?")

    def value(self, metric: str) -> Value:
        return cell_value(self.cells.get(metric))


class _Rollup:
    def samples(self) -> tuple[SampleNode, ...]:
        raise NotImplementedError

    @property
    def sample_count(self) -> int:
        return len(self.samples())

    def mean(self, metric: str) -> Value:
        total, seen = 0.0, 0
        for sample in self.samples():
            value = sample.value(metric)
            if not isinstance(value, _Missing):
                total += value
                seen += 1
        return (total / seen) if seen else MISSING

    def means(self, metrics: Iterable[str]) -> dict[str, Value]:
        return {metric: self.mean(metric) for metric in metrics}


@dataclasses.dataclass(frozen=True)
class GpuNode(_Rollup):
    gpu: str
    model: str
    gpu_samples: tuple[SampleNode, ...]

    def samples(self) -> tuple[SampleNode, ...]:
        return self.gpu_samples

    @property
    def label(self) -> str:
        from sgpu.view.naming import short_model
        short = short_model(self.model)
        return "GPU %s%s" % (self.gpu, (" %s" % short) if short else "")


@dataclasses.dataclass(frozen=True)
class HostNode(_Rollup):
    node: str
    gpus: tuple[GpuNode, ...]
    host_samples: tuple[SampleNode, ...]

    def samples(self) -> tuple[SampleNode, ...]:
        out: list[SampleNode] = list(self.host_samples)
        for gpu in self.gpus:
            out.extend(gpu.gpu_samples)
        return tuple(out)

    @property
    def label(self) -> str:
        return self.node


@dataclasses.dataclass(frozen=True)
class JobNode(_Rollup):
    jobid: str
    user: str
    hosts: tuple[HostNode, ...]

    def samples(self) -> tuple[SampleNode, ...]:
        out: list[SampleNode] = []
        for host in self.hosts:
            out.extend(host.samples())
        return tuple(out)

    @property
    def gpu_count(self) -> int:
        return sum(len(host.gpus) for host in self.hosts)

    @property
    def label(self) -> str:
        return self.jobid


@dataclasses.dataclass(frozen=True)
class UserNode(_Rollup):
    user: str
    jobs: tuple[JobNode, ...]

    def samples(self) -> tuple[SampleNode, ...]:
        out: list[SampleNode] = []
        for job in self.jobs:
            out.extend(job.samples())
        return tuple(out)

    @property
    def label(self) -> str:
        return self.user


@dataclasses.dataclass(frozen=True)
class Tree(_Rollup):
    users: tuple[UserNode, ...]
    columns: tuple[str, ...]
    metrics: tuple[str, ...]

    def samples(self) -> tuple[SampleNode, ...]:
        out: list[SampleNode] = []
        for user in self.users:
            out.extend(user.samples())
        return tuple(out)

    @property
    def is_empty(self) -> bool:
        return not self.users

    @property
    def job_count(self) -> int:
        return sum(len(user.jobs) for user in self.users)


def build(columns: Sequence[str], rows: Sequence[Mapping[str, str]]) -> Tree:
    metrics = metric_columns(columns)

    grouped: dict[str, dict[str, dict[str, dict[str, list[SampleNode]]]]] = {}
    models: dict[tuple[str, str, str, str], str] = {}

    for row in rows:
        user = (row.get("USER") or "").strip()
        jobid = (row.get("JOBID") or "").strip()
        node = (row.get("NODE") or "").strip()
        gpu = (row.get("GPU") or "").strip()
        model = (row.get("MODEL") or "").strip()

        epoch = _epoch.seconds(row.get("EPOCH") or "")

        sample = SampleNode(epoch=epoch, time=(row.get("TIME") or "").strip(), cells=dict(row))
        grouped.setdefault(user, {}).setdefault(jobid, {}).setdefault(node, {}).setdefault(
            gpu, []).append(sample)
        if model:
            models[(user, jobid, node, gpu)] = model

    users: list[UserNode] = []
    for user in sorted(grouped):
        jobs: list[JobNode] = []
        for jobid in sorted(grouped[user], key=_jobid_key):
            hosts: list[HostNode] = []
            for node in sorted(grouped[user][jobid]):
                by_gpu = grouped[user][jobid][node]
                gpus = tuple(
                    GpuNode(gpu=gpu,
                            model=models.get((user, jobid, node, gpu), ""),
                            gpu_samples=tuple(sorted(by_gpu[gpu], key=_epoch_key)))
                    for gpu in sorted((g for g in by_gpu if g), key=_gpu_key))
                hosts.append(HostNode(
                    node=node,
                    gpus=gpus,
                    host_samples=tuple(sorted(by_gpu.get("", []), key=_epoch_key))))
            jobs.append(JobNode(jobid=jobid, user=user, hosts=tuple(hosts)))
        users.append(UserNode(user=user, jobs=tuple(jobs)))

    return Tree(users=tuple(users), columns=tuple(columns), metrics=metrics)


def _jobid_key(jobid: str) -> tuple:
    head, _, tail = jobid.partition("_")
    try:
        return (0, int(head), int(tail) if tail else -1)
    except ValueError:
        return (1, 0, 0, jobid)


def format_value(value: Value, decimals: int = 1) -> str:
    if isinstance(value, _Missing) or not math.isfinite(value):
        return "-"
    if float(value).is_integer() and abs(value) < 10000:
        return str(int(value))
    return "%.*f" % (decimals, value)
