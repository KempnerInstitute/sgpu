from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

from .. import _csvtable

OK = "ok"
NA = "na"
UNKNOWN = "unknown"

STATES: tuple[str, ...] = (OK, NA, UNKNOWN)


@dataclass(frozen=True)
class Measure:
    value: float | None
    state: str
    reason: str = ""

    @classmethod
    def reading(cls, value: float) -> "Measure":
        return cls(value, OK)

    @classmethod
    def not_applicable(cls, reason: str) -> "Measure":
        return cls(None, NA, reason)

    @classmethod
    def unmeasured(cls, reason: str) -> "Measure":
        return cls(None, UNKNOWN, reason)

    @property
    def known(self) -> bool:
        return self.state == OK

    def __post_init__(self) -> None:
        if self.state not in STATES:
            raise ValueError("unknown measure state: %r" % (self.state,))
        if (self.value is None) == (self.state == OK):
            raise ValueError(
                "a %r measure must %s carry a value" % (self.state,
                                                        "" if self.state == OK else "not"))


@dataclass(frozen=True)
class JobMetrics:
    by_header: Mapping[str, Measure]
    source: str = ""

    def __iter__(self) -> Iterator[tuple[str, Measure]]:
        return iter(self.by_header.items())

    def __contains__(self, header: str) -> bool:
        return header in self.by_header

    def value(self, header: str) -> float | None:
        found = self.by_header.get(header)
        return found.value if found is not None else None

    def state(self, header: str) -> str:
        found = self.by_header.get(header)
        return found.state if found is not None else UNKNOWN

    def known(self) -> dict[str, float]:
        return {h: m.value for h, m in self.by_header.items()
                if m.known and m.value is not None}


@dataclass(frozen=True)
class ReportContext:
    desc: str = ""
    user: str = ""
    account: str = ""
    partition: str = ""
    window: str = ""
    owners: tuple[str, ...] = ()
    accounts: tuple[str, ...] = ()
    partitions: tuple[str, ...] = ()
    explicit_jobids: bool = False
    unfinished: bool = False


JOB_LEVEL = "job"
GPU_LEVEL = "gpu"
NODE_LEVEL = "node"


@dataclass(frozen=True)
class UnitRow:
    node: str
    unit: str
    cells: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class JobRow:
    jobid: str
    user: str = "?"
    state: str = "?"
    nodes: str = "-"
    name: str = "?"
    runtime: str = "-"
    account: str = ""
    qos: str = ""
    partition: str = ""
    cluster: str = ""
    queue_wait: int | None = None
    gpu_model: str = ""
    gpus: int = 0
    duration: int | None = None
    start: int | None = None
    end: int | None = None
    found: bool = True
    cores: int = 0
    memory: int = 0
    metrics: JobMetrics = field(default_factory=lambda: JobMetrics({}))
    gpu_rows: tuple["UnitRow", ...] = ()
    node_rows: tuple["UnitRow", ...] = ()
    measured: Mapping[str, float] = field(default_factory=dict)
    overrides: Mapping[str, float] = field(default_factory=dict)
    per_gpu: Mapping = field(default_factory=dict)
    per_node: Mapping = field(default_factory=dict)
    model: str = ""
    failed: Mapping[str, str] = field(default_factory=dict)

    @property
    def has_summary(self) -> bool:
        return bool(self.metrics.by_header)


TS_ID_COLUMNS = list(_csvtable.SERIES_IDS)

TS_UUID = "UUID"

TS_BREAKS = "BREAKS"
