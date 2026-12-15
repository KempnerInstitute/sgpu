"""One decision about one job: the row a kill or email stage records and the store keeps."""

import dataclasses
import os
from collections.abc import Iterable
from typing import Any

from .vocabulary import NO_SECOND_SOURCE, NOTIFIABLE, QUALIFIER, WARNINGS

SCHEMA_VERSION = 1

KILL = "kill"
EMAIL = "email"


def _stored(default: Any = dataclasses.MISSING) -> Any:
    return dataclasses.field(default=default, metadata={"stored": True})


def _carried(default: Any = "") -> Any:
    return dataclasses.field(default=default, metadata={"stored": False})


def _carried_dict() -> Any:
    return dataclasses.field(default_factory=dict, metadata={"stored": False})


def _carried_list() -> Any:
    return dataclasses.field(default_factory=list, metadata={"stored": False})


@dataclasses.dataclass
class Decision:
    """Fields marked stored are job_actions columns; the rest travel with the record only.

    ``repeats`` is the attempt id of an earlier decision of the same round about the same job
    run, when this row is a later row of that run; such a row is never loaded into the store.
    ``jobid_raw`` is Slurm's raw id of the job when the observation recorded it, so that a
    notice about an element of a job array covers it under either of its ids.
    """

    jobid: str = _stored()
    action: str = _stored()
    status: str = _stored()
    decided_at: str = _stored()
    run_id: str = _stored("")
    partition: str = _stored("")
    user: str = _stored("")
    target: str = _stored("")
    batch: str = _stored("")
    detail: str = _stored("")
    source: str = _stored("")
    outcome: str = _stored("")
    start_s: int = _stored(0)
    attempt: str = _stored("")
    jobid_raw: str = _stored("")

    account: str = _carried()
    name: str = _carried()
    summary: str = _carried()
    metrics: dict[str, float] = _carried_dict()
    classes: list[str] = _carried_list()
    gpus: int = _carried(0)
    caveat: str = _carried()
    repeats: str = _carried()
    schema: int = _carried(SCHEMA_VERSION)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def row(self) -> tuple[Any, ...]:
        return tuple(getattr(self, column) for column in ACTION_COLUMNS)

    @property
    def notifiable(self) -> bool:
        return (self.action == KILL and self.status in NOTIFIABLE
                and self.detail != NO_SECOND_SOURCE)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Decision":
        missing = [name for name in REQUIRED if not data.get(name)]
        if missing:
            raise KeyError("record for job %r has no %s"
                           % (data.get("jobid", "?"), ", ".join(missing)))
        known = {field.name for field in dataclasses.fields(cls)}
        values = {key: value for key, value in data.items() if key in known}
        if values.get("outcome") is None:
            values.pop("outcome", None)
        if "start_s" in values:
            values["start_s"] = start_of(values["start_s"])
        if "jobid_raw" in values:
            values["jobid_raw"] = str(values["jobid_raw"] or "")
        pairs = data.get("metric_pairs")
        if pairs and not values.get("metrics"):
            values["metrics"] = metric_pairs(pairs)
        return cls(**values)

    @classmethod
    def from_records(cls, records: Iterable[dict[str, Any]]) -> list["Decision"]:
        return [cls.from_dict(record) for record in records]


def metric_pairs(raw: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in str(raw).splitlines():
        name, _, value = line.partition("=")
        try:
            out[name] = float(value)
        except ValueError:
            continue
    return out


ACTION_COLUMNS = tuple(field.name for field in dataclasses.fields(Decision)
                       if field.metadata["stored"])

REQUIRED = ("jobid", "action", "status", "decided_at")


def for_job(job: dict[str, Any], action: str, status: str, detail: str, decided_at: str,
            target: str | None = None, batch: str = "",
            partition: str | None = None, user: str | None = None,
            source: str = "", outcome: str = "", attempt: str = "") -> Decision:
    return Decision(
        jobid=str(job["jobid"]),
        action=action,
        status=status,
        detail=detail,
        decided_at=decided_at,
        target=str(job["jobid"]) if target is None else target,
        batch=batch,
        source=source,
        outcome=outcome,
        attempt=attempt,
        run_id=job.get("run_id", ""),
        start_s=start_of(job.get("start_s")),
        jobid_raw=str(job.get("jobid_raw") or ""),
        partition=job.get("partition", "") if partition is None else partition,
        user=job.get("user", "") if user is None else user,
        account=job.get("account", ""),
        name=job.get("name", ""),
        summary=job.get("summary", ""),
        metrics=dict(job.get("sweep_metrics") or job.get("metrics") or {}),
        classes=[word for word in WARNINGS if job.get(QUALIFIER[word])],
        gpus=int(job.get("gpus") or 0) or gpu_count(job.get("verdict_metrics")),
        caveat=str(job.get("caveat") or ""),
    )


def new_attempt() -> str:
    """A new id for one scancel or one notice, shared by its intent record and its answer."""
    return os.urandom(8).hex()


def whole(value: Any) -> int:
    """``value`` as a whole number, or 0 when it is not one: text that is not a number, a
    fraction, an infinity or NaN."""
    if isinstance(value, float) and not value.is_integer():
        return 0
    try:
        return int(value or 0)
    except (TypeError, ValueError, OverflowError):
        return 0


def start_of(value: Any) -> int:
    """The job run's start time as Slurm reported it, or 0 when it is not known (see
    :func:`whole`)."""
    return whole(value)


def gpu_count(verdict_metrics: Any) -> int:
    if not isinstance(verdict_metrics, list):
        return 0
    return len({row.get("unit") for row in verdict_metrics
                if isinstance(row, dict) and ":" in str(row.get("unit", ""))})
