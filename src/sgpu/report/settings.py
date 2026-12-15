import dataclasses
import math

from sgpu.scope.errors import ScopeError


class MissingBokeh(ScopeError):
    pass


DATA = ("averaged", "series", "full")

SHOW = ("table", "plot", "both")

SERIES_DATA = ("series", "full")


@dataclasses.dataclass
class Selection:
    mode: str = "running"
    explicit_mode: bool = False
    jobids: tuple[str, ...] = ()
    user: str | None = None
    all_users: bool | None = None
    account: str | None = None
    partition: str | None = None
    days: int | None = None
    lastn: int | None = None
    starttime: str | None = None
    endtime: str | None = None
    state: str | None = None
    min_elapsed: str | None = None
    no_store: bool = False
    requery_empty: bool = False

    data: str = "full"
    show: str = "both"
    all_metrics: bool = False

    ts: str | None = None
    step: int | None = None

    grid: bool = True

    out: str | None = None
    title: str | None = None

    timeout: float | None = None
    workers: int = 8

    def validate(self) -> "Selection":
        if self.data not in DATA:
            raise ScopeError("--data must be one of %s (got %r)"
                             % (", ".join(DATA), self.data))
        if self.show not in SHOW:
            raise ScopeError("--show must be one of %s (got %r)"
                             % (", ".join(SHOW), self.show))
        if self.days is not None and self.days <= 0:
            raise ScopeError("-D/--days must be a positive integer")
        if self.lastn is not None and self.lastn <= 0:
            raise ScopeError("-N/--lastn must be a positive integer")
        if self.step is not None and self.step < 0:
            raise ScopeError("--step cannot be negative; 0, like leaving it out, lets sgpu scope "
                             "choose the step")
        if self.timeout is not None and not math.isfinite(self.timeout):
            raise ScopeError("--timeout must be a finite number of seconds, not %s; 0 removes "
                             "the limit on the Slurm commands" % self.timeout)
        if self.timeout is not None and self.timeout < 0:
            raise ScopeError("--timeout cannot be negative; 0 removes the limit on the Slurm "
                             "commands")
        return self
