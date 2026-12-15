class ScopeError(Exception):
    pass


class NoRunningJob(ScopeError):
    pass


class SlurmFailed(ScopeError):
    """A Slurm command that ran and exited with a status other than 0."""


class SlurmTimeout(ScopeError):
    """A Slurm command killed at its time limit."""


class TooManyRunningJobs(ScopeError):
    """A running selection larger than ``[defaults] max_running_jobs``, refused unmeasured."""

    def __init__(self, count: int, limit: int) -> None:
        super().__init__(
            "%d running jobs is more than one selection will cover (limit %d).\n"
            "Narrow with -p, -u or --min-elapsed, or raise [defaults] max_running_jobs."
            % (count, limit))
        self.count = count
        self.limit = limit
