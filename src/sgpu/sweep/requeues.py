"""Whether two runs of one Slurm job id belong to one job, as Slurm's accounting records it.

A requeued job keeps its id and runs again, while Slurm hands an id to a new job only when its
counter wraps. ``sacct -D -X -j ID`` lists every run of an id. Its ``Restarts`` counts up by
one from each run of a job to the next, whatever state the earlier run ended in (REQUEUED
after a preemption, NODE_FAIL after a node failure), and a new job on a reused id starts again
at 0.
"""

from collections.abc import Callable

from sgpu import _whole
from sgpu.scope import slurm
from sgpu.scope.errors import ScopeError

TIMEOUT = 30.0

UNSURE = ("Slurm's accounting could not say whether an earlier notice about job %s was about "
          "this job (%s), so its owner was told")


class Lineage:
    """Answers whether the runs of a job id that started at two times are one job.

    sacct is asked once per job id, and only when two such runs have to be told apart. The
    job ids it could not answer for are kept in ``unanswered`` with the reason.
    """

    def __init__(self, run: Callable[..., str | None] | None = None,
                 timeout: float = TIMEOUT) -> None:
        self._run = run if run is not None else slurm.run_capture
        self.timeout = timeout
        self._runs: dict[str, list[tuple[int, int]] | None] = {}
        self.unanswered: dict[str, str] = {}

    def _ask(self, jobid: str) -> list[tuple[int, int]] | None:
        try:
            out = self._run(["sacct", "-D", "-X", "-n", "-P", "-o", "Start,Restarts",
                             "-j", jobid], self.timeout, "sacct", soft=True)
        except ScopeError as exc:
            self.unanswered[jobid] = str(exc)
            return None
        if out is None:
            self.unanswered[jobid] = ("sacct failed or gave no answer within %gs"
                                      % self.timeout)
            return None
        found = []
        for line in out.splitlines():
            start, _, restarts = line.partition("|")
            began = slurm.epoch(start.strip())
            if began is not None and _whole.is_digits(restarts.strip()):
                found.append((began, int(restarts)))
        return sorted(found)

    def same_job(self, jobid: str, one: int, other: int) -> bool | None:
        """Whether the runs of ``jobid`` that started at ``one`` and ``other`` are one job.

        The later run's lineage runs back from its record, by start, through the records whose
        ``Restarts`` each count one below the next, and ends at the one with ``Restarts`` 0.
        The earlier run is of the same job only when its record is in that lineage. A gap or a
        reset in the counts, or no record of either run, makes them two jobs. None when
        accounting cannot be asked.
        """
        if jobid not in self._runs:
            self._runs[jobid] = self._ask(jobid)
        runs = self._runs[jobid]
        if runs is None:
            return None
        first, last = sorted((one, other))
        starts = [began for began, _ in runs]
        if last not in starts:
            return False
        index = starts.index(last)
        lineage = {last}
        while index and runs[index][1] and runs[index - 1][1] == runs[index][1] - 1:
            index -= 1
            lineage.add(runs[index][0])
        return first in lineage
