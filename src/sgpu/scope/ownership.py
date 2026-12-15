"""The Slurm job id that a Prometheus sample value or label names, read one way by every reader."""
import sys

from .. import _whole

NO_VAL = 0xFFFFFFFE


def job_id(value: object) -> int | None:
    """The job id ``value`` names, 0 when it names no job, or None when it is no job id.

    A job id is a whole number below Slurm's NO_VAL, written as Prometheus writes a sample
    (``34853925`` or ``3.4853925e+07``) or a label. NaN, infinities, fractions, negative
    numbers, larger values and any other text are None, never truncated or rounded to a job.
    """
    return _whole.whole(value, NO_VAL)


def note_malformed(source: str, cards: list[str]) -> None:
    """One note on standard error for the cards whose ``source`` named no job id, by card id."""
    if cards:
        print("note: %d GPU card(s) named no valid Slurm job id in %s, such as %s;\n"
              "      the job each one served is unknown, so none of them is given to a job."
              % (len(cards), source, cards[0]), file=sys.stderr)
