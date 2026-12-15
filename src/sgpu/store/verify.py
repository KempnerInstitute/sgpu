import math
from collections.abc import Mapping
from typing import NamedTuple

RELATIVE = 1e-6
ABSOLUTE = 1e-9


class Result(NamedTuple):
    compared: int = 0
    differing: int = 0
    only_live: int = 0
    only_stored: int = 0
    worst: tuple[str, str, int, float, float] | None = None
    first_invalid: tuple[str, str, int, object] | None = None

    @property
    def agrees(self) -> bool:
        return bool(self.compared) and not self.differing and not self.only_stored

    def added(self, other: "Result") -> "Result":
        return Result(self.compared + other.compared, self.differing + other.differing,
                      self.only_live + other.only_live,
                      self.only_stored + other.only_stored, self.worst or other.worst,
                      self.first_invalid or other.first_invalid)


def close(left: float, right: float) -> bool:
    """Whether two readings agree within the tolerance; a value that is not finite never does."""
    return (math.isfinite(left) and math.isfinite(right)
            and abs(left - right) <= max(ABSOLUTE, abs(right) * RELATIVE))


def _real(value) -> bool:
    """Whether ``value`` is a finite number; the archive stores any other reading as missing."""
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _missing(value) -> bool:
    """Whether ``value`` is how the archive marks a missing reading: NULL or NaN."""
    try:
        return value is None or math.isnan(value)
    except (TypeError, OverflowError):
        return False


def _counted(out: Result, unit: str, header: str, stamp: int, here, there) -> Result:
    """``out`` with one cell counted; a stored value neither finite nor missing is a difference."""
    if not _real(there) and not _missing(there):
        return out._replace(compared=out.compared + 1, differing=out.differing + 1,
                            first_invalid=out.first_invalid or (unit, header, stamp, there))
    if not _real(there):
        return out._replace(only_live=out.only_live + 1) if _real(here) else out
    if not _real(here):
        return out._replace(only_stored=out.only_stored + 1)
    out = out._replace(compared=out.compared + 1)
    if close(float(there), float(here)):
        return out
    return out._replace(differing=out.differing + 1,
                        worst=out.worst or (unit, header, stamp, float(here), float(there)))


def compare(live: Mapping[str, Mapping[int, Mapping[str, float]]],
            stored: Mapping[str, Mapping[int, Mapping[str, float]]]) -> Result:
    out = Result()
    for unit in sorted(set(live) | set(stored)):
        by_stamp_live = live.get(unit) or {}
        by_stamp_stored = stored.get(unit) or {}
        for stamp in sorted(set(by_stamp_live) | set(by_stamp_stored)):
            cells_live = by_stamp_live.get(stamp) or {}
            cells_stored = by_stamp_stored.get(stamp) or {}
            for header in sorted(set(cells_live) | set(cells_stored)):
                out = _counted(out, unit, header, stamp, cells_live.get(header),
                               cells_stored.get(header))
    return out


def compare_figures(live: Mapping[str, float],
                    stored: Mapping[str, float]) -> Result:
    out = Result()
    for header in sorted(set(live) | set(stored)):
        out = _counted(out, "", header, 0, live.get(header), stored.get(header))
    return out


def describe(name: str, found: Result) -> str:
    line = ("  %-10s %6d compared  %4d differ  %4d live-only  %4d store-only  %s"
            % (name, found.compared, found.differing, found.only_live,
               found.only_stored, "ok" if found.agrees else "FAIL"))
    if found.worst:
        unit, header, stamp, here, there = found.worst
        line += "\n    first difference: %s %s at %s, live %.6g, stored %.6g" % (
            unit or "-", header, stamp or "-", here, there)
    if found.first_invalid:
        unit, header, stamp, value = found.first_invalid
        line += ("\n    stored value %r for %s %s at %s is invalid: the archive stores a reading "
                 "that is not a finite number as missing, so this is a real fault"
                 % (value, unit or "-", header, stamp or "-"))
    if found.only_stored:
        line += ("\n    %d sample(s) the endpoint does not have: the archive cannot invent "
                 "one, so this is a real fault" % found.only_stored)
    return line


def run(jobids: list[str], cfg, timeout, backend, client,
        step: int) -> tuple[Result, list[str], list[str]]:
    """Compare each job's archived samples with a live fetch, both on the grid the collector used.

    Returns the counts over every job compared, a line per job, and the jobs that did not pass.
    A job passes only when sacct, the archive and the endpoint all hold it and its own values
    agree.
    """
    from sgpu.scope import dcgm, slurm, timeseries

    from .collect import run_grid
    specs = list(cfg.metrics.extended)
    host_specs = list(cfg.metrics.host_extended)
    with slurm.hints_for(slurm.CONFIGURED_HINTS):
        records = slurm.fetch(jobids, timeout)
    total, lines, failed = Result(), [], []
    for jid in jobids:
        record = records.get(jid)
        if record is None:
            lines.append("  %-10s not in sacct" % jid)
            failed.append(jid)
            continue
        span = run_grid(record, step)[1]
        held = backend.series(record, specs, host_specs, None, span)
        if held is None:
            lines.append("  %-10s not in the archive" % jid)
            failed.append(jid)
            continue
        live = next(iter(timeseries.finished_gpu(
            [jid], records, specs, client, timeout, step=span, with_host=True,
            host_specs=host_specs)), None)
        if live is None:
            lines.append("  %-10s the endpoint has no samples for it" % jid)
            failed.append(jid)
            continue
        found = compare(live.gpu, held.gpu).added(compare(live.host, held.host))
        stored_figures = backend.summary([record], specs).get(jid)
        got = dcgm.dcgm_for_job(record, specs, client, timeout)
        if stored_figures is not None:
            found = found.added(compare_figures(got.overall, stored_figures.overall))
        lines.append(describe(jid, found))
        total = total.added(found)
        if not found.agrees:
            failed.append(jid)
    return total, lines, failed
