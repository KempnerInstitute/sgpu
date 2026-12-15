"""Structured scope documents at CSV precision."""

import csv
import io
import math
import sys
from collections.abc import Mapping, Sequence

from .dcgm import DESCRIPTIONS
from .job_eff import NO_DATA
from .models import JOB_LEVEL, JobRow
from .policy import JobVerdict, VerifyFetch
from .report import SUMMARY_DESCRIPTIONS, TS_STAT_TAIL, verify_sources
from .units import unit_of

SCHEMA = "sgpu.scope/1"


def number(header: str, text: str, warned: set[str], warnings: list[str]) -> float | None:
    try:
        value = float(text.removesuffix("%").removesuffix("GB"))
    except ValueError:
        value = None
    if value is not None and math.isfinite(value):
        return value
    if header not in warned:
        warned.add(header)
        warning = "note: non-numeric value in column %s; using null" % header
        print(warning, file=sys.stderr)
        if warning not in warnings:
            warnings.append(warning)
    return None


def document(level: str, argv: Sequence[str], warnings: list[str], columns: list,
             rows: list, selection=None, totals=None, excluded=None, partial=False,
             missing_range=None) -> dict:
    """The shared scope envelope, in schema order."""
    return {"schema": SCHEMA, "command": list(argv), "selection": selection or {},
            "level": level, "columns": columns, "rows": rows, "totals": totals,
            "excluded": excluded if excluded is not None else {
                "runtime_floor": 0, "category": 0, "not_measured": 0},
            "partial": bool(partial), "missing_range": missing_range, "warnings": warnings}


def stats_document(lead: tuple[str, ...], table: list, argv: Sequence[str],
                   warnings: list[str]) -> dict:
    """The statistics at the precision of their CSV cells."""
    columns = [{"name": h, "unit": unit_of(h), "description": DESCRIPTIONS.get(h, "")}
               for h in lead + TS_STAT_TAIL]
    rows = []
    warned = set()
    for label, metric, n, low, mean, high, last, _model in table:
        fields = dict(zip(lead, label))
        row = {}
        if "JOBID" in fields:
            row["jobid"] = fields["JOBID"]
        if "NODE" in fields:
            row["node"] = fields["NODE"]
        if "NODE:GPU" in fields:
            row["node"], row["gpu"] = fields["NODE:GPU"].rsplit(":", 1)
        row.update(fields=fields, metric=metric, unit=unit_of(metric), n=int(n),
                   min=number(metric, "%.1f" % low, warned, warnings),
                   mean=number(metric, "%.1f" % mean, warned, warnings),
                   max=number(metric, "%.1f" % high, warned, warnings),
                   last=number(metric, "%.1f" % last, warned, warnings))
        rows.append(row)
    return document("stats", argv, warnings, columns, rows)


def verify_document(data: VerifyFetch | None, verdict: JobVerdict | None,
                    argv: Sequence[str], warnings: list[str]) -> dict:
    """The verdict and its figures at the precision of their CSV cells."""
    sources = []
    figures = []
    warned = set()
    if data is not None:
        sources = verify_sources(data)
        for one in data.figures:
            held = one.measured
            figures.append({
                "jobid": one.key[0] or None, "user": data.user or None,
                "node": (one.key[1] or None) if len(one.key) > 1 else None,
                "gpu": (one.key[2] or None) if len(one.key) > 2 else None,
                "metric": one.metric or None, "model": one.model or None,
                "n": len(one.values), "expected": one.expected,
                "min": float("%.1f" % one.low), "max": float("%.1f" % one.peak),
                "swing": None if one.swing is None else float("%.1f" % one.swing),
                "rungs": {label: None if mean is None else float("%.1f" % mean)
                          for (label, _seconds), mean in zip(data.rungs, one.means)},
                "below": None if one.share is None else float("%.4f" % one.share),
                "idlemax_s": one.idlemax, "idle_s": None if held is None else held.idle,
                "active_s": None if held is None else held.active,
                "missing_s": None if held is None else held.missing,
                "went_idle": None if one.stopped is None else one.stopped.at,
                "shape": one.shape or None, "flags": list(one.flags)})
            figure = figures[-1]
            for key, value in figure.items():
                if isinstance(value, float):
                    figure[key] = number(one.metric, str(value), warned, warnings)
            figure["rungs"] = {
                label: None if value is None else number(one.metric, str(value), warned, warnings)
                for label, value in figure["rungs"].items()}
    doc = document("verify", argv, warnings, [], [])
    doc.update(verdict=None if verdict is None else verdict.name,
               label=None if verdict is None else verdict.label,
               withheld="" if verdict is None else verdict.withheld,
               sources=sources, figures=figures)
    return doc


def table_document(csv_text: str, jobs: Mapping[str, JobRow],
                   graded: Mapping[str, tuple[str, tuple[str, ...]]], level: str,
                   argv: Sequence[str], excluded: dict, partial: bool,
                   missing_range: str | None, warnings: list[str]) -> dict:
    selection = {}
    reader = iter(csv.reader(io.StringIO(csv_text)))
    headers = []
    for cells in reader:
        if cells and cells[0] == "JOBID":
            headers = cells
            break
        if len(cells) == 2:
            selection[cells[0]] = cells[1]
    descriptions = {header: text for header, _source, text in SUMMARY_DESCRIPTIONS}
    columns = [{"name": header, "unit": unit_of(header),
                "description": descriptions.get(header, DESCRIPTIONS.get(header, ""))}
               for header in headers]
    warned = set()

    def put(header, cell, fields, values):
        if not unit_of(header):
            fields[header] = cell
        elif cell in ("", "-"):
            values[header] = None
        elif header in ("CPU-MEM", "GPU-MEM") and "/" in cell:
            used, _, total = cell.partition("/")
            values[header] = number(header, used, warned, warnings)
            values[header + "_TOTAL"] = number(header, total, warned, warnings)
        else:
            values[header] = number(header, cell, warned, warnings)

    output = []
    totals = None
    for cells in reader:
        if not cells:
            break
        job = jobs.get(cells[0])
        if job is None:
            if level == JOB_LEVEL and cells[0].startswith("Used"):
                totals = {}
                for header, cell in zip(headers, cells):
                    put(header, cell, totals, totals)
            break
        fields = {}
        values = {}
        for header, cell in zip(headers, cells):
            put(header, cell, fields, values)
        row = {"jobid": job.jobid, "user": job.user, "state": job.state,
               "partition": job.partition, "start": job.start, "end": job.end,
               "elapsed_s": job.duration, "nodes": job.nodes, "gpus": job.gpus,
               "gpu_model": job.gpu_model, "fields": fields, "values": values}
        if level == JOB_LEVEL:
            category, metrics = graded.get(job.jobid, (NO_DATA, ()))
            row["grade"] = None if category == NO_DATA else category
            row["grade_metrics"] = list(metrics)
        output.append(row)
    return document(level, argv, warnings, columns, output, selection, totals, excluded,
                    partial, missing_range)
