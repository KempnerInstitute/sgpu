"""The tables sgpu scope writes with --csv, as its plot, sgpu view and sgpu report read them."""
import csv
import math
from collections.abc import Iterable

SERIES_IDS: tuple[str, ...] = ("JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "MODEL")

INVALID = "nan"

FOOTER_ROWS = frozenset({"Mean", "MeanPerGPU", "MeanPerGPUHour", "Jobs",
                         "UsedPerGPU", "UsedPerGPUHour", "UsedPerCPU", "UsedPerCPUHour",
                         "GPUhours", "GPUs", "Corehours", "Cores",
                         "Worst", "WorstGPU", "WorstCPU", "WorstSM", "WorstPOWER",
                         "WorstBoth", "WorstGpu-cpu", "WorstAll",
                         "CpuOnly", "GpuOnly", "WastefulAll"})


def read(lines: Iterable[str]) -> tuple[list[str] | None, list[dict[str, str]]]:
    """The header and the rows of the table in ``lines``, by column; None for the header when
    no row starts with JOBID.

    Blank rows, the rows before the header, footer rows and ``Stat`` rows are skipped. A row
    shorter than the header has its missing cells empty.
    """
    columns: list[str] | None = None
    rows: list[dict[str, str]] = []
    for record in csv.reader(lines):
        if not record:
            continue
        if columns is None:
            if record[0] == "JOBID":
                columns = list(record)
            continue
        if record[0] in FOOTER_ROWS or record[0].startswith("Stat"):
            continue
        rows.append({columns[i]: (record[i] if i < len(record) else "")
                     for i in range(len(columns))})
    return columns, rows


def number(cell: object) -> float | None:
    """A cell as a finite number, past one trailing ``%``; None when it is empty, ``-``, other
    text, NaN or an infinity."""
    text = str(cell).strip()
    if text.endswith("%"):
        text = text[:-1]
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None
