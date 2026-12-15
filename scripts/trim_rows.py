#!/usr/bin/env python3
"""Cut a sgpu scope table on stdin down to a few rows that span its range.

Usage: trim_rows.py [--column N] [--keep K] < summary.txt

Keeps K job rows (default 6) whose values in column N (default 8, counted from 1) are
spread evenly from the lowest to the highest, so a wasteful job shows beside a busy one.
With K of 1 the row with the median value is kept. Rows with no number in column N fill
any places left, in table order. The header above the rows and the numbered sections
after them are kept, and a line counts the rows left out. A table with K rows or fewer
passes through unchanged. N and K must be whole numbers of 1 or more.
"""

import argparse
import math
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
JOB_ROW = re.compile(r"^\d+(_\d+)?\s")
SECTION = re.compile(r"^1\. ")


def positive(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more, not %d" % number)
    return number


def measure(line: str, column: int) -> float | None:
    fields = line.split()
    if len(fields) < column:
        return None
    try:
        number = float(fields[column - 1])
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def spread(count: int, keep: int) -> list[int]:
    """Positions in a sorted list of count values: keep of them, evenly from first to last."""
    if keep == 1:
        return [(count - 1) // 2]
    return [round(k * (count - 1) / (keep - 1)) for k in range(keep)]


def trim(text: str, column: int, keep: int) -> str:
    lines = text.split("\n")
    plain = [ANSI.sub("", line) for line in lines]
    rows = [i for i, line in enumerate(plain) if JOB_ROW.match(line)]
    if len(rows) <= keep:
        return text
    block = next((i for i, line in enumerate(plain) if SECTION.match(line)), len(plain))
    values = {i: measure(plain[i], column) for i in rows}
    measured = sorted((number, i) for i, number in values.items() if number is not None)
    picked = list(dict.fromkeys(measured[p][1] for p in spread(len(measured), keep))) \
        if measured else []
    picked += [i for i in rows if i not in picked][:keep - len(picked)]
    out = lines[:rows[0]] + [lines[i] for i in sorted(picked)] \
        + ["... %d more rows ..." % (len(rows) - len(picked))] \
        + lines[max(block - 1, rows[-1] + 1):]
    return "\n".join(out)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="trim_rows.py",
        description="Cut a sgpu scope table on stdin down to a few rows that span its range.")
    parser.add_argument("--column", type=positive, default=8, metavar="N",
                        help="the column to spread the rows by, counted from 1 (default 8)")
    parser.add_argument("--keep", type=positive, default=6, metavar="K",
                        help="how many job rows to keep (default 6)")
    args = parser.parse_args(argv)
    sys.stdout.write(trim(sys.stdin.read(), args.column, args.keep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
