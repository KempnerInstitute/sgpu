"""Enforce the release coverage gate on a coverage.py JSON report.

Statement coverage and combined statement-plus-branch coverage must both be strictly greater
than 90 percent, compared with exact counts so that 90.00 percent fails. Every Python file
under src/sgpu, and in the script directories that [tool.coverage.run] source also measures,
must appear in the report, including files no test runs.

    python tools/check_coverage.py coverage.json
"""

import json
import pathlib
import sys
from fractions import Fraction

THRESHOLD = Fraction(90, 100)

ROOT = pathlib.Path(__file__).resolve().parents[1]

SCRIPT_DIRS = ("bin/store",)


def _percent(value: Fraction) -> str:
    return "%.4f%%" % float(value * 100)


def _scripts() -> set[str]:
    return {path.relative_to(ROOT).as_posix()
            for folder in SCRIPT_DIRS for path in (ROOT / folder).glob("*.py")}


def _modules() -> set[str]:
    found = {path.relative_to(ROOT).as_posix() for path in (ROOT / "src" / "sgpu").rglob("*.py")}
    return found | _scripts()


def _measured(report: dict) -> set[str]:
    out = set()
    scripts = _scripts()
    for name in report["files"]:
        posix = pathlib.PurePath(name).as_posix()
        script = [one for one in scripts if posix == one or posix.endswith("/" + one)]
        if script:
            out.update(script)
            continue
        at = posix.rfind("sgpu/")
        out.add("src/" + posix[at:] if at >= 0 else posix)
    return out


def check(report: dict) -> list[str]:
    totals = report["totals"]
    lines, statements = totals["covered_lines"], totals["num_statements"]
    taken, branches = totals["covered_branches"], totals["num_branches"]
    statement = Fraction(lines, statements)
    combined = Fraction(lines + taken, statements + branches)
    print("statements : %d / %d = %s" % (lines, statements, _percent(statement)))
    if branches:
        print("branches   : %d / %d = %s" % (taken, branches, _percent(Fraction(taken, branches))))
    print("combined   : %d / %d = %s" % (lines + taken, statements + branches,
                                         _percent(combined)))
    problems = ["%s coverage %s is not above 90%%" % (name, _percent(value))
                for name, value in (("statement", statement), ("combined", combined))
                if not value > THRESHOLD]
    if not branches:
        problems.append("the report has no branch data; run coverage with branch = true")
    missing = sorted(_modules() - _measured(report))
    if missing:
        problems.append("modules absent from the report: %s" % ", ".join(missing))
    return problems


def main(argv: list[str]) -> int:
    path = argv[1] if len(argv) > 1 else "coverage.json"
    with open(path) as handle:
        problems = check(json.load(handle))
    for problem in problems:
        print("FAIL: %s" % problem)
    if not problems:
        print("coverage gate passed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
