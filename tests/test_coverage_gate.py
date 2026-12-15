import pathlib

import pytest

from tests.release_tools import load

try:
    import tomllib as _toml
except ModuleNotFoundError:
    import tomli as _toml

ROOT = pathlib.Path(__file__).resolve().parents[1]

PROBE = "bin/store/fs_probe.py"


def _gate():
    return load("check_coverage")


def _report(names):
    totals = {"covered_lines": 95, "num_statements": 100, "covered_branches": 19,
              "num_branches": 20}
    return {"totals": totals, "files": {name: {} for name in names}}


def _package():
    return sorted(path.relative_to(ROOT).as_posix()
                  for path in (ROOT / "src" / "sgpu").rglob("*.py"))


def test_the_filesystem_probe_is_part_of_the_inventory():
    assert PROBE in _gate()._modules()


def test_a_report_without_the_filesystem_probe_fails_the_gate():
    problems = _gate().check(_report(_package()))
    assert problems == ["modules absent from the report: %s" % PROBE]


def test_a_report_with_every_file_passes_the_gate():
    assert _gate().check(_report(_package() + [PROBE])) == []


def _counted(lines, statements, taken, branches):
    report = _report(_package() + [PROBE])
    report["totals"] = {"covered_lines": lines, "num_statements": statements,
                        "covered_branches": taken, "num_branches": branches}
    return report


@pytest.mark.parametrize("counts, refused, shown", [
    ((90, 100, 20, 20), ["statement coverage 90.0000% is not above 90%"],
     ["statements : 90 / 100 = 90.0000%", "combined   : 110 / 120 = 91.6667%"]),
    ((91, 100, 17, 20), ["combined coverage 90.0000% is not above 90%"],
     ["statements : 91 / 100 = 91.0000%", "combined   : 108 / 120 = 90.0000%"]),
])
def test_exactly_90_percent_is_refused(capsys, counts, refused, shown):
    assert _gate().check(_counted(*counts)) == refused
    printed = capsys.readouterr().out.splitlines()
    assert set(shown) <= set(printed), printed


@pytest.mark.parametrize("counts, refused, shown", [
    ((8_999_999, 10_000_000, 20, 20), ["statement coverage 90.0000% is not above 90%"],
     ["statements : 8999999 / 10000000 = 90.0000%", "combined   : 9000019 / 10000020 = 90.0000%"]),
    ((9_000_001, 10_000_000, 0, 2), ["combined coverage 90.0000% is not above 90%"],
     ["statements : 9000001 / 10000000 = 90.0000%", "combined   : 9000001 / 10000002 = 90.0000%"]),
    ((9_000_001, 10_000_000, 9, 10), [],
     ["statements : 9000001 / 10000000 = 90.0000%", "combined   : 9000010 / 10000010 = 90.0000%"]),
])
def test_coverage_that_displays_as_90_percent_is_judged_by_the_exact_counts(capsys, counts,
                                                                           refused, shown):
    assert _gate().check(_counted(*counts)) == refused
    printed = capsys.readouterr().out.splitlines()
    assert set(shown) <= set(printed), printed


def test_the_probe_is_recognized_under_a_checkout_whose_path_names_the_package():
    measured = _gate()._measured(_report(["/work/sgpu/" + PROBE, "/work/sgpu/src/sgpu/cli.py"]))
    assert measured == {PROBE, "src/sgpu/cli.py"}


def test_coverage_measures_every_script_directory_the_gate_requires():
    with open(ROOT / "pyproject.toml", "rb") as handle:
        run = _toml.load(handle)["tool"]["coverage"]["run"]
    assert set(_gate().SCRIPT_DIRS) <= set(run.get("source", ()))
    assert "subprocess" in run["patch"], "the probe runs in a subprocess and must be measured"
