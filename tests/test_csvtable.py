import io

import pytest

from sgpu import _csvtable

TABLE = ("context,line\n"
         "\n"
         "JOBID,USER,GPU%\n"
         "1,alice,50\n"
         "2,bob\n"
         "Mean,,50\n"
         "UsedPerGPU,,0.5\n"
         "StatGPU%,,1\n")


def test_the_header_is_the_first_row_led_by_jobid_and_footers_are_skipped():
    columns, rows = _csvtable.read(io.StringIO(TABLE))
    assert columns == ["JOBID", "USER", "GPU%"]
    assert rows == [{"JOBID": "1", "USER": "alice", "GPU%": "50"},
                    {"JOBID": "2", "USER": "bob", "GPU%": ""}]


def test_a_table_without_a_row_led_by_jobid_has_no_header():
    assert _csvtable.read(io.StringIO("no,header\n1,2\n")) == (None, [])


def test_scope_and_view_read_a_table_alike():
    from sgpu.scope import plot
    from sgpu.view import collect
    assert plot.parse_csv(io.StringIO(TABLE)) == collect.parse(TABLE) == _csvtable.read(
        io.StringIO(TABLE))


@pytest.mark.parametrize("cell,value", [("50", 50.0), (" 50 ", 50.0), ("50%", 50.0),
                                        (" 50% ", 50.0), ("0", 0.0), ("-3.5", -3.5),
                                        (7, 7.0), (2.5, 2.5)])
def test_a_cell_that_holds_a_finite_number_is_that_number(cell, value):
    assert _csvtable.number(cell) == value


@pytest.mark.parametrize("cell", ["", "  ", "-", "50%%", "nonsense", "nan", "inf", "-inf",
                                  None, float("nan"), float("inf")])
def test_a_cell_that_holds_no_finite_number_is_none(cell):
    assert _csvtable.number(cell) is None


def test_scope_view_and_report_read_cells_and_series_columns_from_one_place():
    from sgpu.report import collect as report_collect
    from sgpu.scope import models, policy
    from sgpu.view import tree
    assert policy.cell_value is report_collect._float is _csvtable.number
    assert tree.cell_value("-") is tree.MISSING and tree.cell_value(" 50% ") == 50.0
    assert tree.ID_COLUMNS is report_collect.SERIES_IDENTITY is _csvtable.SERIES_IDS
    assert models.TS_ID_COLUMNS == list(_csvtable.SERIES_IDS)
