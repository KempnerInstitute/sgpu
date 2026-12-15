import time

import pytest

from sgpu import _epoch
from tests.digits import spelled, year_spelled

UNSHOWABLE = ["1" + "0" * 400, "-1", "100000000000000000000", "1e20", "nan", "inf", "-inf",
              "1787163600.5", "", "x", None, True, 10 ** 400, -1, 1e20, float("nan")]


@pytest.mark.parametrize("value", UNSHOWABLE, ids=repr)
def test_a_value_the_platform_cannot_show_is_no_epoch(value):
    assert _epoch.seconds(value) is None


def test_whole_seconds_in_any_spelling_are_an_epoch():
    for value in (1787163600, "1787163600", " 1787163600 ", "1787163600.0", 1787163600.0):
        assert _epoch.seconds(value) == 1787163600
    assert _epoch.seconds(0) == 0
    assert _epoch.seconds(_epoch.LATEST) == _epoch.LATEST
    assert _epoch.seconds(_epoch.LATEST + 1) is None


def test_a_service_time_is_cut_to_whole_seconds_within_the_same_range():
    assert _epoch.instant(1787163600.75) == 1787163600
    assert _epoch.instant("1787163600.75") == 1787163600
    for value in (-1, 1e20, 10 ** 400, float("nan"), float("inf"), "x", None):
        assert _epoch.instant(value) is None


@pytest.mark.parametrize("value", spelled("1787163600") + spelled("1787163600.75"), ids=ascii)
def test_a_time_in_digits_other_than_ascii_is_no_time(value):
    assert _epoch.seconds(value) is None
    assert _epoch.instant(value) is None


CLOCK = "%Y-%m-%dT%H:%M:%S"


@pytest.mark.parametrize("text", year_spelled("2020-01-01T00:00:05")
                         + ["2020-01-01T00:00:0" + second for second in spelled("5")], ids=ascii)
def test_a_time_strptime_reads_in_digits_other_than_ascii_is_not_read(text):
    assert time.strptime(text, CLOCK)[:6] == (2020, 1, 1, 0, 0, 5)
    assert _epoch.read_time(text, CLOCK) is None


def test_a_time_is_read_in_its_form_and_anything_else_is_none():
    assert _epoch.read_time("2020-01-01T00:00:05", CLOCK)[:6] == (2020, 1, 1, 0, 0, 5)
    for value in (None, 5, "", "Unknown", "2020-01-01", "2020-01-01T00:00:05Z"):
        assert _epoch.read_time(value, CLOCK) is None, value


def test_a_time_the_platform_cannot_show_formats_as_none():
    assert _epoch.formatted("%Y-%m-%dT%H:%M:%S", 0, utc=True) == "1970-01-01T00:00:00"
    assert _epoch.formatted("%Y", _epoch.LATEST) == "9999"
    for value in (-1, 1e20, 10 ** 400, float("nan"), "1" + "0" * 400):
        assert _epoch.formatted("%Y", value) is None
