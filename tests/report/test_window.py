import pytest

from sgpu.report import window
from sgpu.scope.errors import ScopeError


def test_nothing_means_every_sample():
    for empty in (None, "", "   "):
        assert window.parse(empty).whole


def test_a_bare_duration_is_still_the_LAST_n():
    got = window.parse("90m")
    assert got.last == 5400 and got.begin is None and got.end is None
    assert got.bounds(0, 25200) == (19800, 25200), "not measured from the END"


def test_a_colon_makes_both_sides_offsets_from_the_start():
    got = window.parse("30m:90m")
    assert (got.begin, got.end, got.last) == (1800, 5400, None)
    assert got.bounds(1000, 1000 + 25200) == (2800, 6400)


def test_the_open_forms_reach_the_runs_own_boundaries():
    first = window.parse(":90m")
    assert (first.begin, first.end) == (None, 5400)
    assert first.bounds(1000, 9000) == (1000, 6400), "did not start at the run's start"

    rest = window.parse("30m:")
    assert (rest.begin, rest.end) == (1800, None)
    assert rest.bounds(1000, 9000) == (2800, 9000), "did not run to the run's end"


def test_a_bare_duration_and_a_leading_colon_differ():
    last = window.parse("90m").bounds(0, 36000)
    first = window.parse(":90m").bounds(0, 36000)
    assert last != first
    assert last == (30600, 36000) and first == (0, 5400)


def test_a_slice_past_the_end_is_clamped_not_refused():
    got = window.parse("30m:90m").bounds(0, 2400)
    assert got == (1800, 2400)


def test_a_slice_entirely_past_the_end_comes_back_empty():
    low, high = window.parse("90m:120m").bounds(0, 600)
    assert low == high == 600


def test_a_backwards_slice_is_refused():
    with pytest.raises(ScopeError) as caught:
        window.parse("90m:30m")
    assert "ends at or before it begins" in str(caught.value)


def test_a_bare_colon_names_no_slice():
    with pytest.raises(ScopeError) as caught:
        window.parse(":")
    assert "names no slice" in str(caught.value)


def test_an_unparseable_side_is_refused_by_scopes_own_parser():
    for bad in ("90", "ninety", "90x:1h", "1h:tomorrow"):
        with pytest.raises(ScopeError):
            window.parse(bad)


@pytest.mark.parametrize("text,phrase", [
    (None, "every sample collected"),
    ("90m", "the last 90m"),
    (":90m", "the first 90m"),
    ("30m:", "from 30m into each run to its end"),
    ("30m:90m", "from 30m to 90m into each run"),
])
def test_the_slice_describes_itself_for_the_page(text, phrase):
    assert phrase in window.describe(window.parse(text))
