import pytest

from sgpu.store import verify

INF = float("inf")
NAN = float("nan")


def _sample(value):
    return {"GPU-a": {100: {"SM_ACT%": value}}}


def test_a_value_that_is_not_a_number_is_a_gap_rather_than_a_disagreement():
    got = verify.compare({"GPU-a": {100: {"SM_ACT%": "n/a"}}},
                         {"GPU-a": {100: {"SM_ACT%": 1.0}}})
    assert (got.compared, got.differing, got.only_stored) == (0, 0, 1)


def test_a_figure_present_on_one_side_only_is_counted_for_that_side():
    got = verify.compare_figures({"GPU%": 1.0, "SM_ACT%": None, "POWER_W": float("nan")},
                                 {"GPU%": None, "SM_ACT%": 2.0, "POWER_W": float("nan")})
    assert (got.compared, got.differing, got.only_live, got.only_stored) == (0, 0, 1, 1)


def test_a_figure_difference_is_described_with_both_values():
    got = verify.compare_figures({"GPU%": 50.0}, {"GPU%": 60.0})
    assert got.worst == ("", "GPU%", 0, 50.0, 60.0)
    lines = verify.describe("41", got).splitlines()
    assert lines[0].split()[-1] == "FAIL"
    assert lines[1].strip() == "first difference: - GPU% at -, live 50, stored 60"


def test_a_clean_result_is_one_line_ending_in_ok():
    line = verify.describe("41", verify.Result(compared=3))
    assert "\n" not in line
    assert line.split() == ["41", "3", "compared", "0", "differ", "0", "live-only", "0",
                            "store-only", "ok"]


def test_samples_only_the_archive_holds_are_explained_as_a_real_fault():
    text = verify.describe("41", verify.Result(compared=3, only_stored=2))
    assert "FAIL" in text.splitlines()[0]
    assert "2 sample(s) the endpoint does not have" in text


def test_results_add_up_and_keep_the_first_difference_found():
    first = ("GPU-a", "SM_ACT%", 100, 1.0, 2.0)
    later = ("GPU-b", "GPU%", 160, 3.0, 4.0)
    total = verify.Result(1, 1, 0, 0, first).added(verify.Result(2, 1, 1, 1, later))
    assert total == verify.Result(3, 2, 1, 1, first)
    assert verify.Result().added(verify.Result(2, 1, 0, 0, later)).worst == later


def test_results_added_keep_the_first_invalid_stored_value():
    first, later = ("GPU-a", "SM_ACT%", 100, INF), ("", "GPU%", 0, -INF)
    assert verify.Result(first_invalid=first).added(
        verify.Result(first_invalid=later)).first_invalid == first
    assert verify.Result().added(verify.Result(first_invalid=later)).first_invalid == later


@pytest.mark.parametrize("bad", [INF, -INF])
def test_an_infinite_live_value_against_a_stored_one_is_a_value_the_endpoint_lacks(bad):
    for got in (verify.compare(_sample(bad), _sample(50.0)),
                verify.compare_figures({"GPU%": bad}, {"GPU%": 50.0})):
        assert got == verify.Result(only_stored=1)
        assert not got.agrees


@pytest.mark.parametrize("live", [50.0, INF, -INF, NAN, None])
@pytest.mark.parametrize("bad", [INF, -INF, pytest.param(10 ** 400, id="int"), "n/a"])
def test_a_stored_value_that_is_neither_finite_nor_missing_is_an_invalid_difference(live, bad):
    samples = verify.compare(_sample(live), _sample(bad))
    figures = verify.compare_figures({"GPU%": live}, {"GPU%": bad})
    assert samples == verify.Result(compared=1, differing=1,
                                    first_invalid=("GPU-a", "SM_ACT%", 100, bad))
    assert figures == verify.Result(compared=1, differing=1, first_invalid=("", "GPU%", 0, bad))
    assert not samples.agrees and not figures.agrees


@pytest.mark.parametrize("live, stored", [(INF, NAN), (-INF, None), (NAN, None),
                                          pytest.param("inf", NAN, id="text-nan")])
def test_a_live_value_that_is_not_finite_against_a_missing_one_is_never_compared(live, stored):
    for got in (verify.compare(_sample(live), _sample(stored)),
                verify.compare_figures({"GPU%": live}, {"GPU%": stored})):
        assert got == verify.Result()
        assert not got.agrees


def test_a_comparison_where_no_value_is_finite_never_verifies():
    got = verify.compare({"GPU-a": {100: {"SM_ACT%": INF}, 160: {"SM_ACT%": -INF}}},
                         {"GPU-a": {100: {"SM_ACT%": NAN}, 160: {"SM_ACT%": None}}}).added(
        verify.compare_figures({"GPU%": INF, "POWER_W": -INF}, {"GPU%": NAN, "POWER_W": None}))
    assert got == verify.Result()
    assert not got.agrees


def test_an_invalid_stored_value_beside_agreeing_ones_is_named_in_the_description():
    got = verify.compare({"GPU-a": {100: {"SM_ACT%": 10.0}, 160: {"SM_ACT%": 20.0}}},
                         {"GPU-a": {100: {"SM_ACT%": 10.0}, 160: {"SM_ACT%": INF}}})
    lines = verify.describe("41", got).splitlines()
    assert lines[0].split() == ["41", "2", "compared", "1", "differ", "0", "live-only", "0",
                                "store-only", "FAIL"]
    assert lines[1].strip() == ("stored value inf for GPU-a SM_ACT% at 160 is invalid: the "
                                "archive stores a reading that is not a finite number as "
                                "missing, so this is a real fault")


def test_the_tolerance_never_holds_for_a_value_that_is_not_finite():
    pairs = [(50.0, INF), (50.0, -INF), (INF, 50.0), (-INF, INF), (INF, -INF), (INF, INF),
             (NAN, NAN)]
    assert [verify.close(left, right) for left, right in pairs] == [False] * len(pairs)
