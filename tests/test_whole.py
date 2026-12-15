import pytest

from sgpu import _whole
from tests.digits import ARABIC_INDIC, isdigit_spellings, spelled

NOT_A_COUNT = ["+Inf", "inf", "NaN", "nan", "2.5", "1.5", "-1", "-0", str(_whole.EXACT + 1),
               "1e30", "1" + "0" * 400, "1_6", "0x10", "junk", "", " ", None, True, [],
               float("inf"), float("nan"), 2.5, -1, _whole.EXACT + 1]


@pytest.mark.parametrize("value", NOT_A_COUNT, ids=repr)
def test_a_value_that_is_no_whole_number_up_to_two_to_the_53_is_no_count(value):
    assert _whole.count(value) is None


def test_a_count_is_any_whole_number_from_zero_through_two_to_the_53_in_any_spelling():
    for value, count in (("0", 0), ("40", 40), (" 40 ", 40), ("+40", 40), ("4e1", 40),
                         ("40.0", 40), ("40.", 40), (40, 40), (40.0, 40),
                         (str(_whole.EXACT), _whole.EXACT), (_whole.EXACT, _whole.EXACT)):
        assert _whole.count(value) == count


def test_a_whole_number_stays_below_its_limit():
    assert _whole.whole("9", 10) == 9
    assert _whole.whole("10", 10) is None
    assert _whole.whole(10, 10) is None


NOT_A_SAMPLE = ["NaN", "nan", "+Inf", "-Inf", "inf", "1e400", "1" + "0" * 400, "1_6", "0x10",
                "junk", "", " ", None, False, True, [], [1], {"v": 1}, float("inf"), float("nan"),
                2 ** 1024]


@pytest.mark.parametrize("value", NOT_A_SAMPLE, ids=repr)
def test_a_value_that_is_no_finite_number_is_no_sample(value):
    assert _whole.sample(value) is None


def test_a_sample_is_any_finite_number_in_any_spelling():
    for value, sample in (("0", 0.0), ("0.25", 0.25), (" 40 ", 40.0), ("+40", 40.0),
                          ("-1.5", -1.5), ("4e1", 40.0), ("40.", 40.0), (".5", 0.5), (40, 40.0),
                          (2.5, 2.5), (-1, -1.0)):
        assert _whole.sample(value) == sample


NOT_ASCII = (spelled("40") + spelled("-40") + spelled("4.5") + spelled("4e1")
             + ["4" + "0".translate(ARABIC_INDIC)])


@pytest.mark.parametrize("value", NOT_ASCII, ids=ascii)
def test_digits_other_than_ascii_are_no_number(value):
    assert _whole.sample(value) is None
    assert _whole.count(value) is None


@pytest.mark.parametrize("text", isdigit_spellings("40"), ids=ascii)
def test_digits_str_isdigit_takes_beyond_ascii_are_not_digits(text):
    assert text.isdigit() and not _whole.is_digits(text)


def test_only_one_or_more_ascii_digits_are_digits():
    assert _whole.is_digits("0") and _whole.is_digits("0123")
    for text in ("", " 1", "1 ", "-1", "+1", "1.0", "1e3", "x"):
        assert not _whole.is_digits(text), text
