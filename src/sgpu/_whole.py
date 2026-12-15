"""Numbers read from the text services write: Prometheus samples and labels, Slurm fields."""
import decimal
import math
import re

EXACT = 2 ** 53

_DIGITS = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?"

_NUMBER = re.compile(r"\+?" + _DIGITS, re.ASCII)

_SIGNED = re.compile(r"[+-]?" + _DIGITS, re.ASCII)


def is_digits(text: str) -> bool:
    """Whether ``text`` is one or more ASCII digits and nothing else.

    ``str.isdigit`` also takes full-width, Arabic-Indic and superscript digits, which ``int``
    reads as numbers or refuses.
    """
    return text.isascii() and text.isdigit()


def whole(value: object, limit: int) -> int | None:
    """``value`` as a whole number from 0 up to, not including, ``limit``, or None.

    Text may be plain or scientific (``40``, ``40.0``, ``4e1``), in ASCII digits. NaN,
    infinities, fractions, negative numbers, larger values and any other text, such as
    full-width digits, are None, never truncated or rounded.
    """
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    if isinstance(value, int):
        return value if 0 <= value < limit else None
    text = value.strip() if isinstance(value, str) else repr(value)
    if not _NUMBER.fullmatch(text):
        return None
    number = decimal.Decimal(text)
    if number != number.to_integral_value() or not 0 <= number < limit:
        return None
    return int(number)


def count(value: object) -> int | None:
    """``value`` as a count, a whole number from 0 through 2**53, the largest a float holds
    exactly; None for anything else."""
    return whole(value, EXACT + 1)


def sample(value: object) -> float | None:
    """``value``, a Prometheus sample value, as a finite number, or None when it is unknown.

    Prometheus writes a sample as text in ASCII digits (``40``, ``-0.25``, ``4e1``); an int or a
    float is taken as it is. NaN, infinities, a bool, None, a list, a dict and any other text,
    such as full-width digits, are unknown, never a reading of 0 or 1.
    """
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    if isinstance(value, str) and not _SIGNED.fullmatch(value.strip()):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None
