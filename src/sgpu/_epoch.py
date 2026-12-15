"""Epoch seconds read from captures, archives and services, kept to those the platform can show."""
import datetime
import re
import time

from . import _whole

LATEST = 253402214399


def utc_bound(text: str) -> int | None:
    """A UTC instant or the last second of a UTC date, or None for other text."""
    if not re.fullmatch(r"\d{4}-\d\d-\d\d(T\d\d:\d\d(:\d\d)?Z?)?", text, re.ASCII):
        return None
    try:
        instant = datetime.datetime.fromisoformat(text.removesuffix("Z"))
        bound = int(instant.replace(tzinfo=datetime.timezone.utc).timestamp())
        return bound + 86399 if len(text) == 10 else bound
    except (ValueError, OverflowError):
        return None


def seconds(value: object) -> int | None:
    """Whole epoch seconds from 1970 through year 9999 in every zone, or None for anything else.

    Text is read as :func:`sgpu._whole.sample` reads it, so only ASCII digits are a time.
    """
    if isinstance(value, str):
        value = _whole.sample(value)
        if value is None:
            return None
    if isinstance(value, float):
        if not value.is_integer():
            return None
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 <= value <= LATEST else None


def instant(value: str | float) -> int | None:
    """A sample time as a service sends it, cut to whole seconds, or None outside :func:`seconds`."""
    if isinstance(value, str):
        number = _whole.sample(value)
        if number is None:
            return None
        value = number
    try:
        moment = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return int(moment) if 0 <= moment <= LATEST else None


def read_time(text: object, form: str) -> time.struct_time | None:
    """``text`` read by ``time.strptime`` in ``form``, or None when it is not text in that form.

    Text with a character beyond ASCII is None too: ``time.strptime`` reads a full-width or
    other non-ASCII digit as a digit.
    """
    if not isinstance(text, str) or not text.isascii():
        return None
    try:
        return time.strptime(text, form)
    except ValueError:
        return None


def formatted(form: str, value: str | float, utc: bool = False) -> str | None:
    """``value`` as ``time.strftime`` writes it, or None when it is no time the platform can show."""
    moment = instant(value)
    if moment is None:
        return None
    return time.strftime(form, time.gmtime(moment) if utc else time.localtime(moment))
