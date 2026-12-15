import math
import re
from typing import NamedTuple

from .. import _whole

_SIZE_UNITS = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4, "P": 1024 ** 5}

UNBOUNDED = ("UNLIMITED", "PARTITION_LIMIT")

_HEADER_UNITS = {"CPU-MEM": "GiB", "GPU-MEM": "GiB"}

_SUFFIX_UNITS = (
    ("%", "percent"),
    ("_MBs", "MB/s"),
    ("_W", "W"),
    ("_C", "Celsius"),
    ("_MHz", "MHz"),
    ("_GB", "GiB"),
    ("_kWh", "kWh"),
)


def unit_of(header: str) -> str:
    """The unit of a column header."""
    for suffix, unit in _SUFFIX_UNITS:
        if header.endswith(suffix):
            return unit
    return _HEADER_UNITS.get(header, "")


def parse_duration(text: str) -> float | None:
    text = str(text or "").strip()
    if not text:
        return None
    days, _, rest = text.partition("-")
    if not rest:
        rest, days = days, "0"
    parts = rest.split(":")
    if not 1 <= len(parts) <= 3:
        return None
    try:
        values = [float(p) for p in parts]
        while len(values) < 3:
            values.insert(0, 0.0)
        return int(days) * 86400 + values[0] * 3600 + values[1] * 60 + values[2]
    except ValueError:
        return None


def parse_size(text: str) -> float | None:
    text = str(text or "").strip()
    if not text:
        return None
    match = re.match(r"^([0-9.]+)\s*([KMGTP]?)", text, re.IGNORECASE)
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    return value * _SIZE_UNITS.get(match.group(2).upper(), 1)


def parse_tres(text: str) -> dict[str, str]:
    found = {}
    for item in str(text or "").split(","):
        key, sep, value = item.partition("=")
        if sep:
            found[key.strip()] = value.strip()
    return found


def timelimit_seconds(text: str) -> int | None:
    """Seconds, or None when unbounded or not a duration."""
    if str(text or "").strip().upper() in UNBOUNDED:
        return None
    seconds = parse_duration(text)
    return None if seconds is None else int(seconds)


class Alloc(NamedTuple):
    """What Slurm granted. A field AllocTRES leaves out or writes as no whole number is 0, which
    the archive reads as unknown, never a truncated or rounded count."""

    cpus: int = 0
    mem_bytes: int = 0
    nodes: int = 0
    gpus: int = 0


def _bytes(text: str) -> int:
    size = parse_size(text)
    return int(size) if size is not None and math.isfinite(size) else 0


def alloc_of(tres: str) -> Alloc:
    """What Slurm granted, out of one AllocTRES string.

    The GPU count is the untyped ``gres/gpu`` one, else the sum of the typed ones; a typed count
    that is no whole number leaves that sum unknown.
    """
    found = parse_tres(tres)
    gpus = _whole.count(found.get("gres/gpu"))
    if not gpus:
        typed = [_whole.count(found[key]) for key in found if key.startswith("gres/gpu:")]
        gpus = None if None in typed else sum(n for n in typed if n is not None)
    return Alloc(cpus=_whole.count(found.get("cpu")) or 0,
                 mem_bytes=_bytes(found.get("mem", "")),
                 nodes=_whole.count(found.get("node")) or 0,
                 gpus=gpus or 0)
