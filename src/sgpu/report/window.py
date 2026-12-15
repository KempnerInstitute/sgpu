from typing import NamedTuple

from sgpu.scope.config import format_duration, parse_duration
from sgpu.scope.errors import ScopeError


class Slice(NamedTuple):
    begin: int | None = None
    end: int | None = None
    last: int | None = None

    @property
    def whole(self) -> bool:
        return self.begin is None and self.end is None and self.last is None

    def bounds(self, started: int, ended: int):
        if self.last is not None:
            return max(started, ended - self.last), ended
        first = started if self.begin is None else started + self.begin
        final = ended if self.end is None else started + self.end
        return min(max(first, started), ended), min(max(final, started), ended)


def parse(text: str | None) -> Slice:
    if text is None or not str(text).strip():
        return Slice()
    raw = str(text).strip()
    if ":" not in raw:
        return Slice(last=parse_duration(raw))
    head, _, tail = raw.partition(":")
    if not head and not tail:
        raise ScopeError(
            "--ts ':' names no slice at all. Give one side or both: '30m:90m', ':90m', "
            "'30m:', or a bare duration for the last N ('90m').")
    begin = parse_duration(head) if head.strip() else None
    end = parse_duration(tail) if tail.strip() else None
    if begin is not None and end is not None and end <= begin:
        raise ScopeError(
            "--ts %s ends at or before it begins. Both sides are offsets from the START of "
            "the run, so the second must be the larger." % raw)
    return Slice(begin=begin, end=end)


def describe(slice_: Slice) -> str:
    if slice_.whole:
        return "every sample collected"
    if slice_.last is not None:
        return "the last %s of each run" % _span(slice_.last)
    if slice_.begin is None:
        return "the first %s of each run" % _span(slice_.end)
    if slice_.end is None:
        return "from %s into each run to its end" % _span(slice_.begin)
    return "from %s to %s into each run" % (_span(slice_.begin), _span(slice_.end))


def _span(seconds: int | None) -> str:
    return "?" if seconds is None else format_duration(seconds)
