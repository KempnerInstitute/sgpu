"""The range rules of Prometheus that a verdict's fetch depends on, answered from raw scrapes.

A plain selector answers each step with its newest raw sample of the last five minutes, and
none when that sample is a staleness marker; timestamp() of a plain selector answers with that
sample's own time. A rate over N seconds answers where two raw samples fall in its window, a
series named in count_over_time(...[Ns]) must have one there, and a series named in
timestamp(...) > time() - N must have its newest raw sample strictly within the N seconds
before the step. A window is closed at its start when ``closed`` is true, as Prometheus 2.x
has it, and open there otherwise, as Prometheus 3 has it: only a scrape exactly on a window's
start is answered differently. Nothing else of PromQL is modeled.
"""
import re

LOOKBACK = 300

STALE = "stale"

_SCRAPE_TIME = re.compile(r"timestamp\((\w+)(?:\{[^}]*\})?\)$")

_NAME = re.compile(r"\(*(?:rate\()?(\w+)\{")

_RATE = re.compile(r"\(*rate\((\w+)\{[^}]*\}\[(\d+)s\]\)")

_COUNTED = re.compile(r"count_over_time\((\w+)(?:\{[^}]*\})?\[(\d+)s\]\)")

_STAMPED = re.compile(r"timestamp\((\w+)(?:\{[^}]*\})?\) > time\(\) - (\d+)")


class Ranges:
    """Range answers over ``raw``, which gives a metric name's raw scrapes as (stamp, mark)
    pairs in time order, the mark STALE for a staleness marker."""

    def __init__(self, raw, closed=False):
        self.raw, self.closed = raw, closed

    def name(self, query):
        """The metric a query reads its values from."""
        asked = _SCRAPE_TIME.match(query) or _NAME.match(query)
        return asked.group(1)

    def newest(self, name, at):
        seen = [(stamp, mark) for stamp, mark in self.raw(name)
                if stamp <= at and at - stamp < LOOKBACK]
        if not seen or seen[-1][1] == STALE:
            return None
        return seen[-1][0]

    def _within(self, name, at, seconds):
        return [stamp for stamp, mark in self.raw(name)
                if mark != STALE and stamp <= at
                and (at - stamp <= seconds if self.closed else at - stamp < seconds)]

    def scrape_time(self, query, at):
        """The raw scrape time a timestamp() query answers at ``at``, or None for no answer."""
        return self.newest(_SCRAPE_TIME.match(query).group(1), at)

    def asks_scrape_time(self, query):
        return _SCRAPE_TIME.match(query) is not None

    def answers(self, query, at):
        """Whether a query for values answers at ``at``."""
        rate = _RATE.match(query)
        if rate:
            present = len(self._within(rate.group(1), at, int(rate.group(2)))) >= 2
        else:
            present = self.newest(self.name(query), at) is not None
        if not present:
            return False
        if not all(self._within(name, at, int(seconds))
                   for name, seconds in _COUNTED.findall(query)):
            return False
        for name, seconds in _STAMPED.findall(query):
            newest = self.newest(name, at)
            if newest is None or newest <= at - int(seconds):
                return False
        return True
