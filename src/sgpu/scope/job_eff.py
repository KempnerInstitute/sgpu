import math
from collections.abc import Sequence
from typing import NamedTuple

from . import metrics
from .config import EDGE_KEYS, TIER_NAMES, TIERS, Thresholds

CATEGORIES = tuple((name, name) for name, _key in TIERS)

NO_DATA = "no-data"

CATEGORY_WORDS = {name.replace(" ", "-"): (name,) for name in TIER_NAMES}
CATEGORY_WORDS.update({"no-data": (NO_DATA,), "bad": ("wasteful", "inefficient")})


def classify_metrics(columns, thresholds: Thresholds | None = None,
                     gpu_only: bool = False) -> list[str]:
    allowed = getattr(thresholds, "vote", None)
    if allowed:
        chosen = [c for c in columns if c in allowed]
    else:
        chosen = metrics.votable(columns)
    return [c for c in chosen if metrics.on_gpu(c)] if gpu_only else chosen


_VERDICT_ORDER = {name: i for i, (name, _role) in enumerate(CATEGORIES)}


def uncorroborated(values: dict[str, float | None],
                   thresholds: Thresholds) -> list[str]:
    """A sentence per busy reading that [eff.corroborate] finds unsupported. Never voted on."""
    out = []
    for header, (other, minimum) in sorted(
            (getattr(thresholds, "corroborate", None) or {}).items()):
        busy, check = values.get(header), values.get(other)
        if busy is None or check is None:
            continue
        if busy >= thresholds.edge("wasteful", header) and check < minimum:
            out.append("%s %.1f is not borne out by %s %.1f: either this GPU's profiling "
                       "counters are dark (a profiler in the job can do that) or the card is "
                       "stuck reporting itself busy; POWER_W and nvidia-smi on the node "
                       "tell which" % (header, busy, other, check))
    return out


def classify(values: dict[str, float], thresholds: Thresholds,
             floor_readings: dict[str, float | None] | None = None,
             columns=None) -> str | None:
    if not values:
        return None
    ceilinged = _ceiling_applies(thresholds, values if columns is None else columns)
    verdict = max((_capped_vote(thresholds, header, value, ceilinged)
                   for header, value in values.items()),
                  key=_VERDICT_ORDER.__getitem__)
    if _below_a_floor(thresholds, floor_readings):
        return _lowered_to(verdict, "inefficient")
    return verdict


class Grade(NamedTuple):
    verdict: str | None
    ballot: dict[str, float]
    thresholds: Thresholds
    floor_readings: dict[str, float | None]


def grade_of(values: dict[str, float], model: str, thresholds: Thresholds) -> Grade | None:
    """The verdict, ballot, thresholds and floor readings for one job, or None with no ballot."""
    voting = classify_metrics(list(values), thresholds)
    ballot = {h: values[h] for h in voting if h in values}
    if not ballot:
        return None
    thresholds = thresholds.for_model(model)
    floor_readings = {h: values.get(h) for h in thresholds.floors}
    verdict = classify(ballot, thresholds, floor_readings, columns=voting)
    return Grade(verdict, ballot, thresholds, floor_readings)


def unceilinged(thresholds: Thresholds, headers) -> list[str]:
    return [h for h in headers if thresholds.vote_ceiling(h) is None]


def _ceiling_applies(thresholds: Thresholds, headers) -> bool:
    return bool(unceilinged(thresholds, headers))


def _capped_vote(thresholds: Thresholds, header: str, value: float,
                 ceilinged: bool = True) -> str:
    voted = thresholds.tier(header, value)
    ceiling = thresholds.vote_ceiling(header) if ceilinged else None
    return _lowered_to(voted, ceiling) if ceiling else voted


def _lowered_to(verdict: str, limit: str) -> str:
    if verdict not in _VERDICT_ORDER or limit not in _VERDICT_ORDER:
        return verdict
    return CATEGORIES[min(_VERDICT_ORDER[verdict], _VERDICT_ORDER[limit])][0]


def _below_a_floor(thresholds: Thresholds, readings) -> bool:
    for header, value in (readings or {}).items():
        if value is None:
            continue
        floor = thresholds.floor_of(header)
        if floor is not None and value < floor:
            return True
    return False


def classify_description(voted: list[str], floors: list[str],
                         thresholds: Thresholds) -> str:
    if not voted:
        return "on nothing: no metric was measured"
    unlimited = unceilinged(thresholds, voted)
    limited = [h for h in voted if h not in unlimited] if unlimited else []
    text = "by best of %s" % ", ".join(voted)
    extra = []
    for header in limited:
        extra.append("%s can vote no higher than %s"
                     % (header, thresholds.vote_ceiling(header)))
    if floors:
        extra.append("%s lowers it below the floor" % ", ".join(sorted(floors)))
    if extra:
        text += " (%s)" % "; ".join(extra)
    return text


_WORST_TIERS = ("wasteful",)


def _metric_range(name: str, thresholds: Thresholds, header: str) -> str:
    if name in _WORST_TIERS:
        return "<%g%%" % thresholds.edge("wasteful", header)
    below = dict(TIERS)[name]
    above = EDGE_KEYS[EDGE_KEYS.index(below) - 1] if below else None
    lo = thresholds.edge(above, header) if above else None
    return ("%g-%g%%" % (lo, thresholds.edge(below, header)) if below
            else ">%g%%" % thresholds.edge(EDGE_KEYS[-1], header))


def tier_range(name: str, thresholds: Thresholds, metrics: list[str]) -> str:
    metrics = list(metrics) or [""]
    spans = [_metric_range(name, thresholds, m) for m in metrics]
    if len(set(spans)) == 1:
        return spans[0]
    return ", ".join("%s %s" % (m, span) for m, span in zip(metrics, spans))


def _tier_agrees(name: str, thresholds: Thresholds, metrics: list[str]) -> bool:
    return len({_metric_range(name, thresholds, m) for m in metrics or [""]}) == 1


def tier_criteria(name: str, metrics: list[str], thresholds: Thresholds) -> str:
    if name in _WORST_TIERS:
        return ", ".join("%s <%g%%" % (m, thresholds.edge("wasteful", m))
                         for m in metrics)
    if _tier_agrees(name, thresholds, metrics):
        return "best of %s: %s" % (", ".join(metrics),
                                   tier_range(name, thresholds, metrics))
    return "best of %s" % tier_range(name, thresholds, metrics)

FLAT_IDLE = "flat-idle"
BURSTY = "bursty"
DECLINING = "declining"
STEADY = "steady"


def cutoff(thresholds: Thresholds, header: str, model: str = "") -> float | None:
    if metrics.has_role(header, metrics.MEMORY):
        return None
    floor = thresholds.floor_of(header, model)
    if floor is not None:
        return floor
    if not header.endswith("%"):
        return None
    return thresholds.edge("wasteful", header)


def below_share(samples, limit: float | None) -> float | None:
    if limit is None:
        return None
    values = [v for v in samples if v is not None]
    if not values:
        return None
    return sum(1 for v in values if v < limit) / len(values)


def longest_idle(stamped, limit: float | None, step: int,
                 breaks: frozenset[int] = frozenset()) -> int | None:
    """The longest run of idle samples, a step apart, that no stamp in ``breaks`` divides."""
    if limit is None:
        return None
    ordered = sorted((s, v) for s, v in stamped if v is not None)
    if not ordered:
        return None
    best = run = 0
    previous = None
    for stamp, value in ordered:
        contiguous = previous is not None and stamp - previous <= step and stamp not in breaks
        run = (run + 1) if (value < limit and contiguous) else (1 if value < limit else 0)
        best = max(best, run)
        previous = stamp
    return best * step


_IDLE, _UNKNOWN, _BUSY = 0, 1, 2


def _rank(value, limit: float) -> int:
    if value is None or not math.isfinite(value):
        return _UNKNOWN
    return _BUSY if value >= limit else _IDLE


def trailing_idle(stamped, limit: float | None, step: int,
                  breaks: frozenset[int] = frozenset()) -> int | None:
    """Seconds of unbroken idle under ``limit`` ending at the newest scrape, or None if unknown.

    The run is timed from its oldest sample to its newest, so ``n`` samples a step apart are
    ``(n - 1) * step`` seconds and a single idle sample is no idle time at all. Unlike
    longest_idle, a recovered job reads zero. Two samples at one stamp count once, as the
    busier of the two, so a duplicated series cannot double the idle time. A sample that is not
    a finite number is unknown: it ends the run, and at the newest stamp it makes the answer
    unknown, since nothing then says the job is idle now. A sample at a stamp in ``breaks``
    does not continue from the one before it, so an idle one there is the oldest of the run.
    """
    if limit is None:
        return None
    rank: dict[int, int] = {}
    for stamp, value in stamped:
        rank[stamp] = max(_rank(value, limit), rank.get(stamp, _IDLE))
    ordered = sorted(rank, reverse=True)
    if not ordered or rank[ordered[0]] == _UNKNOWN:
        return None
    oldest = ordered[0]
    for stamp in ordered:
        if rank[stamp] != _IDLE or oldest - stamp > step:
            break
        oldest = stamp
        if stamp in breaks:
            break
    return ordered[0] - oldest


def _shape_rank(thresholds: Thresholds, header: str, value: float | None,
                limit: float | None) -> int | None:
    if value is None:
        return None
    tier = thresholds.tier(header, value)
    if tier:
        return _VERDICT_ORDER[tier]
    if limit is None:
        return None
    return 0 if value < limit else len(TIER_NAMES) - 1


def series_shape(thresholds: Thresholds, header: str, peak: float | None,
                 rung_means: list[float | None],
                 limit: float | None = None) -> str:
    ranks = [rank for rank in
             (_shape_rank(thresholds, header, m, limit) for m in rung_means)
             if rank is not None]
    peak_rank = _shape_rank(thresholds, header, peak, limit)
    if peak_rank is None or not ranks:
        return NO_DATA
    if peak_rank == 0:
        return FLAT_IDLE
    if all(b <= a for a, b in zip(ranks, ranks[1:])) and ranks[-1] < ranks[0]:
        return DECLINING
    if peak_rank == len(TIER_NAMES) - 1 and ranks[0] <= _VERDICT_ORDER[TIER_NAMES[1]]:
        return BURSTY
    return STEADY


def median_swing(stamped, step: int) -> float | None:
    ordered = sorted((s, v) for s, v in stamped if v is not None)
    jumps = [abs(b - a) for (sa, a), (sb, b) in zip(ordered, ordered[1:])
             if sb - sa <= step]
    if not jumps:
        return None
    jumps.sort()
    middle = len(jumps) // 2
    if len(jumps) % 2:
        return jumps[middle]
    return (jumps[middle - 1] + jumps[middle]) / 2


def bucket_edges(start: int, end: int, n: int) -> list[tuple[int, int]]:
    n = max(1, n)
    span = max(0, end - start)
    return [(start + span * i // n, start + span * (i + 1) // n) for i in range(n)]


def bucket(pairs, start: int, end: int, n: int,
           reduce=None) -> list[float | None]:
    n = max(1, n)
    span = max(0, end - start)
    held: list[list[float]] = [[] for _ in range(n)]
    for stamp, value in pairs:
        if value is None or stamp < start or stamp > end:
            continue
        index = n - 1 if span == 0 else min(n - 1, (stamp - start) * n // span)
        held[index].append(value)
    if reduce is None:
        def reduce(values):
            return sum(values) / len(values)
    return [reduce(values) if values else None for values in held]


def full_scale(thresholds: Thresholds, header: str,
               model: str = "") -> float | None:
    if metrics.has_role(header, metrics.MEMORY):
        return None
    if header.endswith("%"):
        return 100.0
    floor = thresholds.floor_of(header, model)
    return 2.0 * floor if floor else None


class Measured(NamedTuple):
    idle: int
    active: int
    missing: int


def measured_time(stamped, limit: float | None, step: int,
                  expected: int | None = None) -> Measured | None:
    if limit is None:
        return None
    values = [v for _s, v in stamped if v is not None]
    if not values:
        return None
    idle = sum(1 for v in values if v < limit)
    missing = max(0, (expected or 0) - len(values))
    return Measured(idle * step, (len(values) - idle) * step, missing * step)


def idle_stamps(stamped, limit: float | None) -> set | None:
    if limit is None:
        return None
    return {s for s, v in stamped if v is not None and v < limit}


def concurrent_idle(stamp_sets: Sequence[set | None], step: int) -> int:
    sets = [s for s in stamp_sets if s is not None]
    if not sets:
        return 0
    shared = set(sets[0])
    for other in sets[1:]:
        shared &= other
    return len(shared) * step


def sustain_samples(step: int) -> int:
    return max(3, -(-300 // max(1, step)))


class IdleSince(NamedTuple):
    at: int
    seconds: int


def went_idle(stamped, limit: float | None, step: int,
              sustained: int | None = None,
              breaks: frozenset[int] = frozenset()) -> IdleSince | None:
    """Where the idle run that ends at the newest sample began, when both that run and the
    work before it last ``sustained`` samples.

    The run is idle samples a step apart that no stamp in ``breaks`` divides.
    """
    if limit is None:
        return None
    ordered = sorted((s, v) for s, v in stamped if v is not None)
    if not ordered:
        return None
    sustained = sustain_samples(step) if sustained is None else sustained
    tail: list[int] = []
    previous = None
    for stamp, value in reversed(ordered):
        if value >= limit or (previous is not None
                              and (previous - stamp > step or previous in breaks)):
            break
        tail.append(stamp)
        previous = stamp
    if len(tail) < sustained:
        return None
    worked = sum(1 for stamp, value in ordered if stamp < tail[-1] and value >= limit)
    if worked < sustained:
        return None
    return IdleSince(at=tail[-1], seconds=len(tail) * step)


def distribution(values, thresholds: Thresholds, header: str,
                 model: str = "") -> list[tuple[str, int]]:
    measured = [v for v in values if v is not None]
    limit = cutoff(thresholds, header, model)
    if limit is None or not measured:
        return []
    if not header.endswith("%"):
        below = sum(1 for v in measured if v < limit)
        return [("below", below), ("at or above", len(measured) - below)]
    counts = {name: 0 for name in TIER_NAMES}
    for value in measured:
        tier = thresholds.tier(header, value)
        if tier in counts:
            counts[tier] += 1
    return [(name, counts[name]) for name in TIER_NAMES]


YOUNG = "young"
THIN = "thin"
SPARSE = "sparse"
STALE = "stale"
GAPPY = "gappy"
ALIASED = "aliased"
PEAKED = "peaked"

SUPPRESSING = (YOUNG, THIN, SPARSE)

MIN_SAMPLES = 30

THIN_COVERAGE = 0.90
SPARSE_COVERAGE = 0.50

ALIASED_SHARE = 0.50
ALIASED_RANGE = 10.0
ALIASED_PAIRS = 10


class JobRuntime(NamedTuple):
    """How long a job has run, whether it still runs, and its start and end as epochs.

    ``end`` is None while the job runs, and either bound is None when the scheduler gave none.
    """

    elapsed: int | None
    unfinished: bool
    start: int | None = None
    end: int | None = None


def too_young(elapsed: int | None, window: int | None,
              unfinished: bool) -> bool:
    if window is None or elapsed is None or not unfinished:
        return False
    return elapsed < window


def coverage(measured: int, expected: int | None) -> float | None:
    if not expected or expected <= 0:
        return None
    return min(1.0, measured / expected)


def aliased(low: float | None, peak: float | None, swing: float | None,
            pairs: int) -> bool:
    if swing is None or low is None or peak is None or pairs < ALIASED_PAIRS:
        return False
    spread = peak - low
    return spread >= ALIASED_RANGE and swing / spread >= ALIASED_SHARE


def freshness_limit(step: int) -> int:
    """How old, in seconds, a series' newest sample may be before the series is stale."""
    return max(3 * step, 300)


def qualifiers(n: int, expected: int | None, low: float | None,
               peak: float | None, swing: float | None, pairs: int,
               limit: float | None, newest_age: int | None = None,
               step: int = 60, young: bool = False) -> list[str]:
    found = []
    if young:
        found.append(YOUNG)
    if expected is not None and expected < MIN_SAMPLES:
        found.append(THIN)
    share = coverage(n, expected)
    if share is not None:
        if share < SPARSE_COVERAGE:
            found.append(SPARSE)
        elif share < THIN_COVERAGE:
            found.append(GAPPY)
    if newest_age is not None and newest_age > freshness_limit(step):
        found.append(STALE)
    if aliased(low, peak, swing, pairs):
        found.append(ALIASED)
    if limit is not None and peak is not None and peak >= limit:
        found.append(PEAKED)
    return found
