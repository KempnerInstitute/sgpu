from collections.abc import Callable, Sequence
from typing import Optional

from .dcgm import JobGpuData, applicable_derived
from .running import range_window
from .store_worker import Held
from .timeseries import JobSeries, _apply_derived

DEFAULT_TIMEOUT = 2.0


_TALLY = {"served": 0, "live": 0}


def reset_tally() -> None:
    _TALLY["served"] = _TALLY["live"] = 0
    _TALLY["why"] = ""
    _TALLY["from"] = []


def note_served() -> None:
    _TALLY["served"] += 1


def note_live() -> None:
    _TALLY["live"] += 1


def tally():
    return _TALLY["served"], _TALLY["live"]


def note_location(path: str) -> None:
    seen = _TALLY.setdefault("from", [])
    if path not in seen:
        seen.append(path)


def served_from() -> tuple[str, ...]:
    return tuple(_TALLY.get("from", ()))


def why() -> str:
    return _TALLY.get("why", "") or ""


def via() -> str:
    served, live = tally()
    return "store" if served and not live else ""


class _Site:
    __slots__ = ("path", "client", "dead", "why")

    def __init__(self, path: str) -> None:
        self.path = path
        self.client = None
        self.dead = False
        self.why = ""

    @property
    def name(self) -> str:
        return self.path.rstrip("/").rsplit("/", 1)[-1] or self.path


class StoreBackend:
    def __init__(self, paths: Sequence[str], nolock: bool | None = None,
                 timeout: float = DEFAULT_TIMEOUT, cluster: str = "",
                 sampling_period: int = 60, requery_empty: bool = False) -> None:
        self.paths = [p for p in paths if p]
        self.nolock = nolock
        self.requery_empty = requery_empty
        self._empty: dict[tuple[int, int], bool] = {}
        self.timeout = timeout or DEFAULT_TIMEOUT
        self.cluster = cluster
        self.sampling_period = sampling_period or 60
        self._sites = [_Site(p) for p in self.paths]
        self.opened: list[str] = []
        self._held: dict[tuple[int, int], Held | None] = {}
        reset_tally()

    @property
    def dead(self) -> bool:
        return not self._sites or all(site.dead for site in self._sites)

    @property
    def why(self) -> str:
        return "; ".join("%s: %s" % (s.name, s.why) for s in self._sites if s.dead)

    def _give_up(self, site: "_Site", why: str) -> None:
        site.dead = True
        site.why = why
        _TALLY["why"] = self.why

    def _ask(self, site: "_Site", op: str, *args):
        if site.dead:
            return None
        if site.client is None:
            from .. import _bounded
            site.client = _bounded.Client(
                "sgpu.scope.store_worker", timeout=self.timeout,
                setup=(site.path, self.nolock, self.cluster))
        ok, value = site.client.ask(op, *args)
        if ok:
            return value
        if site.client.dead:
            self._give_up(site, site.client.why)
            return None
        return None

    def _owner(self, shard_path: str) -> Optional["_Site"]:
        for site in self._sites:
            root = site.path.rstrip("/")
            if shard_path == root or shard_path.startswith(root + "/"):
                return site
        return None

    def _elsewhere(self, held: "Held", serves: Callable[["Held"], bool]) -> Optional["Held"]:
        """The same run on another copy that ``serves`` accepts, when the first has stopped."""
        owner = self._owner(held.path)
        for site in self._sites:
            if site is owner or site.dead:
                continue
            answer = self._ask(site, "look", held.jobid_raw, held.run_start)
            if answer is None:
                continue
            other, opened, _empty = answer
            for path in opened:
                if path not in self.opened:
                    self.opened.append(path)
            if other is not None and serves(other):
                note_location(site.path)
                return other
        return None

    def _payload(self, held: "Held", op: str, args_for: Callable[["Held"], tuple | None]):
        """`op` against whichever copy can serve it, rather than only the first.

        ``args_for`` gives the op's arguments for a copy, or None when that copy cannot serve
        the request. Another copy is checked again before it is read, since its coverage, step
        and metrics need not match the first one's.
        """
        owner = self._owner(held.path)
        args = args_for(held)
        answer = (self._ask(owner, op, held.path, held.jobid_raw, held.run_start, *args)
                  if owner is not None and args is not None else None)
        if answer:
            return answer
        other = self._elsewhere(held, lambda copy: args_for(copy) is not None)
        if other is None:
            return answer
        site = self._owner(other.path)
        more = args_for(other)
        if site is None or more is None:
            return answer
        return self._ask(site, op, other.path, other.jobid_raw, other.run_start, *more)

    def close(self) -> None:
        for site in self._sites:
            if site.client is not None:
                site.client.close()
                site.client = None

    def _find(self, record) -> Held | None:
        if self.dead or getattr(record, "unfinished", False):
            return None
        try:
            key = (int(record.jobid_raw), int(record.start))
        except (TypeError, ValueError):
            return None
        if key in self._held:
            return self._held[key]
        raw, run_start = key
        found = None
        empty = False
        for site in self._sites:
            answer = self._ask(site, "look", raw, run_start)
            if answer is None:
                continue
            held, opened, was_empty = answer
            for path in opened:
                if path not in self.opened:
                    self.opened.append(path)
            empty = empty or was_empty
            if held is not None:
                found = held
                note_location(site.path)
                break
        if found is None and empty:
            self._empty[key] = True
        self._held[key] = found
        return found

    def warm(self, records: Sequence) -> None:
        if self.dead:
            return
        keys = []
        for record in records:
            if getattr(record, "unfinished", False):
                continue
            try:
                key = (int(record.jobid_raw), int(record.start))
            except (TypeError, ValueError):
                continue
            if key not in self._held:
                keys.append(key)
        remaining = list(dict.fromkeys(keys))
        if not remaining:
            return
        empty_seen = set()
        for site in self._sites:
            if not remaining:
                break
            answers = self._ask(site, "look_many", remaining)
            if not answers:
                continue
            still = []
            for key in remaining:
                answer = answers.get(key)
                if answer is None:
                    still.append(key)
                    continue
                held, opened, was_empty = answer
                for path in opened:
                    if path not in self.opened:
                        self.opened.append(path)
                if was_empty:
                    empty_seen.add(key)
                if held is None:
                    still.append(key)
                    continue
                self._held[key] = held
                note_location(site.path)
            remaining = still
        for key in remaining:
            if key in empty_seen:
                self._empty[key] = True
            self._held.setdefault(key, None)

    def answered_empty(self, record) -> bool:
        if self.requery_empty or self.dead:
            return False
        self._find(record)
        try:
            key = (int(record.jobid_raw), int(record.start))
        except (TypeError, ValueError):
            return False
        return bool(self._empty.get(key))

    def _period(self, held: Held) -> int:
        """The step the collector stored on: the shard's pinned step, else the sampling period.

        A request that names its own step is checked against what the shard holds as it is.
        """
        return held.grid_step or self.sampling_period

    def covers(self, record, specs: Sequence, window: int | None,
               step: int | None, host_specs: Sequence = ()) -> bool:
        held = self._find(record)
        return held is not None and self._serves(record, held, specs, window, step, host_specs)

    def _serves(self, record, held: Held, specs: Sequence, window: int | None,
                step: int | None, host_specs: Sequence = ()) -> bool:
        """Whether this copy of the run holds the metrics, step and span the request names."""
        wanted = {getattr(spec, "key", "") for spec in specs}
        wanted.discard("")
        if not held.asked or (wanted - held.asked):
            return False
        hosted = {getattr(spec, "key", "") for spec in host_specs}
        hosted.discard("")
        if hosted - held.host_asked:
            return False
        try:
            begin, want_step = range_window(record.start, record.end, window,
                                            self._period(held), step)
        except (TypeError, ValueError):
            return False
        if want_step != held.step or held.step != held.step_max:
            return False
        last = begin + ((record.end - begin) // want_step) * want_step
        return held.first_stamp <= begin and held.last_stamp >= last

    def summary(self, records: Sequence, specs: Sequence) -> dict[str, JobGpuData]:
        """The figures of each run the archive answers; a run missing here is a miss.

        A run the archive holds with no samples answers as an empty JobGpuData, as a live
        query that finds no cards does, so the caller does not ask Prometheus again.
        """
        by_key = {getattr(s, "key", ""): getattr(s, "header", "") for s in specs}
        by_key.update({d.key: d.header for d in applicable_derived(list(specs))})
        out: dict[str, JobGpuData] = {}
        needed = {getattr(s, "key", "") for s in specs}
        needed.discard("")

        def args_for(copy: Held) -> tuple | None:
            return () if copy.asked and not (needed - copy.asked) else None

        self.warm(records)
        for record in records:
            held = self._find(record)
            if held is None or args_for(held) is None:
                if held is None and self.answered_empty(record):
                    note_served()
                    out[record.jobid] = JobGpuData()
                    continue
                note_live()
                continue
            rows = self._payload(held, "figures", args_for)
            if not rows:
                note_live()
                continue
            note_served()
            overall: dict = {}
            per_gpu: dict = {}
            per_node: dict = {}
            for level, unit, metric, value in rows:
                header = by_key.get(metric)
                if not header or value is None:
                    continue
                if level == "job":
                    overall[header] = value
                elif level == "gpu":
                    node, _, minor = unit.rpartition("/")
                    per_gpu.setdefault((node, minor), {})[header] = value
                elif level == "node":
                    per_node.setdefault(unit, {})[header] = value
            out[record.jobid] = JobGpuData(overall, per_gpu, per_node)
        return out

    def series(self, record, specs: Sequence, host_specs: Sequence,
               window: int | None, step: int | None) -> JobSeries | None:
        """The run's series from the archive, or None when the archive cannot answer for it.

        A run the archive holds with no samples answers as a series with no cards, so the
        caller does not ask Prometheus again.
        """
        held = (self._find(record) if self.covers(record, specs, window, step, host_specs)
                else None)
        if held is None:
            if self.answered_empty(record):
                note_served()
                return JobSeries(jobid=record.jobid, user=getattr(record, "user", "") or "")
            note_live()
            return None
        gpu_keys = {getattr(s, "key", ""): getattr(s, "header", "") for s in specs}
        host_keys = {getattr(s, "key", ""): getattr(s, "header", "") for s in host_specs}

        def args_for(copy: Held) -> tuple | None:
            if not self._serves(record, copy, specs, window, step, host_specs):
                return None
            begin, want_step = range_window(record.start, record.end, window,
                                            self._period(copy), step)
            return begin, want_step, gpu_keys, host_keys

        found = self._payload(held, "samples", args_for)
        if found is None:
            note_live()
            return None
        note_served()
        cards, gpu, host = found
        _apply_derived(list(specs), gpu)
        return JobSeries(jobid=record.jobid, user=getattr(record, "user", "") or "",
                         gpus=cards, gpu=gpu, host=host)
