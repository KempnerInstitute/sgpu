import contextlib
import os
import sqlite3
import sys

from .. import _bounded, _cliutil
from . import dcgm, store


class Held:
    """A run the archive holds; ``grid_step`` is the step its shard was pinned to, if any.

    ``asked`` and ``host_asked`` are the GPU and host metrics the run is known to have been
    asked for.
    """

    __slots__ = ("path", "first_stamp", "last_stamp", "step", "step_max", "metrics",
                 "figures", "asked", "run_start", "jobid_raw", "grid_step", "host_asked")

    def __init__(self, path, first_stamp, last_stamp, step, step_max, metrics,
                 figures, asked, run_start, jobid_raw, grid_step=None, host_asked=None):
        self.path, self.first_stamp, self.last_stamp = path, first_stamp, last_stamp
        self.step, self.step_max, self.metrics = step, step_max, metrics
        self.figures, self.asked = figures, asked
        self.run_start, self.jobid_raw = run_start, jobid_raw
        self.grid_step = grid_step
        self.host_asked = set() if host_asked is None else host_asked


class Reader:
    def __init__(self, root: str, nolock: bool | None, cluster: str) -> None:
        self.root = root
        self.nolock = nolock
        self.cluster = cluster
        self._columns: dict[str, set] = {}

    def _shards(self) -> list[str]:
        try:
            return [shard.path for shard in store.shards_in(self.root)]
        except OSError:
            return []


    CHUNK = 400

    def look(self, raw: int, run_start: int):
        key = (int(raw), int(run_start))
        return self.look_many([key])[key]

    def look_many(self, keys):
        wanted = {(int(raw), int(run_start)) for raw, run_start in keys}
        out = {key: [None, [], False] for key in wanted}
        remaining = set(wanted)
        for path in self._shards():
            if not remaining:
                break
            if not os.path.isfile(path):
                continue
            try:
                self._read(path, lambda db: self._fold(db, path, remaining, out))
            except sqlite3.Error:
                continue
        return {key: tuple(value) for key, value in out.items()}

    def _fold(self, db, path: str, remaining: set, out: dict) -> None:
        """Note each run this shard holds; one stored with no cards was answered empty.

        A run with cards but no samples is neither: what its collection did not ask for may
        have samples.
        """
        marked, serialised, recorded = self._marked(db, path, remaining)
        if not marked:
            return
        spans = self._spans(db, marked)
        metrics = self._metrics(db, "gpu_scrapes", marked, "")
        figures = self._metrics(db, "job_metrics", marked, " AND level = 'job'")
        hosts = self._metrics(db, "host_scrapes", marked, "")
        carded = self._carded(db, {key for key in serialised if spans.get(key) is None})
        grid_step = self._grid_step(db)
        for key in marked:
            out[key][1].append(path)
            span = spans.get(key)
            if span is None or span[0] is None:
                if key in serialised and key not in carded:
                    out[key][2] = True
                continue
            raw, run_start = key
            series, figured = metrics.get(key, set()), figures.get(key, set())
            asked, host_asked = store.proven_metrics(recorded.get(key), series | figured,
                                                     hosts.get(key, set()))
            out[key][0] = Held(
                path=path, first_stamp=span[0], last_stamp=span[1], step=span[2],
                step_max=span[3], metrics=series, figures=figured, asked=asked,
                host_asked=host_asked, run_start=run_start, jobid_raw=raw,
                grid_step=grid_step)
            remaining.discard(key)

    @staticmethod
    def _grid_step(db) -> int | None:
        try:
            pinned = store.grid_of(db)
        except sqlite3.Error:
            return None
        return pinned[1] if pinned else None

    def _batches(self, keys):
        raws = sorted({raw for raw, _ in keys})
        for at in range(0, len(raws), self.CHUNK):
            yield raws[at:at + self.CHUNK]

    def _rows(self, db, sql: str, raws):
        return db.execute(sql % ",".join("?" * len(raws)),
                          [self.cluster] + list(raws))

    def _marked(self, db, path: str, keys):
        have = self._columns.get(path)
        if have is None:
            have = {row[1] for row in db.execute("PRAGMA table_info(archived_jobs)")}
            self._columns[path] = have
        columns = ", ".join(name if name in have else "NULL"
                            for name in ("series_at", "metrics"))
        marked, serialised, recorded = set(), set(), {}
        for raws in self._batches(keys):
            for raw, run_start, collected_at, series_at, listed in self._rows(
                    db, "SELECT jobid_raw, run_start, collected_at, " + columns +
                        " FROM archived_jobs WHERE cluster = ? AND jobid_raw IN (%s)", raws):
                key = (raw, run_start)
                if key not in keys or not collected_at:
                    continue
                marked.add(key)
                recorded[key] = listed
                if series_at:
                    serialised.add(key)
        return marked, serialised, recorded

    def _carded(self, db, keys) -> set:
        found = set()
        for raws in self._batches(keys):
            for raw, run_start in self._rows(
                    db, "SELECT DISTINCT jobid_raw, run_start FROM archived_gpus "
                        "WHERE cluster = ? AND jobid_raw IN (%s)", raws):
                if (raw, run_start) in keys:
                    found.add((raw, run_start))
        return found

    def _spans(self, db, keys):
        out = {}
        for raws in self._batches(keys):
            for raw, run_start, first, last, step, step_max in self._rows(
                    db, "SELECT jobid_raw, run_start, MIN(first_stamp), MAX(last_stamp), "
                        "MIN(step), MAX(step) FROM gpu_scrapes WHERE cluster = ? "
                        "AND jobid_raw IN (%s) GROUP BY jobid_raw, run_start", raws):
                key = (raw, run_start)
                if key in keys:
                    out[key] = (first, last, step, step_max)
        return out

    def _metrics(self, db, table: str, keys, extra: str):
        out = {}
        for raws in self._batches(keys):
            for raw, run_start, metric in self._rows(
                    db, "SELECT DISTINCT jobid_raw, run_start, metric FROM " + table +
                        " WHERE cluster = ? AND jobid_raw IN (%s)" + extra, raws):
                key = (raw, run_start)
                if key in keys:
                    out.setdefault(key, set()).add(metric)
        return out

    def _reading(self, path: str) -> contextlib.closing[sqlite3.Connection]:
        return contextlib.closing(store.connect(path, nolock=self.nolock, read_only=True))

    def _read(self, path: str, work):
        try:
            with self._reading(path) as db:
                return work(db)
        except Exception as exc:
            if not _cliutil.stale_read(exc):
                raise
        with self._reading(path) as db:
            return work(db)

    def figures(self, path: str, jobid_raw: int, run_start: int) -> list[tuple]:
        def work(db):
            version = self._units_select(db, "job_metrics")
            have = {row[1] for row in db.execute("PRAGMA table_info(job_metrics)")}
            maximum = "max" if "max" in have else "NULL"
            rows = list(db.execute(
                "SELECT level, unit, metric, value, %s, %s FROM job_metrics WHERE cluster = ? "
                "AND jobid_raw = ? AND run_start = ?" % (version, maximum),
                (self.cluster, jobid_raw, run_start)))
            out = [(level, unit, metric, store.corrected(metric, value, units_version))
                   for level, unit, metric, value, units_version, _ in rows]
            stored = {(level, unit, metric) for level, unit, metric, _ in out}
            for level, unit, metric, _, units_version, maximum in rows:
                if maximum is None:
                    continue
                for peak, mean in dcgm.PEAK_OF.items():
                    if metric == mean and (level, unit, peak) not in stored:
                        out.append((level, unit, peak, store.corrected(mean, maximum, units_version)))
            return out
        return self._read(path, work)

    @staticmethod
    def _units_select(db, table: str) -> str:
        have = {row[1] for row in db.execute("PRAGMA table_info(%s)" % table)}
        return "units_version" if "units_version" in have else "1"

    def samples(self, path: str, jobid_raw: int, run_start: int, begin: int, step: int,
                gpu_keys, host_keys):
        """The run's cards and samples, or None when a series asked for is stored on another step.

        Every card has a sample map, empty when none arrived. Each stamp is rebuilt from the
        stored row's own first stamp and step.
        """
        def work(db):
            cards = {row[0]: (row[1], row[2], row[3]) for row in db.execute(
                "SELECT uuid, node, minor, model FROM archived_gpus WHERE cluster = ? "
                "AND jobid_raw = ? AND run_start = ?", (self.cluster, jobid_raw, run_start))}
            gpu = self._decode(db, "gpu_scrapes", "uuid", jobid_raw, run_start, begin, step,
                               gpu_keys)
            host = self._decode(db, "host_scrapes", "node", jobid_raw, run_start, begin, step,
                                host_keys)
            return cards, gpu, host
        cards, gpu, host = self._read(path, work)
        if gpu is None or host is None:
            return None
        for uuid in cards:
            gpu.setdefault(uuid, {})
        return cards, gpu, host

    def _decode(self, db, table: str, unit_column: str, jobid_raw: int, run_start: int,
                begin: int, step: int, by_key) -> dict[str, dict[int, dict]] | None:
        out: dict[str, dict[int, dict]] = {}
        version = self._units_select(db, table)
        for unit, metric, first, stored_step, expected, encoding, blob, units_version in db.execute(
                "SELECT %s, metric, first_stamp, step, expected, encoding, series, %s FROM %s "
                "WHERE cluster = ? AND jobid_raw = ? AND run_start = ?"
                % (unit_column, version, table), (self.cluster, jobid_raw, run_start)):
            headers = [header for key, header in by_key.items()
                       if key == metric or dcgm.PEAK_OF.get(key) == metric]
            if not headers:
                continue
            if stored_step != step:
                return None
            values = store.decode(encoding, blob, expected)
            if values is None:
                continue
            for index, value in enumerate(values):
                stamp = first + index * stored_step
                corrected = store.corrected(metric, value, units_version)
                if stamp < begin or corrected is None or store.is_gap(corrected):
                    continue
                at = out.setdefault(unit, {}).setdefault(stamp, {})
                for header in headers:
                    at[header] = corrected
        return out


def handler(op: str, args: tuple):
    global _READER
    if op == "setup":
        _READER = Reader(*args)
        return None
    if _READER is None:
        raise RuntimeError("asked %r before setup" % op)
    return getattr(_READER, op)(*args)


_READER: Reader | None = None


if __name__ == "__main__":
    from sgpu.scope.store_worker import handler as canonical

    sys.exit(_bounded.serve(canonical))
