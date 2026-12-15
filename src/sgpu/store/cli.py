import argparse
import calendar
import contextlib
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Sequence

from sgpu import _cliutil, _epoch, _lockprobe, _sqlitecopy
from sgpu.scope import config as jconfig
from sgpu.scope import slurm, store
from sgpu.scope.errors import ScopeError

from . import collect, settings

_PROG = "sgpu store"

STOPPED_EARLY = 75

STOPPED_BY_SIGTERM = 143


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROG, description="collect finished-job GPU series into a local archive")
    sub = parser.add_subparsers(dest="command")

    gather = sub.add_parser("collect", help="collect the windows that are due")
    gather.add_argument("--store", metavar="DIR", default=None,
                        help="write shards here (default: [store] collect_to, then the "
                             "per-user directory)")
    gather.add_argument("--partition", metavar="NAME", action="append", default=None,
                        help="replaces the configured list; repeatable")
    gather.add_argument("--since", metavar="DUR", default="4h",
                        help="how far back to consider windows (default: 4h). 'auto' asks the "
                             "archive: the oldest window still owing collection, capped at a "
                             "week (small while the collector keeps up, as wide as the gap "
                             "when it has not)")
    gather.add_argument("--budget", metavar="N", type=int, default=None,
                        help="stop after collecting from N windows of [store] window each, "
                             "oldest first, for a bounded backfill slot. Only a window that "
                             "still owes a run counts; the rest stay due, and the collect exits "
                             "%d as it does on --for" % STOPPED_EARLY)
    gather.add_argument("--month", metavar="YYYY-MM", default=None,
                        help="collect only this calendar month, instead of --since")
    gather.add_argument("--slice", metavar="N", type=int, default=None,
                        help="only the Nth slice of --month (1-based). Slices are disjoint "
                             "and no wider than one sacct query, so every slice of every "
                             "month can run at once, given --out so that no two share a file")
    gather.add_argument("--out", metavar="FILE", default=None,
                        help="write everything to this one file instead of the monthly "
                             "shards. One file per job is what makes the slices independent: "
                             "two writers on one SQLite file with locking off can corrupt it. "
                             "Merge them afterwards with `sgpu store merge`, which folds FILE "
                             "only while FILE.done marks it finished: a collect removes that "
                             "marker as it takes FILE's lock and writes it back only when it "
                             "exits 0. FILE locks only itself, so it is refused in the archive "
                             "directory or a [[store.location]], however it is spelled")
    gather.add_argument("--jobs", metavar="FILE", default=None,
                        help="re-collect every run of the jobs listed in FILE, one id per "
                             "line, instead of a time range, to repair runs already "
                             "archived. Needs --month, which keeps the runs that ended in "
                             "it, and --out, so the part goes through `sgpu store merge`")
    gather.add_argument("--for", dest="run_for", metavar="DUR", default=None,
                        help="stop after this much wall clock, mid-backfill. The deadline is "
                             "checked before each run, so a run in progress is never cut off; "
                             "the runs not reached stay due, the window is recorded as "
                             "partial, and the collect exits %d (1 when a run or an sacct "
                             "slice failed). Size it under a job's time limit, with room for "
                             "one run's fetch" % STOPPED_EARLY)
    gather.add_argument("--sacct-timeout", metavar="SECONDS", type=float, default=None,
                        help="how long one sacct call may take, in seconds (default: [defaults] timeout; "
                             "0 disables the cap). Raise it for a dense week rather than "
                             "widening the query, which slurmdbd will not answer at all")
    gather.add_argument("--retired-partition", metavar="NAME", action="append", default=None,
                        help="a partition removed from the cluster, which no collect can ask "
                             "about again: record this pass as covering it too, so a failed "
                             "window that named it stops owing it. Repeatable; refused for a "
                             "partition sinfo still lists")
    gather.add_argument("--dry-run", action="store_true",
                        help="list the runs that are due and the shard each would go to, then "
                             "stop. It still asks sinfo and sacct, but fetches nothing from "
                             "Prometheus, takes no lock, and creates and writes nothing")

    state = sub.add_parser("status", help="what the archive holds, shard by shard")
    state.add_argument("--store", metavar="DIR", default=None,
                       help="the archive to report on (default: [store] collect_to)")
    state.add_argument("--every-location", action="store_true",
                       help="inspect every configured read location, not just the one a "
                            "collect writes. Opens each shard in each, so a read-only copy on "
                            "a slow filesystem is paid for here")

    fold = sub.add_parser(
        "merge", help="fold a backfill's part files into the monthly shards")
    fold.add_argument("--parts", metavar="DIR", required=True,
                      help="directory of <index>-<month>-<slice>.sqlite3 files. A part is "
                           "folded only when <part>.done marks it finished and no collect "
                           "holds its lock; the rest are left for next time")
    fold.add_argument("--into", metavar="DIR", default=None,
                      help="write shards here (default: [store] collect_to)")
    fold.add_argument("--delete", action="store_true",
                      help="remove each part once it has been folded in. Off by default: it "
                           "is hours of querying and the shard is the only other copy")
    fold.add_argument("--dry-run", action="store_true",
                      help="say what would be folded where, and touch nothing. Each part's "
                           "lock is tried without waiting and let go at once, so a part a "
                           "collect is writing is reported as left for next time")

    fresh = sub.add_parser(
        "refresh-identity",
        help="fill a run's account and QoS from sacct, without touching its metrics")
    fresh.add_argument("--month", metavar="YYYY-MM", required=True,
                       help="the month whose shard to update")
    fresh.add_argument("--store", metavar="DIR", default=None,
                       help="the archive (default: [store] collect_to)")
    fresh.add_argument("--dry-run", action="store_true",
                       help="say what would change and write nothing")
    fresh.add_argument("--sacct-timeout", metavar="SECONDS", type=float, default=None,
                       help="how long one sacct call may take, in seconds (default: [defaults] timeout; "
                             "0 disables the cap). Raise it for a dense week rather than "
                             "widening the query, which slurmdbd will not answer at all")

    cut = sub.add_parser(
        "slices", help="how many independent slices a month has")
    cut.add_argument("month", metavar="YYYY-MM", help="the month to count slices for")

    check = sub.add_parser(
        "verify", help="fetch a job both ways and diff, sample by sample")
    check.add_argument("jobids", metavar="JOBID", nargs="+",
                       help="one or more job ids, as the report spells them")
    check.add_argument("--store", metavar="DIR", default=None,
                       help="read this archive instead of [store] path")

    keep = sub.add_parser(
        "backup", help="copy each shard into every read-only [[store.location]] of "
                       "scope.toml, or into <archive>/%s when there is none, verifying "
                       "each copy before it replaces the previous one" % BACKUP_DIR)
    keep.add_argument("--store", metavar="DIR", default=None,
                      help="the archive to back up (default: [store] collect_to)")
    keep.add_argument("--into", metavar="DIR", default=None,
                      help="copy into DIR alone. Default: every location of [[store.location]] "
                           "in scope.toml with access = \"read\", which readers use as copies "
                           "of the archive; with none, <archive>/%s, which no reader lists as "
                           "shards" % BACKUP_DIR)
    keep.add_argument("--all", action="store_true",
                      help="re-copy every shard, even one whose copy is already current")
    keep.add_argument("--timeout", metavar="SECONDS", type=float,
                      default=_cliutil.SNAPSHOT_TIMEOUT,
                      help="how long the snapshot of one live shard may take, waiting for its "
                           "lock included, before it is abandoned and the previous copy kept "
                           "(default: %d)" % _cliutil.SNAPSHOT_TIMEOUT)
    keep.add_argument("--dry-run", action="store_true",
                      help="say what would be copied and why, and copy nothing")
    keep.add_argument("--touch-only", action="store_true",
                      help="copy nothing; only move the date of each existing copy and of its "
                           "%s record forward, so a filesystem that purges by age does not "
                           "delete them. Whether a copy is current is read from that record, "
                           "never from a date, so a touch cannot make an outdated copy look "
                           "current" % COPY_RECORD)

    where = sub.add_parser(
        "config", help="the paths this configuration resolves to")
    where.add_argument("words", metavar="WORD", nargs="*",
                       help="`path {%s}` prints that one path and nothing else, so "
                            "$(sgpu store config path parts) works in a shell. With no "
                            "argument, prints all of them" % "|".join(PATHS))
    where.add_argument("--store", metavar="DIR", default=None,
                       help="resolve against this archive instead of [store] collect_to")
    return parser


def _target(args, chosen: settings.Settings, cfg=None) -> str:
    return _writable_location(args.store or chosen.collect_to or settings.default_store_path(),
                              cfg, "--store")


def _locations(cfg) -> tuple:
    return getattr(getattr(cfg, "store", None), "location", ()) or ()


_PROBED: dict[str, _sqlitecopy.Identity | None] = {}


def _probe(path: str, cfg) -> _sqlitecopy.Identity | None:
    """A configured location's identity, or None when its filesystem does not answer in time.

    It waits at most [store] timeout of scope.toml, as a reader does, so a copy on a hung
    filesystem cannot stall a command that writes somewhere else, and asks once per command.
    """
    if path in _PROBED:
        return _PROBED[path]
    from sgpu.scope.sources import DEFAULT_TIMEOUT
    timeout = cfg.store.timeout or DEFAULT_TIMEOUT
    found: list[_sqlitecopy.Identity] = []
    probe = threading.Thread(target=lambda: found.append(_sqlitecopy.identity(path)),
                             name="sgpu-location-probe", daemon=True)
    probe.start()
    probe.join(timeout)
    if not found:
        print("%s: [[store.location]] %s did not answer within %gs. It is treated as hung, as "
              "readers treat it, and was not compared with the path this command writes."
              % (_PROG, _cliutil.redact_path(path), timeout), file=sys.stderr)
    _PROBED[path] = found[0] if found else None
    return _PROBED[path]


def _writable_location(directory: str, cfg, flag: str) -> str:
    """directory, refused when it is a location configured read-only, under any name."""
    here = None
    for one in _locations(cfg):
        if one.writable:
            continue
        here = here or _sqlitecopy.identity(directory)
        found = _probe(one.path, cfg)
        if found is None or not _sqlitecopy.same_place(found, here):
            continue
        raise ScopeError(
            "%s is configured access = %r%s, so it is a copy to read and not a store to write. "
            "Writing there is how a replica on a filesystem that cannot take transactional "
            "writes becomes a corrupt one. Point %s, or [store] collect_to in store.toml, "
            "at the read-write location."
            % (_cliutil.redact_path(directory), one.access,
               "" if one.path == directory else " as %s" % _cliutil.redact_path(one.path), flag))
    return directory


def _archive_step(chosen: settings.Settings, client) -> int:
    """[store] step, else the sampling period the endpoint resolved, a jobstats one included."""
    return int(chosen.step or client.sampling_period)


BACKUP_DIR = "backup"

COPY_RECORD = ".source"

PATHS: tuple[str, ...] = ("archive", "parts", "backfill", "replicas")


def _replicas(cfg) -> list[str]:
    """The read-only locations in configured order, which a backup replicates into."""
    return [one.path for one in _locations(cfg) if not one.writable and one.readable]


def _same_file(one: str, other: str) -> bool:
    try:
        return os.path.samefile(one, other)
    except OSError:
        return False


def _archives(directory: str, cfg, chosen: settings.Settings) -> list[_sqlitecopy.Identity]:
    """Every directory where shards live: the selected archive, collect_to and each location."""
    named = [directory] + ([chosen.collect_to] if chosen.collect_to else [])
    found = [_sqlitecopy.identity(one) for one in named]
    return found + [one for one in (_probe(each.path, cfg) for each in _locations(cfg)) if one]


def _names(path: str) -> int:
    try:
        return os.stat(path).st_nlink
    except OSError:
        return 1


def _out_file(out: str, directory: str, cfg, chosen: settings.Settings) -> str:
    """The file `collect --out` really writes, refused where shards live.

    --out locks only its own file, so a part in the archive directory or in a configured
    location could be written while a collect, merge or refresh-identity of that directory
    holds its lock, and a shard reached through a link or a second name would have two
    writers. A part belongs outside them until `sgpu store merge` folds it in under the lock.
    Directories are compared by real path and by (st_dev, st_ino), against every archive that
    store.toml and scope.toml name, so neither a link nor a mount on either side hides one.
    """
    real = os.path.realpath(out)
    if os.path.isdir(real):
        raise ScopeError("--out %s is a directory. --out names the part file itself, a new "
                         "file in that directory or another." % out)
    folder = os.path.dirname(real)
    _writable_location(folder, cfg, "--out")
    where = [_sqlitecopy.identity(folder),
             _sqlitecopy.identity(os.path.dirname(os.path.abspath(out)))]
    taken = _archives(directory, cfg, chosen)
    if (any(_sqlitecopy.same_place(one, here) for one in taken for here in where)
            or any(_same_file(real, shard.path) for shard in store.shards_in(directory))):
        raise ScopeError(
            "--out %s is in %s, where shards live. A collect with --out locks only its own "
            "file, so writing there could race a collect, merge or refresh-identity holding "
            "the archive's lock. Write the part outside the archive and every "
            "[[store.location]], for example under `%s config path parts`, and fold it in "
            "with `%s merge`." % (out, folder, _PROG, _PROG))
    names = _names(real)
    if names > 1:
        raise ScopeError(
            "--out %s is one file with %d names (hard links). A collect with --out locks only "
            "the name it writes, so the same file written under another name, as a shard or "
            "as a part, would have two writers. Write a new part file." % (out, names))
    return real


def _paths(args, cfg, chosen: settings.Settings) -> dict:
    return {"archive": _target(args, chosen, cfg),
            "parts": settings.parts_path(chosen),
            "backfill": settings.backfill_path(chosen),
            "replicas": "\n".join(_replicas(cfg))}


def _config(args, cfg, chosen: settings.Settings) -> int:
    """Resolved paths for bin/store/env.sh, which must not parse a human-readable table.

    The report masks the user and password of any URL in a path. ``path NAME`` refuses such a
    path instead, since a masked path would name another file.
    """
    known = _paths(args, cfg, chosen)
    shown = _cliutil.redact_value
    if args.words:
        if len(args.words) != 2 or args.words[0] != "path" or args.words[1] not in known:
            print("usage: %s config [path {%s}]" % (_PROG, "|".join(PATHS)), file=sys.stderr)
            return 2
        found = known[args.words[1]]
        if shown(found) != found:
            raise ScopeError("the %s path %s holds the user and password of a URL, so it is not "
                             "printed. A path must not carry a credential."
                             % (args.words[1], shown(found)))
        print(found)
        return 0
    print("config : %s" % shown(settings.config_path() or "<none found>"))
    for name in PATHS:
        lines = (known[name] or "<none>").split("\n")
        print("%-8s %s" % (name, shown(lines[0])))
        for more in lines[1:]:
            print("%-8s %s" % ("", shown(more)))
    return 0


QUIESCENT_AFTER = 12 * 3600


AUTO_SINCE = "auto"


def _reading(path: str, cfg) -> contextlib.closing[sqlite3.Connection]:
    return contextlib.closing(store.connect(path, nolock=cfg.store.nolock, read_only=True))


def _span_hours(seconds: int) -> str:
    if seconds < 3600:
        return "%dm" % max(1, seconds // 60)
    return "%.1fh" % (seconds / 3600.0)


AUTO_SINCE_CAP = 7 * 86400


def _last_collect(directory: str, cfg, chosen: settings.Settings) -> int | None:
    stamps = []
    for shard in store.shards_in(directory):
        try:
            with _reading(shard.path, cfg) as db:
                found = db.execute(
                    "SELECT MAX(collected_at) FROM scrape_windows WHERE cluster = ?",
                    (chosen.cluster or "",)).fetchone()[0]
        except (sqlite3.Error, OSError, store.StoreError):
            return None
        if found:
            stamps.append(found)
    if not stamps:
        return None
    found = _epoch.read_time(max(stamps), "%Y-%m-%dT%H:%M:%SZ")
    return None if found is None else calendar.timegm(found)


def _owing_since(directory: str, cfg, chosen: settings.Settings, oldest: int) -> int | None:
    """The start of the oldest window from `oldest` on that no later complete pass covered.

    Covering takes a pass whose interval contains the failed one's and whose partitions and
    metrics include its own; see store.covers.
    """
    found = []
    for shard in store.shards_in(directory):
        try:
            with _reading(shard.path, cfg) as db:
                start = store.owing_since(db, chosen.cluster or "", oldest)
        except (sqlite3.Error, OSError, store.StoreError):
            continue
        if start is not None:
            found.append(int(start))
    return min(found) if found else None


LOCK_NAME = ".collect.lock"

OUT_LOCK_SUFFIX = ".lock"

DONE_SUFFIX = ".done"


_HELD: list = []

_PARTS_HELD: list[str] = []


def _lock_service(directory: str, existing: str | None = None) -> None:
    """Refuse with ScopeError when the file locks of directory do not answer."""
    try:
        _lockprobe.check(directory, existing=existing)
    except (_lockprobe.Stalled, _lockprobe.Refused, ValueError) as exc:
        raise ScopeError(_lockprobe.explain(directory, exc)) from exc


def _writer_lock(directory: str, out: str | None = None) -> None:
    """Hold the archive's single-writer lock, or the part file's, until the command ends.

    collect, merge and refresh-identity each take it before their first write and a dry run
    takes none, so no two commands write one archive at once even with SQLite locking off.
    Taking a part's lock withdraws the part's finished marker; _mark_finished puts it back.
    """
    import fcntl
    if out:
        target = os.path.abspath(out)
        lock = target + OUT_LOCK_SUFFIX
    else:
        target = directory
        lock = os.path.join(target, LOCK_NAME)
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    _lock_service(os.path.dirname(lock))
    handle = open(lock, "a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise ScopeError(
            "another collect, merge or refresh-identity is already writing %s. Only one "
            "command may write it at a time: with SQLite locking off, two writers can corrupt "
            "a shard. Wait for it to finish, or point this one somewhere else." % target)
    _HELD.append(handle)
    if out:
        try:
            os.remove(target + DONE_SUFFIX)
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise ScopeError("cannot withdraw the finished marker of %s, so a merge could fold "
                             "it while this collect writes it: %s" % (target, exc))
        _PARTS_HELD.append(target)


def _mark_finished(status: int) -> int:
    """Mark each part this collect wrote finished when it exits 0, while it holds the part's lock.

    merge folds only a marked part and takes the same lock first, so it never folds or deletes a
    part that a pass is writing, or one whose latest pass failed or stopped at its deadline.
    """
    if status != 0:
        return status
    for part in _PARTS_HELD:
        try:
            with open(part + DONE_SUFFIX, "w") as handle:
                handle.write(_utc(int(time.time())) + "\n")
        except OSError as exc:
            print("%s: cannot mark %s finished: %s" % (_PROG, part, exc), file=sys.stderr)
            return 1
    return status


@contextlib.contextmanager
def _part_lock(part: str):
    """Hold the lock that `collect --out` takes on part, without waiting.

    Raises BlockingIOError while a collect holds it.
    """
    import fcntl
    _lock_service(os.path.dirname(part))
    with open(part + OUT_LOCK_SUFFIX, "a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _try_part_lock(part: str) -> None:
    """Try the lock that `collect --out` takes on part without waiting, and let it go at once.

    Opens the lock file as _part_lock does but never creates it: a part with no lock file has
    no holder. Raises BlockingIOError while a collect holds it.
    """
    import fcntl
    try:
        handle = os.open(part + OUT_LOCK_SUFFIX, os.O_RDWR | os.O_APPEND)
    except FileNotFoundError:
        return
    try:
        _lock_service(os.path.dirname(part), existing=part + OUT_LOCK_SUFFIX)
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
    finally:
        os.close(handle)


def _release_locks() -> None:
    _PARTS_HELD.clear()
    while _HELD:
        try:
            _HELD.pop().close()
        except OSError:
            pass


def _collect(args, cfg, chosen: settings.Settings) -> int:
    directory = _target(args, chosen, cfg)
    out = _out_file(args.out, directory, cfg, chosen) if args.out else None
    path = os.path.dirname(out) if out else directory
    writable, why = settings.writable(
        path, parents=bool(out) or directory == settings.default_store_path())
    if not writable:
        print("%s: cannot write %s: %s" % (_PROG, path, why), file=sys.stderr)
        if not out and path != settings.default_store_path():
            print("%s: if that is the site's archive, it is read-only to you by design. "
                  "To build your own:\n  %s collect --store %s"
                  % (_PROG, _PROG, settings.default_store_path()), file=sys.stderr)
        return 1
    if args.jobs and not (args.month and out and not args.slice):
        print("%s: --jobs needs --month and --out, and no --slice: a part holds one month "
              "and is folded in by `%s merge`" % (_PROG, _PROG), file=sys.stderr)
        return 2
    if args.budget is not None and args.budget < 1:
        print("%s: --budget is a number of windows, at least 1 (got %d)" % (_PROG, args.budget),
              file=sys.stderr)
        return 2
    if args.slice is not None and args.slice < 1:
        print("%s: --slice is 1-based, at least 1 (got %d)" % (_PROG, args.slice),
              file=sys.stderr)
        return 2
    since = (jconfig.parse_duration(args.since)
             if not args.month and args.since != AUTO_SINCE else 0)
    run_for = jconfig.parse_duration(args.run_for) if args.run_for else None
    if run_for == 0:
        print("%s: --for must be a duration above 0 (got %s)" % (_PROG, args.run_for),
              file=sys.stderr)
        return 2
    clock_start = time.monotonic()
    if not args.dry_run:
        _writer_lock(path, out)
    window = jconfig.parse_duration(chosen.window)
    settle = jconfig.parse_duration(chosen.settle)
    now = int(time.time())
    if args.month and args.slice:
        found = collect.slice_of(args.month, args.slice)
        if found is None:
            print("%s: %s has fewer than %d slice(s); nothing to do"
                  % (_PROG, args.month, args.slice))
            return 0
        began, ended = found
    elif args.month:
        began, ended = collect.month_range(args.month)
        ended = min(ended, now)
        if began > now:
            print("%s: %s has not started yet" % (_PROG, args.month))
            return 0
    elif args.since == AUTO_SINCE:
        last = _last_collect(directory, cfg, chosen)
        floor = 2 * window + settle
        if last is None:
            began, why = now - floor, "nothing collected here yet; covering the newest window"
        else:
            away = now - last
            began = now - min(max(away + floor, floor), AUTO_SINCE_CAP)
            why = "last collect %s ago" % _span_hours(away)
        owing = _owing_since(directory, cfg, chosen, now - AUTO_SINCE_CAP)
        if owing is not None and owing < began:
            began = owing
            why += "; a partial window from %s ago still owes runs" % _span_hours(now - owing)
        print("%s: --since auto -> %s (%s)" % (_PROG, _span_hours(now - began), why))
        ended = now
    else:
        began, ended = now - since, now
    deadline = clock_start + run_for if run_for is not None else None
    min_elapsed = jconfig.parse_duration(chosen.min_elapsed)
    series_floor = (jconfig.parse_duration(chosen.series_min_elapsed)
                    if chosen.series_min_elapsed else 0)
    metrics = collect.metric_keys(cfg)
    sacct_timeout = _sacct_timeout(args, cfg)
    known = collect.known_partitions(sacct_timeout)
    partitions = collect.resolve_partitions(settings.partitions_to_collect(chosen), known)
    if chosen.partitions and not partitions:
        print("%s: none of %s matches a partition on this cluster"
              % (_PROG, ", ".join(chosen.partitions)), file=sys.stderr)
        return 1
    retired = list(dict.fromkeys(args.retired_partition or ()))
    listed = sorted(set(retired) & set(known))
    if listed:
        print("%s: --retired-partition %s: sinfo still lists it, so collect it instead"
              % (_PROG, ", ".join(listed)), file=sys.stderr)
        return 2
    horizon = min(ended, now - settle)
    if args.jobs:
        with open(args.jobs) as handle:
            wanted = [line.split("#")[0].strip() for line in handle]
        unreadable: list[str] = []
        runs = [r for r in collect.runs_of_jobs([w for w in wanted if w], sacct_timeout,
                                                unreadable=unreadable)
                if began <= r.end <= horizon]
        slice_failures = 1 if unreadable else 0
        if unreadable:
            print("%s: %s" % (_PROG, slurm.unreadable_note(unreadable)), file=sys.stderr)
    else:
        runs, slice_failures = collect.runs_ending_in(
            began, horizon, partitions, sacct_timeout, report_failures=True)
    kept = [r for r in runs if (r.duration or 0) >= min_elapsed] if min_elapsed else runs
    by_shard: dict[str, list] = {}
    if out:
        by_shard[out] = list(kept)
    else:
        for record in kept:
            by_shard.setdefault(os.path.join(directory, store.shard_name(
                record.end, chosen.shard)), []).append(record)

    if args.dry_run:
        print("%d run(s) ended in %s .. %s%s" % (
            len(runs), _utc(began), _utc(horizon),
            "" if not min_elapsed else "; %d at or over %s" % (len(kept),
                                                              chosen.min_elapsed)))
        for shard in sorted(by_shard):
            print("  %-28s %6d run(s)" % (os.path.basename(shard), len(by_shard[shard])))
        if slice_failures:
            print("  %d sacct slice(s) failed and were not enumerated" % slice_failures)
        return 0
    if not kept:
        if slice_failures:
            print("%s: %d sacct slice(s) failed, so nothing could be enumerated; this is "
                  "not an empty range. Run it again." % (_PROG, slice_failures),
                  file=sys.stderr)
            return 1
        print("%s: nothing due" % _PROG)
        return 0

    from sgpu.scope.prometheus import client_from_config
    client = client_from_config(cfg, cfg.defaults.timeout)
    step = _archive_step(chosen, client)
    specs = list(cfg.metrics.extended)
    host_specs = list(cfg.metrics.host_extended)
    counts = {"runs_found": len(kept), "runs_stored": 0, "runs_skipped": 0,
              "runs_empty": 0, "runs_failed": 0, "runs_thin": 0, "runs_kept": 0}
    apart = {store.REPLACED: 0, store.EXPIRED: 0}
    detail = ""
    stopped = False
    worked: set[int] = set()
    for shard in sorted(by_shard):
        if stopped:
            break
        here = by_shard[shard]
        with contextlib.closing(store.connect(shard, nolock=cfg.store.nolock)) as db, db:
            store.pin_grid(db, window, step, chosen.cluster or "")
            db.commit()
            runs_here = [(int(r.jobid_raw), r.start) for r in here]
            already = store.covered_runs(db, chosen.cluster or "", runs_here,
                                         [spec.key for spec in specs],
                                         [spec.key for spec in host_specs])
            recorded = (store.collected_runs(db, chosen.cluster or "", runs_here,
                                             require_series=False)
                        if series_floor else already)
            for record in here:
                if deadline is not None and time.monotonic() >= deadline:
                    print("%s: stopping on --for" % _PROG)
                    stopped = True
                    break
                thin = (series_floor > 0
                        and (record.duration or 0) < series_floor)
                if (int(record.jobid_raw), record.start) in (recorded if thin else already):
                    counts["runs_skipped"] += 1
                    continue
                slot = _aligned(record.end, window)
                if args.budget is not None and slot not in worked:
                    if len(worked) >= args.budget:
                        print("%s: stopping on --budget after %d window(s)"
                              % (_PROG, len(worked)))
                        stopped = True
                        break
                    worked.add(slot)
                try:
                    outcome = _store_run(db, chosen.cluster or "", record, thin, client, specs,
                                         host_specs, cfg.defaults.timeout, step, metrics)
                except Exception as exc:
                    why = _run_failure(record, exc)
                    if why is None:
                        raise
                    counts["runs_failed"] += 1
                    detail = detail or why
                    print("%s: %s" % (_PROG, why), file=sys.stderr, flush=True)
                    continue
                if outcome in apart:
                    apart[outcome] += 1
                counts[_COUNTER.get(outcome, outcome)] += 1
                if outcome == "runs_stored" and counts["runs_stored"] % 100 == 0:
                    print("  %s  %d/%d stored, %d skipped"
                          % (os.path.basename(shard), counts["runs_stored"],
                             len(kept), counts["runs_skipped"]), flush=True)
            if not args.jobs:
                store.mark_window(
                    db, cluster=chosen.cluster or "", window_start=_aligned(began, window),
                    window_seconds=window, step=step, metrics=metrics,
                    partitions=partitions + retired,
                    status=("partial" if (counts["runs_failed"] or slice_failures or stopped)
                            else "complete"),
                    counters=counts, presence="bare", jobs=counts["runs_stored"],
                    detail=detail, covered=(began, horizon))
        settings.apply_mode(shard, chosen.mode)
        print("  %-28s %5d found  %5d stored  %4d skipped  %4d no-data  %4d failed"
              "%s%s"
              % (os.path.basename(shard), len(here), counts["runs_stored"],
                 counts["runs_skipped"], counts["runs_empty"], counts["runs_failed"],
                 "  %5d thin" % counts["runs_thin"] if counts["runs_thin"] else "",
                 "  %4d kept" % counts["runs_kept"] if counts["runs_kept"] else ""))
    settled = (counts["runs_stored"] + counts["runs_skipped"] + counts["runs_empty"]
               + counts["runs_failed"] + counts["runs_thin"] + counts["runs_kept"])
    left = len(kept) - settled
    print("%s: %d run(s) stored, %d skipped, %d without samples, %d failed%s%s%s%s"
          % (_PROG, counts["runs_stored"], counts["runs_skipped"], counts["runs_empty"],
             counts["runs_failed"], _apart_note(apart, counts["runs_kept"]),
             "; %d recorded without series (under %s)"
             % (counts["runs_thin"], chosen.series_min_elapsed)
             if counts["runs_thin"] else "",
             "; %d sacct slice(s) failed" % slice_failures if slice_failures else "",
             "; %d NOT REACHED" % left if left > 0 else ""))
    if counts["runs_failed"] or slice_failures:
        return 1
    if stopped and left > 0:
        print("%s: this slice is unfinished; run it again to continue where it stopped"
              % _PROG)
        return STOPPED_EARLY
    return 0


_COUNTER = {store.EMPTY: "runs_empty", store.REPLACED: "runs_empty",
            store.EXPIRED: "runs_empty", store.KEPT: "runs_kept"}


def _apart_note(apart: dict[str, int], kept: int) -> str:
    """What the runs Prometheus answered without samples did to the samples stored for them."""
    said = []
    if apart[store.REPLACED]:
        said.append("%d run(s) without samples replaced the samples stored earlier, since "
                    "Prometheus still holds those runs" % apart[store.REPLACED])
    if apart[store.EXPIRED]:
        said.append("%d run(s) without samples are no longer held by Prometheus"
                    % apart[store.EXPIRED])
    if kept:
        said.append("%d run(s) kept the samples stored earlier, since Prometheus no longer "
                    "holds those runs" % kept)
    return "".join("; " + one for one in said)


def _store_run(db: sqlite3.Connection, cluster: str, record, thin: bool, client, specs: list,
               host_specs: list, timeout, step: int, metrics: list[str]) -> str:
    """Collect and store one run, and name the counter it adds to, or for a run without samples
    what storing it did (see :func:`store.write_empty`). Raise when it cannot be.

    A write that fails rolls back its whole transaction, so the caller commits the shard's
    grid before the first run.
    """
    if thin:
        store.write_run(db, cluster=cluster, job=collect.job_of(record), step=step,
                        series=False)
        return "runs_thin"
    found = collect.fetch_run(client, record, specs, host_specs, timeout, step)
    if found is None:
        held = collect.window_held(client, record, timeout)
        done = store.write_empty(db, cluster=cluster, job=collect.job_of(record),
                                 metrics=metrics, held=held)
        _say_emptied(record.jobid, done)
        return done.outcome
    store.write_run(db, cluster=cluster, job=found.job, step=found.step, cards=found.cards,
                    nodes=found.nodes, fragments=found.fragments, figures=found.figures,
                    metrics=metrics)
    return "runs_stored"


def _say_emptied(jobid: str, done: store.Emptied) -> None:
    """Name a run whose stored samples an empty answer deleted or kept."""
    when = "at %s" % done.earlier if done.earlier else "earlier"
    if done.outcome == store.REPLACED:
        print("%s: job %s: Prometheus still holds the run and answered no GPU samples; deleted "
              "the samples stored %s" % (_PROG, jobid, when), flush=True)
    elif done.outcome == store.KEPT:
        print("%s: job %s: Prometheus answered no GPU samples and no longer holds the run; "
              "kept the samples stored %s" % (_PROG, jobid, when), flush=True)


def _run_failure(record, exc: Exception) -> str | None:
    """Why ``record`` was not collected, which leaves it due, or None when ``exc`` stops the
    collect.

    A ScopeError already names the run. Any other exception is a fault of this run alone,
    except sqlite3.OperationalError: a locked, full or read-only shard fails every later run
    too, so it stops the collect as before.
    """
    if isinstance(exc, sqlite3.OperationalError):
        return None
    if isinstance(exc, ScopeError):
        return str(exc)
    return ("job %s not collected: %s: %s. It stays due, so the next collect asks again"
            % (record.jobid, type(exc).__name__, exc))


def _utc(epoch: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def _aligned(epoch: int, window: int) -> int:
    return (epoch // window) * window


def _status(args, cfg, chosen: settings.Settings) -> int:
    if args.store:
        roots = [args.store]
    elif getattr(args, "every_location", False):
        roots = list(cfg.store.path) or [settings.default_store_path()]
    else:
        roots = [_target(args, chosen)]
    for root in roots:
        shards = store.shards_in(root)
        if not shards:
            print("%s  (no shards)" % root)
            continue
        print("%s: %d shard(s), newest first" % (root, len(shards)), flush=True)
        for shard in shards:
            _shard_status(shard.path, cfg)
    return 0


def _shard_status(path, cfg) -> None:
    with _reading(path, cfg) as db:
        grid = store.grid_of(db)
        windows, complete = db.execute(
            "SELECT COUNT(*), SUM(status = 'complete') FROM scrape_windows").fetchone()
        jobs = db.execute("SELECT COUNT(*) FROM archived_jobs").fetchone()[0]
        rows = db.execute("SELECT COUNT(*) FROM gpu_scrapes").fetchone()[0]
        span = db.execute("SELECT MIN(window_start), MAX(window_start) "
                          "FROM scrape_windows").fetchone()
    size = os.path.getsize(path)
    print("  %s" % os.path.basename(path))
    print("    mode      %04o%s" % (os.stat(path).st_mode & 0o777,
                                      "" if os.stat(path).st_mode & 0o044
                                      else "   <- not world-readable"))
    print("    grid      %s" % ("window=%ds step=%ds cluster=%s" % grid if grid
                                else "unpinned"))
    print("    windows   %d (%d complete)" % (windows or 0, complete or 0))
    print("    runs      %d" % jobs)
    print("    rows      %d" % rows)
    print("    size      %.1f MB" % (size / 1e6))
    if span and span[0]:
        print("    covers    %s .. %s" % (
            _epoch.formatted("%Y-%m-%d %H:%M", span[0], utc=True) or "?",
            _epoch.formatted("%Y-%m-%d %H:%M", span[1], utc=True) or "?"))


_PART_RE = re.compile(r"^\d+-(\d{4}-\d{2})-\d+\.sqlite3$", re.ASCII)


def _merge(args, cfg, chosen: settings.Settings) -> int:
    into = _writable_location(args.into or chosen.collect_to or settings.default_store_path(),
                              cfg, "--into")
    writable, why = settings.writable(into)
    if not writable:
        print("%s: cannot write %s: %s" % (_PROG, into, why), file=sys.stderr)
        return 1
    if not args.dry_run:
        _writer_lock(into)
    found = sorted(name for name in os.listdir(args.parts) if _PART_RE.match(name))
    if not found:
        print("%s: no part files in %s" % (_PROG, args.parts))
        return 0

    by_month: dict[str, list] = {}
    for name in found:
        by_month.setdefault(_PART_RE.match(name).group(1), []).append(
            os.path.join(args.parts, name))

    outcomes: dict[str, int] = {"folded": 0, "waiting": 0, "refused": 0, "planned": 0}
    for month in sorted(by_month):
        shard = os.path.join(into, store.shard_name(
            collect.month_range(month)[0], chosen.shard))
        for path in by_month[month]:
            outcomes[_fold(args, cfg, chosen, path, month, shard)] += 1
    print("%s: %d part(s) folded, %d in progress, %d refused"
          % (_PROG, outcomes["folded"], outcomes["waiting"], outcomes["refused"]))
    return 1 if outcomes["refused"] else 0


def _fold(args, cfg, chosen: settings.Settings, path: str, month: str, shard: str) -> str:
    """Fold one part into its month's shard under the part's lock, and say how it went.

    The finished marker is read only once the lock is held, so a part that a collect is writing,
    or whose latest pass did not finish, is neither folded nor deleted. A dry run only tries the
    lock and lets it go at once, so it reports such a part as a merge would and creates nothing.
    """
    name = os.path.basename(path)
    real = os.path.realpath(path)
    with contextlib.ExitStack() as hold:
        try:
            if args.dry_run:
                _try_part_lock(real)
            else:
                hold.enter_context(_part_lock(real))
        except BlockingIOError:
            print("  %-28s a collect is writing it, left for next time" % name, flush=True)
            return "waiting"
        except OSError as exc:
            print("%s: %s: cannot take its lock (%s); refusing it" % (_PROG, name, exc),
                  file=sys.stderr)
            return "refused"
        if not os.path.exists(real + DONE_SUFFIX):
            print("  %-28s still collecting, left for next time" % name, flush=True)
            return "waiting"
        try:
            held = store.months_in(path, nolock=cfg.store.nolock)
        except ScopeError as exc:
            print("%s: %s: %s" % (_PROG, name, exc), file=sys.stderr)
            return "refused"
        except sqlite3.DatabaseError as exc:
            print("%s: %s is not a readable part (%s); refusing it" % (_PROG, name, exc),
                  file=sys.stderr)
            return "refused"
        stray = held - {month}
        if stray:
            print("%s: %s holds %s but its name says %s; refusing to file it wrong"
                  % (_PROG, name, ", ".join(sorted(stray)), month), file=sys.stderr)
            return "refused"
        if args.dry_run:
            print("  %-28s -> %s" % (name, os.path.basename(shard)), flush=True)
            return "planned"
        try:
            with contextlib.closing(store.connect(shard, nolock=cfg.store.nolock)) as db, db:
                moved = store.merge_into(db, path, nolock=cfg.store.nolock)
            settings.apply_mode(shard, chosen.mode)
        except (ScopeError, sqlite3.Error) as exc:
            print("%s: %s: %s; %s holds what it held before this part"
                  % (_PROG, name, exc, os.path.basename(shard)), file=sys.stderr)
            return "refused"
        print("  %-28s -> %-24s %6d run(s), %7d fragment(s)%s"
              % (name, os.path.basename(shard), moved.get("archived_jobs", 0),
                 moved.get("gpu_scrapes", 0) + moved.get("host_scrapes", 0),
                 _emptied_note(moved)),
              flush=True)
        if args.delete:
            os.remove(path)
            if os.path.exists(real + DONE_SUFFIX):
                os.remove(real + DONE_SUFFIX)
        return "folded"


def _emptied_note(moved: dict[str, int]) -> str:
    """What a merge did to the stored samples of runs the part holds no samples of."""
    said = []
    if moved.get("runs_emptied"):
        said.append("%d run(s) had their stored samples deleted, since Prometheus still held "
                    "those runs and answered no samples" % moved["runs_emptied"])
    if moved.get("runs_kept"):
        said.append("%d run(s) kept their stored samples, since Prometheus no longer held those "
                    "runs or the part does not record whether it did" % moved["runs_kept"])
    return "".join("; " + one for one in said)


def _sacct_timeout(args, cfg) -> "float | None":
    given = getattr(args, "sacct_timeout", None)
    if given is None:
        return cfg.defaults.timeout
    return given or None


def _as_text(value) -> str:
    return str(value or "")


def _as_epoch(value):
    return None if value is None else int(value)


def _as_int(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


_REFRESHABLE: tuple[tuple[str, str, Callable], ...] = (
    ("account", "account", _as_text),
    ("qos", "qos", _as_text),
    ("partition", "partition", _as_text),
    ("gpu_model", "gpu_model", _as_text),
    ("state", "state", _as_text),
    ("submitted_at", "submitted", _as_epoch),
    ("eligible_at", "eligible", _as_epoch),
    ("timelimit_s", "timelimit_s", _as_epoch),
    ("timelimit", "timelimit", _as_text),
    ("cpus_alloc", "cpus", _as_int),
    ("mem_alloc_bytes", "mem_bytes", _as_int),
)

_REFRESH_COLUMNS: tuple[str, ...] = tuple(column for column, _attr, _coerce in _REFRESHABLE)

_ADDED_DEFAULTS = {column: decl.partition("DEFAULT ")[2] or "NULL"
                   for table, column, decl in store.LATER_COLUMNS if table == "archived_jobs"}


def _refresh_select(db: sqlite3.Connection) -> str:
    """The refresh columns to select; one an older shard lacks reads as the default it would get."""
    have = {row[1] for row in db.execute("PRAGMA table_info(archived_jobs)")}
    return ", ".join(column if column in have
                     else "%s AS %s" % (_ADDED_DEFAULTS.get(column, "NULL"), column)
                     for column in _REFRESH_COLUMNS)


def _refresh_identity(args, cfg, chosen: settings.Settings) -> int:
    directory = _target(args, chosen, cfg)
    shard = os.path.join(directory, store.shard_name(
        collect.month_range(args.month)[0], chosen.shard))
    if not os.path.exists(shard):
        print("%s: %s holds nothing for %s" % (_PROG, directory, args.month),
              file=sys.stderr)
        return 1
    if not args.dry_run:
        _writer_lock(directory)
    timeout = _sacct_timeout(args, cfg)
    partitions = collect.resolve_partitions(
        settings.partitions_to_collect(chosen), collect.known_partitions(timeout))
    began, ended = collect.month_range(args.month)
    ended = min(ended, int(time.time()))
    runs, failures = collect.runs_ending_in(
        began, ended, partitions, timeout, report_failures=True)
    if failures:
        print("%s: %d sacct slice(s) failed, so this month was not fully enumerated; "
              "refusing to refresh from a partial answer" % (_PROG, failures),
              file=sys.stderr)
        return 1
    known = {(int(r.jobid_raw), r.start): r for r in runs}
    print("%s: sacct knows %d run(s) ending in %s" % (_PROG, len(known), args.month))

    with contextlib.closing(store.connect(shard, nolock=cfg.store.nolock,
                                          read_only=args.dry_run)) as db, db:
        held = db.execute(
            "SELECT jobid_raw, run_start, %s FROM archived_jobs WHERE cluster = ?"
            % _refresh_select(db), (chosen.cluster or "",)).fetchall()
        rows, unchanged, unknown = [], 0, 0
        for row in held:
            record = known.get((row[0], row[1]))
            if record is None:
                unknown += 1
                continue
            fresh = tuple(coerce(getattr(record, attribute, None))
                          for _column, attribute, coerce in _REFRESHABLE)
            if fresh == tuple(row[2:]):
                unchanged += 1
                continue
            rows.append(fresh + (chosen.cluster or "", row[0], row[1]))
        if args.dry_run:
            print("  would update %d of %d archived run(s); %d already current, "
                  "%d not in sacct" % (len(rows), len(held), unchanged, unknown))
            return 0
        if rows:
            db.executemany(
                "UPDATE archived_jobs SET %s WHERE cluster = ? AND jobid_raw = ? "
                "AND run_start = ?"
                % ", ".join("%s = ?" % c for c in _REFRESH_COLUMNS), rows)
            db.commit()
    settings.apply_mode(shard, chosen.mode)
    print("  updated %d of %d archived run(s); %d already current, %d not in sacct%s"
          % (len(rows), len(held), unchanged, unknown,
             " (purged, or below min_elapsed)" if unknown else ""))
    return 0


def _quiescent(path: str, now: int) -> bool:
    try:
        return (now - os.path.getmtime(path)) > QUIESCENT_AFTER
    except OSError:
        return False


def _backup(args, cfg, chosen: settings.Settings) -> int:
    if not (args.timeout > 0 and math.isfinite(args.timeout)):
        print("%s: --timeout is a finite number of seconds above 0 (got %s)"
              % (_PROG, args.timeout), file=sys.stderr)
        return 2
    directory = _target(args, chosen, cfg)
    replicas = _replicas(cfg)
    targets = ([args.into] if args.into else replicas or
               [os.path.join(directory, BACKUP_DIR)])
    _not_the_archive(targets, directory)
    if args.touch_only:
        return _touch_all(targets, args.dry_run)
    shards = store.shards_in(directory)
    if not shards:
        print("%s: %s holds no shards" % (_PROG, directory), file=sys.stderr)
        return 1
    now = int(time.time())
    copied = skipped = failed = 0
    with _sqlitecopy.stopping_on_sigterm():
        for into in targets:
            if not args.dry_run:
                os.makedirs(into, exist_ok=True)
            if len(targets) > 1:
                print("  -> %s" % into, flush=True)
            one_copied, one_skipped, one_failed = _backup_into(
                args, cfg, chosen, shards, into, now)
            copied += one_copied
            skipped += one_skipped
            failed += one_failed
    print("%s: %d copied, %d already current, %d failed"
          % (_PROG, copied, skipped, failed))
    return 1 if failed else 0


def _not_the_archive(targets: Sequence[str], directory: str) -> None:
    archive = _sqlitecopy.identity(directory)
    for into in targets:
        if _sqlitecopy.same_place(_sqlitecopy.identity(into), archive):
            raise ScopeError(
                "the backup target %s is the archive %s itself, under this or another name. A "
                "backup there would replace each shard with a snapshot of itself and lose what "
                "the collector commits after that snapshot. Back up into another directory: "
                "--into DIR, or a [[store.location]] with access = \"read\" in scope.toml that "
                "names one." % (into, directory))


def _touch(dst: str) -> str:
    try:
        os.utime(dst, None)
        with contextlib.suppress(FileNotFoundError):
            os.utime(dst + COPY_RECORD, None)
        return "touched"
    except OSError as exc:
        return "could not touch (%s)" % exc


def _source_version(path: str) -> dict:
    """What identifies a shard's content now: real path, size, mtime and SQLite change counter."""
    held = os.stat(path)
    with open(path, "rb") as handle:
        handle.seek(24)
        counter = int.from_bytes(handle.read(4), "big")
    return {"source": os.path.realpath(path), "size": held.st_size,
            "mtime_ns": held.st_mtime_ns, "change_counter": counter}


def _current(dst: str, version: dict) -> bool:
    """Whether dst is the verified copy of `version`, per the record written when it verified."""
    try:
        with open(dst + COPY_RECORD) as handle:
            recorded = json.load(handle)
        held = os.stat(dst)
    except (OSError, ValueError):
        return False
    return recorded == dict(version, copy_inode=held.st_ino, copy_size=held.st_size)


def _record_copy(dst: str, version: dict, done: _sqlitecopy.Verified, mode: str) -> None:
    record = dict(version, copy_inode=done.inode, copy_size=done.size)
    _sqlitecopy.publish_text(dst + COPY_RECORD, json.dumps(record, sort_keys=True) + "\n",
                             prepare=lambda staging: settings.apply_mode(staging, mode))


def _touch_all(targets: Sequence[str], dry_run: bool) -> int:
    touched = failed = 0
    for into in targets:
        if len(targets) > 1:
            print("  -> %s" % into, flush=True)
        try:
            names = sorted(n for n in os.listdir(into) if n.endswith(".sqlite3"))
        except OSError as exc:
            print("  %s cannot be listed: %s" % (into, exc), file=sys.stderr)
            failed += 1
            continue
        if not names:
            print("  (nothing copied here yet)", flush=True)
            continue
        for name in names:
            if dry_run:
                print("  %-24s would touch" % name)
                continue
            note = _touch(os.path.join(into, name))
            print("  %-24s %s" % (name, note), flush=True)
            if note == "touched":
                touched += 1
            else:
                failed += 1
    print("%s: %d copy date(s) moved forward, %d failed" % (_PROG, touched, failed))
    return 1 if failed else 0


def _backup_into(args, cfg, chosen, shards, into: str, now: int) -> tuple[int, int, int]:
    copied = skipped = failed = 0
    for shard in sorted(shards, key=lambda s: s.name):
        dst = os.path.join(into, shard.name)
        quiet = _quiescent(shard.path, now)
        try:
            version = _source_version(shard.path)
        except OSError as exc:
            print("  %-24s cannot be read: %s" % (shard.name, exc), file=sys.stderr)
            failed += 1
            continue
        fresh = not args.all and _current(dst, version)
        route = "quiescent, byte copy" if quiet else "live, backup API"
        if fresh:
            if not args.dry_run:
                settings.apply_mode(dst, chosen.mode)
            note = "up to date, skipped" if args.dry_run else "up to date, %s" % _touch(dst)
            print("  %-24s %s" % (shard.name, note), flush=True)
            skipped += 1
            continue
        if args.dry_run:
            print("  %-24s would copy (%s)" % (shard.name, route))
            continue
        try:
            done = _sqlitecopy.replace_verified(
                shard.path, dst, cfg.store.nolock, quiet,
                prepare=lambda staging: settings.apply_mode(staging, chosen.mode),
                timeout=args.timeout)
        except _sqlitecopy.CopyRejected as exc:
            print("  %-24s COPY IS BAD: %s; nothing was replaced" % (shard.name, exc),
                  file=sys.stderr)
            failed += 1
            continue
        except (ScopeError, sqlite3.Error, OSError) as exc:
            print("  %-24s FAILED: %s" % (shard.name, exc), file=sys.stderr)
            failed += 1
            continue
        try:
            _record_copy(dst, version, done, chosen.mode)
        except OSError as exc:
            print("  %-24s copied and verified, but its %s record could not be written (%s), "
                  "so the next backup copies it again" % (shard.name, COPY_RECORD, exc),
                  file=sys.stderr)
            failed += 1
            continue
        print("  %-24s copied (%s), verified %s" % (shard.name, route, done.note), flush=True)
        copied += 1
    return copied, skipped, failed


def _verify(args, cfg, chosen: settings.Settings) -> int:
    from sgpu.scope.prometheus import client_from_config
    from sgpu.scope.sources import StoreBackend

    from . import verify
    client = client_from_config(cfg, cfg.defaults.timeout)
    step = _archive_step(chosen, client)
    roots = [args.store] if args.store else (list(cfg.store.path) or
                                             [settings.default_store_path()])
    backend = StoreBackend(roots, nolock=cfg.store.nolock,
                           timeout=max(30, cfg.store.timeout),
                           cluster=chosen.cluster or "",
                           sampling_period=step)
    with contextlib.closing(backend):
        total, lines, failed = verify.run(list(args.jobids), cfg, cfg.defaults.timeout,
                                          backend, client, step)
    for line in lines:
        print(line)
    print()
    print("%s: %d value(s) compared, %d differ, %d the endpoint had alone, "
          "%d the archive had alone" % (_PROG, total.compared, total.differing,
                                        total.only_live, total.only_stored))
    if not failed:
        print("%s: the archive agrees with a live fetch" % _PROG)
        return 0
    print("%s: %d of %d job(s) did not pass: %s. Each job named has to be found in sacct, "
          "in the archive and at the endpoint, and agree" % (
              _PROG, len(failed), len(args.jobids), ", ".join(failed)), file=sys.stderr)
    if not total.compared:
        print("%s: nothing was compared; this is not a pass" % _PROG, file=sys.stderr)
    elif not total.agrees:
        print("%s: DISAGREES. Under this design the collector stores what scope returned, so "
              "a difference means a second collection path has appeared." % _PROG,
              file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(argv)
    if not args.command:
        _parser().print_help()
        return 2
    try:
        given = getattr(args, "sacct_timeout", None)
        if given is not None and not (math.isfinite(given) and given >= 0):
            raise ScopeError("--sacct-timeout must be a finite number of seconds, 0 or more, "
                             "not %s; 0 disables the cap" % given)
        cfg = jconfig.get_config()
        chosen = settings.load(getattr(args, "partition", None))
        if args.command == "collect":
            return _mark_finished(_collect(args, cfg, chosen))
        if args.command == "refresh-identity":
            return _refresh_identity(args, cfg, chosen)
        if args.command == "merge":
            return _merge(args, cfg, chosen)
        if args.command == "slices":
            print(len(collect.month_slices(args.month)))
            return 0
        if args.command == "verify":
            return _verify(args, cfg, chosen)
        if args.command == "backup":
            return _backup(args, cfg, chosen)
        if args.command == "config":
            return _config(args, cfg, chosen)
        return _status(args, cfg, chosen)
    except ScopeError as exc:
        print("%s: error: %s" % (_PROG, exc), file=sys.stderr)
        return 2
    except _sqlitecopy.Stopped as exc:
        print("%s: %s. The copy under way was abandoned and its staging file removed; that "
              "shard keeps its previous copy, and the next backup copies it again."
              % (_PROG, exc), file=sys.stderr)
        return STOPPED_BY_SIGTERM
    finally:
        _release_locks()
        _PROBED.clear()
