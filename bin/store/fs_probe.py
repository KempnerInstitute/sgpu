#!/usr/bin/env python3
"""Time one filesystem operation and print it as one CSV row.

fslatency.sh runs this once per path and probe, as a child it can abandon if the
filesystem wedges. It needs only the standard library and keeps to the Python 3.6
API, so the system python3 can run it when the filesystem holding the project's
virtual environment is the one that has stalled.
"""

import argparse
import calendar
import csv
import fcntl
import os
import re
import socket
import sqlite3
import subprocess
import sys
import time

PROBES = ("stat", "flock", "posix", "sqlite", "bulk")

COLUMNS = ("stamp", "host", "slurm_job", "path", "fstype", "probe", "seconds", "outcome")

BULK_BYTES = 10 << 20


def fstype(path: str) -> str:
    """The filesystem type stat -f reports for path, or ? when it does not answer.

    Bytes are decoded here rather than with text=True, which Python 3.6 does not have.
    """
    try:
        out = subprocess.run(["stat", "-f", "-c", "%T", path],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=5)
        return (out.stdout or b"").decode("utf-8", "replace").strip() or "?"
    except (OSError, subprocess.SubprocessError):
        return "?"


def workdir(path: str) -> str:
    """Left behind after a timeout on purpose: a stale directory marks a killed probe."""
    return os.path.join(path, ".fsprobe-%s-%d" % (socket.gethostname().split(".")[0],
                                                  os.getpid()))


def probe_stat(_work: str, path: str) -> None:
    os.stat(path)


def probe_flock(work: str, _path: str) -> None:
    """flock(2), taken without blocking: a held lock is a bug elsewhere, not latency to time."""
    target = os.path.join(work, "lock")
    handle = os.open(target, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        os.close(handle)


def probe_posix(work: str, _path: str) -> None:
    """fcntl byte-range locks, the API SQLite uses. Distinct from flock(2)."""
    target = os.path.join(work, "posix.lock")
    handle = os.open(target, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.lockf(handle, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, 0)
        fcntl.lockf(handle, fcntl.LOCK_UN, 1, 0)
    finally:
        os.close(handle)


def probe_sqlite(work: str, _path: str) -> None:
    """Locking stays on: nolock=1 would answer a different question."""
    target = os.path.join(work, "probe.sqlite3")
    db = sqlite3.connect(target, timeout=5)
    try:
        db.execute("CREATE TABLE IF NOT EXISTS t (k INTEGER PRIMARY KEY, v TEXT)")
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT OR REPLACE INTO t (k, v) VALUES (1, ?)", (time.time(),))
        db.commit()
    finally:
        db.close()


def probe_bulk(work: str, _path: str) -> None:
    target = os.path.join(work, "bulk.bin")
    chunk = b"\0" * (1 << 20)
    with open(target, "wb") as handle:
        for _ in range(BULK_BYTES >> 20):
            handle.write(chunk)
        handle.flush()
        os.fsync(handle.fileno())


RUNNERS = {"stat": probe_stat, "flock": probe_flock, "posix": probe_posix,
           "sqlite": probe_sqlite, "bulk": probe_bulk}


def clean(work: str) -> None:
    try:
        for name in os.listdir(work):
            try:
                os.unlink(os.path.join(work, name))
            except OSError:
                pass
        os.rmdir(work)
    except OSError:
        pass


def row(path: str, probe: str, seconds, outcome: str) -> list:
    return [time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            socket.gethostname().split(".")[0],
            os.environ.get("SLURM_JOB_ID", ""),
            path, fstype(path), probe,
            "" if seconds is None else "%.4f" % seconds,
            outcome]


_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}

_DURATION = re.compile(r"(\d+)([smhd])", re.ASCII)

_STAMP = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)([+-])(\d\d):?(\d\d)$", re.ASCII)


def duration(text: str) -> int:
    """The seconds in a --since value: a whole number followed by s, m, h or d."""
    match = _DURATION.fullmatch(text)
    if not match:
        raise argparse.ArgumentTypeError(
            "%r is not a duration. Give a whole number followed by s, m, h or d, such as 24h "
            "or 7d, or leave --since out to summarize every row" % text)
    return int(match.group(1)) * _UNITS[match.group(2)]


def _cutoff(since):
    return None if since is None else time.time() - since


def _epoch(stamp: str):
    """Seconds since the epoch at stamp, or None when stamp is not a time with a UTC offset.

    row() writes the offset as +HHMM and fslatency.sh, through date -Is, as +HH:MM. Both are
    read by hand: time.strptime before Python 3.7 does not take the colon.
    """
    match = _STAMP.match(stamp)
    if not match:
        return None
    clock, sign, hours, minutes = match.groups()
    try:
        moment = calendar.timegm(time.strptime(clock, "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None
    offset = int(hours) * 3600 + int(minutes) * 60
    return moment - offset if sign == "+" else moment + offset


def _percentile(values, share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * share))]


def summarise(path, since) -> int:
    """Count, median, p95, max and failures per path and probe, from the CSV at path."""
    if not path or not os.path.exists(path):
        print("no CSV at %s; run fslatency.sh first" % path, file=sys.stderr)
        return 1
    cutoff = _cutoff(since)
    seen = {}
    with open(path, newline="") as handle:
        for record in csv.DictReader(handle):
            if cutoff is not None:
                stamp = _epoch(record.get("stamp") or "")
                if stamp is not None and stamp < cutoff:
                    continue
            key = (record.get("path", "?"), record.get("probe", "?"))
            runs, timeouts = seen.setdefault(key, ([], []))
            if record.get("outcome") == "ok":
                try:
                    runs.append(float(record["seconds"]))
                except (TypeError, ValueError):
                    pass
            else:
                timeouts.append(record.get("outcome", "?"))

    print("%-58s %-7s %5s %8s %8s %8s %5s" %
          ("path", "probe", "n", "median", "p95", "max", "bad"))
    for (where, probe), (runs, bad) in sorted(seen.items()):
        if runs:
            print("%-58s %-7s %5d %8.3f %8.3f %8.3f %5d"
                  % (where[-58:], probe, len(runs) + len(bad), _percentile(runs, 0.5),
                     _percentile(runs, 0.95), max(runs), len(bad)))
        else:
            print("%-58s %-7s %5d %8s %8s %8s %5d"
                  % (where[-58:], probe, len(bad), "-", "-", "-", len(bad)))
    return 0


def main(argv=None) -> int:
    """Run one probe and print its row, whatever the outcome.

    A probe that raises is still a row: its outcome is error:<exception class>, which
    keeps a permission problem apart from an NFS disk I/O error. --path and --probe are
    optional to the parser only because --header and --summary take neither.
    """
    parser = argparse.ArgumentParser(
        prog="fs_probe.py",
        description="time one filesystem operation and print one CSV row")
    parser.add_argument("--path", metavar="DIR",
                        help="a directory this account may write. NOT the archive: the "
                             "probe writes only inside its own subdirectory of this")
    parser.add_argument("--probe", choices=PROBES)
    parser.add_argument("--header", action="store_true",
                        help="print the column names and exit")
    parser.add_argument("--summary", action="store_true",
                        help="read a CSV back rather than measuring anything")
    parser.add_argument("--csv", metavar="FILE", help="which CSV --summary reads")
    parser.add_argument("--since", metavar="DUR", type=duration,
                        help="only rows this recent: a whole number followed by s, m, h or "
                             "d, such as 24h or 7d")
    args = parser.parse_args(argv)

    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.header:
        writer.writerow(COLUMNS)
        return 0
    if args.summary:
        return summarise(args.csv, args.since)
    if not args.path or not args.probe:
        parser.error("--path and --probe are required unless --header is given")

    work = workdir(args.path)
    began = time.monotonic()
    try:
        os.makedirs(work, exist_ok=True)
        RUNNERS[args.probe](work, args.path)
        outcome, seconds = "ok", time.monotonic() - began
    except Exception as exc:
        outcome, seconds = "error:%s" % type(exc).__name__, time.monotonic() - began
    finally:
        clean(work)

    writer.writerow(row(args.path, args.probe, seconds, outcome))
    return 0


if __name__ == "__main__":
    sys.exit(main())
