import math
import os
import sys

from .. import _cliutil, _sqlitecopy
from . import settings

_PROG = "sgpu sweep replicate"

COUNTED = "job_observations"

STOPPED_BY_SIGTERM = 143


def run(into: str = "", db: str = "", nolock: bool | None = None,
        timeout: float = _cliutil.SNAPSHOT_TIMEOUT) -> int:
    if not (timeout > 0 and math.isfinite(timeout)):
        print("%s: --timeout is a finite number of seconds above 0 (got %s)" % (_PROG, timeout),
              file=sys.stderr)
        return 2
    mode = settings.store_mode()
    layout = settings.layout(db=db)
    source = layout.db
    if not os.path.exists(source):
        print("%s: no store at %s" % (_PROG, source), file=sys.stderr)
        return 1
    targets = ([os.path.join(into, os.path.basename(source))] if into
               else list(layout.replicas))
    if not targets:
        print("%s: no replicas configured ([paths] db_replicas), nothing to do" % _PROG,
              file=sys.stderr)
        return 0
    store = _sqlitecopy.identity(source)
    for target in targets:
        if _sqlitecopy.same_place(_sqlitecopy.identity(target), store):
            print("%s: the replica %s is the store %s itself, under this or another name. "
                  "Replicating there would replace the store with a snapshot of itself and lose "
                  "what a round writes after that snapshot. Name another file in [paths] "
                  "db_replicas, $SGPU_SWEEP_DB_REPLICAS or --into; nothing was copied."
                  % (_PROG, target, source), file=sys.stderr)
            return 2

    if nolock is None:
        nolock = settings.needs_nolock(source)
    try:
        with _sqlitecopy.stopping_on_sigterm():
            failed = _copy_all(source, targets, nolock, timeout, mode)
    except _sqlitecopy.Stopped as exc:
        print("%s: %s. The copy under way was abandoned and its staging file removed; that "
              "replica keeps what it held." % (_PROG, exc), file=sys.stderr)
        return STOPPED_BY_SIGTERM
    print("%s: %d of %d replica(s) written from %s"
          % (_PROG, len(targets) - len(failed), len(targets), source))
    return 1 if failed else 0


def _copy_all(source: str, targets: list[str], nolock: bool, timeout: float,
              mode: str) -> list[str]:
    """Copy source to each target, and return the targets that were not written."""
    failed: list[str] = []
    for target in targets:
        directory = os.path.dirname(target)
        try:
            if directory:
                os.makedirs(directory, exist_ok=True)
            done = _sqlitecopy.replace_verified(
                source, target, nolock, False, table=COUNTED,
                verify_nolock=settings.needs_nolock(target),
                prepare=lambda staging: _cliutil.apply_mode(staging, mode),
                timeout=timeout)
        except _sqlitecopy.CopyRejected as exc:
            print("  %-48s COPY IS BAD: %s; nothing was replaced" % (target, exc),
                  file=sys.stderr)
            failed.append(target)
            continue
        except Exception as exc:
            print("  %-48s failed: %s: %s" % (target, type(exc).__name__, exc),
                  file=sys.stderr)
            failed.append(target)
            continue
        print("  %-48s copied, verified %s" % (target, done.note), flush=True)
    return failed


def main(argv: list[str] | None = None) -> int:
    from sgpu.sweep import cli
    return cli.invoke(argv, command="replicate")
